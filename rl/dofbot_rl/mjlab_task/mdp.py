"""MDP observations, rewards, and terminations for DOFBOT 6-DOF Sim-to-Real tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.sensor import ContactSensor

from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommand, quat_error_axis_angle

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_ENCODER_QUANT_RAD = float(np.deg2rad(0.082))  # Real DOFBOT 16-bit encoder count (~0.082 deg)


def _quantize_angles(q: torch.Tensor, quant_rad: float = _ENCODER_QUANT_RAD) -> torch.Tensor:
    if quant_rad <= 0.0:
        return q
    return torch.round(q / quant_rad) * quant_rad


# ---------------------------------------------------------------------------
# Observations (STRICTLY causal, NO future lookahead; deployable from encoders + FK)
# ---------------------------------------------------------------------------


def servo_pos_norm(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
    biased: bool = True,
    quantize: bool = True,
) -> torch.Tensor:
    """Normalized 6-DOF servo angles in [-1, 1] (S1..S5 + S6 gripper)."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    q = cmd.read_robot_q6_rad(biased=biased)
    if quantize:
        q = _quantize_angles(q)
    return (q - cmd.q_mid) / cmd.q_half


def servo_vel_scaled(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
) -> torch.Tensor:
    """Scaled 6-DOF true joint velocities (rad/s / 4.0) for asymmetric critic."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    return torch.clamp(cmd.read_robot_qd6_rad() / 4.0, -3.0, 3.0)


def servo_pos_err(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
    biased: bool = True,
    quantize: bool = True,
) -> torch.Tensor:
    """Current 6-DOF joint angle error q_des(t) - q_t (rad). No future lookahead."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    q = cmd.read_robot_q6_rad(biased=biased)
    if quantize:
        q = _quantize_angles(q)
    return cmd.q_des_rad - q


def servo_pos_des_norm(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
) -> torch.Tensor:
    """Current 6-DOF target servo angles normalized to [-1, 1]."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    return (cmd.q_des_rad - cmd.q_mid) / cmd.q_half


def servo_vel_des_causal(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
) -> torch.Tensor:
    """Strictly causal target velocity (q_des(t) - q_des(t-1)) / dt / 4.0 (no lookahead)."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    return torch.clamp(cmd.qd_des_causal / 4.0, -2.0, 2.0)


def ee_pos_err(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
) -> torch.Tensor:
    """Current 3D end-effector position error p_des(t) - p_ee(t) in meters."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    ee_pos, _ = cmd.read_robot_ee_pose_local()
    return cmd.ee_pos_des_local - ee_pos


def ee_ori_err(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
) -> torch.Tensor:
    """Current 3D axis-angle end-effector orientation error (rad)."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    _, ee_quat = cmd.read_robot_ee_pose_local()
    ori_vec, _ = quat_error_axis_angle(ee_quat, cmd.ee_quat_des_w)
    return ori_vec


class servo_vel_fd:
    """Finite-difference 6-DOF velocity computed from noisy quantized encoder reads.

    Matches real DOFBOT hardware (arm_controller/driver.py) which has encoder angle
    feedback without a native velocity sensor.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv) -> None:
        del cfg
        self._prev_q = torch.zeros((env.num_envs, 6), dtype=torch.float32, device=env.device)
        self._initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            self._initialized.fill_(False)
        else:
            self._initialized[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "trajectory",
        noise_std_rad: float = 0.0061,  # ~0.35 deg
    ) -> torch.Tensor:
        cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
        q = cmd.read_robot_q6_rad(biased=True)
        if noise_std_rad > 0.0:
            q = q + torch.randn_like(q) * noise_std_rad
        q = _quantize_angles(q)

        prev = torch.where(self._initialized.unsqueeze(-1), self._prev_q, q)
        qd_fd = (q - prev) / env.step_dt
        self._prev_q.copy_(q)
        self._initialized.fill_(True)
        return torch.clamp(qd_fd / 4.0, -3.0, 3.0)


# ---------------------------------------------------------------------------
# Rewards (Joint-First + EE Pose + Gripper + Anti-Overshoot Smoothness + Safety)
# ---------------------------------------------------------------------------


def track_arm_joint_pos(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "trajectory",
) -> torch.Tensor:
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    q = cmd.read_robot_q6_rad(biased=False)[:, :5]
    err_sq = torch.sum(torch.square(q - cmd.q_des_rad[:, :5]), dim=-1)
    return torch.exp(-err_sq / (std**2))


def track_arm_joint_vel(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "trajectory",
) -> torch.Tensor:
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    qd = cmd.read_robot_qd6_rad()[:, :5]
    err_sq = torch.sum(torch.square(qd - cmd.qd_des_rad[:, :5]), dim=-1)
    return torch.exp(-err_sq / (std**2))


def track_ee_pos(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "trajectory",
) -> torch.Tensor:
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    ee_pos, _ = cmd.read_robot_ee_pose_local()
    err_sq = torch.sum(torch.square(cmd.ee_pos_des_local - ee_pos), dim=-1)
    return torch.exp(-err_sq / (std**2))


def track_ee_ori(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "trajectory",
) -> torch.Tensor:
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    _, ee_quat = cmd.read_robot_ee_pose_local()
    _, angle = quat_error_axis_angle(ee_quat, cmd.ee_quat_des_w)
    return torch.exp(-(angle**2) / (std**2))


def track_gripper_pos(
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str = "trajectory",
) -> torch.Tensor:
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    q_grip = cmd.read_robot_q6_rad(biased=False)[:, 5]
    err_sq = torch.square(q_grip - cmd.q_des_rad[:, 5])
    return torch.exp(-err_sq / (std**2))


def action_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """L2 norm of residual compensation action (encourages relaxing to q_des when on target)."""
    return torch.sum(torch.square(env.action_manager.action), dim=-1)


def collision_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "arm_collision",
) -> torch.Tensor:
    """Returns 1.0 if any non-excluded arm/gripper collision is active, else 0.0."""
    sensor = cast(ContactSensor, env.scene[sensor_name])
    found = sensor.data.found
    assert found is not None
    return (found.sum(dim=-1) > 0).float()


def trajectory_finished(
    env: ManagerBasedRlEnv,
    command_name: str = "trajectory",
) -> torch.Tensor:
    """Time-out termination when reaching the final frame of the reference trajectory."""
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term(command_name))
    return cmd.frame_idx >= (cmd.traj_len - 1)
