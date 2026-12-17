"""Dataset trajectory command generator with RSI, tracking metrics, and full-arm ghost viz."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from dofbot_rl.dataset_loader import (
    DEFAULT_DATASET_NPZ,
    DatasetTrajectoryLibrary,
    GRIPPER_DEG_CLOSED,
    GRIPPER_DEG_SPAN,
    GRIPPER_HALF_GAP_MAX,
    GRIPPER_RAD_MAX,
    GRIPPER_RAD_MIN,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_conj_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def quat_error_axis_angle(q_curr: torch.Tensor, q_des: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """3D axis-angle rotation error taking ``q_curr`` to ``q_des`` and geodesic angle [0, pi]."""
    q_err = quat_mul_wxyz(q_des, quat_conj_wxyz(q_curr))
    sign = torch.where(q_err[..., 0:1] < 0.0, -1.0, 1.0)
    q_err = q_err * sign
    w = torch.clamp(q_err[..., 0], -1.0, 1.0)
    vec = q_err[..., 1:4]
    sin_half = torch.linalg.norm(vec, dim=-1)
    angle = 2.0 * torch.atan2(sin_half, w)
    scale = torch.where(sin_half > 1e-6, angle / sin_half.clamp(min=1e-6), torch.zeros_like(angle))
    return vec * scale.unsqueeze(-1), angle


@dataclass(kw_only=True)
class DofbotTrajectoryCommandCfg(CommandTermCfg):
    """Configuration for tracking the 200-trajectory DOFBOT dataset in mjlab."""

    entity_name: str = "robot"
    ee_site_name: str = "ee_site"
    dataset_path: str = str(DEFAULT_DATASET_NPZ)
    split: str = "train"                # train (177) | val (23 unseen) | all (200)
    val_ratio: float = 0.10
    split_seed: int = 42

    # Reference State Initialization (RSI)
    rsi: bool = True
    rsi_start_zero_prob: float = 0.25
    rsi_min_remaining_steps: int = 80
    reset_noise_std: float = 0.05
    reset_large_offset_prob: float = 0.15
    reset_large_offset_std: float = 0.18

    # Optional fixed trajectory index for interactive playback (always starts at frame 0 & loops)
    fixed_traj_idx: int | None = None

    # Never resample mid-episode (resample happens on episode reset)
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    debug_vis: bool = True
    ghost_color: tuple[float, float, float, float] = (0.15, 0.90, 0.35, 0.38)

    def build(self, env: ManagerBasedRlEnv) -> DofbotTrajectoryCommand:
        return DofbotTrajectoryCommand(self, env)


class DofbotTrajectoryCommand(CommandTerm):
    """Supplies per-step 6-DOF servo & EE pose targets and renders a full reference ghost arm."""

    cfg: DofbotTrajectoryCommandCfg

    def __init__(self, cfg: DofbotTrajectoryCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self._ghost_model: mujoco.MjModel | None = None

        # Resolve arm joints, gripper joints, and ee_site
        arm_ids, _ = self.robot.find_joints(
            ("joint1", "joint2", "joint3", "joint4", "joint5"), preserve_order=True
        )
        grip_ids, _ = self.robot.find_joints(
            ("gripper_left_joint", "gripper_right_joint"), preserve_order=True
        )
        site_ids, _ = self.robot.find_sites((cfg.ee_site_name,), preserve_order=True)
        if len(arm_ids) != 5 or len(grip_ids) != 2 or len(site_ids) != 1:
            raise ValueError(
                f"Failed to resolve DOFBOT indices: arm={arm_ids}, grip={grip_ids}, site={site_ids}"
            )

        self.arm_joint_ids = torch.tensor(arm_ids, dtype=torch.long, device=self.device)
        self.grip_joint_ids = torch.tensor(grip_ids, dtype=torch.long, device=self.device)
        self.ee_site_id = int(site_ids[0])

        # Unified 6-DOF servo bounds
        self.q_low = torch.tensor(
            [-1.5708, -1.5708, -1.5708, -1.5708, -1.5708, GRIPPER_RAD_MIN],
            dtype=torch.float32,
            device=self.device,
        )
        self.q_high = torch.tensor(
            [1.5708, 1.5708, 1.5708, 1.5708, 3.1416, GRIPPER_RAD_MAX],
            dtype=torch.float32,
            device=self.device,
        )
        self.q_mid = 0.5 * (self.q_low + self.q_high)
        self.q_half = 0.5 * (self.q_high - self.q_low)

        # Load stratified trajectory library onto GPU
        self.library = DatasetTrajectoryLibrary.load(
            dataset_path=Path(cfg.dataset_path),
            split=cfg.split,
            val_ratio=cfg.val_ratio,
            split_seed=cfg.split_seed,
        )
        self.num_trajs = self.library.num_trajectories
        self.traj_len = self.library.num_steps

        self.q_des_lib = torch.as_tensor(self.library.q_des_rad, dtype=torch.float32, device=self.device)
        self.qd_des_lib = torch.as_tensor(self.library.qd_des_rad, dtype=torch.float32, device=self.device)
        self.ee_pos_lib = torch.as_tensor(self.library.ee_pos_des, dtype=torch.float32, device=self.device)
        self.ee_quat_lib = torch.as_tensor(self.library.ee_quat_des, dtype=torch.float32, device=self.device)

        # Per-env tracking state
        self.traj_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.frame_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Logging metrics (automatically exported by mjlab/rsl_rl to TensorBoard)
        self.metrics["joint_err_deg"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["gripper_err_deg"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ee_err_mm"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ori_err_deg"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["in_1cm"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["in_2deg"] = torch.zeros(self.num_envs, device=self.device)

    # Current reference properties
    @property
    def q_des_rad(self) -> torch.Tensor:
        return self.q_des_lib[self.traj_idx, self.frame_idx.clamp(max=self.traj_len - 1)]

    @property
    def qd_des_rad(self) -> torch.Tensor:
        return self.qd_des_lib[self.traj_idx, self.frame_idx.clamp(max=self.traj_len - 1)]

    @property
    def qd_des_causal(self) -> torch.Tensor:
        """Strictly causal backward-difference target velocity (q_des(t) - q_des(t-1)) / dt.

        Uses zero future lookahead and can be computed identically on real hardware
        from the incoming target angle stream.
        """
        curr_idx = self.frame_idx.clamp(max=self.traj_len - 1)
        prev_idx = (curr_idx - 1).clamp(min=0)
        q_curr = self.q_des_lib[self.traj_idx, curr_idx]
        q_prev = self.q_des_lib[self.traj_idx, prev_idx]
        return (q_curr - q_prev) / self._env.step_dt

    @property
    def ee_pos_des_local(self) -> torch.Tensor:
        return self.ee_pos_lib[self.traj_idx, self.frame_idx.clamp(max=self.traj_len - 1)]

    @property
    def ee_pos_des_w(self) -> torch.Tensor:
        return self.ee_pos_des_local + self.robot.data.root_link_pos_w

    @property
    def ee_quat_des_w(self) -> torch.Tensor:
        return self.ee_quat_lib[self.traj_idx, self.frame_idx.clamp(max=self.traj_len - 1)]

    @property
    def command(self) -> torch.Tensor:
        """Current 6-DOF unified target servo angles in radians."""
        return self.q_des_rad

    def read_robot_q6_rad(self, biased: bool = False) -> torch.Tensor:
        """Read 6-DOF robot joint angles in unified servo radians."""
        jpos = self.robot.data.joint_pos_biased if biased else self.robot.data.joint_pos
        q_arm = jpos[:, self.arm_joint_ids]
        half_gap = 0.5 * (jpos[:, self.grip_joint_ids[0]] + jpos[:, self.grip_joint_ids[1]])
        frac = torch.clamp(half_gap / GRIPPER_HALF_GAP_MAX, 0.0, 1.0)
        deg = GRIPPER_DEG_CLOSED - GRIPPER_DEG_SPAN * frac
        q_grip = torch.deg2rad(deg - 90.0).unsqueeze(-1)
        return torch.cat([q_arm, q_grip], dim=-1)

    def read_robot_qd6_rad(self) -> torch.Tensor:
        """Read 6-DOF robot joint velocities in unified servo rad/s."""
        jvel = self.robot.data.joint_vel
        qd_arm = jvel[:, self.arm_joint_ids]
        half_gap_v = 0.5 * (jvel[:, self.grip_joint_ids[0]] + jvel[:, self.grip_joint_ids[1]])
        qd_grip = (half_gap_v * (-np.radians(GRIPPER_DEG_SPAN) / GRIPPER_HALF_GAP_MAX)).unsqueeze(-1)
        return torch.cat([qd_arm, qd_grip], dim=-1)

    def read_robot_ee_pose_local(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Read end-effector position relative to robot base and world quaternion [w,x,y,z]."""
        ee_pos = self.robot.data.site_pos_w[:, self.ee_site_id] - self.robot.data.root_link_pos_w
        ee_quat = self.robot.data.site_quat_w[:, self.ee_site_id]
        return ee_pos, ee_quat

    def _q6_to_joint7(self, q6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert unified 6-DOF servo radians to 7-DOF MuJoCo joint positions + gripper meters."""
        s6_deg = torch.rad2deg(q6[:, 5]) + 90.0
        grip_m = GRIPPER_HALF_GAP_MAX * torch.clamp(
            (GRIPPER_DEG_CLOSED - s6_deg) / GRIPPER_DEG_SPAN, 0.0, 1.0
        )
        joint_pos = torch.zeros((q6.shape[0], self.robot.num_joints), dtype=torch.float32, device=q6.device)
        joint_pos[:, self.arm_joint_ids] = q6[:, :5]
        joint_pos[:, self.grip_joint_ids[0]] = grip_m
        joint_pos[:, self.grip_joint_ids[1]] = grip_m
        return joint_pos, grip_m

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        m = int(env_ids.shape[0])
        if m == 0:
            return
        dev = self.device

        if self.cfg.fixed_traj_idx is not None:
            self.traj_idx[env_ids] = int(self.cfg.fixed_traj_idx) % self.num_trajs
            self.frame_idx[env_ids] = 0
        elif self.cfg.rsi:
            self.traj_idx[env_ids] = torch.randint(0, self.num_trajs, (m,), device=dev)
            max_start = max(0, self.traj_len - 1 - self.cfg.rsi_min_remaining_steps)
            if max_start > 0:
                rand_frames = torch.randint(0, max_start + 1, (m,), device=dev)
                zero_mask = torch.rand((m,), device=dev) < self.cfg.rsi_start_zero_prob
                self.frame_idx[env_ids] = torch.where(zero_mask, torch.zeros_like(rand_frames), rand_frames)
            else:
                self.frame_idx[env_ids] = 0
        else:
            self.traj_idx[env_ids] = env_ids % self.num_trajs
            self.frame_idx[env_ids] = 0

        t_idx = self.traj_idx[env_ids]
        f_idx = self.frame_idx[env_ids]
        q_ref0 = self.q_des_lib[t_idx, f_idx]
        q0 = q_ref0.clone()

        if self.cfg.reset_noise_std > 0.0:
            if self.cfg.rsi and self.cfg.reset_large_offset_prob > 0.0:
                large = (torch.rand((m, 1), device=dev) < self.cfg.reset_large_offset_prob).float()
                std = large * self.cfg.reset_large_offset_std + (1.0 - large) * self.cfg.reset_noise_std
            else:
                std = self.cfg.reset_noise_std
            q0 = torch.clamp(q_ref0 + torch.randn_like(q_ref0) * std, self.q_low + 0.03, self.q_high - 0.03)

        joint_pos, grip_m = self._q6_to_joint7(q0)

        joint_vel = torch.zeros((m, self.robot.num_joints), dtype=torch.float32, device=dev)
        if self.cfg.rsi:
            nonzero = (f_idx > 0).float().unsqueeze(-1)
            qd_ref0 = self.qd_des_lib[t_idx, f_idx] * nonzero
            joint_vel[:, self.arm_joint_ids] = qd_ref0[:, :5]
            g_vel = qd_ref0[:, 5] * (-GRIPPER_HALF_GAP_MAX / np.radians(GRIPPER_DEG_SPAN))
            joint_vel[:, self.grip_joint_ids[0]] = g_vel
            joint_vel[:, self.grip_joint_ids[1]] = g_vel

        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        # Pre-seed targets to match initial pose so delay buffers start smoothly
        self.robot.set_joint_position_target(q0[:, :5], joint_ids=self.arm_joint_ids, env_ids=env_ids)
        grip_t_ids = torch.tensor([0], dtype=torch.long, device=dev)
        self.robot.set_tendon_len_target(grip_m.unsqueeze(-1), tendon_ids=grip_t_ids, env_ids=env_ids)

    def _update_metrics(self) -> None:
        q_true = self.read_robot_q6_rad(biased=False)
        q_des = self.q_des_rad
        ee_pos, ee_quat = self.read_robot_ee_pose_local()
        p_des = self.ee_pos_des_local
        quat_des = self.ee_quat_des_w

        arm_err_deg = torch.rad2deg(torch.mean(torch.abs(q_true[:, :5] - q_des[:, :5]), dim=-1))
        grip_err_deg = torch.rad2deg(torch.abs(q_true[:, 5] - q_des[:, 5]))
        ee_err_m = torch.linalg.norm(p_des - ee_pos, dim=-1)
        _, ori_err_rad = quat_error_axis_angle(ee_quat, quat_des)

        self.metrics["joint_err_deg"] = arm_err_deg
        self.metrics["gripper_err_deg"] = grip_err_deg
        self.metrics["ee_err_mm"] = ee_err_m * 1000.0
        self.metrics["ori_err_deg"] = torch.rad2deg(ori_err_rad)
        self.metrics["in_1cm"] = (ee_err_m < 0.01).float()
        self.metrics["in_2deg"] = (arm_err_deg < 2.0).float()

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            # Advance only active (non-freshly-reset) environments so reset envs stay cleanly at frame 0
            active = (self._env.episode_length_buf > 0).long()
            self.frame_idx = (self.frame_idx + active).clamp(max=self.traj_len - 1)

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        # Build translucent green ghost model once (visual robot meshes only; hide collision/floor)
        if self._ghost_model is None:
            self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
            for gi in range(self._ghost_model.ngeom):
                is_collision = (
                    self._ghost_model.geom_contype[gi] != 0
                    or self._ghost_model.geom_conaffinity[gi] != 0
                )
                is_world_geom = self._ghost_model.geom_bodyid[gi] == 0
                if is_collision or is_world_geom:
                    self._ghost_model.geom_rgba[gi, 3] = 0.0
                else:
                    self._ghost_model.geom_rgba[gi] = self.cfg.ghost_color

        env_idx = visualizer.env_idx

        # Render ONLY the full 6-DOF translucent green ghost reference DOFBOT arm + gripper at q_des(t)
        q_des_single = self.q_des_rad[env_idx : env_idx + 1]
        joint7_des, _ = self._q6_to_joint7(q_des_single)
        qpos_ghost = np.zeros(self._env.sim.mj_model.nq, dtype=np.float64)
        joint_q_adr = self.robot.indexing.joint_q_adr.cpu().numpy()
        qpos_ghost[joint_q_adr] = joint7_des[0].detach().cpu().numpy()
        visualizer.add_ghost_mesh(
            qpos_ghost,
            model=self._ghost_model,
            alpha=self.cfg.ghost_color[3],
            label=f"ghost_ref_{env_idx}",
        )
