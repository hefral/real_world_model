"""6-DOF absolute servo target angle ActionTerm for mjlab (residual-centered anti-overshoot).

Internally parameterizes the policy's bounded action ``a in [-1, 1]`` as a smooth
delay-compensation & gravity-feedforward residual around the current reference target:

    q_cmd(t) = clip(q_des(t) + delta_scale_rad * a_t, q_low, q_high)

So the controller always commands **6-DOF absolute servo target angles** (S1..S5 + S6
gripper 20..160 deg <-> 60..0 mm), while starting cleanly near open-loop tracking
instead of wild full-range bang-bang jumps under 20..120 ms latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from dofbot_rl.dataset_loader import (
    GRIPPER_DEG_CLOSED,
    GRIPPER_DEG_SPAN,
    GRIPPER_HALF_GAP_MAX,
    GRIPPER_RAD_MAX,
    GRIPPER_RAD_MIN,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommand


@dataclass(kw_only=True)
class DofbotAbsoluteServoActionCfg(ActionTermCfg):
    """Configuration for 6-DOF absolute servo target angle control."""

    entity_name: str = "robot"
    command_name: str = "trajectory"
    arm_joint_names: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5")
    gripper_tendon_name: str = "gripper_tendon"
    # Max compensation offset around q_des(t): 0.45 rad (~25.8 deg) easily covers
    # peak 120 ms * 3.6 rad/s = 0.432 rad velocity lead + gravity sag without bang-bang jumps.
    delta_scale_rad: float = 0.45
    apply_encoder_bias: bool = True

    def build(self, env: ManagerBasedRlEnv) -> DofbotAbsoluteServoAction:
        return DofbotAbsoluteServoAction(self, env)


class DofbotAbsoluteServoAction(ActionTerm):
    """Maps 6-dim policy actions [-1, 1] to 6-DOF absolute servo targets q_cmd(t)."""

    cfg: DofbotAbsoluteServoActionCfg
    _entity: Entity

    def __init__(self, cfg: DofbotAbsoluteServoActionCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg=cfg, env=env)
        self._entity = env.scene[cfg.entity_name]

        arm_ids, _ = self._entity.find_joints(cfg.arm_joint_names, preserve_order=True)
        grip_ids, _ = self._entity.find_tendons((cfg.gripper_tendon_name,), preserve_order=True)
        if len(arm_ids) != 5 or len(grip_ids) != 1:
            raise ValueError(
                f"Expected 5 arm joints and 1 gripper tendon, got arm={arm_ids}, grip={grip_ids}"
            )

        self._arm_joint_ids = torch.tensor(arm_ids, dtype=torch.long, device=self.device)
        self._grip_tendon_ids = torch.tensor(grip_ids, dtype=torch.long, device=self.device)

        # Unified 6-DOF servo radian bounds centered at 90 deg
        self._q_low = torch.tensor(
            [-1.5708, -1.5708, -1.5708, -1.5708, -1.5708, GRIPPER_RAD_MIN],
            dtype=torch.float32,
            device=self.device,
        )
        self._q_high = torch.tensor(
            [1.5708, 1.5708, 1.5708, 1.5708, 3.1416, GRIPPER_RAD_MAX],
            dtype=torch.float32,
            device=self.device,
        )

        self._raw_actions = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self._target_servo_rad = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self._target_arm_rad = torch.zeros((self.num_envs, 5), dtype=torch.float32, device=self.device)
        self._target_grip_m = torch.full((self.num_envs, 1), 0.020, dtype=torch.float32, device=self.device)

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def target_servo_rad(self) -> torch.Tensor:
        """Final 6-DOF absolute servo target angles sent to the robot (radians)."""
        return self._target_servo_rad

    def process_actions(self, actions: torch.Tensor) -> None:
        clamped = torch.clamp(actions, -1.0, 1.0)
        self._raw_actions.copy_(clamped)

        cmd = cast("DofbotTrajectoryCommand", self._env.command_manager.get_term(self.cfg.command_name))
        q_rad = torch.clamp(
            cmd.q_des_rad + self.cfg.delta_scale_rad * clamped,
            self._q_low,
            self._q_high,
        )
        self._target_servo_rad.copy_(q_rad)
        self._target_arm_rad.copy_(q_rad[:, :5])

        # S6 servo rad -> deg -> half-gap meters: 160..20 deg <-> 0.000..0.030 m
        s6_deg = torch.rad2deg(q_rad[:, 5:6]) + 90.0
        frac = torch.clamp((GRIPPER_DEG_CLOSED - s6_deg) / GRIPPER_DEG_SPAN, 0.0, 1.0)
        self._target_grip_m.copy_(GRIPPER_HALF_GAP_MAX * frac)

    def apply_actions(self) -> None:
        arm_target = self._target_arm_rad
        if self.cfg.apply_encoder_bias and self._entity.data.encoder_bias is not None:
            arm_target = arm_target - self._entity.data.encoder_bias[:, self._arm_joint_ids]
        self._entity.set_joint_position_target(arm_target, joint_ids=self._arm_joint_ids)
        self._entity.set_tendon_len_target(self._target_grip_m, tendon_ids=self._grip_tendon_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
