"""Differentiable GPU-vectorized World Model environments for SuperMimic DOFBOT tracking.

Primary GPU environment:
  - ``DofbotMjlabWorldModelEnv``: Exact differentiable mirror of the 6-DOF GPU ``mjlab``
    task (``Dofbot-Track-v0`` / ``Dofbot-SuperMimic-v0``):
      * Uses the exact same 6-DOF ``DatasetTrajectoryLibrary`` (177 train / 23 val)
      * Paired ``(traj_idx, frame_idx)`` restoration from replay-buffer starts (no mismatch)
      * Exact 6-DOF ``DofbotAbsoluteServoAction`` (no hidden non-Markovian integrator)
      * Exact differentiable substep-averaged actuator delay queue (20..120 ms)
      * Exact 96-dim asymmetric Actor (noisy/quantized/causal) & Critic (clean) observations
      * Exact ``DofbotDiffFK`` end-effector position & orientation (axis-angle geodesic error)
      * Exact ``mjlab`` tracking & smoothness rewards scaled by ``dt`` (no suicide term_prob)

Adapted from HybridRobotics/supermimic (src/supermimic/envs/world_model_env.py, Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from dofbot_rl.dataset_loader import (
    DatasetTrajectoryLibrary,
    GRIPPER_RAD_MAX,
    GRIPPER_RAD_MIN,
)
from dofbot_rl.mjlab_task.commands import quat_error_axis_angle
from dofbot_rl.world_model.dynamics import SuperMimicDynamics
from dofbot_rl.world_model.kinematics import DofbotDiffFK
from dofbot_rl.world_model.sim_env import DEFAULT_REWARD_WEIGHTS
from dofbot_rl.world_model.trajectories import TrajectoryGenerator


_ENCODER_QUANT_RAD = float(np.deg2rad(0.082))
_OBS_NOISE_RAD = float(np.deg2rad(0.35))


def compute_delayed_command(
    cmd_queue: torch.Tensor,
    lag_steps: torch.Tensor,
    ep_step: torch.Tensor,
    decimation: int = 10,
) -> torch.Tensor:
    """Compute exact substep-averaged delayed servo target from a control-step queue.

    Mirrors ``mjlab.utils.buffers.DelayBuffer`` (which appends ``decimation`` substeps per
    control step and clamps lag to ``current_length - 1`` during early episode steps) while
    remaining 100% differentiable with respect to every entry in ``cmd_queue``.

    Supports either a shared scalar lag ``(B,)`` or independent ``[arm_lag, grip_lag]``
    of shape ``(B, 2)`` (matching ``mjlab``'s separate arm and gripper ``XmlActuator``
    delay buffers).
    """
    if lag_steps.ndim == 2 and lag_steps.shape[-1] == 2 and cmd_queue.shape[-1] == 6:
        u_arm = compute_delayed_command(cmd_queue[..., :5], lag_steps[:, 0], ep_step, decimation)
        u_grip = compute_delayed_command(cmd_queue[..., 5:6], lag_steps[:, 1], ep_step, decimation)
        return torch.cat([u_arm, u_grip], dim=-1)

    K = cmd_queue.shape[1]
    dev = cmd_queue.device
    s = torch.arange(decimation, device=dev, dtype=torch.long)[None, :]  # (1, D_sub)
    ep = ep_step.to(torch.long)[:, None]                                  # (B, 1)
    lag = lag_steps.to(torch.long)[:, None]                               # (B, 1)

    phys_idx = ep * decimation + s                                        # (B, D_sub)
    eff_lag = torch.minimum(lag, phys_idx).clamp_min(0)                   # (B, D_sub)
    push_idx = phys_idx - eff_lag                                         # (B, D_sub)
    ctrl_step = torch.div(push_idx, decimation, rounding_mode="floor")    # (B, D_sub)
    k_ago = (ep - ctrl_step).clamp(0, K - 1)                              # (B, D_sub)

    # Average one-hot weights across the `decimation` physics substeps -> (B, K)
    weights = torch.zeros((cmd_queue.shape[0], K), device=dev, dtype=cmd_queue.dtype)
    ones = torch.full_like(k_ago, 1.0 / float(decimation), dtype=cmd_queue.dtype)
    weights.scatter_add_(1, k_ago, ones)
    return torch.einsum("bk,bkd->bd", weights, cmd_queue)


def _ste_quantize(x: torch.Tensor, quant_rad: float = _ENCODER_QUANT_RAD) -> torch.Tensor:
    """Straight-through estimator for 16-bit encoder quantization (exact forward, identity grad)."""
    if quant_rad <= 0.0:
        return x
    q = torch.round(x / quant_rad) * quant_rad
    return x + (q - x).detach()


class DofbotMjlabWorldModelEnv:
    """Differentiable GPU-vectorized 6-DOF DOFBOT World Model Env matching ``Dofbot-Track-v0``.

    Returns asymmetric ``(actor_obs, critic_obs)`` of shapes ``((B, 96), (B, 96))`` so
    policies trained via SuperMimic BPTT are directly comparable to and deployable alongside
    ``mjlab`` + ``rsl_rl`` PPO policies.
    """

    def __init__(
        self,
        dynamics: SuperMimicDynamics,
        diff_fk: DofbotDiffFK,
        library: DatasetTrajectoryLibrary,
        soft_arm_limits: torch.Tensor,
        delta_scale_rad: float = 0.45,
        decimation: int = 10,
        max_delay_ctrl_steps: int = 6,
        obs_noise_rad: float = _OBS_NOISE_RAD,
        enable_obs_corruption: bool = True,
        device: str | torch.device = "cuda",
    ) -> None:
        self.dynamics = dynamics
        self.diff_fk = diff_fk
        self.device = torch.device(device)

        self.nq = 6
        self.nu = 6
        self.dt = float(dynamics.representation.dt)
        self.decimation = int(decimation)
        self.delta_scale_rad = float(delta_scale_rad)
        self.queue_len = int(max_delay_ctrl_steps) + 1  # 7 slots: t, t-1, ..., t-6
        self.hist_len = 4
        self.obs_noise_rad = float(obs_noise_rad)
        self.enable_obs_corruption = bool(enable_obs_corruption)

        # Unified 6-DOF servo radian bounds (identical to mjlab_task/actions.py & commands.py)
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
        self.soft_arm_limits = soft_arm_limits.to(device=self.device, dtype=torch.float32)  # (5, 2)

        # Trajectory library on GPU
        self.num_trajs = library.num_trajectories
        self.traj_len = library.num_steps
        self.q_des_lib = torch.as_tensor(library.q_des_rad, dtype=torch.float32, device=self.device)
        self.qd_des_lib = torch.as_tensor(library.qd_des_rad, dtype=torch.float32, device=self.device)
        self.ee_pos_lib = torch.as_tensor(library.ee_pos_des, dtype=torch.float32, device=self.device)
        self.ee_quat_lib = torch.as_tensor(library.ee_quat_des, dtype=torch.float32, device=self.device)

        self.actor_obs_dim = 96
        self.critic_obs_dim = 96
        # Max per-step reward matching mjlab_task/env_cfg.py (scaled by dt=0.02):
        # (2.5 + 3.5 + 0.8 + 1.2 + 0.6 + 1.0) * dt = 9.6 * 0.02 = 0.192
        self.max_step_reward = (2.5 + 3.5 + 0.8 + 1.2 + 0.6 + 1.0) * self.dt

        # Active rollout state tensors (populated by reset)
        self.state: torch.Tensor
        self.traj_idx: torch.Tensor
        self.frame_idx: torch.Tensor
        self.ep_step: torch.Tensor
        self.lag_steps: torch.Tensor
        self.encoder_bias: torch.Tensor
        self.sim_ctx: torch.Tensor | None = None
        self.cmd_queue: torch.Tensor       # (B, 7, 6) newest-first physical servo commands
        self.q_actor_hist: torch.Tensor    # (B, 4, 6) oldest-to-newest normalized actor q
        self.q_critic_hist: torch.Tensor   # (B, 4, 6) oldest-to-newest normalized clean q
        self.q_des_hist: torch.Tensor      # (B, 4, 6) oldest-to-newest normalized q_des
        self.act_hist: torch.Tensor        # (B, 4, 6) oldest-to-newest raw actions
        self.prev_q_obs: torch.Tensor      # (B, 6) previous noisy/quantized q for servo_vel_fd
        self.vel_fd_init: torch.Tensor     # (B,) bool whether prev_q_obs is initialized

    def reset(
        self, start_batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize batched imagined rollouts from replay-buffer starting frames.

        Restores exact paired ``(state, traj_idx, frame_idx, lag_steps, encoder_bias,
        sim_ctx, cmd_queue, histories)`` recorded before stepping in the real GPU simulator.
        """
        dev = self.device
        self.state = start_batch["state"].to(dev, dtype=torch.float32).detach()
        self.traj_idx = start_batch["traj_idx"].to(dev, dtype=torch.long).detach() % self.num_trajs
        self.frame_idx = start_batch["frame_idx"].to(dev, dtype=torch.long).detach().clamp(0, self.traj_len - 1)
        self.ep_step = start_batch["ep_step"].to(dev, dtype=torch.long).detach()
        self.lag_steps = start_batch["lag_steps"].to(dev, dtype=torch.long).detach()
        self.encoder_bias = start_batch["encoder_bias"].to(dev, dtype=torch.float32).detach()
        self.sim_ctx = (
            start_batch["sim_ctx"].to(dev, dtype=torch.float32).detach()
            if "sim_ctx" in start_batch and self.dynamics.sim_ctx_dim > 0
            else None
        )
        self.cmd_queue = start_batch["cmd_queue"].to(dev, dtype=torch.float32).detach()
        self.q_actor_hist = start_batch["q_actor_hist"].to(dev, dtype=torch.float32).detach()
        self.q_critic_hist = start_batch["q_critic_hist"].to(dev, dtype=torch.float32).detach()
        self.q_des_hist = start_batch["q_des_hist"].to(dev, dtype=torch.float32).detach()
        self.act_hist = start_batch["act_hist"].to(dev, dtype=torch.float32).detach()
        self.prev_q_obs = start_batch["prev_q_obs"].to(dev, dtype=torch.float32).detach()
        self.vel_fd_init = (self.ep_step > 0)

        return self._build_observations(update_histories=False)

    def _apply_bias_and_quantize(
        self, q: torch.Tensor, corrupt: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(q_biased_quant, q_noisy_quant)`` with straight-through gradients."""
        bias6 = torch.cat(
            [self.encoder_bias, torch.zeros((q.shape[0], 1), device=q.device, dtype=q.dtype)],
            dim=-1,
        )
        q_biased = q + bias6
        q_bq = _ste_quantize(q_biased, _ENCODER_QUANT_RAD)
        if corrupt and self.obs_noise_rad > 0.0:
            q_noisy = _ste_quantize(q_biased + torch.randn_like(q) * self.obs_noise_rad, _ENCODER_QUANT_RAD)
        else:
            q_noisy = q_bq
        return q_bq, q_noisy

    def _build_observations(
        self, update_histories: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build exact 96-dim ``(actor_obs, critic_obs)`` matching ``mjlab_task/env_cfg.py``."""
        q, qd = self.dynamics.representation.split_state(self.state)
        B = q.shape[0]
        f_curr = self.frame_idx.clamp(0, self.traj_len - 1)
        f_prev = (f_curr - 1).clamp(min=0)

        q_des = self.q_des_lib[self.traj_idx, f_curr]
        q_des_prev = self.q_des_lib[self.traj_idx, f_prev]
        q_des_norm = (q_des - self.q_mid) / self.q_half
        qd_des_causal = torch.clamp(((q_des - q_des_prev) / self.dt) / 4.0, -2.0, 2.0)

        # Clean critic joint quantities
        q_clean_norm = (q - self.q_mid) / self.q_half
        qd_clean_scaled = torch.clamp(qd / 4.0, -3.0, 3.0)
        q_err_clean = q_des - q

        # Biased / quantized / noisy actor joint quantities (straight-through differentiable)
        corrupt = self.enable_obs_corruption
        q_bq, q_noisy_fd = self._apply_bias_and_quantize(q, corrupt=corrupt)
        q_act_norm_curr = (q_bq - self.q_mid) / self.q_half
        if corrupt and self.obs_noise_rad > 0.0:
            obs_noise_norm = self.obs_noise_rad / 1.5708
            q_act_norm_curr = q_act_norm_curr + torch.randn_like(q_act_norm_curr) * obs_noise_norm

        if update_histories:
            prev_q = torch.where(self.vel_fd_init.unsqueeze(-1), self.prev_q_obs, q_noisy_fd)
            qd_fd = torch.clamp(((q_noisy_fd - prev_q) / self.dt) / 4.0, -3.0, 3.0)
            self.prev_q_obs = q_noisy_fd
            self.vel_fd_init = torch.ones_like(self.vel_fd_init)

            self.q_actor_hist = torch.cat([self.q_actor_hist[:, 1:], q_act_norm_curr.unsqueeze(1)], dim=1)
            self.q_critic_hist = torch.cat([self.q_critic_hist[:, 1:], q_clean_norm.unsqueeze(1)], dim=1)
            self.q_des_hist = torch.cat([self.q_des_hist[:, 1:], q_des_norm.unsqueeze(1)], dim=1)
        else:
            # At reset (step 0 of imagination), histories already include the current frame
            prev_q = torch.where(self.vel_fd_init.unsqueeze(-1), self.prev_q_obs, q_noisy_fd)
            qd_fd = torch.clamp(((q_noisy_fd - prev_q) / self.dt) / 4.0, -3.0, 3.0)

        q_err_actor = q_des - q_bq
        if corrupt and self.obs_noise_rad > 0.0:
            q_err_actor = q_err_actor + torch.randn_like(q_err_actor) * self.obs_noise_rad

        # Differentiable FK for EE position & orientation errors
        ee_pos, _, ee_quat = self.diff_fk.forward_pose(q[:, :5])
        ee_pos_des = self.ee_pos_lib[self.traj_idx, f_curr]
        ee_quat_des = self.ee_quat_lib[self.traj_idx, f_curr]
        ee_pos_err = ee_pos_des - ee_pos
        ee_ori_err, _ = quat_error_axis_angle(ee_quat, ee_quat_des)

        q_des_flat = self.q_des_hist.reshape(B, -1)
        act_flat = self.act_hist.reshape(B, -1)

        actor_obs = torch.cat(
            [
                self.q_actor_hist.reshape(B, -1),  # [0:24]
                qd_fd,                             # [24:30]
                q_err_actor,                       # [30:36]
                q_des_flat,                        # [36:60]
                qd_des_causal,                     # [60:66]
                ee_pos_err,                        # [66:69]
                ee_ori_err,                        # [69:72]
                act_flat,                          # [72:96]
            ],
            dim=-1,
        )
        critic_obs = torch.cat(
            [
                self.q_critic_hist.reshape(B, -1),  # [0:24]
                qd_clean_scaled,                    # [24:30]
                q_err_clean,                        # [30:36]
                q_des_flat,                         # [36:60]
                qd_des_causal,                      # [60:66]
                ee_pos_err,                         # [66:69]
                ee_ori_err,                         # [69:72]
                act_flat,                           # [72:96]
            ],
            dim=-1,
        )
        return actor_obs, critic_obs

    def step(
        self,
        action: torch.Tensor,
        include_action_penalties: bool = True,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Advance one differentiable control step through the frozen world model.

        Matches ``ManagerBasedRlEnv.step`` exact temporal order:
          1. Convert raw action -> 6-DOF absolute servo target ``q_cmd(frame_t)``
          2. Push into differentiable delay queue & extract substep-averaged ``u_eff``
          3. Predict ``state_{t+1} = dynamics(state_t, u_eff, sim_ctx)``
          4. Compute tracking & smoothness rewards against ``frame_t`` (scaled by ``dt``)
          5. Advance ``frame_idx`` & ``ep_step``, update rolling histories, emit ``obs_{t+1}``
        """
        act = torch.clamp(action, -1.0, 1.0)
        prev_act = self.act_hist[:, -1]
        prev_prev_act = self.act_hist[:, -2]

        f_rew = self.frame_idx.clamp(0, self.traj_len - 1)
        q_des_rew = self.q_des_lib[self.traj_idx, f_rew]
        qd_des_rew = self.qd_des_lib[self.traj_idx, f_rew]
        ee_pos_des_rew = self.ee_pos_lib[self.traj_idx, f_rew]
        ee_quat_des_rew = self.ee_quat_lib[self.traj_idx, f_rew]

        # 1. DofbotAbsoluteServoAction target angle + encoder bias subtraction
        q_cmd_servo = torch.clamp(
            q_des_rew + self.delta_scale_rad * act, self.q_low, self.q_high
        )
        bias6 = torch.cat(
            [self.encoder_bias, torch.zeros((act.shape[0], 1), device=act.device, dtype=act.dtype)],
            dim=-1,
        )
        q_cmd_phys = q_cmd_servo - bias6

        # 2. Push into differentiable delay queue & compute exact delayed command u_eff
        self.cmd_queue = torch.cat([q_cmd_phys.unsqueeze(1), self.cmd_queue[:, :-1]], dim=1)
        u_eff = compute_delayed_command(
            self.cmd_queue, self.lag_steps, self.ep_step, decimation=self.decimation
        )

        # 3. Advance physics through frozen differentiable World Model
        self.state = self.dynamics(self.state, u_eff, self.sim_ctx)
        q_next, qd_next = self.dynamics.representation.split_state(self.state)
        ee_pos, _, ee_quat = self.diff_fk.forward_pose(q_next[:, :5])

        # 4. Exact mjlab_task rewards (scaled by dt=0.02)
        arm_q_err_sq = torch.sum((q_next[:, :5] - q_des_rew[:, :5]) ** 2, dim=-1)
        arm_qd_err_sq = torch.sum((qd_next[:, :5] - qd_des_rew[:, :5]) ** 2, dim=-1)
        grip_err_sq = (q_next[:, 5] - q_des_rew[:, 5]) ** 2
        ee_err_sq = torch.sum((ee_pos_des_rew - ee_pos) ** 2, dim=-1)
        _, ori_angle = quat_error_axis_angle(ee_quat, ee_quat_des_rew)

        r_jpos_coarse = 2.5 * torch.exp(-arm_q_err_sq / (0.30**2))
        r_jpos_fine = 3.5 * torch.exp(-arm_q_err_sq / (0.06**2))
        r_jvel = 0.8 * torch.exp(-arm_qd_err_sq / (1.2**2))
        r_ee_pos = 1.2 * torch.exp(-ee_err_sq / (0.025**2))
        r_ee_ori = 0.6 * torch.exp(-(ori_angle**2) / (0.20**2))
        r_grip = 1.0 * torch.exp(-grip_err_sq / (0.10**2))

        if include_action_penalties:
            r_act_rate = -0.35 * torch.sum((act - prev_act) ** 2, dim=-1)
            r_act_acc = -0.10 * torch.sum((act - 2.0 * prev_act + prev_prev_act) ** 2, dim=-1)
            r_act_l2 = -0.02 * torch.sum(act * act, dim=-1)
        else:
            r_act_rate = torch.zeros_like(r_jpos_coarse)
            r_act_acc = torch.zeros_like(r_jpos_coarse)
            r_act_l2 = torch.zeros_like(r_jpos_coarse)

        # Differentiable PD actuator torque regularization matching mjlab joint_torques_l2 (-0.05)
        if self.sim_ctx is not None and self.sim_ctx.shape[-1] >= 17:
            kp_arm = self.sim_ctx[:, 0:5]
            kv_arm = torch.abs(self.sim_ctx[:, 6:11])
            eff_arm = self.sim_ctx[:, 12:17]
        else:
            kp_arm = act.new_tensor([30.0, 38.0, 34.0, 26.0, 22.0])
            kv_arm = act.new_tensor([0.6, 0.8, 0.7, 0.5, 0.4])
            eff_arm = act.new_tensor([1.96, 1.96, 1.96, 1.96, 1.96])
        tau_arm = torch.clamp(
            kp_arm * (u_eff[:, :5] - q_next[:, :5]) - kv_arm * qd_next[:, :5],
            -eff_arm,
            eff_arm,
        )
        r_torque = -0.05 * torch.sum(tau_arm * tau_arm, dim=-1)

        out_low = torch.relu(self.soft_arm_limits[:, 0] - q_next[:, :5])
        out_high = torch.relu(q_next[:, :5] - self.soft_arm_limits[:, 1])
        r_jlim = -0.5 * torch.sum(out_low + out_high, dim=-1)

        reward = (
            r_jpos_coarse
            + r_jpos_fine
            + r_jvel
            + r_ee_pos
            + r_ee_ori
            + r_grip
            + r_act_rate
            + r_act_acc
            + r_act_l2
            + r_torque
            + r_jlim
        ) * self.dt

        # No early failure termination in Dofbot-Track-v0 (only finite-horizon time_out)
        term_prob = torch.zeros_like(reward)

        # 5. Update action history, advance frame/step counters, compute next observations
        self.act_hist = torch.cat([self.act_hist[:, 1:], act.unsqueeze(1)], dim=1)
        self.ep_step = self.ep_step + 1
        self.frame_idx = (self.frame_idx + 1).clamp(max=self.traj_len - 1)
        next_obs = self._build_observations(update_histories=True)

        arm_err_deg = torch.rad2deg(torch.mean(torch.abs(q_next[:, :5] - q_des_rew[:, :5]), dim=-1))
        grip_err_deg = torch.rad2deg(torch.abs(q_next[:, 5] - q_des_rew[:, 5]))
        ee_err_m = torch.sqrt(ee_err_sq + 1e-12)
        metrics = {
            "joint_err_deg": arm_err_deg.mean().detach(),
            "gripper_err_deg": grip_err_deg.mean().detach(),
            "err_mm": (ee_err_m * 1000.0).mean().detach(),
            "ori_err_deg": torch.rad2deg(ori_angle).mean().detach(),
            "in_1cm": (ee_err_m < 0.01).float().mean().detach(),
            "in_2deg": (arm_err_deg < 2.0).float().mean().detach(),
        }
        return next_obs, reward, term_prob, metrics


# ---------------------------------------------------------------------------
# Legacy 5-DOF standalone synthetic-trajectory WM env (kept fixed for compatibility)
# ---------------------------------------------------------------------------


class TrajectoryBank:
    """Pre-sampled bank of reference trajectories stored as GPU tensors."""

    def __init__(self, pos: torch.Tensor, vel: torch.Tensor) -> None:
        self.pos = pos
        self.vel = vel
        self.num_trajs = int(pos.shape[0])
        self.num_steps = int(pos.shape[1])

    @classmethod
    def from_generator(
        cls,
        traj_gen: TrajectoryGenerator,
        num_trajs: int,
        dt: float,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> TrajectoryBank:
        rng = np.random.default_rng(seed)
        max_steps = max(2, int(round(traj_gen.duration / dt)) + 1)
        t_grid = np.arange(max_steps, dtype=np.float64) * dt

        pos_list: list[np.ndarray] = []
        vel_list: list[np.ndarray] = []
        for _ in range(num_trajs):
            traj = traj_gen.sample(rng)
            pts = traj.sample_positions(t_grid)
            vels = np.stack([traj.vel(float(t)) for t in t_grid], axis=0)
            pos_list.append(pts.astype(np.float32))
            vel_list.append(vels.astype(np.float32))

        pos_t = torch.as_tensor(np.stack(pos_list, axis=0), dtype=torch.float32, device=device)
        vel_t = torch.as_tensor(np.stack(vel_list, axis=0), dtype=torch.float32, device=device)
        return cls(pos=pos_t, vel=vel_t)


class WorldModelTrackEnv:
    """Legacy 5-DOF synthetic-trajectory differentiable World Model environment (fixed)."""

    def __init__(
        self,
        dynamics: SuperMimicDynamics,
        diff_fk: DofbotDiffFK,
        traj_bank: TrajectoryBank,
        ctrl_low: np.ndarray | torch.Tensor,
        ctrl_high: np.ndarray | torch.Tensor,
        control_mode: str = "delta_pos",
        max_delta_q: float = 0.08,
        preview_steps: tuple[int, ...] | list[int] = (1, 2, 4, 8),
        reward_weights: dict[str, float] | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.dynamics = dynamics
        self.diff_fk = diff_fk
        self.traj_bank = traj_bank
        self.device = torch.device(device)

        self.nq = dynamics.representation.num_joints
        self.nu = dynamics.num_actions
        self.dt = dynamics.representation.dt
        self.control_mode = str(control_mode)
        self.max_delta_q = float(max_delta_q)
        self.preview_offsets = torch.as_tensor(
            [int(k) for k in preview_steps], dtype=torch.long, device=self.device
        )

        self.ctrl_low = torch.as_tensor(ctrl_low, dtype=torch.float32, device=self.device)
        self.ctrl_high = torch.as_tensor(ctrl_high, dtype=torch.float32, device=self.device)
        self.q_mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        self.q_half = 0.5 * (self.ctrl_high - self.ctrl_low)

        self.reward_weights = dict(DEFAULT_REWARD_WEIGHTS)
        if reward_weights:
            self.reward_weights.update({k: float(v) for k, v in reward_weights.items()})

        self.max_step_reward = (
            max(0.0, self.reward_weights["track_coarse"])
            + max(0.0, self.reward_weights["track_fine"])
        )
        self.obs_dim = (
            self.nq + self.nq + 3 + 3 + 3 + 3 + 3 * len(preview_steps) + self.nu
        )

        self.state: torch.Tensor
        self.ctrl_target: torch.Tensor
        self.prev_action: torch.Tensor
        self.traj_idx: torch.Tensor
        self.step_idx: torch.Tensor
        self.sim_ctx: torch.Tensor | None = None

    def reset(self, start_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        self.state = start_batch["state"].to(self.device).detach()
        B = self.state.shape[0]

        # Fixed off-by-one: prefer pre-step prev_ctrl_target rather than post-step ctrl_cmd
        if "prev_ctrl_target" in start_batch:
            self.ctrl_target = start_batch["prev_ctrl_target"].to(self.device).detach()
        else:
            q, _ = self.dynamics.representation.split_state(self.state)
            self.ctrl_target = q.clone()

        if "prev_action" in start_batch:
            self.prev_action = start_batch["prev_action"].to(self.device).detach()
        else:
            self.prev_action = torch.zeros((B, self.nu), dtype=torch.float32, device=self.device)

        self.sim_ctx = (
            start_batch["sim_ctx"].to(self.device).detach()
            if "sim_ctx" in start_batch and self.dynamics.sim_ctx_dim > 0
            else None
        )

        max_start = max(1, self.traj_bank.num_steps - 2)
        if "step_idx" in start_batch and "traj_idx" in start_batch:
            self.traj_idx = start_batch["traj_idx"].to(self.device, dtype=torch.long) % self.traj_bank.num_trajs
            self.step_idx = start_batch["step_idx"].to(self.device, dtype=torch.long).clamp(0, max_start)
        else:
            self.traj_idx = torch.randint(0, self.traj_bank.num_trajs, (B,), device=self.device)
            self.step_idx = torch.randint(0, max_start, (B,), device=self.device)

        return self.get_observations()

    def _ref_pos_vel(self, step_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_clamped = step_idx.clamp(0, self.traj_bank.num_steps - 1)
        return self.traj_bank.pos[self.traj_idx, t_clamped], self.traj_bank.vel[self.traj_idx, t_clamped]

    def get_observations(self) -> torch.Tensor:
        q, qd = self.dynamics.representation.split_state(self.state)
        q_norm = (q - self.q_mid) / self.q_half
        qd_scaled = torch.clamp(qd / 5.0, -5.0, 5.0)
        ee_pos, ee_vel = self.diff_fk(q, qd)
        assert ee_vel is not None

        p_ref, v_ref = self._ref_pos_vel(self.step_idx)
        pos_err = p_ref - ee_pos
        preview_t = (self.step_idx[:, None] + self.preview_offsets[None, :]).clamp(
            0, self.traj_bank.num_steps - 1
        )
        preview_pts = self.traj_bank.pos[self.traj_idx[:, None], preview_t]
        preview_errs = (preview_pts - ee_pos[:, None, :]).reshape(q.shape[0], -1)

        return torch.cat(
            [q_norm, qd_scaled, ee_pos, ee_vel, pos_err, v_ref, preview_errs, self.prev_action],
            dim=-1,
        )

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = torch.clamp(action, -1.0, 1.0)
        q_curr, _ = self.dynamics.representation.split_state(self.state)

        if self.control_mode == "delta_pos":
            q_cmd = self.ctrl_target + act * self.max_delta_q
            q_cmd = torch.clamp(q_cmd, q_curr - 0.35, q_curr + 0.35)
            q_cmd = torch.clamp(q_cmd, self.ctrl_low, self.ctrl_high)
        else:
            q_cmd = self.q_mid + act * self.q_half
            q_cmd = torch.clamp(q_cmd, self.ctrl_low, self.ctrl_high)

        self.ctrl_target = q_cmd
        self.state = self.dynamics(self.state, q_cmd, self.sim_ctx)

        self.step_idx = (self.step_idx + 1).clamp(max=self.traj_bank.num_steps - 1)
        q_next, qd_next = self.dynamics.representation.split_state(self.state)
        ee_pos, ee_vel = self.diff_fk(q_next, qd_next)
        assert ee_vel is not None

        p_ref, v_ref = self._ref_pos_vel(self.step_idx)
        err_m = torch.sqrt(torch.sum((p_ref - ee_pos) ** 2, dim=-1) + 1e-10)
        vel_err = torch.sqrt(torch.sum((v_ref - ee_vel) ** 2, dim=-1) + 1e-10)
        q_norm = (q_next - self.q_mid) / self.q_half
        limit_excess = torch.relu(torch.abs(q_norm) - 0.92)

        w = self.reward_weights
        reward = (
            w["track_coarse"] * torch.exp(-w["track_coarse_k"] * err_m)
            + w["track_fine"] * torch.exp(-w["track_fine_k"] * err_m)
            + w["pos_l2"] * err_m
            + w["vel_err"] * vel_err
            + w["action_l2"] * torch.sum(act * act, dim=-1)
            + w["action_rate"] * torch.sum((act - self.prev_action) ** 2, dim=-1)
            + w["joint_limit"] * torch.sum(limit_excess**2, dim=-1)
        )
        term_prob = torch.zeros_like(reward)

        self.prev_action = act
        next_obs = self.get_observations()
        metrics = {
            "err_mm": (err_m * 1000.0).mean().detach(),
            "in_1cm": (err_m < 0.01).float().mean().detach(),
            "in_2cm": (err_m < 0.02).float().mean().detach(),
        }
        return next_obs, reward, term_prob, metrics
