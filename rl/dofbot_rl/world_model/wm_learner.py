"""Supervised autoregressive World Model learner with Bryson's Rule weighting & Ratio scheduler.

Adapted from HybridRobotics/supermimic
(src/supermimic/learners/wm_learner.py, learner_utils.py & supermimic_runner.py, Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn

from dofbot_rl.world_model.dynamics import SuperMimicDynamics
from dofbot_rl.world_model.kinematics import DofbotDiffFK


class Ratio:
    """SuperMimic / DreamerV3 replay-ratio update scheduler.

    Given ``ratio`` = (updates per collected environment step), calling ``ratio(step)``
    with the monotonically increasing step counter returns the exact integer number of
    update rounds due so the long-run update-to-data ratio stays fixed.
    """

    def __init__(self, ratio: float, pretrain_steps: int = 0) -> None:
        self._ratio = float(ratio)
        self._pretrain = int(pretrain_steps)
        self._prev: int | None = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self._ratio <= 0.0:
            return 0
        if self._prev is None:
            self._prev = step
            return self._pretrain
        repeats = int((step - self._prev) * self._ratio)
        if repeats > 0:
            self._prev += int(repeats / self._ratio)
        return repeats


def build_supermimic_optimizers(
    modules: Sequence[nn.Module],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    use_muon: bool = True,
) -> list[torch.optim.Optimizer]:
    """SuperMimic optimizer recipe: Muon on hidden MLP Linear weights + Adam on rest.

    Falls back cleanly to Adam if Muon is disabled or unavailable on the target device.
    """
    hidden: list[torch.nn.Parameter] = []
    if use_muon and hasattr(torch.optim, "Muon"):
        for module in modules:
            for seq in module.modules():
                if isinstance(seq, nn.Sequential):
                    linears = [m for m in seq if isinstance(m, nn.Linear)]
                    for lin in linears[1:-1]:
                        if lin.weight.ndim == 2:
                            hidden.append(lin.weight)

    hidden_ids = {id(p) for p in hidden}
    rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]

    optimizers: list[torch.optim.Optimizer] = []
    if rest:
        optimizers.append(torch.optim.Adam(rest, lr=float(lr), betas=betas))
    if hidden:
        optimizers.append(
            torch.optim.Muon(hidden, lr=float(lr), adjust_lr_fn="match_rms_adamw")
        )
    return optimizers


def optimize_step(
    optimizers: Sequence[torch.optim.Optimizer],
    loss: torch.Tensor,
    params: Iterable[torch.Tensor],
    max_norm: float = 1.0,
    clip_value: float = 0.0,
) -> torch.Tensor:
    """One gradient update: zero_grad -> backward -> norm/value clip -> step."""
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
    if clip_value > 0.0:
        torch.nn.utils.clip_grad_value_(params, clip_value)
    for opt in optimizers:
        opt.step()
    return grad_norm.detach()


def _quat_geodesic_sin_half(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    """Differentiable 3D orientation residual vector (2 * sign(w) * vec(q_gt * q_pred^-1))."""
    w1, x1, y1, z1 = q_gt.unbind(-1)
    w2, x2, y2, z2 = q_pred.unbind(-1)
    # q_err = q_gt * conj(q_pred)
    ew = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2
    ex = -w1 * x2 + x1 * w2 - y1 * z2 + z1 * y2
    ey = -w1 * y2 + x1 * z2 + y1 * w2 - z1 * x2
    ez = -w1 * z2 - x1 * y2 + y1 * x2 + z1 * w2
    sign = torch.where(ew < 0.0, -1.0, 1.0)
    return 2.0 * sign.unsqueeze(-1) * torch.stack([ex, ey, ez], dim=-1)


@dataclass
class WorldModelLearnerCfg:
    lr: float = 3e-4
    num_batches: int = 8
    batch_size: int = 2048
    horizon: int = 8
    use_muon: bool = True
    max_grad_norm: float = 1.0

    # Bryson's Rule nominal error scales (weight_i = 1 / nominal_error_i^2)
    nominal_error_joint_pos: float = 0.05    # rad (5 arm joints)
    nominal_error_gripper_pos: float = 0.05  # rad (S6 gripper; <=0 falls back to joint_pos)
    nominal_error_joint_vel: float = 1.50    # rad/s
    nominal_error_ee_pos: float = 0.005      # m (0 disables EE FK position supervision)
    nominal_error_ee_ori: float = 0.05       # rad (0 disables EE FK orientation supervision)


class WorldModelLearner:
    """Supervised multi-step autoregressive trainer for ``SuperMimicDynamics``."""

    def __init__(
        self,
        dynamics: SuperMimicDynamics,
        diff_fk: DofbotDiffFK | None,
        cfg: WorldModelLearnerCfg,
    ) -> None:
        self.dynamics = dynamics
        self.diff_fk = diff_fk
        self.cfg = cfg
        self._params = list(dynamics.parameters())
        self.optimizers = build_supermimic_optimizers(
            [dynamics], lr=cfg.lr, use_muon=cfg.use_muon
        )

        self.loss_weights: dict[str, float] = {
            "joint_pos": 1.0 / (cfg.nominal_error_joint_pos**2),
            "joint_vel": 1.0 / (cfg.nominal_error_joint_vel**2),
        }
        if dynamics.representation.num_joints >= 6 and cfg.nominal_error_gripper_pos > 0.0:
            self.loss_weights["gripper_pos"] = 1.0 / (cfg.nominal_error_gripper_pos**2)
        if diff_fk is not None and cfg.nominal_error_ee_pos > 0.0:
            self.loss_weights["ee_pos"] = 1.0 / (cfg.nominal_error_ee_pos**2)
        if diff_fk is not None and cfg.nominal_error_ee_ori > 0.0:
            self.loss_weights["ee_ori"] = 1.0 / (cfg.nominal_error_ee_ori**2)

    def set_lr(self, lr: float) -> None:
        """Update learning rate across all Adam & Muon parameter groups."""
        lr_f = float(lr)
        for opt in self.optimizers:
            for pg in opt.param_groups:
                pg["lr"] = lr_f

    @torch.no_grad()
    def update_normalization(
        self,
        states: torch.Tensor,
        ctrl_cmds: torch.Tensor,
        sim_ctx: torch.Tensor | None = None,
    ) -> None:
        """Update EmpiricalNormalization buffers from freshly collected sim transitions."""
        norms = self.dynamics.normalizers()
        for n in norms:
            n.train()
        self.dynamics.state_normalizer.update(states)
        self.dynamics.action_normalizer.update(ctrl_cmds)
        if sim_ctx is not None and self.dynamics.sim_ctx_normalizer is not None:
            self.dynamics.sim_ctx_normalizer.update(sim_ctx)
        for n in norms:
            n.eval()

    def _compute_losses(
        self,
        pred_states: torch.Tensor,
        gt_states: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Bryson's-rule channel-weighted MSE over multi-step autoregressive rollout."""
        pred_q, pred_qd = self.dynamics.representation.split_state(pred_states)
        gt_q, gt_qd = self.dynamics.representation.split_state(gt_states)

        blocks: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if "gripper_pos" in self.loss_weights and pred_q.shape[-1] >= 6:
            blocks["joint_pos"] = (pred_q[..., :5], gt_q[..., :5])
            blocks["gripper_pos"] = (pred_q[..., 5:6], gt_q[..., 5:6])
        else:
            blocks["joint_pos"] = (pred_q, gt_q)
        blocks["joint_vel"] = (pred_qd, gt_qd)

        need_pos = "ee_pos" in self.loss_weights
        need_ori = "ee_ori" in self.loss_weights
        if (need_pos or need_ori) and self.diff_fk is not None:
            pred_ee, _, pred_quat = self.diff_fk.forward_pose(pred_q)
            with torch.no_grad():
                gt_ee, _, gt_quat = self.diff_fk.forward_pose(gt_q)
            if need_pos:
                blocks["ee_pos"] = (pred_ee, gt_ee)
            if need_ori:
                ori_res = _quat_geodesic_sin_half(pred_quat, gt_quat)
                blocks["ee_ori"] = (ori_res, torch.zeros_like(ori_res))

        weighted_sum = pred_states.new_zeros(())
        total_width = 0.0
        group_mse: dict[str, torch.Tensor] = {}

        for name, (pred_b, gt_b) in blocks.items():
            mse = ((pred_b - gt_b) ** 2).mean()
            width = float(pred_b.shape[-1])
            weighted_sum = weighted_sum + mse * self.loss_weights[name] * width
            total_width += width
            group_mse[name] = mse.detach()

        loss_total = weighted_sum / total_width
        return loss_total, group_mse

    def update(self, batches: Iterable[dict[str, torch.Tensor]]) -> dict[str, float]:
        """Run supervised multi-step BPTT updates on sampled transition windows.

        Each batch dictionary expects:
          - ``state``    : (B, H, 2*nq) ground-truth joint [q, qd]
          - ``ctrl_cmd`` : (B, H, nu)   effective servo commands applied at each step
          - ``sim_ctx``  : optional (B, H, ctx_dim) or (B, ctx_dim)
        """
        self.dynamics.train()
        for p in self._params:
            p.requires_grad_(True)

        totals: dict[str, float] = {}
        count = 0

        for batch in batches:
            states = batch["state"]
            ctrl_cmds = batch["ctrl_cmd"]
            sim_ctx = batch.get("sim_ctx", None)

            # Roll out H-1 steps autoregressively starting from ground-truth states[:, 0]
            init_state = states[:, 0]
            cmds_in = ctrl_cmds[:, :-1]
            ctx_in = sim_ctx[:, :-1] if (sim_ctx is not None and sim_ctx.ndim == 3) else sim_ctx

            pred_states = self.dynamics.rollout(init_state, cmds_in, ctx_in)
            gt_next_states = states[:, 1:]

            loss, group_mse = self._compute_losses(pred_states, gt_next_states)
            grad_norm = optimize_step(
                self.optimizers,
                loss,
                self._params,
                max_norm=self.cfg.max_grad_norm,
            )

            step_stats = {
                "loss_total": float(loss.detach().item()),
                "grad_norm": float(grad_norm.item()),
                **{f"mse_{k}": float(v.item()) for k, v in group_mse.items()},
            }
            for k, v in step_stats.items():
                totals[k] = totals.get(k, 0.0) + v
            count += 1

        if count == 0:
            return {}
        return {k: v / count for k, v in totals.items()}

    @torch.no_grad()
    def evaluate_rollout(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Evaluate open-loop autoregressive prediction accuracy across the window."""
        self.dynamics.eval()
        states = batch["state"]
        ctrl_cmds = batch["ctrl_cmd"]
        sim_ctx = batch.get("sim_ctx", None)

        ctx_in = sim_ctx[:, :-1] if (sim_ctx is not None and sim_ctx.ndim == 3) else sim_ctx
        pred_states = self.dynamics.rollout(states[:, 0], ctrl_cmds[:, :-1], ctx_in)
        gt_states = states[:, 1:]

        pred_q, pred_qd = self.dynamics.representation.split_state(pred_states)
        gt_q, gt_qd = self.dynamics.representation.split_state(gt_states)

        q_err_deg = torch.rad2deg((pred_q - gt_q).abs())
        qd_err = (pred_qd - gt_qd).abs()
        n_steps = q_err_deg.shape[1]

        metrics: dict[str, float] = {
            "step1_q_mae_deg": float(q_err_deg[:, 0].mean().item()),
            "last_q_mae_deg": float(q_err_deg[:, -1].mean().item()),
            "mean_q_mae_deg": float(q_err_deg.mean().item()),
            "mean_qd_mae": float(qd_err.mean().item()),
        }
        if n_steps >= 4:
            metrics["step4_q_mae_deg"] = float(q_err_deg[:, 3].mean().item())
        if q_err_deg.shape[-1] >= 6:
            metrics["step1_arm_mae_deg"] = float(q_err_deg[:, 0, :5].mean().item())
            metrics["last_arm_mae_deg"] = float(q_err_deg[:, -1, :5].mean().item())
            metrics["step1_s6_mae_deg"] = float(q_err_deg[:, 0, 5].mean().item())
            metrics["last_s6_mae_deg"] = float(q_err_deg[:, -1, 5].mean().item())

        if self.diff_fk is not None:
            pred_ee, _, pred_quat = self.diff_fk.forward_pose(pred_q)
            gt_ee, _, gt_quat = self.diff_fk.forward_pose(gt_q)
            ee_err_mm = torch.linalg.norm(pred_ee - gt_ee, dim=-1) * 1000.0
            ori_vec = _quat_geodesic_sin_half(pred_quat, gt_quat)
            ori_deg = torch.rad2deg(
                2.0 * torch.asin(torch.clamp(0.5 * torch.linalg.norm(ori_vec, dim=-1), 0.0, 1.0))
            )
            metrics["step1_ee_mm"] = float(ee_err_mm[:, 0].mean().item())
            metrics["last_ee_mm"] = float(ee_err_mm[:, -1].mean().item())
            metrics["mean_ee_mm"] = float(ee_err_mm.mean().item())
            if n_steps >= 4:
                metrics["step4_ee_mm"] = float(ee_err_mm[:, 3].mean().item())
            metrics["step1_ori_deg"] = float(ori_deg[:, 0].mean().item())
            metrics["last_ori_deg"] = float(ori_deg[:, -1].mean().item())
            metrics["mean_ori_deg"] = float(ori_deg.mean().item())
        return metrics
