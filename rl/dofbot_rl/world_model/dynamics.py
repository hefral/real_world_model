"""Differentiable joint-space dynamics model extracted from SuperMimic.

Faithfully preserves SuperMimic's key architectural components
(HybridRobotics/supermimic, src/supermimic/models.py & representations.py, Apache-2.0):
  1. Running empirical input normalization for states and processed commands.
  2. Pre-LayerNorm GELU MLP: ``Linear -> LayerNorm -> GELU -> ... -> Linear``.
  3. Acceleration-level delta prediction (``delta_qd``) with exact semi-implicit
     substep composition integration:
       next_qd = qd + delta_qd
       next_q  = q + (qd + c * delta_qd) * dt,   c = (decimation + 1) / (2 * decimation)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EmpiricalNormalization(nn.Module):
    """Running mean/std normalizer updated from collected real-sim transitions."""

    def __init__(self, dim: int, eps: float = 1e-4, max_count: float = 1e8) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.max_count = float(max_count)

        self.register_buffer("_mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("_var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("_std", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("_count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Update running statistics using Chan's parallel variance formula."""
        if not self.training or x.numel() == 0:
            return
        flat = x.detach().reshape(-1, self.dim).to(dtype=torch.float64)
        batch_count = float(flat.shape[0])
        if batch_count < 1:
            return

        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)

        old_count = float(self._count.item())
        if old_count < 1.0:
            new_mean = batch_mean
            new_var = batch_var
            new_count = batch_count
        else:
            total = min(old_count + batch_count, self.max_count)
            eff_old = total - batch_count
            delta = batch_mean - self._mean.to(torch.float64)
            new_mean = self._mean.to(torch.float64) + delta * (batch_count / total)
            m_a = self._var.to(torch.float64) * eff_old
            m_b = batch_var * batch_count
            m2 = m_a + m_b + (delta**2) * (eff_old * batch_count / total)
            new_var = m2 / total
            new_count = total

        self._mean.copy_(new_mean.to(torch.float32))
        self._var.copy_(new_var.clamp(min=self.eps**2).to(torch.float32))
        self._std.copy_(torch.sqrt(self._var))
        self._count.fill_(new_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)


def build_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...] | list[int],
    output_dim: int,
) -> nn.Sequential:
    """SuperMimic MLP block: ``input_dim -> (Linear -> LayerNorm -> GELU)* -> Linear``."""
    layers: list[nn.Module] = []
    curr = int(input_dim)
    for h in hidden_dims:
        h_int = int(h)
        layers.extend([nn.Linear(curr, h_int), nn.LayerNorm(h_int), nn.GELU()])
        curr = h_int
    layers.append(nn.Linear(curr, int(output_dim)))
    return nn.Sequential(*layers)


class ArmGenCoordRepresentation(nn.Module):
    """Fixed-base generalized-coordinate representation for a serial manipulator.

    State layout: ``state = [q (nq), qd (nq)]``
    Prediction  : ``delta_qd (nq)`` (acceleration-level joint velocity change over dt)
    """

    def __init__(
        self,
        num_joints: int,
        dt: float,
        decimation: int,
    ) -> None:
        super().__init__()
        self.num_joints = int(num_joints)
        self.state_dim = 2 * self.num_joints
        self.prediction_dim = self.num_joints
        self.dt = float(dt)
        self.decimation = int(decimation)
        # Exact semi-implicit composition of `decimation` substeps under constant accel
        self.substep_coeff = (self.decimation + 1.0) / (2.0 * self.decimation)

    def split_state(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.num_joints
        return state[..., :n], state[..., n : 2 * n]

    def apply_prediction(
        self,
        curr_state: torch.Tensor,
        delta_qd: torch.Tensor,
    ) -> torch.Tensor:
        """Semi-implicit joint-space integration guaranteeing kinematic consistency."""
        q, qd = self.split_state(curr_state)
        next_qd = qd + delta_qd
        next_q = q + (qd + self.substep_coeff * delta_qd) * self.dt
        return torch.cat([next_q, next_qd], dim=-1)


class SuperMimicDynamics(nn.Module):
    """Differentiable forward dynamics model: ``(state, ctrl_cmd, sim_ctx) -> next_state``.

    Takes the joint state ``[q, qd]`` and the processed position servo command
    ``ctrl_cmd`` (the exact target sent to MuJoCo ``data.ctrl``), normalizes both,
    predicts ``delta_qd``, and semi-implicitly integrates ``[next_q, next_qd]``.
    """

    def __init__(
        self,
        representation: ArmGenCoordRepresentation,
        num_actions: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 512, 512),
        sim_ctx_dim: int = 0,
        use_bf16: bool = True,
        sim_ctx_noise_std: float = 0.10,
    ) -> None:
        super().__init__()
        self.representation = representation
        self.state_dim = representation.state_dim
        self.num_actions = int(num_actions)
        self.sim_ctx_dim = int(sim_ctx_dim)
        self.use_bf16 = bool(use_bf16)
        self.sim_ctx_noise_std = float(sim_ctx_noise_std)

        self.state_normalizer = EmpiricalNormalization(self.state_dim)
        self.action_normalizer = EmpiricalNormalization(self.num_actions)
        self.sim_ctx_normalizer: EmpiricalNormalization | None = (
            EmpiricalNormalization(self.sim_ctx_dim) if self.sim_ctx_dim > 0 else None
        )

        self.mlp = build_mlp(
            input_dim=self.state_dim + self.num_actions + self.sim_ctx_dim,
            hidden_dims=hidden_dims,
            output_dim=representation.prediction_dim,
        )

    def normalizers(self) -> list[EmpiricalNormalization]:
        norms = [self.state_normalizer, self.action_normalizer]
        if self.sim_ctx_normalizer is not None:
            norms.append(self.sim_ctx_normalizer)
        return norms

    def forward(
        self,
        state: torch.Tensor,
        ctrl_cmd: torch.Tensor,
        sim_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s_norm = self.state_normalizer(state)
        a_norm = self.action_normalizer(ctrl_cmd)
        if self.sim_ctx_dim > 0:
            if sim_ctx is None:
                raise ValueError("sim_ctx must be provided when sim_ctx_dim > 0.")
            assert self.sim_ctx_normalizer is not None
            c_norm = self.sim_ctx_normalizer(sim_ctx)
            # Prevent memorizing static startup env IDs by adding small noise during WM training
            if self.training and self.sim_ctx_noise_std > 0.0:
                c_norm = c_norm + torch.randn_like(c_norm) * self.sim_ctx_noise_std
            x = torch.cat([s_norm, a_norm, c_norm], dim=-1)
        else:
            x = torch.cat([s_norm, a_norm], dim=-1)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(self.use_bf16 and x.is_cuda)):
            delta_qd = self.mlp(x).float()

        return self.representation.apply_prediction(state, delta_qd)

    def rollout(
        self,
        init_state: torch.Tensor,
        ctrl_cmds: torch.Tensor,
        sim_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressive multi-step rollout over ``ctrl_cmds`` of shape ``(B, H, nu)``.

        Returns predicted states of shape ``(B, H, state_dim)``.
        """
        state = init_state
        preds: list[torch.Tensor] = []
        for k in range(ctrl_cmds.shape[1]):
            ctx_k = sim_ctx[:, k] if (sim_ctx is not None and sim_ctx.ndim == 3) else sim_ctx
            state = self.forward(state, ctrl_cmds[:, k], ctx_k)
            preds.append(state)
        return torch.stack(preds, dim=1)
