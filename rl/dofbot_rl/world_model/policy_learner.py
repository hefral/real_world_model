"""Analytic-gradient BPTT & Asymmetric Actor-Critic policy learners using a differentiable world model.

Faithfully extracted and adapted from HybridRobotics/supermimic
(src/supermimic/learners/policy_learner.py, Apache-2.0):
  - Freezes the learned world model (``dynamics``) during policy updates while keeping
    input/state gradient flow open.
  - Rolls out the deterministic actor inside the differentiable GPU WorldModelEnv for
    ``horizon`` steps (default H=32, matching SuperMimic).
  - Supports asymmetric observations ``(actor_obs, critic_obs)`` as well as symmetric ``obs``.
  - Backpropagates analytic gradients directly from imagined tracking rewards and Critic
    bootstrap through the differentiable world model to policy parameters.
  - Guards differentiable survival masking against negative-reward "suicide gradients".
  - Uses SuperMimic's stability recipe: Adam ``beta2=0.95``, Muon on hidden MLP weights,
    grad norm clipping (1.0), and elementwise grad clipping (0.1).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from dofbot_rl.world_model.dynamics import EmpiricalNormalization, build_mlp
from dofbot_rl.world_model.wm_learner import build_supermimic_optimizers, optimize_step


def _unpack_obs(obs: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(obs, tuple):
        return obs[0], obs[1]
    return obs, obs


class WorldModelActor(nn.Module):
    """Deterministic tanh-bounded tracking policy with running obs normalization."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256),
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.obs_normalizer = EmpiricalNormalization(self.obs_dim)
        self.net = build_mlp(self.obs_dim, hidden_dims, self.action_dim)

    @torch.no_grad()
    def update_normalization(self, obs: torch.Tensor) -> None:
        self.obs_normalizer.train()
        self.obs_normalizer.update(obs)
        self.obs_normalizer.eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(self.obs_normalizer(obs)))


class WorldModelCritic(nn.Module):
    """State value network V(s) for bootstrapping beyond the BPTT horizon."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256),
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.obs_normalizer = EmpiricalNormalization(self.obs_dim)
        self.net = build_mlp(self.obs_dim, hidden_dims, 1)

    @torch.no_grad()
    def update_normalization(self, obs: torch.Tensor) -> None:
        self.obs_normalizer.train()
        self.obs_normalizer.update(obs)
        self.obs_normalizer.eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.obs_normalizer(obs))


def gae_returns(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """SuperMimic GAE returns ``A_t + V(s_t)`` for a time-major rollout ``(H, B, 1)``.

    Soft done ``p_t in [0, 1]`` discounts the next state by ``(1 - p_t) * gamma``.
    """
    returns = torch.empty_like(values)
    advantage = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(values.shape[0])):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + not_done * gamma * next_value - values[t]
        advantage = delta + not_done * gamma * lam * advantage
        returns[t] = advantage + values[t]
        next_value = values[t]
    return returns


@dataclass
class BpttPolicyLearnerCfg:
    lr: float = 3e-4
    num_batches: int = 4
    batch_size: int = 2048
    horizon: int = 32
    delay_flush_steps: int = 6      # Extra detached-action physics steps to flush delayed commands
    gamma: float = 0.99
    lam: float = 0.95
    survival_masking: bool = False  # Enable only when real env has early termination
    beta2: float = 0.95             # SuperMimic: faster Adam EMA recovery after grad spikes
    max_grad_norm: float = 1.0
    grad_clip_value: float = 0.1
    use_muon: bool = True
    use_critic: bool = True
    critic_epochs: int = 5
    critic_minibatches: int = 4


class BpttPolicyLearner:
    """Policy learner using direct short-horizon BPTT through the frozen world model."""

    def __init__(
        self,
        actor: WorldModelActor,
        wm_env: Any,
        cfg: BpttPolicyLearnerCfg,
    ) -> None:
        self.actor = actor
        self.wm_env = wm_env
        self.cfg = cfg
        self.actor_params = list(actor.parameters())
        self.actor_optimizers = build_supermimic_optimizers(
            [actor],
            lr=cfg.lr,
            betas=(0.9, cfg.beta2),
            use_muon=cfg.use_muon,
        )

    def set_lr(self, lr: float) -> None:
        """Update learning rate across actor optimizer parameter groups."""
        lr_f = float(lr)
        for opt in self.actor_optimizers:
            for pg in opt.param_groups:
                pg["lr"] = lr_f

    def update(self, starts: Iterable[dict[str, torch.Tensor]]) -> dict[str, float]:
        self.actor.train()
        # Freeze dynamics weights while keeping input/state gradient path open
        self.wm_env.dynamics.eval()
        for p in self.wm_env.dynamics.parameters():
            p.requires_grad_(False)

        totals: dict[str, float] = {}
        count = 0
        for start in starts:
            batch_logs = self._train_batch(start)
            for k, v in batch_logs.items():
                totals[k] = totals.get(k, 0.0) + v
            count += 1

        if count == 0:
            return {}
        return {k: v / count for k, v in totals.items()}

    def _train_batch(self, start: dict[str, torch.Tensor]) -> dict[str, float]:
        cfg = self.cfg
        actor_obs, critic_obs = _unpack_obs(self.wm_env.reset(start))

        B = actor_obs.shape[0]
        device = actor_obs.device
        ret = torch.zeros(B, device=device, dtype=torch.float32)
        survival = torch.ones(B, device=device, dtype=torch.float32)
        term_prob = torch.zeros(B, device=device, dtype=torch.float32)

        rollout_critic_obs: list[torch.Tensor] = []
        rollout_rew: list[torch.Tensor] = []
        rollout_done: list[torch.Tensor] = []
        metric_accum: dict[str, list[torch.Tensor]] = {}

        last_action = torch.zeros((B, self.actor.action_dim), device=device, dtype=torch.float32)
        for t in range(cfg.horizon):
            action = self.actor(actor_obs)
            last_action = action
            next_obs, reward, term_prob, metrics = self.wm_env.step(action)
            next_actor_obs, next_critic_obs = _unpack_obs(next_obs)

            rollout_critic_obs.append(critic_obs.detach())
            rollout_rew.append(reward.detach())
            rollout_done.append(term_prob.detach())
            for mk, mv in metrics.items():
                metric_accum.setdefault(mk, []).append(mv)

            # Prevent negative penalties from creating a "suicide gradient" through survival
            if cfg.survival_masking:
                surv_eff = torch.where(reward >= 0.0, survival, survival.detach())
                ret = ret + (cfg.gamma**t) * surv_eff * reward
                survival = survival * (1.0 - term_prob)
            else:
                ret = ret + (cfg.gamma**t) * reward

            actor_obs, critic_obs = next_actor_obs, next_critic_obs

        # Save exact s_H for GAE critic targets before running the delay-flush tail
        gae_last_obs = critic_obs.detach()

        # Delay-flush tail: flush remaining actions already inside the actuator delay queue
        # using detached actions (zero action penalty) so late-horizon actions receive their
        # true tracking gradients instead of only smoothness penalties.
        flush_steps = max(0, int(cfg.delay_flush_steps))
        total_steps = cfg.horizon + flush_steps
        for k in range(flush_steps):
            t_idx = cfg.horizon + k
            detached_act = last_action.detach()
            try:
                next_obs, reward, term_prob, _ = self.wm_env.step(
                    detached_act, include_action_penalties=False
                )
            except TypeError:
                next_obs, reward, term_prob, _ = self.wm_env.step(detached_act)
            next_actor_obs, next_critic_obs = _unpack_obs(next_obs)

            if cfg.survival_masking:
                surv_eff = torch.where(reward >= 0.0, survival, survival.detach())
                ret = ret + (cfg.gamma**t_idx) * surv_eff * reward
                survival = survival * (1.0 - term_prob)
            else:
                ret = ret + (cfg.gamma**t_idx) * reward

            actor_obs, critic_obs = next_actor_obs, next_critic_obs

        ret = ret + self._bootstrap(critic_obs, survival, term_prob, horizon_steps=total_steps)
        loss = -ret.mean()

        grad_norm = optimize_step(
            self.actor_optimizers,
            loss,
            self.actor_params,
            max_norm=cfg.max_grad_norm,
            clip_value=cfg.grad_clip_value,
        )

        logs: dict[str, float] = {
            "imagined_return": float(ret.mean().detach().item()),
            "imagined_step_reward": float(torch.stack(rollout_rew).mean().item()),
            "actor_grad_norm": float(grad_norm.item()),
        }
        for mk, mvals in metric_accum.items():
            logs[f"imagined_{mk}"] = float(torch.stack(mvals).mean().item())

        logs.update(
            self._fit_critic(
                rollout_critic_obs, rollout_rew, rollout_done, gae_last_obs
            )
        )
        return logs

    def _bootstrap(
        self,
        obs: torch.Tensor,
        survival: torch.Tensor,
        term_prob: torch.Tensor,
        horizon_steps: int | None = None,
    ) -> torch.Tensor | float:
        del obs, survival, term_prob, horizon_steps
        return 0.0

    def _fit_critic(
        self,
        rollout_obs: list[torch.Tensor],
        rollout_rew: list[torch.Tensor],
        rollout_done: list[torch.Tensor],
        last_obs: torch.Tensor,
    ) -> dict[str, float]:
        del rollout_obs, rollout_rew, rollout_done, last_obs
        return {}


class ActorCriticPolicyLearner(BpttPolicyLearner):
    """SuperMimic Asymmetric Actor-Critic BPTT learner with GAE Critic bootstrapping."""

    def __init__(
        self,
        actor: WorldModelActor,
        critic: WorldModelCritic,
        wm_env: Any,
        cfg: BpttPolicyLearnerCfg,
    ) -> None:
        super().__init__(actor, wm_env, cfg)
        self.critic = critic
        self.critic_params = list(critic.parameters())
        self.critic_optimizers = build_supermimic_optimizers(
            [critic], lr=cfg.lr, betas=(0.9, cfg.beta2), use_muon=cfg.use_muon
        )
        self._v_max = float(wm_env.max_step_reward) / max(1e-4, 1.0 - cfg.gamma)

    def set_lr(self, lr: float) -> None:
        """Update learning rate across both actor and critic optimizer parameter groups."""
        super().set_lr(lr)
        lr_f = float(lr)
        for opt in self.critic_optimizers:
            for pg in opt.param_groups:
                pg["lr"] = lr_f

    def _bootstrap(
        self,
        obs: torch.Tensor,
        survival: torch.Tensor,
        term_prob: torch.Tensor,
        horizon_steps: int | None = None,
    ) -> torch.Tensor:
        self.critic.eval()
        for p in self.critic_params:
            p.requires_grad_(False)
        value = self.critic(obs).clamp(max=self._v_max).squeeze(-1)
        if self.cfg.survival_masking:
            alive = torch.where(value >= 0.0, survival, survival.detach())
        else:
            alive = 1.0 - term_prob.detach()
        h = self.cfg.horizon if horizon_steps is None else int(horizon_steps)
        return (self.cfg.gamma**h) * value * alive

    def _fit_critic(
        self,
        rollout_obs: list[torch.Tensor],
        rollout_rew: list[torch.Tensor],
        rollout_done: list[torch.Tensor],
        last_obs: torch.Tensor,
    ) -> dict[str, float]:
        obs_seq = torch.stack(rollout_obs, dim=0)            # (H, B, critic_obs_dim)
        rew_seq = torch.stack(rollout_rew, dim=0).unsqueeze(-1)
        done_seq = torch.stack(rollout_done, dim=0).unsqueeze(-1)

        try:
            with torch.no_grad():
                values = self.critic(obs_seq)
                last_value = self.critic(last_obs)
                returns = gae_returns(
                    values=values,
                    last_value=last_value,
                    rewards=rew_seq,
                    dones=done_seq,
                    gamma=self.cfg.gamma,
                    lam=self.cfg.lam,
                ).clamp(max=self._v_max)

            flat_obs = obs_seq.reshape(-1, obs_seq.shape[-1])
            flat_ret = returns.reshape(-1, 1)
            n_mb = max(1, int(self.cfg.critic_minibatches))
            usable = (flat_ret.shape[0] // n_mb) * n_mb
            if usable == 0:
                return {}

            for p in self.critic_params:
                p.requires_grad_(True)
            self.critic.train()

            losses: list[float] = []
            for _ in range(int(self.cfg.critic_epochs)):
                perm = torch.randperm(flat_ret.shape[0], device=flat_ret.device)[:usable]
                for idx in perm.view(n_mb, -1):
                    pred_v = self.critic(flat_obs[idx])
                    loss = ((flat_ret[idx] - pred_v) ** 2).mean()
                    optimize_step(
                        self.critic_optimizers,
                        loss,
                        self.critic_params,
                        max_norm=self.cfg.max_grad_norm,
                    )
                    losses.append(float(loss.detach().item()))

            return {"critic_loss": float(sum(losses) / max(1, len(losses)))}
        finally:
            for p in self.critic_params:
                p.requires_grad_(True)
