"""Episode-aware circular trajectory replay buffer.

Adapted from HybridRobotics/supermimic (src/supermimic/replay_buffer.py, Apache-2.0)
for standalone pure-PyTorch usage without external TensorDict dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class FieldSpec:
    """Schema specification for one buffer channel."""

    dim: int | tuple[int, ...] = 0  # 0 = scalar; >0 = 1D vector; tuple = multi-dim trailing shape
    dtype: torch.dtype = torch.float32

    def shape(self, num_envs: int, buffer_size: int) -> tuple[int, ...]:
        if isinstance(self.dim, tuple):
            return (num_envs, buffer_size, *self.dim)
        return (num_envs, buffer_size, self.dim) if self.dim > 0 else (num_envs, buffer_size)


class TrajectoryReplayBuffer:
    """Per-env circular buffer with episode-boundary-safe multi-step window sampling."""

    def __init__(
        self,
        schema: dict[str, FieldSpec],
        buffer_size: int,
        num_envs: int,
        device: str | torch.device = "cpu",
    ) -> None:
        if not {"terminated", "truncated"} <= schema.keys():
            raise ValueError("ReplayBuffer schema must include 'terminated' and 'truncated'.")
        self.schema = dict(schema)
        self.buffer_size = int(buffer_size)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self._step = 0
        self.num_transitions = 0

        self._storage: dict[str, torch.Tensor] = {
            name: torch.zeros(
                spec.shape(self.num_envs, self.buffer_size),
                dtype=spec.dtype,
                device=self.device,
            )
            for name, spec in self.schema.items()
        }

    @property
    def total_samples(self) -> int:
        return self.num_transitions * self.num_envs

    def insert(self, step_data: dict[str, torch.Tensor]) -> None:
        """Insert one vectorized transition step of shape ``(num_envs, ...)``."""
        if set(step_data.keys()) != set(self._storage.keys()):
            missing = set(self._storage.keys()) - set(step_data.keys())
            extra = set(step_data.keys()) - set(self._storage.keys())
            raise ValueError(f"Buffer schema mismatch: missing={missing}, extra={extra}")

        for name, tensor in step_data.items():
            t = tensor.to(device=self.device, dtype=self._storage[name].dtype)
            if t.shape[0] != self.num_envs:
                raise ValueError(f"Field '{name}' expected leading dim {self.num_envs}, got {t.shape}")
            self._storage[name][:, self._step] = t

        self._step = (self._step + 1) % self.buffer_size
        self.num_transitions = min(self.buffer_size, self.num_transitions + 1)

    def sample_windows(self, sequence_length: int, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample ``batch_size`` contiguous windows of length ``sequence_length``
        that NEVER cross a ``terminated`` or ``truncated`` episode boundary.

        Uses the exact age-space cumulative-done predicate from SuperMimic so wrap-around
        and warm-up are handled identically in O(E * T).
        """
        L, B, E, T = int(sequence_length), int(batch_size), self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if L > T:
            raise ValueError(f"sequence_length ({L}) exceeds buffer_size ({T}).")
        if n < L:
            raise RuntimeError(f"Not enough transitions ({n}) for sequence_length={L}.")

        base = self._step if n == T else 0
        ages = torch.arange(T, device=dev)
        ended = (
            self._storage["terminated"].bool() | self._storage["truncated"].bool()
        )[:, (base + ages) % T].long()

        # Interior [a, a + L - 2] is done-free iff cumsum[a + L - 1] == cumsum[a]
        c = torch.cat(
            [ended.new_zeros(E, 1), ended.cumsum(dim=1), ended.new_zeros(E, L - 1)],
            dim=1,
        )
        valid = (c[:, L - 1 : L - 1 + T] == c[:, :T]) & (ages + L - 1 < n)
        csum = valid.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        if not (total > 0).any():
            raise RuntimeError(f"No valid done-free sequences of length L={L} available (n={n}).")

        env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
        u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
        age_start = torch.searchsorted(csum[env_idx], u[:, None], right=True).squeeze(-1)
        storage_idx = (base + age_start[:, None] + torch.arange(L, device=dev)) % T

        return {
            name: buf[env_idx[:, None], storage_idx]
            for name, buf in self._storage.items()
        }

    def sample_starts(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample ``batch_size`` single non-terminal frames to seed imagined BPTT rollouts."""
        win = self.sample_windows(sequence_length=2, batch_size=batch_size)
        return {name: val[:, 0] for name, val in win.items()}

    def save(self, path: str | Path) -> Path:
        """Persist filled buffer contents to disk for offline world-model training."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = self.num_transitions
        base = self._step if n == self.buffer_size else 0
        idx = (base + torch.arange(n, device=self.device)) % self.buffer_size
        payload = {
            "num_envs": self.num_envs,
            "num_transitions": n,
            "data": {name: buf[:, idx].detach().cpu() for name, buf in self._storage.items()},
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        buffer_size: int | None = None,
    ) -> TrajectoryReplayBuffer:
        """Load a previously saved transition dataset into a TrajectoryReplayBuffer."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        data: dict[str, torch.Tensor] = payload["data"]
        num_envs = int(payload["num_envs"])
        n = int(payload["num_transitions"])
        cap = max(n, int(buffer_size)) if buffer_size is not None else max(n, 1)

        schema = {
            name: FieldSpec(
                dim=(
                    tuple(tensor.shape[2:])
                    if tensor.ndim > 3
                    else (tensor.shape[2] if tensor.ndim == 3 else 0)
                ),
                dtype=tensor.dtype,
            )
            for name, tensor in data.items()
        }
        buf = cls(schema=schema, buffer_size=cap, num_envs=num_envs, device=device)
        for name, tensor in data.items():
            buf._storage[name][:, :n] = tensor.to(device=buf.device)
        buf._step = n % cap
        buf.num_transitions = n
        return buf
