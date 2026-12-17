"""Real-robot telemetry preprocessing & episode-aware dataset builder for World Model fine-tuning.

Handles real DOFBOT C++ runner logs (both raw ``.csv`` and converted ``.npz``):
  1. Offline zero-phase Savitzky-Golay differentiation for smooth ``qd`` from position-only
     bus servo feedback (Plan A: eliminates 0.082 deg quantization sawtooth with zero phase lag).
  2. Exact substep-averaged pure dead-time alignment via ``compute_delayed_command`` matching
     ``DofbotMjlabWorldModelEnv`` (separates pure communication/firmware dead-time into the
     external delay queue while keeping servo PD/inertia/stiction/deadband inside the WM).
  3. Automatic anomaly masking: flags I2C read drops or loop_dt jitter so multi-step rollout
     windows never cross bad frames.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.signal import savgol_filter

from dofbot_rl.world_model.replay_buffer import FieldSpec, TrajectoryReplayBuffer
from dofbot_rl.world_model.wm_env import compute_delayed_command


@dataclass
class RealEpisode:
    """One cleaned real-robot rollout ready for delay alignment & WM window sampling."""

    source_path: str
    mode: str
    stem: str
    t: np.ndarray              # (T,) float32
    q_actual_rad: np.ndarray   # (T, 6) float32 unified servo rad (centered at 90 deg)
    qd_actual_rad: np.ndarray  # (T, 6) float32 zero-phase Savitzky-Golay angular velocity
    q_cmd_rad: np.ndarray      # (T, 6) float32 safe servo commands actually written
    read_valid: np.ndarray     # (T, 6) bool
    loop_dt_ms: np.ndarray     # (T,) float32
    clamped_flag: np.ndarray   # (T,) bool
    dt: float = 0.02

    @property
    def num_steps(self) -> int:
        return int(self.q_actual_rad.shape[0])


def estimate_qd_savgol(
    q_rad: np.ndarray,
    dt: float = 0.02,
    window_length: int = 7,
    polyorder: int = 3,
) -> np.ndarray:
    """Zero-phase Savitzky-Golay first derivative along axis 0."""
    n = int(q_rad.shape[0])
    win = min(int(window_length), n if n % 2 == 1 else n - 1)
    if win < 3:
        return np.gradient(q_rad, dt, axis=0).astype(np.float32)
    poly = min(int(polyorder), win - 1)
    qd = savgol_filter(
        q_rad.astype(np.float64),
        window_length=win,
        polyorder=poly,
        deriv=1,
        delta=float(dt),
        axis=0,
        mode="interp",
    )
    return qd.astype(np.float32)


def _infer_mode_and_stem(path: Path) -> tuple[str, str]:
    """Infer (mode, trajectory_stem) from typical real_logs directory layout."""
    # e.g. .../open_loop/val_00_id011_single_sine/rep_1.npz
    # or   .../run_02_ppo/val_00_id011_single_sine.npz
    if path.stem.startswith("rep_") and len(path.parents) >= 2:
        stem = path.parent.name
        mode = path.parent.parent.name
        return mode, stem
    return path.parent.name, path.stem


def _load_single_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as f:
        q_act = (
            f["q_actual_rad"].astype(np.float32)
            if "q_actual_rad" in f.files
            else np.radians(f["q_actual_deg"].astype(np.float32) - 90.0)
        )
        q_cmd = (
            f["q_cmd_rad"].astype(np.float32)
            if "q_cmd_rad" in f.files
            else np.radians(f["q_cmd_deg"].astype(np.float32) - 90.0)
        )
        t = f["t"].astype(np.float32)
        loop_dt_ms = (
            f["loop_dt_ms"].astype(np.float32)
            if "loop_dt_ms" in f.files
            else np.full(len(t), 20.0, dtype=np.float32)
        )
        read_valid = (
            f["read_valid"].astype(bool)
            if "read_valid" in f.files
            else np.ones_like(q_act, dtype=bool)
        )
        clamped_flag = (
            f["clamped_flag"].astype(bool)
            if "clamped_flag" in f.files
            else np.zeros(len(t), dtype=bool)
        )
    return {
        "t": t,
        "q_actual_rad": q_act,
        "q_cmd_rad": q_cmd,
        "loop_dt_ms": loop_dt_ms,
        "read_valid": read_valid,
        "clamped_flag": clamped_flag,
    }


def _load_single_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV log: {path}")

    def col(name: str, dtype=np.float32) -> np.ndarray:
        return np.array([dtype(r[name]) for r in rows], dtype=dtype)

    def mat6(prefix: str, dtype=np.float32) -> np.ndarray:
        return np.stack([col(f"{prefix}_{i}", dtype) for i in range(6)], axis=1)

    q_act_deg = mat6("q_actual_deg", np.float32)
    q_cmd_deg = mat6("q_cmd_deg", np.float32)
    return {
        "t": col("t", np.float32),
        "q_actual_rad": np.radians(q_act_deg - 90.0).astype(np.float32),
        "q_cmd_rad": np.radians(q_cmd_deg - 90.0).astype(np.float32),
        "loop_dt_ms": col("loop_dt_ms", np.float32),
        "read_valid": mat6("read_valid", np.int32).astype(bool),
        "clamped_flag": col("clamped_flag", np.int32).astype(bool),
    }


def discover_real_log_files(
    roots: Sequence[Path | str],
    modes: Sequence[str] | None = None,
    prefer_npz: bool = True,
) -> list[Path]:
    """Recursively discover real rollout files (.npz or .csv), skipping summaries & averaged/."""
    mode_filter = set(modes) if modes else None
    by_key: dict[tuple[Path, str], dict[str, Path]] = {}

    for root in roots:
        rpath = Path(root)
        if not rpath.exists():
            raise FileNotFoundError(f"Real log path not found: {rpath}")
        if rpath.is_file():
            candidates = [rpath]
        else:
            candidates = list(rpath.rglob("*.npz")) + list(rpath.rglob("*.csv"))

        for p in candidates:
            # Skip summary CSVs and pre-averaged folders
            if "averaged" in p.parts or p.name.startswith("summary"):
                continue
            if p.suffix not in (".npz", ".csv"):
                continue
            mode, _ = _infer_mode_and_stem(p)
            if mode_filter is not None and mode not in mode_filter:
                continue
            key = (p.parent, p.stem)
            by_key.setdefault(key, {})[p.suffix] = p

    selected: list[Path] = []
    for key in sorted(by_key.keys()):
        ext_map = by_key[key]
        if prefer_npz and ".npz" in ext_map:
            selected.append(ext_map[".npz"])
        elif ".csv" in ext_map:
            selected.append(ext_map[".csv"])
        elif ".npz" in ext_map:
            selected.append(ext_map[".npz"])
    return selected


def load_real_episodes(
    roots: Sequence[Path | str],
    modes: Sequence[str] | None = None,
    dt: float = 0.02,
    savgol_window: int = 7,
    savgol_polyorder: int = 3,
    min_steps: int = 30,
) -> list[RealEpisode]:
    """Load real-robot rollouts and compute zero-phase Savitzky-Golay joint velocities."""
    files = discover_real_log_files(roots, modes=modes)
    episodes: list[RealEpisode] = []
    for p in files:
        raw = _load_single_npz(p) if p.suffix == ".npz" else _load_single_csv(p)
        if len(raw["t"]) < min_steps:
            continue
        q_act = raw["q_actual_rad"]
        qd_act = estimate_qd_savgol(
            q_act, dt=dt, window_length=savgol_window, polyorder=savgol_polyorder
        )
        mode, stem = _infer_mode_and_stem(p)
        episodes.append(
            RealEpisode(
                source_path=str(p),
                mode=mode,
                stem=stem,
                t=raw["t"],
                q_actual_rad=q_act,
                qd_actual_rad=qd_act,
                q_cmd_rad=raw["q_cmd_rad"],
                read_valid=raw["read_valid"],
                loop_dt_ms=raw["loop_dt_ms"],
                clamped_flag=raw["clamped_flag"],
                dt=float(dt),
            )
        )
    if not episodes:
        raise RuntimeError(f"No valid real episodes found in {[str(r) for r in roots]} (modes={modes})")
    return episodes


def compute_episode_aligned_ctrl(
    ep: RealEpisode,
    arm_lag_substeps: int,
    grip_lag_substeps: int | None = None,
    decimation: int = 10,
    max_delay_ctrl_steps: int = 8,
) -> np.ndarray:
    """Apply exact ``compute_delayed_command`` delay alignment along one real episode.

    For step ``k``, ``pushed_queue[k] = [q_cmd[k], q_cmd[k-1], ..., q_cmd[k - K + 1]]``
    (padded before ``k = 0`` with ``q_actual[0]``, matching the 1.2s static pre-position).
    If ``grip_lag_substeps is None`` (or < 0), automatically uses ``arm_lag_substeps``
    when S6 has real hardware feedback (``read_valid[:, 5]`` > 50%) and ``0`` for
    virtual ``arm5_sync`` first-order S6 logs.
    Returns ``u_eff`` of shape ``(T, 6)`` float32 aligned to transition ``state[k] -> state[k+1]``.
    """
    if grip_lag_substeps is None or int(grip_lag_substeps) < 0:
        eff_grip_lag = int(arm_lag_substeps) if float(ep.read_valid[:, 5].mean()) > 0.5 else 0
    else:
        eff_grip_lag = int(grip_lag_substeps)

    T = ep.num_steps
    K = max(int(max_delay_ctrl_steps) + 1, int(max(arm_lag_substeps, eff_grip_lag) // decimation) + 2)
    q_cmd = ep.q_cmd_rad  # (T, 6)
    pad = np.repeat(ep.q_actual_rad[0:1], K - 1, axis=0)  # (K-1, 6)
    padded = np.concatenate([pad, q_cmd], axis=0)          # (T + K - 1, 6)

    # Build newest-first command queue for every step k in 0..T-1 -> shape (T, K, 6)
    queue = np.empty((T, K, 6), dtype=np.float32)
    for j in range(K):
        # j=0 -> q_cmd[k], j=1 -> q_cmd[k-1], ...
        start = (K - 1) - j
        queue[:, j, :] = padded[start : start + T]

    q_t = torch.from_numpy(queue)
    lags = torch.tensor([[int(arm_lag_substeps), eff_grip_lag]], dtype=torch.long).expand(T, 2)
    # Use large ep_step so the pre-positioned command queue is already full from step 0
    ep_steps = torch.full((T,), K * decimation, dtype=torch.long)
    u_eff = compute_delayed_command(q_t, lags, ep_steps, decimation=decimation)
    return u_eff.numpy().astype(np.float32)


def build_real_replay_buffer(
    episodes: Sequence[RealEpisode],
    arm_lag_substeps: int,
    grip_lag_substeps: int | None = None,
    decimation: int = 10,
    trim_start: int = 3,
    trim_end: int = 3,
    dt_tol_ms: float = 2.5,
    device: str | torch.device = "cuda",
) -> TrajectoryReplayBuffer:
    """Pack real episodes into a GPU ``TrajectoryReplayBuffer`` for ``WorldModelLearner``.

    Each episode occupies one slot along ``num_envs`` (or concatenated cleanly along a single
    virtual env if episode lengths vary), with ``truncated=True`` at episode ends and before
    any I2C read drop or loop timing jitter so ``sample_windows()`` never crosses bad frames.
    """
    all_states: list[np.ndarray] = []
    all_cmds: list[np.ndarray] = []
    all_term: list[np.ndarray] = []
    all_trunc: list[np.ndarray] = []

    kept_steps = 0
    bad_frames = 0
    for ep in episodes:
        u_eff = compute_episode_aligned_ctrl(
            ep,
            arm_lag_substeps=arm_lag_substeps,
            grip_lag_substeps=grip_lag_substeps,
            decimation=decimation,
        )
        T = ep.num_steps
        s0 = min(int(trim_start), max(0, T - 4))
        s1 = max(s0 + 2, T - int(trim_end))

        state = np.concatenate([ep.q_actual_rad[s0:s1], ep.qd_actual_rad[s0:s1]], axis=-1)
        cmd = u_eff[s0:s1]
        n = state.shape[0]

        term = np.zeros(n, dtype=bool)
        trunc = np.zeros(n, dtype=bool)
        trunc[-1] = True  # Hard episode boundary

        # Flag read_valid failures on S1..S5 or loop_dt_ms jitter
        rv_arm = ep.read_valid[s0:s1, :5].all(axis=-1)
        dt_ok = np.abs(ep.loop_dt_ms[s0:s1] - ep.dt * 1000.0) <= float(dt_tol_ms)
        dt_ok[0] = True  # First step loop_dt_ms is nominal
        bad = (~rv_arm) | (~dt_ok)
        if np.any(bad):
            bad_idx = np.where(bad)[0]
            bad_frames += int(len(bad_idx))
            # Mark both the bad frame and its predecessor as truncated so no window touches it
            trunc[bad_idx] = True
            prev_idx = bad_idx[bad_idx > 0] - 1
            trunc[prev_idx] = True

        all_states.append(state)
        all_cmds.append(cmd)
        all_term.append(term)
        all_trunc.append(trunc)
        kept_steps += n

    cat_state = torch.from_numpy(np.concatenate(all_states, axis=0)).unsqueeze(0)  # (1, N, 12)
    cat_cmd = torch.from_numpy(np.concatenate(all_cmds, axis=0)).unsqueeze(0)      # (1, N, 6)
    cat_term = torch.from_numpy(np.concatenate(all_term, axis=0)).unsqueeze(0)     # (1, N)
    cat_trunc = torch.from_numpy(np.concatenate(all_trunc, axis=0)).unsqueeze(0)   # (1, N)

    total_n = int(cat_state.shape[1])
    schema = {
        "state": FieldSpec(12, torch.float32),
        "ctrl_cmd": FieldSpec(6, torch.float32),
        "terminated": FieldSpec(0, torch.bool),
        "truncated": FieldSpec(0, torch.bool),
    }
    buf = TrajectoryReplayBuffer(schema=schema, buffer_size=total_n, num_envs=1, device=device)
    buf._storage["state"].copy_(cat_state.to(buf.device))
    buf._storage["ctrl_cmd"].copy_(cat_cmd.to(buf.device))
    buf._storage["terminated"].copy_(cat_term.to(buf.device))
    buf._storage["truncated"].copy_(cat_trunc.to(buf.device))
    buf._step = 0
    buf.num_transitions = total_n
    return buf


def build_deterministic_eval_windows(
    episodes: Sequence[RealEpisode],
    arm_lag_substeps: int,
    horizon: int = 17,
    stride: int = 10,
    grip_lag_substeps: int | None = None,
    decimation: int = 10,
    trim_start: int = 5,
    trim_end: int = 3,
    dt_tol_ms: float = 2.5,
    device: str | torch.device = "cuda",
) -> dict[str, torch.Tensor]:
    """Extract deterministic strided clean windows of length ``horizon`` across all episodes.

    Returns ``{"state": (N, H, 12), "ctrl_cmd": (N, H, 6)}`` on ``device`` so lag calibration
    and Stage 0 / Stage 1 / Stage 2 comparisons are 100% deterministic and apples-to-apples.
    """
    states_list: list[np.ndarray] = []
    cmds_list: list[np.ndarray] = []
    H = int(horizon)
    st = max(1, int(stride))

    for ep in episodes:
        u_eff = compute_episode_aligned_ctrl(
            ep,
            arm_lag_substeps=arm_lag_substeps,
            grip_lag_substeps=grip_lag_substeps,
            decimation=decimation,
        )
        T = ep.num_steps
        s0 = min(int(trim_start), max(0, T - H))
        s1 = max(s0, T - int(trim_end))
        if s1 - s0 < H:
            continue

        state_ep = np.concatenate([ep.q_actual_rad, ep.qd_actual_rad], axis=-1)
        rv_arm = ep.read_valid[:, :5].all(axis=-1)
        dt_ok = np.abs(ep.loop_dt_ms - ep.dt * 1000.0) <= float(dt_tol_ms)
        dt_ok[0] = True
        good = rv_arm & dt_ok

        for k in range(s0, s1 - H + 1, st):
            if not good[k : k + H].all():
                continue
            states_list.append(state_ep[k : k + H])
            cmds_list.append(u_eff[k : k + H])

    if not states_list:
        raise RuntimeError(f"No valid deterministic eval windows of length H={H} found!")

    return {
        "state": torch.from_numpy(np.stack(states_list, axis=0)).to(device=device, dtype=torch.float32),
        "ctrl_cmd": torch.from_numpy(np.stack(cmds_list, axis=0)).to(device=device, dtype=torch.float32),
    }
