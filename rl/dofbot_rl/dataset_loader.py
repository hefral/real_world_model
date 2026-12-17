"""Dataset loader and stratified train/val splitter for mujoco_sim/dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dofbot_rl.utils import PROJECT_ROOT


DEFAULT_DATASET_NPZ = PROJECT_ROOT / "mujoco_sim" / "dataset" / "all_trajectories.npz"

# Unified 6-DOF servo convention (all angles in radians centered at 90 deg):
#   S1..S4: [0, 180] deg -> [-pi/2, +pi/2] rad
#   S5    : [0, 270] deg -> [-pi/2, +pi]   rad
#   S6    : [20, 160] deg (60mm open .. 0mm closed) -> [-70 deg, +70 deg] rad
GRIPPER_HALF_GAP_MAX = 0.030
GRIPPER_DEG_CLOSED = 160.0
GRIPPER_DEG_OPEN = 20.0
GRIPPER_DEG_SPAN = GRIPPER_DEG_CLOSED - GRIPPER_DEG_OPEN  # 140.0 deg
GRIPPER_RAD_MAX = float(np.radians(GRIPPER_DEG_CLOSED - 90.0))  # +1.22173048 rad
GRIPPER_RAD_MIN = float(np.radians(GRIPPER_DEG_OPEN - 90.0))    # -1.22173048 rad


def gripper_m_to_servo_rad(half_gap_m: np.ndarray | float) -> np.ndarray | float:
    """Convert MuJoCo gripper half-gap (m in [0, 0.030]) to S6 servo angle (rad centered at 90 deg)."""
    frac = np.clip(np.asarray(half_gap_m, dtype=np.float64) / GRIPPER_HALF_GAP_MAX, 0.0, 1.0)
    deg = GRIPPER_DEG_CLOSED - GRIPPER_DEG_SPAN * frac
    rad = np.radians(deg - 90.0)
    return float(rad) if np.ndim(half_gap_m) == 0 else rad


def gripper_servo_rad_to_m(q6_rad: np.ndarray | float) -> np.ndarray | float:
    """Convert S6 servo angle (rad centered at 90 deg) to MuJoCo gripper half-gap (m in [0, 0.030])."""
    deg = np.degrees(np.asarray(q6_rad, dtype=np.float64)) + 90.0
    frac = np.clip((GRIPPER_DEG_CLOSED - deg) / GRIPPER_DEG_SPAN, 0.0, 1.0)
    m = GRIPPER_HALF_GAP_MAX * frac
    return float(m) if np.ndim(q6_rad) == 0 else m


def resolve_dataset_path(dataset_path: str | Path | None) -> Path:
    if dataset_path is None:
        return DEFAULT_DATASET_NPZ
    p = Path(dataset_path)
    if p.is_absolute():
        return p
    if (PROJECT_ROOT / "rl" / p).exists():
        return (PROJECT_ROOT / "rl" / p).resolve()
    if (PROJECT_ROOT / p).exists():
        return (PROJECT_ROOT / p).resolve()
    return p.resolve()


@dataclass
class DatasetTrajectoryLibrary:
    """In-memory library of 6-DOF trajectories with stratified train/val splitting."""

    t: np.ndarray                 # (T,)
    q_des_rad: np.ndarray         # (N, T, 6) unified servo angles in rad centered at 90 deg
    qd_des_rad: np.ndarray        # (N, T, 6) unified servo angular velocities in rad/s
    ee_pos_des: np.ndarray        # (N, T, 3)
    ee_quat_des: np.ndarray       # (N, T, 4) [w, x, y, z]
    categories: np.ndarray        # (N,)
    orig_indices: np.ndarray      # (N,) original trajectory IDs in all_trajectories.npz
    dt: float

    @property
    def num_trajectories(self) -> int:
        return int(self.q_des_rad.shape[0])

    @property
    def num_steps(self) -> int:
        return int(self.q_des_rad.shape[1])

    @classmethod
    def load(
        cls,
        dataset_path: str | Path | None = None,
        split: str = "train",
        val_ratio: float = 0.10,
        split_seed: int = 42,
    ) -> DatasetTrajectoryLibrary:
        path = resolve_dataset_path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Trajectory dataset not found: {path}")

        with np.load(path, allow_pickle=True) as f:
            t = f["t"].astype(np.float64)
            q_des_mj = f["q_des"].astype(np.float64)
            qd_des_mj = f["qd_des"].astype(np.float64)
            ee_pos_des = f["ee_pos_des"].astype(np.float64)
            ee_quat_des = f["ee_quat_des"].astype(np.float64)
            categories = f["categories"]
            if "servo_des_rad" in f.files:
                q_des_rad = f["servo_des_rad"].astype(np.float64)
            else:
                q_des_rad = np.empty_like(q_des_mj)
                q_des_rad[..., :5] = q_des_mj[..., :5]
                q_des_rad[..., 5] = gripper_m_to_servo_rad(q_des_mj[..., 5])

        # Velocity in unified servo radian space (S6 derivative = -radians(140)/0.030 * d(half_gap)/dt)
        qd_des_rad = np.empty_like(qd_des_mj)
        qd_des_rad[..., :5] = qd_des_mj[..., :5]
        qd_des_rad[..., 5] = qd_des_mj[..., 5] * (-np.radians(GRIPPER_DEG_SPAN) / GRIPPER_HALF_GAP_MAX)

        # Normalize quaternions defensively
        qnorms = np.linalg.norm(ee_quat_des, axis=-1, keepdims=True)
        ee_quat_des = ee_quat_des / np.maximum(qnorms, 1e-8)

        n_total = q_des_rad.shape[0]
        if split == "all":
            idx = np.arange(n_total, dtype=np.int64)
        elif split in ("train", "val"):
            train_idx, val_idx = stratified_split_indices(
                categories=categories, val_ratio=val_ratio, seed=split_seed
            )
            idx = train_idx if split == "train" else val_idx
        else:
            raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', or 'all'.")

        dt = float(np.median(np.diff(t)))
        return cls(
            t=t,
            q_des_rad=q_des_rad[idx],
            qd_des_rad=qd_des_rad[idx],
            ee_pos_des=ee_pos_des[idx],
            ee_quat_des=ee_quat_des[idx],
            categories=categories[idx],
            orig_indices=idx,
            dt=dt,
        )


def stratified_split_indices(
    categories: np.ndarray,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically stratify indices across all trajectory categories."""
    rng = np.random.default_rng(seed)
    train_list: list[int] = []
    val_list: list[int] = []

    unique_cats = sorted(set(str(c) for c in categories))
    for cat in unique_cats:
        cat_idx = np.where(np.asarray([str(c) for c in categories]) == cat)[0]
        perm = rng.permutation(cat_idx)
        n_val = max(1, int(round(len(perm) * val_ratio)))
        if len(perm) <= 1:
            n_val = 0
        val_list.extend(perm[:n_val].tolist())
        train_list.extend(perm[n_val:].tolist())

    return np.sort(np.asarray(train_list, dtype=np.int64)), np.sort(np.asarray(val_list, dtype=np.int64))
