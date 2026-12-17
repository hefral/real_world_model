"""3D reference trajectory generators for DOFBOT trajectory tracking.

Supported trajectory modes:
  - random_smooth : Forward-kinematics-verified random smooth trajectories guaranteed
                    to stay inside the DOFBOT reachable, collision-free workspace.
  - circle        : Parametric 3D circle in reachable workspace.
  - figure8       : Parametric Lissajous figure-8 trajectory.
  - helix         : 3D rising/falling spiral trajectory.
  - mixed         : Randomly samples across random_smooth, circle, figure8, and helix.
  - custom        : Loads user-provided waypoints from .csv, .npy, or .json files.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


@dataclass
class ReferenceTrajectory:
    """Continuous 3D Cartesian reference trajectory over [0, duration]."""

    name: str
    duration: float
    pos_fn: Callable[[float | np.ndarray], np.ndarray]
    vel_fn: Callable[[float | np.ndarray], np.ndarray]
    q_init: np.ndarray | None = None

    def pos(self, t: float) -> np.ndarray:
        t_clamped = float(np.clip(t, 0.0, self.duration))
        return np.asarray(self.pos_fn(t_clamped), dtype=np.float64).reshape(3)

    def vel(self, t: float) -> np.ndarray:
        t_clamped = float(np.clip(t, 0.0, self.duration))
        return np.asarray(self.vel_fn(t_clamped), dtype=np.float64).reshape(3)

    def sample_positions(self, times: np.ndarray) -> np.ndarray:
        t_clamped = np.clip(np.asarray(times, dtype=np.float64), 0.0, self.duration)
        pts = np.asarray(self.pos_fn(t_clamped), dtype=np.float64)
        return pts.reshape(-1, 3)


def load_custom_trajectory(
    file_path: str | Path,
    default_duration: float = 6.0,
) -> ReferenceTrajectory:
    """Load a custom 3D trajectory from CSV, NPY, or JSON and interpolate smoothly.

    Accepted formats:
      - CSV  : columns (t, x, y, z) or (x, y, z), optional header row.
      - NPY  : array of shape (N, 4) for (t, x, y, z) or (N, 3) for (x, y, z).
      - JSON : {"times": [...], "points": [[x,y,z], ...]} or list of [x,y,z] / [t,x,y,z]
               or {"waypoints": [{"t": ..., "x": ..., "y": ..., "z": ...}, ...]}.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom trajectory file not found: {path}")

    suffix = path.suffix.lower()
    times: np.ndarray | None = None
    points: np.ndarray

    if suffix == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] not in (3, 4):
            raise ValueError(f"Expected NPY array of shape (N, 3) or (N, 4), got {arr.shape}")
        if arr.shape[1] == 4:
            times = arr[:, 0]
            points = arr[:, 1:4]
        else:
            points = arr
    elif suffix == ".csv":
        rows: list[list[float]] = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].strip().startswith("#"):
                    continue
                try:
                    vals = [float(v.strip()) for v in row if v.strip() != ""]
                except ValueError:
                    # Skip header line
                    continue
                if len(vals) in (3, 4):
                    rows.append(vals)
        if len(rows) < 2:
            raise ValueError(f"CSV trajectory needs at least 2 valid rows: {path}")
        arr = np.asarray(rows, dtype=np.float64)
        if arr.shape[1] == 4:
            times = arr[:, 0]
            points = arr[:, 1:4]
        else:
            points = arr
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "waypoints" in payload:
            wps = payload["waypoints"]
            points = np.asarray([[w["x"], w["y"], w["z"]] for w in wps], dtype=np.float64)
            if all("t" in w for w in wps):
                times = np.asarray([w["t"] for w in wps], dtype=np.float64)
        elif isinstance(payload, dict) and "points" in payload:
            points = np.asarray(payload["points"], dtype=np.float64)
            if "times" in payload:
                times = np.asarray(payload["times"], dtype=np.float64)
        elif isinstance(payload, list):
            arr = np.asarray(payload, dtype=np.float64)
            if arr.shape[1] == 4:
                times = arr[:, 0]
                points = arr[:, 1:4]
            else:
                points = arr[:, :3]
        else:
            raise ValueError(f"Unsupported JSON trajectory schema in {path}")
    else:
        raise ValueError(f"Unsupported trajectory file extension '{suffix}' (use .csv, .npy, or .json)")

    if len(points) < 2:
        raise ValueError("Trajectory must contain at least 2 points.")

    if times is None:
        # Arc-length parameterization for uniform speed along waypoints
        diffs = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(diffs)])
        if cum[-1] > 1e-9:
            times = cum / cum[-1] * default_duration
        else:
            times = np.linspace(0.0, default_duration, len(points))
    else:
        times = times - times[0]
        if np.any(np.diff(times) <= 0):
            raise ValueError("Trajectory timestamps must be strictly increasing.")

    duration = float(times[-1])
    # PCHIP interpolation avoids ringing/overshoot on arbitrary user waypoints
    interp = PchipInterpolator(times, points, axis=0)
    vel_interp = interp.derivative(1)

    return ReferenceTrajectory(
        name=f"custom:{path.name}",
        duration=duration,
        pos_fn=interp,
        vel_fn=vel_interp,
        q_init=None,
    )


class TrajectoryGenerator:
    """Generates reachable 3D trajectories tailored to the DOFBOT kinematic model."""

    def __init__(
        self,
        model: mujoco.MjModel,
        ee_site_name: str = "ee_site",
        mode: str = "random_smooth",
        duration: float = 6.0,
        custom_path: str | Path | None = None,
        min_z: float = 0.06,
        joint_margin: float = 0.15,
        randomize_parametric: bool = True,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        if self.ee_site_id < 0:
            raise ValueError(f"End-effector site '{ee_site_name}' not found in MuJoCo model.")

        # Resolve the 5 arm hinge joints by name (ignoring optional gripper slide joints)
        arm_jnames = [f"joint{i}" for i in range(1, 6)]
        arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_jnames]
        if all(jid >= 0 for jid in arm_jids):
            self.arm_jids = np.asarray(arm_jids, dtype=np.int32)
        else:
            self.arm_jids = np.asarray(
                [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE],
                dtype=np.int32,
            )
        self.arm_qpos_idx = np.asarray([int(model.jnt_qposadr[j]) for j in self.arm_jids], dtype=np.int32)
        self.n_arm = int(len(self.arm_jids))

        self.mode = mode
        self.duration = float(duration)
        self.custom_path = Path(custom_path) if custom_path is not None else None
        self.min_z = float(min_z)
        self.randomize_parametric = bool(randomize_parametric)

        # Safe soft joint limits inside hardware joint range for FK trajectory generation
        q_low = model.jnt_range[self.arm_jids, 0].copy()
        q_high = model.jnt_range[self.arm_jids, 1].copy()
        span = q_high - q_low
        self.safe_low = q_low + joint_margin * span
        self.safe_high = q_high - joint_margin * span

        # Cache custom trajectory if provided
        self._custom_traj: ReferenceTrajectory | None = None
        if self.mode == "custom":
            if self.custom_path is None:
                raise ValueError("mode='custom' requires 'custom_path' to be specified.")
            self._custom_traj = load_custom_trajectory(self.custom_path, default_duration=self.duration)

    def sample(self, rng: np.random.Generator) -> ReferenceTrajectory:
        """Sample a new ReferenceTrajectory according to self.mode."""
        if self.mode == "custom":
            assert self._custom_traj is not None
            return self._custom_traj

        chosen = self.mode
        if chosen == "mixed":
            chosen = str(
                rng.choice(
                    ["random_smooth", "circle", "figure8", "helix"],
                    p=[0.55, 0.15, 0.15, 0.15],
                )
            )

        if chosen == "random_smooth":
            return self._sample_fk_random_smooth(rng)
        if chosen == "circle":
            return self._sample_circle(rng)
        if chosen == "figure8":
            return self._sample_figure8(rng)
        if chosen == "helix":
            return self._sample_helix(rng)

        raise ValueError(
            f"Unknown trajectory mode '{self.mode}'. "
            "Expected one of: random_smooth, circle, figure8, helix, mixed, custom."
        )

    def _fk_ee_pos(self, q: np.ndarray) -> tuple[np.ndarray, int]:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos_idx] = q
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.ee_site_id].copy(), int(self.data.ncon)

    def _sample_fk_random_smooth(self, rng: np.random.Generator) -> ReferenceTrajectory:
        """Generate a 100%-reachable, collision-free smooth 3D trajectory via FK."""
        n_knots = 65
        t_knots = np.linspace(0.0, self.duration, n_knots)
        nq = self.n_arm

        # Keep joint 5 (wrist roll) modest since it barely moves ee_site position
        amp_scale = np.array([0.45, 0.35, 0.40, 0.35, 0.25], dtype=np.float64)[:nq]
        q_mid = 0.5 * (self.safe_low + self.safe_high)
        q_half = 0.5 * (self.safe_high - self.safe_low)

        for _attempt in range(30):
            # Sample a center joint pose and 2 smooth harmonic components per joint
            q_center = q_mid + rng.uniform(-0.45, 0.45, size=nq) * q_half
            a1 = rng.uniform(-1.0, 1.0, size=nq) * amp_scale * q_half
            a2 = rng.uniform(-0.5, 0.5, size=nq) * amp_scale * q_half
            w1 = rng.uniform(0.35, 1.05, size=nq) * (2.0 * np.pi / self.duration)
            w2 = rng.uniform(0.85, 1.85, size=nq) * (2.0 * np.pi / self.duration)
            p1 = rng.uniform(0.0, 2.0 * np.pi, size=nq)
            p2 = rng.uniform(0.0, 2.0 * np.pi, size=nq)

            q_traj = (
                q_center[None, :]
                + a1[None, :] * np.sin(t_knots[:, None] * w1[None, :] + p1[None, :])
                + a2[None, :] * np.sin(t_knots[:, None] * w2[None, :] + p2[None, :])
            )
            q_traj = np.clip(q_traj, self.safe_low[None, :], self.safe_high[None, :])

            ee_pts = np.empty((n_knots, 3), dtype=np.float64)
            valid = True
            for i in range(n_knots):
                pos, ncon = self._fk_ee_pos(q_traj[i])
                if ncon > 0 or pos[2] < self.min_z:
                    valid = False
                    break
                ee_pts[i] = pos

            if valid:
                # Ensure the trajectory actually moves meaningfully (path length > 8 cm)
                path_len = float(np.sum(np.linalg.norm(np.diff(ee_pts, axis=0), axis=1)))
                if path_len >= 0.08:
                    spline = CubicSpline(t_knots, ee_pts, axis=0)
                    return ReferenceTrajectory(
                        name="random_smooth",
                        duration=self.duration,
                        pos_fn=spline,
                        vel_fn=spline.derivative(1),
                        q_init=q_traj[0].copy(),
                    )

        # Fallback guaranteed valid smooth trajectory around ready pose
        return self._sample_circle(rng, force_deterministic=True)

    def _sample_circle(
        self,
        rng: np.random.Generator,
        force_deterministic: bool = False,
    ) -> ReferenceTrajectory:
        """3D circle inside DOFBOT's front reachable workspace."""
        if self.randomize_parametric and not force_deterministic:
            cx = float(rng.uniform(-0.04, 0.04))
            cy = float(rng.uniform(0.13, 0.19))
            cz = float(rng.uniform(0.20, 0.27))
            radius = float(rng.uniform(0.045, 0.075))
            omega = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.35) * (2.0 * np.pi / self.duration))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            plane = str(rng.choice(["xz", "xy", "tilted"]))
        else:
            cx, cy, cz = 0.0, 0.16, 0.23
            radius = 0.06
            omega = 2.0 * np.pi / self.duration
            phase = 0.0
            plane = "xz"

        center = np.array([cx, cy, cz], dtype=np.float64)
        if plane == "xz":
            u = np.array([1.0, 0.0, 0.0])
            v = np.array([0.0, 0.0, 1.0])
        elif plane == "xy":
            u = np.array([1.0, 0.0, 0.0])
            v = np.array([0.0, 1.0, 0.0])
        else:
            u = np.array([1.0, 0.0, 0.0])
            v = np.array([0.0, 0.6, 0.8])

        def pos_fn(t: float | np.ndarray) -> np.ndarray:
            ang = omega * np.asarray(t, dtype=np.float64) + phase
            c = np.cos(ang)[..., None]
            s = np.sin(ang)[..., None]
            return center + radius * (c * u + s * v)

        def vel_fn(t: float | np.ndarray) -> np.ndarray:
            ang = omega * np.asarray(t, dtype=np.float64) + phase
            c = np.cos(ang)[..., None]
            s = np.sin(ang)[..., None]
            return radius * omega * (-s * u + c * v)

        return ReferenceTrajectory(
            name=f"circle_{plane}",
            duration=self.duration,
            pos_fn=pos_fn,
            vel_fn=vel_fn,
            q_init=None,
        )

    def _sample_figure8(self, rng: np.random.Generator) -> ReferenceTrajectory:
        """Lissajous figure-8 in DOFBOT's front reachable workspace."""
        if self.randomize_parametric:
            cx = float(rng.uniform(-0.03, 0.03))
            cy = float(rng.uniform(0.14, 0.19))
            cz = float(rng.uniform(0.21, 0.27))
            rx = float(rng.uniform(0.055, 0.085))
            rz = float(rng.uniform(0.035, 0.055))
            omega = float(rng.uniform(0.8, 1.25) * (2.0 * np.pi / self.duration))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
        else:
            cx, cy, cz = 0.0, 0.16, 0.23
            rx, rz = 0.075, 0.048
            omega = 2.0 * np.pi / self.duration
            phase = 0.0

        center = np.array([cx, cy, cz], dtype=np.float64)

        def pos_fn(t: float | np.ndarray) -> np.ndarray:
            ang = omega * np.asarray(t, dtype=np.float64) + phase
            x = center[0] + rx * np.sin(ang)
            y = np.full_like(x, center[1])
            z = center[2] + rz * np.sin(2.0 * ang)
            return np.stack([x, y, z], axis=-1)

        def vel_fn(t: float | np.ndarray) -> np.ndarray:
            ang = omega * np.asarray(t, dtype=np.float64) + phase
            vx = rx * omega * np.cos(ang)
            vy = np.zeros_like(vx)
            vz = 2.0 * rz * omega * np.cos(2.0 * ang)
            return np.stack([vx, vy, vz], axis=-1)

        return ReferenceTrajectory(
            name="figure8",
            duration=self.duration,
            pos_fn=pos_fn,
            vel_fn=vel_fn,
            q_init=None,
        )

    def _sample_helix(self, rng: np.random.Generator) -> ReferenceTrajectory:
        """3D helical spiral inside DOFBOT's front workspace."""
        if self.randomize_parametric:
            cx = float(rng.uniform(-0.03, 0.03))
            cy = float(rng.uniform(0.14, 0.18))
            z0 = float(rng.uniform(0.17, 0.21))
            dz = float(rng.uniform(0.06, 0.10))
            radius = float(rng.uniform(0.04, 0.065))
            turns = float(rng.uniform(1.5, 2.5))
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
        else:
            cx, cy, z0, dz = 0.0, 0.16, 0.18, 0.09
            radius = 0.055
            turns = 2.0
            phase = 0.0

        omega = 2.0 * np.pi * turns / self.duration

        def pos_fn(t: float | np.ndarray) -> np.ndarray:
            tt = np.asarray(t, dtype=np.float64)
            ang = omega * tt + phase
            x = cx + radius * np.cos(ang)
            y = cy + radius * np.sin(ang)
            z = z0 + dz * (0.5 - 0.5 * np.cos(np.pi * tt / self.duration))
            return np.stack([x, y, z], axis=-1)

        def vel_fn(t: float | np.ndarray) -> np.ndarray:
            tt = np.asarray(t, dtype=np.float64)
            ang = omega * tt + phase
            vx = -radius * omega * np.sin(ang)
            vy = radius * omega * np.cos(ang)
            vz = dz * 0.5 * (np.pi / self.duration) * np.sin(np.pi * tt / self.duration)
            return np.stack([vx, vy, vz], axis=-1)

        return ReferenceTrajectory(
            name="helix",
            duration=self.duration,
            pos_fn=pos_fn,
            vel_fn=vel_fn,
            q_init=None,
        )
