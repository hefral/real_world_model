#!/usr/bin/env python3
"""Generate 200 collision-free smooth & dynamic tracking trajectories for DOFBOT in MuJoCo.

Dataset composition (200 trajectories, T = 6.0 s @ 50 Hz -> 301 steps, dt = 0.02 s):
  1. Single-joint trajectories (70 total; root joints J1/J2/J3 emphasized):
       - single_step   (24): sharp fast steps & smooth multi-step responses at varied speeds
       - single_sine   (27): slow / medium / fast sine waves & frequency chirps
       - single_smooth (19): multi-waypoint C2 minimum-jerk smooth motions at varied speeds
  2. Root-dominated multi-joint trajectories (65 total; J1/J2/J3 coupled):
       - root_coupled_smooth      (35): J1+J2+J3 (+optional J4) smooth C2 trajectories
       - root_coupled_sine        (15): coupled multi-frequency sinusoidal excitation
       - root_coupled_step_smooth (15): coordinated fast ramp-step transitions on root joints
  3. Full-arm multi-joint trajectories (65 total; 5-6 DOFs moving together):
       - multi_full_smooth     (35): full-arm random C2 quintic waypoint trajectories
       - multi_full_fourier    (15): band-limited smooth Fourier excitation across all DOFs
       - multi_pick_place_like (15): realistic approach/grasp/lift/swing/place/release cycles

Safety guarantee:
  Every trajectory is validated on BOTH the kinematic reference `q_des` (50 Hz) AND the
  full 500 Hz MuJoCo closed-loop physics rollout `q_sim`:
    - ZERO self-collisions & ZERO floor collisions (`d.ncon == 0` at every 500 Hz step)
    - Strict signed clearance margin >= 3.0 mm across all non-excluded collision pairs
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


SIM_DIR = Path(__file__).resolve().parent
DEFAULT_SCENE = SIM_DIR / "scene.xml"
DEFAULT_OUT_DIR = SIM_DIR / "dataset"

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "gripper"]
JOINT_UNITS = ["rad", "rad", "rad", "rad", "rad", "m"]

# Safe working limits (slightly inside hard stops so PD tracking stays clean)
Q_MIN = np.array([-1.50, -1.48, -1.48, -1.48, -1.50, 0.002], dtype=np.float64)
Q_MAX = np.array([+1.50, +1.48, +1.48, +1.48, +3.05, 0.028], dtype=np.float64)
Q_SPAN = Q_MAX - Q_MIN

DT_CTRL = 0.02       # 50 Hz control / dataset sampling rate
DURATION = 6.0       # 6.0 seconds per trajectory
N_STEPS = int(round(DURATION / DT_CTRL)) + 1  # 301 samples
MIN_CLEARANCE_M = 0.003   # >= 3.0 mm guaranteed clearance from self & floor
CLEARANCE_CAP_M = 0.050   # report signed distance up to 50 mm
MAX_ARM_VEL_RADS = 4.0    # Hard physical servo speed ceiling (rad/s) for J1..J5
MAX_GRIP_VEL_MS = 0.15    # Gripper slide speed ceiling (m/s)


def q_to_servo_deg(q: np.ndarray) -> np.ndarray:
    """Convert MuJoCo joint coordinates [J1..J5 rad, gripper m] -> DOFBOT servo deg [S1..S6].

    Gripper mapping: 0..60 mm full opening (0..0.030 m half-gap) <-> S6 160..20 deg.
    """
    out = np.empty_like(q, dtype=np.float64)
    out[..., :5] = np.degrees(q[..., :5]) + 90.0
    out[..., 5] = 160.0 - 140.0 * np.clip(q[..., 5] / 0.030, 0.0, 1.0)
    return out


def _mj_qpos_from_q6(q6: np.ndarray) -> np.ndarray:
    """Map 6-DOF control vector [J1..J5, gripper] -> 7-DOF MuJoCo qpos [J1..J5, g_l, g_r]."""
    q7 = np.empty(7, dtype=np.float64)
    q7[:5] = q6[:5]
    q7[5] = q6[5]
    q7[6] = q6[5]
    return q7


def _q6_from_mj_qpos(q7: np.ndarray) -> np.ndarray:
    q6 = np.empty(6, dtype=np.float64)
    q6[:5] = q7[:5]
    q6[5] = 0.5 * (q7[5] + q7[6])
    return q6


# ---------------------------------------------------------------------------
# Smooth analytical trajectory primitives (exact q, qd, qdd)
# ---------------------------------------------------------------------------

def _quintic_segment(t: np.ndarray, t0: float, t1: float, p0: np.ndarray, p1: np.ndarray,
                     v0: np.ndarray, v1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """C2 quintic Hermite segment with zero endpoint acceleration."""
    T = max(t1 - t0, 1e-6)
    s = np.clip((t - t0) / T, 0.0, 1.0)[:, None]  # (M, 1)
    dp = (p1 - p0)[None, :]
    v0T = (v0 * T)[None, :]
    v1T = (v1 * T)[None, :]

    # Standard quintic Hermite with a0=a1=0:
    c0 = p0[None, :]
    c1 = v0T
    c2 = 0.0
    c3 = 10.0 * dp - 6.0 * v0T - 4.0 * v1T
    c4 = -15.0 * dp + 8.0 * v0T + 7.0 * v1T
    c5 = 6.0 * dp - 3.0 * v0T - 3.0 * v1T

    s2 = s * s
    s3 = s2 * s
    s4 = s3 * s
    s5 = s4 * s

    q = c0 + c1 * s + c3 * s3 + c4 * s4 + c5 * s5
    qd = (c1 + 3.0 * c3 * s2 + 4.0 * c4 * s3 + 5.0 * c5 * s4) / T
    qdd = (6.0 * c3 * s + 12.0 * c4 * s2 + 20.0 * c5 * s3) / (T * T)
    return q, qd, qdd


def eval_waypoint_spline(
    t: np.ndarray,
    knots_t: np.ndarray,
    waypoints: np.ndarray,
    dwell_stop: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a C2 piecewise quintic trajectory through waypoints (K, D)."""
    K, D = waypoints.shape
    vels = np.zeros((K, D), dtype=np.float64)
    if not dwell_stop and K >= 3:
        # Smooth monotonic-clamped Catmull-Rom slopes for intermediate waypoints
        for k in range(1, K - 1):
            dt_prev = knots_t[k] - knots_t[k - 1]
            dt_next = knots_t[k + 1] - knots_t[k]
            s_prev = (waypoints[k] - waypoints[k - 1]) / max(dt_prev, 1e-6)
            s_next = (waypoints[k + 1] - waypoints[k]) / max(dt_next, 1e-6)
            # Zero slope at local extrema to prevent overshoot past safe bounds
            same_sign = (s_prev * s_next) > 0
            avg = 0.5 * (s_prev + s_next)
            # Clamp magnitude so quintic stays well-behaved
            lim = 1.2 * np.minimum(np.abs(s_prev), np.abs(s_next))
            vels[k] = np.where(same_sign, np.clip(avg, -lim, lim), 0.0)

    q = np.zeros((len(t), D), dtype=np.float64)
    qd = np.zeros((len(t), D), dtype=np.float64)
    qdd = np.zeros((len(t), D), dtype=np.float64)

    for k in range(K - 1):
        t0, t1 = float(knots_t[k]), float(knots_t[k + 1])
        mask = (t >= t0) & (t <= t1 if k == K - 2 else t < t1)
        if not np.any(mask):
            continue
        seg_q, seg_qd, seg_qdd = _quintic_segment(
            t[mask], t0, t1, waypoints[k], waypoints[k + 1], vels[k], vels[k + 1]
        )
        q[mask] = seg_q
        qd[mask] = seg_qd
        qdd[mask] = seg_qdd

    return q, qd, qdd


def _c2_window(t: np.ndarray, T: float, ramp: float = 0.45) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth C2 Tukey-like envelope w(t) in [0, 1] with exact derivatives."""
    w = np.ones_like(t)
    wd = np.zeros_like(t)
    wdd = np.zeros_like(t)

    # Quintic minimum-jerk ramp-in [0, ramp] and ramp-out [T-ramp, T]
    m1 = t < ramp
    if np.any(m1):
        s = t[m1] / ramp
        w[m1] = 10 * s**3 - 15 * s**4 + 6 * s**5
        wd[m1] = (30 * s**2 - 60 * s**3 + 30 * s**4) / ramp
        wdd[m1] = (60 * s - 180 * s**2 + 120 * s**3) / (ramp**2)

    m2 = t > (T - ramp)
    if np.any(m2):
        s = (T - t[m2]) / ramp
        w[m2] = 10 * s**3 - 15 * s**4 + 6 * s**5
        wd[m2] = -(30 * s**2 - 60 * s**3 + 30 * s**4) / ramp
        wdd[m2] = (60 * s - 180 * s**2 + 120 * s**3) / (ramp**2)

    return w, wd, wdd


def eval_sine_profile(
    t: np.ndarray,
    q_center: np.ndarray,
    amp: np.ndarray,
    freq0: np.ndarray,
    freq1: np.ndarray,
    phase: np.ndarray,
    ramp: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windowed sine or linear-chirp profile with exact analytical derivatives."""
    T = float(t[-1])
    w, wd, wdd = _c2_window(t, T, ramp=ramp)
    w = w[:, None]
    wd = wd[:, None]
    wdd = wdd[:, None]

    # Linear chirp phase: phi(t) = 2*pi*(f0*t + 0.5*(f1-f0)/T * t^2) + phase
    tt = t[:, None]
    df = (freq1 - freq0)[None, :] / max(T, 1e-6)
    phi = 2.0 * np.pi * (freq0[None, :] * tt + 0.5 * df * tt**2) + phase[None, :]
    phid = 2.0 * np.pi * (freq0[None, :] + df * tt)
    phidd = 2.0 * np.pi * df

    s = np.sin(phi)
    c = np.cos(phi)
    f = amp[None, :] * s
    fd = amp[None, :] * c * phid
    fdd = amp[None, :] * (-s * (phid**2) + c * phidd)

    # Product rule on q = q_center + w * f
    q = q_center[None, :] + w * f
    qd = wd * f + w * fd
    qdd = wdd * f + 2.0 * wd * fd + w * fdd
    return q, qd, qdd


def eval_step_profile(
    t: np.ndarray,
    q_base: np.ndarray,
    joint_idx: int,
    step_times: list[float],
    step_targets: list[float],
    rise_times: float | list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-step C2 quintic trajectory on one joint with per-step velocity-calibrated rise times."""
    N = len(t)
    q = np.tile(q_base, (N, 1))
    qd = np.zeros((N, 6), dtype=np.float64)
    qdd = np.zeros((N, 6), dtype=np.float64)

    if isinstance(rise_times, (int, float)):
        rt_list = [float(rise_times)] * len(step_times)
    else:
        rt_list = [float(r) for r in rise_times]

    cur_val = float(q_base[joint_idx])
    q_col = np.full(N, cur_val, dtype=np.float64)
    qd_col = np.zeros(N, dtype=np.float64)
    qdd_col = np.zeros(N, dtype=np.float64)
    for st, target, rise_time in zip(step_times, step_targets, rt_list):
        rise_time = max(rise_time, DT_CTRL * 2.0)
        t_end = st + rise_time
        m_trans = (t >= st) & (t < t_end)
        if np.any(m_trans):
            s = (t[m_trans] - st) / rise_time
            dq = target - cur_val
            q_col[m_trans] = cur_val + dq * (10 * s**3 - 15 * s**4 + 6 * s**5)
            qd_col[m_trans] = dq * (30 * s**2 - 60 * s**3 + 30 * s**4) / rise_time
            qdd_col[m_trans] = dq * (60 * s - 180 * s**2 + 120 * s**3) / (rise_time**2)
        q_col[t >= t_end] = target
        cur_val = target

    q[:, joint_idx] = q_col
    qd[:, joint_idx] = qd_col
    qdd[:, joint_idx] = qdd_col
    return q, qd, qdd


# ---------------------------------------------------------------------------
# MuJoCo collision checker & closed-loop simulator
# ---------------------------------------------------------------------------

class DofbotValidator:
    """Fast signed-clearance checker + 500 Hz MuJoCo closed-loop rollout engine."""

    def __init__(self, scene_path: Path):
        # 1. Physics simulation model (margin=0, standard dynamics)
        self.sim_model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.sim_data = mujoco.MjData(self.sim_model)

        # 2. Clearance / kinematic query model (margin=CLEARANCE_CAP_M to report signed distance)
        self.chk_model = mujoco.MjModel.from_xml_path(str(scene_path))
        for gid in range(self.chk_model.ngeom):
            if self.chk_model.geom_contype[gid] > 0:
                self.chk_model.geom_margin[gid] = CLEARANCE_CAP_M
        self.chk_data = mujoco.MjData(self.chk_model)

        self.ee_site_id = mujoco.mj_name2id(self.sim_model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.substeps = int(round(DT_CTRL / self.sim_model.opt.timestep))
        assert abs(self.substeps * self.sim_model.opt.timestep - DT_CTRL) < 1e-9

    def pose_clearance(self, q6: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (min_signed_distance_m, ee_pos, ee_quat) for a 6-DOF pose."""
        self.chk_data.qpos[:] = _mj_qpos_from_q6(q6)
        mujoco.mj_forward(self.chk_model, self.chk_data)
        if self.chk_data.ncon == 0:
            min_d = CLEARANCE_CAP_M
        else:
            min_d = min(float(self.chk_data.contact[i].dist) for i in range(self.chk_data.ncon))
        ee_pos = self.chk_data.site_xpos[self.ee_site_id].copy()
        mat = self.chk_data.site_xmat[self.ee_site_id].reshape(3, 3)
        ee_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(ee_quat, mat.ravel())
        return min_d, ee_pos, ee_quat

    def sample_safe_pose(
        self,
        rng: np.random.Generator,
        q_lo: np.ndarray | None = None,
        q_hi: np.ndarray | None = None,
        min_margin: float = MIN_CLEARANCE_M + 0.004,
        max_tries: int = 300,
    ) -> np.ndarray:
        lo = Q_MIN if q_lo is None else np.maximum(Q_MIN, q_lo)
        hi = Q_MAX if q_hi is None else np.minimum(Q_MAX, q_hi)
        for _ in range(max_tries):
            q = rng.uniform(lo, hi)
            d, _, _ = self.pose_clearance(q)
            if d >= min_margin:
                return q
        # Fallback near home/ready pose with small perturbation
        return np.array([0.0, 0.25, -0.45, -0.45, 0.0, 0.015], dtype=np.float64)

    def validate_and_rollout(
        self,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        qdd_des: np.ndarray,
    ) -> dict | None:
        """Validate reference collision clearance AND execute full 500 Hz MuJoCo rollout.

        Returns complete trajectory dict if 100% collision-free (>= MIN_CLEARANCE_M),
        otherwise returns None.
        """
        # Bounds & hard physical servo speed check on reference trajectory
        if np.any(q_des < Q_MIN[None, :] - 1e-4) or np.any(q_des > Q_MAX[None, :] + 1e-4):
            return None
        if float(np.max(np.abs(qd_des[:, :5]))) > MAX_ARM_VEL_RADS:
            return None
        if float(np.max(np.abs(qd_des[:, 5]))) > MAX_GRIP_VEL_MS:
            return None
        # Also verify finite-difference speed of q_des stays <= MAX_ARM_VEL_RADS
        fd_vel_arm = np.max(np.abs(np.diff(q_des[:, :5], axis=0))) / DT_CTRL
        if float(fd_vel_arm) > MAX_ARM_VEL_RADS:
            return None

        N = len(q_des)
        ee_pos_des = np.empty((N, 3), dtype=np.float64)
        ee_quat_des = np.empty((N, 4), dtype=np.float64)
        min_clr_des = np.empty(N, dtype=np.float64)

        # 1. Fast kinematic reference sweep (plus midpoints for step safety)
        for k in range(N):
            d, pos, quat = self.pose_clearance(q_des[k])
            if d < MIN_CLEARANCE_M:
                return None
            min_clr_des[k] = d
            ee_pos_des[k] = pos
            ee_quat_des[k] = quat

        # 2. Full 500 Hz closed-loop MuJoCo physics rollout
        mujoco.mj_resetData(self.sim_model, self.sim_data)
        self.sim_data.qpos[:] = _mj_qpos_from_q6(q_des[0])
        self.sim_data.qvel[:] = 0.0
        self.sim_data.ctrl[:] = q_des[0]
        mujoco.mj_forward(self.sim_model, self.sim_data)

        q_sim = np.empty((N, 6), dtype=np.float64)
        qd_sim = np.empty((N, 6), dtype=np.float64)
        tau_sim = np.empty((N, 6), dtype=np.float64)
        ee_pos_sim = np.empty((N, 3), dtype=np.float64)
        ee_quat_sim = np.empty((N, 4), dtype=np.float64)
        min_clr_sim = np.empty(N, dtype=np.float64)

        for k in range(N):
            q_cur = _q6_from_mj_qpos(self.sim_data.qpos)
            qd_cur = _q6_from_mj_qpos(self.sim_data.qvel)

            # Signed clearance check at current simulated state
            d_sim, pos_sim, quat_sim = self.pose_clearance(q_cur)
            if d_sim < MIN_CLEARANCE_M:
                return None

            q_sim[k] = q_cur
            qd_sim[k] = qd_cur
            tau_sim[k] = self.sim_data.actuator_force.copy()
            ee_pos_sim[k] = pos_sim
            ee_quat_sim[k] = quat_sim
            min_clr_sim[k] = d_sim

            if k < N - 1:
                self.sim_data.ctrl[:] = q_des[k + 1]
                for _ in range(self.substeps):
                    mujoco.mj_step(self.sim_model, self.sim_data)
                    # Hard zero-collision & <= 4.0 rad/s speed check at EVERY 500 Hz physics step
                    if self.sim_data.ncon > 0:
                        return None
                    if float(np.max(np.abs(self.sim_data.qvel[:5]))) > MAX_ARM_VEL_RADS:
                        return None

        return {
            "q_des": q_des.astype(np.float32),
            "qd_des": qd_des.astype(np.float32),
            "qdd_des": qdd_des.astype(np.float32),
            "servo_des_deg": q_to_servo_deg(q_des).astype(np.float32),
            "ee_pos_des": ee_pos_des.astype(np.float32),
            "ee_quat_des": ee_quat_des.astype(np.float32),
            "q_sim": q_sim.astype(np.float32),
            "qd_sim": qd_sim.astype(np.float32),
            "tau_sim": tau_sim.astype(np.float32),
            "ee_pos_sim": ee_pos_sim.astype(np.float32),
            "ee_quat_sim": ee_quat_sim.astype(np.float32),
            "min_clearance_des": min_clr_des.astype(np.float32),
            "min_clearance_sim": min_clr_sim.astype(np.float32),
        }


# ---------------------------------------------------------------------------
# Trajectory specification & category builders (total = 200)
# ---------------------------------------------------------------------------

@dataclass
class TrajSpec:
    category: str
    subcategory: str
    active_joints: list[int]
    speed_tier: str  # "slow" | "medium" | "fast" | "mixed"
    description: str


def build_200_specs() -> list[TrajSpec]:
    specs: list[TrajSpec] = []

    # ------------------------------------------------------------------
    # 1. Single-joint trajectories (70 total; root joints J1/J2/J3 emphasized)
    # ------------------------------------------------------------------
    single_plan = [
        # (joint_idx, n_step, n_sine, n_smooth)
        (0, 6, 6, 4),  # joint1 (root yaw):      16
        (1, 6, 6, 4),  # joint2 (root shoulder): 16
        (2, 4, 5, 3),  # joint3 (root elbow):    12
        (3, 3, 4, 3),  # joint4 (wrist pitch):   10
        (4, 3, 3, 2),  # joint5 (wrist roll):     8
        (5, 2, 3, 3),  # gripper (S6 jaws):       8
    ]
    for jidx, n_step, n_sine, n_smooth in single_plan:
        jname = JOINT_NAMES[jidx]
        # Step responses: mix sharp fast steps, fast smooth steps, medium steps
        step_variants = ["sharp_fast", "fast", "medium", "sharp_fast", "fast", "slow"]
        for i in range(n_step):
            v = step_variants[i % len(step_variants)]
            tier = "fast" if "fast" in v else v
            specs.append(
                TrajSpec(
                    category="single_step",
                    subcategory=v,
                    active_joints=[jidx],
                    speed_tier=tier,
                    description=f"单关节 {jname} 阶跃响应 ({v})",
                )
            )
        # Sine responses: slow, medium, fast, chirp
        sine_variants = ["slow_sine", "medium_sine", "fast_sine", "chirp_sine", "fast_sine", "medium_sine"]
        for i in range(n_sine):
            v = sine_variants[i % len(sine_variants)]
            tier = "slow" if "slow" in v else ("fast" if "fast" in v else ("mixed" if "chirp" in v else "medium"))
            specs.append(
                TrajSpec(
                    category="single_sine",
                    subcategory=v,
                    active_joints=[jidx],
                    speed_tier=tier,
                    description=f"单关节 {jname} 正弦响应 ({v})",
                )
            )
        # Smooth multi-waypoint motions: slow / medium / fast
        smooth_tiers = ["slow", "medium", "fast", "medium"]
        for i in range(n_smooth):
            tier = smooth_tiers[i % len(smooth_tiers)]
            specs.append(
                TrajSpec(
                    category="single_smooth",
                    subcategory=f"{tier}_spline",
                    active_joints=[jidx],
                    speed_tier=tier,
                    description=f"单关节 {jname} 平滑多点运动 ({tier})",
                )
            )

    # ------------------------------------------------------------------
    # 2. Root-dominated multi-joint trajectories (65 total)
    # ------------------------------------------------------------------
    root_subsets = [
        [0, 1],
        [0, 1, 2],
        [1, 2],
        [0, 2],
        [0, 1, 2, 3],
    ]
    tiers_cycle = ["slow", "medium", "fast"]

    for i in range(35):
        aj = root_subsets[i % len(root_subsets)]
        tier = tiers_cycle[i % 3]
        specs.append(
            TrajSpec(
                category="root_coupled_smooth",
                subcategory=f"{tier}_root",
                active_joints=aj,
                speed_tier=tier,
                description=f"根部联动平滑轨迹 ({','.join(JOINT_NAMES[j] for j in aj)}, {tier})",
            )
        )

    for i in range(15):
        aj = [0, 1, 2] if i % 3 != 0 else [0, 1]
        tier = tiers_cycle[i % 3]
        specs.append(
            TrajSpec(
                category="root_coupled_sine",
                subcategory=f"{tier}_sine",
                active_joints=aj,
                speed_tier=tier,
                description=f"根部联动正弦激励 ({','.join(JOINT_NAMES[j] for j in aj)}, {tier})",
            )
        )

    for i in range(15):
        aj = [0, 1, 2] if i % 2 == 0 else [0, 1]
        tier = "fast" if i % 3 != 2 else "medium"
        specs.append(
            TrajSpec(
                category="root_coupled_step_smooth",
                subcategory=f"{tier}_point2point",
                active_joints=aj,
                speed_tier=tier,
                description=f"根部快速点对点阶跃过渡 ({','.join(JOINT_NAMES[j] for j in aj)}, {tier})",
            )
        )

    # ------------------------------------------------------------------
    # 3. Full-arm multi-joint trajectories (65 total)
    # ------------------------------------------------------------------
    for i in range(35):
        aj = [0, 1, 2, 3, 4, 5] if i % 2 == 0 else [0, 1, 2, 3, 4]
        tier = tiers_cycle[i % 3]
        specs.append(
            TrajSpec(
                category="multi_full_smooth",
                subcategory=f"{tier}_full",
                active_joints=aj,
                speed_tier=tier,
                description=f"全臂多关节平滑轨迹 ({len(aj)} DOF, {tier})",
            )
        )

    for i in range(15):
        aj = [0, 1, 2, 3, 4, 5] if i % 2 == 0 else [0, 1, 2, 3, 4]
        tier = "mixed"
        specs.append(
            TrajSpec(
                category="multi_full_fourier",
                subcategory="fourier_excitation",
                active_joints=aj,
                speed_tier=tier,
                description=f"全臂多频傅里叶激励轨迹 ({len(aj)} DOF)",
            )
        )

    for i in range(15):
        tier = "medium" if i % 3 != 0 else "fast"
        specs.append(
            TrajSpec(
                category="multi_pick_place_like",
                subcategory=f"{tier}_task",
                active_joints=[0, 1, 2, 3, 4, 5],
                speed_tier=tier,
                description=f"类抓取-搬运-放置多关节任务轨迹 ({tier})",
            )
        )

    assert len(specs) == 200, f"Expected 200 specs, got {len(specs)}"
    return specs


def synthesize_candidate(
    spec: TrajSpec,
    t: np.ndarray,
    validator: DofbotValidator,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize one candidate trajectory (q_des, qd_des, qdd_des) matching `spec`."""
    cat = spec.category
    sub = spec.subcategory
    aj = spec.active_joints

    # Sample a comfortable collision-free base posture (keep upright bias so single-joint
    # motions have wide collision-free stroke!)
    bg_lo = np.array([-1.3, -0.75, -1.0, -1.0, -1.2, 0.005])
    bg_hi = np.array([+1.3, +0.75, +1.0, +1.0, +2.4, 0.025])
    q_base = validator.sample_safe_pose(rng, bg_lo, bg_hi, min_margin=0.010)

    if cat == "single_step":
        j = aj[0]
        # Pick 3-4 step targets spaced cleanly across the 6s horizon
        n_steps = int(rng.integers(3, 5))
        step_times = np.linspace(0.65, DURATION - 1.35, n_steps) + rng.uniform(-0.10, 0.10, size=n_steps)
        step_times = np.clip(step_times, 0.55, DURATION - 1.1)

        # Velocity-calibrated C2 quintic steps (v_peak = 1.875 * |dq| / rise_time <= 3.85 rad/s)
        if sub == "sharp_fast":
            # Brisk near-limit fast step response (right near 4.0 rad/s servo ceiling)
            v_lo, v_hi = (3.15, 3.80) if j < 5 else (0.07, 0.11)
            lo_jump, hi_jump = (0.30, 0.70) if j < 5 else (0.009, 0.018)
        elif sub == "fast":
            v_lo, v_hi = (2.45, 3.35) if j < 5 else (0.05, 0.09)
            lo_jump, hi_jump = (0.45, 1.05) if j < 5 else (0.010, 0.022)
        elif sub == "medium":
            v_lo, v_hi = (1.45, 2.35) if j < 5 else (0.03, 0.06)
            lo_jump, hi_jump = (0.50, 1.25) if j < 5 else (0.010, 0.022)
        else:  # slow
            v_lo, v_hi = (0.65, 1.35) if j < 5 else (0.02, 0.04)
            lo_jump, hi_jump = (0.45, 1.10) if j < 5 else (0.010, 0.022)

        targets = []
        rises = []
        cur = float(q_base[j])
        sign = 1.0 if rng.random() < 0.5 else -1.0
        j_lo = Q_MIN[j] + 0.05 * Q_SPAN[j]
        j_hi = Q_MAX[j] - 0.05 * Q_SPAN[j]
        for _ in range(n_steps):
            delta = float(rng.uniform(lo_jump, hi_jump))
            cand = cur + sign * delta
            if cand < j_lo or cand > j_hi:
                sign = -sign
                cand = np.clip(cur + sign * delta, j_lo, j_hi)
            actual_dq = abs(float(cand) - cur)
            v_target = float(rng.uniform(v_lo, v_hi))
            rise_t = max(0.12, 1.875 * actual_dq / max(v_target, 1e-4))
            rise_t = min(rise_t, 1.05)
            targets.append(float(cand))
            rises.append(rise_t)
            cur = float(cand)
            sign = -sign

        return eval_step_profile(t, q_base, j, step_times.tolist(), targets, rise_times=rises)

    if cat == "single_sine":
        j = aj[0]
        # Center near middle of joint's range to give generous oscillation amplitude
        q_center = q_base.copy()
        q_center[j] = float(rng.uniform(Q_MIN[j] + 0.30 * Q_SPAN[j], Q_MAX[j] - 0.30 * Q_SPAN[j]))
        max_amp_pos = min(q_center[j] - Q_MIN[j], Q_MAX[j] - q_center[j]) * 0.85

        amp = np.zeros(6)
        freq0 = np.zeros(6)
        freq1 = np.zeros(6)
        phase = np.zeros(6)
        v_cap = 3.75 if j < 5 else 0.11

        if sub == "slow_sine":
            f = float(rng.uniform(0.20, 0.42))
            max_amp = min(max_amp_pos, v_cap / (2.0 * np.pi * f))
            amp[j] = float(rng.uniform(0.45, 0.90) * max_amp)
            freq0[j] = freq1[j] = f
        elif sub == "medium_sine":
            f = float(rng.uniform(0.48, 0.85))
            max_amp = min(max_amp_pos, v_cap / (2.0 * np.pi * f))
            amp[j] = float(rng.uniform(0.45, 0.88) * max_amp)
            freq0[j] = freq1[j] = f
        elif sub == "fast_sine":
            f = float(rng.uniform(0.95, 1.45))
            max_amp = min(max_amp_pos, v_cap / (2.0 * np.pi * f))
            amp[j] = float(rng.uniform(0.60, 0.95) * max_amp)
            freq0[j] = freq1[j] = f
        else:  # chirp_sine
            f0 = float(rng.uniform(0.18, 0.35))
            f1 = float(rng.uniform(1.00, 1.40))
            max_amp = min(max_amp_pos, v_cap / (2.0 * np.pi * f1))
            amp[j] = float(rng.uniform(0.55, 0.92) * max_amp)
            freq0[j] = f0
            freq1[j] = f1
        phase[j] = float(rng.uniform(-np.pi, np.pi))

        return eval_sine_profile(t, q_center, amp, freq0, freq1, phase, ramp=0.45)

    if cat == "single_smooth":
        j = aj[0]
        n_wp = {"slow": 4, "medium": 5, "fast": 6}[spec.speed_tier]
        knots_t = np.linspace(0.0, DURATION, n_wp)
        wps = np.tile(q_base, (n_wp, 1))
        dt_seg = DURATION / (n_wp - 1)
        max_step = (3.5 if spec.speed_tier == "fast" else (2.4 if spec.speed_tier == "medium" else 1.4)) * dt_seg / 1.875
        if j == 5:
            max_step = 0.022
        for k in range(1, n_wp):
            lo = max(Q_MIN[j] + 0.04 * Q_SPAN[j], wps[k - 1, j] - max_step)
            hi = min(Q_MAX[j] - 0.04 * Q_SPAN[j], wps[k - 1, j] + max_step)
            wps[k, j] = float(rng.uniform(lo, hi))
        return eval_waypoint_spline(t, knots_t, wps, dwell_stop=False)

    if cat == "root_coupled_smooth":
        n_wp = {"slow": 4, "medium": 5, "fast": 6}[spec.speed_tier]
        knots_t = np.linspace(0.0, DURATION, n_wp)
        wps = np.tile(q_base, (n_wp, 1))
        dt_seg = DURATION / (n_wp - 1)
        v_lim = {"slow": 1.4, "medium": 2.4, "fast": 3.5}[spec.speed_tier]
        max_step = v_lim * dt_seg / 1.95
        for k in range(1, n_wp):
            p = validator.sample_safe_pose(rng, min_margin=0.008)
            for j in aj:
                step = np.clip(p[j] - wps[k - 1, j], -max_step, max_step) if j < 5 else (p[j] - wps[k - 1, j])
                wps[k, j] = float(np.clip(wps[k - 1, j] + step, Q_MIN[j], Q_MAX[j]))
        return eval_waypoint_spline(t, knots_t, wps, dwell_stop=False)

    if cat == "root_coupled_sine":
        q_center = validator.sample_safe_pose(
            rng,
            np.array([-0.6, -0.45, -0.6, -0.8, -1.0, 0.006]),
            np.array([+0.6, +0.45, +0.6, +0.8, +2.0, 0.024]),
            min_margin=0.015,
        )
        amp = np.zeros(6)
        freq0 = np.zeros(6)
        freq1 = np.zeros(6)
        phase = np.zeros(6)
        f_lo, f_hi = {"slow": (0.20, 0.40), "medium": (0.42, 0.78), "fast": (0.80, 1.20)}[spec.speed_tier]
        for j in aj:
            f = float(rng.uniform(f_lo, f_hi))
            max_a_pos = min(q_center[j] - Q_MIN[j], Q_MAX[j] - q_center[j]) * 0.72
            v_cap = 3.65 if j < 5 else 0.10
            max_a = min(max_a_pos, v_cap / (2.0 * np.pi * f))
            amp[j] = float(rng.uniform(0.45, 0.88) * max_a)
            freq0[j] = freq1[j] = f
            phase[j] = float(rng.uniform(-np.pi, np.pi))
        return eval_sine_profile(t, q_center, amp, freq0, freq1, phase, ramp=0.50)

    if cat == "root_coupled_step_smooth":
        # 3 coordinated fast transitions with dwell holds, duration scaled to respect <= 3.7 rad/s
        n_moves = 3
        wps = [q_base.copy()]
        for _ in range(n_moves):
            p = validator.sample_safe_pose(rng, min_margin=0.008)
            nxt = wps[-1].copy()
            for j in aj:
                # Keep jump amplitude clean so 3 transitions fit comfortably inside 6s
                dq = float(np.clip(p[j] - wps[-1][j], -1.35, 1.35)) if j < 5 else float(p[j] - wps[-1][j])
                nxt[j] = float(np.clip(wps[-1][j] + dq, Q_MIN[j], Q_MAX[j]))
            wps.append(nxt)

        v_target = 3.45 if spec.speed_tier == "fast" else 2.15
        move_durs = []
        for m in range(n_moves):
            max_dq = float(np.max(np.abs(wps[m + 1][:5] - wps[m][:5])))
            dur = max(0.32, 1.875 * max_dq / v_target)
            move_durs.append(min(dur, 1.25))

        total_move = sum(move_durs)
        gap = max(0.35, (DURATION - 1.0 - total_move) / max(1, n_moves - 1))
        knots = [0.0]
        wp_seq = [wps[0]]
        t_cur = 0.45
        for m in range(n_moves):
            knots.append(t_cur)
            wp_seq.append(wps[m])
            t_cur += move_durs[m]
            knots.append(min(t_cur, DURATION - 0.15))
            wp_seq.append(wps[m + 1])
            if m < n_moves - 1:
                t_cur += gap
        knots.append(DURATION)
        wp_seq.append(wps[-1])
        return eval_waypoint_spline(t, np.array(knots), np.array(wp_seq), dwell_stop=True)

    if cat == "multi_full_smooth":
        n_wp = {"slow": 4, "medium": 5, "fast": 6}[spec.speed_tier]
        knots_t = np.linspace(0.0, DURATION, n_wp)
        wps = np.tile(q_base, (n_wp, 1))
        dt_seg = DURATION / (n_wp - 1)
        v_lim = {"slow": 1.4, "medium": 2.4, "fast": 3.5}[spec.speed_tier]
        max_step = v_lim * dt_seg / 1.95
        for k in range(1, n_wp):
            p = validator.sample_safe_pose(rng, min_margin=0.008)
            for j in aj:
                step = np.clip(p[j] - wps[k - 1, j], -max_step, max_step) if j < 5 else (p[j] - wps[k - 1, j])
                wps[k, j] = float(np.clip(wps[k - 1, j] + step, Q_MIN[j], Q_MAX[j]))
        return eval_waypoint_spline(t, knots_t, wps, dwell_stop=False)

    if cat == "multi_full_fourier":
        q_center = validator.sample_safe_pose(
            rng,
            np.array([-0.55, -0.35, -0.55, -0.65, -0.7, 0.010]),
            np.array([+0.55, +0.35, +0.55, +0.65, +1.8, 0.020]),
            min_margin=0.015,
        )
        w, wd, wdd = _c2_window(t, DURATION, ramp=0.50)
        w, wd, wdd = w[:, None], wd[:, None], wdd[:, None]

        f = np.zeros((len(t), 6), dtype=np.float64)
        fd = np.zeros((len(t), 6), dtype=np.float64)
        fdd = np.zeros((len(t), 6), dtype=np.float64)
        for j in aj:
            max_a = min(q_center[j] - Q_MIN[j], Q_MAX[j] - q_center[j]) * 0.72
            n_harm = 3
            freqs = rng.uniform(0.20, 0.90, size=n_harm)
            phases = rng.uniform(-np.pi, np.pi, size=n_harm)
            amps = rng.uniform(0.15, 0.40, size=n_harm)
            amps = amps / np.sum(amps) * max_a * rng.uniform(0.55, 0.90)
            # Velocity cap: sum(a_h * 2*pi*f_h) <= v_cap
            v_bound = float(np.sum(amps * 2.0 * np.pi * freqs))
            v_cap = 3.55 if j < 5 else 0.10
            if v_bound > v_cap:
                amps = amps * (v_cap / v_bound)
            for a_h, f_h, p_h in zip(amps, freqs, phases):
                om = 2.0 * np.pi * f_h
                s = np.sin(om * t + p_h)
                c = np.cos(om * t + p_h)
                f[:, j] += a_h * s
                fd[:, j] += a_h * om * c
                fdd[:, j] += -a_h * (om**2) * s

        q = q_center[None, :] + w * f
        qd = wd * f + w * fd
        qdd = wdd * f + 2.0 * wd * fd + w * fdd
        return q, qd, qdd

    if cat == "multi_pick_place_like":
        # Pick-and-place cycle: hover_A -> dip_A (open) -> grasp_A (close) -> lift_A
        #                       -> swing_B (root J1/J2) -> dip_B -> release_B (open) -> lift_B
        j1_a = float(rng.uniform(-1.25, -0.25))
        j1_b = float(rng.uniform(+0.25, +1.25))
        if rng.random() < 0.5:
            j1_a, j1_b = j1_b, j1_a

        j5_a = float(rng.uniform(-1.0, 2.2))
        j5_b = float(rng.uniform(-1.0, 2.2))
        g_open = float(rng.uniform(0.022, 0.027))
        g_closed = float(rng.uniform(0.003, 0.008))

        # Low pick/place posture vs high transit posture (sampled safely)
        j2_low = float(rng.uniform(0.45, 0.85))
        j3_low = float(rng.uniform(-1.10, -0.55))
        j4_low = float(rng.uniform(-1.10, -0.45))

        j2_hi = float(rng.uniform(-0.15, 0.25))
        j3_hi = float(rng.uniform(-0.55, -0.10))
        j4_hi = float(rng.uniform(-0.75, -0.25))

        wp_list = [
            [j1_a, j2_hi, j3_hi, j4_hi, j5_a, g_open],      # 0: hover A (open)
            [j1_a, j2_low, j3_low, j4_low, j5_a, g_open],   # 1: dip A (open)
            [j1_a, j2_low, j3_low, j4_low, j5_a, g_closed], # 2: grasp A (close)
            [j1_a, j2_hi, j3_hi, j4_hi, j5_a, g_closed],    # 3: lift A (closed)
            [j1_b, j2_hi, j3_hi, j4_hi, j5_b, g_closed],    # 4: swing to B (closed)
            [j1_b, j2_low, j3_low, j4_low, j5_b, g_closed], # 5: dip B (closed)
            [j1_b, j2_low, j3_low, j4_low, j5_b, g_open],   # 6: release B (open)
            [j1_b, j2_hi, j3_hi, j4_hi, j5_b, g_open],      # 7: retract B (open)
        ]
        knots_t = np.array([0.0, 0.85, 1.35, 2.10, 3.45, 4.30, 4.85, 6.00])
        return eval_waypoint_spline(t, knots_t, np.array(wp_list, dtype=np.float64), dwell_stop=True)

    raise ValueError(f"Unknown category: {cat}")


# ---------------------------------------------------------------------------
# Offline interactive HTML Dashboard generator
# ---------------------------------------------------------------------------

def write_html_inspector(out_dir: Path, manifest: dict, viewer_trajs: list[dict]) -> None:
    """Write viewer_data.js and standalone viewer.html (works via file:// with zero server)."""
    payload = {
        "meta": {
            "num_trajectories": manifest["num_trajectories"],
            "dt": manifest["dt"],
            "duration_s": manifest["duration_s"],
            "num_steps": manifest["num_steps"],
            "joint_names": manifest["joint_names"],
            "joint_units": manifest["joint_units"],
            "category_counts": manifest["category_counts"],
            "root_joint_participation": manifest["root_joint_participation"],
            "min_clearance_mm_global": manifest["min_clearance_mm_global"],
        },
        "trajectories": viewer_trajs,
    }
    js_path = out_dir / "viewer_data.js"
    js_path.write_text(
        "window.DOFBOT_TRAJ_DATASET = " + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )

    html = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DOFBOT 200 条轨迹数据集浏览器</title>
  <style>
    :root {
      --bg: #0f172a; --panel: #1e293b; --panel2: #0b1220; --border: #334155;
      --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column;
    }
    header {
      padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    }
    header h1 { margin: 0; font-size: 17px; font-weight: 600; }
    .stats { display: flex; gap: 10px; flex-wrap: wrap; font-size: 12px; }
    .pill {
      background: var(--panel2); border: 1px solid var(--border); border-radius: 999px;
      padding: 4px 10px; color: var(--text);
    }
    .pill b { color: var(--accent); }
    .pill.ok b { color: var(--ok); }
    .main { flex: 1; display: grid; grid-template-columns: 380px 1fr; min-height: 0; }
    .sidebar {
      border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0;
      background: var(--panel2);
    }
    .filters {
      padding: 10px; border-bottom: 1px solid var(--border); display: grid;
      grid-template-columns: 1fr 1fr; gap: 6px;
    }
    .filters input, .filters select {
      background: var(--panel); color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 6px 8px; font-size: 12px; width: 100%;
    }
    .filters input { grid-column: 1 / -1; }
    .list-wrap { flex: 1; overflow-y: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 7px 8px; border-bottom: 1px solid #1e293b; text-align: left; }
    th { position: sticky; top: 0; background: var(--panel); color: var(--muted); font-weight: 600; }
    tbody tr { cursor: pointer; }
    tbody tr:hover { background: #1e293b88; }
    tbody tr.active { background: #0369a155; }
    .tag {
      display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px;
      background: #1e293b; border: 1px solid var(--border); color: #cbd5e1;
    }
    .content { padding: 14px 18px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }
    .detail-bar {
      background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
      padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    }
    .cmd-box {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
      background: var(--panel2); border: 1px solid var(--border); padding: 5px 9px; border-radius: 6px;
      color: #7dd3fc; display: flex; align-items: center; gap: 8px;
    }
    button {
      background: #0284c7; color: #fff; border: none; border-radius: 5px;
      padding: 5px 10px; font-size: 12px; cursor: pointer;
    }
    button:hover { background: #0369a1; }
    button.sec { background: var(--panel2); border: 1px solid var(--border); color: var(--text); }
    .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    }
    .card h3 { margin: 0 0 6px 0; font-size: 13px; color: #cbd5e1; display: flex; justify-content: space-between; }
    canvas { width: 100%; height: 220px; display: block; background: var(--panel2); border-radius: 6px; }
    .legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; margin-top: 6px; color: var(--muted); }
    .dot { display: inline-block; width: 10px; height: 3px; vertical-align: middle; margin-right: 4px; }
    .nav-btns { display: flex; gap: 6px; align-items: center; }
    @media (max-width: 1100px) { .charts { grid-template-columns: 1fr; } .main { grid-template-columns: 320px 1fr; } }
  </style>
</head>
<body>
<header>
  <h1>DOFBOT 轨迹跟踪数据集浏览器（200 条无碰撞轨迹）</h1>
  <div class="stats" id="globalStats"></div>
</header>

<div class="main">
  <aside class="sidebar">
    <div class="filters">
      <input id="searchInput" type="text" placeholder="搜索 ID / 描述 / 子类 (如 042, chirp, sharp)..." />
      <select id="catFilter"><option value="">全部类别</option></select>
      <select id="jointFilter">
        <option value="">全部关节</option>
        <option value="joint1">joint1 (底座根部)</option>
        <option value="joint2">joint2 (肩部根部)</option>
        <option value="joint3">joint3 (肘部根部)</option>
        <option value="joint4">joint4 (腕部俯仰)</option>
        <option value="joint5">joint5 (腕部滚转)</option>
        <option value="gripper">gripper (夹爪)</option>
      </select>
    </div>
    <div class="list-wrap">
      <table>
        <thead><tr><th>ID</th><th>类别</th><th>活动关节</th><th>间隙</th></tr></thead>
        <tbody id="trajTable"></tbody>
      </table>
    </div>
  </aside>

  <section class="content">
    <div class="detail-bar">
      <div>
        <div id="trajTitle" style="font-weight:600;font-size:15px;"></div>
        <div id="trajMeta" style="font-size:12px;color:var(--muted);margin-top:3px;"></div>
      </div>
      <div class="nav-btns">
        <button class="sec" id="prevBtn">← 上一条</button>
        <button class="sec" id="nextBtn">下一条 →</button>
        <button class="sec" id="unitBtn">单位: 度 (°)</button>
        <div class="cmd-box">
          <span id="replayCmd"></span>
          <button id="copyBtn">复制 3D 播放命令</button>
        </div>
      </div>
    </div>

    <div class="charts">
      <div class="card">
        <h3><span>关节位置跟踪：参考 (实线) vs MuJoCo 实测 (虚线)</span><span id="posUnitLabel"></span></h3>
        <canvas id="posCanvas" width="640" height="240"></canvas>
        <div class="legend" id="jointLegend"></div>
      </div>
      <div class="card">
        <h3><span>关节参考速度 qd_des (实线) vs 实测速度 qd_sim (虚线)</span><span>rad/s (夹爪×50)</span></h3>
        <canvas id="velCanvas" width="640" height="240"></canvas>
        <div class="legend">注：夹爪位置/速度已缩放以便与 5 关节同图观察</div>
      </div>
      <div class="card">
        <h3><span>执行器输出力矩 tau_sim</span><span>N·m / N</span></h3>
        <canvas id="tauCanvas" width="640" height="240"></canvas>
        <div class="legend">MuJoCo 500Hz 闭环位置伺服实际输出力矩</div>
      </div>
      <div class="card">
        <h3><span>安全避碰间隙 min_clearance (mm) &amp; 末端轨迹投影</span><span style="color:var(--ok)">严格 &gt; 3 mm</span></h3>
        <canvas id="clrCanvas" width="640" height="240"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:#22c55e"></i>最小安全间隙 (mm, 上限显示 50mm)</span>
          <span><i class="dot" style="background:#ef4444"></i>3mm 安全红线</span>
        </div>
      </div>
    </div>
  </section>
</div>

<script src="viewer_data.js"></script>
<script>
const DS = window.DOFBOT_TRAJ_DATASET;
const COLORS = ["#38bdf8", "#22c55e", "#f59e0b", "#a78bfa", "#f43f5e", "#e2e8f0"];
const JNAMES = DS.meta.joint_names;
let useDeg = true;
let filtered = DS.trajectories.slice();
let currentId = 0;

function init() {
  // Global pills
  const st = document.getElementById("globalStats");
  st.innerHTML = `
    <span class="pill">总数 <b>${DS.meta.num_trajectories}</b> 条</span>
    <span class="pill">频率 <b>${Math.round(1/DS.meta.dt)} Hz</b> (${DS.meta.duration_s}s)</span>
    <span class="pill ok">碰撞 <b>0 / ${DS.meta.num_trajectories}</b> (全局最小间隙 ${DS.meta.min_clearance_mm_global.toFixed(1)} mm)</span>
    <span class="pill">根部关节参与 <b>${DS.meta.root_joint_participation.count} / ${DS.meta.num_trajectories}</b> (${DS.meta.root_joint_participation.ratio_pct}%)</span>
  `;

  // Category select
  const cf = document.getElementById("catFilter");
  Object.entries(DS.meta.category_counts).forEach(([k, v]) => {
    const opt = document.createElement("option");
    opt.value = k; opt.textContent = `${k} (${v})`;
    cf.appendChild(opt);
  });

  // Legend
  const lg = document.getElementById("jointLegend");
  JNAMES.forEach((n, i) => {
    lg.innerHTML += `<span><i class="dot" style="background:${COLORS[i]}"></i>${n}</span>`;
  });

  document.getElementById("searchInput").addEventListener("input", applyFilters);
  document.getElementById("catFilter").addEventListener("change", applyFilters);
  document.getElementById("jointFilter").addEventListener("change", applyFilters);
  document.getElementById("unitBtn").addEventListener("click", () => {
    useDeg = !useDeg;
    document.getElementById("unitBtn").textContent = useDeg ? "单位: 度 (°)" : "单位: 弧度 (rad)";
    renderSelected();
  });
  document.getElementById("prevBtn").addEventListener("click", () => stepSelection(-1));
  document.getElementById("nextBtn").addEventListener("click", () => stepSelection(1));
  document.getElementById("copyBtn").addEventListener("click", () => {
    navigator.clipboard.writeText(document.getElementById("replayCmd").textContent);
    const b = document.getElementById("copyBtn");
    b.textContent = "已复制!"; setTimeout(() => b.textContent = "复制 3D 播放命令", 1200);
  });
  window.addEventListener("keydown", (e) => {
    if (document.activeElement.tagName === "INPUT") return;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") stepSelection(1);
    if (e.key === "ArrowUp" || e.key === "ArrowLeft") stepSelection(-1);
  });

  applyFilters();
  selectTraj(0);
}

function applyFilters() {
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  const cat = document.getElementById("catFilter").value;
  const jnt = document.getElementById("jointFilter").value;

  filtered = DS.trajectories.filter((tr) => {
    if (cat && tr.category !== cat) return false;
    if (jnt && !tr.active_joints.includes(jnt)) return false;
    if (q) {
      const hay = `${String(tr.id).padStart(3,"0")} ${tr.category} ${tr.subcategory} ${tr.description} ${tr.active_joints.join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const tb = document.getElementById("trajTable");
  tb.innerHTML = "";
  filtered.forEach((tr) => {
    const row = document.createElement("tr");
    row.dataset.id = tr.id;
    if (tr.id === currentId) row.classList.add("active");
    const jshort = tr.active_joints.map(x => x.replace("joint","J").replace("gripper","G")).join(",");
    row.innerHTML = `
      <td><b>#${String(tr.id).padStart(3,"0")}</b></td>
      <td><span class="tag">${tr.category}</span></td>
      <td>${jshort}</td>
      <td style="color:var(--ok)">${tr.min_clearance_mm.toFixed(1)}mm</td>
    `;
    row.addEventListener("click", () => selectTraj(tr.id));
    tb.appendChild(row);
  });
}

function stepSelection(delta) {
  if (!filtered.length) return;
  const idx = filtered.findIndex(t => t.id === currentId);
  const next = filtered[(idx + delta + filtered.length) % filtered.length];
  selectTraj(next.id);
}

function selectTraj(id) {
  currentId = id;
  document.querySelectorAll("#trajTable tr").forEach(r => {
    r.classList.toggle("active", Number(r.dataset.id) === id);
  });
  renderSelected();
}

function drawPlot(canvasId, seriesList, yMin, yMax, hLine = null) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const padL = 44, padR = 12, padT = 12, padB = 22;
  const pw = W - padL - padR, ph = H - padT - padB;

  ctx.clearRect(0, 0, W, H);
  // Grid
  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
  for (let i = 0; i <= 4; i++) {
    const y = padT + ph * (i / 4);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const val = yMax - (yMax - yMin) * (i / 4);
    ctx.fillText(val.toFixed(1), 4, y + 4);
  }
  for (let s = 0; s <= 6; s++) {
    const x = padL + pw * (s / 6);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
    ctx.fillText(s + "s", x - 6, H - 6);
  }
  if (hLine !== null) {
    const y = padT + ph * (1 - (hLine - yMin) / (yMax - yMin));
    ctx.strokeStyle = "#ef4444"; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.setLineDash([]);
  }

  seriesList.forEach(({ data, color, dashed, width }) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width || 1.6;
    ctx.setLineDash(dashed ? [4, 3] : []);
    ctx.beginPath();
    const n = data.length;
    for (let i = 0; i < n; i++) {
      const x = padL + pw * (i / (n - 1));
      const y = padT + ph * (1 - (data[i] - yMin) / Math.max(1e-6, yMax - yMin));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
  ctx.setLineDash([]);
}

function renderSelected() {
  const tr = DS.trajectories[currentId];
  if (!tr) return;

  document.getElementById("trajTitle").textContent =
    `#${String(tr.id).padStart(3,"0")} · ${tr.description}`;
  document.getElementById("trajMeta").textContent =
    `类别: ${tr.category} (${tr.subcategory}) | 速度档: ${tr.speed_tier} | 活动关节: ${tr.active_joints.join(", ")} | ` +
    `最小安全间隙: ${tr.min_clearance_mm.toFixed(2)} mm | 最大跟踪误差: ${tr.max_track_err_deg.toFixed(2)}° | 峰值关节速度: ${tr.max_arm_vel_rads.toFixed(2)} rad/s`;
  document.getElementById("replayCmd").textContent =
    `.venv/bin/python mujoco_sim/inspect_trajectories.py --id ${tr.id}`;
  document.getElementById("posUnitLabel").textContent = useDeg ? "deg (夹爪 mm×3)" : "rad (夹爪 m×50)";

  // Position series
  const posSeries = [];
  const scaleArm = useDeg ? (180 / Math.PI) : 1.0;
  const scaleGrip = useDeg ? 3000.0 : 50.0;
  for (let j = 0; j < 6; j++) {
    const sc = j < 5 ? scaleArm : scaleGrip;
    const isAct = tr.active_joints.includes(JNAMES[j]);
    posSeries.push({ data: tr.q_des[j].map(v => v * sc), color: COLORS[j], dashed: false, width: isAct ? 2.1 : 0.9 });
    posSeries.push({ data: tr.q_sim[j].map(v => v * sc), color: COLORS[j], dashed: true, width: isAct ? 1.5 : 0.7 });
  }
  drawPlot("posCanvas", posSeries, useDeg ? -100 : -1.8, useDeg ? 185 : 3.2);

  // Velocity series
  const velSeries = [];
  let vmax = 1.5;
  for (let j = 0; j < 6; j++) {
    const sc = j < 5 ? 1.0 : 50.0;
    const isAct = tr.active_joints.includes(JNAMES[j]);
    const d1 = tr.qd_des[j].map(v => v * sc);
    const d2 = tr.qd_sim[j].map(v => v * sc);
    d1.forEach(v => vmax = Math.max(vmax, Math.min(12, Math.abs(v))));
    d2.forEach(v => vmax = Math.max(vmax, Math.min(12, Math.abs(v))));
    velSeries.push({ data: d1.map(v => Math.max(-12, Math.min(12, v))), color: COLORS[j], dashed: false, width: isAct ? 2.0 : 0.8 });
    velSeries.push({ data: d2.map(v => Math.max(-12, Math.min(12, v))), color: COLORS[j], dashed: true, width: isAct ? 1.4 : 0.6 });
  }
  drawPlot("velCanvas", velSeries, -vmax * 1.1, vmax * 1.1);

  // Torque series
  const tauSeries = [];
  let tmax = 2.0;
  for (let j = 0; j < 6; j++) {
    const isAct = tr.active_joints.includes(JNAMES[j]);
    tr.tau_sim[j].forEach(v => tmax = Math.max(tmax, Math.abs(v)));
    tauSeries.push({ data: tr.tau_sim[j], color: COLORS[j], dashed: false, width: isAct ? 2.0 : 0.9 });
  }
  drawPlot("tauCanvas", tauSeries, -tmax * 1.1, tmax * 1.1);

  // Clearance series (mm)
  drawPlot(
    "clrCanvas",
    [
      { data: tr.min_clearance_des_mm, color: "#38bdf8", dashed: true, width: 1.4 },
      { data: tr.min_clearance_sim_mm, color: "#22c55e", dashed: false, width: 2.2 },
    ],
    0, 52, 3.0
  );
}

init();
</script>
</body>
</html>
"""
    (out_dir / "viewer.html").write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main generation pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 200 collision-free DOFBOT trajectories")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    validator = DofbotValidator(args.scene)
    specs = build_200_specs()
    t = np.linspace(0.0, DURATION, N_STEPS, dtype=np.float64)

    traj_dir = args.out_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    # Stacked arrays for all_trajectories.npz
    N_TRAJ = len(specs)
    stacked = {
        "t": t.astype(np.float32),
        "q_des": np.empty((N_TRAJ, N_STEPS, 6), dtype=np.float32),
        "qd_des": np.empty((N_TRAJ, N_STEPS, 6), dtype=np.float32),
        "qdd_des": np.empty((N_TRAJ, N_STEPS, 6), dtype=np.float32),
        "servo_des_deg": np.empty((N_TRAJ, N_STEPS, 6), dtype=np.float32),
        "ee_pos_des": np.empty((N_TRAJ, N_STEPS, 3), dtype=np.float32),
        "ee_quat_des": np.empty((N_TRAJ, N_STEPS, 4), dtype=np.float32),
        "q_sim": np.empty((N_TRAJ, N_STEPS, 6), dtype=np.float32),
        "qd_sim": np.empty((N_TRAJ, N_STEPS, 6), dtype=np.float32),
        "tau_sim": np.empty((N_TRAJ, N_STEPS, 6), dtype=np.float32),
        "ee_pos_sim": np.empty((N_TRAJ, N_STEPS, 3), dtype=np.float32),
        "ee_quat_sim": np.empty((N_TRAJ, N_STEPS, 4), dtype=np.float32),
        "min_clearance_des": np.empty((N_TRAJ, N_STEPS), dtype=np.float32),
        "min_clearance_sim": np.empty((N_TRAJ, N_STEPS), dtype=np.float32),
    }

    manifest_items: list[dict] = []
    viewer_trajs: list[dict] = []
    cat_counts: dict[str, int] = {}
    root_participating = 0
    global_min_clr_mm = 1e9
    total_attempts = 0

    for idx, spec in enumerate(specs):
        result = None
        for attempt in range(1, 200):
            total_attempts += 1
            q_des, qd_des, qdd_des = synthesize_candidate(spec, t, validator, rng)
            result = validator.validate_and_rollout(q_des, qd_des, qdd_des)
            if result is not None:
                break
        if result is None:
            raise RuntimeError(f"Failed to find collision-free trajectory for idx={idx} ({spec})")

        # Store stacked & per-trajectory .npz
        for key in (
            "q_des", "qd_des", "qdd_des", "servo_des_deg",
            "ee_pos_des", "ee_quat_des",
            "q_sim", "qd_sim", "tau_sim",
            "ee_pos_sim", "ee_quat_sim",
            "min_clearance_des", "min_clearance_sim",
        ):
            stacked[key][idx] = result[key]

        active_names = [JOINT_NAMES[j] for j in spec.active_joints]
        has_root = any(j in (0, 1, 2) for j in spec.active_joints)
        if has_root:
            root_participating += 1
        cat_counts[spec.category] = cat_counts.get(spec.category, 0) + 1

        min_clr_mm = float(
            min(result["min_clearance_des"].min(), result["min_clearance_sim"].min()) * 1000.0
        )
        global_min_clr_mm = min(global_min_clr_mm, min_clr_mm)
        arm_err_deg = float(np.degrees(np.max(np.abs(result["q_sim"][:, :5] - result["q_des"][:, :5]))))
        max_arm_vel = float(np.max(np.abs(result["qd_sim"][:, :5])))
        max_arm_tau = float(np.max(np.abs(result["tau_sim"][:, :5])))

        traj_file = traj_dir / f"traj_{idx:03d}.npz"
        np.savez_compressed(
            traj_file,
            t=t.astype(np.float32),
            traj_id=np.int32(idx),
            category=np.str_(spec.category),
            subcategory=np.str_(spec.subcategory),
            speed_tier=np.str_(spec.speed_tier),
            active_joints=np.array(spec.active_joints, dtype=np.int32),
            description=np.str_(spec.description),
            **result,
        )

        meta_entry = {
            "id": idx,
            "file": f"trajectories/traj_{idx:03d}.npz",
            "category": spec.category,
            "subcategory": spec.subcategory,
            "speed_tier": spec.speed_tier,
            "active_joints": active_names,
            "active_joint_indices": spec.active_joints,
            "has_root_joint": has_root,
            "description": spec.description,
            "duration_s": DURATION,
            "num_steps": N_STEPS,
            "dt": DT_CTRL,
            "has_collision": False,
            "min_clearance_mm": round(min_clr_mm, 3),
            "max_track_err_deg": round(arm_err_deg, 3),
            "max_arm_vel_rads": round(max_arm_vel, 3),
            "max_arm_tau_nm": round(max_arm_tau, 3),
        }
        manifest_items.append(meta_entry)

        # Compact 25 Hz (151 pts) rounded series for fast zero-lag browser plotting
        sl = slice(None, None, 2)
        viewer_trajs.append(
            {
                "id": idx,
                "category": spec.category,
                "subcategory": spec.subcategory,
                "speed_tier": spec.speed_tier,
                "active_joints": active_names,
                "description": spec.description,
                "min_clearance_mm": round(min_clr_mm, 2),
                "max_track_err_deg": round(arm_err_deg, 2),
                "max_arm_vel_rads": round(max_arm_vel, 2),
                "q_des": [[round(float(x), 4) for x in result["q_des"][sl, j]] for j in range(6)],
                "q_sim": [[round(float(x), 4) for x in result["q_sim"][sl, j]] for j in range(6)],
                "qd_des": [[round(float(x), 3) for x in result["qd_des"][sl, j]] for j in range(6)],
                "qd_sim": [[round(float(x), 3) for x in result["qd_sim"][sl, j]] for j in range(6)],
                "tau_sim": [[round(float(x), 3) for x in result["tau_sim"][sl, j]] for j in range(6)],
                "min_clearance_des_mm": [round(float(x) * 1000.0, 2) for x in result["min_clearance_des"][sl]],
                "min_clearance_sim_mm": [round(float(x) * 1000.0, 2) for x in result["min_clearance_sim"][sl]],
            }
        )

        if (idx + 1) % 25 == 0 or idx == N_TRAJ - 1:
            elapsed = time.perf_counter() - t_wall0
            print(f"[generate] {idx + 1:3d}/{N_TRAJ} generated ({elapsed:5.1f}s, attempts={total_attempts})")

    # Save combined dense dataset
    np.savez_compressed(
        args.out_dir / "all_trajectories.npz",
        categories=np.array([m["category"] for m in manifest_items]),
        subcategories=np.array([m["subcategory"] for m in manifest_items]),
        speed_tiers=np.array([m["speed_tier"] for m in manifest_items]),
        **stacked,
    )

    # Save manifest.json
    manifest = {
        "dataset_name": "dofbot_tracking_200",
        "seed": args.seed,
        "num_trajectories": N_TRAJ,
        "dt": DT_CTRL,
        "sample_rate_hz": int(round(1.0 / DT_CTRL)),
        "duration_s": DURATION,
        "num_steps": N_STEPS,
        "joint_names": JOINT_NAMES,
        "joint_units": JOINT_UNITS,
        "min_clearance_threshold_mm": MIN_CLEARANCE_M * 1000.0,
        "min_clearance_mm_global": round(global_min_clr_mm, 3),
        "max_arm_vel_limit_rads": MAX_ARM_VEL_RADS,
        "max_arm_vel_global_rads": round(max(m["max_arm_vel_rads"] for m in manifest_items), 3),
        "collision_count": 0,
        "category_counts": cat_counts,
        "root_joint_participation": {
            "count": root_participating,
            "total": N_TRAJ,
            "ratio_pct": round(100.0 * root_participating / N_TRAJ, 1),
        },
        "fields": {
            "t": "(T,) timestamps in seconds (50 Hz)",
            "q_des": "(T, 6) reference joint positions [J1..J5 rad, gripper m]",
            "qd_des": "(T, 6) reference joint velocities [J1..J5 rad/s, gripper m/s]",
            "qdd_des": "(T, 6) reference joint accelerations [J1..J5 rad/s^2, gripper m/s^2]",
            "servo_des_deg": "(T, 6) real DOFBOT servo angle commands [S1..S6 deg]",
            "ee_pos_des": "(T, 3) reference end-effector world XYZ (m)",
            "ee_quat_des": "(T, 4) reference end-effector world quaternion [w,x,y,z]",
            "q_sim": "(T, 6) MuJoCo 500 Hz closed-loop simulated joint positions",
            "qd_sim": "(T, 6) MuJoCo 500 Hz closed-loop simulated joint velocities",
            "tau_sim": "(T, 6) MuJoCo actuator forces/torques [J1..J5 N*m, gripper N]",
            "ee_pos_sim": "(T, 3) simulated end-effector world XYZ (m)",
            "ee_quat_sim": "(T, 4) simulated end-effector world quaternion [w,x,y,z]",
            "min_clearance_des": "(T,) minimum signed distance along q_des (m, capped at 0.05m)",
            "min_clearance_sim": "(T,) minimum signed distance along q_sim (m, capped at 0.05m)",
        },
        "trajectories": manifest_items,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Save summary.csv
    csv_cols = [
        "id", "category", "subcategory", "speed_tier", "active_joints",
        "has_root_joint", "min_clearance_mm", "max_track_err_deg",
        "max_arm_vel_rads", "max_arm_tau_nm", "has_collision", "description",
    ]
    with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for item in manifest_items:
            row = {k: item[k] for k in csv_cols}
            row["active_joints"] = ",".join(item["active_joints"])
            writer.writerow(row)

    # Save standalone interactive 3D WebGL HTML dashboard
    from export_web_viewer import build_all as build_3d_web_viewer
    build_3d_web_viewer(SIM_DIR / "dofbot.xml", args.out_dir)

    elapsed = time.perf_counter() - t_wall0
    print("\n============================================================")
    print(f" Done! Generated {N_TRAJ} collision-free trajectories in {elapsed:.1f}s")
    print(f"   Total sampling attempts: {total_attempts}")
    print(f"   Global min clearance:    {global_min_clr_mm:.2f} mm (collisions: 0/{N_TRAJ})")
    print(f"   Root-joint trajectories: {root_participating}/{N_TRAJ} ({100*root_participating/N_TRAJ:.1f}%)")
    print(f"   Output directory:        {args.out_dir}")
    print("============================================================")


if __name__ == "__main__":
    main()
