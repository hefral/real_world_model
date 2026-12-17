"""Gymnasium MuJoCo environment for DOFBOT 3D end-effector trajectory tracking."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from dofbot_rl.world_model.trajectories import ReferenceTrajectory, TrajectoryGenerator
from dofbot_rl.utils import resolve_xml_path


DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    "track_coarse": 1.0,
    "track_coarse_k": 8.0,
    "track_fine": 1.5,
    "track_fine_k": 45.0,
    "pos_l2": -2.0,
    "vel_err": -0.05,
    "action_l2": -0.01,
    "action_rate": -0.06,
    "joint_limit": -0.2,
    "collision": -2.0,
}


class DofbotTrackEnv(gym.Env):
    """5-DOF DOFBOT MuJoCo trajectory tracking environment for PPO.

    Observation (default 39-dim float32):
      - q_norm (5)       : joint positions normalized to [-1, 1]
      - qd_scaled (5)    : joint velocities scaled by 1/5
      - ee_pos (3)       : current end-effector position (m)
      - ee_vel (3)       : current end-effector linear velocity (m/s)
      - pos_err (3)      : p_ref(t) - ee_pos (m)
      - ref_vel (3)      : v_ref(t) (m/s)
      - preview_errs (3*K): p_ref(t + k*dt) - ee_pos for lookahead steps k in preview_steps
      - prev_action (5)  : previous normalized action

    Action (5-dim float32 in [-1, 1]):
      - delta_pos (default): q_target = clip(q_target + action * max_delta_q, low, high)
                             with anti-windup clamping near current qpos.
      - abs_pos            : maps [-1, 1] linearly to [ctrl_low, ctrl_high].
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str | Path | None = None,
        trajectory_mode: str = "random_smooth",
        custom_trajectory_path: str | Path | None = None,
        episode_duration: float = 6.0,
        frame_skip: int = 10,
        control_mode: str = "delta_pos",
        max_delta_q: float = 0.08,
        preview_steps: tuple[int, ...] | list[int] = (1, 2, 4, 8),
        reset_near_traj: bool = True,
        reset_noise_std: float = 0.12,
        randomize_parametric: bool = True,
        terminate_on_collision: bool = False,
        reward_weights: dict[str, float] | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        self.xml_path = resolve_xml_path(xml_path)
        if not self.xml_path.exists():
            raise FileNotFoundError(f"MuJoCo XML not found: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        if self.ee_site_id < 0:
            raise ValueError("Site 'ee_site' not found in MuJoCo model.")

        self.ready_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "ready")

        # Explicitly index the 5 arm joints & actuators (ignoring optional gripper joints/tendons)
        arm_jnames = [f"joint{i}" for i in range(1, 6)]
        arm_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_jnames]
        if all(jid >= 0 for jid in arm_jids):
            self.arm_jids = np.asarray(arm_jids, dtype=np.int32)
        else:
            self.arm_jids = np.asarray(
                [i for i in range(self.model.njnt) if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE],
                dtype=np.int32,
            )
        self.arm_qpos_idx = np.asarray([int(self.model.jnt_qposadr[j]) for j in self.arm_jids], dtype=np.int32)
        self.arm_qvel_idx = np.asarray([int(self.model.jnt_dofadr[j]) for j in self.arm_jids], dtype=np.int32)

        arm_anames = [f"act_joint{i}" for i in range(1, 6)]
        arm_aids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in arm_anames]
        if all(aid >= 0 for aid in arm_aids):
            self.arm_act_idx = np.asarray(arm_aids, dtype=np.int32)
        else:
            self.arm_act_idx = np.arange(len(self.arm_jids), dtype=np.int32)

        self.gripper_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gripper")
        self.gripper_default_ctrl = 0.020

        self.nq = int(len(self.arm_qpos_idx))
        self.nu = int(len(self.arm_act_idx))
        self.frame_skip = int(frame_skip)
        self.dt = float(self.model.opt.timestep * self.frame_skip)
        self.episode_duration = float(episode_duration)
        self.max_steps = max(1, int(round(self.episode_duration / self.dt)))

        self.control_mode = str(control_mode)
        if self.control_mode not in ("delta_pos", "abs_pos"):
            raise ValueError(f"Unsupported control_mode: {self.control_mode}")
        self.max_delta_q = float(max_delta_q)
        self.preview_steps = tuple(int(k) for k in preview_steps)
        self.reset_near_traj = bool(reset_near_traj)
        self.reset_noise_std = float(reset_noise_std)
        self.terminate_on_collision = bool(terminate_on_collision)

        self.reward_weights = dict(DEFAULT_REWARD_WEIGHTS)
        if reward_weights:
            self.reward_weights.update({k: float(v) for k, v in reward_weights.items()})

        self.ctrl_low = self.model.actuator_ctrlrange[self.arm_act_idx, 0].astype(np.float64).copy()
        self.ctrl_high = self.model.actuator_ctrlrange[self.arm_act_idx, 1].astype(np.float64).copy()
        self.q_mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        self.q_half = 0.5 * (self.ctrl_high - self.ctrl_low)

        self.traj_gen = TrajectoryGenerator(
            model=self.model,
            ee_site_name="ee_site",
            mode=trajectory_mode,
            duration=self.episode_duration,
            custom_path=custom_trajectory_path,
            randomize_parametric=randomize_parametric,
        )
        self.current_traj: ReferenceTrajectory | None = None

        # Preallocated Jacobian buffer for exact EE linear velocity
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        # Episode state
        self._step_idx = 0
        self._ctrl_target = np.zeros(self.nu, dtype=np.float64)
        self._prev_action = np.zeros(self.nu, dtype=np.float32)

        # Spaces
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.nu,),
            dtype=np.float32,
        )
        obs_dim = self.nq + self.nq + 3 + 3 + 3 + 3 + 3 * len(self.preview_steps) + self.nu
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Optional rendering handles
        self.render_mode = render_mode
        self._viewer: Any = None
        self._renderer: mujoco.Renderer | None = None
        self._ee_trail: deque[np.ndarray] = deque(maxlen=160)

    @property
    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_idx].copy()

    @property
    def arm_qvel(self) -> np.ndarray:
        return self.data.qvel[self.arm_qvel_idx].copy()

    def _ee_pos_and_vel(self) -> tuple[np.ndarray, np.ndarray]:
        ee_pos = self.data.site_xpos[self.ee_site_id].copy()
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.ee_site_id)
        ee_vel = self._jacp @ self.data.qvel
        return ee_pos, ee_vel

    def _get_obs(self) -> np.ndarray:
        assert self.current_traj is not None
        t = self._step_idx * self.dt
        q = self.data.qpos[self.arm_qpos_idx]
        qd = self.data.qvel[self.arm_qvel_idx]
        q_norm = (q - self.q_mid) / self.q_half
        qd_scaled = np.clip(qd / 5.0, -5.0, 5.0)
        ee_pos, ee_vel = self._ee_pos_and_vel()

        p_ref = self.current_traj.pos(t)
        v_ref = self.current_traj.vel(t)
        pos_err = p_ref - ee_pos

        preview_times = t + np.asarray(self.preview_steps, dtype=np.float64) * self.dt
        preview_pts = self.current_traj.sample_positions(preview_times)
        preview_errs = (preview_pts - ee_pos[None, :]).reshape(-1)

        obs = np.concatenate(
            [
                q_norm,
                qd_scaled,
                ee_pos,
                ee_vel,
                pos_err,
                v_ref,
                preview_errs,
                self._prev_action.astype(np.float64),
            ]
        ).astype(np.float32)
        return obs

    def _set_initial_pose(self) -> None:
        assert self.current_traj is not None
        if self.ready_key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.ready_key_id)
            q0 = self.data.qpos[self.arm_qpos_idx].copy()
        else:
            mujoco.mj_resetData(self.model, self.data)
            q0 = np.zeros(self.nq, dtype=np.float64)

        if self.reset_near_traj and self.current_traj.q_init is not None:
            q0 = self.current_traj.q_init.copy()

        if self.reset_noise_std > 0.0:
            for _ in range(10):
                noise = self.np_random.normal(0.0, self.reset_noise_std, size=self.nq)
                q_try = np.clip(q0 + noise, self.ctrl_low + 0.05, self.ctrl_high - 0.05)
                self.data.qpos[self.arm_qpos_idx] = q_try
                self.data.qvel[:] = 0.0
                mujoco.mj_forward(self.model, self.data)
                if self.data.ncon == 0:
                    q0 = q_try
                    break

        self.data.qpos[self.arm_qpos_idx] = q0
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.arm_act_idx] = q0
        if self.gripper_act_id >= 0:
            self.data.ctrl[self.gripper_act_id] = self.gripper_default_ctrl
        self._ctrl_target = q0.copy()
        mujoco.mj_forward(self.model, self.data)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        self.current_traj = self.traj_gen.sample(self.np_random)
        self.max_steps = max(1, int(round(self.current_traj.duration / self.dt)))
        self._step_idx = 0
        self._prev_action = np.zeros(self.nu, dtype=np.float32)
        self._ee_trail.clear()

        self._set_initial_pose()

        ee_pos, _ = self._ee_pos_and_vel()
        p_ref = self.current_traj.pos(0.0)
        err_m = float(np.linalg.norm(p_ref - ee_pos))
        info = {
            "trajectory_name": self.current_traj.name,
            "tracking_error_m": err_m,
            "tracking_error_mm": err_m * 1000.0,
            "ee_pos": ee_pos.copy(),
            "ref_pos": p_ref.copy(),
            "ncon": int(self.data.ncon),
        }
        return self._get_obs(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.current_traj is not None
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        if self.control_mode == "delta_pos":
            q_cmd = self._ctrl_target + act.astype(np.float64) * self.max_delta_q
            # Anti-windup: keep target within ±0.35 rad of actual joint position
            q_curr = self.data.qpos[self.arm_qpos_idx]
            q_cmd = np.clip(q_cmd, q_curr - 0.35, q_curr + 0.35)
            q_cmd = np.clip(q_cmd, self.ctrl_low, self.ctrl_high)
        else:
            q_cmd = self.q_mid + act.astype(np.float64) * self.q_half
            q_cmd = np.clip(q_cmd, self.ctrl_low, self.ctrl_high)

        self._ctrl_target = q_cmd
        self.data.ctrl[self.arm_act_idx] = q_cmd
        if self.gripper_act_id >= 0:
            self.data.ctrl[self.gripper_act_id] = self.gripper_default_ctrl

        max_ncon = 0
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if self.data.ncon > max_ncon:
                max_ncon = int(self.data.ncon)
        # Refresh derived kinematics (site_xpos, Jacobians) to post-integration qpos/qvel
        mujoco.mj_forward(self.model, self.data)

        self._step_idx += 1
        t = self._step_idx * self.dt
        ee_pos, ee_vel = self._ee_pos_and_vel()
        p_ref = self.current_traj.pos(t)
        v_ref = self.current_traj.vel(t)

        err_m = float(np.linalg.norm(p_ref - ee_pos))
        vel_err = float(np.linalg.norm(v_ref - ee_vel))
        q_norm = (self.data.qpos[self.arm_qpos_idx] - self.q_mid) / self.q_half
        limit_excess = np.maximum(0.0, np.abs(q_norm) - 0.92)

        w = self.reward_weights
        r_coarse = w["track_coarse"] * float(np.exp(-w["track_coarse_k"] * err_m))
        r_fine = w["track_fine"] * float(np.exp(-w["track_fine_k"] * err_m))
        r_pos_l2 = w["pos_l2"] * err_m
        r_vel = w["vel_err"] * vel_err
        r_act = w["action_l2"] * float(np.sum(act * act))
        r_smooth = w["action_rate"] * float(np.sum((act - self._prev_action) ** 2))
        r_limit = w["joint_limit"] * float(np.sum(limit_excess**2))
        r_col = w["collision"] if max_ncon > 0 else 0.0

        reward = r_coarse + r_fine + r_pos_l2 + r_vel + r_act + r_smooth + r_limit + r_col

        self._prev_action = act.copy()
        self._ee_trail.append(ee_pos.copy())

        terminated = bool(self.terminate_on_collision and max_ncon > 0)
        truncated = bool(self._step_idx >= self.max_steps)

        obs = self._get_obs()
        info = {
            "step_time": t,
            "trajectory_name": self.current_traj.name,
            "tracking_error_m": err_m,
            "tracking_error_mm": err_m * 1000.0,
            "ee_pos": ee_pos.copy(),
            "ref_pos": p_ref.copy(),
            "ncon": max_ncon,
            "in_1cm": float(err_m < 0.01),
            "in_2cm": float(err_m < 0.02),
            "reward_terms": {
                "coarse": r_coarse,
                "fine": r_fine,
                "pos_l2": r_pos_l2,
                "vel": r_vel,
                "act": r_act,
                "smooth": r_smooth,
                "limit": r_limit,
                "collision": r_col,
            },
        }
        return obs, float(reward), terminated, truncated, info

    def draw_trajectory_overlay(self, viewer: Any) -> None:
        """Render the reference curve, current moving target, and EE trail in a MuJoCo viewer."""
        if self.current_traj is None:
            return
        scn = viewer.user_scn
        scn.ngeom = 0
        identity = np.eye(3, dtype=np.float64).ravel()

        def _add_sphere(pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
            if scn.ngeom >= scn.maxgeom:
                return
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([radius, 0.0, 0.0], dtype=np.float64),
                pos=pos.astype(np.float64),
                mat=identity,
                rgba=np.array(rgba, dtype=np.float32),
            )
            scn.ngeom += 1

        # 1. Full reference trajectory (yellow-green beads)
        t_samples = np.linspace(0.0, self.current_traj.duration, 70)
        ref_pts = self.current_traj.sample_positions(t_samples)
        for p in ref_pts:
            _add_sphere(p, 0.0032, (0.95, 0.85, 0.15, 0.55))

        # 2. Current target point (bright green sphere)
        t_now = self._step_idx * self.dt
        _add_sphere(self.current_traj.pos(t_now), 0.009, (0.15, 0.95, 0.25, 0.95))

        # 3. Actual end-effector trail (cyan fading beads)
        pts = list(self._ee_trail)
        n = len(pts)
        for i, p in enumerate(pts):
            alpha = 0.15 + 0.75 * (i / max(1, n - 1))
            _add_sphere(p, 0.0035, (0.15, 0.85, 1.0, alpha))

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="overview")
            return self._renderer.render()

        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer

                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                self._viewer.cam.lookat[:] = [0.0, 0.04, 0.19]
                self._viewer.cam.distance = 0.65
                self._viewer.cam.azimuth = 135.0
                self._viewer.cam.elevation = -22.0
            if self._viewer.is_running():
                with self._viewer.lock():
                    self.draw_trajectory_overlay(self._viewer)
                self._viewer.sync()
        return None

    def close(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
