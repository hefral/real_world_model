#!/usr/bin/env python3
"""Evaluate or interactively visualize a trained mjlab + rsl_rl DOFBOT PPO checkpoint.

Examples (run inside rl/):
  # 1. Headless evaluation across all 23 unseen validation trajectories (at 80 ms delay)
  uv run python scripts/play_mjlab.py --checkpoint logs/rsl_rl/dofbot_track/<run>/model_2000.pt --headless --plot val_eval.png

  # 2. Interactive Native MuJoCo 3D viewer (with full translucent green ghost reference arm & hotkeys)
  #    Hotkeys inside viewer:
  #      N / PageDown / .   : Next trajectory (auto-initializes at new trajectory start angle)
  #      B / PageUp   / ,   : Previous trajectory
  #      Enter              : Replay current trajectory from start
  #      Space              : Pause / Resume
  #      - / =              : Slow down / Speed up
  #      R                  : Toggle ghost reference arm visibility
  uv run python scripts/play_mjlab.py --checkpoint logs/rsl_rl/dofbot_track/<run>/model_2000.pt --viewer native

  # 3. Interactive Viser Web 3D viewer
  uv run python scripts/play_mjlab.py --checkpoint logs/rsl_rl/dofbot_track/<run>/model_2000.pt --viewer viser
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import cast

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import ViewerAction
from mjlab.viewer.native.keys import KEY_B, KEY_N, KEY_PAGE_DOWN, KEY_PAGE_UP

import dofbot_rl.mjlab_task  # noqa: F401
from dofbot_rl.mjlab_task import TASK_ID_TRAIN
from dofbot_rl.mjlab_task.actions import DofbotAbsoluteServoAction
from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommand
from dofbot_rl.utils import plot_joint_and_ee_tracking


class DofbotNativeViewer(NativeMujocoViewer):
    """NativeMujocoViewer with live trajectory switching, clean looping, and per-joint HUD."""

    def __init__(self, env: RslRlVecEnvWrapper, policy, cmd: DofbotTrajectoryCommand) -> None:
        super().__init__(env, policy)
        self._cmd = cmd
        self._traj_lock = Lock()
        self._pending_traj_delta = 0

    def _queue_traj_switch(self, delta: int) -> None:
        with self._traj_lock:
            self._pending_traj_delta += delta
        self.request_reset()

    def _safe_key_callback(self, key: int) -> None:
        if key in (KEY_N, KEY_PAGE_DOWN):
            self._queue_traj_switch(+1)
            return
        if key in (KEY_B, KEY_PAGE_UP):
            self._queue_traj_switch(-1)
            return
        super()._safe_key_callback(key)

    def _handle_custom_action(self, action: ViewerAction, payload: object | None) -> bool:
        # When viewing a single env, reuse ',' (PREV_ENV) and '.' (NEXT_ENV) to switch trajectories
        if self.env.unwrapped.num_envs == 1:
            if action == ViewerAction.NEXT_ENV:
                self._queue_traj_switch(+1)
                return True
            if action == ViewerAction.PREV_ENV:
                self._queue_traj_switch(-1)
                return True
        return super()._handle_custom_action(action, payload)

    def reset_environment(self) -> None:
        """Apply any queued trajectory switch before resetting env to the trajectory start pose."""
        with self._traj_lock:
            delta = self._pending_traj_delta
            self._pending_traj_delta = 0

        if delta != 0:
            curr = self._cmd.cfg.fixed_traj_idx
            base_idx = 0 if curr is None else int(curr)
            new_idx = (base_idx + delta) % self._cmd.num_trajs
            self._cmd.cfg.fixed_traj_idx = new_idx
            orig_id = int(self._cmd.library.orig_indices[new_idx])
            cat = str(self._cmd.library.categories[new_idx])
            print(
                f"[Viewer] Switched to trajectory {new_idx + 1}/{self._cmd.num_trajs} "
                f"(dataset #{orig_id:03d}, category={cat})"
            )

        super().reset_environment()

    def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
        status = self.get_status()
        t_idx = int(self._cmd.traj_idx[self.env_idx].item())
        f_idx = int(self._cmd.frame_idx[self.env_idx].item())
        orig_id = int(self._cmd.library.orig_indices[t_idx])
        cat = str(self._cmd.library.categories[t_idx])
        j_err = float(self._cmd.metrics["joint_err_deg"][self.env_idx].item())
        g_err = float(self._cmd.metrics["gripper_err_deg"][self.env_idx].item())
        ee_err = float(self._cmd.metrics["ee_err_mm"][self.env_idx].item())
        t_sec = f_idx * self.env.unwrapped.step_dt
        t_tot = (self._cmd.traj_len - 1) * self.env.unwrapped.step_dt

        text_1 = (
            "Trajectory\n"
            "Category\n"
            "Time (Loop)\n"
            "Joint MAE\n"
            "Gripper Err\n"
            "EE Pos Err\n"
            "Status\n"
            "Hotkeys"
        )
        text_2 = (
            f"{t_idx + 1}/{self._cmd.num_trajs} (ID #{orig_id:03d})\n"
            f"{cat}\n"
            f"{t_sec:.2f} / {t_tot:.2f} s\n"
            f"{j_err:.2f} deg\n"
            f"{g_err:.2f} deg\n"
            f"{ee_err:.1f} mm\n"
            f"{'PAUSED' if status.paused else 'RUNNING'} ({status.speed_label})\n"
            "N/B or ,/.: Switch | Enter: Replay | Space: Pause"
        )
        overlay = (
            mujoco.mjtFontScale.mjFONTSCALE_150.value,
            mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
            text_1,
            text_2,
        )
        viewer.set_texts(overlay)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play / evaluate mjlab + rsl_rl DOFBOT policy")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to rsl_rl model_*.pt")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train", "all"])
    parser.add_argument("--delay-ms", type=float, default=80.0, help="Fixed control delay in ms during eval")
    parser.add_argument("--num-envs", type=int, default=None, help="Override num_envs (default: 23 in headless, 1 in viewer)")
    parser.add_argument("--traj-idx", type=int, default=0, help="Initial trajectory index to play or plot")
    parser.add_argument("--viewer", type=str, default="native", choices=["native", "viser"])
    parser.add_argument("--headless", action="store_true", help="Run full-episode quantitative eval without GUI")
    parser.add_argument("--plot", type=Path, default=None, help="Save 6-joint + EE tracking plot in headless mode")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    configure_torch_backends()
    device = args.device if torch.cuda.is_available() else "cpu"

    env_cfg = load_env_cfg(TASK_ID_TRAIN, play=True)
    agent_cfg = load_rl_cfg(TASK_ID_TRAIN)

    # Configure split, fixed initial/loop trajectory (for viewer), and fixed eval latency
    cmd_cfg = env_cfg.commands["trajectory"]
    cmd_cfg.split = args.split
    if not args.headless:
        cmd_cfg.fixed_traj_idx = int(args.traj_idx)

    lag_steps = max(0, int(round(args.delay_ms / 2.0)))
    for act in env_cfg.scene.entities["robot"].articulation.actuators:
        act.delay_min_lag = lag_steps
        act.delay_max_lag = lag_steps
        act.delay_hold_prob = 1.0

    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    else:
        env_cfg.scene.num_envs = 23 if args.headless else 1

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(TASK_ID_TRAIN) or MjlabOnPolicyRunner
    runner = runner_cls(vec_env, asdict(agent_cfg), log_dir=None, device=device)
    runner.load(str(args.checkpoint), map_location=device)
    policy = runner.get_inference_policy(device=device)

    cmd = cast(DofbotTrajectoryCommand, raw_env.command_manager.get_term("trajectory"))
    act_term = cast(DofbotAbsoluteServoAction, raw_env.action_manager.get_term("servo_pos"))

    print(f"[Play] Loaded rsl_rl checkpoint : {args.checkpoint}")
    print(f"[Play] Split={args.split} ({cmd.num_trajs} trajs) | Envs={env_cfg.scene.num_envs} | Delay={args.delay_ms:.0f} ms ({lag_steps} physics steps)")

    if not args.headless:
        t0 = int(cmd.traj_idx[0].item())
        orig_id = int(cmd.library.orig_indices[t0])
        cat = str(cmd.library.categories[t0])
        print(
            f"[Play] Starting trajectory {t0 + 1}/{cmd.num_trajs} (dataset #{orig_id:03d}, {cat}) "
            f"at exact start joint angles (auto-loops)."
        )
        print("[Play] Hotkeys: N / PageDown / . = Next traj | B / PageUp / , = Prev traj | Enter = Replay | Space = Pause")
        try:
            if args.viewer == "native":
                DofbotNativeViewer(vec_env, policy, cmd).run()
            else:
                ViserPlayViewer(vec_env, policy).run()
        finally:
            vec_env.close()
        return

    # Quantitative headless evaluation over full 6.0 s (300 control steps)
    obs = vec_env.get_observations()
    n_steps = cmd.traj_len - 1
    plot_env = args.traj_idx % raw_env.num_envs

    ep_rew = torch.zeros(raw_env.num_envs, device=device)
    per_joint_errs, ee_errs, ori_errs, in1s, in2ds, cols, trq_sats = [], [], [], [], [], [], []
    times_log, qdes_log, qact_log, qcmd_log, ref_ee_log, act_ee_log = [], [], [], [], [], []

    with torch.no_grad():
        for step in range(n_steps):
            actions = policy(obs)
            obs, rew, dones, _ = vec_env.step(actions)
            ep_rew += rew

            q_true = cmd.read_robot_q6_rad(biased=False)
            q_des = cmd.q_des_rad
            q_cmd = act_term.target_servo_rad

            per_joint_errs.append(torch.rad2deg(torch.abs(q_true - q_des)).mean(dim=0).cpu().numpy())
            ee_errs.append(cmd.metrics["ee_err_mm"].mean().item())
            ori_errs.append(cmd.metrics["ori_err_deg"].mean().item())
            in1s.append(cmd.metrics["in_1cm"].mean().item() * 100.0)
            in2ds.append(cmd.metrics["in_2deg"].mean().item() * 100.0)

            col_s = raw_env.scene["arm_collision"]
            cols.append((col_s.data.found.sum(dim=-1) > 0).float().mean().item())

            af = raw_env.sim.data.actuator_force[:, :5].abs()
            trq_sats.append((af > 1.90).float().mean(dim=0).cpu().numpy() * 100.0)

            if args.plot is not None:
                ee_p, _ = cmd.read_robot_ee_pose_local()
                times_log.append((step + 1) * raw_env.step_dt)
                qdes_log.append(np.degrees(q_des[plot_env].detach().cpu().numpy()) + 90.0)
                qact_log.append(np.degrees(q_true[plot_env].detach().cpu().numpy()) + 90.0)
                qcmd_log.append(np.degrees(q_cmd[plot_env].detach().cpu().numpy()) + 90.0)
                ref_ee_log.append(cmd.ee_pos_des_local[plot_env].detach().cpu().numpy())
                act_ee_log.append(ee_p[plot_env].detach().cpu().numpy())

    pj = np.mean(per_joint_errs, axis=0)
    sat = np.mean(trq_sats, axis=0)
    print("============================================================")
    print(f" mjlab + rsl_rl Headless Eval ({args.split}, {raw_env.num_envs} envs, {args.delay_ms:.0f} ms delay)")
    print(f"   Per-Joint MAE [J1..J5, S6] : {np.round(pj, 2)} deg")
    print(f"   Arm Mean Joint Err         : {pj[:5].mean():.2f} deg (<2 deg: {np.mean(in2ds):.1f}%)")
    print(f"   Gripper S6 Mean Err        : {pj[5]:.2f} deg")
    print(f"   EE Pos Mean Err            : {np.mean(ee_errs):.1f} mm (<1 cm: {np.mean(in1s):.1f}%)")
    print(f"   EE Ori Mean Err            : {np.mean(ori_errs):.2f} deg")
    print(f"   Torque Sat (>1.9Nm) [J1-5] : {np.round(sat, 2)} %")
    print(f"   Collision Rate             : {np.mean(cols):.4f}")
    print(f"   Mean Ep Reward             : {ep_rew.mean().item():.2f}")
    print("============================================================")

    if args.plot is not None and times_log:
        saved = plot_joint_and_ee_tracking(
            times=np.asarray(times_log),
            q_des_deg=np.asarray(qdes_log),
            q_actual_deg=np.asarray(qact_log),
            q_cmd_deg=np.asarray(qcmd_log),
            ref_ee_pos=np.asarray(ref_ee_log),
            actual_ee_pos=np.asarray(act_ee_log),
            save_path=args.plot,
            title=f"DOFBOT mjlab+rsl_rl ({args.split} traj #{plot_env}, {args.delay_ms:.0f}ms delay)",
        )
        print(f"[Plot] Saved 6-joint + EE tracking plot -> {saved}")

    vec_env.close()


if __name__ == "__main__":
    main()
