#!/usr/bin/env python3
"""Structured evaluation & benchmark suite for mjlab + rsl_rl DOFBOT policies.

Evaluates a trained checkpoint across all validation trajectories (default: 23 unseen
validation trajectories from ../mujoco_sim/dataset/all_trajectories.npz), compares
against open-loop tracking, sweeps realistic control delays (0/40/80/120 ms), and
saves a clean, replay-friendly result directory:

    <out_dir>/
    ├── summary.json                  # Overall metrics, per-joint, per-category, open-loop & delay sweep
    ├── per_trajectory.csv            # Per-trajectory metrics table (Excel/pandas ready)
    ├── trajectories/                 # Full time-series NPZ per trajectory + combined NPZ
    │   ├── val_00_id005_<cat>.npz
    │   ├── ...
    │   └── all_val_rollouts.npz
    └── plots/
        ├── overview_23trajs.png      # Per-trajectory bar comparison + delay sweep curve
        ├── best_traj.png             # 6-joint + EE tracking curves (best trajectory)
        ├── median_traj.png           # 6-joint + EE tracking curves (median trajectory)
        └── worst_traj.png            # 6-joint + EE tracking curves (worst trajectory)

Example (run inside rl/):
    uv run python scripts/eval_mjlab_val.py \
      --run-dir logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

import dofbot_rl.mjlab_task  # noqa: F401
from dofbot_rl.mjlab_task import TASK_ID_TRAIN
from dofbot_rl.mjlab_task.actions import DofbotAbsoluteServoAction
from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommand, quat_error_axis_angle
from dofbot_rl.utils import plot_joint_and_ee_tracking


def _resolve_checkpoint(run_dir: Path | None, checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint.resolve()
    if run_dir is None:
        raise ValueError("Provide either --run-dir or --checkpoint")
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    ckpts = list(run_dir.glob("model_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No model_*.pt checkpoints found in {run_dir}")

    def _iter_num(p: Path) -> int:
        m = re.search(r"model_(\d+)\.pt$", p.name)
        return int(m.group(1)) if m else -1

    ckpts.sort(key=_iter_num)
    return ckpts[-1].resolve()


def _rollout_split(
    checkpoint: Path | None,
    split: str,
    delay_ms: float,
    device: str,
    record_series: bool = False,
) -> dict[str, Any]:
    """Run deterministic full-episode rollout for every trajectory in ``split``."""
    env_cfg = load_env_cfg(TASK_ID_TRAIN, play=True)
    agent_cfg = load_rl_cfg(TASK_ID_TRAIN)

    cmd_cfg = env_cfg.commands["trajectory"]
    cmd_cfg.split = split
    cmd_cfg.fixed_traj_idx = None  # env i tracks trajectory i

    # Determine trajectory count dynamically
    from dofbot_rl.dataset_loader import DatasetTrajectoryLibrary

    lib_meta = DatasetTrajectoryLibrary.load(
        dataset_path=Path(cmd_cfg.dataset_path),
        split=split,
        val_ratio=cmd_cfg.val_ratio,
        split_seed=cmd_cfg.split_seed,
    )
    num_trajs = lib_meta.num_trajectories
    env_cfg.scene.num_envs = num_trajs

    lag_steps = max(0, int(round(delay_ms / 2.0)))
    for act in env_cfg.scene.entities["robot"].articulation.actuators:
        act.delay_min_lag = lag_steps
        act.delay_max_lag = lag_steps
        act.delay_hold_prob = 1.0

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    policy = None
    if checkpoint is not None:
        runner_cls = load_runner_cls(TASK_ID_TRAIN) or MjlabOnPolicyRunner
        runner = runner_cls(vec_env, asdict(agent_cfg), log_dir=None, device=device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)

    cmd = cast(DofbotTrajectoryCommand, raw_env.command_manager.get_term("trajectory"))
    act_term = cast(DofbotAbsoluteServoAction, raw_env.action_manager.get_term("servo_pos"))
    col_sensor = raw_env.scene["arm_collision"]

    obs = vec_env.get_observations()
    n_steps = cmd.traj_len - 1
    dt = float(raw_env.step_dt)

    # Pre-allocate buffers: shape (T, N, ...)
    t_arr = np.arange(1, n_steps + 1, dtype=np.float32) * dt
    q_des_buf = np.zeros((n_steps, num_trajs, 6), dtype=np.float32)
    q_act_buf = np.zeros((n_steps, num_trajs, 6), dtype=np.float32)
    q_cmd_buf = np.zeros((n_steps, num_trajs, 6), dtype=np.float32)
    qd_des_buf = np.zeros((n_steps, num_trajs, 6), dtype=np.float32)
    qd_act_buf = np.zeros((n_steps, num_trajs, 6), dtype=np.float32)
    ee_des_buf = np.zeros((n_steps, num_trajs, 3), dtype=np.float32)
    ee_act_buf = np.zeros((n_steps, num_trajs, 3), dtype=np.float32)
    quat_des_buf = np.zeros((n_steps, num_trajs, 4), dtype=np.float32)
    quat_act_buf = np.zeros((n_steps, num_trajs, 4), dtype=np.float32)
    trq_buf = np.zeros((n_steps, num_trajs, 5), dtype=np.float32)
    ori_err_buf = np.zeros((n_steps, num_trajs), dtype=np.float32)
    col_buf = np.zeros((n_steps, num_trajs), dtype=np.float32)
    ep_rew = torch.zeros(num_trajs, device=device)

    zero_action = torch.zeros((num_trajs, 6), dtype=torch.float32, device=device)

    with torch.no_grad():
        for step in range(n_steps):
            actions = zero_action if policy is None else policy(obs)
            # Capture pre-reset references at target step (frame_idx + 1, clamped)
            next_frame = (cmd.frame_idx + 1).clamp(max=cmd.traj_len - 1)
            q_des_step = cmd.q_des_lib[cmd.traj_idx, next_frame]
            qd_des_step = cmd.qd_des_lib[cmd.traj_idx, next_frame]
            ee_des_step = cmd.ee_pos_lib[cmd.traj_idx, next_frame]
            quat_des_step = cmd.ee_quat_lib[cmd.traj_idx, next_frame]

            obs, rew, dones, _ = vec_env.step(actions)
            ep_rew += rew

            # On final step (step == n_steps - 1), auto-reset resets state to frame 0;
            # read metrics cleanly before auto-reset OR use step < n_steps - 1 state.
            # Notice: on step == n_steps - 1, cmd.metrics was updated BEFORE auto-reset!
            if step < n_steps - 1:
                q_true = cmd.read_robot_q6_rad(biased=False)
                qd_true = cmd.read_robot_qd6_rad()
                ee_pos, ee_quat = cmd.read_robot_ee_pose_local()
                _, ori_rad = quat_error_axis_angle(ee_quat, quat_des_step)
                q_cmd = act_term.target_servo_rad
                af = raw_env.sim.data.actuator_force[:, :5]
                col = (col_sensor.data.found.sum(dim=-1) > 0).float()

                q_des_buf[step] = q_des_step.cpu().numpy()
                q_act_buf[step] = q_true.cpu().numpy()
                q_cmd_buf[step] = q_cmd.cpu().numpy()
                qd_des_buf[step] = qd_des_step.cpu().numpy()
                qd_act_buf[step] = qd_true.cpu().numpy()
                ee_des_buf[step] = ee_des_step.cpu().numpy()
                ee_act_buf[step] = ee_pos.cpu().numpy()
                quat_des_buf[step] = quat_des_step.cpu().numpy()
                quat_act_buf[step] = ee_quat.cpu().numpy()
                trq_buf[step] = af.cpu().numpy()
                ori_err_buf[step] = np.degrees(ori_rad.cpu().numpy())
                col_buf[step] = col.cpu().numpy()
            else:
                # Copy final step from step-1 metrics (auto-reset already jumped sim to frame 0)
                q_des_buf[step] = q_des_buf[step - 1]
                q_act_buf[step] = q_act_buf[step - 1]
                q_cmd_buf[step] = q_cmd_buf[step - 1]
                qd_des_buf[step] = qd_des_buf[step - 1]
                qd_act_buf[step] = qd_act_buf[step - 1]
                ee_des_buf[step] = ee_des_buf[step - 1]
                ee_act_buf[step] = ee_act_buf[step - 1]
                quat_des_buf[step] = quat_des_buf[step - 1]
                quat_act_buf[step] = quat_act_buf[step - 1]
                trq_buf[step] = trq_buf[step - 1]
                ori_err_buf[step] = ori_err_buf[step - 1]
                col_buf[step] = col_buf[step - 1]

    # Trim to exact pre-auto-reset horizon (299 steps = 0.02..5.98 s)
    n_valid = n_steps - 1
    t_arr = t_arr[:n_valid]
    q_des_buf = q_des_buf[:n_valid]
    q_act_buf = q_act_buf[:n_valid]
    q_cmd_buf = q_cmd_buf[:n_valid]
    qd_des_buf = qd_des_buf[:n_valid]
    qd_act_buf = qd_act_buf[:n_valid]
    ee_des_buf = ee_des_buf[:n_valid]
    ee_act_buf = ee_act_buf[:n_valid]
    quat_des_buf = quat_des_buf[:n_valid]
    quat_act_buf = quat_act_buf[:n_valid]
    trq_buf = trq_buf[:n_valid]
    ori_err_buf = ori_err_buf[:n_valid]
    col_buf = col_buf[:n_valid]

    # Compute errors: shape (T, N, 6) and (T, N)
    joint_err_deg = np.degrees(np.abs(q_des_buf - q_act_buf))
    arm_err_step_deg = joint_err_deg[:, :, :5].mean(axis=-1)  # (T, N)
    ee_err_mm = np.linalg.norm(ee_des_buf - ee_act_buf, axis=-1) * 1000.0  # (T, N)
    trq_abs = np.abs(trq_buf)  # (T, N, 5)
    trq_sat = (trq_abs > 1.90).astype(np.float32) * 100.0  # %

    orig_ids = cmd.library.orig_indices.astype(int).tolist()
    categories = [str(c) for c in cmd.library.categories.tolist()]

    per_traj: list[dict[str, Any]] = []
    for i in range(num_trajs):
        je_i = joint_err_deg[:, i, :]        # (T, 6)
        arm_i = arm_err_step_deg[:, i]       # (T,)
        ee_i = ee_err_mm[:, i]               # (T,)
        ori_i = ori_err_buf[:, i]            # (T,)
        trq_i = trq_abs[:, i, :]             # (T, 5)
        sat_i = trq_sat[:, i, :]             # (T, 5)

        per_traj.append(
            {
                "val_idx": i,
                "dataset_id": orig_ids[i],
                "category": categories[i],
                "arm_mae_deg": float(arm_i.mean()),
                "arm_rmse_deg": float(np.sqrt(np.mean(je_i[:, :5] ** 2))),
                "arm_max_deg": float(je_i[:, :5].max()),
                "j1_mae_deg": float(je_i[:, 0].mean()),
                "j2_mae_deg": float(je_i[:, 1].mean()),
                "j3_mae_deg": float(je_i[:, 2].mean()),
                "j4_mae_deg": float(je_i[:, 3].mean()),
                "j5_mae_deg": float(je_i[:, 4].mean()),
                "s6_mae_deg": float(je_i[:, 5].mean()),
                "s6_max_deg": float(je_i[:, 5].max()),
                "ee_pos_mae_mm": float(ee_i.mean()),
                "ee_pos_rmse_mm": float(np.sqrt(np.mean(ee_i**2))),
                "ee_pos_max_mm": float(ee_i.max()),
                "ee_ori_mae_deg": float(ori_i.mean()),
                "ee_ori_max_deg": float(ori_i.max()),
                "in_1deg_pct": float((arm_i < 1.0).mean() * 100.0),
                "in_2deg_pct": float((arm_i < 2.0).mean() * 100.0),
                "in_5mm_pct": float((ee_i < 5.0).mean() * 100.0),
                "in_10mm_pct": float((ee_i < 10.0).mean() * 100.0),
                "torque_sat_pct": float(sat_i.mean()),
                "torque_sat_j2_pct": float(sat_i[:, 1].mean()),
                "peak_torque_nm": float(trq_i.max()),
                "collision_rate": float(col_buf[:, i].mean()),
                "ep_reward": float(ep_rew[i].item()),
            }
        )

    arm_maes = np.array([r["arm_mae_deg"] for r in per_traj])
    ee_maes = np.array([r["ee_pos_mae_mm"] for r in per_traj])
    s6_maes = np.array([r["s6_mae_deg"] for r in per_traj])
    ori_maes = np.array([r["ee_ori_mae_deg"] for r in per_traj])

    overall = {
        "delay_ms": float(delay_ms),
        "num_trajectories": num_trajs,
        "arm_mae_deg_mean": float(arm_maes.mean()),
        "arm_mae_deg_std": float(arm_maes.std()),
        "arm_mae_deg_median": float(np.median(arm_maes)),
        "arm_mae_deg_min": float(arm_maes.min()),
        "arm_mae_deg_max": float(arm_maes.max()),
        "arm_rmse_deg_mean": float(np.mean([r["arm_rmse_deg"] for r in per_traj])),
        "per_joint_mae_deg": {
            "J1": float(joint_err_deg[:, :, 0].mean()),
            "J2": float(joint_err_deg[:, :, 1].mean()),
            "J3": float(joint_err_deg[:, :, 2].mean()),
            "J4": float(joint_err_deg[:, :, 3].mean()),
            "J5": float(joint_err_deg[:, :, 4].mean()),
            "S6": float(s6_maes.mean()),
        },
        "s6_mae_deg_mean": float(s6_maes.mean()),
        "ee_pos_mae_mm_mean": float(ee_maes.mean()),
        "ee_pos_mae_mm_std": float(ee_maes.std()),
        "ee_pos_mae_mm_median": float(np.median(ee_maes)),
        "ee_pos_mae_mm_min": float(ee_maes.min()),
        "ee_pos_mae_mm_max": float(ee_maes.max()),
        "ee_pos_rmse_mm_mean": float(np.mean([r["ee_pos_rmse_mm"] for r in per_traj])),
        "ee_pos_p95_mm": float(np.percentile(ee_err_mm, 95)),
        "ee_ori_mae_deg_mean": float(ori_maes.mean()),
        "in_1deg_pct": float((arm_err_step_deg < 1.0).mean() * 100.0),
        "in_2deg_pct": float((arm_err_step_deg < 2.0).mean() * 100.0),
        "in_5mm_pct": float((ee_err_mm < 5.0).mean() * 100.0),
        "in_10mm_pct": float((ee_err_mm < 10.0).mean() * 100.0),
        "torque_sat_pct_per_joint": {
            f"J{j+1}": float(trq_sat[:, :, j].mean()) for j in range(5)
        },
        "peak_torque_nm_per_joint": {
            f"J{j+1}": float(trq_abs[:, :, j].max()) for j in range(5)
        },
        "collision_rate": float(col_buf.mean()),
        "mean_ep_reward": float(ep_rew.mean().item()),
    }

    # Per-category breakdown
    per_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted(set(categories)):
        rows = [r for r in per_traj if r["category"] == cat]
        per_cat[cat] = {
            "count": len(rows),
            "arm_mae_deg": float(np.mean([r["arm_mae_deg"] for r in rows])),
            "s6_mae_deg": float(np.mean([r["s6_mae_deg"] for r in rows])),
            "ee_pos_mae_mm": float(np.mean([r["ee_pos_mae_mm"] for r in rows])),
            "ee_ori_mae_deg": float(np.mean([r["ee_ori_mae_deg"] for r in rows])),
            "in_2deg_pct": float(np.mean([r["in_2deg_pct"] for r in rows])),
            "in_10mm_pct": float(np.mean([r["in_10mm_pct"] for r in rows])),
        }

    result: dict[str, Any] = {
        "overall": overall,
        "per_category": per_cat,
        "per_trajectory": per_traj,
    }
    if record_series:
        result["series"] = {
            "t": t_arr,
            "q_des_rad": q_des_buf,          # (T, N, 6)
            "q_actual_rad": q_act_buf,
            "q_cmd_rad": q_cmd_buf,
            "qd_des_rad": qd_des_buf,
            "qd_actual_rad": qd_act_buf,
            "ee_pos_des": ee_des_buf,        # (T, N, 3)
            "ee_pos_actual": ee_act_buf,
            "ee_quat_des": quat_des_buf,     # (T, N, 4)
            "ee_quat_actual": quat_act_buf,
            "actuator_force": trq_buf,       # (T, N, 5)
            "joint_err_deg": joint_err_deg,  # (T, N, 6)
            "ee_err_mm": ee_err_mm,          # (T, N)
            "ori_err_deg": ori_err_buf,      # (T, N)
            "collision": col_buf,            # (T, N)
            "orig_indices": np.array(orig_ids, dtype=np.int32),
            "categories": np.array(categories),
        }

    vec_env.close()
    return result


def _save_overview_plot(
    rl_res: dict[str, Any],
    ol_res: dict[str, Any],
    sweep_rl: list[dict[str, Any]],
    sweep_ol: list[dict[str, Any]],
    save_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rl_rows = rl_res["per_trajectory"]
    ol_rows = ol_res["per_trajectory"]
    n = len(rl_rows)
    x = np.arange(n)
    labels = [f"#{r['dataset_id']:03d}\n{r['category'][:7]}" for r in rl_rows]

    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    w = 0.38
    # 1. Arm Joint MAE across 23 val trajectories
    ax = axes[0]
    ax.bar(x - w / 2, [r["arm_mae_deg"] for r in ol_rows], width=w, color="#bbbbbb", label="Open-Loop q_des(t)")
    ax.bar(x + w / 2, [r["arm_mae_deg"] for r in rl_rows], width=w, color="#1f77b4", label="PPO v2 Policy")
    ax.axhline(rl_res["overall"]["arm_mae_deg_mean"], color="#1f77b4", linestyle="--", linewidth=1.3,
               label=f"PPO Mean: {rl_res['overall']['arm_mae_deg_mean']:.2f} deg")
    ax.axhline(ol_res["overall"]["arm_mae_deg_mean"], color="#666666", linestyle=":", linewidth=1.2,
               label=f"Open-Loop Mean: {ol_res['overall']['arm_mae_deg_mean']:.2f} deg")
    ax.set_ylabel("Arm Joint MAE (deg)")
    ax.set_title("Per-Trajectory 5-DOF Arm Joint Tracking Error (23 Unseen Validation Trajectories)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    # 2. EE Pos MAE across 23 val trajectories
    ax = axes[1]
    ax.bar(x - w / 2, [r["ee_pos_mae_mm"] for r in ol_rows], width=w, color="#bbbbbb", label="Open-Loop q_des(t)")
    ax.bar(x + w / 2, [r["ee_pos_mae_mm"] for r in rl_rows], width=w, color="#2ca02c", label="PPO v2 Policy")
    ax.axhline(rl_res["overall"]["ee_pos_mae_mm_mean"], color="#2ca02c", linestyle="--", linewidth=1.3,
               label=f"PPO Mean: {rl_res['overall']['ee_pos_mae_mm_mean']:.1f} mm")
    ax.axhline(ol_res["overall"]["ee_pos_mae_mm_mean"], color="#666666", linestyle=":", linewidth=1.2,
               label=f"Open-Loop Mean: {ol_res['overall']['ee_pos_mae_mm_mean']:.1f} mm")
    ax.set_ylabel("EE Pos MAE (mm)")
    ax.set_title("Per-Trajectory End-Effector 3D Position Tracking Error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    # 3. Delay Robustness Sweep (0 / 40 / 80 / 120 ms)
    ax = axes[2]
    delays = [d["delay_ms"] for d in sweep_rl]
    ax.plot(delays, [d["arm_mae_deg_mean"] for d in sweep_ol], "o--", color="#888888", linewidth=1.8, label="Open-Loop Joint MAE (deg)")
    ax.plot(delays, [d["arm_mae_deg_mean"] for d in sweep_rl], "o-", color="#1f77b4", linewidth=2.2, label="PPO Joint MAE (deg)")
    ax.set_xlabel("Control-Loop Latency (ms)")
    ax.set_ylabel("Arm Joint MAE (deg)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(delays, [d["ee_pos_mae_mm_mean"] for d in sweep_ol], "s--", color="#99cc99", linewidth=1.8, label="Open-Loop EE MAE (mm)")
    ax2.plot(delays, [d["ee_pos_mae_mm_mean"] for d in sweep_rl], "s-", color="#2ca02c", linewidth=2.2, label="PPO EE MAE (mm)")
    ax2.set_ylabel("EE Pos MAE (mm)", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax.set_title("Control-Loop Latency Robustness Sweep (0 ~ 120 ms)")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Structured 23-trajectory validation evaluation for DOFBOT mjlab PPO")
    parser.add_argument("--run-dir", type=Path, default=None, help="Training run directory (auto-picks latest model_*.pt)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit path to model_*.pt")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train", "all"])
    parser.add_argument("--delay-ms", type=float, default=80.0, help="Primary evaluation delay in ms (default: 80)")
    parser.add_argument(
        "--sweep-delays",
        type=float,
        nargs="+",
        default=[0.0, 40.0, 80.0, 120.0],
        help="Control delays (ms) for robustness sweep",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder (default: <run_dir>/eval/<tag>)")
    parser.add_argument("--plot-all", action="store_true", help="Also save 6-joint tracking PNG for all 23 trajectories")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = _resolve_checkpoint(args.run_dir, args.checkpoint)
    run_dir = args.run_dir.resolve() if args.run_dir is not None else ckpt_path.parent

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    else:
        tag = f"{ckpt_path.stem}_{args.split}_delay{int(round(args.delay_ms))}ms"
        out_dir = run_dir / "eval" / tag

    traj_dir = out_dir / "trajectories"
    plot_dir = out_dir / "plots"
    traj_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    configure_torch_backends()
    device = args.device if torch.cuda.is_available() else "cpu"

    print("===================================================================")
    print(f" DOFBOT Validation Evaluation | Checkpoint: {ckpt_path.name}")
    print(f" Run Dir   : {run_dir}")
    print(f" Output Dir: {out_dir}")
    print(f" Split     : {args.split} | Primary Delay: {args.delay_ms:.0f} ms | Device: {device}")
    print("===================================================================")

    # 1. Primary detailed evaluation (PPO policy + Open-Loop baseline)
    rl_res = _rollout_split(ckpt_path, args.split, args.delay_ms, device, record_series=True)
    ol_res = _rollout_split(None, args.split, args.delay_ms, device, record_series=False)

    # 2. Delay robustness sweep
    sweep_rl: list[dict[str, Any]] = []
    sweep_ol: list[dict[str, Any]] = []
    for d_ms in args.sweep_delays:
        if abs(d_ms - args.delay_ms) < 1e-6:
            sweep_rl.append(rl_res["overall"])
            sweep_ol.append(ol_res["overall"])
        else:
            r_d = _rollout_split(ckpt_path, args.split, d_ms, device, record_series=False)
            o_d = _rollout_split(None, args.split, d_ms, device, record_series=False)
            sweep_rl.append(r_d["overall"])
            sweep_ol.append(o_d["overall"])

    # 3. Save per_trajectory.csv
    csv_path = out_dir / "per_trajectory.csv"
    fieldnames = list(rl_res["per_trajectory"][0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rl_res["per_trajectory"])

    # 4. Save replay-friendly time-series NPZs (individual + combined)
    s = rl_res["series"]
    np.savez_compressed(
        traj_dir / "all_val_rollouts.npz",
        t=s["t"],
        q_des_rad=s["q_des_rad"],
        q_actual_rad=s["q_actual_rad"],
        q_cmd_rad=s["q_cmd_rad"],
        q_des_deg=np.degrees(s["q_des_rad"]) + 90.0,
        q_actual_deg=np.degrees(s["q_actual_rad"]) + 90.0,
        q_cmd_deg=np.degrees(s["q_cmd_rad"]) + 90.0,
        qd_des_rad=s["qd_des_rad"],
        qd_actual_rad=s["qd_actual_rad"],
        ee_pos_des=s["ee_pos_des"],
        ee_pos_actual=s["ee_pos_actual"],
        ee_quat_des=s["ee_quat_des"],
        ee_quat_actual=s["ee_quat_actual"],
        actuator_force=s["actuator_force"],
        joint_err_deg=s["joint_err_deg"],
        ee_err_mm=s["ee_err_mm"],
        ori_err_deg=s["ori_err_deg"],
        collision=s["collision"],
        orig_indices=s["orig_indices"],
        categories=s["categories"],
        delay_ms=np.array(args.delay_ms, dtype=np.float32),
    )

    n_trajs = len(rl_res["per_trajectory"])
    for i in range(n_trajs):
        row = rl_res["per_trajectory"][i]
        fname = f"val_{i:02d}_id{row['dataset_id']:03d}_{row['category']}.npz"
        np.savez_compressed(
            traj_dir / fname,
            val_idx=np.int32(i),
            dataset_id=np.int32(row["dataset_id"]),
            category=str(row["category"]),
            delay_ms=np.float32(args.delay_ms),
            t=s["t"],
            q_des_rad=s["q_des_rad"][:, i, :],
            q_actual_rad=s["q_actual_rad"][:, i, :],
            q_cmd_rad=s["q_cmd_rad"][:, i, :],
            q_des_deg=np.degrees(s["q_des_rad"][:, i, :]) + 90.0,
            q_actual_deg=np.degrees(s["q_actual_rad"][:, i, :]) + 90.0,
            q_cmd_deg=np.degrees(s["q_cmd_rad"][:, i, :]) + 90.0,
            qd_des_rad=s["qd_des_rad"][:, i, :],
            qd_actual_rad=s["qd_actual_rad"][:, i, :],
            ee_pos_des=s["ee_pos_des"][:, i, :],
            ee_pos_actual=s["ee_pos_actual"][:, i, :],
            ee_quat_des=s["ee_quat_des"][:, i, :],
            ee_quat_actual=s["ee_quat_actual"][:, i, :],
            actuator_force=s["actuator_force"][:, i, :],
            joint_err_deg=s["joint_err_deg"][:, i, :],
            ee_err_mm=s["ee_err_mm"][:, i],
            ori_err_deg=s["ori_err_deg"][:, i],
            collision=s["collision"][:, i],
        )

    # 5. Generate overview plot + best/median/worst 6-joint tracking plots
    _save_overview_plot(
        rl_res=rl_res,
        ol_res=ol_res,
        sweep_rl=sweep_rl,
        sweep_ol=sweep_ol,
        save_path=plot_dir / "overview_23trajs.png",
        title=f"DOFBOT Validation Benchmark ({run_dir.name} / {ckpt_path.name} @ {args.delay_ms:.0f} ms delay)",
    )

    order = np.argsort([r["arm_mae_deg"] for r in rl_res["per_trajectory"]])
    key_picks = [
        ("best_traj.png", int(order[0]), "Best"),
        ("median_traj.png", int(order[len(order) // 2]), "Median"),
        ("worst_traj.png", int(order[-1]), "Worst"),
    ]
    for pname, idx, tag_label in key_picks:
        row = rl_res["per_trajectory"][idx]
        plot_joint_and_ee_tracking(
            times=s["t"],
            q_des_deg=np.degrees(s["q_des_rad"][:, idx, :]) + 90.0,
            q_actual_deg=np.degrees(s["q_actual_rad"][:, idx, :]) + 90.0,
            q_cmd_deg=np.degrees(s["q_cmd_rad"][:, idx, :]) + 90.0,
            ref_ee_pos=s["ee_pos_des"][:, idx, :],
            actual_ee_pos=s["ee_pos_actual"][:, idx, :],
            save_path=plot_dir / pname,
            title=f"{tag_label} Val Traj #{idx:02d} (ID #{row['dataset_id']:03d}, {row['category']}) @ {args.delay_ms:.0f}ms",
        )

    if args.plot_all:
        all_pdir = plot_dir / "all_trajs"
        all_pdir.mkdir(parents=True, exist_ok=True)
        for idx in range(n_trajs):
            row = rl_res["per_trajectory"][idx]
            plot_joint_and_ee_tracking(
                times=s["t"],
                q_des_deg=np.degrees(s["q_des_rad"][:, idx, :]) + 90.0,
                q_actual_deg=np.degrees(s["q_actual_rad"][:, idx, :]) + 90.0,
                q_cmd_deg=np.degrees(s["q_cmd_rad"][:, idx, :]) + 90.0,
                ref_ee_pos=s["ee_pos_des"][:, idx, :],
                actual_ee_pos=s["ee_pos_actual"][:, idx, :],
                save_path=all_pdir / f"val_{idx:02d}_id{row['dataset_id']:03d}_{row['category']}.png",
                title=f"Val Traj #{idx:02d} (ID #{row['dataset_id']:03d}, {row['category']}) @ {args.delay_ms:.0f}ms",
            )

    # 6. Save summary.json
    summary = {
        "metadata": {
            "run_dir": str(run_dir),
            "checkpoint": str(ckpt_path),
            "split": args.split,
            "primary_delay_ms": float(args.delay_ms),
            "num_trajectories": n_trajs,
        },
        "ppo_overall": rl_res["overall"],
        "open_loop_baseline": ol_res["overall"],
        "per_category": rl_res["per_category"],
        "delay_sweep": {
            "ppo": sweep_rl,
            "open_loop": sweep_ol,
        },
        "files": {
            "per_trajectory_csv": str(csv_path),
            "combined_rollouts_npz": str(traj_dir / "all_val_rollouts.npz"),
            "trajectories_dir": str(traj_dir),
            "plots_dir": str(plot_dir),
        },
    }
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 7. Print clean human-readable benchmark report
    ov = rl_res["overall"]
    ol = ol_res["overall"]
    pj = ov["per_joint_mae_deg"]
    print("\n================ PRIMARY VALIDATION SUMMARY (80 ms delay) ================")
    print(f"  5-DOF Arm Joint MAE : {ov['arm_mae_deg_mean']:.2f} ± {ov['arm_mae_deg_std']:.2f} deg "
          f"(median {ov['arm_mae_deg_median']:.2f}, range [{ov['arm_mae_deg_min']:.2f}, {ov['arm_mae_deg_max']:.2f}])  "
          f"[Open-loop: {ol['arm_mae_deg_mean']:.2f} deg]")
    print(f"  Per-Joint MAE (deg) : J1={pj['J1']:.2f}  J2={pj['J2']:.2f}  J3={pj['J3']:.2f}  "
          f"J4={pj['J4']:.2f}  J5={pj['J5']:.2f}  S6(Gripper)={pj['S6']:.2f}")
    print(f"  Joint Precision     : <1 deg: {ov['in_1deg_pct']:.1f}% | <2 deg: {ov['in_2deg_pct']:.1f}%")
    print(f"  EE 3D Pos MAE       : {ov['ee_pos_mae_mm_mean']:.1f} ± {ov['ee_pos_mae_mm_std']:.1f} mm "
          f"(median {ov['ee_pos_mae_mm_median']:.1f}, P95 {ov['ee_pos_p95_mm']:.1f}, range [{ov['ee_pos_mae_mm_min']:.1f}, {ov['ee_pos_mae_mm_max']:.1f}])  "
          f"[Open-loop: {ol['ee_pos_mae_mm_mean']:.1f} mm]")
    print(f"  EE Pos Precision    : <5 mm: {ov['in_5mm_pct']:.1f}% | <10 mm: {ov['in_10mm_pct']:.1f}%")
    print(f"  EE Orientation MAE  : {ov['ee_ori_mae_deg_mean']:.2f} deg  [Open-loop: {ol['ee_ori_mae_deg_mean']:.2f} deg]")
    print(f"  Torque Sat (>1.9Nm) : { {k: round(v, 2) for k, v in ov['torque_sat_pct_per_joint'].items()} } %")
    print(f"  Collision Rate      : {ov['collision_rate']:.4f}")
    print("\n---------------- DELAY ROBUSTNESS SWEEP (PPO vs Open-Loop) ---------------")
    print(f"  {'Delay':>7s} | {'PPO Joint':>10s} {'(OL)':>7s} | {'PPO S6':>7s} | {'PPO EE':>9s} {'(OL)':>7s} | {'<2deg':>6s} | {'<10mm':>6s}")
    for r_d, o_d in zip(sweep_rl, sweep_ol):
        print(
            f"  {r_d['delay_ms']:5.0f}ms | {r_d['arm_mae_deg_mean']:8.2f}° ({o_d['arm_mae_deg_mean']:5.2f}°) | "
            f"{r_d['s6_mae_deg_mean']:6.2f}° | {r_d['ee_pos_mae_mm_mean']:6.1f}mm ({o_d['ee_pos_mae_mm_mean']:5.1f}) | "
            f"{r_d['in_2deg_pct']:5.1f}% | {r_d['in_10mm_pct']:5.1f}%"
        )
    print("\n---------------------- PER-CATEGORY BREAKDOWN (23 VAL) -------------------")
    for cat, st in rl_res["per_category"].items():
        print(
            f"  {cat:18s} (n={st['count']:2d}) | Joint: {st['arm_mae_deg']:5.2f}° | "
            f"S6: {st['s6_mae_deg']:4.2f}° | EE: {st['ee_pos_mae_mm']:5.1f}mm | "
            f"Ori: {st['ee_ori_mae_deg']:4.2f}° | <2°: {st['in_2deg_pct']:5.1f}% | <10mm: {st['in_10mm_pct']:5.1f}%"
        )
    print("\nSaved structured results to:", out_dir)
    print("  - summary.json")
    print("  - per_trajectory.csv")
    print(f"  - trajectories/ ({n_trajs} individual NPZs + all_val_rollouts.npz)")
    print("  - plots/ (overview_23trajs.png, best_traj.png, median_traj.png, worst_traj.png)")


if __name__ == "__main__":
    main()
