#!/usr/bin/env python3
"""Structured evaluation & PPO-comparison benchmark suite for DOFBOT SuperMimic policies.

Produces the EXACT same data schema and directory structure as ``scripts/eval_mjlab_val.py``
(PPO) so every CSV, NPZ, JSON, and plot can be directly compared side-by-side, PLUS:
  - World Model open-loop rollout accuracy (1/2/4/8/16/32 steps) on unseen val trajectories
  - Optional head-to-head PPO vs SuperMimic comparison plot & Markdown report

Output layout:
    <out_dir>/
    ├── summary.json                          # Overall, per-joint, per-category, delay sweep, WM open-loop
    ├── per_trajectory.csv                    # Exact same 27 columns as PPO eval_mjlab_val.py
    ├── comparison_report.md                  # Side-by-side PPO vs SuperMimic report (when --ppo-eval-dir given)
    ├── trajectories/
    │   ├── val_00_id011_<cat>.npz            # Exact same NPZ keys as PPO
    │   ├── ...
    │   └── all_val_rollouts.npz              # Exact same combined NPZ keys as PPO
    └── plots/
        ├── overview_23trajs.png
        ├── best_traj.png
        ├── median_traj.png
        ├── worst_traj.png
        └── ppo_vs_supermimic_comparison.png  # Head-to-head 3-panel comparison (when --ppo-eval-dir given)

Example (run inside rl/):
    uv run python scripts/eval_supermimic_val.py \
      --run-dir logs/supermimic/dofbot_supermimic/<run> \
      --ppo-eval-dir logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/eval/model_1999_val_delay80ms
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import dofbot_rl.world_model  # noqa: F401
from dofbot_rl.dataset_loader import DatasetTrajectoryLibrary
from dofbot_rl.mjlab_task.actions import DofbotAbsoluteServoAction
from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommand, quat_error_axis_angle
from dofbot_rl.utils import plot_joint_and_ee_tracking
from dofbot_rl.world_model import (
    ArmGenCoordRepresentation,
    DofbotDiffFK,
    SuperMimicDynamics,
    TASK_ID_SUPERMIMIC_TRAIN,
    WorldModelActor,
    compute_delayed_command,
    extract_sim_ctx,
)
from dofbot_rl.world_model.runner import _get_actuator_lags, _get_encoder_bias


def _load_actor_and_wm(
    run_dir: Path,
    checkpoint: Path | None,
    use_final: bool,
    device: str,
) -> tuple[WorldModelActor, dict[str, Any] | None, dict[str, Any], Path]:
    ckpt_file = run_dir / "checkpoint.pt"
    payload = torch.load(ckpt_file, map_location=device, weights_only=False) if ckpt_file.exists() else {}
    saved_cfg = payload.get("cfg", {})

    if checkpoint is not None:
        chosen = checkpoint.resolve()
        if not chosen.exists():
            raise FileNotFoundError(f"Checkpoint not found: {chosen}")
    else:
        chosen = (
            run_dir / "actor.pt"
            if use_final or not (run_dir / "best_actor.pt").exists()
            else run_dir / "best_actor.pt"
        )
        if not chosen.exists():
            chosen = ckpt_file

    actor_hidden = tuple(saved_cfg.get("actor_hidden_dims", (256, 256)))
    actor = WorldModelActor(obs_dim=96, action_dim=6, hidden_dims=actor_hidden).to(device)
    if chosen.name == "checkpoint.pt":
        actor.load_state_dict(payload["actor"])
    else:
        actor.load_state_dict(torch.load(chosen, map_location=device, weights_only=True))
    actor.eval()

    wm_path = run_dir / "world_model.pt"
    wm_state = (
        torch.load(wm_path, map_location=device, weights_only=True)
        if wm_path.exists()
        else payload.get("dynamics")
    )
    return actor, wm_state, saved_cfg, chosen


@torch.no_grad()
def _rollout_split(
    actor: WorldModelActor | None,
    split: str,
    delay_ms: float,
    device: str,
    record_series: bool = False,
) -> dict[str, Any]:
    """Run deterministic full-episode rollout for every trajectory in ``split`` (exact PPO protocol)."""
    env_cfg = load_env_cfg(TASK_ID_SUPERMIMIC_TRAIN, play=True)
    cmd_cfg = env_cfg.commands["trajectory"]
    cmd_cfg.split = split
    cmd_cfg.fixed_traj_idx = None  # env i tracks trajectory i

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
    obs, _ = raw_env.reset()

    cmd = cast(DofbotTrajectoryCommand, raw_env.command_manager.get_term("trajectory"))
    act_term = cast(DofbotAbsoluteServoAction, raw_env.action_manager.get_term("servo_pos"))
    col_sensor = raw_env.scene["arm_collision"]

    n_steps = cmd.traj_len - 1
    dt = float(raw_env.step_dt)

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

    for step in range(n_steps):
        actions = zero_action if actor is None else actor(obs["actor"])
        next_frame = (cmd.frame_idx + 1).clamp(max=cmd.traj_len - 1)
        q_des_step = cmd.q_des_lib[cmd.traj_idx, next_frame]
        qd_des_step = cmd.qd_des_lib[cmd.traj_idx, next_frame]
        ee_des_step = cmd.ee_pos_lib[cmd.traj_idx, next_frame]
        quat_des_step = cmd.ee_quat_lib[cmd.traj_idx, next_frame]

        obs, rew, _, _, _ = raw_env.step(actions)
        ep_rew += rew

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

    # Trim to exact pre-auto-reset horizon (299 steps = 0.02..5.98 s, identical to PPO eval)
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

    joint_err_deg = np.degrees(np.abs(q_des_buf - q_act_buf))
    arm_err_step_deg = joint_err_deg[:, :, :5].mean(axis=-1)
    ee_err_mm = np.linalg.norm(ee_des_buf - ee_act_buf, axis=-1) * 1000.0
    trq_abs = np.abs(trq_buf)
    trq_sat = (trq_abs > 1.90).astype(np.float32) * 100.0

    orig_ids = cmd.library.orig_indices.astype(int).tolist()
    categories = [str(c) for c in cmd.library.categories.tolist()]

    per_traj: list[dict[str, Any]] = []
    for i in range(num_trajs):
        je_i = joint_err_deg[:, i, :]
        arm_i = arm_err_step_deg[:, i]
        ee_i = ee_err_mm[:, i]
        ori_i = ori_err_buf[:, i]
        trq_i = trq_abs[:, i, :]
        sat_i = trq_sat[:, i, :]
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
            "q_des_rad": q_des_buf,
            "q_actual_rad": q_act_buf,
            "q_cmd_rad": q_cmd_buf,
            "qd_des_rad": qd_des_buf,
            "qd_actual_rad": qd_act_buf,
            "ee_pos_des": ee_des_buf,
            "ee_pos_actual": ee_act_buf,
            "ee_quat_des": quat_des_buf,
            "ee_quat_actual": quat_act_buf,
            "actuator_force": trq_buf,
            "joint_err_deg": joint_err_deg,
            "ee_err_mm": ee_err_mm,
            "ori_err_deg": ori_err_buf,
            "collision": col_buf,
            "orig_indices": np.array(orig_ids, dtype=np.int32),
            "categories": np.array(categories),
        }

    raw_env.close()
    return result


@torch.no_grad()
def _eval_wm_open_loop(
    actor: WorldModelActor,
    wm_state: dict[str, Any] | None,
    saved_cfg: dict[str, Any],
    split: str,
    delay_ms: float,
    device: str,
    horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> dict[str, dict[str, float]]:
    """Measure open-loop autoregressive World Model prediction accuracy on unseen trajectories."""
    if wm_state is None:
        return {}

    env_cfg = load_env_cfg(TASK_ID_SUPERMIMIC_TRAIN, play=True)
    cmd_cfg = env_cfg.commands["trajectory"]
    cmd_cfg.split = split
    cmd_cfg.fixed_traj_idx = None
    lib_meta = DatasetTrajectoryLibrary.load(
        dataset_path=Path(cmd_cfg.dataset_path),
        split=split,
        val_ratio=cmd_cfg.val_ratio,
        split_seed=cmd_cfg.split_seed,
    )
    env_cfg.scene.num_envs = lib_meta.num_trajectories
    lag_steps = max(0, int(round(delay_ms / 2.0)))
    for act in env_cfg.scene.entities["robot"].articulation.actuators:
        act.delay_min_lag = lag_steps
        act.delay_max_lag = lag_steps
        act.delay_hold_prob = 1.0

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    obs, _ = raw_env.reset()
    cmd = cast(DofbotTrajectoryCommand, raw_env.command_manager.get_term("trajectory"))
    act_term = cast(DofbotAbsoluteServoAction, raw_env.action_manager.get_term("servo_pos"))
    diff_fk = DofbotDiffFK.from_mjmodel(raw_env.sim.mj_model, ee_site_name="ee_site").to(device)

    sim_ctx = extract_sim_ctx(raw_env)
    wm_hidden = tuple(saved_cfg.get("wm_hidden_dims", (512, 512, 512)))
    rep = ArmGenCoordRepresentation(6, raw_env.step_dt, raw_env.cfg.decimation).to(device)
    dynamics = SuperMimicDynamics(
        representation=rep,
        num_actions=6,
        hidden_dims=wm_hidden,
        sim_ctx_dim=int(sim_ctx.shape[-1]),
        use_bf16=False,
    ).to(device)
    dynamics.load_state_dict(wm_state)
    dynamics.eval()

    enc_bias = _get_encoder_bias(raw_env, cmd)
    bias6 = torch.cat([enc_bias, torch.zeros((raw_env.num_envs, 1), device=device)], dim=-1)
    q0 = cmd.read_robot_q6_rad(biased=False)
    queue_len = int(saved_cfg.get("max_delay_ctrl_steps", 6)) + 1
    cmd_queue = (q0 - bias6).unsqueeze(1).expand(-1, queue_len, -1).clone()

    # Evaluate across 5 staggered start windows along the 6s trajectories for robust average
    start_steps = (20, 70, 120, 170, 220)
    max_h = max(horizons)
    accum: dict[int, dict[str, list[float]]] = {
        h: {"q_mae_deg": [], "arm_mae_deg": [], "s6_mae_deg": [], "ee_mm": [], "ori_deg": []}
        for h in horizons
    }

    # Record full trajectory states and u_eff once
    all_states: list[torch.Tensor] = []
    all_u_eff: list[torch.Tensor] = []
    total_steps = start_steps[-1] + max_h + 1
    for _ in range(total_steps):
        pre_ep = raw_env.episode_length_buf.clone()
        all_states.append(torch.cat([cmd.read_robot_q6_rad(biased=False), cmd.read_robot_qd6_rad()], dim=-1))
        actions = actor(obs["actor"])
        q_cmd_phys = torch.clamp(
            cmd.q_des_rad + act_term.cfg.delta_scale_rad * torch.clamp(actions, -1.0, 1.0),
            cmd.q_low,
            cmd.q_high,
        ) - bias6
        obs, _, _, _, _ = raw_env.step(actions)
        lags = _get_actuator_lags(raw_env)
        cmd_queue = torch.cat([q_cmd_phys.unsqueeze(1), cmd_queue[:, :-1]], dim=1)
        all_u_eff.append(compute_delayed_command(cmd_queue, lags, pre_ep, decimation=raw_env.cfg.decimation))

    states_t = torch.stack(all_states, dim=1)   # (E, T, 12)
    u_eff_t = torch.stack(all_u_eff, dim=1)     # (E, T, 6)

    for s0 in start_steps:
        pred_seq = dynamics.rollout(states_t[:, s0], u_eff_t[:, s0 : s0 + max_h], sim_ctx)
        gt_seq = states_t[:, s0 + 1 : s0 + 1 + max_h]
        pred_q, _ = dynamics.representation.split_state(pred_seq)
        gt_q, _ = dynamics.representation.split_state(gt_seq)
        pred_ee, _, pred_quat = diff_fk.forward_pose(pred_q[..., :5])
        gt_ee, _, gt_quat = diff_fk.forward_pose(gt_q[..., :5])
        _, ori_rad = quat_error_axis_angle(pred_quat, gt_quat)

        for h in horizons:
            q_err = torch.rad2deg((pred_q[:, h - 1] - gt_q[:, h - 1]).abs())
            ee_err = torch.linalg.norm(pred_ee[:, h - 1] - gt_ee[:, h - 1], dim=-1) * 1000.0
            ori_deg = torch.rad2deg(ori_rad[:, h - 1])
            accum[h]["q_mae_deg"].append(float(q_err.mean().item()))
            accum[h]["arm_mae_deg"].append(float(q_err[:, :5].mean().item()))
            accum[h]["s6_mae_deg"].append(float(q_err[:, 5].mean().item()))
            accum[h]["ee_mm"].append(float(ee_err.mean().item()))
            accum[h]["ori_deg"].append(float(ori_deg.mean().item()))

    raw_env.close()
    return {
        f"step_{h}": {
            "horizon_s": round(h * 0.02, 3),
            **{k: float(np.mean(v)) for k, v in accum[h].items()},
        }
        for h in horizons
    }


def _save_overview_plot(
    sm_res: dict[str, Any],
    ol_res: dict[str, Any],
    sweep_sm: list[dict[str, Any]],
    sweep_ol: list[dict[str, Any]],
    save_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sm_rows = sm_res["per_trajectory"]
    ol_rows = ol_res["per_trajectory"]
    n = len(sm_rows)
    x = np.arange(n)
    labels = [f"#{r['dataset_id']:03d}\n{r['category'][:7]}" for r in sm_rows]

    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    w = 0.38
    ax = axes[0]
    ax.bar(x - w / 2, [r["arm_mae_deg"] for r in ol_rows], width=w, color="#bbbbbb", label="Open-Loop q_des(t)")
    ax.bar(x + w / 2, [r["arm_mae_deg"] for r in sm_rows], width=w, color="#d62728", label="SuperMimic WM+BPTT")
    ax.axhline(sm_res["overall"]["arm_mae_deg_mean"], color="#d62728", linestyle="--", linewidth=1.3,
               label=f"SuperMimic Mean: {sm_res['overall']['arm_mae_deg_mean']:.2f} deg")
    ax.axhline(ol_res["overall"]["arm_mae_deg_mean"], color="#666666", linestyle=":", linewidth=1.2,
               label=f"Open-Loop Mean: {ol_res['overall']['arm_mae_deg_mean']:.2f} deg")
    ax.set_ylabel("Arm Joint MAE (deg)")
    ax.set_title("Per-Trajectory 5-DOF Arm Joint Tracking Error (23 Unseen Validation Trajectories)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    ax = axes[1]
    ax.bar(x - w / 2, [r["ee_pos_mae_mm"] for r in ol_rows], width=w, color="#bbbbbb", label="Open-Loop q_des(t)")
    ax.bar(x + w / 2, [r["ee_pos_mae_mm"] for r in sm_rows], width=w, color="#ff7f0e", label="SuperMimic WM+BPTT")
    ax.axhline(sm_res["overall"]["ee_pos_mae_mm_mean"], color="#ff7f0e", linestyle="--", linewidth=1.3,
               label=f"SuperMimic Mean: {sm_res['overall']['ee_pos_mae_mm_mean']:.1f} mm")
    ax.axhline(ol_res["overall"]["ee_pos_mae_mm_mean"], color="#666666", linestyle=":", linewidth=1.2,
               label=f"Open-Loop Mean: {ol_res['overall']['ee_pos_mae_mm_mean']:.1f} mm")
    ax.set_ylabel("EE Pos MAE (mm)")
    ax.set_title("Per-Trajectory End-Effector 3D Position Tracking Error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    ax = axes[2]
    delays = [d["delay_ms"] for d in sweep_sm]
    ax.plot(delays, [d["arm_mae_deg_mean"] for d in sweep_ol], "o--", color="#888888", linewidth=1.8, label="Open-Loop Joint MAE (deg)")
    ax.plot(delays, [d["arm_mae_deg_mean"] for d in sweep_sm], "o-", color="#d62728", linewidth=2.2, label="SuperMimic Joint MAE (deg)")
    ax.set_xlabel("Control-Loop Latency (ms)")
    ax.set_ylabel("Arm Joint MAE (deg)", color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(delays, [d["ee_pos_mae_mm_mean"] for d in sweep_ol], "s--", color="#ffcc99", linewidth=1.8, label="Open-Loop EE MAE (mm)")
    ax2.plot(delays, [d["ee_pos_mae_mm_mean"] for d in sweep_sm], "s-", color="#ff7f0e", linewidth=2.2, label="SuperMimic EE MAE (mm)")
    ax2.set_ylabel("EE Pos MAE (mm)", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax.set_title("Control-Loop Latency Robustness Sweep (0 ~ 120 ms)")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_ppo_comparison(
    sm_res: dict[str, Any],
    ol_res: dict[str, Any],
    sweep_sm: list[dict[str, Any]],
    sweep_ol: list[dict[str, Any]],
    wm_ol: dict[str, dict[str, float]],
    ppo_eval_dir: Path,
    out_dir: Path,
    run_label: str,
) -> dict[str, Any]:
    """Generate head-to-head PPO vs SuperMimic plot and Markdown report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ppo_summary = json.loads((ppo_eval_dir / "summary.json").read_text(encoding="utf-8"))
    with (ppo_eval_dir / "per_trajectory.csv").open("r", encoding="utf-8") as f:
        ppo_rows = list(csv.DictReader(f))

    sm_rows = sm_res["per_trajectory"]
    ol_rows = ol_res["per_trajectory"]
    n = len(sm_rows)
    x = np.arange(n)
    labels = [f"#{r['dataset_id']:03d}\n{r['category'][:7]}" for r in sm_rows]

    ppo_arm = [float(r["arm_mae_deg"]) for r in ppo_rows]
    sm_arm = [r["arm_mae_deg"] for r in sm_rows]
    ol_arm = [r["arm_mae_deg"] for r in ol_rows]

    ppo_ee = [float(r["ee_pos_mae_mm"]) for r in ppo_rows]
    sm_ee = [r["ee_pos_mae_mm"] for r in sm_rows]
    ol_ee = [r["ee_pos_mae_mm"] for r in ol_rows]

    fig, axes = plt.subplots(3, 1, figsize=(16, 13))
    fig.suptitle(f"Head-to-Head Benchmark: PPO (2000 iters) vs. SuperMimic ({run_label})", fontsize=13, fontweight="bold")

    w = 0.27
    ax = axes[0]
    ax.bar(x - w, ol_arm, width=w, color="#cccccc", label=f"Open-Loop ({ol_res['overall']['arm_mae_deg_mean']:.2f}°)")
    ax.bar(x, ppo_arm, width=w, color="#1f77b4", label=f"PPO 2000 iters ({ppo_summary['ppo_overall']['arm_mae_deg_mean']:.2f}°)")
    ax.bar(x + w, sm_arm, width=w, color="#d62728", label=f"SuperMimic ({sm_res['overall']['arm_mae_deg_mean']:.2f}°)")
    ax.set_ylabel("Arm Joint MAE (deg)")
    ax.set_title("Per-Trajectory 5-DOF Arm Joint Error (23 Unseen Val Trajectories @ 80 ms Delay)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=9)

    ax = axes[1]
    ax.bar(x - w, ol_ee, width=w, color="#cccccc", label=f"Open-Loop ({ol_res['overall']['ee_pos_mae_mm_mean']:.1f} mm)")
    ax.bar(x, ppo_ee, width=w, color="#2ca02c", label=f"PPO 2000 iters ({ppo_summary['ppo_overall']['ee_pos_mae_mm_mean']:.1f} mm)")
    ax.bar(x + w, sm_ee, width=w, color="#ff7f0e", label=f"SuperMimic ({sm_res['overall']['ee_pos_mae_mm_mean']:.1f} mm)")
    ax.set_ylabel("EE Pos MAE (mm)")
    ax.set_title("Per-Trajectory End-Effector 3D Position Error (23 Unseen Val Trajectories @ 80 ms Delay)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=9)

    ax = axes[2]
    ppo_sweep = ppo_summary["delay_sweep"]["ppo"]
    delays = [d["delay_ms"] for d in sweep_sm]
    ax.plot(delays, [d["arm_mae_deg_mean"] for d in sweep_ol], "o--", color="#999999", linewidth=1.6, label="Open-Loop Joint (°)")
    ax.plot([d["delay_ms"] for d in ppo_sweep], [d["arm_mae_deg_mean"] for d in ppo_sweep], "o-", color="#1f77b4", linewidth=2.2, label="PPO Joint (°)")
    ax.plot(delays, [d["arm_mae_deg_mean"] for d in sweep_sm], "o-", color="#d62728", linewidth=2.4, label="SuperMimic Joint (°)")
    ax.set_xlabel("Control-Loop Latency (ms)")
    ax.set_ylabel("Arm Joint MAE (deg)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot([d["delay_ms"] for d in ppo_sweep], [d["ee_pos_mae_mm_mean"] for d in ppo_sweep], "s--", color="#2ca02c", linewidth=1.9, label="PPO EE (mm)")
    ax2.plot(delays, [d["ee_pos_mae_mm_mean"] for d in sweep_sm], "s-", color="#ff7f0e", linewidth=2.2, label="SuperMimic EE (mm)")
    ax2.set_ylabel("EE Pos MAE (mm)")
    ax.set_title("Delay Robustness Sweep (0 / 40 / 80 / 120 ms): PPO vs. SuperMimic")

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=3, fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    comp_plot = out_dir / "plots" / "ppo_vs_supermimic_comparison.png"
    fig.savefig(comp_plot, dpi=150)
    plt.close(fig)

    # Markdown report
    po = ppo_summary["ppo_overall"]
    so = sm_res["overall"]
    oo = ol_res["overall"]
    wins_arm = sum(1 for s, p in zip(sm_arm, ppo_arm) if s < p)
    wins_ee = sum(1 for s, p in zip(sm_ee, ppo_ee) if s < p)

    lines = [
        f"# DOFBOT 6-DOF 轨迹跟踪横向对比报告：PPO (2000 iters) vs. SuperMimic (`{run_label}`)",
        "",
        "## 1. 主验证集总体成绩（23 条未见轨迹，80 ms 固定延迟）",
        "",
        "| 指标 | Open-Loop 基线 | PPO (2000 轮) | SuperMimic (WM+BPTT) | SuperMimic 相对 PPO 变化 |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **5-DOF Arm MAE (°)** | {oo['arm_mae_deg_mean']:.3f} | {po['arm_mae_deg_mean']:.3f} | **{so['arm_mae_deg_mean']:.3f}** | {(so['arm_mae_deg_mean']-po['arm_mae_deg_mean'])/po['arm_mae_deg_mean']*100:+.1f}% |",
        f"| **5-DOF Arm RMSE (°)** | {oo['arm_rmse_deg_mean']:.3f} | {po['arm_rmse_deg_mean']:.3f} | **{so['arm_rmse_deg_mean']:.3f}** | {(so['arm_rmse_deg_mean']-po['arm_rmse_deg_mean'])/po['arm_rmse_deg_mean']*100:+.1f}% |",
        f"| **夹爪 S6 MAE (°)** | {oo['s6_mae_deg_mean']:.3f} | {po['s6_mae_deg_mean']:.3f} | **{so['s6_mae_deg_mean']:.3f}** | {(so['s6_mae_deg_mean']-po['s6_mae_deg_mean'])/po['s6_mae_deg_mean']*100:+.1f}% |",
        f"| **末端位置 MAE (mm)** | {oo['ee_pos_mae_mm_mean']:.2f} | {po['ee_pos_mae_mm_mean']:.2f} | **{so['ee_pos_mae_mm_mean']:.2f}** | {(so['ee_pos_mae_mm_mean']-po['ee_pos_mae_mm_mean'])/po['ee_pos_mae_mm_mean']*100:+.1f}% |",
        f"| **末端位置 P95 (mm)** | {oo['ee_pos_p95_mm']:.2f} | {po['ee_pos_p95_mm']:.2f} | **{so['ee_pos_p95_mm']:.2f}** | {(so['ee_pos_p95_mm']-po['ee_pos_p95_mm'])/po['ee_pos_p95_mm']*100:+.1f}% |",
        f"| **末端姿态 MAE (°)** | {oo['ee_ori_mae_deg_mean']:.2f} | {po['ee_ori_mae_deg_mean']:.2f} | **{so['ee_ori_mae_deg_mean']:.2f}** | {(so['ee_ori_mae_deg_mean']-po['ee_ori_mae_deg_mean'])/po['ee_ori_mae_deg_mean']*100:+.1f}% |",
        f"| **关节 `<1°` 占比 (%)** | {oo['in_1deg_pct']:.1f}% | {po['in_1deg_pct']:.1f}% | **{so['in_1deg_pct']:.1f}%** | {so['in_1deg_pct']-po['in_1deg_pct']:+.1f} pp |",
        f"| **关节 `<2°` 占比 (%)** | {oo['in_2deg_pct']:.1f}% | {po['in_2deg_pct']:.1f}% | **{so['in_2deg_pct']:.1f}%** | {so['in_2deg_pct']-po['in_2deg_pct']:+.1f} pp |",
        f"| **末端 `<5 mm` 占比 (%)** | {oo['in_5mm_pct']:.1f}% | {po['in_5mm_pct']:.1f}% | **{so['in_5mm_pct']:.1f}%** | {so['in_5mm_pct']-po['in_5mm_pct']:+.1f} pp |",
        f"| **末端 `<10 mm` 占比 (%)** | {oo['in_10mm_pct']:.1f}% | {po['in_10mm_pct']:.1f}% | **{so['in_10mm_pct']:.1f}%** | {so['in_10mm_pct']-po['in_10mm_pct']:+.1f} pp |",
        f"| **碰撞率** | {oo['collision_rate']:.4f} | {po['collision_rate']:.4f} | **{so['collision_rate']:.4f}** | {so['collision_rate']-po['collision_rate']:+.4f} |",
        f"| **平均回合奖励** | {oo['mean_ep_reward']:.2f} | {po['mean_ep_reward']:.2f} | **{so['mean_ep_reward']:.2f}** | {so['mean_ep_reward']-po['mean_ep_reward']:+.2f} |",
        "",
        f"> 23 条未见轨迹逐条胜率：Arm MAE **{wins_arm}/23** 胜出，EE Pos MAE **{wins_ee}/23** 胜出。",
        "",
        "## 2. 分关节 MAE 对比（80 ms 延迟）",
        "",
        "| 关节 | Open-Loop (°) | PPO (°) | SuperMimic (°) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for j in ("J1", "J2", "J3", "J4", "J5", "S6"):
        lines.append(
            f"| {j} | {oo['per_joint_mae_deg'][j]:.3f} | {po['per_joint_mae_deg'][j]:.3f} | **{so['per_joint_mae_deg'][j]:.3f}** |"
        )

    lines.extend([
        "",
        "## 3. 多延迟鲁棒性扫描（0 / 40 / 80 / 120 ms）",
        "",
        "| 延迟 | PPO Arm (°) | SuperMimic Arm (°) | PPO EE (mm) | SuperMimic EE (mm) | PPO `<2°` | SuperMimic `<2°` | PPO `<10mm` | SuperMimic `<10mm` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    ppo_by_d = {int(round(d["delay_ms"])): d for d in ppo_sweep}
    for sd in sweep_sm:
        d_int = int(round(sd["delay_ms"]))
        pd = ppo_by_d.get(d_int)
        if pd is not None:
            lines.append(
                f"| {d_int} ms | {pd['arm_mae_deg_mean']:.2f}° | **{sd['arm_mae_deg_mean']:.2f}°** | "
                f"{pd['ee_pos_mae_mm_mean']:.2f} | **{sd['ee_pos_mae_mm_mean']:.2f}** | "
                f"{pd['in_2deg_pct']:.1f}% | **{sd['in_2deg_pct']:.1f}%** | "
                f"{pd['in_10mm_pct']:.1f}% | **{sd['in_10mm_pct']:.1f}%** |"
            )

    lines.extend([
        "",
        "## 4. 分轨迹类别对比（23 条未见验证集，80 ms）",
        "",
        "| 类别 (条数) | PPO Arm (°) | SuperMimic Arm (°) | PPO EE (mm) | SuperMimic EE (mm) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for cat, st in sm_res["per_category"].items():
        pc = ppo_summary["per_category"].get(cat, {})
        lines.append(
            f"| {cat} ({st['count']}) | {pc.get('arm_mae_deg', float('nan')):.2f}° | **{st['arm_mae_deg']:.2f}°** | "
            f"{pc.get('ee_pos_mae_mm', float('nan')):.2f} | **{st['ee_pos_mae_mm']:.2f}** |"
        )

    if wm_ol:
        lines.extend([
            "",
            "## 5. 世界模型开环预测精度（23 条未见验证轨迹 × 5 个起始窗口平均）",
            "",
            "| 预测步数 (时长) | 6-Joint MAE (°) | 5-DOF Arm MAE (°) | S6 夹爪 MAE (°) | 末端位置误差 (mm) | 末端姿态误差 (°) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for step_key, vals in wm_ol.items():
            h_num = step_key.replace("step_", "")
            lines.append(
                f"| Step {h_num} ({vals['horizon_s']:.2f}s) | {vals['q_mae_deg']:.3f}° | "
                f"{vals['arm_mae_deg']:.3f}° | {vals['s6_mae_deg']:.3f}° | "
                f"{vals['ee_mm']:.2f} mm | {vals['ori_deg']:.2f}° |"
            )

    report_path = out_dir / "comparison_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "ppo_eval_dir": str(ppo_eval_dir),
        "wins_arm_mae": f"{wins_arm}/{n}",
        "wins_ee_mae": f"{wins_ee}/{n}",
        "comparison_plot": str(comp_plot),
        "comparison_report": str(report_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Structured 23-trajectory validation evaluation for DOFBOT SuperMimic (PPO-schema identical)"
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="SuperMimic training run directory")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit actor.pt / best_actor.pt / checkpoint.pt")
    parser.add_argument("--use-final", action="store_true", help="Prefer actor.pt over best_actor.pt")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train", "all"])
    parser.add_argument("--delay-ms", type=float, default=80.0, help="Primary evaluation delay in ms (default: 80)")
    parser.add_argument(
        "--sweep-delays",
        type=float,
        nargs="+",
        default=[0.0, 40.0, 80.0, 120.0],
        help="Control delays (ms) for robustness sweep",
    )
    parser.add_argument("--ppo-eval-dir", type=Path, default=None, help="PPO eval directory containing summary.json for head-to-head comparison")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder (default: <run_dir>/eval/<tag>)")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device if torch.cuda.is_available() else "cpu"

    run_dir = args.run_dir.resolve()
    actor, wm_state, saved_cfg, chosen_ckpt = _load_actor_and_wm(
        run_dir, args.checkpoint, args.use_final, device
    )

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    else:
        tag = f"{chosen_ckpt.stem}_{args.split}_delay{int(round(args.delay_ms))}ms"
        out_dir = run_dir / "eval" / tag

    traj_dir = out_dir / "trajectories"
    plot_dir = out_dir / "plots"
    traj_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("===================================================================")
    print(f" DOFBOT SuperMimic Structured Eval | Checkpoint: {chosen_ckpt.name}")
    print(f" Run Dir   : {run_dir}")
    print(f" Output Dir: {out_dir}")
    print(f" Split     : {args.split} | Primary Delay: {args.delay_ms:.0f} ms | Device: {device}")
    print("===================================================================")

    # 1. Primary detailed evaluation (SuperMimic + Open-Loop baseline)
    sm_res = _rollout_split(actor, args.split, args.delay_ms, device, record_series=True)
    ol_res = _rollout_split(None, args.split, args.delay_ms, device, record_series=False)

    # 2. Delay robustness sweep (0 / 40 / 80 / 120 ms)
    sweep_sm: list[dict[str, Any]] = []
    sweep_ol: list[dict[str, Any]] = []
    for d_ms in args.sweep_delays:
        if abs(d_ms - args.delay_ms) < 1e-6:
            sweep_sm.append(sm_res["overall"])
            sweep_ol.append(ol_res["overall"])
        else:
            r_d = _rollout_split(actor, args.split, d_ms, device, record_series=False)
            o_d = _rollout_split(None, args.split, d_ms, device, record_series=False)
            sweep_sm.append(r_d["overall"])
            sweep_ol.append(o_d["overall"])

    # 3. Unseen-Val World Model open-loop rollout accuracy
    wm_ol = _eval_wm_open_loop(actor, wm_state, saved_cfg, args.split, args.delay_ms, device)

    # 4. Save per_trajectory.csv (EXACT same 27 columns as PPO eval_mjlab_val.py)
    csv_path = out_dir / "per_trajectory.csv"
    fieldnames = list(sm_res["per_trajectory"][0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sm_res["per_trajectory"])

    # 5. Save replay-friendly time-series NPZs (EXACT same keys as PPO eval_mjlab_val.py)
    s = sm_res["series"]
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

    n_trajs = len(sm_res["per_trajectory"])
    for i in range(n_trajs):
        row = sm_res["per_trajectory"][i]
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

    # 6. Overview & best/median/worst 6-joint tracking plots
    _save_overview_plot(
        sm_res=sm_res,
        ol_res=ol_res,
        sweep_sm=sweep_sm,
        sweep_ol=sweep_ol,
        save_path=plot_dir / "overview_23trajs.png",
        title=f"DOFBOT SuperMimic Validation ({run_dir.name} / {chosen_ckpt.name} @ {args.delay_ms:.0f} ms)",
    )

    order = np.argsort([r["arm_mae_deg"] for r in sm_res["per_trajectory"]])
    for pname, idx, tag_label in (
        ("best_traj.png", int(order[0]), "Best"),
        ("median_traj.png", int(order[len(order) // 2]), "Median"),
        ("worst_traj.png", int(order[-1]), "Worst"),
    ):
        row = sm_res["per_trajectory"][idx]
        plot_joint_and_ee_tracking(
            times=s["t"],
            q_des_deg=np.degrees(s["q_des_rad"][:, idx, :]) + 90.0,
            q_actual_deg=np.degrees(s["q_actual_rad"][:, idx, :]) + 90.0,
            q_cmd_deg=np.degrees(s["q_cmd_rad"][:, idx, :]) + 90.0,
            ref_ee_pos=s["ee_pos_des"][:, idx, :],
            actual_ee_pos=s["ee_pos_actual"][:, idx, :],
            save_path=plot_dir / pname,
            title=f"{tag_label} SuperMimic Val #{idx:02d} (ID #{row['dataset_id']:03d}, {row['category']}) @ {args.delay_ms:.0f}ms",
        )

    # 7. Optional head-to-head PPO comparison
    ppo_comp: dict[str, Any] | None = None
    if args.ppo_eval_dir is not None and (args.ppo_eval_dir / "summary.json").exists():
        ppo_comp = _save_ppo_comparison(
            sm_res=sm_res,
            ol_res=ol_res,
            sweep_sm=sweep_sm,
            sweep_ol=sweep_ol,
            wm_ol=wm_ol,
            ppo_eval_dir=args.ppo_eval_dir.resolve(),
            out_dir=out_dir,
            run_label=run_dir.name,
        )

    # 8. Save summary.json (PPO-compatible schema + wm_open_loop_accuracy)
    summary: dict[str, Any] = {
        "metadata": {
            "algorithm": "SuperMimic (Differentiable World Model + BPTT)",
            "run_dir": str(run_dir),
            "checkpoint": str(chosen_ckpt),
            "split": args.split,
            "primary_delay_ms": float(args.delay_ms),
            "num_trajectories": n_trajs,
        },
        "supermimic_overall": sm_res["overall"],
        "open_loop_baseline": ol_res["overall"],
        "per_category": sm_res["per_category"],
        "delay_sweep": {
            "supermimic": sweep_sm,
            "open_loop": sweep_ol,
        },
        "wm_open_loop_accuracy": wm_ol,
        "files": {
            "per_trajectory_csv": str(csv_path),
            "combined_rollouts_npz": str(traj_dir / "all_val_rollouts.npz"),
            "trajectories_dir": str(traj_dir),
            "plots_dir": str(plot_dir),
        },
    }
    if ppo_comp is not None:
        summary["ppo_comparison"] = ppo_comp

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 9. Human-readable console summary
    ov = sm_res["overall"]
    ol = ol_res["overall"]
    pj = ov["per_joint_mae_deg"]
    print("\n================ SUPERMIMIC VALIDATION SUMMARY (80 ms delay) ================")
    print(
        f"  5-DOF Arm Joint MAE : {ov['arm_mae_deg_mean']:.3f} ± {ov['arm_mae_deg_std']:.3f} deg "
        f"(median {ov['arm_mae_deg_median']:.3f}, range [{ov['arm_mae_deg_min']:.3f}, {ov['arm_mae_deg_max']:.3f}]) "
        f"[Open-loop: {ol['arm_mae_deg_mean']:.2f} deg]"
    )
    print(
        f"  Per-Joint MAE (deg) : J1={pj['J1']:.2f}  J2={pj['J2']:.2f}  J3={pj['J3']:.2f}  "
        f"J4={pj['J4']:.2f}  J5={pj['J5']:.2f}  S6={pj['S6']:.2f}"
    )
    print(f"  Joint Precision     : <1 deg: {ov['in_1deg_pct']:.1f}% | <2 deg: {ov['in_2deg_pct']:.1f}%")
    print(
        f"  EE 3D Pos MAE       : {ov['ee_pos_mae_mm_mean']:.2f} ± {ov['ee_pos_mae_mm_std']:.2f} mm "
        f"(median {ov['ee_pos_mae_mm_median']:.2f}, P95 {ov['ee_pos_p95_mm']:.2f}) "
        f"[Open-loop: {ol['ee_pos_mae_mm_mean']:.1f} mm]"
    )
    print(f"  EE Pos Precision    : <5 mm: {ov['in_5mm_pct']:.1f}% | <10 mm: {ov['in_10mm_pct']:.1f}%")
    print(f"  EE Orientation MAE  : {ov['ee_ori_mae_deg_mean']:.2f} deg | Collision: {ov['collision_rate']:.4f} | Reward: {ov['mean_ep_reward']:.2f}")
    if wm_ol:
        print("\n---------------- WORLD MODEL OPEN-LOOP ACCURACY (23 UNSEEN VAL) ----------------")
        for k, v in wm_ol.items():
            print(
                f"  {k:7s} ({v['horizon_s']:.2f}s) | q={v['q_mae_deg']:.3f}° "
                f"(arm={v['arm_mae_deg']:.3f}°, S6={v['s6_mae_deg']:.3f}°) | "
                f"EE={v['ee_mm']:.2f} mm | Ori={v['ori_deg']:.2f}°"
            )
    print("\nSaved structured results to:", out_dir)
    if ppo_comp is not None:
        print("  - comparison_report.md  :", ppo_comp["comparison_report"])
        print("  - comparison_plot       :", ppo_comp["comparison_plot"])
        print(f"  - Head-to-head win rate : Arm {ppo_comp['wins_arm_mae']} | EE {ppo_comp['wins_ee_mae']}")


if __name__ == "__main__":
    main()
