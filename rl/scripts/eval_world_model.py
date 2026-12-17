#!/usr/bin/env python3
"""Evaluate or interactively visualize a GPU-trained DOFBOT SuperMimic checkpoint.

Evaluates on the EXACT same 23 unseen validation trajectories & 80 ms delay GPU benchmark
as ``scripts/play_mjlab.py`` (PPO), plus reports open-loop World Model rollout accuracy
against true GPU MuJoCo Warp physics.

Examples (run inside rl/):
  # 1. Headless GPU evaluation across all 23 unseen val trajectories + open-loop WM accuracy
  uv run python scripts/eval_world_model.py \
      --run-dir logs/supermimic/dofbot_supermimic/<run> --headless --plot val_supermimic.png

  # 2. Interactive Native MuJoCo 3D viewer (with translucent green ghost reference arm)
  uv run python scripts/eval_world_model.py \
      --run-dir logs/supermimic/dofbot_supermimic/<run> --viewer native

  # 3. Direct checkpoint path also supported
  uv run python scripts/eval_world_model.py \
      --checkpoint logs/supermimic/dofbot_supermimic/<run>/checkpoint.pt --headless
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer

import dofbot_rl.world_model  # noqa: F401
from dofbot_rl.mjlab_task.actions import DofbotAbsoluteServoAction
from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommand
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


def _resolve_paths(
    run_dir: Path | None, checkpoint: Path | None, use_final: bool
) -> tuple[Path, Path | None, Path | None]:
    if checkpoint is not None:
        ckpt = checkpoint.resolve()
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        rdir = ckpt.parent
        if ckpt.name == "checkpoint.pt":
            return rdir, ckpt, None
        return rdir, (rdir / "checkpoint.pt" if (rdir / "checkpoint.pt").exists() else None), ckpt

    if run_dir is None:
        raise ValueError("Provide either --run-dir or --checkpoint.")
    rdir = run_dir.resolve()
    if not rdir.exists():
        raise FileNotFoundError(f"Run directory not found: {rdir}")
    ckpt = rdir / "checkpoint.pt" if (rdir / "checkpoint.pt").exists() else None
    actor_file = (
        rdir / "actor.pt"
        if use_final or not (rdir / "best_actor.pt").exists()
        else rdir / "best_actor.pt"
    )
    return rdir, ckpt, (actor_file if actor_file.exists() else None)


@torch.no_grad()
def evaluate_world_model_open_loop_gpu(
    dynamics: SuperMimicDynamics,
    diff_fk: DofbotDiffFK,
    env: ManagerBasedRlEnv,
    actor: WorldModelActor | None,
    horizons: tuple[int, ...] = (1, 4, 8, 16),
    max_delay_ctrl_steps: int = 6,
) -> dict[int, tuple[float, float]]:
    """Compare open-loop autoregressive World Model rollouts against true GPU MuJoCo Warp physics."""
    dynamics.eval()
    obs, _ = env.reset()
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term("trajectory"))
    act_term = cast(DofbotAbsoluteServoAction, env.action_manager.get_term("servo_pos"))
    sim_ctx = extract_sim_ctx(env) if dynamics.sim_ctx_dim > 0 else None
    enc_bias = _get_encoder_bias(env, cmd)
    bias6 = torch.cat([enc_bias, torch.zeros((env.num_envs, 1), device=env.device)], dim=-1)

    q0 = cmd.read_robot_q6_rad(biased=False)
    queue_len = max_delay_ctrl_steps + 1
    cmd_queue = (q0 - bias6).unsqueeze(1).expand(-1, queue_len, -1).clone()

    # Warm a few steps so delay buffers are active
    warmup = 10
    for _ in range(warmup):
        actions = actor(obs["actor"]) if actor is not None else torch.zeros((env.num_envs, 6), device=env.device)
        q_cmd_phys = torch.clamp(
            cmd.q_des_rad + act_term.cfg.delta_scale_rad * torch.clamp(actions, -1.0, 1.0),
            cmd.q_low,
            cmd.q_high,
        ) - bias6
        obs, _, _, _, _ = env.step(actions)
        cmd_queue = torch.cat([q_cmd_phys.unsqueeze(1), cmd_queue[:, :-1]], dim=1)

    max_h = max(horizons)
    init_state = torch.cat([cmd.read_robot_q6_rad(biased=False), cmd.read_robot_qd6_rad()], dim=-1)
    u_eff_list: list[torch.Tensor] = []
    gt_states: list[torch.Tensor] = []

    for _ in range(max_h):
        pre_ep = env.episode_length_buf.clone()
        actions = actor(obs["actor"]) if actor is not None else torch.zeros((env.num_envs, 6), device=env.device)
        q_cmd_phys = torch.clamp(
            cmd.q_des_rad + act_term.cfg.delta_scale_rad * torch.clamp(actions, -1.0, 1.0),
            cmd.q_low,
            cmd.q_high,
        ) - bias6
        obs, _, _, _, _ = env.step(actions)
        lags = _get_actuator_lags(env)
        cmd_queue = torch.cat([q_cmd_phys.unsqueeze(1), cmd_queue[:, :-1]], dim=1)
        u_eff = compute_delayed_command(cmd_queue, lags, pre_ep, decimation=env.cfg.decimation)
        u_eff_list.append(u_eff)
        gt_states.append(torch.cat([cmd.read_robot_q6_rad(biased=False), cmd.read_robot_qd6_rad()], dim=-1))

    cmd_seq = torch.stack(u_eff_list, dim=1)    # (E, max_h, 6)
    gt_seq = torch.stack(gt_states, dim=1)      # (E, max_h, 12)
    pred_seq = dynamics.rollout(init_state, cmd_seq, sim_ctx)

    pred_q, _ = dynamics.representation.split_state(pred_seq)
    gt_q, _ = dynamics.representation.split_state(gt_seq)
    pred_ee, _, _ = diff_fk.forward_pose(pred_q[..., :5])
    gt_ee, _, _ = diff_fk.forward_pose(gt_q[..., :5])

    results: dict[int, tuple[float, float]] = {}
    for h in horizons:
        q_mae_deg = float(torch.rad2deg((pred_q[:, h - 1] - gt_q[:, h - 1]).abs()).mean().item())
        ee_err_mm = float(torch.linalg.norm(pred_ee[:, h - 1] - gt_ee[:, h - 1], dim=-1).mean().item() * 1000.0)
        results[h] = (q_mae_deg, ee_err_mm)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate / visualize GPU DOFBOT SuperMimic World Model & BPTT policy"
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="SuperMimic run directory")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to checkpoint.pt or best_actor.pt")
    parser.add_argument("--use-final", action="store_true", help="Prefer actor.pt over best_actor.pt")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train", "all"])
    parser.add_argument("--delay-ms", type=float, default=80.0, help="Fixed control delay in ms during eval")
    parser.add_argument("--num-envs", type=int, default=None, help="Override num_envs (default: 23 headless, 1 viewer)")
    parser.add_argument("--traj-idx", type=int, default=0, help="Initial trajectory index for viewer or plot")
    parser.add_argument("--viewer", type=str, default="native", choices=["native", "viser"])
    parser.add_argument("--headless", "--no-render", dest="headless", action="store_true", help="Headless GPU eval")
    parser.add_argument("--wm-only", action="store_true", help="Evaluate open-loop world model accuracy only")
    parser.add_argument("--plot", type=Path, default=None, help="Save 6-joint + EE tracking plot PNG")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device if torch.cuda.is_available() else "cpu"

    run_dir, ckpt_path, actor_path = _resolve_paths(args.run_dir, args.checkpoint, args.use_final)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False) if ckpt_path else {}
    saved_cfg = payload.get("cfg", {})

    env_cfg = load_env_cfg(TASK_ID_SUPERMIMIC_TRAIN, play=True)
    cmd_cfg = env_cfg.commands["trajectory"]
    cmd_cfg.split = args.split
    if not args.headless and not args.wm_only:
        cmd_cfg.fixed_traj_idx = int(args.traj_idx)

    lag_steps = max(0, int(round(args.delay_ms / 2.0)))
    for act in env_cfg.scene.entities["robot"].articulation.actuators:
        act.delay_min_lag = lag_steps
        act.delay_max_lag = lag_steps
        act.delay_hold_prob = 1.0

    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    else:
        env_cfg.scene.num_envs = 23 if (args.headless or args.wm_only) else 1

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    diff_fk = DofbotDiffFK.from_mjmodel(
        raw_env.sim.mj_model, ee_site_name="ee_site"
    ).to(device)

    # Load Actor
    actor_hidden = tuple(saved_cfg.get("actor_hidden_dims", (256, 256)))
    actor = WorldModelActor(obs_dim=96, action_dim=6, hidden_dims=actor_hidden).to(device)
    if actor_path is not None:
        actor.load_state_dict(torch.load(actor_path, map_location=device, weights_only=True))
        print(f"[Eval] Loaded SuperMimic Actor : {actor_path}")
    elif "actor" in payload:
        actor.load_state_dict(payload["actor"])
        print(f"[Eval] Loaded SuperMimic Actor : {ckpt_path}")
    else:
        raise FileNotFoundError(f"No actor weights found in {run_dir}")
    actor.eval()

    # Load World Model & run open-loop rollout accuracy test
    wm_path = run_dir / "world_model.pt"
    wm_state = (
        torch.load(wm_path, map_location=device, weights_only=True)
        if wm_path.exists()
        else payload.get("dynamics")
    )
    if wm_state is not None:
        sim_ctx_dim = int(extract_sim_ctx(raw_env).shape[-1])
        wm_hidden = tuple(saved_cfg.get("wm_hidden_dims", (512, 512, 512)))
        rep = ArmGenCoordRepresentation(num_joints=6, dt=raw_env.step_dt, decimation=raw_env.cfg.decimation).to(device)
        dynamics = SuperMimicDynamics(
            representation=rep,
            num_actions=6,
            hidden_dims=wm_hidden,
            sim_ctx_dim=sim_ctx_dim,
            use_bf16=False,
        ).to(device)
        dynamics.load_state_dict(wm_state)
        ol_metrics = evaluate_world_model_open_loop_gpu(
            dynamics=dynamics,
            diff_fk=diff_fk,
            env=raw_env,
            actor=actor,
            max_delay_ctrl_steps=int(saved_cfg.get("max_delay_ctrl_steps", 6)),
        )
        print("[SuperMimic World Model Open-Loop Rollout Accuracy vs. GPU MuJoCo Warp]")
        for h, (q_deg, ee_mm) in ol_metrics.items():
            print(
                f"  Step {h:2d} ({h * raw_env.step_dt:.2f}s) | "
                f"6-Joint MAE: {q_deg:6.3f} deg | EE Pos Error: {ee_mm:6.2f} mm"
            )

    if args.wm_only:
        raw_env.close()
        return

    cmd = cast(DofbotTrajectoryCommand, raw_env.command_manager.get_term("trajectory"))
    act_term = cast(DofbotAbsoluteServoAction, raw_env.action_manager.get_term("servo_pos"))
    print(
        f"[Eval] Split={args.split} ({cmd.num_trajs} trajs) | Envs={env_cfg.scene.num_envs} | "
        f"Delay={args.delay_ms:.0f} ms ({lag_steps} physics steps)"
    )

    if not args.headless:
        from play_mjlab import DofbotNativeViewer  # reuse native viewer with trajectory hotkeys

        vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)

        def _policy_fn(obs_dict):
            with torch.no_grad():
                return actor(obs_dict["actor"])

        try:
            if args.viewer == "native":
                DofbotNativeViewer(vec_env, _policy_fn, cmd).run()
            else:
                ViserPlayViewer(vec_env, _policy_fn).run()
        finally:
            vec_env.close()
        return

    # Quantitative headless GPU evaluation (identical metrics to play_mjlab.py PPO eval)
    obs, _ = raw_env.reset()
    n_steps = cmd.traj_len - 1
    plot_env = args.traj_idx % raw_env.num_envs

    ep_rew = torch.zeros(raw_env.num_envs, device=device)
    per_joint_errs, ee_errs, ori_errs, in1s, in2ds, cols, trq_sats = [], [], [], [], [], [], []
    times_log, qdes_log, qact_log, qcmd_log, ref_ee_log, act_ee_log = [], [], [], [], [], []

    with torch.no_grad():
        for step in range(n_steps):
            actions = actor(obs["actor"])
            obs, rew, _, _, _ = raw_env.step(actions)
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
    print(f" SuperMimic GPU Headless Eval ({args.split}, {raw_env.num_envs} envs, {args.delay_ms:.0f} ms delay)")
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
            title=f"DOFBOT SuperMimic GPU ({args.split} traj #{plot_env}, {args.delay_ms:.0f}ms delay)",
        )
        print(f"[Plot] Saved 6-joint + EE tracking plot -> {saved}")

    raw_env.close()


if __name__ == "__main__":
    main()
