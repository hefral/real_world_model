#!/usr/bin/env python3
"""Real-robot World Model lag calibration & two-stage fine-tuning script.

Implements the complete Sim-to-Real World Model adaptation pipeline:
  0. Offline zero-phase Savitzky-Golay velocity estimation (Plan A) + anomaly filtering.
  1. Automatic pure dead-time lag calibration (grid search over arm_lag_substeps @ 2ms
     using exact compute_delayed_command alignment; S6 grip_lag=0 for arm5_sync).
  2. Stage 1 (Gradient-based SysID): Freeze MLP & EmpiricalNormalization, optimize a single
     shared 32-dim learnable ``c_real`` context vector initialized at ``sim_ctx_normalizer._mean``.
  3. Stage 2 (Residual Dynamics Fine-Tuning): Unfreeze MLP with low LR, frozen normalizers,
     downweighted ``joint_vel`` (Plan A), L2 weight anchoring to pretrained sim weights, and
     optional simulation replay regularization; early-stop on held-out real validation set.

Examples (run inside rl/):
  # 1. Calibrate pure dead-time lag + run Stage-1 c_real SysID diagnostic on val23_real_rep3
  uv run python scripts/finetune_world_model_real.py \
    --checkpoint logs/supermimic/dofbot_supermimic/2026-12-17_13-49-38_supermimic_v2_limit_1200/checkpoint.pt \
    --train-logs ../runtime_data/real_logs/val23_real_rep3 \
    --val-logs ../runtime_data/real_logs/val23_real_rep3 \
    --calibrate-lag --stage1-only --run-name diag_lag_sysid

  # 2. Full two-stage fine-tuning after collecting real_train_88 (val23 strictly held out!)
  uv run python scripts/finetune_world_model_real.py \
    --checkpoint logs/supermimic/dofbot_supermimic/2026-12-17_13-49-38_supermimic_v2_limit_1200/checkpoint.pt \
    --train-logs ../runtime_data/real_logs/train88_v1 \
    --val-logs ../runtime_data/real_logs/val23_real_rep3 \
    --calibrate-lag --run-name real_wm_ft_v1
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn

from dofbot_rl.utils import PROJECT_ROOT, RL_ROOT
from dofbot_rl.world_model.dynamics import ArmGenCoordRepresentation, SuperMimicDynamics
from dofbot_rl.world_model.kinematics import DofbotDiffFK
from dofbot_rl.world_model.real_data import (
    RealEpisode,
    build_deterministic_eval_windows,
    build_real_replay_buffer,
    load_real_episodes,
)
from dofbot_rl.world_model.wm_learner import (
    WorldModelLearner,
    WorldModelLearnerCfg,
    _quat_geodesic_sin_half,
)


def load_pretrained_world_model(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[SuperMimicDynamics, DofbotDiffFK, dict[str, Any]]:
    """Reconstruct and load ``SuperMimicDynamics`` + ``DofbotDiffFK`` from a SuperMimic checkpoint."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload.get("cfg", {})
    wm_state = payload["dynamics"] if "dynamics" in payload else payload

    hidden_dims = tuple(int(x) for x in cfg.get("wm_hidden_dims", (512, 512, 512)))
    use_bf16 = bool(cfg.get("wm_use_bf16", False))
    sim_ctx_dim = (
        int(wm_state["sim_ctx_normalizer._mean"].shape[0])
        if "sim_ctx_normalizer._mean" in wm_state
        else 32
    )

    rep = ArmGenCoordRepresentation(num_joints=6, dt=0.02, decimation=10).to(device)
    dynamics = SuperMimicDynamics(
        representation=rep,
        num_actions=6,
        hidden_dims=hidden_dims,
        sim_ctx_dim=sim_ctx_dim,
        use_bf16=use_bf16,
    ).to(device)
    dynamics.load_state_dict(wm_state)
    dynamics.eval()

    dofbot_xml = PROJECT_ROOT / "mujoco_sim" / "dofbot.xml"
    mj_model = mujoco.MjModel.from_xml_path(str(dofbot_xml))
    diff_fk = DofbotDiffFK.from_mjmodel(mj_model, ee_site_name="ee_site").to(device)
    return dynamics, diff_fk, cfg


@torch.no_grad()
def evaluate_real_open_loop(
    dynamics: SuperMimicDynamics,
    diff_fk: DofbotDiffFK,
    eval_windows: dict[str, torch.Tensor],
    c_real: torch.Tensor,
    horizons: tuple[int, ...] = (1, 4, 8, 16),
    chunk_size: int = 2048,
) -> dict[str, float]:
    """Evaluate open-loop multi-step rollout accuracy on real-robot windows."""
    dynamics.eval()
    states = eval_windows["state"]      # (N, H, 12)
    cmds = eval_windows["ctrl_cmd"]     # (N, H, 6)
    N, H, _ = states.shape
    max_step = H - 1
    valid_h = tuple(h for h in horizons if h <= max_step)

    pred_q_all, gt_q_all = [], []
    for i in range(0, N, chunk_size):
        s_b = states[i : i + chunk_size]
        u_b = cmds[i : i + chunk_size, :-1]
        ctx_b = c_real.unsqueeze(0).expand(s_b.shape[0], -1)
        pred_b = dynamics.rollout(s_b[:, 0], u_b, ctx_b)
        pq, _ = dynamics.representation.split_state(pred_b)
        gq, _ = dynamics.representation.split_state(s_b[:, 1:])
        pred_q_all.append(pq)
        gt_q_all.append(gq)

    pred_q = torch.cat(pred_q_all, dim=0)  # (N, H-1, 6)
    gt_q = torch.cat(gt_q_all, dim=0)      # (N, H-1, 6)

    q_err_deg = torch.rad2deg((pred_q - gt_q).abs())
    pred_ee, _, pred_quat = diff_fk.forward_pose(pred_q[..., :5])
    gt_ee, _, gt_quat = diff_fk.forward_pose(gt_q[..., :5])
    ee_mm = torch.linalg.norm(pred_ee - gt_ee, dim=-1) * 1000.0
    ori_vec = _quat_geodesic_sin_half(pred_quat, gt_quat)
    ori_deg = torch.rad2deg(
        2.0 * torch.asin(torch.clamp(0.5 * torch.linalg.norm(ori_vec, dim=-1), 0.0, 1.0))
    )

    metrics: dict[str, float] = {"num_windows": float(N)}
    for h in valid_h:
        idx = h - 1
        metrics[f"step{h}_arm_mae_deg"] = float(q_err_deg[:, idx, :5].mean().item())
        metrics[f"step{h}_s6_mae_deg"] = float(q_err_deg[:, idx, 5].mean().item())
        metrics[f"step{h}_ee_mm"] = float(ee_mm[:, idx].mean().item())
        metrics[f"step{h}_ori_deg"] = float(ori_deg[:, idx].mean().item())
        for j in range(5):
            metrics[f"step{h}_s{j+1}_mae_deg"] = float(q_err_deg[:, idx, j].mean().item())

    # Aggregate 1..8 step mean Arm MAE (key model-selection score)
    h_score = min(8, max_step)
    metrics["mean1to8_arm_mae_deg"] = float(q_err_deg[:, :h_score, :5].mean().item())
    metrics["mean1to8_ee_mm"] = float(ee_mm[:, :h_score].mean().item())
    return metrics


def _make_wm_loss_helper(
    dynamics: SuperMimicDynamics,
    diff_fk: DofbotDiffFK,
    vel_nominal_err: float,
    gripper_nominal_err: float,
) -> WorldModelLearner:
    """Create a WorldModelLearner solely to reuse its Bryson-weighted multi-step loss."""
    cfg = WorldModelLearnerCfg(
        lr=1e-4,
        nominal_error_joint_pos=0.05,
        nominal_error_gripper_pos=gripper_nominal_err,
        nominal_error_joint_vel=vel_nominal_err,
        nominal_error_ee_pos=0.005,
        nominal_error_ee_ori=0.05,
    )
    return WorldModelLearner(dynamics=dynamics, diff_fk=diff_fk, cfg=cfg)


def optimize_stage1_c_real(
    dynamics: SuperMimicDynamics,
    diff_fk: DofbotDiffFK,
    train_buf,
    horizon: int = 10,
    steps: int = 250,
    batch_size: int = 1024,
    lr: float = 0.03,
    prior_weight: float = 1e-3,
    vel_nominal_err: float = 5.0,
    gripper_nominal_err: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 1: Freeze MLP + normalizers, optimize a single shared 32-dim ``c_real`` in normalized z-space.

    Optimizing ``z_real`` in normalized space (with ``c_real = mean + z_real * (std + eps)``)
    ensures well-conditioned gradients across parameters spanning orders of magnitude
    (e.g. body_mass ~0.05 kg vs kp ~35 N*m/rad) and allows a clean Gaussian prior ``||z_real||^2``.
    """
    dynamics.eval()
    for p in dynamics.parameters():
        p.requires_grad_(False)

    assert dynamics.sim_ctx_normalizer is not None
    ctx_mean = dynamics.sim_ctx_normalizer._mean.detach().clone()
    ctx_scale = (dynamics.sim_ctx_normalizer._std + dynamics.sim_ctx_normalizer.eps).detach().clone()

    z_real = nn.Parameter(torch.zeros_like(ctx_mean))
    opt = torch.optim.Adam([z_real], lr=float(lr))
    loss_helper = _make_wm_loss_helper(dynamics, diff_fk, vel_nominal_err, gripper_nominal_err)

    last_loss = 0.0
    for st in range(1, steps + 1):
        # Cosine LR decay
        prog = (st - 1) / max(1, steps - 1)
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = train_buf.sample_windows(horizon, min(batch_size, train_buf.total_samples))
        states = batch["state"]
        cmds = batch["ctrl_cmd"][:, :-1]
        c_vec = ctx_mean + z_real * ctx_scale
        ctx_b = c_vec.unsqueeze(0).expand(states.shape[0], -1)

        pred = dynamics.rollout(states[:, 0], cmds, ctx_b)
        wm_loss, _ = loss_helper._compute_losses(pred, states[:, 1:])
        prior_loss = float(prior_weight) * torch.mean(z_real * z_real)
        loss = wm_loss + prior_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z_real], max_norm=2.0)
        opt.step()
        # Keep c_real within physically plausible ±4 sigma of training DR distribution
        with torch.no_grad():
            z_real.clamp_(-4.0, 4.0)
        last_loss = float(wm_loss.detach().item())

    c_real_final = (ctx_mean + z_real.detach() * ctx_scale).detach()
    stats = {
        "stage1_wm_loss": last_loss,
        "z_real_norm": float(torch.linalg.norm(z_real.detach()).item()),
        "z_real_max_abs": float(z_real.detach().abs().max().item()),
    }
    return c_real_final, stats


def calibrate_arm_lag(
    dynamics: SuperMimicDynamics,
    diff_fk: DofbotDiffFK,
    episodes: list[RealEpisode],
    candidate_lags: list[int],
    eval_horizon: int = 17,
    with_stage1: bool = True,
    stage1_steps: int = 120,
    device: torch.device = torch.device("cuda"),
) -> tuple[int, list[dict[str, Any]]]:
    """Grid-search pure dead-time ``arm_lag_substeps`` (2 ms/substep) on real data."""
    assert dynamics.sim_ctx_normalizer is not None
    c_nominal = dynamics.sim_ctx_normalizer._mean.detach().clone()

    results: list[dict[str, Any]] = []
    print("\n==================================================================================")
    print(" Pure Dead-Time Lag Calibration (2 ms/substep; S6 grip_lag=0)")
    print("==================================================================================")
    header = (
        f"{'lag_sub':>7} | {'lag_ms':>6} | {'0-shot 1s':>9} | {'0-shot 4s':>9} | {'0-shot 8s':>9} | "
        f"{'S1 1s':>7} | {'S1 4s':>7} | {'S1 8s':>7} | {'S1 16s':>7} | {'S1 EE(8s)':>9}"
    )
    print(header)
    print("-" * len(header))

    best_lag = candidate_lags[0]
    best_score = float("inf")

    for lag in candidate_lags:
        eval_win = build_deterministic_eval_windows(
            episodes, arm_lag_substeps=lag, horizon=eval_horizon, stride=12, device=device
        )
        m0 = evaluate_real_open_loop(dynamics, diff_fk, eval_win, c_nominal)

        if with_stage1:
            buf = build_real_replay_buffer(episodes, arm_lag_substeps=lag, device=device)
            c_fit, s1_info = optimize_stage1_c_real(
                dynamics, diff_fk, buf, horizon=10, steps=stage1_steps, batch_size=1024
            )
            m1 = evaluate_real_open_loop(dynamics, diff_fk, eval_win, c_fit)
        else:
            m1 = m0
            s1_info = {}

        score = m1["mean1to8_arm_mae_deg"]
        if score < best_score:
            best_score = score
            best_lag = lag

        row = {
            "arm_lag_substeps": int(lag),
            "arm_lag_ms": float(lag * 2.0),
            "zero_shot": m0,
            "stage1": m1,
            "stage1_info": s1_info,
        }
        results.append(row)
        print(
            f"{lag:7d} | {lag*2.0:6.1f} | "
            f"{m0['step1_arm_mae_deg']:8.3f}° | {m0['step4_arm_mae_deg']:8.3f}° | {m0['step8_arm_mae_deg']:8.3f}° | "
            f"{m1['step1_arm_mae_deg']:6.3f}° | {m1['step4_arm_mae_deg']:6.3f}° | {m1['step8_arm_mae_deg']:6.3f}° | "
            f"{m1.get('step16_arm_mae_deg', 0.0):6.3f}° | {m1['step8_ee_mm']:7.2f}mm"
        )

    print(f"-> Best calibrated pure dead-time lag: {best_lag} substeps ({best_lag * 2.0:.1f} ms) "
          f"| mean(1..8) Arm MAE = {best_score:.3f} deg")
    return best_lag, results


def finetune_stage2_mlp(
    dynamics: SuperMimicDynamics,
    diff_fk: DofbotDiffFK,
    train_buf,
    val_windows: dict[str, torch.Tensor],
    c_real_init: torch.Tensor,
    horizon: int = 10,
    steps: int = 600,
    batch_size: int = 1024,
    lr: float = 3e-5,
    anchor_lambda: float = 1e-2,
    vel_nominal_err: float = 5.0,
    gripper_nominal_err: float = 0.15,
    eval_interval: int = 50,
    train_c_real: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, float], list[dict[str, Any]]]:
    """Stage 2: Low-LR residual dynamics fine-tuning with frozen normalizers & L2 weight anchoring."""
    assert dynamics.sim_ctx_normalizer is not None
    ctx_mean = dynamics.sim_ctx_normalizer._mean.detach().clone()
    ctx_scale = (dynamics.sim_ctx_normalizer._std + dynamics.sim_ctx_normalizer.eps).detach().clone()

    # Keep normalizers strictly frozen in eval mode so pretrained feature scaling never drifts
    for n in dynamics.normalizers():
        n.eval()
        for p in n.parameters():
            p.requires_grad_(False)

    # Snapshot pretrained MLP weights for L2 anchoring: lambda * mean((theta - theta_sim)^2)
    sim_anchor: dict[str, torch.Tensor] = {}
    mlp_params: list[torch.nn.Parameter] = []
    for name, p in dynamics.mlp.named_parameters():
        p.requires_grad_(True)
        mlp_params.append(p)
        sim_anchor[name] = p.detach().clone()

    z_real = nn.Parameter(((c_real_init - ctx_mean) / ctx_scale).detach().clone())
    param_groups: list[dict[str, Any]] = [{"params": mlp_params, "lr": float(lr)}]
    if train_c_real:
        param_groups.append({"params": [z_real], "lr": float(lr * 5.0)})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)

    loss_helper = _make_wm_loss_helper(dynamics, diff_fk, vel_nominal_err, gripper_nominal_err)

    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in dynamics.state_dict().items()})
    best_c = c_real_init.detach().clone()
    best_val = evaluate_real_open_loop(dynamics, diff_fk, val_windows, best_c)
    best_score = best_val["mean1to8_arm_mae_deg"]
    history: list[dict[str, Any]] = [{"step": 0, "val": best_val}]

    print("\n==================================================================================")
    print(f" Stage 2 Residual Dynamics Fine-Tuning (steps={steps}, lr={lr:.1e}, anchor={anchor_lambda:.1e})")
    print("==================================================================================")
    print(
        f"  [Step   0] Val Arm MAE 1/4/8/16s: "
        f"{best_val['step1_arm_mae_deg']:.3f} / {best_val['step4_arm_mae_deg']:.3f} / "
        f"{best_val['step8_arm_mae_deg']:.3f} / {best_val.get('step16_arm_mae_deg', 0.0):.3f} deg | "
        f"EE(8s): {best_val['step8_ee_mm']:.2f} mm"
    )

    for st in range(1, steps + 1):
        dynamics.mlp.train()
        prog = (st - 1) / max(1, steps - 1)
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr_scale = 0.1 + 0.9 * cos
        opt.param_groups[0]["lr"] = float(lr) * lr_scale
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = float(lr * 5.0) * lr_scale

        batch = train_buf.sample_windows(horizon, min(batch_size, train_buf.total_samples))
        states = batch["state"]
        cmds = batch["ctrl_cmd"][:, :-1]
        c_vec = ctx_mean + z_real * ctx_scale
        ctx_b = c_vec.unsqueeze(0).expand(states.shape[0], -1)

        pred = dynamics.rollout(states[:, 0], cmds, ctx_b)
        wm_loss, _ = loss_helper._compute_losses(pred, states[:, 1:])

        # L2 weight anchoring toward pretrained simulation MLP weights
        anchor_loss = wm_loss.new_zeros(())
        if anchor_lambda > 0.0:
            sq_sum = wm_loss.new_zeros(())
            n_el = 0
            for name, p in dynamics.mlp.named_parameters():
                sq_sum = sq_sum + torch.sum((p - sim_anchor[name]) ** 2)
                n_el += p.numel()
            anchor_loss = float(anchor_lambda) * (sq_sum / max(1, n_el))

        loss = wm_loss + anchor_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp_params + ([z_real] if train_c_real else []), max_norm=1.0)
        opt.step()
        if train_c_real:
            with torch.no_grad():
                z_real.clamp_(-4.0, 4.0)

        if st % eval_interval == 0 or st == steps:
            c_now = (ctx_mean + z_real.detach() * ctx_scale).detach()
            val_m = evaluate_real_open_loop(dynamics, diff_fk, val_windows, c_now)
            score = val_m["mean1to8_arm_mae_deg"]
            marker = ""
            if score < best_score:
                best_score = score
                best_val = val_m
                best_c = c_now.clone()
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in dynamics.state_dict().items()})
                marker = " *BEST*"
            history.append({
                "step": st,
                "train_wm_loss": float(wm_loss.detach().item()),
                "anchor_loss": float(anchor_loss.detach().item()),
                "val": val_m,
            })
            print(
                f"  [Step {st:3d}] loss={float(wm_loss.item()):.3f} | Val Arm MAE 1/4/8/16s: "
                f"{val_m['step1_arm_mae_deg']:.3f} / {val_m['step4_arm_mae_deg']:.3f} / "
                f"{val_m['step8_arm_mae_deg']:.3f} / {val_m.get('step16_arm_mae_deg', 0.0):.3f} deg | "
                f"EE(8s): {val_m['step8_ee_mm']:.2f} mm{marker}"
            )

    return best_state, best_c, best_val, history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-robot World Model Lag Calibration & 2-Stage Fine-Tuning")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Pretrained SuperMimic checkpoint.pt")
    parser.add_argument("--train-logs", type=Path, nargs="+", required=True, help="Real training log dir(s)")
    parser.add_argument("--val-logs", type=Path, nargs="+", required=True, help="Held-out real val log dir(s)")
    parser.add_argument("--modes", type=str, default=None, help="Optional comma-separated mode filter for train logs")
    parser.add_argument("--val-modes", type=str, default=None, help="Optional comma-separated mode filter for val logs")
    parser.add_argument("--device", type=str, default="cuda:0")

    # Lag calibration
    parser.add_argument("--calibrate-lag", action="store_true", help="Grid search optimal pure dead-time arm_lag_substeps")
    parser.add_argument("--arm-lag-substeps", type=int, default=20, help="Fixed arm lag in 2ms substeps if not calibrating")
    parser.add_argument("--grip-lag-substeps", type=int, default=-1, help="S6 lag in 2ms substeps (-1 = auto from read_valid)")
    parser.add_argument("--lag-candidates", type=str, default="0,5,10,15,20,25,30,35,40,45,50")

    # Stage 1 & Stage 2 hyperparameters
    parser.add_argument("--stage1-only", action="store_true", help="Stop after Stage 1 (c_real SysID diagnostic)")
    parser.add_argument("--horizon", type=int, default=10, help="Autoregressive window length (H-1 predicted steps)")
    parser.add_argument("--stage1-steps", type=int, default=250)
    parser.add_argument("--stage1-lr", type=float, default=0.03)
    parser.add_argument("--stage2-steps", type=int, default=600)
    parser.add_argument("--stage2-lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--anchor-lambda", type=float, default=1e-2, help="L2 weight anchoring to pretrained sim MLP")
    parser.add_argument("--vel-nominal-err", type=float, default=5.0, help="Plan A downweighted qd nominal error (rad/s)")
    parser.add_argument("--gripper-nominal-err", type=float, default=0.15, help="S6 nominal error (rad)")
    parser.add_argument("--eval-interval", type=int, default=50)

    parser.add_argument("--run-name", type=str, default="real_wm_ft")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else None
    val_modes = [m.strip() for m in args.val_modes.split(",") if m.strip()] if args.val_modes else None

    print(f"[Load] Pretrained World Model: {args.checkpoint}")
    dynamics, diff_fk, src_cfg = load_pretrained_world_model(args.checkpoint, device=device)

    train_eps = load_real_episodes(args.train_logs, modes=train_modes)
    val_eps = load_real_episodes(args.val_logs, modes=val_modes)
    print(
        f"[Data] Train episodes: {len(train_eps)} ({sum(e.num_steps for e in train_eps):,} steps) | "
        f"Val episodes: {len(val_eps)} ({sum(e.num_steps for e in val_eps):,} steps)"
    )

    # 1. Lag calibration (or use user-specified lag)
    lag_results: list[dict[str, Any]] = []
    if args.calibrate_lag:
        cands = [int(x.strip()) for x in args.lag_candidates.split(",") if x.strip()]
        arm_lag, lag_results = calibrate_arm_lag(
            dynamics=dynamics,
            diff_fk=diff_fk,
            episodes=train_eps,
            candidate_lags=cands,
            with_stage1=True,
            stage1_steps=120,
            device=device,
        )
    else:
        arm_lag = int(args.arm_lag_substeps)
        print(f"[Lag] Using fixed arm_lag_substeps={arm_lag} ({arm_lag * 2.0:.1f} ms), grip_lag={args.grip_lag_substeps}")

    train_buf = build_real_replay_buffer(
        train_eps, arm_lag_substeps=arm_lag, grip_lag_substeps=args.grip_lag_substeps, device=device
    )
    val_windows = build_deterministic_eval_windows(
        val_eps,
        arm_lag_substeps=arm_lag,
        grip_lag_substeps=args.grip_lag_substeps,
        horizon=17,
        stride=10,
        device=device,
    )

    # 2. Baseline (Zero-shot pretrained WM with nominal sim_ctx)
    assert dynamics.sim_ctx_normalizer is not None
    c_nominal = dynamics.sim_ctx_normalizer._mean.detach().clone()
    m_zero = evaluate_real_open_loop(dynamics, diff_fk, val_windows, c_nominal)
    print("\n=== Baseline (Zero-Shot Pretrained WM @ nominal sim_ctx) ===")
    print(
        f"  Val Arm MAE 1/4/8/16s : {m_zero['step1_arm_mae_deg']:.3f} / {m_zero['step4_arm_mae_deg']:.3f} / "
        f"{m_zero['step8_arm_mae_deg']:.3f} / {m_zero.get('step16_arm_mae_deg', 0.0):.3f} deg | "
        f"EE(8s): {m_zero['step8_ee_mm']:.2f} mm"
    )
    print(
        "  Per-joint 8-step MAE  : "
        + "  ".join(f"S{j+1}={m_zero[f'step8_s{j+1}_mae_deg']:.3f}°" for j in range(5))
        + f"  S6={m_zero['step8_s6_mae_deg']:.3f}°"
    )

    # 3. Stage 1: Gradient SysID on 32-dim c_real
    c_stage1, s1_stats = optimize_stage1_c_real(
        dynamics=dynamics,
        diff_fk=diff_fk,
        train_buf=train_buf,
        horizon=args.horizon,
        steps=args.stage1_steps,
        batch_size=args.batch_size,
        lr=args.stage1_lr,
        vel_nominal_err=args.vel_nominal_err,
        gripper_nominal_err=args.gripper_nominal_err,
    )
    m_stage1 = evaluate_real_open_loop(dynamics, diff_fk, val_windows, c_stage1)
    print("\n=== Stage 1 (Frozen MLP, Learnable 32-dim c_real SysID) ===")
    print(
        f"  Val Arm MAE 1/4/8/16s : {m_stage1['step1_arm_mae_deg']:.3f} / {m_stage1['step4_arm_mae_deg']:.3f} / "
        f"{m_stage1['step8_arm_mae_deg']:.3f} / {m_stage1.get('step16_arm_mae_deg', 0.0):.3f} deg | "
        f"EE(8s): {m_stage1['step8_ee_mm']:.2f} mm  (|z|={s1_stats['z_real_norm']:.2f})"
    )
    print(
        "  Per-joint 8-step MAE  : "
        + "  ".join(f"S{j+1}={m_stage1[f'step8_s{j+1}_mae_deg']:.3f}°" for j in range(5))
        + f"  S6={m_stage1['step8_s6_mae_deg']:.3f}°"
    )

    # 4. Stage 2: Residual Dynamics Fine-Tuning
    best_state = {k: v.detach().cpu() for k, v in dynamics.state_dict().items()}
    best_c = c_stage1.detach().clone()
    m_stage2 = m_stage1
    s2_hist: list[dict[str, Any]] = []

    if not args.stage1_only:
        best_state, best_c, m_stage2, s2_hist = finetune_stage2_mlp(
            dynamics=dynamics,
            diff_fk=diff_fk,
            train_buf=train_buf,
            val_windows=val_windows,
            c_real_init=c_stage1,
            horizon=args.horizon,
            steps=args.stage2_steps,
            batch_size=args.batch_size,
            lr=args.stage2_lr,
            anchor_lambda=args.anchor_lambda,
            vel_nominal_err=args.vel_nominal_err,
            gripper_nominal_err=args.gripper_nominal_err,
            eval_interval=args.eval_interval,
        )
        print("\n=== Stage 2 Best (Residual Fine-Tuned Real World Model) ===")
        print(
            f"  Val Arm MAE 1/4/8/16s : {m_stage2['step1_arm_mae_deg']:.3f} / {m_stage2['step4_arm_mae_deg']:.3f} / "
            f"{m_stage2['step8_arm_mae_deg']:.3f} / {m_stage2.get('step16_arm_mae_deg', 0.0):.3f} deg | "
            f"EE(8s): {m_stage2['step8_ee_mm']:.2f} mm"
        )
        print(
            "  Per-joint 8-step MAE  : "
            + "  ".join(f"S{j+1}={m_stage2[f'step8_s{j+1}_mae_deg']:.3f}°" for j in range(5))
            + f"  S6={m_stage2['step8_s6_mae_deg']:.3f}°"
        )

    # Save artifacts
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = args.out_dir or (RL_ROOT / "logs" / "supermimic" / "real_wm_finetune" / f"{ts}_{args.run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "source_checkpoint": str(args.checkpoint),
            "source_cfg": src_cfg,
            "dynamics": best_state,
            "c_real": best_c.detach().cpu(),
            "c_stage1": c_stage1.detach().cpu(),
            "arm_lag_substeps": int(arm_lag),
            "grip_lag_substeps": int(args.grip_lag_substeps),
            "arm_lag_ms": float(arm_lag * 2.0),
            "stage1_only": bool(args.stage1_only),
            "metrics": {"zero_shot": m_zero, "stage1": m_stage1, "stage2": m_stage2},
        },
        out_dir / "world_model_real.pt",
    )
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_checkpoint": str(args.checkpoint),
                "train_logs": [str(p) for p in args.train_logs],
                "val_logs": [str(p) for p in args.val_logs],
                "arm_lag_substeps": int(arm_lag),
                "arm_lag_ms": float(arm_lag * 2.0),
                "grip_lag_substeps": int(args.grip_lag_substeps),
                "c_real": [float(x) for x in best_c.detach().cpu().tolist()],
                "lag_calibration": lag_results,
                "zero_shot": m_zero,
                "stage1": m_stage1,
                "stage1_stats": s1_stats,
                "stage2": m_stage2,
                "stage2_history": s2_hist,
            },
            f,
            indent=2,
        )
    print(f"\n[Saved] Real World Model & calibration report -> {out_dir}")


if __name__ == "__main__":
    main()
