#!/usr/bin/env python3
"""GPU training entrypoint for the standalone DOFBOT SuperMimic task (Dofbot-SuperMimic-v0).

Trains SuperMimic (Differentiable World Model + BPTT Actor-Critic) natively on GPU via
``mjlab`` (MuJoCo Warp) on the exact same 6-DOF DOFBOT robot, 177 train / 23 val dataset,
causal 96-dim observations, 6-DOF absolute servo actions, and domain randomization as
``Dofbot-Track-v0`` (PPO) for a direct, apples-to-apples comparison.

Examples (run inside rl/):
  # 1. Default GPU training (1024 MuJoCo Warp envs, SuperMimic Ratio scheduling)
  uv run python scripts/train_world_model.py --run-name supermimic_6dof_v1

  # 2. Quick 200-iter comparison run
  uv run python scripts/train_world_model.py --iters 200 --run-name supermimic_200

  # 3. Pure BPTT ablation (without Critic)
  uv run python scripts/train_world_model.py --no-critic --run-name supermimic_bptt_only

  # 4. Resume from checkpoint
  uv run python scripts/train_world_model.py --resume logs/supermimic/dofbot_supermimic/<run>/checkpoint.pt
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

import dofbot_rl.world_model  # noqa: F401  (registers Dofbot-SuperMimic-v0)
from dofbot_rl.utils import RL_ROOT, load_config
from dofbot_rl.world_model import (
    BpttPolicyLearnerCfg,
    SuperMimicRunner,
    SuperMimicRunnerCfg,
    TASK_ID_SUPERMIMIC_TRAIN,
    WorldModelLearnerCfg,
)


DEFAULT_WM_CONFIG = RL_ROOT / "configs" / "world_model_track.yaml"


def _runner_cfg_from_yaml(cfg_dict: dict) -> SuperMimicRunnerCfg:
    col = cfg_dict.get("collection", {})
    wm = cfg_dict.get("world_model", {})
    pol = cfg_dict.get("policy", {})
    tr = cfg_dict.get("training", {})
    env = cfg_dict.get("env", {})

    return SuperMimicRunnerCfg(
        seed=int(cfg_dict.get("seed", 42)),
        experiment_name=str(cfg_dict.get("experiment_name", "dofbot_supermimic")),
        run_name=str(cfg_dict.get("run_name", "supermimic_6dof_gpu")),
        buffer_size=int(col.get("buffer_size", 512)),
        warmup_steps=int(col.get("warmup_steps", 16)),
        explore_noise_std=float(col.get("explore_noise_std", 0.10)),
        explore_noise_min=float(col.get("explore_noise_min", 0.025)),
        replay_ratio=float(col.get("replay_ratio", 16.0)),
        wm_pretrain_rounds=int(col.get("wm_pretrain_rounds", 8)),
        max_delay_ctrl_steps=int(col.get("max_delay_ctrl_steps", 6)),
        wm_hidden_dims=tuple(int(x) for x in wm.get("hidden_dims", [512, 512, 512])),
        wm_use_bf16=bool(wm.get("use_bf16", False)),
        lr_min_ratio=float(wm.get("lr_min_ratio", 0.08)),
        wm=WorldModelLearnerCfg(
            lr=float(wm.get("lr", 3e-4)),
            num_batches=int(wm.get("num_batches", 8)),
            batch_size=int(wm.get("batch_size", 2048)),
            horizon=int(wm.get("horizon", 8)),
            use_muon=bool(wm.get("use_muon", True)),
            max_grad_norm=float(wm.get("max_grad_norm", 1.0)),
            nominal_error_joint_pos=float(wm.get("nominal_error_joint_pos", 0.05)),
            nominal_error_gripper_pos=float(wm.get("nominal_error_gripper_pos", 0.05)),
            nominal_error_joint_vel=float(wm.get("nominal_error_joint_vel", 1.50)),
            nominal_error_ee_pos=float(wm.get("nominal_error_ee_pos", 0.005)),
            nominal_error_ee_ori=float(wm.get("nominal_error_ee_ori", 0.05)),
        ),
        actor_hidden_dims=tuple(int(x) for x in pol.get("actor_hidden_dims", [256, 256])),
        critic_hidden_dims=tuple(int(x) for x in pol.get("critic_hidden_dims", [256, 256])),
        policy=BpttPolicyLearnerCfg(
            lr=float(pol.get("lr", 3e-4)),
            num_batches=int(pol.get("num_batches", 2)),
            batch_size=int(pol.get("batch_size", 2048)),
            horizon=int(pol.get("horizon", 32)),
            gamma=float(pol.get("gamma", 0.99)),
            lam=float(pol.get("lam", 0.95)),
            survival_masking=bool(pol.get("survival_masking", False)),
            beta2=float(pol.get("beta2", 0.95)),
            max_grad_norm=float(pol.get("max_grad_norm", 1.0)),
            grad_clip_value=float(pol.get("grad_clip_value", 0.1)),
            use_muon=bool(pol.get("use_muon", True)),
            use_critic=bool(pol.get("use_critic", True)),
            critic_epochs=int(pol.get("critic_epochs", 5)),
            critic_minibatches=int(pol.get("critic_minibatches", 4)),
        ),
        max_iterations=int(tr.get("max_iterations", 2000)),
        steps_per_iter=int(col.get("steps_per_iter", 8)),
        log_interval=int(tr.get("log_interval", 10)),
        eval_interval=int(tr.get("eval_interval", 50)),
        save_interval=int(tr.get("save_interval", 100)),
        eval_delay_ms=float(env.get("eval_delay_ms", 80.0)),
        export_onnx=bool(tr.get("export_onnx", True)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU SuperMimic World Model + BPTT Trainer (Dofbot-SuperMimic-v0)"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_WM_CONFIG, help="YAML config path")
    parser.add_argument("--task", type=str, default=None, help="Registered mjlab task ID")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, help="CUDA device (default: cuda:0)")
    parser.add_argument("--num-envs", type=int, default=None, help="Override GPU parallel envs")
    parser.add_argument("--iters", type=int, default=None, help="Override training.max_iterations")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override collection.warmup_steps")
    parser.add_argument("--replay-ratio", type=float, default=None, help="Override SuperMimic replay_ratio")
    parser.add_argument("--horizon", type=int, default=None, help="Override policy BPTT horizon")
    parser.add_argument("--no-critic", action="store_true", help="Pure BPTT without Critic")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from checkpoint.pt")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    configure_torch_backends()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for Dofbot-SuperMimic-v0 (MuJoCo Warp + GPU SuperMimic). "
            "No CUDA device was detected."
        )

    yaml_cfg = load_config(args.config) if args.config.exists() else {}
    task_id = str(args.task or yaml_cfg.get("task_id", TASK_ID_SUPERMIMIC_TRAIN))
    device = str(args.device or yaml_cfg.get("device", "cuda:0"))

    env_cfg = load_env_cfg(task_id, play=False)
    runner_cfg: SuperMimicRunnerCfg = (
        _runner_cfg_from_yaml(yaml_cfg) if yaml_cfg else load_rl_cfg(task_id)
    )

    if "env" in yaml_cfg and "num_envs" in yaml_cfg["env"]:
        env_cfg.scene.num_envs = int(yaml_cfg["env"]["num_envs"])
    if args.num_envs is not None:
        env_cfg.scene.num_envs = int(args.num_envs)
    if args.run_name is not None:
        runner_cfg.run_name = args.run_name
    if args.seed is not None:
        runner_cfg.seed = int(args.seed)
    if args.iters is not None:
        runner_cfg.max_iterations = int(args.iters)
    if args.warmup_steps is not None:
        runner_cfg.warmup_steps = int(args.warmup_steps)
    if args.replay_ratio is not None:
        runner_cfg.replay_ratio = float(args.replay_ratio)
    if args.horizon is not None:
        runner_cfg.policy.horizon = int(args.horizon)
    if args.no_critic:
        runner_cfg.policy.use_critic = False

    env_cfg.seed = runner_cfg.seed
    np.random.seed(runner_cfg.seed)
    torch.manual_seed(runner_cfg.seed)

    log_root = (RL_ROOT / "logs" / "supermimic" / runner_cfg.experiment_name).resolve()
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir_name = f"{ts}_{runner_cfg.run_name}" if runner_cfg.run_name else ts
    log_dir = log_root / run_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print(f" DOFBOT SuperMimic GPU (World Model + BPTT) | Task: {task_id}")
    print(
        f" GPU Envs        : {env_cfg.scene.num_envs:,} x {runner_cfg.steps_per_iter} steps/iter "
        f"| Buffer: {env_cfg.scene.num_envs * runner_cfg.buffer_size:,} transitions (GPU)"
    )
    print(
        f" Horizons WM/Pol : {runner_cfg.wm.horizon}/{runner_cfg.policy.horizon} | "
        f"ReplayRatio: {runner_cfg.replay_ratio:.1f} | Critic: {runner_cfg.policy.use_critic}"
    )
    print(f" Max Iterations  : {runner_cfg.max_iterations:,} | Device: {device}")
    print(f" Log dir         : {log_dir}")
    print("============================================================")

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    dump_yaml(log_dir / "params" / "env.yaml", env_cfg.__dict__)

    runner_cls = load_runner_cls(task_id) or SuperMimicRunner
    runner = runner_cls(raw_env, runner_cfg, log_dir=log_dir, device=device)

    if args.resume is not None:
        print(f"[Resume] Loading SuperMimic checkpoint from: {args.resume}")
        runner.load(args.resume, map_location=device)

    try:
        runner.learn(num_learning_iterations=runner_cfg.max_iterations)
    finally:
        raw_env.close()
        print(f"[Saved] SuperMimic Run -> {log_dir}")
        print(f"[Hint]  TensorBoard    -> uv run tensorboard --logdir {log_root}")


if __name__ == "__main__":
    main()
