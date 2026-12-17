#!/usr/bin/env python3
"""Official mjlab + rsl_rl PPO training entrypoint for DOFBOT 6-DOF tracking.

Uses mjlab's native ``ManagerBasedRlEnv`` (MuJoCo Warp GPU), ``RslRlVecEnvWrapper``,
and ``MjlabOnPolicyRunner`` (rsl_rl 5.5 OnPolicyRunner), plus automatic ONNX export
(both raw ``policy.onnx`` and deployment-ready ``policy_abs_rad.onnx`` outputting
6-DOF absolute servo target angles in radians).

Examples (run inside rl/):
  # 1. Default 4096 GPU envs x 10,000 iterations (RSL-RL + TensorBoard)
  uv run python scripts/train_mjlab.py --agent.run-name ppo_sim2real_v2

  # 2. Quick 500-iteration baseline run
  uv run python scripts/train_mjlab.py --agent.run-name ppo_baseline_500 --agent.max-iterations 500

  # 3. Resume from latest checkpoint
  uv run python scripts/train_mjlab.py --agent.resume
"""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

import torch
import torch.nn as nn
import tyro

import mjlab
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends

import dofbot_rl.mjlab_task  # noqa: F401  (registers Dofbot-Track-v0)
from dofbot_rl.dataset_loader import GRIPPER_RAD_MAX, GRIPPER_RAD_MIN
from dofbot_rl.mjlab_task import TASK_ID_TRAIN
from dofbot_rl.mjlab_task.actions import DofbotAbsoluteServoAction
from dofbot_rl.utils import RL_ROOT


class _AbsoluteServoOnnxWrapper(nn.Module):
    """Wraps trained rsl_rl actor to directly output 6-DOF absolute servo angles (rad)."""

    def __init__(self, actor_module: nn.Module, delta_scale_rad: float, q_des_slice: slice) -> None:
        super().__init__()
        self.actor = actor_module
        self.delta_scale_rad = float(delta_scale_rad)
        self.q_des_start = int(q_des_slice.start)
        self.q_des_stop = int(q_des_slice.stop)
        q_low = torch.tensor(
            [-1.5708, -1.5708, -1.5708, -1.5708, -1.5708, GRIPPER_RAD_MIN],
            dtype=torch.float32,
        )
        q_high = torch.tensor(
            [1.5708, 1.5708, 1.5708, 1.5708, 3.1416, GRIPPER_RAD_MAX],
            dtype=torch.float32,
        )
        self.register_buffer("q_low", q_low)
        self.register_buffer("q_high", q_high)
        self.register_buffer("q_mid", 0.5 * (q_low + q_high))
        self.register_buffer("q_half", 0.5 * (q_high - q_low))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw_action = torch.clamp(self.actor(obs), -1.0, 1.0)
        q_des_norm = obs[:, self.q_des_start : self.q_des_stop]
        q_des_rad = self.q_mid + q_des_norm * self.q_half
        return torch.clamp(q_des_rad + self.delta_scale_rad * raw_action, self.q_low, self.q_high)


def _export_abs_servo_onnx(
    runner: MjlabOnPolicyRunner,
    raw_env: ManagerBasedRlEnv,
    out_path: Path,
) -> None:
    """Export self-contained ONNX policy mapping actor obs (96,) -> absolute servo rad (6,)."""
    actor_onnx = runner.alg.get_policy().as_onnx().to("cpu").eval()
    act_term = cast(DofbotAbsoluteServoAction, raw_env.action_manager.get_term("servo_pos"))
    obs_dim = int(raw_env.observation_manager.group_obs_dim["actor"][0])
    # In actor obs layout: servo_pos_norm(24) + servo_vel_fd(6) + servo_pos_err(6)
    # + servo_pos_des_norm(4x6=24, newest at [54:60])
    wrapper = _AbsoluteServoOnnxWrapper(
        actor_module=actor_onnx,
        delta_scale_rad=act_term.cfg.delta_scale_rad,
        q_des_slice=slice(54, 60),
    ).eval()
    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy_obs,),
        str(out_path),
        export_params=True,
        input_names=["obs"],
        output_names=["servo_target_rad"],
        opset_version=18,
        dynamo=False,
    )


@dataclass
class DofbotTrainConfig:
    env: ManagerBasedRlEnvCfg
    agent: RslRlOnPolicyRunnerCfg
    task_id: str = TASK_ID_TRAIN
    device: str = "cuda:0"
    export_onnx: bool = True

    @staticmethod
    def default() -> DofbotTrainConfig:
        return DofbotTrainConfig(
            env=load_env_cfg(TASK_ID_TRAIN, play=False),
            agent=load_rl_cfg(TASK_ID_TRAIN),
        )


def main() -> None:
    cfg = tyro.cli(
        DofbotTrainConfig,
        default=DofbotTrainConfig.default(),
        config=mjlab.TYRO_FLAGS,
    )

    os.environ.setdefault("MUJOCO_GL", "egl")
    configure_torch_backends()

    device = cfg.device if torch.cuda.is_available() else "cpu"
    cfg.env.seed = cfg.agent.seed

    log_root = (RL_ROOT / "logs" / "rsl_rl" / cfg.agent.experiment_name).resolve()
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir_name = f"{ts}_{cfg.agent.run_name}" if cfg.agent.run_name else ts
    log_dir = log_root / run_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print(f" DOFBOT mjlab + rsl_rl PPO | Task: {cfg.task_id}")
    print(
        f" GPU Envs        : {cfg.env.scene.num_envs:,} x {cfg.agent.num_steps_per_env} steps = "
        f"{cfg.env.scene.num_envs * cfg.agent.num_steps_per_env:,} steps/iter"
    )
    print(f" Max Iterations  : {cfg.agent.max_iterations:,} | Logger: {cfg.agent.logger} | Device: {device}")
    print(f" Log dir         : {log_dir}")
    print("============================================================")

    raw_env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=cfg.agent.clip_actions)

    agent_dict = asdict(cfg.agent)
    env_dict = asdict(cfg.env)
    dump_yaml(log_dir / "params" / "env.yaml", env_dict)
    dump_yaml(log_dir / "params" / "agent.yaml", agent_dict)

    runner_cls = load_runner_cls(cfg.task_id) or MjlabOnPolicyRunner
    runner = runner_cls(vec_env, agent_dict, str(log_dir), device=device)

    if cfg.agent.resume:
        resume_path = get_checkpoint_path(log_root, cfg.agent.load_run, cfg.agent.load_checkpoint)
        print(f"[Resume] Loading rsl_rl checkpoint from: {resume_path}")
        runner.load(str(resume_path))

    try:
        runner.learn(
            num_learning_iterations=cfg.agent.max_iterations,
            init_at_random_ep_len=True,
        )
    finally:
        if cfg.export_onnx:
            try:
                runner.export_policy_to_onnx(str(log_dir), filename="policy.onnx")
                print(f"[Export] Saved ONNX actor   -> {log_dir / 'policy.onnx'}")
            except Exception as exc:
                print(f"[Warn] policy.onnx export skipped: {exc}")
            try:
                abs_path = log_dir / "policy_abs_rad.onnx"
                _export_abs_servo_onnx(runner, raw_env, abs_path)
                print(f"[Export] Saved ONNX abs-rad -> {abs_path}")
            except Exception as exc:
                print(f"[Warn] policy_abs_rad.onnx export skipped: {exc}")
        vec_env.close()
        print(f"[Hint] TensorBoard -> uv run tensorboard --logdir {log_root}")


if __name__ == "__main__":
    main()
