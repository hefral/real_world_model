"""GPU-native SuperMimic Runner for mjlab (MuJoCo Warp).

Faithfully implements the online training loop from HybridRobotics/supermimic
(src/supermimic/runners/supermimic_runner.py, Apache-2.0):
  1. Collect transitions in parallel on GPU via ``mjlab.envs.ManagerBasedRlEnv``
     using deterministic actor + Gaussian exploration noise (std=0.1).
  2. Maintain per-env privileged ``sim_ctx`` (DR params), exact actuator delay queues,
     and paired ``(traj_idx, frame_idx)`` + observation histories in a GPU circular
     ``TrajectoryReplayBuffer``.
  3. Schedule World Model and Policy+Critic BPTT updates via SuperMimic's ``Ratio``
     replay-ratio scheduler.
  4. Periodically evaluate on the exact same 23 unseen validation trajectories (80 ms delay)
     as ``Dofbot-Track-v0`` (PPO) for apples-to-apples comparison, and export ONNX models.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.os import dump_yaml

from dofbot_rl.dataset_loader import GRIPPER_RAD_MAX, GRIPPER_RAD_MIN
from dofbot_rl.mjlab_task.actions import DofbotAbsoluteServoAction
from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommand, quat_error_axis_angle
from dofbot_rl.mjlab_task.env_cfg import make_dofbot_track_env_cfg
from dofbot_rl.world_model.dynamics import ArmGenCoordRepresentation, SuperMimicDynamics
from dofbot_rl.world_model.kinematics import DofbotDiffFK
from dofbot_rl.world_model.policy_learner import (
    ActorCriticPolicyLearner,
    BpttPolicyLearner,
    BpttPolicyLearnerCfg,
    WorldModelActor,
    WorldModelCritic,
)
from dofbot_rl.world_model.replay_buffer import FieldSpec, TrajectoryReplayBuffer
from dofbot_rl.world_model.wm_env import DofbotMjlabWorldModelEnv, compute_delayed_command
from dofbot_rl.world_model.wm_learner import (
    Ratio,
    WorldModelLearner,
    WorldModelLearnerCfg,
)


@dataclass
class SuperMimicRunnerCfg:
    """Configuration for the standalone GPU SuperMimic World Model + BPTT runner."""

    seed: int = 42
    experiment_name: str = "dofbot_supermimic"
    run_name: str = "supermimic_6dof_gpu"

    # GPU Collection & Replay Buffer
    buffer_size: int = 512            # Per-env circular depth (1024 envs * 512 = 524,288 transitions)
    warmup_steps: int = 16            # Initial random-exploration steps per env before updates
    explore_noise_std: float = 0.10   # Initial SuperMimic Gaussian collection noise
    explore_noise_min: float = 0.025  # Final cosine-annealed exploration noise for high precision
    replay_ratio: float = 16.0        # SuperMimic Ratio: WM/policy frames per real env transition
    wm_pretrain_rounds: int = 8       # Brief WM-only warmup rounds right after initial buffer fill
    max_delay_ctrl_steps: int = 6     # Covers up to 120 ms delay at 50 Hz (60 physics steps)

    # World Model
    wm_hidden_dims: tuple[int, ...] = (512, 512, 512)
    wm_use_bf16: bool = False         # Full FP32/TF32 mantissa precision for sub-degree tracking
    lr_min_ratio: float = 0.08        # Cosine LR decay floor (lr * lr_min_ratio) for WM & Policy
    wm: WorldModelLearnerCfg = field(
        default_factory=lambda: WorldModelLearnerCfg(
            lr=3e-4,
            num_batches=8,
            batch_size=2048,
            horizon=8,
            use_muon=True,
            max_grad_norm=1.0,
            nominal_error_joint_pos=0.05,
            nominal_error_gripper_pos=0.05,
            nominal_error_joint_vel=1.50,
            nominal_error_ee_pos=0.005,
            nominal_error_ee_ori=0.05,
        )
    )

    # Policy + Critic (BPTT inside frozen World Model)
    actor_hidden_dims: tuple[int, ...] = (256, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 256)
    policy: BpttPolicyLearnerCfg = field(
        default_factory=lambda: BpttPolicyLearnerCfg(
            lr=3e-4,
            num_batches=2,
            batch_size=2048,
            horizon=32,
            gamma=0.99,
            lam=0.95,
            survival_masking=False,
            beta2=0.95,
            max_grad_norm=1.0,
            grad_clip_value=0.1,
            use_muon=True,
            use_critic=True,
            critic_epochs=5,
            critic_minibatches=4,
        )
    )

    # Training schedule & evaluation
    max_iterations: int = 2000        # Number of outer env-step iterations (or update iterations)
    steps_per_iter: int = 8           # GPU env steps per outer iteration (1024 * 8 = 8,192 transitions)
    log_interval: int = 10
    eval_interval: int = 50
    save_interval: int = 100
    eval_delay_ms: float = 80.0
    export_onnx: bool = True


class _SuperMimicAbsServoOnnxWrapper(nn.Module):
    """Wraps trained WorldModelActor to directly output 6-DOF absolute servo angles (rad)."""

    def __init__(self, actor: WorldModelActor, delta_scale_rad: float, q_des_slice: slice) -> None:
        super().__init__()
        self.actor = actor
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


def extract_sim_ctx(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Extract per-env privileged physical DR parameters ``(num_envs, 32)`` on GPU.

    Captures all randomized startup physics parameters from ``Dofbot-Track-v0``:
      - actuator kp (6)
      - actuator kv (6)
      - arm effort limits (5)
      - arm joint damping (5)
      - arm joint frictionloss (5)
      - link1..link5 body mass (5)
    """
    sim_model = env.sim.model
    robot = env.scene["robot"]
    cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term("trajectory"))

    arm_dof_ids = robot.indexing.joint_v_adr[cmd.arm_joint_ids]
    link_ids, _ = robot.find_bodies(("link1", "link2", "link3", "link4", "link5"), preserve_order=True)
    link_body_ids = robot.indexing.body_ids[torch.tensor(link_ids, dtype=torch.long, device=env.device)]

    def _expand(t: torch.Tensor) -> torch.Tensor:
        if t.shape[0] == 1 and env.num_envs > 1:
            return t.expand(env.num_envs, *t.shape[1:])
        return t

    kp = _expand(sim_model.actuator_gainprm[:, :6, 0])
    kv = _expand(sim_model.actuator_biasprm[:, :6, 2])
    effort = _expand(sim_model.actuator_forcerange[:, :5, 1])
    damping = _expand(sim_model.dof_damping[:, arm_dof_ids])
    friction = _expand(sim_model.dof_frictionloss[:, arm_dof_ids])
    masses = _expand(sim_model.body_mass[:, link_body_ids])

    return torch.cat([kp, kv, effort, damping, friction, masses], dim=-1).to(
        device=env.device, dtype=torch.float32
    )


def _get_encoder_bias(env: ManagerBasedRlEnv, cmd: DofbotTrajectoryCommand) -> torch.Tensor:
    robot = env.scene["robot"]
    if robot.data.encoder_bias is not None:
        return robot.data.encoder_bias[:, cmd.arm_joint_ids].to(device=env.device, dtype=torch.float32)
    return torch.zeros((env.num_envs, 5), device=env.device, dtype=torch.float32)


def _get_actuator_lags(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return independent ``[arm_lag, grip_lag]`` of shape ``(num_envs, 2)`` in physics substeps."""
    robot = env.scene["robot"]
    lags: list[torch.Tensor] = []
    for act in robot.actuators[:2]:
        db = getattr(act, "_delay_buffer", None)
        if db is not None and hasattr(db, "current_lags"):
            lags.append(db.current_lags.to(device=env.device, dtype=torch.long))
        else:
            lags.append(torch.zeros(env.num_envs, device=env.device, dtype=torch.long))
    if len(lags) == 0:
        return torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.long)
    if len(lags) == 1:
        lags.append(lags[0].clone())
    return torch.stack(lags[:2], dim=-1)


def _get_vel_fd_prev_q(env: ManagerBasedRlEnv, q_curr: torch.Tensor) -> torch.Tensor:
    """Read the exact ``_prev_q`` buffer from ``servo_vel_fd`` obs term when available."""
    try:
        term_cfgs = env.observation_manager._group_obs_term_cfgs["actor"]
        for tcfg in term_cfgs:
            fn = tcfg.func
            if hasattr(fn, "_prev_q") and hasattr(fn, "_initialized"):
                init = fn._initialized.unsqueeze(-1)
                return torch.where(init, fn._prev_q, q_curr).detach()
    except Exception:
        pass
    return q_curr.detach()


def export_supermimic_onnx(
    actor: WorldModelActor,
    delta_scale_rad: float,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Export both raw ``policy.onnx`` and deployment-ready ``policy_abs_rad.onnx``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    actor_cpu = WorldModelActor(
        obs_dim=actor.obs_dim,
        action_dim=actor.action_dim,
        hidden_dims=tuple(
            m.out_features for m in actor.net if isinstance(m, nn.Linear)
        )[:-1],
    ).to("cpu")
    actor_cpu.load_state_dict({k: v.detach().cpu() for k, v in actor.state_dict().items()})
    actor_cpu.eval()

    dummy_obs = torch.zeros((1, actor.obs_dim), dtype=torch.float32)

    raw_path = out_dir / "policy.onnx"
    torch.onnx.export(
        actor_cpu,
        (dummy_obs,),
        str(raw_path),
        export_params=True,
        input_names=["obs"],
        output_names=["action"],
        opset_version=18,
        dynamo=False,
    )

    abs_wrapper = _SuperMimicAbsServoOnnxWrapper(
        actor=actor_cpu,
        delta_scale_rad=delta_scale_rad,
        q_des_slice=slice(54, 60),
    ).eval()
    abs_path = out_dir / "policy_abs_rad.onnx"
    torch.onnx.export(
        abs_wrapper,
        (dummy_obs,),
        str(abs_path),
        export_params=True,
        input_names=["obs"],
        output_names=["servo_target_rad"],
        opset_version=18,
        dynamo=False,
    )
    return raw_path, abs_path


class SuperMimicRunner:
    """Standalone GPU SuperMimic runner built directly on ``mjlab.envs.ManagerBasedRlEnv``."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        cfg: SuperMimicRunnerCfg,
        log_dir: Path | str | None = None,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_envs = env.num_envs
        self.decimation = int(env.cfg.decimation)
        self.step_dt = float(env.step_dt)

        self.cmd = cast(DofbotTrajectoryCommand, env.command_manager.get_term("trajectory"))
        self.act_term = cast(DofbotAbsoluteServoAction, env.action_manager.get_term("servo_pos"))
        self.robot = env.scene["robot"]

        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.writer: SummaryWriter | None = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            dump_yaml(self.log_dir / "params" / "supermimic.yaml", asdict(cfg))
            self.writer = SummaryWriter(log_dir=str(self.log_dir / "tb"))

        # Differentiable FK directly from mjlab's compiled MjModel (root -> ee_site)
        self.diff_fk = DofbotDiffFK.from_mjmodel(
            env.sim.mj_model,
            ee_site_name="ee_site",
        ).to(self.device)

        # Static per-env DR context on GPU (num_envs, 32)
        self.sim_ctx_envs = extract_sim_ctx(env)
        self.sim_ctx_dim = int(self.sim_ctx_envs.shape[-1])
        self.encoder_bias_envs = _get_encoder_bias(env, self.cmd)

        # 6-DOF SuperMimic World Model (5 arm joints + S6 gripper in unified servo radians)
        self.rep = ArmGenCoordRepresentation(
            num_joints=6,
            dt=self.step_dt,
            decimation=self.decimation,
        ).to(self.device)
        self.dynamics = SuperMimicDynamics(
            representation=self.rep,
            num_actions=6,
            hidden_dims=cfg.wm_hidden_dims,
            sim_ctx_dim=self.sim_ctx_dim,
            use_bf16=cfg.wm_use_bf16,
        ).to(self.device)

        self.wm_learner = WorldModelLearner(
            dynamics=self.dynamics,
            diff_fk=self.diff_fk,
            cfg=cfg.wm,
        )

        # Differentiable GPU World Model Environment (exact 96-dim asymmetric mirror of mjlab)
        soft_arm_limits = self.robot.data.soft_joint_pos_limits[0, self.cmd.arm_joint_ids].detach()
        self.wm_env = DofbotMjlabWorldModelEnv(
            dynamics=self.dynamics,
            diff_fk=self.diff_fk,
            library=self.cmd.library,
            soft_arm_limits=soft_arm_limits,
            delta_scale_rad=self.act_term.cfg.delta_scale_rad,
            decimation=self.decimation,
            max_delay_ctrl_steps=cfg.max_delay_ctrl_steps,
            enable_obs_corruption=True,
            device=self.device,
        )

        # Asymmetric Actor (96-dim causal/noisy) & Critic (96-dim clean/privileged)
        self.actor = WorldModelActor(
            obs_dim=self.wm_env.actor_obs_dim,
            action_dim=6,
            hidden_dims=cfg.actor_hidden_dims,
        ).to(self.device)
        self.critic: WorldModelCritic | None = None
        if cfg.policy.use_critic:
            self.critic = WorldModelCritic(
                obs_dim=self.wm_env.critic_obs_dim,
                hidden_dims=cfg.critic_hidden_dims,
            ).to(self.device)
            self.policy_learner: BpttPolicyLearner = ActorCriticPolicyLearner(
                self.actor, self.critic, self.wm_env, cfg.policy
            )
        else:
            self.policy_learner = BpttPolicyLearner(self.actor, self.wm_env, cfg.policy)

        # GPU-resident Episode-Aware Circular Replay Buffer
        self.queue_len = cfg.max_delay_ctrl_steps + 1
        schema = {
            "state": FieldSpec(12, torch.float32),
            "ctrl_cmd": FieldSpec(6, torch.float32),
            "sim_ctx": FieldSpec(self.sim_ctx_dim, torch.float32),
            "traj_idx": FieldSpec(0, torch.int32),
            "frame_idx": FieldSpec(0, torch.int32),
            "ep_step": FieldSpec(0, torch.int32),
            "lag_steps": FieldSpec(2, torch.int32),
            "encoder_bias": FieldSpec(5, torch.float32),
            "cmd_queue": FieldSpec((self.queue_len, 6), torch.float32),
            "q_actor_hist": FieldSpec((4, 6), torch.float32),
            "q_critic_hist": FieldSpec((4, 6), torch.float32),
            "q_des_hist": FieldSpec((4, 6), torch.float32),
            "act_hist": FieldSpec((4, 6), torch.float32),
            "prev_q_obs": FieldSpec(6, torch.float32),
            "terminated": FieldSpec(0, torch.bool),
            "truncated": FieldSpec(0, torch.bool),
        }
        self.buffer = TrajectoryReplayBuffer(
            schema=schema,
            buffer_size=cfg.buffer_size,
            num_envs=self.num_envs,
            device=self.device,
        )

        # SuperMimic Ratio schedulers (automatic scaling with num_envs / batch_size / horizon)
        wm_frames_per_round = cfg.wm.num_batches * cfg.wm.batch_size * cfg.wm.horizon
        pol_frames_per_round = cfg.policy.num_batches * cfg.policy.batch_size * cfg.policy.horizon
        self.wm_ratio = Ratio(
            ratio=self.num_envs / max(1, wm_frames_per_round) * cfg.replay_ratio,
            pretrain_steps=cfg.wm_pretrain_rounds,
        )
        self.policy_ratio = Ratio(
            ratio=self.num_envs / max(1, pol_frames_per_round) * cfg.replay_ratio,
            pretrain_steps=1,
        )

        # Per-env live GPU state for synchronized command delay queue tracking
        self._obs: dict[str, torch.Tensor] = {}
        self._cmd_queue = torch.zeros((self.num_envs, self.queue_len, 6), device=self.device)
        self._rand_act = torch.zeros((self.num_envs, 6), device=self.device)
        self._env_steps_collected = 0
        self._wm_updates = 0
        self._pol_updates = 0
        self._best_val_err_deg = float("inf")

    def _read_state6(self) -> torch.Tensor:
        q6 = self.cmd.read_robot_q6_rad(biased=False)
        qd6 = self.cmd.read_robot_qd6_rad()
        return torch.cat([q6, qd6], dim=-1)

    def _reset_cmd_queue(self, env_ids: torch.Tensor | None = None) -> None:
        q6 = self.cmd.read_robot_q6_rad(biased=False)
        bias6 = torch.cat(
            [self.encoder_bias_envs, torch.zeros((self.num_envs, 1), device=self.device)],
            dim=-1,
        )
        q_phys = q6 - bias6
        if env_ids is None:
            self._cmd_queue.copy_(q_phys.unsqueeze(1).expand(-1, self.queue_len, -1))
        elif env_ids.numel() > 0:
            self._cmd_queue[env_ids] = q_phys[env_ids].unsqueeze(1).expand(-1, self.queue_len, -1)

    @torch.no_grad()
    def collect(
        self,
        num_steps: int,
        random_policy: bool = False,
        noise_std: float = 0.10,
    ) -> dict[str, float]:
        """Collect ``num_steps`` GPU-parallel transitions into ``self.buffer``."""
        self.actor.eval()
        all_states: list[torch.Tensor] = []
        all_cmds: list[torch.Tensor] = []
        all_actor_obs: list[torch.Tensor] = []
        all_critic_obs: list[torch.Tensor] = []
        rew_acc: list[float] = []
        jerr_acc: list[float] = []
        ee_acc: list[float] = []

        bias6 = torch.cat(
            [self.encoder_bias_envs, torch.zeros((self.num_envs, 1), device=self.device)],
            dim=-1,
        )

        for _ in range(num_steps):
            # Snapshot exact PRE-STEP state, paired trajectory/frame, histories, and cmd queue
            pre_state = self._read_state6()
            pre_traj_idx = self.cmd.traj_idx.clone()
            pre_frame_idx = self.cmd.frame_idx.clone()
            pre_ep_step = self.env.episode_length_buf.clone()
            pre_actor_obs = self._obs["actor"]
            pre_critic_obs = self._obs["critic"]
            pre_q_actor_hist = pre_actor_obs[:, 0:24].reshape(self.num_envs, 4, 6).clone()
            pre_q_critic_hist = pre_critic_obs[:, 0:24].reshape(self.num_envs, 4, 6).clone()
            pre_q_des_hist = pre_actor_obs[:, 36:60].reshape(self.num_envs, 4, 6).clone()
            pre_act_hist = pre_actor_obs[:, 72:96].reshape(self.num_envs, 4, 6).clone()
            pre_prev_q_obs = _get_vel_fd_prev_q(self.env, pre_state[:, :6]).clone()
            pre_cmd_queue = self._cmd_queue.clone()

            # Compute action
            if random_policy:
                self._rand_act.mul_(0.75).add_(
                    0.65 * (2.0 * torch.rand_like(self._rand_act) - 1.0)
                )
                actions = torch.clamp(self._rand_act, -1.0, 1.0)
            else:
                actions = self.actor(pre_actor_obs)
                if noise_std > 0.0:
                    actions = actions + torch.randn_like(actions) * noise_std
                actions = torch.clamp(actions, -1.0, 1.0)

            # Predict exact physical servo target that DofbotAbsoluteServoAction applies
            q_des_pre = self.cmd.q_des_rad
            q_cmd_servo = torch.clamp(
                q_des_pre + self.act_term.cfg.delta_scale_rad * actions,
                self.cmd.q_low,
                self.cmd.q_high,
            )
            q_cmd_phys = q_cmd_servo - bias6

            # Step GPU MuJoCo Warp environment
            next_obs, rew, terminated, truncated, _ = self.env.step(actions)
            self._obs = next_obs

            # Read lag (for non-reset envs, exact episode lag; for ep_step==0 u_eff uses k_ago=0)
            post_lags = _get_actuator_lags(self.env)

            # Push this step's physical command into queue & compute exact delayed command u_eff
            pushed_queue = torch.cat([q_cmd_phys.unsqueeze(1), pre_cmd_queue[:, :-1]], dim=1)
            u_eff = compute_delayed_command(
                pushed_queue, post_lags, pre_ep_step, decimation=self.decimation
            )

            # Update live cmd_queue (resetting freshly reset environments to their new initial pose)
            self._cmd_queue.copy_(pushed_queue)
            done = terminated | truncated
            reset_ids = done.nonzero(as_tuple=False).squeeze(-1)
            if reset_ids.numel() > 0:
                self._reset_cmd_queue(reset_ids)
                self._rand_act[reset_ids] = 0.0

            # Insert exact pre-step-aligned transition into GPU circular buffer
            self.buffer.insert(
                {
                    "state": pre_state,
                    "ctrl_cmd": u_eff,
                    "sim_ctx": self.sim_ctx_envs,
                    "traj_idx": pre_traj_idx.to(torch.int32),
                    "frame_idx": pre_frame_idx.to(torch.int32),
                    "ep_step": pre_ep_step.to(torch.int32),
                    "lag_steps": post_lags.to(torch.int32),
                    "encoder_bias": self.encoder_bias_envs,
                    "cmd_queue": pre_cmd_queue,
                    "q_actor_hist": pre_q_actor_hist,
                    "q_critic_hist": pre_q_critic_hist,
                    "q_des_hist": pre_q_des_hist,
                    "act_hist": pre_act_hist,
                    "prev_q_obs": pre_prev_q_obs,
                    "terminated": terminated.bool(),
                    "truncated": truncated.bool(),
                }
            )
            self._env_steps_collected += 1

            all_states.append(pre_state)
            all_cmds.append(u_eff)
            all_actor_obs.append(pre_actor_obs)
            all_critic_obs.append(pre_critic_obs)
            rew_acc.append(float(rew.mean().item()))
            jerr_acc.append(float(self.cmd.metrics["joint_err_deg"].mean().item()))
            ee_acc.append(float(self.cmd.metrics["ee_err_mm"].mean().item()))

        # Update EmpiricalNormalization stats from freshly collected real GPU transitions
        cat_states = torch.cat(all_states, dim=0)
        cat_cmds = torch.cat(all_cmds, dim=0)
        cat_ctx = self.sim_ctx_envs.unsqueeze(0).expand(num_steps, -1, -1).reshape(-1, self.sim_ctx_dim)
        self.wm_learner.update_normalization(cat_states, cat_cmds, cat_ctx)
        self.actor.update_normalization(torch.cat(all_actor_obs, dim=0))
        if self.critic is not None:
            self.critic.update_normalization(torch.cat(all_critic_obs, dim=0))

        return {
            "collect_step_rew": float(np.mean(rew_acc)),
            "collect_joint_err_deg": float(np.mean(jerr_acc)),
            "collect_ee_err_mm": float(np.mean(ee_acc)),
        }

    @torch.no_grad()
    def evaluate_val(
        self,
        val_env: ManagerBasedRlEnv,
    ) -> dict[str, float]:
        """Evaluate current policy on the 23 unseen validation trajectories (exact PPO benchmark)."""
        self.actor.eval()
        obs, _ = val_env.reset()
        cmd = cast(DofbotTrajectoryCommand, val_env.command_manager.get_term("trajectory"))
        n_steps = cmd.traj_len - 1

        ep_rew = torch.zeros(val_env.num_envs, device=self.device)
        arm_errs, grip_errs, ee_errs, ori_errs, in1s, in2ds, cols = [], [], [], [], [], [], []

        for _ in range(n_steps):
            actions = self.actor(obs["actor"])
            obs, rew, _, _, _ = val_env.step(actions)
            ep_rew += rew

            arm_errs.append(float(cmd.metrics["joint_err_deg"].mean().item()))
            grip_errs.append(float(cmd.metrics["gripper_err_deg"].mean().item()))
            ee_errs.append(float(cmd.metrics["ee_err_mm"].mean().item()))
            ori_errs.append(float(cmd.metrics["ori_err_deg"].mean().item()))
            in1s.append(float(cmd.metrics["in_1cm"].mean().item()) * 100.0)
            in2ds.append(float(cmd.metrics["in_2deg"].mean().item()) * 100.0)
            col_s = val_env.scene["arm_collision"]
            cols.append(float((col_s.data.found.sum(dim=-1) > 0).float().mean().item()))

        return {
            "arm_joint_err_deg": float(np.mean(arm_errs)),
            "gripper_err_deg": float(np.mean(grip_errs)),
            "ee_err_mm": float(np.mean(ee_errs)),
            "ori_err_deg": float(np.mean(ori_errs)),
            "in_1cm_pct": float(np.mean(in1s)),
            "in_2deg_pct": float(np.mean(in2ds)),
            "collision_rate": float(np.mean(cols)),
            "ep_reward": float(ep_rew.mean().item()),
        }

    @torch.no_grad()
    def evaluate_val_wm_open_loop(
        self,
        val_env: ManagerBasedRlEnv,
        horizons: tuple[int, ...] = (1, 4, 8, 16),
    ) -> dict[str, float]:
        """Measure open-loop World Model prediction error on the 23 unseen validation trajectories."""
        self.dynamics.eval()
        self.actor.eval()
        obs, _ = val_env.reset()
        cmd = cast(DofbotTrajectoryCommand, val_env.command_manager.get_term("trajectory"))
        act_term = cast(DofbotAbsoluteServoAction, val_env.action_manager.get_term("servo_pos"))
        sim_ctx = extract_sim_ctx(val_env) if self.dynamics.sim_ctx_dim > 0 else None
        enc_bias = _get_encoder_bias(val_env, cmd)
        bias6 = torch.cat([enc_bias, torch.zeros((val_env.num_envs, 1), device=self.device)], dim=-1)

        q0 = cmd.read_robot_q6_rad(biased=False)
        cmd_queue = (q0 - bias6).unsqueeze(1).expand(-1, self.queue_len, -1).clone()

        # Advance 15 steps so delay buffers are populated and robot is in active motion
        for _ in range(15):
            actions = self.actor(obs["actor"])
            q_cmd_phys = torch.clamp(
                cmd.q_des_rad + act_term.cfg.delta_scale_rad * torch.clamp(actions, -1.0, 1.0),
                cmd.q_low,
                cmd.q_high,
            ) - bias6
            obs, _, _, _, _ = val_env.step(actions)
            cmd_queue = torch.cat([q_cmd_phys.unsqueeze(1), cmd_queue[:, :-1]], dim=1)

        max_h = max(horizons)
        init_state = torch.cat([cmd.read_robot_q6_rad(biased=False), cmd.read_robot_qd6_rad()], dim=-1)
        u_eff_list: list[torch.Tensor] = []
        gt_states: list[torch.Tensor] = []

        for _ in range(max_h):
            pre_ep = val_env.episode_length_buf.clone()
            actions = self.actor(obs["actor"])
            q_cmd_phys = torch.clamp(
                cmd.q_des_rad + act_term.cfg.delta_scale_rad * torch.clamp(actions, -1.0, 1.0),
                cmd.q_low,
                cmd.q_high,
            ) - bias6
            obs, _, _, _, _ = val_env.step(actions)
            lags = _get_actuator_lags(val_env)
            cmd_queue = torch.cat([q_cmd_phys.unsqueeze(1), cmd_queue[:, :-1]], dim=1)
            u_eff = compute_delayed_command(cmd_queue, lags, pre_ep, decimation=self.decimation)
            u_eff_list.append(u_eff)
            gt_states.append(
                torch.cat([cmd.read_robot_q6_rad(biased=False), cmd.read_robot_qd6_rad()], dim=-1)
            )

        pred_seq = self.dynamics.rollout(init_state, torch.stack(u_eff_list, dim=1), sim_ctx)
        gt_seq = torch.stack(gt_states, dim=1)
        pred_q, _ = self.dynamics.representation.split_state(pred_seq)
        gt_q, _ = self.dynamics.representation.split_state(gt_seq)
        pred_ee, _, pred_quat = self.diff_fk.forward_pose(pred_q[..., :5])
        gt_ee, _, gt_quat = self.diff_fk.forward_pose(gt_q[..., :5])
        _, ori_rad = quat_error_axis_angle(pred_quat, gt_quat)

        metrics: dict[str, float] = {}
        for h in horizons:
            q_err = torch.rad2deg((pred_q[:, h - 1] - gt_q[:, h - 1]).abs())
            ee_err = torch.linalg.norm(pred_ee[:, h - 1] - gt_ee[:, h - 1], dim=-1) * 1000.0
            ori_deg = torch.rad2deg(ori_rad[:, h - 1])
            metrics[f"step{h}_q_mae_deg"] = float(q_err.mean().item())
            metrics[f"step{h}_arm_mae_deg"] = float(q_err[:, :5].mean().item())
            metrics[f"step{h}_s6_mae_deg"] = float(q_err[:, 5].mean().item())
            metrics[f"step{h}_ee_mm"] = float(ee_err.mean().item())
            metrics[f"step{h}_ori_deg"] = float(ori_deg.mean().item())
        return metrics

    def save(self, out_dir: Path | None = None, is_best: bool = False, iteration: int = 0) -> None:
        target = out_dir or self.log_dir
        if target is None:
            return
        target.mkdir(parents=True, exist_ok=True)
        torch.save(self.dynamics.state_dict(), target / "world_model.pt")
        torch.save(self.actor.state_dict(), target / "actor.pt")
        if self.critic is not None:
            torch.save(self.critic.state_dict(), target / "critic.pt")
        if is_best:
            torch.save(self.actor.state_dict(), target / "best_actor.pt")
        payload: dict[str, Any] = {
            "iteration": iteration,
            "env_steps_collected": self._env_steps_collected,
            "wm_updates": self._wm_updates,
            "pol_updates": self._pol_updates,
            "best_val_err_deg": self._best_val_err_deg,
            "dynamics": self.dynamics.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict() if self.critic is not None else None,
            "cfg": asdict(self.cfg),
        }
        torch.save(payload, target / "checkpoint.pt")

    def load(self, ckpt_path: Path | str, map_location: str | torch.device | None = None) -> dict[str, Any]:
        loc = map_location or self.device
        payload = torch.load(Path(ckpt_path), map_location=loc, weights_only=False)
        if "dynamics" in payload:
            self.dynamics.load_state_dict(payload["dynamics"])
        if "actor" in payload:
            self.actor.load_state_dict(payload["actor"])
        if "critic" in payload and payload["critic"] is not None and self.critic is not None:
            self.critic.load_state_dict(payload["critic"])
        self._best_val_err_deg = float(payload.get("best_val_err_deg", float("inf")))
        return payload

    def learn(
        self,
        num_learning_iterations: int | None = None,
        val_env: ManagerBasedRlEnv | None = None,
    ) -> dict[str, float]:
        """Run the full GPU SuperMimic online training loop."""
        cfg = self.cfg
        max_iters = int(num_learning_iterations if num_learning_iterations is not None else cfg.max_iterations)

        # Build dedicated 23-env GPU val environment if not provided (matching play_mjlab.py)
        owns_val_env = val_env is None
        if owns_val_env:
            val_cfg: ManagerBasedRlEnvCfg = make_dofbot_track_env_cfg(play=True, split="val", num_envs=23)
            lag_steps = max(0, int(round(cfg.eval_delay_ms / 2.0)))
            for act in val_cfg.scene.entities["robot"].articulation.actuators:
                act.delay_min_lag = lag_steps
                act.delay_max_lag = lag_steps
                act.delay_hold_prob = 1.0
            val_env = ManagerBasedRlEnv(cfg=val_cfg, device=str(self.device))

        # Initial GPU reset & warmup collection
        self._obs, _ = self.env.reset()
        self._reset_cmd_queue()

        warmup = max(int(cfg.warmup_steps), cfg.wm.horizon)
        print(
            f"[SuperMimic GPU] Warmup: {warmup} steps x {self.num_envs:,} envs "
            f"= {warmup * self.num_envs:,} transitions..."
        )
        self.collect(num_steps=warmup, random_policy=True, noise_std=0.0)

        # Trigger initial WM pretrain rounds via Ratio scheduler
        init_wm_rounds = self.wm_ratio(self._env_steps_collected)
        if init_wm_rounds > 0:
            print(f"[SuperMimic GPU] WM pretrain ({init_wm_rounds} rounds x {cfg.wm.num_batches} batches)...")
            for _ in range(init_wm_rounds):
                wm_batches = (
                    self.buffer.sample_windows(cfg.wm.horizon, cfg.wm.batch_size)
                    for _ in range(cfg.wm.num_batches)
                )
                self.wm_learner.update(wm_batches)
                self._wm_updates += 1
            val_win = self.buffer.sample_windows(cfg.wm.horizon, min(1024, self.buffer.total_samples))
            wm_m = self.wm_learner.evaluate_rollout(val_win)
            print(
                f"[SuperMimic GPU] WM pretrain done | step1->{cfg.wm.horizon - 1} "
                f"q_MAE: {wm_m['step1_q_mae_deg']:.3f}->{wm_m['last_q_mae_deg']:.3f} deg | "
                f"EE: {wm_m.get('step1_ee_mm', 0):.2f}->{wm_m.get('last_ee_mm', 0):.2f} mm"
            )
        # Prime policy Ratio baseline so first real iteration begins scheduled updates
        self.policy_ratio(self._env_steps_collected)

        last_val: dict[str, float] = {}
        last_wm_logs: dict[str, float] = {}
        last_pol_logs: dict[str, float] = {}
        t_start = time.perf_counter()

        try:
            for it in range(1, max_iters + 1):
                # Cosine annealing schedule for LR (WM + Policy) and exploration noise
                progress = float(it - 1) / max(1.0, float(max_iters - 1))
                cos_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                lr_scale = cfg.lr_min_ratio + (1.0 - cfg.lr_min_ratio) * cos_decay
                wm_lr_now = cfg.wm.lr * lr_scale
                pol_lr_now = cfg.policy.lr * lr_scale
                self.wm_learner.set_lr(wm_lr_now)
                self.policy_learner.set_lr(pol_lr_now)
                noise_now = cfg.explore_noise_min + (cfg.explore_noise_std - cfg.explore_noise_min) * cos_decay

                # 1. Collect GPU-parallel transitions (Actor + annealed Gaussian exploration noise)
                col_logs = self.collect(
                    num_steps=cfg.steps_per_iter,
                    random_policy=False,
                    noise_std=noise_now,
                )

                # 2. Scheduled World Model updates via SuperMimic Ratio
                wm_rounds = self.wm_ratio(self._env_steps_collected)
                for _ in range(wm_rounds):
                    wm_batches = (
                        self.buffer.sample_windows(cfg.wm.horizon, cfg.wm.batch_size)
                        for _ in range(cfg.wm.num_batches)
                    )
                    last_wm_logs = self.wm_learner.update(wm_batches)
                    self._wm_updates += 1

                # 3. Scheduled Policy (+ Critic) BPTT updates inside frozen World Model
                pol_rounds = self.policy_ratio(self._env_steps_collected)
                for _ in range(pol_rounds):
                    starts = (
                        self.buffer.sample_starts(cfg.policy.batch_size)
                        for _ in range(cfg.policy.num_batches)
                    )
                    last_pol_logs = self.policy_learner.update(starts)
                    self._pol_updates += 1

                # Logging
                if it % cfg.log_interval == 0 or it == 1 or it == max_iters:
                    val_win = self.buffer.sample_windows(cfg.wm.horizon, min(1024, self.buffer.total_samples))
                    wm_m = self.wm_learner.evaluate_rollout(val_win)
                    elapsed = time.perf_counter() - t_start
                    total_trans = self._env_steps_collected * self.num_envs

                    if self.writer is not None:
                        for k, v in col_logs.items():
                            self.writer.add_scalar(f"Collect/{k}", v, it)
                        self.writer.add_scalar("Collect/explore_noise_std", noise_now, it)
                        self.writer.add_scalar("LR/wm_lr", wm_lr_now, it)
                        self.writer.add_scalar("LR/policy_lr", pol_lr_now, it)
                        for k, v in last_wm_logs.items():
                            self.writer.add_scalar(f"WM/{k}", v, it)
                        for k, v in wm_m.items():
                            self.writer.add_scalar(f"WM_Rollout/{k}", v, it)
                        for k, v in last_pol_logs.items():
                            self.writer.add_scalar(f"Policy/{k}", v, it)
                        self.writer.add_scalar("Perf/total_transitions", total_trans, it)
                        self.writer.add_scalar("Perf/fps", total_trans / max(elapsed, 1e-6), it)
                        self.writer.add_scalar("Perf/wm_updates", self._wm_updates, it)
                        self.writer.add_scalar("Perf/pol_updates", self._pol_updates, it)

                    msg = (
                        f"Iter {it:4d}/{max_iters} ({elapsed:6.1f}s | {total_trans / 1e6:5.2f}M steps) | "
                        f"WM q={wm_m['step1_q_mae_deg']:.2f}->{wm_m['last_q_mae_deg']:.2f}deg "
                        f"EE={wm_m.get('step1_ee_mm', 0):.1f}->{wm_m.get('last_ee_mm', 0):.1f}mm"
                    )
                    if last_pol_logs:
                        msg += (
                            f" | ImgJ={last_pol_logs.get('imagined_joint_err_deg', 0):.2f}deg "
                            f"ImgEE={last_pol_logs.get('imagined_err_mm', 0):.1f}mm "
                            f"Grad={last_pol_logs.get('actor_grad_norm', 0):.2f}"
                        )
                    msg += f" | ColJ={col_logs['collect_joint_err_deg']:.2f}deg lr={pol_lr_now:.1e}"
                    print(msg)

                # Unseen 23-trajectory GPU validation eval + Unseen WM open-loop prediction eval
                if val_env is not None and (it % cfg.eval_interval == 0 or it == max_iters):
                    last_val = self.evaluate_val(val_env)
                    wm_val_m = self.evaluate_val_wm_open_loop(val_env, horizons=(1, 4, 8, 16))
                    if self.writer is not None:
                        for k, v in last_val.items():
                            self.writer.add_scalar(f"Val/{k}", v, it)
                        for k, v in wm_val_m.items():
                            self.writer.add_scalar(f"WM_Val_OpenLoop/{k}", v, it)
                    print(
                        f"  [GPU Val @ Iter {it:4d} | 23 unseen trajs, {cfg.eval_delay_ms:.0f}ms] "
                        f"ArmErr={last_val['arm_joint_err_deg']:.2f}deg (<2deg:{last_val['in_2deg_pct']:.1f}%) | "
                        f"Grip={last_val['gripper_err_deg']:.2f}deg | "
                        f"EE={last_val['ee_err_mm']:.1f}mm (<1cm:{last_val['in_1cm_pct']:.1f}%) | "
                        f"Ori={last_val['ori_err_deg']:.2f}deg | "
                        f"Col={last_val['collision_rate']:.4f} | Rew={last_val['ep_reward']:.2f}"
                    )
                    print(
                        f"  [WM Val OpenLoop @ Iter {it:4d}] "
                        f"q(1/4/8/16)={wm_val_m['step1_q_mae_deg']:.2f}/{wm_val_m['step4_q_mae_deg']:.2f}/"
                        f"{wm_val_m['step8_q_mae_deg']:.2f}/{wm_val_m['step16_q_mae_deg']:.2f}deg | "
                        f"EE(1/8/16)={wm_val_m['step1_ee_mm']:.1f}/{wm_val_m['step8_ee_mm']:.1f}/"
                        f"{wm_val_m['step16_ee_mm']:.1f}mm | S6(1/8)={wm_val_m['step1_s6_mae_deg']:.2f}/"
                        f"{wm_val_m['step8_s6_mae_deg']:.2f}deg"
                    )
                    val_score = (5.0 * last_val["arm_joint_err_deg"] + last_val["gripper_err_deg"]) / 6.0
                    is_best = val_score < self._best_val_err_deg
                    if is_best:
                        self._best_val_err_deg = val_score
                        self.save(is_best=True, iteration=it)

                if it % cfg.save_interval == 0:
                    self.save(is_best=False, iteration=it)

        finally:
            self.save(is_best=False, iteration=max_iters)
            if cfg.export_onnx and self.log_dir is not None:
                try:
                    raw_p, abs_p = export_supermimic_onnx(
                        self.actor, self.act_term.cfg.delta_scale_rad, self.log_dir
                    )
                    print(f"[Export] Saved ONNX actor   -> {raw_p}")
                    print(f"[Export] Saved ONNX abs-rad -> {abs_p}")
                except Exception as exc:
                    print(f"[Warn] ONNX export skipped: {exc}")
            if owns_val_env and val_env is not None:
                val_env.close()
            if self.writer is not None:
                self.writer.close()

        return last_val
