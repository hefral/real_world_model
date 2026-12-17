"""Standalone GPU SuperMimic Differentiable World Model & BPTT task/algorithm for DOFBOT.

Core components extracted and adapted from HybridRobotics/supermimic (Apache-2.0):
  - DofbotDiffFK              : Differentiable PyTorch FK (pos, vel, quat) from MuJoCo MjModel
  - TrajectoryReplayBuffer    : GPU episode-aware circular window replay buffer
  - ArmGenCoordRepresentation & SuperMimicDynamics : Semi-implicit acceleration-delta WM + sim_ctx
  - WorldModelLearner & Ratio : Autoregressive multi-step trainer (Bryson's Rule + Muon/Adam + Ratio)
  - DofbotMjlabWorldModelEnv  : GPU-vectorized differentiable 6-DOF mirror of mjlab Dofbot-Track-v0
  - BpttPolicyLearner & ActorCriticPolicyLearner : Analytic-gradient BPTT (+ Asymmetric GAE Critic)
  - SuperMimicRunner          : GPU mjlab runner for standalone task Dofbot-SuperMimic-v0
"""

from dofbot_rl.world_model.dynamics import (
    ArmGenCoordRepresentation,
    EmpiricalNormalization,
    SuperMimicDynamics,
    build_mlp,
)
from dofbot_rl.world_model.kinematics import DofbotDiffFK
from dofbot_rl.world_model.policy_learner import (
    ActorCriticPolicyLearner,
    BpttPolicyLearner,
    BpttPolicyLearnerCfg,
    WorldModelActor,
    WorldModelCritic,
    gae_returns,
)
from dofbot_rl.world_model.replay_buffer import FieldSpec, TrajectoryReplayBuffer
from dofbot_rl.world_model.runner import (
    SuperMimicRunner,
    SuperMimicRunnerCfg,
    export_supermimic_onnx,
    extract_sim_ctx,
)
from dofbot_rl.world_model.supermimic_task import (
    TASK_ID_SUPERMIMIC_TRAIN,
    TASK_ID_SUPERMIMIC_VAL,
    make_dofbot_supermimic_env_cfg,
    make_dofbot_supermimic_runner_cfg,
    register_supermimic_tasks,
)
from dofbot_rl.world_model.wm_env import (
    DofbotMjlabWorldModelEnv,
    TrajectoryBank,
    WorldModelTrackEnv,
    compute_delayed_command,
)
from dofbot_rl.world_model.wm_learner import (
    Ratio,
    WorldModelLearner,
    WorldModelLearnerCfg,
    build_supermimic_optimizers,
)

__all__ = [
    "ActorCriticPolicyLearner",
    "ArmGenCoordRepresentation",
    "BpttPolicyLearner",
    "BpttPolicyLearnerCfg",
    "DofbotDiffFK",
    "DofbotMjlabWorldModelEnv",
    "EmpiricalNormalization",
    "FieldSpec",
    "Ratio",
    "SuperMimicDynamics",
    "SuperMimicRunner",
    "SuperMimicRunnerCfg",
    "TASK_ID_SUPERMIMIC_TRAIN",
    "TASK_ID_SUPERMIMIC_VAL",
    "TrajectoryBank",
    "TrajectoryReplayBuffer",
    "WorldModelActor",
    "WorldModelCritic",
    "WorldModelLearner",
    "WorldModelLearnerCfg",
    "WorldModelTrackEnv",
    "build_mlp",
    "build_supermimic_optimizers",
    "compute_delayed_command",
    "export_supermimic_onnx",
    "extract_sim_ctx",
    "gae_returns",
    "make_dofbot_supermimic_env_cfg",
    "make_dofbot_supermimic_runner_cfg",
    "register_supermimic_tasks",
]
