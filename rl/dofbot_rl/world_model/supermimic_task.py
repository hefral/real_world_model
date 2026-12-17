"""Register standalone GPU SuperMimic tasks with mjlab's global task registry.

Provides an independent task pair (``Dofbot-SuperMimic-v0`` / ``Dofbot-SuperMimic-Val-v0``)
alongside PPO's ``Dofbot-Track-v0`` / ``Dofbot-Track-Val-v0`` using the exact same
6-DOF DOFBOT robot, 177/23 stratified dataset, causal 96-dim observations, 6-DOF
absolute servo actions, domain randomization, and evaluation protocol for a direct,
apples-to-apples GPU comparison between SuperMimic (World Model + BPTT) and PPO.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, register_mjlab_task

from dofbot_rl.mjlab_task.env_cfg import make_dofbot_track_env_cfg
from dofbot_rl.world_model.runner import SuperMimicRunner, SuperMimicRunnerCfg


TASK_ID_SUPERMIMIC_TRAIN = "Dofbot-SuperMimic-v0"
TASK_ID_SUPERMIMIC_VAL = "Dofbot-SuperMimic-Val-v0"


def make_dofbot_supermimic_env_cfg(
    play: bool = False,
    split: str = "train",
    num_envs: int = 1024,
) -> ManagerBasedRlEnvCfg:
    """Create the GPU ``ManagerBasedRlEnvCfg`` for the standalone SuperMimic task.

    Mirrors ``make_dofbot_track_env_cfg`` identically so PPO vs. SuperMimic comparisons
    share the exact same physics, robot, delay distribution, DR, rewards, and dataset split.
    """
    return make_dofbot_track_env_cfg(play=play, split=split, num_envs=num_envs)


def make_dofbot_supermimic_runner_cfg(
    max_iterations: int = 2000,
) -> SuperMimicRunnerCfg:
    """Create default GPU ``SuperMimicRunnerCfg`` for ``Dofbot-SuperMimic-v0``."""
    return SuperMimicRunnerCfg(max_iterations=max_iterations)


def register_supermimic_tasks() -> None:
    """Register standalone SuperMimic tasks idempotently into mjlab's task registry."""
    existing = set(list_tasks())
    if TASK_ID_SUPERMIMIC_TRAIN not in existing:
        register_mjlab_task(
            task_id=TASK_ID_SUPERMIMIC_TRAIN,
            env_cfg=make_dofbot_supermimic_env_cfg(play=False, split="train", num_envs=1024),
            play_env_cfg=make_dofbot_supermimic_env_cfg(play=True, split="val", num_envs=23),
            rl_cfg=make_dofbot_supermimic_runner_cfg(max_iterations=2000),
            runner_cls=SuperMimicRunner,
        )
    if TASK_ID_SUPERMIMIC_VAL not in existing:
        register_mjlab_task(
            task_id=TASK_ID_SUPERMIMIC_VAL,
            env_cfg=make_dofbot_supermimic_env_cfg(play=True, split="val", num_envs=23),
            play_env_cfg=make_dofbot_supermimic_env_cfg(play=True, split="val", num_envs=23),
            rl_cfg=make_dofbot_supermimic_runner_cfg(max_iterations=2000),
            runner_cls=SuperMimicRunner,
        )


register_supermimic_tasks()
