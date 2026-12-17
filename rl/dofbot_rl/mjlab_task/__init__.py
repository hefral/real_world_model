"""Register DOFBOT 6-DOF Sim-to-Real tracking tasks with mjlab's task registry."""

from __future__ import annotations

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import list_tasks, register_mjlab_task

from dofbot_rl.mjlab_task.env_cfg import make_dofbot_track_env_cfg
from dofbot_rl.mjlab_task.rl_cfg import make_dofbot_ppo_runner_cfg


TASK_ID_TRAIN = "Dofbot-Track-v0"
TASK_ID_VAL = "Dofbot-Track-Val-v0"


def register_dofbot_tasks() -> None:
    """Register DOFBOT tasks idempotently into mjlab's global registry."""
    existing = set(list_tasks())
    if TASK_ID_TRAIN not in existing:
        register_mjlab_task(
            task_id=TASK_ID_TRAIN,
            env_cfg=make_dofbot_track_env_cfg(play=False, split="train", num_envs=4096),
            play_env_cfg=make_dofbot_track_env_cfg(play=True, split="val", num_envs=23),
            rl_cfg=make_dofbot_ppo_runner_cfg(max_iterations=10_000),
            runner_cls=MjlabOnPolicyRunner,
        )
    if TASK_ID_VAL not in existing:
        register_mjlab_task(
            task_id=TASK_ID_VAL,
            env_cfg=make_dofbot_track_env_cfg(play=True, split="val", num_envs=23),
            play_env_cfg=make_dofbot_track_env_cfg(play=True, split="val", num_envs=23),
            rl_cfg=make_dofbot_ppo_runner_cfg(max_iterations=10_000),
            runner_cls=MjlabOnPolicyRunner,
        )


register_dofbot_tasks()
