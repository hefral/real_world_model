"""DOFBOT MuJoCo Reinforcement Learning package.

Algorithms:
  - ``dofbot_rl.mjlab_task`` : Official mjlab + rsl_rl GPU PPO (6-DOF Sim-to-Real tracking)
  - ``dofbot_rl.world_model``: Standalone SuperMimic Differentiable World Model + BPTT
"""

from dofbot_rl.dataset_loader import (
    DatasetTrajectoryLibrary,
    gripper_m_to_servo_rad,
    gripper_servo_rad_to_m,
)

__all__ = [
    "__version__",
    "DatasetTrajectoryLibrary",
    "gripper_m_to_servo_rad",
    "gripper_servo_rad_to_m",
]
__version__ = "0.4.0"
