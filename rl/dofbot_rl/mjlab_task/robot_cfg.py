"""DOFBOT robot EntityCfg for mjlab (reusing ../mujoco_sim/dofbot.xml directly)."""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from dofbot_rl.utils import PROJECT_ROOT


DOFBOT_XML: Path = PROJECT_ROOT / "mujoco_sim" / "dofbot.xml"
assert DOFBOT_XML.exists(), f"DOFBOT MJCF not found at {DOFBOT_XML}"


def get_dofbot_spec() -> mujoco.MjSpec:
    """Load DOFBOT MjSpec directly from mujoco_sim/dofbot.xml (no file duplication)."""
    spec = mujoco.MjSpec.from_file(str(DOFBOT_XML))
    # Clear built-in keyframes with mismatched sizes or keep clean spec for mjlab scene
    return spec


# Ready standby pose matching config/default_calibration.json [90, 135, 20, 25, 90] deg + gripper 0.022 m
DOFBOT_INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.0),
    joint_pos={
        "joint1": 0.0,
        "joint2": 0.785398,
        "joint3": -1.22173,
        "joint4": -1.13446,
        "joint5": 0.0,
        "gripper_left_joint": 0.022,
        "gripper_right_joint": 0.022,
    },
    joint_vel={".*": 0.0},
)


def make_dofbot_robot_cfg(
    delay_min_lag: int = 10,
    delay_max_lag: int = 60,
    delay_hold_prob: float = 0.85,
    delay_update_period: int = 10,
) -> EntityCfg:
    """Create DOFBOT EntityCfg using XML-calibrated actuators and built-in delay buffers.

    Notes on latency parameters (in physics timesteps @ dt=0.002 s):
      - delay_min_lag=10 -> 20 ms
      - delay_max_lag=60 -> 120 ms
      - delay_update_period=10 -> resampled/jittered at 50 Hz control rate
    """
    arm_actuator = XmlActuatorCfg(
        target_names_expr=("joint[1-5]",),
        transmission_type=TransmissionType.JOINT,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=delay_hold_prob,
        delay_update_period=delay_update_period,
        delay_per_env_phase=True,
    )
    gripper_actuator = XmlActuatorCfg(
        target_names_expr=("gripper_tendon",),
        transmission_type=TransmissionType.TENDON,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=delay_hold_prob,
        delay_update_period=delay_update_period,
        delay_per_env_phase=True,
    )

    articulation = EntityArticulationInfoCfg(
        actuators=(arm_actuator, gripper_actuator),
        soft_joint_pos_limit_factor=0.94,
    )

    return EntityCfg(
        init_state=DOFBOT_INIT_STATE,
        spec_fn=get_dofbot_spec,
        articulation=articulation,
    )
