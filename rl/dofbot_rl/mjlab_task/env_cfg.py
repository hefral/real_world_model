"""ManagerBasedRlEnvCfg for DOFBOT 6-DOF Sim-to-Real trajectory tracking in mjlab."""

from __future__ import annotations

import numpy as np

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import GaussianNoiseCfg
from mjlab.viewer import ViewerConfig

from dofbot_rl.mjlab_task import mdp as dofbot_mdp
from dofbot_rl.mjlab_task.actions import DofbotAbsoluteServoActionCfg
from dofbot_rl.mjlab_task.commands import DofbotTrajectoryCommandCfg
from dofbot_rl.mjlab_task.robot_cfg import make_dofbot_robot_cfg


def make_dofbot_track_env_cfg(
    play: bool = False,
    split: str = "train",
    num_envs: int = 4096,
) -> ManagerBasedRlEnvCfg:
    """Build DOFBOT 6-DOF Sim-to-Real tracking ManagerBasedRlEnvCfg.

    Key design points:
      - Reuses ../mujoco_sim/dofbot.xml (calibrated to 7.4V 15-20 kgf.cm, <=0.24s/60deg datasheet)
      - 6-DOF absolute servo target angle output (residual-centered around q_des to prevent
        delayed bang-bang overshoot while exporting direct absolute servo angles to ONNX)
      - STRICTLY causal observations (NO future lookahead): 4-frame history of q, q_des, actions
        + causal target velocity (q_des(t) - q_des(t-1))/dt so policy can compensate 20-120ms delay
      - Consistent per-episode 20..120 ms control-loop latency (DelayBuffer hold_prob=1.0)
      - Realistic encoder quantization (~0.082 deg) + Gaussian read noise (~0.35 deg) + zero bias DR
      - Stratified 177 train / 23 unseen validation trajectories from ../mujoco_sim/dataset
    """
    obs_noise_rad = float(np.deg2rad(0.35))
    obs_noise_norm = float(obs_noise_rad / 1.5708)

    # Actor observations (96 dims; strictly causal, NO future lookahead)
    actor_terms: dict[str, ObservationTermCfg] = {
        "servo_pos_norm": ObservationTermCfg(
            func=dofbot_mdp.servo_pos_norm,
            params={"command_name": "trajectory", "biased": True, "quantize": True},
            noise=GaussianNoiseCfg(std=obs_noise_norm),
            history_length=4,
        ),
        "servo_vel_fd": ObservationTermCfg(
            func=dofbot_mdp.servo_vel_fd,
            params={
                "command_name": "trajectory",
                "noise_std_rad": 0.0 if play else obs_noise_rad,
            },
        ),
        "servo_pos_err": ObservationTermCfg(
            func=dofbot_mdp.servo_pos_err,
            params={"command_name": "trajectory", "biased": True, "quantize": True},
            noise=GaussianNoiseCfg(std=obs_noise_rad),
        ),
        "servo_pos_des_norm": ObservationTermCfg(
            func=dofbot_mdp.servo_pos_des_norm,
            params={"command_name": "trajectory"},
            history_length=4,
        ),
        "servo_vel_des_causal": ObservationTermCfg(
            func=dofbot_mdp.servo_vel_des_causal,
            params={"command_name": "trajectory"},
        ),
        "ee_pos_err": ObservationTermCfg(
            func=dofbot_mdp.ee_pos_err,
            params={"command_name": "trajectory"},
        ),
        "ee_ori_err": ObservationTermCfg(
            func=dofbot_mdp.ee_ori_err,
            params={"command_name": "trajectory"},
        ),
        "actions": ObservationTermCfg(
            func=base_mdp.last_action,
            history_length=4,
        ),
    }

    # Asymmetric Critic observations (96 dims; clean ground truth + true joint velocities)
    critic_terms: dict[str, ObservationTermCfg] = {
        "servo_pos_norm": ObservationTermCfg(
            func=dofbot_mdp.servo_pos_norm,
            params={"command_name": "trajectory", "biased": False, "quantize": False},
            history_length=4,
        ),
        "servo_vel_true": ObservationTermCfg(
            func=dofbot_mdp.servo_vel_scaled,
            params={"command_name": "trajectory"},
        ),
        "servo_pos_err": ObservationTermCfg(
            func=dofbot_mdp.servo_pos_err,
            params={"command_name": "trajectory", "biased": False, "quantize": False},
        ),
        "servo_pos_des_norm": ObservationTermCfg(
            func=dofbot_mdp.servo_pos_des_norm,
            params={"command_name": "trajectory"},
            history_length=4,
        ),
        "servo_vel_des_causal": ObservationTermCfg(
            func=dofbot_mdp.servo_vel_des_causal,
            params={"command_name": "trajectory"},
        ),
        "ee_pos_err": ObservationTermCfg(
            func=dofbot_mdp.ee_pos_err,
            params={"command_name": "trajectory"},
        ),
        "ee_ori_err": ObservationTermCfg(
            func=dofbot_mdp.ee_ori_err,
            params={"command_name": "trajectory"},
        ),
        "actions": ObservationTermCfg(
            func=base_mdp.last_action,
            history_length=4,
        ),
    }

    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=not play,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    actions: dict[str, ActionTermCfg] = {
        "servo_pos": DofbotAbsoluteServoActionCfg(
            entity_name="robot",
            command_name="trajectory",
            delta_scale_rad=0.45,
            apply_encoder_bias=True,
        ),
    }

    commands: dict[str, CommandTermCfg] = {
        "trajectory": DofbotTrajectoryCommandCfg(
            entity_name="robot",
            split=split,
            rsi=not play,
            reset_noise_std=0.0 if play else 0.05,
            reset_large_offset_prob=0.0 if play else 0.15,
            debug_vis=True,
        ),
    }

    # Collision sensor covering all moving arm links and gripper fingers (self + ground)
    arm_collision_sensor = ContactSensorCfg(
        name="arm_collision",
        primary=ContactMatch(
            mode="body",
            pattern="link[1-5]|gripper_.*",
            entity="robot",
        ),
        secondary=None,  # Any contact (self-collision or floor/terrain)
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    # Datasheet-grounded Sim-to-Real Domain Randomization (startup per-world across 4096 envs)
    events: dict[str, EventTermCfg] = {}
    if not play:
        events = {
            # Datasheet: operating torque 15 kgf.cm (1.47 N.m) .. max stall 20 kgf.cm (1.96 N.m)
            # actuator_ids=[0] selects the arm XmlActuator group (joint1..joint5; index 1 is gripper_tendon)
            "dr_arm_effort_limits": EventTermCfg(
                func=dr.effort_limits,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", actuator_ids=[0]),
                    "effort_limit_range": (1.47, 1.96),
                    "operation": "abs",
                },
            ),
            "dr_pd_gains": EventTermCfg(
                func=dr.pd_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "kp_range": (0.80, 1.20),
                    "kd_range": (0.80, 1.25),
                    "operation": "scale",
                },
            ),
            "dr_joint_damping": EventTermCfg(
                func=dr.joint_damping,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=("joint[1-5]",)),
                    "ranges": (0.80, 1.25),
                    "operation": "scale",
                },
            ),
            "dr_joint_friction": EventTermCfg(
                func=dr.joint_friction,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=("joint[1-5]",)),
                    "ranges": (0.50, 1.50),
                    "operation": "scale",
                },
            ),
            # Physically consistent mass + inertia scaling (~0.85x .. 1.15x)
            "dr_body_inertia": EventTermCfg(
                func=dr.pseudo_inertia,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("link[1-5]",)),
                    "alpha_range": (-0.16, 0.14),
                },
            ),
            # Per-env encoder zero-offset bias (±0.8 deg = ±0.014 rad)
            "dr_encoder_bias": EventTermCfg(
                func=dr.encoder_bias,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=("joint[1-5]",)),
                    "bias_range": (-0.014, 0.014),
                },
            ),
        }

    # Joint-First + EE Pose + Gripper + Anti-Overshoot Smoothness & Torque Regularization
    rewards: dict[str, RewardTermCfg] = {
        "track_jpos_coarse": RewardTermCfg(
            func=dofbot_mdp.track_arm_joint_pos,
            weight=2.5,
            params={"std": 0.30, "command_name": "trajectory"},
        ),
        "track_jpos_fine": RewardTermCfg(
            func=dofbot_mdp.track_arm_joint_pos,
            weight=3.5,
            params={"std": 0.06, "command_name": "trajectory"},
        ),
        "track_jvel": RewardTermCfg(
            func=dofbot_mdp.track_arm_joint_vel,
            weight=0.8,
            params={"std": 1.2, "command_name": "trajectory"},
        ),
        "track_ee_pos": RewardTermCfg(
            func=dofbot_mdp.track_ee_pos,
            weight=1.2,
            params={"std": 0.025, "command_name": "trajectory"},
        ),
        "track_ee_ori": RewardTermCfg(
            func=dofbot_mdp.track_ee_ori,
            weight=0.6,
            params={"std": 0.20, "command_name": "trajectory"},
        ),
        "track_gripper": RewardTermCfg(
            func=dofbot_mdp.track_gripper_pos,
            weight=1.0,
            params={"std": 0.10, "command_name": "trajectory"},
        ),
        "action_rate_l2": RewardTermCfg(
            func=base_mdp.action_rate_l2,
            weight=-0.35,
        ),
        "action_acc_l2": RewardTermCfg(
            func=base_mdp.action_acc_l2,
            weight=-0.10,
        ),
        "action_l2": RewardTermCfg(
            func=dofbot_mdp.action_l2,
            weight=-0.02,
        ),
        "joint_torques_l2": RewardTermCfg(
            func=base_mdp.joint_torques_l2,
            weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=("joint[1-5]",))},
        ),
        "joint_pos_limits": RewardTermCfg(
            func=base_mdp.joint_pos_limits,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=("joint[1-5]",))},
        ),
        "collision": RewardTermCfg(
            func=dofbot_mdp.collision_penalty,
            weight=-2.0,
            params={"sensor_name": "arm_collision"},
        ),
    }

    terminations: dict[str, TerminationTermCfg] = {
        "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
        "traj_done": TerminationTermCfg(
            func=dofbot_mdp.trajectory_finished,
            time_out=True,
            params={"command_name": "trajectory"},
        ),
    }

    # Per-episode randomized latency in [20, 120] ms (held per episode so policy can infer & compensate);
    # Play mode defaults to fixed 80 ms (40 physics steps) for clean reproducible eval.
    robot_cfg = make_dofbot_robot_cfg(
        delay_min_lag=40 if play else 10,
        delay_max_lag=40 if play else 60,
        delay_hold_prob=1.0,
        delay_update_period=10,
    )

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": robot_cfg},
            sensors=(arm_collision_sensor,),
            num_envs=num_envs,
            env_spacing=1.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="base_link",
            distance=0.75,
            elevation=-20.0,
            azimuth=135.0,
        ),
        sim=SimulationCfg(
            nconmax=24,
            njmax=80,
            mujoco=MujocoCfg(
                timestep=0.002,
                iterations=15,
                ls_iterations=50,
            ),
        ),
        decimation=10,          # 500 Hz physics / 10 = 50 Hz control (dt = 0.02 s)
        episode_length_s=6.0,
        scale_rewards_by_dt=True,
    )
