"""Official rsl_rl 5.5 PPO Runner configuration for DOFBOT tracking in mjlab."""

from __future__ import annotations

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def make_dofbot_ppo_runner_cfg(
    max_iterations: int = 10_000,
) -> RslRlOnPolicyRunnerCfg:
    """Create RslRlOnPolicyRunnerCfg for 4096-env DOFBOT 6-DOF tracking."""
    return RslRlOnPolicyRunnerCfg(
        seed=42,
        num_steps_per_env=24,     # 4096 * 24 = 98,304 transitions per iteration
        max_iterations=max_iterations,
        save_interval=200,
        experiment_name="dofbot_track",
        run_name="ppo_6dof_sim2real",
        logger="tensorboard",     # Offline TensorBoard by default; override with --agent.logger wandb
        upload_model=False,
        clip_actions=1.0,
        actor=RslRlModelCfg(
            hidden_dims=(256, 256),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.25,   # Bounded exploration on +/-0.45 rad residual scale
                "std_type": "log",  # Log-std prevents premature std->0 collapse
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(256, 256),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            num_learning_epochs=5,
            num_mini_batches=4,   # minibatch = 24,576 on RTX 4060 Ti
            learning_rate=5e-4,
            schedule="adaptive",  # RSL-RL KL-adaptive learning rate schedule
            desired_kl=0.01,
            gamma=0.99,
            lam=0.95,
            entropy_coef=0.005,
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            max_grad_norm=1.0,
        ),
    )
