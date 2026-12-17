# DOFBOT MuJoCo Reinforcement Learning (`rl/`)

Standalone `uv`-managed RL workspace for Yahboom DOFBOT (5-DOF arm + parallel gripper S6), reusing `../mujoco_sim/dofbot.xml` and `../mujoco_sim/dataset/all_trajectories.npz` directly with zero duplicated robot/mesh assets.

## Architecture

```text
rl/
├── pyproject.toml                   # uv environment (mjlab 1.6 + rsl-rl-lib 5.5 + MuJoCo Warp GPU)
├── configs/
│   └── world_model_track.yaml       # Standalone SuperMimic World Model + BPTT config
├── dofbot_rl/
│   ├── dataset_loader.py            # Stratified 177 train / 23 unseen val loader + S6 rad<->m mapping
│   ├── utils.py                     # Path resolution & 6-joint + EE plotting utilities
│   ├── mjlab_task/                  # Official mjlab + rsl_rl GPU PPO framework
│   │   ├── __init__.py              # Registers Dofbot-Track-v0 & Dofbot-Track-Val-v0
│   │   ├── robot_cfg.py             # Loads ../mujoco_sim/dofbot.xml + XmlActuator DelayBuffer
│   │   ├── actions.py               # 6-DOF absolute servo target angle control (anti-overshoot)
│   │   ├── commands.py              # Dataset trajectory command + RSI + full-arm green ghost viz
│   │   ├── mdp.py                   # Causal observations (no future lookahead) + joint-first rewards
│   │   ├── env_cfg.py               # ManagerBasedRlEnvCfg + datasheet domain randomization
│   │   └── rl_cfg.py                # rsl_rl 5.5 OnPolicyRunner PPO configuration
│   └── world_model/                 # Standalone GPU SuperMimic task (Dofbot-SuperMimic-v0)
│       ├── dynamics.py              # Semi-implicit acceleration-delta WM + sim_ctx normalization
│       ├── kinematics.py            # Differentiable FK (EE pos, vel, quat) from MuJoCo MjModel
│       ├── policy_learner.py        # Asymmetric Actor-Critic BPTT + soft GAE + suicide-grad guard
│       ├── replay_buffer.py         # GPU episode-aware circular window buffer
│       ├── runner.py                # GPU SuperMimicRunner with Ratio replay-ratio scheduling
│       ├── supermimic_task.py       # Registers Dofbot-SuperMimic-v0 & Dofbot-SuperMimic-Val-v0
│       ├── wm_env.py                # Differentiable 6-DOF GPU WM env (delay queue + 96-dim obs)
│       └── wm_learner.py            # Autoregressive multi-step Bryson-weighted WM trainer + Muon
└── scripts/
    ├── train_mjlab.py               # GPU PPO training (Dofbot-Track-v0, 4,096 envs) + ONNX export
    ├── play_mjlab.py                # PPO val evaluation, 6-joint plot, Native/Viser 3D ghost viewer
    ├── train_world_model.py         # GPU SuperMimic training (Dofbot-SuperMimic-v0) + ONNX export
    └── eval_world_model.py          # SuperMimic GPU val eval (identical 23-traj PPO benchmark)
```

## Quick Start (`mjlab` + `rsl_rl` GPU PPO — `Dofbot-Track-v0`)

```bash
cd /home/hang/robot/arm/rl

# 1. Train 4,096 parallel GPU environments (default 10,000 iterations)
uv run python scripts/train_mjlab.py --agent.run-name ppo_sim2real_v2

# 2. Monitor with TensorBoard
uv run tensorboard --logdir logs/rsl_rl/dofbot_track

# 3. Quantitative evaluation across all 23 unseen val trajectories + 6-joint tracking plot
uv run python scripts/play_mjlab.py \
  --checkpoint logs/rsl_rl/dofbot_track/<run_dir>/model_2000.pt \
  --split val --delay-ms 80 --headless --plot val_tracking.png

# 4. Interactive 3D viewer (shows controlled DOFBOT + translucent GREEN ghost reference arm)
uv run python scripts/play_mjlab.py \
  --checkpoint logs/rsl_rl/dofbot_track/<run_dir>/model_2000.pt \
  --split val --delay-ms 80 --traj-idx 0 --viewer native
```

## Standalone GPU World Model + BPTT (SuperMimic — `Dofbot-SuperMimic-v0`)

Directly comparable to `Dofbot-Track-v0` (PPO) on the exact same 6-DOF robot, GPU MuJoCo Warp physics, 177 train / 23 unseen val dataset, 96-dim causal observations, 20–120 ms delay, and DR:

```bash
cd /home/hang/robot/arm/rl

# 1. Train standalone GPU SuperMimic task (1,024 GPU envs + Ratio-scheduled WM & BPTT)
uv run python scripts/train_world_model.py --config configs/world_model_track.yaml --run-name supermimic_v1

# 2. Monitor with TensorBoard
uv run tensorboard --logdir logs/supermimic/dofbot_supermimic

# 3. Quantitative GPU eval across all 23 unseen val trajectories + open-loop WM accuracy
uv run python scripts/eval_world_model.py \
  --run-dir logs/supermimic/dofbot_supermimic/<run_dir> \
  --split val --delay-ms 80 --headless --plot val_supermimic.png

# 4. Interactive 3D viewer (same ghost arm & hotkeys as play_mjlab.py)
uv run python scripts/eval_world_model.py \
  --run-dir logs/supermimic/dofbot_supermimic/<run_dir> \
  --split val --delay-ms 80 --traj-idx 0 --viewer native
```
