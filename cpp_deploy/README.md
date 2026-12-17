# DOFBOT C++17 实时 RL 策略部署与回路验证工程 (`cpp_deploy/`)

本模块严格按照 [rl/DEPLOY.md](../rl/DEPLOY.md) 规范，以零外部推理依赖的纯 **C++17** 实现 DOFBOT 6-DOF 轨迹跟踪策略的实时底层适配、离线一致校验与硬件回路测速。

## 核心组件

| 可执行程序 | 用途 | 是否驱动真机 |
|---|---|---|
| `verify_replay` | 回放仿真验证轨迹 CSV，验证 C++ FK / 四元数 / 96 维观测拼接 / MLP 推理与仿真完全一致（`< 0.05°`） | **否（纯离线）** |
| `bench_loop` | 真机 **只读 I2C** 反馈扫描 + 50 Hz Shadow 闭环实测（统计 `t_read_ms`、`t_infer_ms`、`loop_dt_ms`、丢包率） | **否（`write_enabled=false` 强制锁死）** |
| `rl_runner` | 完整 50 Hz 闭环运行器，默认 `--mode dry_run`；真机执行需显式传 `--arm-actuate-real` + 终端二次口令确认 | **默认否；由用户手动解锁** |

## 编译（本机或 Jetson）

```bash
cd cpp_deploy
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j4
```

## 工具链工作流

1. **导出策略权重**（每次训练出新 `policy.onnx` 后在本机执行）：
   ```bash
   rl/.venv/bin/python cpp_deploy/tools/export_policy_bin.py \
     rl/logs/rsl_rl/dofbot_track/<run>/policy.onnx \
     cpp_deploy/models/policy_v2.bin
   ```
2. **离线一致性校验**：
   ```bash
   ./build/verify_replay models/policy_v2.bin data/val_00_id011_single_sine.csv
   ```
3. **只读硬件 I2C 回路稳定性与频率测试**（注意先停掉 Web 上位机避免 I2C 总线争抢）：
   ```bash
   ./build/bench_loop --policy models/policy_v2.bin --hz 50
   ```
4. **用户亲自上真机时（先跑开环对照，再跑 PPO 闭环）**：
   ```bash
   # 1) 停止 Web 上位机，释放 /dev/i2c-1
   bash ~/arm/scripts/run_server.sh stop
   # 2) 开环基线采集（需手动输入 ENABLE_REAL_ROBOT 确认）
   ./build/rl_runner --mode open_loop --traj data/val_00_id011_single_sine.csv \
     --settle-us <实测推荐值> --move-time-ms 20 --out open_loop.csv --arm-actuate-real
   # 3) PPO 闭环采集（需手动输入 ENABLE_REAL_ROBOT 确认）
   ./build/rl_runner --mode ppo --policy models/policy_v2.bin --traj data/val_00_id011_single_sine.csv \
     --settle-us <实测推荐值> --move-time-ms 20 --out ppo_run.csv --arm-actuate-real
   ```
5. **将采集 CSV 转为与仿真 1:1 对齐的 `.npz`**：
   ```bash
   python3 cpp_deploy/tools/csv_to_npz.py ppo_run.csv val_00_id011_single_sine.npz --val-idx 0 --dataset-id 11 --category single_sine
   ```
