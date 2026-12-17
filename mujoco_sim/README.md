# DOFBOT MuJoCo 仿真、可视化与 200 条轨迹数据集 (`mujoco_sim/`)

本目录包含由 `assets/urdf/dofbot.urdf` 转换并升级得到的 **5 自由度机械臂 + 可控双指平行夹爪 (S6)** MuJoCo MJCF 模型、简化碰撞体配置、**200 条无碰撞跟踪轨迹数据集**，以及多维查看与 3D 回放工具。

## 目录结构

```text
mujoco_sim/
├── convert_urdf.py           # URDF -> MJCF 转换器（含 link5 夹爪拆分 + 12 个简化基本碰撞体）
├── dofbot.xml                # 机械臂 + 可控夹爪 MJCF 本体模型
├── scene.xml                 # 完整仿真场景（地面、光照、相机）
├── meshes/                   # 从 link5.STL 自动拆分的夹爪底座与左右指爪视觉网格
├── visualize.py              # 交互式 MuJoCo 机械臂可视化工具
├── generate_trajectories.py  # 200 条无碰撞平滑/阶跃/正弦/多关节轨迹生成器
├── export_web_viewer.py      # 构建纯离线 3D WebGL 网页工作台（含压缩网格与运动学）
├── serve_web_viewer.py       # 可选：本地 HTTP 启动脚本（默认 http://127.0.0.1:8765/viewer.html）
├── inspect_trajectories.py   # 3D MuJoCo 轨迹交互播放器 & 终端数据总览
└── dataset/                  # 生成的 200 条轨迹数据及离线 3D 网页工作台
    ├── all_trajectories.npz  # 合并稠密数组 (200, 301, ...)，适合 PyTorch/NumPy 一行加载
    ├── trajectories/         # 单条独立文件 traj_000.npz ~ traj_199.npz
    ├── manifest.json         # 完整元数据索引与安全间隙/跟踪误差统计
    ├── summary.csv           # 表格形式总览（可直接用 Excel / pandas 打开）
    ├── viewer.html           # 离线 3D WebGL 轨迹工作台（内嵌 3D 机械臂 + 四图联动，双击即开）
    ├── viewer_meshes.js      # 压缩后的 8 个 CAD 视觉网格 + 精确 MJCF 运动学与 12 个简化碰撞体
    └── viewer_data.js        # 200 条轨迹曲线与末端 3D 路径数据（免后端、零跨域）
```

## 200 条轨迹数据集说明 (`dataset/`)

- **采样规格**：统一 `50 Hz` (`dt = 0.02 s`)，每条时长 `6.0 s` (`301` 帧)；MuJoCo 物理仿真闭环验证频率 `500 Hz` (`0.002 s`)。
- **安全保证**：每条轨迹在参考轨迹 `q_des` 与 500 Hz 动力学跟踪 `q_sim` 上均通过**零自碰撞、零碰地**校验，且全局最小安全间隙 `>= 3.0 mm`。
- **数据字段（参考主流跟踪/控制/RL 算法标准）**：
  - 时间：`t (301,)`
  - 关节空间参考：`q_des`, `qd_des`, `qdd_des (301, 6)`（`J1..J5` 单位 `rad`, `gripper` 单位 `m`）
  - 实机舵机参考：`servo_des_deg (301, 6)`（`S1..S6` 角度，直接对应 Jetson 端实机控制）
  - 末端笛卡尔空间：`ee_pos_des (301, 3)`, `ee_quat_des (301, 4)`
  - MuJoCo 闭环跟踪实测：`q_sim`, `qd_sim`, `tau_sim (301, 6)`, `ee_pos_sim (301, 3)`, `ee_quat_sim (301, 4)`
  - 安全间隙记录：`min_clearance_des`, `min_clearance_sim (301,)`（米，上限截断 0.05 m）

## 常用查看与运行命令

```bash
# 1. 终端打印全部 200 条轨迹汇总表（可配合 --category / --joint 过滤）
.venv/bin/python mujoco_sim/inspect_trajectories.py --list

# 2. 在 3D MuJoCo 窗口中交互回放轨迹（窗口内按 N/P 切换上下条，R 重播，M 切换闭环/运动学，3 显示碰撞体）
.venv/bin/python mujoco_sim/inspect_trajectories.py
.venv/bin/python mujoco_sim/inspect_trajectories.py --id 0 --collision
.venv/bin/python mujoco_sim/inspect_trajectories.py --category single_step
.venv/bin/python mujoco_sim/inspect_trajectories.py --category single_sine --joint joint1
.venv/bin/python mujoco_sim/inspect_trajectories.py --category multi_pick_place_like

# 3. 打开离线网页曲线浏览器（筛选/搜索 200 条轨迹，查看位置/速度/力矩/安全间隙曲线）
xdg-open mujoco_sim/dataset/viewer.html

# 4. 重新生成 200 条轨迹（可指定随机种子 --seed）
.venv/bin/python mujoco_sim/generate_trajectories.py --seed 42
```
