# DOFBOT 6-DOF 轨迹跟踪策略（mjlab + rsl_rl）真机部署接口文档

> **适用模型版本**：`mjlab 1.6.0 + rsl-rl-lib 5.5.2`（v2 抗超调架构，96 维严格因果观测、零未来前瞻）  
> **参考策略路径**：`rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/`  
> **硬件平台**：Yahboom DOFBOT（5 轴总线舵机机械臂 `S1..S5` + 第 6 轴平行夹爪 `S6`，7.4V 15–20 kgf·cm 舵机）

---

## 1. 部署产物与 ONNX 模型接口

每次训练结束会自动在训练日志目录下导出两个自包含 ONNX 模型（均已**内置 `EmpiricalNormalization` 观测归一化层**，部署端**无需**额外保存或计算均值/方差）：

| 文件名 | 输入 Tensor | 输出 Tensor | 含义与推荐场景 |
|---|---|---|---|
| **`policy.onnx`**（**推荐**） | `obs`: `float32[1, 96]` | `actions`: `float32[1, 6]` | 输出残差动作 $a_t$；部署端裁剪到 $[-1, 1]$ 后一方面直接写入历史队列 `[72:96]`，另一方面按 $q_{\text{cmd}} = \text{clip}(q_{\text{des}} + 0.45 \cdot a_t,\; q_{\text{low}},\; q_{\text{high}})$ 得到 6 轴绝对目标角。**与仿真闭环 100% 比特一致**。 |
| **`policy_abs_rad.onnx`** | `obs`: `float32[1, 96]` | `servo_target_rad`: `float32[1, 6]` | 已在 ONNX 图内封装 $q_{\text{cmd}} = \text{clip}(q_{\text{des}} + 0.45 \cdot \text{clip}(a_t, -1, 1),\; q_{\text{low}},\; q_{\text{high}})$，直接输出 6 轴绝对舵机目标弧度。维护 `[72:96]` 动作历史时需反推 $a_t = \text{clip}((q_{\text{cmd}} - q_{\text{des}}) / 0.45, -1, 1)$。 |

- **ONNX Opset**：`18`，静态 batch 维度 `1`，纯前馈 MLP（`96 -> 256 -> 256 -> 6`，`ELU` 激活，无 RNN 隐状态）。
- **推理延迟**：在 Jetson / 普通 CPU 上使用 `onnxruntime` 单次推理 `< 0.5 ms`。

---

## 2. 控制回路与核心部署参数

| 参数项 | 数值 | 说明 |
|---|---|---|
| **控制周期 `dt`** | **`0.02 s`（`50 Hz`）** | 严格与训练控制频率一致；有限差分速度除以 `0.02` |
| **策略延迟容忍区间** | **`20 ~ 120 ms`** | 训练期按回合在 `20~120 ms` 均匀随机化；实测 40 ms 误差 `0.33°/2.8 mm`，80 ms 误差 `0.82°/7.1 mm`，120 ms 误差 `1.44°/12.9 mm` |
| **观测维度** | **`96`（`float32`）** | 严格因果（不含任何未来前瞻帧），含 4 帧历史 |
| **动作维度** | **`6`（`float32`）** | 对应 `S1, S2, S3, S4, S5, S6` 顺序 |
| **残差补偿幅值 `delta_scale_rad`** | **`0.45 rad`（`±25.78°`）** | `q_cmd = clip(q_des + 0.45 * clip(a, -1, 1), q_low, q_high)` |
| **编码器读数分辨率** | `~0.0818°/count` | 对齐 `arm_controller/driver.py` 原始 16-bit 计数读数（训练已含 `0.082°` 量化 + `0.35°` 高斯噪声 + `±0.8°` 零偏随机化） |
| **舵机下发插补时间 `move_time_ms`** | 建议 **`20 ~ 40 ms`**（尽量短） | 50 Hz 闭环实时控制时不要给 `500~1000 ms` 这种长插补时间，否则会人为叠加额外滞后 |
| **轨迹峰值速度安全域** | `<= 4.0 rad/s`（约 `229°/s`） | 与 7.4V 舵机手册空载转速 `<= 0.24 s / 60°`（`4.36 rad/s`）及训练数据集分布一致 |

---

## 3. 6 轴统一坐标与角度/弧度换算约定

所有 6 个关节在策略内部均使用**以 90° 为零点的统一舵机弧度** `q_rad`：

$$\text{q\_rad}[i] = \frac{\pi}{180} \cdot (\text{servo\_deg}[i] - 90.0), \qquad \text{servo\_deg}[i] = \frac{180}{\pi} \cdot \text{q\_rad}[i] + 90.0$$

各轴范围、物理含义与归一化常量（部署端**必须严格一致**）：

| 索引 | 舵机 ID | 关节名称 | 硬件度数范围 `servo_deg` | 统一弧度范围 `[q_low, q_high]` | 中点 `q_mid` | 半宽 `q_half` | 物理说明 |
|---:|---|---|---:|---:|---:|---:|---|
| `0` | `S1` | `joint1`（底座 Yaw） | `[0°, 180°]` | `[-1.5708, +1.5708]` | `0.000000` | `1.570800` | 90° = `0 rad` |
| `1` | `S2` | `joint2`（大臂 Pitch） | `[0°, 180°]` | `[-1.5708, +1.5708]` | `0.000000` | `1.570800` | 90° = `0 rad`（`driver.py` 已内含硬件反相） |
| `2` | `S3` | `joint3`（小臂 Pitch） | `[0°, 180°]` | `[-1.5708, +1.5708]` | `0.000000` | `1.570800` | 90° = `0 rad`（`driver.py` 已内含硬件反相） |
| `3` | `S4` | `joint4`（腕部 Pitch） | `[0°, 180°]` | `[-1.5708, +1.5708]` | `0.000000` | `1.570800` | 90° = `0 rad`（`driver.py` 已内含硬件反相） |
| `4` | `S5` | `joint5`（腕部 Roll） | `[0°, 270°]` | `[-1.5708, +3.1416]` | `+0.785400` | `2.356200` | **注意非对称**：90° = `0 rad`，270° = `+pi` |
| `5` | `S6` | `gripper`（夹爪） | `[20°, 160°]` | `[-1.221730, +1.221730]` | `0.000000` | `1.221730` | **`20°` = 全开 `60 mm`，`160°` = 全闭 `0 mm`** |

> **夹爪开口（mm）与 S6 舵机度数换算**：
> $$\text{servo\_deg}[5] = 160.0 - 140.0 \cdot \text{clip}\!\left(\frac{\text{opening\_mm}}{60.0},\; 0,\; 1\right)$$
> （`opening_mm = 0` → `160°` / `+1.22173 rad`；`opening_mm = 60` → `20°` / `-1.22173 rad`）

> **精确常量数组（可直接复制）**：
> ```python
> Q_LOW  = np.array([-1.5708, -1.5708, -1.5708, -1.5708, -1.5708, -1.22173048], dtype=np.float32)
> Q_HIGH = np.array([ 1.5708,  1.5708,  1.5708,  1.5708,  3.1416,  1.22173048], dtype=np.float32)
> Q_MID  = 0.5 * (Q_LOW + Q_HIGH)   # [0.0, 0.0, 0.0, 0.0, 0.7854, 0.0]
> Q_HALF = 0.5 * (Q_HIGH - Q_LOW)   # [1.5708, 1.5708, 1.5708, 1.5708, 2.3562, 1.22173048]
> DELTA_SCALE_RAD = 0.45
> ```

---

## 4. 96 维观测向量 `obs` 精确拼接规则

输入 `obs` 是一维长度 **`96`**（batch 化为 `[1, 96]`）的 `float32` 向量，由 **8 个特征块按固定顺序拼接**。

### 4.1 逐切片索引总表

| 序号 | 字段名 | 切片范围 | 长度 | 时间排列 / 帧数 | 计算公式与单位 | 截断范围 |
|---:|---|---|---:|---|---|---|
| 0 | `servo_pos_norm` | `[0 : 24]` | `24` | 4 帧（**旧→新**：`t-3, t-2, t-1, t`） | `(q_meas - Q_MID) / Q_HALF`（无量纲） | 无 |
| 1 | `servo_vel_fd` | `[24 : 30]` | `6` | 当前帧 `t` | `((q_meas(t) - q_meas(t-1)) / 0.02) / 4.0` | `clip(-3.0, 3.0)` |
| 2 | `servo_pos_err` | `[30 : 36]` | `6` | 当前帧 `t` | `q_des(t) - q_meas(t)`（**弧度 rad**） | 无 |
| 3 | `servo_pos_des_norm` | `[36 : 60]` | `24` | 4 帧（**旧→新**：`t-3, t-2, t-1, t`） | `(q_des - Q_MID) / Q_HALF`（无量纲） | 无 |
| 4 | `servo_vel_des_causal` | `[60 : 66]` | `6` | 当前帧 `t`（严格因果） | `((q_des(t) - q_des(t-1)) / 0.02) / 4.0` | `clip(-2.0, 2.0)` |
| 5 | `ee_pos_err` | `[66 : 69]` | `3` | 当前帧 `t` | `p_ee_des(t) - p_ee_meas(t)`（**米 m**，底座系 XYZ） | 无 |
| 6 | `ee_ori_err` | `[69 : 72]` | `3` | 当前帧 `t` | 轴角旋转误差 $\theta \cdot \hat{u}$（**弧度 rad**，见 §4.4） | 无 |
| 7 | `actions` | `[72 : 96]` | `24` | 4 帧（**旧→新**：`a(t-4), a(t-3), a(t-2), a(t-1)`） | 上 4 步已下发的**残差动作** $a \in [-1, 1]$ | `[-1.0, 1.0]` |

> **总维度验证**：`24 + 6 + 6 + 24 + 6 + 3 + 3 + 24 = 96`。

---

### 4.2 历史缓冲区排布与首帧初始化规则（极其重要）

所有 `history_length = 4` 的字段均按 **时间从旧到新（oldest → newest）** 展平为 24 维：

```text
servo_pos_norm     [0:24]  = [ q_norm(t-3) | q_norm(t-2) | q_norm(t-1) | q_norm(t) ]
                              [0:6]         [6:12]        [12:18]       [18:24]

servo_pos_des_norm [36:60] = [ qd_n(t-3)   | qd_n(t-2)   | qd_n(t-1)   | qd_n(t)   ]
                              [36:42]       [42:48]       [48:54]       [54:60]

actions            [72:96] = [ a(t-4)      | a(t-3)      | a(t-2)      | a(t-1)    ]
                              [72:78]       [78:84]       [84:90]       [90:96]
```

**首帧 `t = 0`（启动/切换新轨迹 reset 时）冷启动填充规则**（与 `mjlab` `CircularBuffer` 完全一致）：
1. `q_hist` 的 4 个槽位全部填为 `q_norm(0)`；
2. `q_des_hist` 的 4 个槽位全部填为 `q_des_norm(0)`；
3. `actions_hist` 的 4 个槽位全部填为 `0.0`（6 维零向量 × 4）；
4. `servo_vel_fd(0)` 与 `servo_vel_des_causal(0)` 均为 `0.0`（即 `prev_q = q_meas(0)`，`prev_q_des = q_des(0)`）。

> **防坑提醒**：`actions [72:96]` 填的是**归一化残差动作 `a ∈ [-1, 1]`**，**不是**绝对目标角度 `q_cmd_rad`，也**不是**度数！  
> 另外在 `policy_abs_rad.onnx` 内部，模型固定从 `obs[:, 54:60]` 读取当前帧 `q_des_norm(t)`，因此 `servo_pos_des_norm` 的旧→新顺序绝对不能反。

---

### 4.3 末端位姿正运动学（FK）参数（用于计算 `ee_pos_err` 与 `ee_ori_err`）

部署端每步需要根据当前读取的 5 轴关节弧度 `q_meas[:5]` 与目标关节弧度 `q_des[:5]` 分别做一次轻量正运动学（或如果上游轨迹规划器已直接提供 `ee_pos_des, ee_quat_des`，则只需对 `q_meas[:5]` 做一次 FK），得到底座坐标系下的末端位置 `p_ee (3,)`（单位：米）与姿态四元数 `quat_ee (4,)`（顺序 **`[w, x, y, z]`**）。

以下连杆变换参数**直接提取自 `mujoco_sim/dofbot.xml`**（误差 `< 1e-6 m`），顺序连乘 `T = T_base @ T_link1(q1) @ T_link2(q2) @ T_link3(q3) @ T_link4(q4) @ T_link5(q5) @ T_ee` 即可（所有关节均绕局部 Z 轴 `[0, 0, 1]` 旋转）：

| 环节 | 父级偏移 `pos = [x, y, z]` (m) | 固定姿态 `quat = [w, x, y, z]` | 关节旋转（绕局部 Z 轴） |
|---|---|---|---|
| `base_link` | `[0.0, 0.0, 0.0005]` | `[1.0, 0.0, 0.0, 0.0]` | 无 |
| `link1` | `[0.0, 0.0, 0.06605]` | `[0.999985, -0.005402, 0.0, 0.0]` | `Rz(q[0])` (`joint1`) |
| `link2` | `[0.0, -0.000319, 0.04145]` | `[0.707105, 0.0, 0.707108, 0.0]` | `Rz(q[1])` (`joint2`) |
| `link3` | `[-0.08285, 0.0, 0.0]` | `[1.0, 0.0, 0.0, 0.0]` | `Rz(q[2])` (`joint3`) |
| `link4` | `[-0.08285, 0.0, 0.0]` | `[0.999991, 0.0, 0.0, 0.004154]` | `Rz(q[3])` (`joint4`) |
| `link5` | `[-0.07385, -0.001, 0.0]` | `[0.707388, 0.0, -0.706825, 0.0]` | `Rz(q[4])` (`joint5`) |
| `ee_site` | `[0.0, 0.0, 0.0875]` | `[1.0, 0.0, 0.0, 0.0]` | 无（末端点） |

> 注意：`S6` 夹爪开合不影响 `ee_site` 位姿，FK 只依赖前 5 轴 `q[:5]`。

---

### 4.4 四元数姿态误差 `ee_ori_err` 精确公式

记当前末端四元数为 $q_{\text{curr}} = [w_1, x_1, y_1, z_1]$，目标末端四元数为 $q_{\text{des}} = [w_2, x_2, y_2, z_2]$（均为单位四元数，**`w` 在前**）：

1. 计算相对旋转（将当前姿态旋到目标姿态）：
   $$q_{\text{err}} = q_{\text{des}} \otimes q_{\text{curr}}^*$$
2. **最短路径半球对齐**（必做，否则 `±q` 跳变会导致输出突变）：
   $$\text{若 } q_{\text{err}, w} < 0, \quad q_{\text{err}} \leftarrow -q_{\text{err}}$$
3. 转为 3D 轴角误差向量（单位：rad）：
   $$s = \|q_{\text{err}, xyz}\|_2, \qquad \theta = 2\,\text{atan2}(s, \text{clip}(q_{\text{err}, w}, -1, 1))$$
   $$\text{ee\_ori\_err} = \begin{cases} \dfrac{\theta}{s} \cdot q_{\text{err}, xyz}, & s > 10^{-6} \\ [0, 0, 0], & s \le 10^{-6} \end{cases}$$

---

## 5. 输出后处理与真机安全护栏

假设使用 **`policy.onnx`**（推荐）：

1. 运行 ONNX 得到原始残差动作 `raw_a`（shape `(6,)`）。
2. 裁剪残差动作：
   ```python
   a_clipped = np.clip(raw_a, -1.0, 1.0)
   ```
3. 合成 6 轴绝对目标弧度并做训练硬限位裁剪：
   ```python
   q_cmd_rad = np.clip(q_des_rad + 0.45 * a_clipped, Q_LOW, Q_HIGH)
   ```
4. 转为真机舵机度数 `servo_cmd_deg`：
   ```python
   servo_cmd_deg = np.degrees(q_cmd_rad) + 90.0
   ```
5. **真机安全护栏（部署端必留接口）**：
   - **软限位裁剪**：走 `CalibrationStore.clamp_joints(servo_cmd_deg)`（对齐 `config/default_calibration.json` / `runtime_data/calibration.json` 中每台样机的实测 `soft_min` / `soft_max`，尤其保护 `S6` 在 `20°~160°` 不堵转）。
   - **单步最大变化率保护（可选急停护栏）**：50 Hz 下正常步间变化一般 `< 5°`，若单步指令跳变超过 `15°` 或读数异常（I2C 读到 `None`/超时），保持上一帧目标或触发安全急停。
   - **将 `a_clipped` 推入 `actions_hist` 队列末尾**（供下一控制周期 `t+1` 使用）。

---

## 6. 部署端最小参考实现（纯 NumPy + ONNX Runtime，无 PyTorch 依赖）

部署端可直接预留如下类接口（只需 `numpy` 与 `onnxruntime`）：

```python
from collections import deque
import numpy as np
import onnxruntime as ort

# --- 固定常量（与训练完全一致）---
DT = 0.02
DELTA_SCALE_RAD = 0.45
Q_LOW = np.array([-1.5708, -1.5708, -1.5708, -1.5708, -1.5708, -1.22173048], dtype=np.float32)
Q_HIGH = np.array([1.5708, 1.5708, 1.5708, 1.5708, 3.1416, 1.22173048], dtype=np.float32)
Q_MID = 0.5 * (Q_LOW + Q_HIGH)
Q_HALF = 0.5 * (Q_HIGH - Q_LOW)

# --- DOFBOT FK 连杆链（与 mujoco_sim/dofbot.xml 一致）---
_FK_CHAIN = [
    # (pos_xyz, quat_wxyz, joint_idx_or_None)
    (np.array([0.0, 0.0, 0.0005]),     np.array([1.0, 0.0, 0.0, 0.0]),         None),
    (np.array([0.0, 0.0, 0.06605]),    np.array([0.999985, -0.005402, 0.0, 0.0]), 0),
    (np.array([0.0, -0.000319, 0.04145]), np.array([0.707105, 0.0, 0.707108, 0.0]), 1),
    (np.array([-0.08285, 0.0, 0.0]),   np.array([1.0, 0.0, 0.0, 0.0]),            2),
    (np.array([-0.08285, 0.0, 0.0]),   np.array([0.999991, 0.0, 0.0, 0.004154]),  3),
    (np.array([-0.07385, -0.001, 0.0]), np.array([0.707388, 0.0, -0.706825, 0.0]), 4),
    (np.array([0.0, 0.0, 0.0875]),     np.array([1.0, 0.0, 0.0, 0.0]),         None),
]


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25*s, (R[2, 1]-R[1, 2])/s, (R[0, 2]-R[2, 0])/s, (R[1, 0]-R[0, 1])/s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1]-R[1, 2])/s, 0.25*s, (R[0, 1]+R[1, 0])/s, (R[0, 2]+R[2, 0])/s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2]-R[2, 0])/s, (R[0, 1]+R[1, 0])/s, 0.25*s, (R[1, 2]+R[2, 1])/s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0]-R[0, 1])/s, (R[0, 2]+R[2, 0])/s, (R[1, 2]+R[2, 1])/s, 0.25*s])
    return q / max(np.linalg.norm(q), 1e-12)


def dofbot_fk(q5_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute base-frame EE pos (m) and quat [w,x,y,z] from 5 arm joint angles (rad)."""
    p = np.zeros(3, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    for pos, quat, j_idx in _FK_CHAIN:
        p = p + R @ pos
        R = R @ _quat_to_rotmat(quat)
        if j_idx is not None:
            c, s = np.cos(float(q5_rad[j_idx])), np.sin(float(q5_rad[j_idx]))
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R = R @ Rz
    return p.astype(np.float32), _rotmat_to_quat_wxyz(R).astype(np.float32)


def quat_error_axis_angle(q_curr: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    """3D axis-angle rotation error taking q_curr -> q_des (rad), quaternions in [w,x,y,z]."""
    w1, x1, y1, z1 = q_des
    w2, x2, y2, z2 = q_curr[0], -q_curr[1], -q_curr[2], -q_curr[3]  # conj(q_curr)
    qe = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)
    if qe[0] < 0.0:
        qe = -qe
    sin_half = float(np.linalg.norm(qe[1:4]))
    if sin_half < 1e-6:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * np.arctan2(sin_half, np.clip(qe[0], -1.0, 1.0))
    return (qe[1:4] * (angle / sin_half)).astype(np.float32)


class DofbotOnnxController:
    """50 Hz closed-loop DOFBOT trajectory tracking controller using policy.onnx."""

    def __init__(self, onnx_path: str, dt: float = DT) -> None:
        self.dt = float(dt)
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self._initialized = False
        self._q_hist = deque(maxlen=4)
        self._qdes_hist = deque(maxlen=4)
        self._act_hist = deque(maxlen=4)
        self._prev_q = np.zeros(6, dtype=np.float32)
        self._prev_qdes = np.zeros(6, dtype=np.float32)

    def reset(self) -> None:
        self._initialized = False
        self._q_hist.clear()
        self._qdes_hist.clear()
        self._act_hist.clear()

    def step(
        self,
        servo_meas_deg: np.ndarray,   # (6,) 当前真机舵机读数 [S1..S6 deg]
        servo_des_deg: np.ndarray,    # (6,) 当前时刻目标舵机角 [S1..S6 deg]
    ) -> np.ndarray:
        """Return next 6-DOF absolute target servo angles [S1..S6 deg]."""
        q_meas = np.radians(np.asarray(servo_meas_deg, dtype=np.float32) - 90.0)
        q_des = np.radians(np.asarray(servo_des_deg, dtype=np.float32) - 90.0)
        q_norm = (q_meas - Q_MID) / Q_HALF
        qdes_norm = (q_des - Q_MID) / Q_HALF

        if not self._initialized:
            for _ in range(4):
                self._q_hist.append(q_norm.copy())
                self._qdes_hist.append(qdes_norm.copy())
                self._act_hist.append(np.zeros(6, dtype=np.float32))
            self._prev_q = q_meas.copy()
            self._prev_qdes = q_des.copy()
            self._initialized = True
        else:
            self._q_hist.append(q_norm.copy())
            self._qdes_hist.append(qdes_norm.copy())

        # Strictly causal finite-difference velocities
        qd_fd = np.clip(((q_meas - self._prev_q) / self.dt) / 4.0, -3.0, 3.0)
        qd_des_causal = np.clip(((q_des - self._prev_qdes) / self.dt) / 4.0, -2.0, 2.0)
        self._prev_q = q_meas.copy()
        self._prev_qdes = q_des.copy()

        # Joint error & FK-based EE pose error
        q_err = q_des - q_meas
        ee_p_curr, ee_q_curr = dofbot_fk(q_meas[:5])
        ee_p_des, ee_q_des = dofbot_fk(q_des[:5])
        ee_pos_err = ee_p_des - ee_p_curr
        ee_ori_err = quat_error_axis_angle(ee_q_curr, ee_q_des)

        # Assemble exact 96-dim observation vector (oldest -> newest for all histories)
        obs = np.concatenate([
            np.concatenate(list(self._q_hist)),      # [0:24]
            qd_fd,                                   # [24:30]
            q_err,                                   # [30:36]
            np.concatenate(list(self._qdes_hist)),   # [36:60]
            qd_des_causal,                           # [60:66]
            ee_pos_err,                              # [66:69]
            ee_ori_err,                              # [69:72]
            np.concatenate(list(self._act_hist)),    # [72:96]
        ]).astype(np.float32)[None, :]               # shape: (1, 96)

        raw_action = self.sess.run([self.out_name], {self.in_name: obs})[0][0]
        a_clipped = np.clip(raw_action, -1.0, 1.0)
        self._act_hist.append(a_clipped.copy())

        q_cmd_rad = np.clip(q_des + DELTA_SCALE_RAD * a_clipped, Q_LOW, Q_HIGH)
        servo_cmd_deg = np.degrees(q_cmd_rad) + 90.0
        return servo_cmd_deg.astype(np.float32)
```

---

## 7. 执行器数据采集、存储规范与 Sim-to-Real 误差比对

为了把真机运行数据与仿真评测结果（`rl/logs/rsl_rl/dofbot_track/<run>/eval/.../trajectories/*.npz`）做 **1 对 1 逐帧对齐比对**、定量分析 Sim-to-Real Gap 及反推真机真实控制延迟，部署端应遵循以下采集与落盘规范。

### 7.1 采集原则（适配 `arm_controller/driver.py`）

1. **闭环期间暂停后台轮询线程**：`DofbotDriver` 默认带有 `poll_interval=0.12 s` 的后台 `_poller` 线程会抢占 `self._lock` 和 I2C 总线；进入 50 Hz 闭环控制前应停止/暂停后台轮询，由控制主线程独占执行同步周期：
   ```text
   t_loop_start -> [1] I2C 读 6 轴 raw_pos & angle -> t_read_end
                -> [2] FK + 拼 96 维 obs + ONNX 推理 -> t_infer_end
                -> [3] 软限位裁剪 + I2C 批量下发 0x1E/0x1D -> t_write_end
                -> [4] 写入内存数组 (严禁循环内写磁盘！)
                -> sleep 至下一个 20 ms 节拍
   ```
2. **禁止在 50 Hz 循环内写文件或高频 `print`**：先预分配 NumPy 内存数组（一条 6 秒 / 300 步轨迹全部字段仅占 `< 150 KB` 内存），**轨迹播完停车后再一次性 `np.savez_compressed` 落盘**。
3. **I2C 读数容错与标记**：若某帧某个舵机 I2C 读数返回 `None`（校验失败或超时），控制侧沿用该轴上一帧有效角度，同时在日志中把 `read_valid[step, j] = False`、`raw_pos_meas[step, j] = -1`，方便事后区分“真机跟踪误差”与“I2C 丢包”。
4. **注意 `move_all` 的最小时间钳位**：当前 `driver.py` 中 `move_all()` 有 `max(50, time_ms)` 限制；50 Hz 闭环建议在驱动层新增实时下发接口（允许 `time_ms=20`），并在日志中如实记录本次使用的 `move_time_ms`。

---

### 7.2 推荐存储目录结构（与仿真 `eval/` 1:1 对称）

```text
real_logs/<YYYY-MM-DD_HH-MM-SS>_<policy_tag>_<mode>/
├── meta.json                               # 全局测试元信息（策略文件、控制器类型、校准快照、供电电压、硬件版本）
├── summary.csv                             # 本次真机测试各条轨迹误差汇总（列名与仿真 per_trajectory.csv 对齐）
└── trajectories/
    ├── val_00_id011_single_sine.npz        # 文件名与仿真 eval/.../trajectories/ 完全一致，便于按文件名自动配对
    ├── val_01_id016_single_step.npz
    └── ...
```

- `<mode>` 建议区分：`ppo`（RL 闭环）与 `open_loop`（直接下发 `q_des_deg` 作为真机对照基线，强烈建议同一条轨迹跑一遍开环 + 一遍 PPO）。

---

### 7.3 单条轨迹 `.npz` 字段规范（与仿真完全对齐 + 硬件诊断字段）

#### A. 与仿真 `.npz` **同名同 shape 同单位**的核心比对字段（必存）

| 字段名 | Shape | Dtype | 单位 / 含义 | 与仿真对比用途 |
|---|---|---|---|---|
| `val_idx` | `()` | `int32` | 验证集序号 `0..22`（自定义轨迹记 `-1`） | 自动配对 |
| `dataset_id` | `()` | `int32` | 数据集原始编号 `0..199` | 自动配对 |
| `category` | `()` | `str` | 轨迹类别名（如 `multi_pick_place_like`） | 分类统计 |
| `t` | `(T,)` | `float32` | 名义轨迹时间 `step * 0.02`（s） | 时间轴对齐 |
| `q_des_deg` | `(T, 6)` | `float32` | 参考目标舵机角 `[S1..S6]`（deg） | 参考真值 |
| `q_actual_deg` | `(T, 6)` | `float32` | 真机实测舵机角 `[S1..S6]`（deg） | 实机关节响应 |
| `q_cmd_deg` | `(T, 6)` | `float32` | 策略计算并经限位后实际下发的目标角（deg） | 对比策略指令 |
| `q_des_rad` | `(T, 6)` | `float32` | `deg2rad(q_des_deg - 90.0)` | 弧度对齐 |
| `q_actual_rad` | `(T, 6)` | `float32` | `deg2rad(q_actual_deg - 90.0)` | 弧度对齐 |
| `q_cmd_rad` | `(T, 6)` | `float32` | `deg2rad(q_cmd_deg - 90.0)` | 弧度对齐 |
| `ee_pos_des` | `(T, 3)` | `float32` | 目标末端位置（m，底座系 FK） | 末端对比 |
| `ee_pos_actual` | `(T, 3)` | `float32` | 实测末端位置（m，由 `q_actual_rad[:5]` FK 计算） | 末端对比 |
| `ee_quat_des` | `(T, 4)` | `float32` | 目标末端四元数 `[w, x, y, z]` | 姿态对比 |
| `ee_quat_actual` | `(T, 4)` | `float32` | 实测末端四元数 `[w, x, y, z]` | 姿态对比 |
| `joint_err_deg` | `(T, 6)` | `float32` | `abs(q_des_deg - q_actual_deg)` | 逐关节误差 |
| `ee_err_mm` | `(T,)` | `float32` | `norm(ee_pos_des - ee_pos_actual) * 1000` | 末端 3D 误差 |
| `ori_err_deg` | `(T,)` | `float32` | 末端姿态角误差（deg） | 姿态误差 |

#### B. 真机执行器与时序诊断字段（用于定位 Sim-to-Real 差异来源，强烈建议必存）

| 字段名 | Shape | Dtype | 单位 / 含义 | 诊断用途 |
|---|---|---|---|---|
| `raw_action` | `(T, 6)` | `float32` | ONNX 裁剪后的残差动作 $a_t \in [-1, 1]$ | 检查策略是否饱和/抖动 |
| `raw_pos_meas` | `(T, 6)` | `int32` | I2C 原始 16-bit 编码器计数（无效记 `-1`） | 检查量化台阶与跳变 |
| `raw_pos_cmd` | `(T, 6)` | `int32` | 实际写入 `0x1D` 寄存器的 16-bit 目标计数 | 精确复现发给舵机的指令 |
| `read_valid` | `(T, 6)` | `bool` | 每轴本帧 I2C 读数是否有效 | 统计通信丢包率 |
| `clamped_flag` | `(T,)` | `bool` | 本帧输出是否触发了软限位裁剪 | 排查是否撞软限位 |
| `t_wall_s` | `(T,)` | `float64` | 相对起步的单调时钟 `perf_counter() - t0`（s） | 检查真实时间漂移 |
| `loop_dt_ms` | `(T,)` | `float32` | 相邻两帧真实周期（ms，理想 `20.0`） | 检查 50 Hz 节拍抖动 |
| `t_read_ms` | `(T,)` | `float32` | 单帧 6 轴 I2C 读取耗时（ms） | 定位总线瓶颈 |
| `t_infer_ms` | `(T,)` | `float32` | 单帧 FK + ONNX 推理耗时（ms） | 监控计算耗时 |
| `t_write_ms` | `(T,)` | `float32` | 单帧 I2C 写 `0x1E/0x1D` 耗时（ms） | 监控下发耗时 |
| `move_time_ms` | `()` | `int32` | 下发给舵机的插补时间参数（ms） | 标定指令滞后 |

> 注：DOFBOT 现有 I2C 寄存器（`0x31..0x36`）只提供位置计数，不回传电流/力矩；若后续使用支持电流/电压/温度回传的总线舵机协议，可额外追加 `servo_load (T, 6)`、`servo_voltage (T, 6)`、`servo_temp (T, 6)` 字段。

---

### 7.4 `meta.json` 建议字段

```json
{
  "run_time": "2026-12-17_10-30-00",
  "controller_type": "ppo_onnx",
  "policy_file": "2026-12-16_21-58-37_ppo_sim2real_v2/policy.onnx",
  "hardware_version": "0.20",
  "supply_voltage_v": 7.4,
  "control_hz": 50.0,
  "move_time_ms": 20,
  "calibration_snapshot": {
    "soft_min": [0, 15, 10, 10, 0, 20],
    "soft_max": [180, 165, 170, 170, 270, 160],
    "home": [90, 90, 90, 90, 90, 90]
  },
  "notes": "7.4V 满电，桌面固定底座"
}
```

---

### 7.5 内存采集器最小参考代码（直接挂载到控制循环）

```python
from pathlib import Path
import numpy as np


class RealTrajectoryLogger:
    """Zero-disk-IO in-memory logger for 50 Hz DOFBOT closed-loop control."""

    def __init__(self, max_steps: int = 300) -> None:
        self.max_steps = int(max_steps)
        self.n = 0
        self.t = np.zeros(max_steps, dtype=np.float32)
        self.t_wall_s = np.zeros(max_steps, dtype=np.float64)
        self.loop_dt_ms = np.zeros(max_steps, dtype=np.float32)
        self.t_read_ms = np.zeros(max_steps, dtype=np.float32)
        self.t_infer_ms = np.zeros(max_steps, dtype=np.float32)
        self.t_write_ms = np.zeros(max_steps, dtype=np.float32)

        self.q_des_deg = np.zeros((max_steps, 6), dtype=np.float32)
        self.q_actual_deg = np.zeros((max_steps, 6), dtype=np.float32)
        self.q_cmd_deg = np.zeros((max_steps, 6), dtype=np.float32)
        self.raw_action = np.zeros((max_steps, 6), dtype=np.float32)
        self.raw_pos_meas = np.full((max_steps, 6), -1, dtype=np.int32)
        self.raw_pos_cmd = np.zeros((max_steps, 6), dtype=np.int32)
        self.read_valid = np.zeros((max_steps, 6), dtype=bool)
        self.clamped_flag = np.zeros(max_steps, dtype=bool)

        self.ee_pos_des = np.zeros((max_steps, 3), dtype=np.float32)
        self.ee_pos_actual = np.zeros((max_steps, 3), dtype=np.float32)
        self.ee_quat_des = np.zeros((max_steps, 4), dtype=np.float32)
        self.ee_quat_actual = np.zeros((max_steps, 4), dtype=np.float32)
        self.ori_err_deg = np.zeros(max_steps, dtype=np.float32)

    def record(self, **kwargs) -> None:
        if self.n >= self.max_steps:
            return
        k = self.n
        for key, val in kwargs.items():
            getattr(self, key)[k] = val
        self.n += 1

    def save(
        self,
        save_path: str | Path,
        val_idx: int,
        dataset_id: int,
        category: str,
        move_time_ms: int,
    ) -> Path:
        m = self.n
        q_des_deg = self.q_des_deg[:m]
        q_act_deg = self.q_actual_deg[:m]
        q_cmd_deg = self.q_cmd_deg[:m]
        joint_err_deg = np.abs(q_des_deg - q_act_deg)
        ee_err_mm = np.linalg.norm(self.ee_pos_des[:m] - self.ee_pos_actual[:m], axis=-1) * 1000.0

        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            val_idx=np.int32(val_idx),
            dataset_id=np.int32(dataset_id),
            category=str(category),
            move_time_ms=np.int32(move_time_ms),
            t=self.t[:m],
            t_wall_s=self.t_wall_s[:m],
            loop_dt_ms=self.loop_dt_ms[:m],
            t_read_ms=self.t_read_ms[:m],
            t_infer_ms=self.t_infer_ms[:m],
            t_write_ms=self.t_write_ms[:m],
            q_des_deg=q_des_deg,
            q_actual_deg=q_act_deg,
            q_cmd_deg=q_cmd_deg,
            q_des_rad=np.radians(q_des_deg - 90.0).astype(np.float32),
            q_actual_rad=np.radians(q_act_deg - 90.0).astype(np.float32),
            q_cmd_rad=np.radians(q_cmd_deg - 90.0).astype(np.float32),
            raw_action=self.raw_action[:m],
            raw_pos_meas=self.raw_pos_meas[:m],
            raw_pos_cmd=self.raw_pos_cmd[:m],
            read_valid=self.read_valid[:m],
            clamped_flag=self.clamped_flag[:m],
            ee_pos_des=self.ee_pos_des[:m],
            ee_pos_actual=self.ee_pos_actual[:m],
            ee_quat_des=self.ee_quat_des[:m],
            ee_quat_actual=self.ee_quat_actual[:m],
            joint_err_deg=joint_err_deg.astype(np.float32),
            ee_err_mm=ee_err_mm.astype(np.float32),
            ori_err_deg=self.ori_err_deg[:m],
        )
        return out
```

---

### 7.6 仿真 vs 真机误差比对要点

采集完同名 `.npz` 后，可直接加载 `sim = np.load(".../eval/.../trajectories/val_00_id011_single_sine.npz")` 与 `real = np.load(".../real_logs/.../trajectories/val_00_id011_single_sine.npz")` 对比 4 项核心指标：

1. **跟踪精度对比**：对比 `real["joint_err_deg"].mean(axis=0)` vs `sim["joint_err_deg"].mean(axis=0)`（各轴 MAE）以及 `real["ee_err_mm"].mean()` vs `sim["ee_err_mm"].mean()`。
2. **Sim-to-Real 响应一致性（动作-状态残差）**：直接计算 `|real["q_actual_deg"] - sim["q_actual_deg"]|` 和 `|real["q_cmd_deg"] - sim["q_cmd_deg"]|`，判断差异来自**物理动力学建模偏差**（如重力下垂、阻尼、摩擦）还是**控制指令偏差**。
3. **真机实际有效延迟标定**：对真机开环（`q_cmd_deg == q_des_deg`）录制数据中主运动关节的 `q_cmd_deg(t)` 与 `q_actual_deg(t)` 做互相关（cross-correlation），即可直接测出真机真实端到端延迟 $\hat{\tau}_{\text{real}}$（ms），进而与仿真延迟扫描表（`0 / 40 / 80 / 120 ms`）对标，必要时回填微调 `dofbot.xml` 的 `kp / kv / damping` 与延迟域随机化区间。
4. **控制周期与通信健康度**：检查 `loop_dt_ms` 的均值与 P99（是否稳定在 `20 ms` 附近）以及 `(~read_valid).mean()`（I2C 丢包率应 `< 1%`）。

---

## 8. 上真机前必做 4 步核验清单

1. **离线回放一致性校验**：用 `eval/model_1999_val_delay80ms/trajectories/val_00_id011_single_sine.npz` 里的 `q_actual_deg` 和 `q_des_deg` 喂给部署端的 `DofbotOnnxController.step()`，核对输出 `servo_cmd_deg` 与录制文件中的 `q_cmd_deg` 最大误差应 `< 0.05°`（确认拼接顺序、FK、四元数符号完全无误）。
2. **真机单轴正方向核对**：实机通电先用小幅度（±10°）逐轴点动 `S1..S6`，确认每个关节角度增大时运动方向与 `mujoco_sim/dofbot.xml` 一致（特别是 `S2/S3/S4` 与 `driver.py` 中的 `INVERTED_JOINTS` 以及 `S6` 的 `20° 开 / 160° 闭`）。
3. **平滑入轨（Pre-positioning）**：开始跟踪任意一条轨迹前，先用低速点到点运动（如 `move_time_ms=1000`）把机械臂平稳移动到该轨迹起点 `servo_des_deg[0]`，待到位后再调用 `controller.reset()` 启动 50 Hz 闭环控制。
4. **先跑开环再跑 PPO 闭环**：每条测试轨迹先用同一套 `RealTrajectoryLogger` 跑一遍开环基线（`q_cmd_deg = q_des_deg`）确认真机不限位、不超速、I2C 通信稳定，再切入 `DofbotOnnxController` 闭环采集并做 Sim-to-Real 对比。
