# DOFBOT 机械臂 Web 上位机 & 数据采集工程

本工程用于在本机编写代码并同步部署到远程 Jetson Nano（`jetson:/home/jetson/arm`），通过 Web 浏览器完成机械臂的**零点探索、安全软限位标定、点位管理、实时画面监控**，并为后续的**机械臂数据采集与轨迹优化**提供统一的底层驱动基础。

## 目录结构

```text
arm/
├── arm_controller/          # 线程安全 Arm_Lib 底层驱动 + 标定/软限位持久化
│   ├── driver.py
│   └── calibration.py
├── server/                  # Jetson 端 Tornado Web/WebSocket/REST/MJPEG 服务
│   ├── app.py
│   └── camera.py
├── web/                     # 零外部依赖 Web 上位机控制台 + WebGL 3D URDF 实时视图
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── urdf_viewer.js
├── assets/                  # DOFBOT URDF 与 STL 3D 模型（供左侧 3D 实时状态窗口渲染）
│   ├── urdf/dofbot.urdf
│   └── meshes/*.STL
├── collector/               # 预留：数据采集与优化模块
├── config/
│   └── default_calibration.json
├── runtime_data/            # 远程运行时数据（标定/点位/日志/采集数据，sync 时受保护不被覆盖）
└── scripts/
    ├── sync.sh              # 仅同步代码到 jetson:~/arm
    ├── deploy.sh            # 同步代码 + 重启 Jetson 端 Web 服务 + 健康检查
    ├── remote_ctl.sh        # 远程启停/状态/日志管理
    ├── pull_data.sh         # 从 jetson 拉取 runtime_data/ 到本机
    └── run_server.sh        # Jetson 本地进程管理脚本
```

## 快速使用（在本机执行）

```bash
# 1. 一键同步代码并部署重启 Jetson 端 Web 上位机（默认端口 8090）
./scripts/deploy.sh

# 2. 仅同步代码（不重启服务，且保留远程 runtime_data/ 下的标定和采集数据）
./scripts/sync.sh

# 3. 查看远程服务状态 / 日志 / 启停
./scripts/remote_ctl.sh status
./scripts/remote_ctl.sh logs
./scripts/remote_ctl.sh stop
./scripts/remote_ctl.sh start

# 4. 将 Jetson 上标定好的配置和后续采集的数据拉回本机
./scripts/pull_data.sh
```

部署完成后，在浏览器打开：
`http://192.168.20.80:8090`

## 安全标定建议流程

1. 打开页面后，服务**默认只读、不会自动驱动机械臂**。
2. 点击顶部红色 **「🔓 紧急卸力 / 自由拖动 [Esc]」**，释放 6 个舵机扭矩（此时所有驱动按钮自动禁用防误触）。
3. 用手轻缓掰动每个关节到理想零位与安全边界，页面会实时刷新当前角度与**实测极值条**。
4. 在对应关节卡片中点击 **「当前→Min」「当前→Max」「当前→Home」** 或 **「套用实测范围」**，标定会自动持久化到 `jetson:~/arm/runtime_data/calibration.json`。
5. 点击 **「🔒 开启扭矩(锁当前位)」**（自动先同步当前物理角度再上锁，防止跳变），即可通过 `-1°/+1°/-5°/+5°` 步进或滑块安全测试运动。
