# Gen3 跟随模块

该模块将七轴 Kinova Gen3 末端相机的 RGB-D 观测转换为基座坐标系下的物体位姿。推理进程发布位姿，控制进程读取机械臂反馈、计算目标并在 `--execute` 启用后发送 `SendTwistCommand`。参见 [核心链路与参数体系](../docs/handoff/ARCHITECTURE.md) · [设备网络](../docs/handoff/NETWORK.md) · [DGX Spark 部署状态](../docs/handoff/DGX_SPARK.md)。

## 统一参数配置

核心配置文件位于 [config/follow_config.json](config/follow_config.json)，由 [config.py](config.py) 统一加载与校验：

- **速度/加速度默认遵循机械臂固件**：`linear_speed_limit_m_s`、`angular_speed_limit_deg_s` 默认为 `null`，启动时直接读取机械臂的 `CARTESIAN_JOYSTICK` 软限位；如需在调试期额外限速，可在配置文件或命令行（`--speed-mm-s` / `--angular-deg-s`）中显式传入。
- **工件模型自动解析**：`object.mesh` 与 `object.mesh_scale` 配置目标 CAD 模型，自动读取 STL/OBJ 包围盒和中心点；不再硬编码特定零件、特定夹爪质量或特定固件小版本号。
- **最简直白跟随基线**：已移除原 Demo 中的关节二次降速、静止锁定、旋转滤波、30–90 cm/85% 视野边界制动等非必要保护层，只保留退出/暂停必发 `Stop()`、故障位（`fault_bank`）阻断、数值合法性与超时检查。

## Linux 入口（DGX Spark）

在仓库根目录使用 `run_linux.py`（自动按 `.venv-control` / `.venv` 双环境分发）：

```bash
python3 run_linux.py check
python3 run_linux.py test
python3 run_linux.py follow-demo --simulate
python3 run_linux.py follow-demo --execute     # 终端 A：T 示教，G 启动，P 暂停，R 等待新视觉会话，Q 退出
python3 run_linux.py pose --publish-pose       # 终端 B：RGB-D 取流与位姿发布
```

## 代码入口

| 文件 | 职责 |
|---|---|
| `config.py`、`config/follow_config.json` | 统一配置加载、STL/OBJ 几何自动解析、机械臂固件限值读取与软件覆盖合成 |
| `rgbd.py`、`alignment.py`、`camera.py`、`depth.py` | UDP RTSP 彩色/深度取流、时间配对与深度重投影 |
| `follow_demo.py`、`follow_state.py`、`follow_core.py` | Kortex 会话、按键交互、状态机、坐标变换与最简 P 速度控制 |
| `motion_test.py`、`motion_trial.py` | 单轴运动测试、机械臂配置与反馈检查、`Stop()` 封装 |
| `follow_preview.py`、`preview_state.py` | 只读目标预览与反馈时间戳插值 |
| `follow_offline.py` | 无硬件离线闭环仿真 |
| `read_state.py`、`diagnose_warning.py`、`probe.py` | 设备状态/标定读取、告警诊断与连通性探测 |
| `platform_io.py` | 跨平台单键输入（Windows `msvcrt` / POSIX `termios`） |
