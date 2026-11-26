# Gen3 跟随模块

该模块将七轴 Kinova Gen3 末端相机的 RGB-D 观测转换为基座坐标系下的物体位姿。Windows 上的推理进程发布位姿，控制进程读取机械臂反馈、计算目标并在启用后发送速度指令。[安装与两终端操作](../docs/handoff/RUNBOOK.md) · [设备网络](../docs/handoff/NETWORK.md) · [坐标与控制](../docs/handoff/ARCHITECTURE.md)

在仓库根目录用 PowerShell 运行 `.\run_gen3.ps1 help` 查看可用模式。完成依赖安装后，`.\run_gen3.ps1 test` 运行离线 Gen3 回归用例，`.\run_gen3.ps1 follow-demo -RunArgs @('--follow-mode','pose','--simulate')` 运行虚拟闭环。

## Linux 入口

Linux 上改用仓库根目录的 `run_linux.py`。它按两套隔离环境启动各进程：控制侧用 `.venv-control`（Kortex SDK、OpenCV、系统 GStreamer 绑定），推理侧用 `.venv`（torch 2.13 + 按 sm_121 编译的 nvdiffrast）。`python3 run_linux.py help` 列出全部模式。

截至 2026-11-26 在 DGX Spark 上已验证：`check`（四项全 PASS）、`test`（208 用例通过）、`follow-demo --follow-mode pose --simulate`（`passed=True`）。`pose`、`preview` 与各取流模式尚未在真实机械臂上运行，详见 [DGX Spark 部署状态](../docs/handoff/DGX_SPARK.md) 第 5 节。

## 跟随操作

`position` 模式跟随物体中心并保持末端朝向。`pose` 模式保持示教时的工具—物体相对位姿。T 记录当前关系，首次跟随需按 G。真实执行还须在终端 A 使用 `--execute`。P 或空格暂停，Q 或 Esc 退出。

已启用跟随时，仅距离或投影覆盖率越界会进入制动。物体回到允许范围、连续三张有效新图和各项准入条件通过后，可沿用示教关系自动恢复。手动暂停、图像过期、估计突跳或深度质量失效会取消自动恢复。还需继续跟随时，待终端 A 显示 `G ready` 后按 G。

## 代码入口

| 文件 | 职责 |
|---|---|
| `rgbd.py`、`alignment.py` | 网络取流、时间配对、深度到彩色重投影 |
| `launch_pose.ps1` | 启动 RGB-D 服务和位姿推理 |
| `follow_demo.py`、`follow_state.py` | Kortex 会话、按键、输入验证、反馈插值、控制状态和停稳确认 |
| `follow_core.py`、`orientation_filter.py`、`target_hold.py` | 坐标变换、速度计算、姿态平滑和目标保持 |
| `joint_governor.py` | 依关节反馈缩放速度并检查位置余量 |
| `follow_offline.py` | 虚拟闭环 |
| `read_state.py` | 读取设备状态、相机标定及深度单位 |
| `platform_io.py` | 跨平台单键输入（Windows `msvcrt` / POSIX `termios`）与启动命令提示 |
| `../run_linux.py` | Linux 启动器，按控制/推理两套环境分发 `run_gen3.ps1` 的各模式 |

`follow_demo.py` 复用 `motion_test.py` 的 SDK 适配、`motion_trial.py` 的反馈与 Stop 确认、`diagnose_warning.py` 的登录及 `follow_preview.py` 的输入发现和校验。名义相机安装变换与第三方代码来源分别位于 `config/` 和 `third_party/`。
