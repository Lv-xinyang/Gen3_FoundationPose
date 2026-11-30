# Kinova Gen3 + FoundationPose 6D 跟随控制（DGX Spark / Linux）

基于 **FoundationPose**（6D 物体位姿估计）与 **Kinova Gen3 7-DOF 眼在手上（Eye-in-Hand）视觉机械臂** 的实时跟随系统，面向 **NVIDIA DGX Spark（GB10 / Linux aarch64）** 设计。

## 核心能力

- **零训练任意位置冷启动与自动重定位**：支持无人工选框冷启动（`--detector cad` 零额外依赖 / `--detector sam` FastSAM+SAM2 + DINOv2 CNOS 路线 / `--detector yolo`），物体移出视野或丢失后从任意位置、任意角度重新入镜即可自动锁回并恢复跟踪；保留 `M` 键随时手动选框兜底。
- **7 轴约束 QP 微分逆解与防死区安全包络**：直接使用 `SendJointSpeedsCommand`，结合动力学制动速度包络、规划前可达性预检（混合策略：明显不可达原地平滑停等、轻度擦边沿安全面贴滑）、零空间主动避限位/避奇异，完整保留机械臂固件原生保护。
- **低抖动滤波与异常容错**：SE(3) One-Euro 速度自适应滤波（零死区偏差）+ 曝光延迟补偿 + 半遮挡/对称翻转多帧防跳变门控 + 相机 RTSP 与机械臂 RPC 瞬断容错。
- **透明化单一配置体系**：所有软件参数集中在 [follow_config.json](gen3/config/follow_config.json)；速度上限默认 `null`，直接读取并遵循机械臂固件 `soft_limits`。

## 快速开始（DGX Spark）

在仓库根目录通过 [run_linux.py](run_linux.py) 启动（自动分发到 `.venv-control` 与 `.venv` 双环境）：

```bash
# 1. 离线自检与回归测试（不连接机械臂）
python3 run_linux.py check
python3 run_linux.py test
python3 run_linux.py follow --simulate

# 2. 首次或更换环境后读取机械臂状态与相机标定
python3 run_linux.py read-state

# 3. 双终端运行（先启终端 A，再启终端 B）
# 终端 A（控制端；加 --execute 才下发真实运动指令）
python3 run_linux.py follow --execute

# 终端 B（视觉端；默认 --detector cad 零依赖冷启动，也可选 sam / yolo）
python3 run_linux.py pose --publish-pose
# 或使用 FastSAM + DINOv2（首次需先执行 python3 run_linux.py setup-sam）
python3 run_linux.py pose --publish-pose --detector sam --detector-model FastSAM-s.pt --descriptor dinov2
```

控制终端快捷键：`T` 示教相对位姿 · `G` 开始/恢复跟随 · `P`/`Space` 暂停 · `R` 重置视觉会话（保留示教）· `Q`/`Esc` 退出。

## 目录结构

```text
run_linux.py                 # DGX Spark 统一入口（自动调度控制/视觉双虚拟环境）
SR300_step_target_M4.stl     # 当前默认测试工件 CAD 模型
docs/
  ARCHITECTURE.md            # 系统架构、控制算法与参数体系说明
  RUNBOOK.md                 # DGX Spark 环境配置、网络、操作与排障手册
gen3/                        # 机械臂控制、运动学、相机取流与回归测试
  config.py                  # 配置加载、STL/OBJ 自动几何解析、固件限值合成
  config/follow_config.json  # 唯一参数配置文件
  follower.py                # 7 轴跟随主入口（Gen3RobotClient / FollowerSession）
  follow_controller.py       # 跟随状态机（FollowController）
  geometry_control.py        # SE(3) 几何变换与笛卡尔速度整形
  kinematics.py              # 7 轴运动学、可达性预检、SafeQPIKSolver
  pose_filter.py             # SE(3) One-Euro 滤波与多帧跳变门控
  rgbd.py / camera.py / depth.py / alignment.py  # UDP RTSP 取流与 RGB-D 对齐
  offline_sim.py             # 7 轴无硬件闭环仿真
  tests/                     # 全量离线单元测试（126 项）
upstream/                    # FoundationPose CUDA 推理与视觉重定位
  run_vision.py              # 视觉推理主入口
  live_runner.py             # 异步视觉流水线与统一冷启动/跟踪主循环
  relocalizer.py             # TrackingStateMachine（丢失检测、重定位与抗翻转）
  object_detector.py         # 可插拔 2D 检测器（CAD / SAM+CAD / YOLO / 外观）
  cad_templates.py           # 42 视角 CAD 模板渲染与 DINOv2 / 几何匹配
  tracking_monitor.py        # CAD 表面深度一致性与遮挡监测
  pose_output.py             # 位姿/丢失状态原子发布
  rgbd_stream.py             # 本地回环 RGB-D 流客户端（指数退避重连）
tools/
  spark_readonly_smoke.sh    # DGX Spark 只读硬件冒烟测试脚本
```

## 文档与许可

- [系统架构与控制算法](docs/ARCHITECTURE.md)
- [DGX Spark 部署与运行手册](docs/RUNBOOK.md)
- 位姿估计基于 [NVIDIA FoundationPose](https://github.com/NVlabs/FoundationPose)，完整保留 [LICENSE](LICENSE)、[NOTICE.md](NOTICE.md) 及 `gen3/third_party/` 第三方声明。
