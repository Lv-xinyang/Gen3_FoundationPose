# 系统架构与核心算法

## 1. 端到端数据流

```text
Gen3 彩色/深度 RTSP (UDP 优先)
  -> gen3/rgbd.py + alignment.py: 时间配对、去畸变、深度重投影、瞬断自动重连
  -> 本机回环 HTTP RGB-D (upstream/rgbd_stream.py: 指数退避重试)
  -> upstream/run_vision.py + live_runner.py:
       - cad_templates.py: 启动时渲染 42 视角 CAD 模板 (CUDA nvdiffrast / CPU 回退)
       - object_detector.py: 可插拔候选检测 (cad / sam / yolo / auto)
       - relocalizer.py (TrackingStateMachine): 统一冷启动与重定位 + 3 层反劫持（外环深度断层 + RGB 外观 + CAD 模板审计 + 可选 SAM2 持续 2D-IoU 门控）
       - mask_tracker.py: 可选 SAM2 流式 2D 记忆分割（遮挡自动冻结 + 低 IoU 秒破劫持 + 优先重定位）
       - tracking_monitor.py: CAD 表面深度、轮廓外环断层、非遮挡区 RGB 外观与前景遮挡监测
  -> upstream/pose_output.py: 原子写入 latest_pose.json（位姿或 lost 状态）
  -> gen3/follow_controller.py (FollowController):
       - 曝光延迟补偿插值 + pose_filter.py (SE(3) One-Euro 滤波与多帧创新门控)
       - geometry_control.py: 连续加速度整形与防饱和回退（可选速度前馈）
       - kinematics.py: 规划前可达性预检 + 7 轴 SafeQPIKSolver（动力学制动包络 + 空间势垒 + 零空间避限位/奇异）
  -> gen3/follower.py (FollowerSession + Gen3RobotClient):
       - 发送 Kortex SendJointSpeedsCommand（丢失停等自动恢复 + RPC 瞬断容错 + fault_bank 硬件急停）
```

## 2. 参数体系：机械臂固件规则 vs 软件配置

所有参数统一由 [gen3/config.py](../gen3/config.py) 与 [gen3/config/follow_config.json](../gen3/config/follow_config.json) 管理：

1. **机械臂固件规则（启动时从实机读取，永不取消）**
   - 笛卡尔线/角速度默认上限读取自 `CARTESIAN_JOYSTICK` 软限位；7 轴关节速度与加速度默认上限读取自 `ANGULAR_JOYSTICK` 软限位。
   - 末端工具变换 `tool_transform` 从设备读取并直接传入 7 轴运动学模型，启动时自动与实机 `tool_pose` 做正运动学一致性核对。
   - 机械臂 `fault_bank`（严重故障）在第 1 帧立即阻断运动并停止；`warning_bank`（告警）仅记录展示。
2. **软件可调参数（`follow_config.json` / CLI）**
   - 速度上限（`linear_speed_limit_m_s`、`angular_speed_limit_deg_s`、`joint_speed_limit_deg_s`）默认均为 `null`，直接遵循机械臂固件软限位；填写更小值时在软件侧进一步限制。
   - 物体模型（`object.mesh`、`object.mesh_scale`）自动解析 STL/OBJ 包围盒与几何中心，无硬编码工件或夹爪参数。

## 3. 核心算法与容错设计

- **零训练冷启动与任意位置重定位**
  - 冷启动与丢帧重定位共用同一套经过 CAD 3D 表面深度校验的 `TrackingStateMachine`（`SEARCHING → CONFIRMING → TRACKING`），支持无人工选框、无桌面 headless 启动。
  - 三档可插拔检测器：`--detector cad`（默认，零额外依赖）、`--detector sam`（FastSAM / SAM2 + DINOv2 或几何模板匹配）、`--detector yolo`（微调 YOLO-Seg / 开放词汇 YOLOE）。
  - 内置 3D 空间假目标拒识缓存（5 s TTL）、运动容忍 `CONFIRMING` 中心重对齐及重锁后深度偏置自动重置。
- **低抖动滤波与遮挡防跳变**
  - `SE3OneEuroFilter`（`filter_min_cutoff_pos_hz: 1.0`, `filter_min_cutoff_rot_hz: 0.5`）在静止时强抑高频视觉噪声与杠杆放大、**零死区偏差**，运动时自动拉高带宽。
  - `camera_latency_s: 0.04` 补偿 RTSP 曝光至接收延迟，消除 Eye-in-Hand 闭环虚假反向耦合。
  - 视觉侧区分前景部分遮挡（`partially_occluded`，暂停更新外观模型）与目标消失，并在单帧对称翻转时自动回滚 `est.pose_last`；控制侧滤波器叠加多帧一致性创新门控（默认 `12 cm / 45°`，连续 `3` 帧自洽才切入）。
- **7 轴安全 QP-IK 与防死区体系**
  - **动力学制动速度包络**：按关节真实固件减速度（`braking_accel_scale = 0.75`）与控制延迟精确反算每个角度下允许的最大向内速度，确保高速运动时在 `limit_stop_margin_deg`（默认 `5°`）前稳稳刹停、不冲入硬件死区。
  - **规划前可达性预检（混合策略）**：校核手腕外伸球面（URDF 精确肩-腕距 `0.735 m` 留 `3.5 cm` 余量，工具无关）、基座防自碰撞柱（半径 `0.16 m`，桌面高度 `min_z_m` 默认 `null` 不限）与 6 步钳位局部 IK；目标明显不可达时平滑减速原地悬停（`HOLDING_UNREACHABLE`），回到安全区自动无冲击恢复；轻度擦边时允许沿安全边界贴滑保持视野。
  - **零空间避限位与奇异排斥**：严格投影至 $N(J) = I - J^+ J$ 主动将 J2/J4/J6 拉离限位和 J4/J6 `0°` 奇异区，不扰动末端 6D 位姿。
- **相机与机械臂连接瞬断容错**
  - 相机 RTSP 瞬断时 `rgbd.py` 清空旧帧（HTTP 返回 503）并自动重连（最多 5 次）；`rgbd_stream.py` 指数退避重试（默认 `10 s`）不崩视觉进程。
  - 机械臂 Kortex RPC 瞬时超时：1–2 周期微抖动跳过坏帧保活；持续超时安全停机并最多等待 `5 s` 恢复（恢复且无故障提示按 `G` 继续）；硬件 `fault_bank` 真故障仍第 1 帧立即急停。
