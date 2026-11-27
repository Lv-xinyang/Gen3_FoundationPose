# 核心链路与参数体系

## 数据流

```text
Gen3 color/depth RTSP (UDP)
  -> rgbd.py + alignment.py: 接收时间配对、去畸变、深度重投影
  -> 本机 HTTP 最新 RGB-D
  -> run_portable.py / live_runner.py + relocalizer.py: FoundationPose 跟踪 + 质量监测 + 丢失自动重定位
  -> surface_depth.py / depth_position.py: 可选深度修正（缺失时回退到原始位姿）
  -> pose_output.py: 位姿或 lost 状态原子写入 latest_pose.json
  -> follow_state.py: 基本有效性检查、图像时刻的机械臂反馈插值
  -> 基座系物体中心 -> 目标位姿计算 -> follow_core.py 比例速度控制
  -> follow_demo.py: Kortex SendTwistCommand（丢失时停机等待并在视觉重锁后自动恢复）
```

视觉进程和控制进程分开，GPU 推理不阻塞控制线程。默认控制周期 50 ms（可在 `gen3/config/follow_config.json` 中调整）。

## 参数体系：机械臂规则 vs 软件配置

所有运行参数集中由 [config.py](../../gen3/config.py) 与 [follow_config.json](../../gen3/config/follow_config.json) 管理，严格区分两类来源：

1. **机械臂固件规则（启动时从 Kortex 实机读取）**
   - 线速度/角速度默认上限直接读取自机械臂的 `GetAllKinematicSoftLimits`（`CARTESIAN_JOYSTICK` 模式；若不可用则回退到 `GetKinematicHardLimits`）。
   - 末端工具变换 `tool_transform` 直接从设备读取，不再写死夹爪型号、质量或固定固件版本。
   - 机械臂的 `fault_bank`（严重故障）会阻断运动；`warning_bank`（告警）仅记录并提示，不再一刀切阻断。
2. **软件可选覆盖（`follow_config.json` / 命令行参数）**
   - `linear_speed_limit_m_s`、`angular_speed_limit_deg_s` 默认为 `null`，表示**不额外叠加软件限速**，直接遵循机械臂固件软限位；仅当用户显式填写更小值时才在软件侧进一步限制。
   - `linear_accel_limit_m_s2`、`angular_accel_limit_deg_s2` 默认为 `null`，表示不在软件侧额外做加速度斜坡裁剪。
   - `depth_range_m`、`min_visible_box_fraction`、`min_depth_support_samples` 默认均为 `null`（不启用人为距离/视野裁剪停机），仅检查物体在相机前方（`z > 0`）。
   - `object.mesh` 与 `object.mesh_scale` 配置目标 CAD 模型，包围盒与中心点自动从网格读取（也可显式指定），不再硬编码特定零件尺寸。

## 坐标与相对关系

`T_A_B` 把 B 中的列向量映射到 A。内部统一使用米和弧度；仅在编码 Kortex `TwistCommand` 时将角速度转换为度/秒。

```python
# B=基座，G=配置的TCP，C=彩色光学系，O=CAD原点，P=零件中心
T_B_P = T_B_G_at_image @ T_G_C @ T_C_O @ T_O_P
T_P_G_des = inverse(T_B_P_at_teach) @ T_B_G_at_teach  # 按 T 固定一次
T_B_G_target = T_B_P @ T_P_G_des                      # pose 模式（6D）
```

`T_G_C` 由设备读取的 `tool_transform` 与 [nominal_mount.json](../../gen3/config/nominal_mount.json) 中的名义相机安装变换推导（待后续独立手眼标定）。反馈按图像主机接收时刻线性/球面插值。

## 控制逻辑

[follow_core.py](../../gen3/follow_core.py) 中的 `VelocityController` 是最简比例（P）速度控制器：

```python
e_pos, e_rot = pose_error(desired_pose, current_pose)
v = position_gain * e_pos
w = rotation_gain * e_rot
# 若配置了死区/速度上限/加速度上限，则按配置依次应用；否则直接输出
```

原 Demo 中叠加的关节降速器、静止保持锁、旋转滤波器、3 帧边界制动与 2 秒无进展硬停等非必要保护逻辑已全部移除，保持主链路直白透明，便于后续更换专用执行器后接入新的控制策略。
