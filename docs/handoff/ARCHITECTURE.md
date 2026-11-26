# 核心链路与代码职责

## 数据流

```text
Gen3 color/depth RTSP
  -> rgbd.py + alignment.py: 接收时间配对、去畸变、深度重投影
  -> 本机 HTTP 最新 RGB-D
  -> run_portable.py / live_runner.py: FoundationPose 初始化与跟踪
  -> surface_depth.py: CAD 可见表面深度修正
  -> pose_output.py: 原始时间戳、位姿与质量写入最新快照
  -> follow_state.py: 有效性检查、图像时刻的机械臂反馈插值
  -> 基座系物体中心 -> 旋转滤波 -> 位置/旋转静止保持
  -> 固定相对目标 -> 连续死区 P 控制 -> 速度/加速度/关节降速
  -> follow_demo.py: Kortex SendTwistCommand，BASE 坐标系
  -> 机械臂反馈 / Stop 与停止确认
```

视觉进程和控制进程分开，GPU 推理不阻塞控制线程。控制目标周期 50 ms；实际受 RPC、日志与调度影响，不是硬实时保证。

## 坐标与相对关系

`T_A_B` 把 B 中的列向量映射到 A。内部米、弧度；只有 Kortex 角速度消息转换为度/秒。

```python
# B=基座，G=配置的TCP，C=彩色光学系，O=CAD原点，P=零件中心
T_B_P = T_B_G_at_image @ T_G_C @ T_C_O @ T_O_P
T_P_G_des = inverse(T_B_P_at_teach) @ T_B_G_at_teach  # 按 T 固定一次
T_B_G_target = T_B_P_filtered_and_held @ T_P_G_des
```

以上是实际函数的简化表示，不是独立可运行控制程序。`T_O_P` 将 CAD 角点原点移到包围盒中心。`T_G_C` 由配置 TCP 和名义相机安装变换推导；安装外参仍未独立手眼标定。反馈按图像主机接收时刻插值，不是曝光同步。

## 控制与静止处理

`follow_core.py` 使用位置差与 SO(3) 旋转误差。Demo 的连续死区可概括为：

```python
e = desired_position - measured_position
v = kp * e * max(0.0, 1.0 - deadband / norm(e)) if norm(e) > 0 else zeros(3)
# 随后限速、按关节反馈缩放、限加速度，并检查输入时间与停止条件
```

角速度同理。`target_hold.py` 在生成 TCP 目标之前分别保持物体中心与朝向，避免微小旋转通过长偏置放大成末端位置变化；锚点不逐帧漂移，真实慢动作累计超出保持带仍会释放。它不是目标未来位置预测。

`joint_governor.py` 依据关节实测速率和有限位关节的余量调节末端线速度与角速度。默认配置下实测关节速度超过约 30°/s 会触发整体降速。控制器按已经收到的反馈反应，快速动作仍可能产生瞬时关节速度峰值。六维模式保持示教时工具与物体的相对位姿，所以物体倾斜也会通过示教偏置改变末端的位置目标。

## 边界处理与暂停

在已有示教关系的活动跟随中，若仅深度或投影覆盖率越界，`follow_state.py` 暂停接受追赶目标，将命令速度按加速度上限降至零。连续三张新图越界，或从首次越界起 300 ms 内尚未恢复连续三张合格新图，`follow_demo.py` 发 Stop 并确认停稳。

由此触发的暂停可以自动恢复。视觉、机器人反馈、目标工作空间和关节检查均通过后，第三张连续有效新图重新启用已示教关系。确认停稳后的重新启用从零速度起步，下一控制周期才可发送运动指令。手动暂停、重教、重置视觉或深度质量、时序、跳变失效会取消自动恢复。[操作者按键和状态提示](RUNBOOK.md)

## SDK 与相机适配

`follow_demo.py` 从 `motion_test.py` 继承 SDK 适配器，从 `motion_trial.py` 复用反馈与 Stop 确认，从 `diagnose_warning.py` 复用设备登录，从 `follow_preview.py` 复用文件发现和标定核对。`camera.py` 与 `depth.py` 提供 RGB-D 取流，`follow_check.py` 提供几何及输入来源检查。
