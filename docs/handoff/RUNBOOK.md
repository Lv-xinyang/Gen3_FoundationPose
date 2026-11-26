# Windows 上的 Gen3 跟随

## 1. 环境范围

硬件基线为七轴 Gen3、原装视觉模块与 Robotiq 2F-85。主机使用 Windows、NVIDIA GPU、Python 3.11.12、PyTorch 2.7.1/cu126 和 Kortex 2.8.0.post5，控制入口检查 Gen3 2.8.0 固件系列。

除特别说明外，命令均在仓库根目录的 PowerShell 中执行。

## 2. 首次环境准备

准备 NVIDIA 驱动、uv 及 Visual Studio C++ Build Tools 的“使用 C++ 的桌面开发”组件和 Windows SDK。安装脚本下载并构建项目的 CUDA 推理环境，再为 Kortex 及相机读取创建独立环境。[Windows 安装说明](../../upstream/README_WINDOWS.md)

```powershell
.\setup_windows.ps1
.\run_gen3.ps1 setup
.\run_gen3.ps1 setup-camera
.\run_gen3.ps1 setup-depth
.\run_gen3.ps1 setup-follow
```

权重不在包内。按 [FoundationPose 官方说明](https://github.com/NVlabs/FoundationPose#data-prepare) 获取，两组目录均含 `config.yml` 和 `model_best.pth`：

```text
upstream/weights/2023-10-28-18-33-37/
upstream/weights/2024-01-11-20-02-45/
```

Gen3 演示使用仓库中的白色阶梯件 STL，原始单位为毫米，入口已设置缩放 0.001。两组模型权重是必需输入，官方 mustard 示例数据仅用于离线数据演示。

如果 PowerShell 阻止下载脚本，先检查来源与内容，再按本单位策略解锁相应文件；无需全局关闭安全软件或永久降低执行策略。

## 3. 无机械臂检查

```powershell
.\run_gen3.ps1 help
.\run_gen3.ps1 follow-demo -RunArgs @('--follow-mode','pose','--check')
.\run_gen3.ps1 follow-demo -RunArgs @('--follow-mode','pose','--simulate')
.\run_gen3.ps1 test
```

帮助无需环境；其余需要已安装的 Gen3 依赖。模拟不创建机器人连接、不询问密码，不能与 `--execute` 合用，不是硬件验收。

## 4. 有机械臂时先读取状态

按[网络说明](NETWORK.md)核对设备地址与有线接口。确认浏览器中显示 Kinova 网页后，读取设备状态和相机标定。

```powershell
.\run_gen3.ps1 read-state
```

账号密码只在终端输入。报告位于 `upstream/debug/gen3-state-*/report.json`，包含相机内外参、深度单位等。首次部署及相机设置改变后需重新读取本机设备。可用 `run_gen3.ps1 rgbd` 检查对齐画面；关闭此预览后再启动 B。

## 5. 两终端跟随

固定底座，使用原装工具，并让关节在跟随方向及反方向均保有余量。人工调整姿态前退出终端 A。进入跟随后由当前终端控制机械臂。

终端 A：

```powershell
.\run_gen3.ps1 follow-demo -RunArgs @('--follow-mode','pose','--execute')
```

在终端 A 登录，完成启动检查、看到 `FULL POSE FOLLOW` 后，在同一台电脑的另一个 PowerShell 中启动终端 B。

```powershell
.\run_gen3.ps1 pose -RunArgs @('--publish-pose')
```

1. 机械臂和物体静止。B 按 SPACE 冻结画面，点选轮廓，Enter 初始化。
2. 检查模型框方向与实物几何一致，A 应显示有效跟踪、`Z CAD_RGBD`。
3. 首次示教和重教时，让整个模型框入画，估计中心深度保持在 30–90 cm。A 显示 `T ready` 时按 T 记录夹爪—零件关系，显示 `G ready` 时按 G。
4. 先观察静止稳定性，再平移、靠近/远离镜头、轻微倾斜。T 不会自动对准顶面，目标距离来自示教时的关系。
5. A 按 P/空格暂停，Q/Esc 退出。B 的 Q 关闭视觉，不替代 A 停止。

已按 G 跟随时，如果只有距离或模型框覆盖率越界，把物体移回画面中央，离相机约 40 cm 并短暂停稳。三张连续新图通过检查后，A 自动沿用已有示教关系继续跟随。需要机械臂保持停止时按 P，之后由操作者按 G 恢复。若模型框失效，先 P，再 R 等待新视觉会话，关闭旧 B、重启 B 并圈选。R 保留示教关系，T 才替换。

连接设备并只计算控制量时省略 A 的 `--execute`。`--follow-mode position` 为固定末端朝向的 XYZ 跟随，不是六维跟随。

## 6. 参数与状态提示

| 项目 | pose 默认 | 含义 |
|---|---|---|
| 线速度/加速度 | 100 mm/s / 300 mm/s² | 上限，非保证速度 |
| 角速度/加速度 | 10°/s / 30°/s² | 完整相对位姿产生 |
| 比例增益 | 平移 3/s，旋转 2/s | 误差转为速度 |
| TCP 连续死区 | 3 mm / 1° | 超出部分才生成速度 |
| 物体静止保持 | 3 mm / 1.2° | 两张新图确认释放，小真实动作也可能忽略 |
| 旋转滤波 | 三帧 medoid + 80 ms | 有延迟，不是遮挡识别 |
| 图像年龄 | 400 ms | 从原始主机接收时刻计，不是固定等待 |
| 实测关节速度 | 默认约 30°/s 开始降速 | 依据七轴反馈按比例降低末端线速度和角速度，设备同时执行自身限值 |
| 新示教或重教 T | 完整 CAD 框，中心深度 30–90 cm | 以完整观测建立夹爪与物体的相对关系。 |
| 已示教后的 G、跟随与边界恢复 | 中心深度 30–90 cm，投影矩形至少 85% 在画内 | 中心必须在画内，且当前模式的深度修正与质量检查通过。旧格式输入可用完整框手动启动；制动或自动恢复等待期间丢失深度修正会取消自动恢复。 |
| 跟随中仅距离或框覆盖率越界 | 当帧进入 `BOUNDARY_BRAKING` 制动。连续 3 张新图越界，或首次越界后 300 ms 内尚未恢复稳定观测，即发 Stop 并确认停稳。 | 物体回到范围后，连续 3 张新图通过检查才能继续。重复图像不增加计数。`WAITING_FOR_BOUNDARY_RECOVERY` 表示已停下并等待自动恢复。 |
| 累计平移/转角 | pose 默认均关闭 | 物理关节范围仍有限 |

`hold XYZ True R True` 表示物体目标保持，不代表 TCP 到位。`joint scale 0.70` 表示预算缩放到 70%；`JOINT_SPEED`、`JOINT_POSITION` 是原因，`RECOVERING` 是恢复。`Jn margin` 显示该关节离角度边界的余量，单位为度。

如果中心出画、深度证据失效、图像过期或出现 `OBJECT_POSE_JUMP`，检查模型框，必要时重新初始化。恢复有效观测并看到 `G ready` 后按 G。`JOINT_*_NEAR_POSITION_LIMIT` 需要结束 A 后调整构型。`SESSION_NOT_IN_CONTROL` 或来源不一致时，核对网页、手柄和其他电脑的控制权，检查停稳确认结果。

控制器按末端和关节反馈执行限制。全臂避障、在线可达性规划、奇异点回避和自动重定位超出此演示的范围。
