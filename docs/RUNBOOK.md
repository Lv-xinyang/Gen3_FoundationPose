# DGX Spark 部署与运行手册

## 1. 环境概览（DGX Spark / Ubuntu 24.04 ARM64）

本项目采用双虚拟环境隔离：
- **视觉推理环境（`.venv`）**：Python 3.12 + CUDA PyTorch + `nvdiffrast`（GB10 `sm_121`）+ `trimesh` / `open3d`。
- **机械臂与相机控制环境（`.venv-control`）**：`--system-site-packages`（可见系统 `gi`/GStreamer）+ `kortex-api 2.8.0.post5` + `numpy` / `scipy` / `opencv-python`。

模型权重需放置于本地（不随仓库提交）：
```text
upstream/weights/2023-10-28-18-33-37/{config.yml,model_best.pth}
upstream/weights/2024-01-11-20-02-45/{config.yml,model_best.pth}
```

如需启用 FastSAM / SAM2 / YOLO-Seg 检测器，执行一次安装即可：
```bash
python3 run_linux.py setup-sam
```

## 2. 机械臂网络配置（每次重启 Spark 后）

默认机械臂地址为 `192.168.1.10`。若使用运行时路由脚本，开机后先启用机械臂网卡并核对连通性：

```bash
~/kinova-network/kinova_network.sh
ip route get 192.168.1.10
ping -c 3 -I 192.168.1.11 192.168.1.10
```

关键端口：TCP `80`（Kinova 网页）、TCP `10000`（Kortex 控制）、UDP/TCP `554`（彩色与深度 RTSP）。
> **实测说明**：Gen3 的 interleaved TCP RTSP 会话约 35 s 会主动中断，因此 `gen3/camera.py` 与 `gen3/depth.py` 均默认优先使用 **UDP** 传输。

## 3. 离线验证与只读冒烟

```bash
# 无机械臂离线全检
python3 run_linux.py check
python3 run_linux.py test
python3 run_linux.py follow --simulate

# 机械臂在线只读冒烟（不发送任何运动指令）
./tools/spark_readonly_smoke.sh

# 首次部署或相机参数变更后必须执行一次，生成标定报告
python3 run_linux.py read-state
```

## 4. 双终端运行 6D 跟随

**始终先启终端 A（控制），再启终端 B（视觉）**。省略 `--execute` 时终端 A 仅计算控制量不下发运动，便于首轮验证。

### 终端 A（7 轴跟随控制）
```bash
python3 run_linux.py follow --execute
# 兼容旧命令别名：python3 run_linux.py follow-demo --execute
# 仅 XYZ 位置跟随：python3 run_linux.py follow --follow-mode position --execute
```

### 终端 B（RGB-D 取流 + 6D 位姿发布）
```bash
# 方式 1（默认）：零额外依赖 CAD 自动冷启动，支持任意位置/姿态入镜自动锁定（支持无显示器 headless）
python3 run_linux.py pose --publish-pose

# 方式 2（推荐复杂背景 + 强防遮挡防漂移）：开启 SAM2 持续 2D-IoU 门控
python3 run_linux.py pose --publish-pose --mask-tracker sam2 --sam2-model sam2.1_t.pt

# 方式 3（全套 CNOS 冷启动 + SAM2 持续 2D-IoU 门控）
python3 run_linux.py pose --publish-pose --detector sam --detector-model FastSAM-s.pt --descriptor dinov2 --mask-tracker sam2 --sam2-model sam2.1_t.pt

# 方式 4：自定义 YOLO-Seg 权重
python3 run_linux.py pose --publish-pose --detector yolo --detector-model /path/to/best.pt

# 如需旧版人工点选首帧轮廓
python3 run_linux.py pose --publish-pose --manual-init
```

> 若连接本地显示器需要 OpenCV 画面窗口，设置 `DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority`。不设置 `DISPLAY` 时零训练冷启动模式可直接在 SSH 中 headless 运行。

## 5. 操作流程与快捷键

1. 启动终端 B 后，系统自动进入 `SEARCHING`，把 CAD 工件从任意位置放入镜头即自动锁定并切入 `TRACKING`（若需人工干预，在视觉窗口按 `M` 键手动点选轮廓，按 `R` 键强制触发重定位）。
2. 在终端 A 看到 `READY_TO_TEACH` 时，将机械臂摆到期望的相对距离/角度，按 **`T`** 记录末端相对工件位姿。
3. 看到 `G ready` 时按 **`G`** 开始跟随。
4. 运行状态提示：
   - `FOLLOWING`：正常 6D 跟随；
   - `BOUNDARY_SLIDING`：轻度贴近关节或工作空间边缘，沿可达方向平滑贴滑；
   - `HOLDING_UNREACHABLE`：目标明显超出安全可达区，平滑减速原地悬停，移回安全区自动恢复；
   - `WAITING_RELOCALIZE`：目标移出视野或丢失，已安全停机等待视觉自动重锁恢复（按 `P` 可取消自动恢复）。
5. 随时按 **`P` / 空格** 暂停，按 **`Q` / `Esc`** 退出。

## 6. 常用调参入口

所有默认参数均在 [gen3/config/follow_config.json](../gen3/config/follow_config.json)，无需修改代码即可调整：
- 临时限速调试：`--speed-mm-s 120 --angular-deg-s 15 --joint-speed-deg-s 35`（不传则默认使用机械臂固件 `soft_limits`）。
- 开启速度前馈减小高速滞后：`--feedforward-gain 0.4`。
- 调整防死区包络：修改 `follow_config.json` 中的 `limit_stop_margin_deg`、`braking_accel_scale`、`reach_safety_margin_m`、`min_base_radius_m`、`min_z_m`。
