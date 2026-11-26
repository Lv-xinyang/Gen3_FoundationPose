# 在 DGX Spark 上运行 FoundationPose

## 1. 登录 Spark

DGX Spark 是独立的 Linux 主机。第一次接触这台设备时，有显示器就用 HDMI 接屏，再接有线键鼠和公司允许使用的网络。看到初始化向导就按提示操作；如果已经是公司配置的登录界面，就用分配的 Linux 账号。系统安装更新期间保持供电。[NVIDIA 首次开机指南](https://docs.nvidia.com/dgx/dgx-spark/first-boot.html)

手边没有显示器也可以操作。已经初始化且开放 SSH 的机器，可直接请 IT 提供主机地址和 Linux 用户名。还在首次初始化的机器，可用包装内快速入门卡上的热点信息完成网页配置。若连上公司网络后无法继续配置，改用 HDMI，或请 IT 确认两台设备之间能互访。[NVIDIA 首次开机指南](https://docs.nvidia.com/dgx/dgx-spark/first-boot.html)

如果已在 Spark 桌面登录，按 `Ctrl+Alt+T` 打开终端，查看用户名、IP 和 GPU 状态。

```bash
whoami
ip -br -4 addr
uname -m
nvidia-smi
nvcc --version
```

记下正在使用的网线或 Wi-Fi 接口的 IPv4 地址。比如 `192.168.10.52/24` 写进连接命令时用 `192.168.10.52`。`uname -m` 应显示 `aarch64`。如果 `nvcc` 找不到，再试 `/usr/local/cuda/bin/nvcc --version`。

在 **Windows PowerShell** 里，把示例中的 `yourname` 和 IP 换成实际值。

```powershell
$spark = 'yourname@192.168.10.52'
ssh $spark
```

首次 SSH 连接会显示主机指纹，可用 Spark 本机的 `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` 或 IT 提供的指纹核对。输入 Linux 密码时终端没有字符回显。登录后命令就在 Spark 上运行。输入 `exit` 可以返回 Windows。

连接超时时，在 Windows 运行 `Test-NetConnection 192.168.10.52 -Port 22`，并核对地址和公司网络权限。如果 Windows 能到达该地址，但 SSH 报 `Connection refused`，可在 Spark 本机用 `systemctl status ssh` 检查服务。公司启用 SSH 后，可直接使用 Windows PowerShell，也可以用 VS Code 的 Remote - SSH 在 Windows 编辑 Spark 上的文件，或用 NVIDIA Sync 管理连接和打开 DGX Dashboard。[Ubuntu SSH](https://documentation.ubuntu.com/server/how-to/security/openssh-server/) · [VS Code Remote - SSH](https://code.visualstudio.com/docs/remote/ssh) · [NVIDIA Sync](https://docs.nvidia.com/dgx/dgx-spark/nvidia-sync.html)

## 2. 从 Windows 传源码和样例

在 **Windows PowerShell** 中打开当前项目根目录。使用 `dist/FoundationPose-DGX-Spark-20261119.zip`。如需重新打包当前源码，给打包器一个新的 `--name`，并在下面命令里相应替换文件名和目录名。已有的源码包保持可用。

```powershell
$spark = 'yourname@192.168.10.52'
$name = 'FoundationPose-DGX-Spark-20261119'
scp ".\dist\$name.zip" "${spark}:"
ssh $spark "python3 -m zipfile -e $name.zip . && mkdir -p $name/upstream/weights $name/upstream/demo_data"
scp -r .\upstream\weights\2023-10-28-18-33-37 .\upstream\weights\2024-01-11-20-02-45 "${spark}:$name/upstream/weights/"
scp -r .\upstream\demo_data\mustard0 "${spark}:$name/upstream/demo_data/"
```

源码包只含代码和文档。两组模型权重加起来约 258 MB，现成的 `mustard0` 是三帧离线样例。Windows 的 Python 环境、CUDA 编译缓存和现场标定报告都由各台机器本地管理。若将来需要重新获取权重或样例，按官方说明下载到上面的同名目录。[FoundationPose 数据准备](https://github.com/NVlabs/FoundationPose#data-prepare)

## 3. 在 Spark 安装并验证 GPU 推理

下面的命令在 **Spark 的 Linux 终端** 运行。环境按 Spark 的 Ubuntu 24.04、Python 3.12、已有 CUDA 13 工具链和 GB10 编译。先确认 `nvidia-smi` 正常。如系统已装好这些基础包，可以跳过两条 `apt` 命令；需要安装时使用公司的管理员流程。

```bash
sudo apt update
sudo apt install python3.12-venv python3.12-dev build-essential libgl1 libglib2.0-0t64 libgomp1

cd ~/FoundationPose-DGX-Spark-20261119
bash upstream/setup_spark.sh
```

安装脚本在 `~/.local/share/foundationpose/.venv-spark` 创建独立环境，使用 ARM64 CUDA 13.0 的 PyTorch 和 torchvision，将 nvdiffrast 编译为 GB10 的 `sm_121`。安装完成会检查 GPU 上的渲染、深度滤波和两个网络的前向计算。第一次安装涉及下载和编译，可能需要几分钟。成功时末尾有 `PASS: rasterizer, depth filter, refiner and scorer executed on cuda`。如果失败，保留第一条报错及 `nvidia-smi`、`nvcc --version` 的输出，便于定位。[NVIDIA GB10 计算能力](https://docs.nvidia.com/bionemo/inference-runtime/0.1.1/references/support-matrix) · [PyTorch CUDA 13.0 ARM64 软件包](https://download.pytorch.org/whl/cu130/torch/) · [nvdiffrast 0.4](https://github.com/NVlabs/nvdiffrast/releases/tag/v0.4.0)

随后使用真实权重处理三帧 RGB-D 数据。这个模式可以在 SSH 里直接运行，输出目录会自动生成。

```bash
# 环境已在 ~/FoundationPose/.venv（见第 5 节），无需 activate
cd ~/FoundationPose
.venv/bin/python upstream/run_portable.py --device cuda --source demo --max-frames 3
```

成功时应看到首帧 `register`、两帧 `track` 和 `Saved 3 frames to ...`。输出目录的 `track_vis/` 有叠加了模型框的图片，`ob_in_cam/` 有位姿，`timings.csv` 有每帧耗时。可以在 Windows 用 VS Code Remote - SSH 打开该目录查看图片。

## 4. 接入 Gen3 前的验证范围

本入口覆盖已知 CAD 的离线模型推理。现有 Gen3 闭环 Demo 在 Windows 上联调过。要把整套 Demo 搬到 Spark，还需适配 PowerShell 启动器和终端按键，验证 Kortex SDK 与 GStreamer 深度流，重新读取机械臂与相机标定。Gen3 的交互式圈选需要图形会话，届时可以用接在 Spark 上的显示器或已配置的远程桌面。建议依次验证离线推理、只读 RGB-D 取流、位姿跟踪，再评估闭环。

目前在 Windows 工作区准备了安装入口和源码包，Spark 真机安装、样例推理和硬件联调均待实测。

## 5. Linux 部署实测状态（2026-11-26）

本节只记录已经跑出结果的事实；未执行过的步骤不在此列出，也不代替 `RUNBOOK.md` 的操作规则。

### 环境（已安装）

| 项 | 实际值 |
|---|---|
| 推理环境 | `~/FoundationPose/.venv`，Python 3.12.14，torch 2.13.0+cu132，CUDA 可用，capability (12,1) |
| 控制环境 | `~/FoundationPose/.venv-control`，`--system-site-packages`，因此可见系统 `gi`/GStreamer 1.24.2 |
| Kortex SDK | kortex-api 2.8.0.post5，protobuf 3.20.0（纯 Python wheel），deprecated 1.2.7 |
| 相机依赖 | numpy 2.2.6、opencv-python 4.11.0.86、scipy 1.15.3 |
| 推理依赖 | open3d 0.20.0、trimesh 4.7.4、warp-lang 1.19.0、h5py 3.14.0、scikit-learn 1.7.2 等 |
| nvdiffrast | 0.4.0，`TORCH_CUDA_ARCH_LIST=12.1` 从源码编译，编译耗时约 2 分钟 |
| 系统包 | `python3.12-dev`、`python3-gi`、`gir1.2-gstreamer-1.0`、`gir1.2-gst-plugins-base-1.0`、`libgstreamer*-dev`、`gstreamer1.0-plugins-base/good/libav`、`libgfortran5`、`libsm6`、`libxext6`、`libxrender1` |

当前环境**不是**用 `upstream/setup_spark.sh` 建的：该脚本会另建 `~/.local/share/foundationpose/.venv-spark` 并下载 torch 2.10。上述环境基于机器上已有的 torch 2.13 扩展，只补装缺包并重编 nvdiffrast，因此磁盘上不存在 `.venv-spark`。

### 每次开机：先启用机械臂网络

机械臂网络是**运行时配置**（`ip addr` / `ip route`），写在 NetworkManager 之外，因此 **DGX Spark 每次重启后都会丢失**，机械臂随之不可达。下班关闭机械臂电源后，第二天开机按同样方式重新启用：

```bash
~/kinova-network/kinova_network.sh     # 添加 192.168.1.11/24 与 192.168.1.10/32 主机路由
```

脚本自带 `sudo` 提权，可重复执行；`~/kinova-network/normal_network.sh` 只撤销这两项，不改动 DHCP 地址、默认网关和 Wi-Fi。

当前约定是**每次开机手动执行一次**，不做开机自启：机械臂每天断电，手动执行便于在网络异常时定位问题。启用后可以这样确认：

```bash
ip route get 192.168.1.10      # 应显示 dev enP7s7 src 192.168.1.11
ping -c 3 -I 192.168.1.11 192.168.1.10
```

### 已验证（离线，无需机械臂）

以下命令均在 `cd ~/FoundationPose` 后执行（`run_linux.py` 用相对路径定位两套环境）。

| 命令 | 结果 |
|---|---|
| `python3 run_linux.py check` | depth / follow-demo / follow-preview / gpu 四项全 PASS |
| `python3 run_linux.py test` | 208 个用例通过，2 个跳过，耗时 10.9 s |
| `python3 run_linux.py follow-demo --follow-mode pose --simulate` | `passed=True`，143 条虚拟指令，0 次机器人连接 |
| `upstream/run_portable.py --source demo --max-frames 3` | register 3.10 s，track 0.035 s / 0.034 s（28–29 FPS） |
| `upstream/check_gpu.py --device cuda --smoke-test` | `PASS: rasterizer, depth filter, refiner and scorer executed on cuda` |

### 已验证（机械臂在线，只读取流）

| 命令 | 结果 |
|---|---|
| `python3 run_linux.py camera --seconds 10 --no-preview` | 彩色 RTSP `rtsp://192.168.1.10/color`，640×480，接收 27.35 FPS，`backend=ffmpeg` |
| 端口探测（源地址 192.168.1.11） | TCP 80、10000（Kortex）、554（RTSP）均 OPEN；`http://192.168.1.10` 返回 200 |
| `python3 run_linux.py depth --seconds 5 --no-preview` | **失败**：`No completed state report`，深度流依赖 `read-state` 产生的标定报告 |

### RTSP 传输方式实测（2026-11-26）

这台机器人对 interleaved TCP 的 RTSP 会话有约 35 秒的硬性结束，之后**永不再发送**；UDP 无此问题。当前代码因此优先使用 UDP。

| 传输 | 深度流 | 彩色流 |
|---|---|---|
| `protocols=tcp` | 1071 帧，**末帧 36.0 s 后停止** | 1008 帧，**末帧 37.1 s 后停止** |
| `protocols=udp` | 1780 帧，末帧 60.1 s 仍在继续 | 1631 帧，末帧 60.1 s 仍在继续 |

会话停止后立即重连即可恢复（首帧 0.38 s），所以这是传输层缺陷，不是相机硬件故障。修复位置：`gen3/depth.py` 的 `protocols=udp+tcp`，`gen3/camera.py` 的 `rtsp_transport;udp`。修复后端到端验证：`run_linux.py rgbd --seconds 60 --no-preview` 得到 **1638 对、`completed: true`、27.37 FPS、无 error**（修复前该命令必在约 36 秒失败）。

### demo1 基线

`git tag demo1`（提交 `5a89567`）是首次可演示版本：两路 UDP 取流、RGB-D 配对、位姿发布、跟随控制均可运行。实测到的最长跟随记录为一次运行发出 **1294 条速度指令**，最长位姿发布为 **2178 帧 / 26.86 FPS**。后续修改应基于该标签展开。

### 已验证（显示）

`DISPLAY=:0 XAUTHORITY=$HOME/.Xauthority` 下 OpenCV 能创建窗口（已用探针程序确认）。`:1` 会崩溃。窗口出现在接在 Spark 上的显示器，不出现在 SSH 客户端；SSH 会话默认 `DISPLAY` 为空，`run_linux.py pose` 在没有 `DISPLAY` 时按无窗口运行。

### 未验证（阻塞在硬件或后续联调）

- 机械臂链路：`192.168.1.10` 在 2026-11-26 从 Spark 探测为不可达（ping 失败，TCP 10000 / 554 / 8554 均不通）。Spark 侧 `192.168.1.123` 走 `wlP9s9`，与设备同网段但无应答。
- 彩色/深度 RTSP 取流（`rgbd.py`、`camera.py`、`depth.py` 的实机运行）。
- 交互式圈选与位姿发布（`run_linux.py pose --publish-pose`）。
- 只读预览、跟随闭环、单轴运动测试的真实运行。
- 完整权重缺口：`upstream/weights/no_diffusion/2024-01-11-20-02-45/model_best.pth` 本地缺失（只有残片）。
