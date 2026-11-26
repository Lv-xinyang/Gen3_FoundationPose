# Windows 原生 CUDA 位姿跟踪

本页用于 Windows 上的离线推理和 USB RealSense D455。Kinova Gen3 使用机械臂末端的网络相机，先完成下列 CUDA 安装，再按 [Gen3 操作说明](../docs/handoff/RUNBOOK.md) 安装机械臂依赖。

## 安装

准备支持 CUDA 12.6 的 NVIDIA 驱动、uv 和带有“使用 C++ 的桌面开发”工作负载的 Visual Studio 2022 Build Tools，包括 x64 MSVC 编译器及 Windows SDK。在仓库根目录打开 PowerShell。

```powershell
.\setup_windows.ps1
```

安装脚本创建项目内的 Python 3.11.12 环境 `upstream/.venv-windows/`，安装 PyTorch 2.7.1、torchvision 0.22.1 的 cu126 版本及固定版本的 nvdiffrast。CUDA 12.6.3 编译组件和扩展缓存位于 `upstream/.runtime-windows/`。首次运行需要下载依赖，并可能编译扩展。默认沿用已有代理设置；希望安装进程直连下载源时，可运行 `.\setup_windows.ps1 -DirectDownload`。

从 NVIDIA 下载 Refiner 和 Scorer，各自目录包含 `config.yml` 与 `model_best.pth`。权重存放在 `upstream/weights/2023-10-28-18-33-37/` 和 `upstream/weights/2024-01-11-20-02-45/`。运行官方离线示例时另将 `mustard0` 解压至 `upstream/demo_data/mustard0/`。[官方权重与演示数据](https://github.com/NVlabs/FoundationPose#data-prepare)

## 运行入口

| 命令（仓库根目录） | 功能 |
|---|---|
| `.\run_windows.ps1 check` | 检查 CUDA 光栅化、深度处理和网络前向。 |
| `.\run_windows.ps1 startup-check` | 在独立 Python 进程中检查推理库导入和阶梯件 STL，无需相机。 |
| `.\run_windows.ps1 demo` | 用官方数据运行离线示例。 |
| `.\run_windows.ps1 camera-check` | 检查 D455 的彩色和深度取流。 |
| `.\run_windows.ps1 camera` | 在原生 Windows 中打开 D455 预览、圈选及实时跟踪。 |

PowerShell 可用 `-RunArgs` 传递推理参数。以下命令显示离线示例的前三帧。

```powershell
.\run_windows.ps1 demo -RunArgs @('--max-frames','3','--display')
```

默认网络批次为 8，渲染批次为 32。显存不足时可减小两者，例如 `-RunArgs @('--batch-size','4','--render-batch-size','16')`。

## 用 D455 跟踪阶梯件

1. 将 D455 连接至 USB 3 接口，关闭其他正在使用相机的程序。运行 `camera-check` 后退出预览，再运行 `camera`。
2. 将与仓库 STL 一致的 180 × 140 × 38 mm 白色阶梯件完整放入画面。检查深度图中物体表面是否有有效深度。
3. 按空格冻结当前图像。沿零件外轮廓点选，包含底板，避开桌面。Enter 确认，R 清除轮廓，Q 退出。
4. 保持相机和物体静止直到初始化完成。确认绿色三维框贴合实物后再移动目标。框漂移时退出并重新圈选。

`--save-frames` 保存叠加画面。每次运行的本地输出位于 `upstream/debug/`，位姿矩阵将原始 CAD 坐标变换至 OpenCV 相机坐标系，平移单位为米。
