# KortexFollower

KINOVA Gen3 7DOF 机械臂的零部件 6D 位姿跟随方案，基于 FoundationPose 定位与 Gen3 自带视觉模块，不限定计算平台。

本分支提供 Windows + NVIDIA CUDA 下的视觉定位和机械臂跟随源码。视觉进程使用 FoundationPose 发布位姿，控制进程通过 Kortex 接收反馈并发送末端速度指令。支持固定末端朝向的 XYZ 跟随，以及保持示教相对位姿的六维跟随。

## 安装与运行

- [Windows CUDA 安装与视觉跟踪](upstream/README_WINDOWS.md)
- [Gen3 环境准备、示教与两终端操作](docs/handoff/RUNBOOK.md)
- [机械臂网络连接](docs/handoff/NETWORK.md)
- [坐标关系与控制逻辑](docs/handoff/ARCHITECTURE.md)
- [Gen3 模块说明](gen3/README.md)

在仓库根目录运行 `.\run_gen3.ps1 help` 查看入口。安装依赖后，可先运行不连接机械臂的模拟和回归测试：

```powershell
.\run_gen3.ps1 follow-demo -RunArgs @('--follow-mode','pose','--simulate')
.\run_gen3.ps1 test
```

真实跟随需先按操作说明安装依赖、读取设备状态和相机标定，再启动终端 A：

```powershell
.\run_gen3.ps1 follow-demo -RunArgs @('--follow-mode','pose','--execute')
```

终端 B：

```powershell
.\run_gen3.ps1 pose -RunArgs @('--publish-pose')
```

B 中按 SPACE 冻结预览、圈选物体、Enter 初始化；A 中按 T 示教、G 开始跟随、P 暂停、Q 退出。由距离或画面覆盖率越界触发的暂停，可在连续三张有效新图通过检查后沿用原示教关系自动恢复。人工暂停或观测质量失效会取消自动恢复。

仓库包含与默认阶梯件对应的 STL、源码、合成回归样例和操作说明。模型权重、Python 环境、实际设备标定、实验数据与编译缓存需在本地准备，不随源码提交。当前设备适配面向七轴 Gen3 视觉型号和 Kortex 2.8；没有全臂避障或自动重定位，部署时需核对实际硬件与标定。

## 设计方案

- [完整方案与新手分步任务](docs/Gen3-FoundationPose-6D跟随Demo方案.md)
- [配图清单与生成提示词](docs/imgs/outline.md)
- [插图内容检查记录](docs/imgs/review.md)
- [参考图片来源](docs/imgs/references/sources.md)

方案中的插图为生成式工程示意，不是实机照片或测试结果。实际设备配置、标定、运行性能与停止行为需按方案验证。

## 来源与许可

位姿估计基于 [NVIDIA FoundationPose](https://github.com/NVlabs/FoundationPose)。保留 [LICENSE](LICENSE)、[来源与改动说明](NOTICE.md) 以及 `gen3/third_party/` 下的第三方归属。Windows 适配只包含使用已知网格的推理路径。
