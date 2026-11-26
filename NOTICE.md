# 来源与改动

本工程包含 NVIDIA FoundationPose 官方源码，来源为
https://github.com/NVlabs/FoundationPose ，基线提交 `a1b694b`。
原文件中的版权声明和 `upstream/LICENSE` 保留不变；根目录 `LICENSE`
是同一许可证的副本。

在上游实现基础上，本工程增加或修改了：

- Apple Silicon MPS / CPU 显式设备选择和 model-based 推理兼容。
- CPU 软件光栅化、深度过滤与旋转聚类，替代该路径中的 CUDA 专用操作。
- 分批图像编码和几何缓存，保留评分网络的跨候选注意力。
- RealSense RGB-D 输入、畸变矫正、深度工作范围过滤及诊断。
- 采集/推理/显示最新帧流水、原始时间戳回放和独立性能统计。
- 自定义网格的尺寸、颜色参数，白色阶梯件启动脚本与自动检查。
- 中文使用说明及输入、设备、运行状态诊断。
- Windows 原生 D455 采集、CUDA 批次控制和运行入口。
- Windows 原生 CUDA 安装和启动入口、项目内独立编译工具、可选 PyTorch3D 张量变换替代。
- 圈选前的实时 RGB-D 预览与物体区域深度覆盖提示。
- Gen3 RGB-D 源时间与会话传递、实时位姿与粗深度支持发布、只读预览，以及显式启用的受限 6D 跟随与反馈停止适配。
- 跨平台临时网格目录、初始化失败显式报错、缺失 C++ 扩展时的 CPU 旋转聚类回退。

Apple Silicon、Windows 和 Gen3 适配由本项目维护。NVIDIA FoundationPose 及其派生作品的使用范围见根目录许可证第 3.3 节（非商业研究或评估）。原有第三方资源的权利和许可归原作者所有。模型权重、官方演示数据和第三方 SDK 不随本仓库分发。

Gen3 Windows 跟随预览另复用了 MoveIt 的局部控制算法：
`gen3/third_party/moveit_pose_tracking.py` 为 Humble
`PoseTracking::calculateTwistCommand()` 的 P 控制适配，保留 PickNik Inc.
2020 年版权与完整 BSD 许可证。Kinova 官方 Twist 示例的消息构造方式用于
SDK 适配，版权为 Kinova inc. 2018，完整许可证与原始快照位于
`gen3/third_party/references/`。来源及哈希见该目录的 `sources.json`。
这些局部适配不包含完整 MoveIt Servo 或其碰撞、奇异位形等保护功能。
具体复用边界与运行方式见 `gen3/README.md`。
