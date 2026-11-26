# Windows 与 Gen3 的网络连接

控制终端通过 Kortex 连接机械臂，视觉终端从同一设备读取彩色和深度 RTSP 流。两个终端在同一台 Windows 电脑上运行。视觉进程之间的 HTTP 数据交换使用本机回环地址。程序默认的机械臂和相机地址为 `192.168.1.10`。连接前请核对设备实际地址和接线。

## 准备有线接口

将电脑的有线接口与机械臂底座网络连接。查看本机接口、地址及路由，确认哪张网卡连接机械臂。

```powershell
Get-NetAdapter
Get-NetIPConfiguration
```

为机械臂专用网卡分配与设备同一子网的空闲 IPv4 地址和正确的子网前缀。保留用于上网的接口、默认网关和 DNS 设置。若多个接口使用同一网段，请先与网络管理员确认通往设备的路由。

## 核对连接

以下检查只读取网络状态。输入设备的实际 IPv4 地址，然后确认 Windows 选择了机械臂所在的有线接口。

```powershell
$robotIp = Read-Host 'Robot IPv4 address'
Find-NetRoute -RemoteIPAddress $robotIp
Test-NetConnection $robotIp -Port 80
Test-NetConnection $robotIp -Port 10000
Test-NetConnection $robotIp -Port 554
```

TCP 80 对应设备网页，10000 对应 Kortex TCP，554 对应相机 RTSP。用浏览器打开设备地址，确认是 Kinova 网页，再在仓库根目录读取设备状态和相机标定。

```powershell
.\run_gen3.ps1 read-state -RunArgs @('--ip', $robotIp)
```

`read-state`、`rgbd` 和 `follow-demo` 均接受 `--ip`。使用非默认设备地址时，还要让 `gen3/launch_pose.ps1` 启动 `rgbd.py` 的参数指向同一设备。`pose -RunArgs` 传递给 FoundationPose 推理程序，相机子进程有独立的启动参数。读取状态、相机取流及跟随必须对应同一台机械臂。[两终端跟随](RUNBOOK.md)
