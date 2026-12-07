# 单路与双路相机 Nsight Systems 采样

脚本在目标采集组进程外包一层 Nsight Systems，随后通过本机 Web API 启动指定数量的相机。采样结束后脚本停止本次启动的相机，采集组进程继续运行。

## 采样前

- Web 服务必须已运行，默认 API 为 `http://127.0.0.1:8100`；可用 `INSPECTION_API` 或 `--api` 指定地址。
- 目标采集组须部署并设置为 GPU 检测模式。
- 先在「采集检测」停止该组所有已启用相机。脚本会拒绝已有相机正在采集的情况。
- 确认当前布局和相机配置正确。单路和双路对照应使用相同相机、检测参数和采样时长；双路应在单路相机基础上再指定第二台。
- 脚本默认寻找 `/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys`，也可通过 `NSYS_BIN` 或 `--nsys` 指定。

## 启动命令

单路自动选择采集组内相机编号最小的一台：

```bash
./scripts/nsys/profile-one.sh --group 5 --seconds 90
```

单路显式指定相机 ID：

```bash
./scripts/nsys/profile-one.sh --group 5 --camera-id CAMERA_ID_1 --seconds 90
```

双路自动选择采集组内编号最小的两台：

```bash
./scripts/nsys/profile-two.sh --group 5 --seconds 90
```

显式指定双路相机 ID：

```bash
./scripts/nsys/profile-two.sh --group 5 \
  --camera-id CAMERA_ID_1 --camera-id CAMERA_ID_2 --seconds 90
```

先用 `--dry-run` 检查目标相机和将执行的采集组重启命令，不会重启采集组或启动相机：

```bash
./scripts/nsys/profile-two.sh --group 5 --seconds 90 --dry-run
```

采样过程中相机会正常检测。Nsight 采样到时后，脚本停止本次启动的相机，保留采集组服务；报告和统计文件默认保存在 `/tmp/inspection-nsys/`。

## 统计已有报告

启动脚本会自动调用统计脚本。也可以单独重跑：

```bash
python3 scripts/nsys/stats.py /tmp/inspection-nsys/group5-2cam-TIMESTAMP/group5-2cam.nsys-rep
```

统计脚本导出 `cuda_gpu_trace`、`cuda_gpu_kern_sum`、`cuda_api_sum`、`cuda_api_trace` 和 `cuda_gpu_mem_time_sum` CSV，并额外生成 JSON 摘要，包含 stream 数量、kernel 数量、GPU kernel 区间并集、跨 stream 的实际重叠时间、同步 API 调用和耗时、kernel 时长分位数及各 stream 的事件统计。`kernel busy sum` 是各事件时长之和；存在并发时可能大于区间并集。Nsight kernel 时长 P95/P99 不是应用层检测耗时 P95/P99。

```bash
python3 scripts/nsys/stats.py REPORT.nsys-rep --nsys /path/to/nsys --output-dir /path/to/stats
```

GPU 时间线采样会增加运行开销。最终产线检测 P95/P99 应使用相同相机和配方另做不带 Nsight 的基线采样。
