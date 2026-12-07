# 16K 黑白双路检测与 CUDA 性能排查

记录日期为 2026-12-01。环境为 WSL2、NVIDIA RTX A4000，检测引擎为 `build/inspection_engine`。本次主要观察采集组 5 的两台 MVS 虚拟线阵黑白相机，实际检测帧为 16384 × 2048、Mono8。

## 结论

- 毛发半径从 10 改为 15 后，黑帽核从 21×21 变为 31×31，毛发处理从专用 CUDA 快速黑帽切到 OpenCV CUDA 通用形态学。各取 200 帧时，整帧中位耗时从 40.94 ms 升到 193.50 ms，约 4.7 倍。改回 10 后恢复到约 41 ms。本次记录没有显示单图试检造成持续影响。
- 单相机检测的 GPU kernel 全部在一条流上顺序执行。双相机采样看到两条检测流，约 82 秒内 kernel 实际重叠约 0.30 秒。两条流即使轮流执行，仍共享 GPU 执行时间。
- 双机总检测结果帧率从 21.75 提升到 34.75 FPS，同时每台降到约 17.4 FPS，检测队列等待 P95 升到 237～239 ms。当前双机进帧速度超过持续检测吞吐。
- 双机运行时 GPU 活跃率为 97～100%，温度 93～94°C，确认软件热降频。显存容量余量充足。当前计数器权限不足，尚未测得 SM 实际吞吐和 DRAM 带宽利用率。
- 后续把黑点和毛发半径都设为 3，最新逐帧记录证实两者共用黑帽、暗缺陷掩膜和连通域。双机吞吐对照是在毛发半径 10 时取得，合并后的持续吞吐还需单独测量。

## 黑帽半径与实现

| 毛发半径 | 椭圆结构元素 | 毛发黑帽路径 | 整帧中位耗时 |
| --- | --- | --- | ---: |
| 10 px | 21×21 | 专用 CUDA 快速黑帽 | 40.94 ms |
| 15 px | 31×31 | OpenCV CUDA 通用黑帽 | 193.50 ms |

半径 1～15 均可配置。快速黑帽特化支持 7×7、11×11、15×15 和 21×21，对应半径 3、5、7 和 10。31×31 仍在 GPU 上执行通用 OpenCV CUDA 路径，并在产生黑帽残差后单独执行阈值操作。

黑帽核指图像形态学的椭圆结构元素。CUDA kernel 指 GPU 执行的函数。快速黑帽位于 [src/cuda_detection.cu](../src/cuda_detection.cu)，和其他 CUDA 检测逻辑共用一个文件。`fast_blackhat_mask` 调用 `ellipse_extrema` 完成膨胀、腐蚀及阈值掩膜生成。若要为半径 15 加速，可复用现有算法增加 31×31 特化，并补齐对照验证。`verify-blackhat` 支持当前专用尺寸 7、11、15 和 21。扩展后应先做逐像素掩膜比对，再用代表性的 16K 原图验证检出和持续耗时。

## 单机与双机 Nsight Systems 结果

每台相机有自己的采集任务和检测流水线。GPU 模式下每条流水线使用一个检测 worker，worker 持有线程局部的 `CudaDetection` 和一条非阻塞 CUDA stream。同一采集组的两台相机需要同时出帧，才能在一份时间线上观察跨流并发。

| 指标 | 单机 | 双机 |
| --- | ---: | ---: |
| 检测结果帧率合计 | 21.75 FPS | 34.75 FPS |
| 每台检测结果帧率 | 21.75 FPS | 17.35～17.40 FPS |
| 单帧检测 P95 | 44.70 ms | 62.72～62.77 ms |
| 检测队列等待 P95 | 0.13 ms | 237.17～239.04 ms |

两轮各取 20 秒检测记录，毛发半径均为 10。帧率按结果记录数计算。检测耗时是执行 `inspect()` 的阶段耗时。内部字段 `capture_queue_wait_ms` 从已采集帧入队算到检测 worker 取帧并准备检测，页面旧标签为「采集队列等待」，这里称为「检测队列等待」。检测 P95 和队列 P95 分别统计，不能直接相加作为端到端 P95。

单机报告共有 58,310 次 kernel，均在 Stream 13，同时 Stream 7 有两次传输且未与 kernel 重叠。CPU 侧记录到 5,230 次 `cudaStreamSynchronize`，表示主机等待流完成。双机报告中 Stream 13 执行 51,762 次 kernel，Stream 14 执行 51,578 次，两个流的 kernel 区间重叠累计约 0.299 秒。少量重叠只能说明实际并发时间短，无法单独判断调度等待、热降频、计算资源或显存访问各自贡献了多少延迟。

本机报告路径为 `/tmp/inspection-online.YasGEM/group5-single.nsys-rep` 和 `/tmp/inspection-online.YasGEM/group5.nsys-rep`。前者是另存的单机基线，后者是双机报告。两份报告保存在临时目录。

## GPU 余量和热降频

| 指标 | 双机采样值 | 解读 |
| --- | --- | --- |
| GPU 活跃率 | 97～100% | 采样间隔内几乎一直有 kernel 执行 |
| GPU 温度 | 93～94°C | 已观测到 `SW Thermal Slowdown: Active` |
| SM 时钟 | 1125～1350 MHz | 现场看到的 1260 MHz 在此区间内 |
| 显存容量 | 使用 1506 MiB，可用 13651 MiB | 容量余量充足 |
| 显存读写活动 | 41～45% | 表示有读写的采样时间比例，不能换算成带宽使用百分比 |
| PCIe | Gen4 ×16，接收约 1.8～3.5 GB/s，发送约 0.3～0.6 GB/s | 采样中未见链路持续跑满 |

可用 `nvidia-smi dmon -s pucvmet -c 8` 采样，再用 `nvidia-smi -q -d TEMPERATURE,PERFORMANCE,POWER,CLOCK` 核对限频原因。Nsight GPU Metrics 在当前 WSL 环境返回 `Insufficient privilege`。需要取得 SM 和 DRAM 吞吐计数后，才能区分计算资源和显存带宽的限制。若要量化热降频的影响，可在解除热降频后按同样的相机配置、参考图和帧率重复测量。[NVIDIA 指标定义](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

## Nsight Systems 复现步骤

旧版 Nsight Systems 2024.5.1 可以抓到 CUDA API。报告诊断显示它不支持当前驱动报告的 CUDA 13.5，并退回使用 12.6 的 CUPTI。旧报告缺少 GPU 时间线。安装 Linux CLI only 的 2026.6.1 版后，使用绝对路径重新采样，已成功抓到 kernel 和 Stream ID。安装时 `_apt` 无法读取 `/root` 内本地安装包的提示出现在安装完成之后。[NVIDIA 发行说明](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html)

先验证工具链。仓库样图是 3200 × 2048 灰度图，足够验证 GPU trace。真实 16K 耗时对照应使用同一张 16384 × 2048 Mono8 原图和对应检测配置。

```bash
cd ~/ai-inspection
nsys_bin=/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys
"$nsys_bin" --version
"$nsys_bin" profile -t cuda,nvtx --sample=none --cpuctxsw=none \
  -o /tmp/inspection-trace-check --force-overwrite=true \
  ./build/inspection_engine verify-blackhat samples/white-tissue.png 21 35
"$nsys_bin" stats --report cuda_gpu_trace /tmp/inspection-trace-check.nsys-rep
```

`differences=0` 表示黑帽输出比对通过。GPU trace 是否成功要看报告能否列出 kernel 名和 `Strm`。随后在 Web 页面停止待测相机，保留 Web 服务运行。以下命令给每次采样使用独立报告目录，并在 Nsight 下重新启动组 5。

```bash
cd ~/ai-inspection
profile_dir=$(mktemp -d /tmp/inspection-online.XXXXXX)
printf '报告目录：%s\n' "$profile_dir"
cat > "$profile_dir/engine" <<WRAPPER
#!/usr/bin/env bash
exec /opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys profile \
  -t cuda,nvtx --sample=none --cpuctxsw=none \
  --duration=90 --kill=none -o "$profile_dir/group5" \
  "$PWD/build/inspection_engine" "\$@"
WRAPPER
chmod +x "$profile_dir/engine"
INSPECTION_ENGINE="$profile_dir/engine" ./ctl.sh collector-restart 5
```

采集组启动后立即在 Web 页面启动目标相机。双机对照需要两台都启动并持续出帧。90 秒窗口从采集进程启动时起算，结束后 `--kill=none` 让采集组继续运行。用下面的命令查看报告，或用 GUI 展开 GPU 的 `CUDA HW → Context → Stream`。按时间区间判断不同流的 kernel 是否重叠，另外观察拷贝与计算之间的重叠。

```bash
/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys stats \
  --report cuda_gpu_trace,cuda_api_sum "$profile_dir/group5.nsys-rep"
```

## 可复用处理与计时

黑点与毛发开启且有效核尺寸相同时，当前实现只生成一个暗缺陷处理任务。该任务共用黑帽、阈值掩膜和连通域，后续再按面积、长宽比及尺寸识别类型。两者均设 3 或均设 10 都能合并，但会改变原先使用另一尺寸的检测分支，需对代表性样本验证。

| 两台相机均设半径 3 后的逐帧计时 | 相机 1 | 相机 2 |
| --- | ---: | ---: |
| GPU Blackhat | 6.46 ms | 6.73 ms |
| GPU 暗缺陷连通域 | 2.23 ms | 2.78 ms |

毛发独立黑帽和毛发独立连通域字段归零，统计会跳过零值。共用的连通域独立记为 `gpu_dark_ccl`，页面显示「GPU 暗缺陷连通域」。启用「连通域细分计时」可在单帧详情查看标记、汇总、回读等字段。

破损与暗缺陷已共用原图上传和 GPU 灰度输入。透射破损以亮像素阈值出掩膜，参考图破损找轮廓缺失，暗缺陷来自黑帽阈值。直接合并这些二值掩膜会改变组件边界及类别。当前 `batch_ccl` 在无参考搜索区域、无异色等条件下可把不同掩膜对应的连通域提交到同一条流，然后统一等待。

| 阶段 | 会话中的 P95 / P99 | 处理位置与优化空间 |
| --- | --- | --- |
| GPU 上传 | 1.50 / 1.51 ms | 主机到 GPU 的传输。可评估双缓冲，将下一帧上传与当前帧计算重叠。 |
| 组件回读 | 3.08 / 3.11 ms | 候选框内的 32 位标签拷回主机，逐组件同步后由 CPU 生成掩膜。可评估 GPU 生成 8 位掩膜并批量回读，相同区域传输字节约为现有的四分之一。 |
| 缺陷局部图裁剪 | 2.30 / 4.16 ms | 已在 CPU 上从主机原图裁剪并复制。可评估减少复制，或在保证帧缓冲生命周期的情况下移交写盘线程。 |
| 几何后处理 | 2.32 / 2.46 ms | 已在 CPU 上提取像素并计算最小外接旋转矩形。可通过更早筛选减少精细几何计算。其计时范围包含触发的裁剪，分位数不能相加。 |
| 主机输入准备 | 2.09 / 2.19 ms | CPU 复制整帧到页锁定内存并提交上传。Mono8 无需灰度转换。可评估采集或转换直接写入页锁定帧池。 |

采集配置新增「组件掩膜批量回读」GPU 实验开关。开启后仅对通过尺寸初筛的黑点/毛发组件在 GPU 端生成 8 位 ROI 掩膜，并批量回读；CCL 内部仍保留 32 位标签，CPU 几何处理保持不变。单批 ROI 总面积超过 64 MiB 时自动回退到旧的逐组件回读。需用相同生产帧比较 `host_component_readback`、`host_geometry`、完整检测 P95/P99 和缺陷结果；`verify-blackhat` 不覆盖此路径。

采集配置还提供全帧 ROI 证据图数量上限（默认 10），该上限跨类别共享，只限制局部证据图，不截断缺陷检测、结果明细或判定。超出时可选额外保存一张带所有缺陷框的整帧概览图（最长边 4096 px）；默认关闭。ROI 图数量超限状态和省略数量会随检测记录返回。

GPU 配置新增「GPU 回退时跳过当前帧并告警」。开启后，CUDA 回退会产生 `INCOMPLETE` 未检记录，不再执行 CPU 全帧回退；记录附带 CUDA 回退原因，采集流水增加回退跳过计数。默认关闭以保持已有 CPU 回退行为。

## 彩色参考图用于 Mono8

当前相机配置校验要求 Mono8 使用目标尺寸一致的 8 位单通道参考图。彩色原图可以在页面转换成灰度后使用，转换发生在参考图准备阶段，GPU 静态参考掩膜也支持缓存。未经转换的三通道底图会触发配置校验，虚拟线阵也会检查底图与实际输出的通道数。

参考图更换可能改变破损掩膜和边缘判断。对于本次虚拟线阵，参考图也是仿真输入，换图可能改变候选数和裁剪工作量。性能对照应固定同一张灰度参考图。

## 代码入口

- [src/engine.cpp](../src/engine.cpp) 实现暗缺陷合并、检测队列计时、候选分类、参考图转换和虚拟线阵采集。
- [src/cuda_detection.cu](../src/cuda_detection.cu) 实现快速黑帽、输入上传、缺陷掩膜、连通域和组件标签回读。
- [src/collector.cpp](../src/collector.cpp) 管理每台相机的采集任务。
- [api/app.py](../api/app.py) 定义 GPU 检测线程数和参考图配置校验。
- [web/index.html](../web/index.html) 显示逐帧计时、阶段分位数和队列指标。
