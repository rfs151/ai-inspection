# 16K 黑白相机 GPU 检测性能分析

## 范围与已知条件

本文分析用户提供的一组 16K 黑白相机检测计时。采集组 3 的返回配置显示：`detection_backend=gpu`、`fast_blackhat=true`、`batch_ccl=true`、`profile=true`、`profile_ccl=true`、`warmup=true`，检测线程和写盘线程均为 1。CPU 回退快速黑帽也启用，但它只影响实际回退到 CPU 的帧。

当前可见的 `collection_settings.fast_blackhat=true` 是采集组配置，表示 CUDA 快速黑帽已打开。专用 CUDA kernel 支持 7×7、11×11、15×15 和 21×21 核，逐帧结果仅在实际使用时输出 `fast_blackhat=true`。建议同时核对该逐帧字段，以排除实际帧回退到 CPU 或未走匹配核尺寸路径的情况。

## 提供的性能数据

| 阶段 | P95 | P99 |
|---|---:|---:|
| 检测总耗时 | 45.2108 ms | 46.2201 ms |
| GPU 路径总计 | 45.21 ms | 46.22 ms |
| GPU 暗缺陷 Blackhat | 6.81 ms | 6.82 ms |
| GPU 毛发 Blackhat | 20.54 ms | 20.58 ms |
| GPU 暗缺陷掩膜 | 2.52 ms | 2.53 ms |
| GPU 毛发掩膜 | 2.52 ms | 2.53 ms |
| GPU 暗缺陷连通域 | 2.33 ms | 2.81 ms |
| GPU 毛发连通域 | 2.28 ms | 2.78 ms |
| GPU 破损掩膜 | 0.27 ms | 0.28 ms |
| GPU 破损连通域 | 2.28 ms | 2.78 ms |
| GPU 上传 | 1.55 ms | 1.58 ms |
| 主机输入准备 | 2.00 ms | 2.14 ms |
| 采集队列 / 峰值 | 0 / 4 帧 / 1 | — |
| 帧池容量 / 丢帧 | 8 / 0 | — |
| 转换失败 / 队列丢帧 | 0 / 0 | — |
| 检测完成 / 失败 | 122 / 0 | — |

毛发 Blackhat 是当前最大的单项阶段，占总检测时间约 45%。它比暗缺陷 Blackhat 多约 13.7 ms，约为其 3 倍。连通域和掩膜阶段相对较小。上传、主机输入准备和队列数据也没有显示出当前主要瓶颈。

上述阶段时间不能简单求和来复算总耗时。CUDA 事件计时和主机计时可能重叠，GPU 路径总计已包含 GPU 子阶段。P95/P99 是分位数，各阶段分位数也不能直接相加。

## 瓶颈分析

毛发核默认半径为 10，即 21×21 椭圆结构元素。启用 CUDA 快速黑帽且核尺寸为 21 时，代码走 `fast_blackhat_mask<10, 5>`，执行膨胀和腐蚀两个 CUDA kernel。专用路径另支持半径 3、5、7（核尺寸 7、11、15）。该路径使用分块共享内存和椭圆行跨度，避免通用 OpenCV 形态学滤波的开销。

采集组配置中的 `fast_blackhat=true` 表明已请求该专用路径。若对应帧也包含逐帧结果标记 `fast_blackhat=true`，则约 20.5 ms 是专用 CUDA kernel 路径的计时，而不是 `cv::cuda::createMorphologyFilter()` 路径。此时不应把优化方向放在重复创建 OpenCV filter 上。filter 本身按检测线程缓存，核尺寸不变时复用。

还需核对计时阶段映射和帧配置，确保当前 `GPU 毛发 Blackhat` 确实对应 21×21 路径。不同相机 recipe 可能设置不同的 `hair_kernel_radius`。profiling 应跳过每个检测线程的首帧，并选取稳定运行窗口。

## 优化建议

### 1. 先确认逐帧实际路径

从 `/api/results/page` 的具体检测记录中查看顶层 `fast_blackhat` 和 `detection_backend` 字段，并确认相机对应的 `hair_kernel_radius`。若 `fast_blackhat` 字段缺失，检查该帧是否 CUDA 回退、是否实际检测毛发，以及对应核尺寸是否为 7、11、15 或 21。

### 2. 做单变量 A/B 对照

保持相机、图像、检测阈值、线程数、帧率和采集配置不变，每次只切换一个选项。分别测量 CUDA 快速黑帽关闭和开启的结果，记录逐帧毛发 Blackhat P95/P99、总检测 P95/P99、判定差异和缺陷证据。每组至少收集数百帧，跳过 `first_frame=true` 的首帧。关闭快速黑帽只是诊断基线，不预设它一定更快或更慢。

### 3. 检查 21×21 专用 kernel 的实现效率

若 A/B 确认专用路径仍耗时约 20 ms，重点分析 `ellipse_extrema` 的访存和同步。当前线程块为 32×8，半径 10 时 tile 带 halo，kernel 对每个输出行遍历椭圆跨度，并做多级水平极值归约。可以试验不同 block 高度、每线程输出多个相邻像素以复用 halo、减少共享内存同步，以及两阶段膨胀/腐蚀的中间数据布局。每次改动都应跑 `verify-blackhat` 的逐像素比较，再用真实 16K 图像做计时。

### 4. 比较 OpenCV CUDA 与专用路径

在相同图像、核、阈值和设备上测量 `cv::cuda::createMorphologyFilter()` 与专用 kernel。该专用实现不保证在所有 GPU、OpenCV 构建或图像尺寸上都更快。以实测的 Blackhat 分位数和端到端检测时间选择路径。

### 5. 其他可观察项

当前队列没有积压、没有丢帧，转换失败和检测失败均为 0，因此不建议先扩大队列或增加帧池容量。单检测线程意味着没有检测工作线程并行，但应先排除单阶段 kernel 的耗时，再评估增加线程后 GPU 争用、显存占用和帧延迟的变化。启动预热主要降低首帧初始化影响，不会降低稳定帧的 21×21 黑帽时间。合并连通域同步针对 CCL 阶段，也不会直接降低 Blackhat 时间。

## 建议的下一步

先从真实检测记录确认逐帧 `fast_blackhat=true`，并确认毛发核半径为 10。然后在相同条件下测一组 CUDA 快速黑帽关闭的基线。若专用路径明确更快，保留它并进一步剖析 21×21 kernel；若没有改善，则比较 OpenCV CUDA 路径。完成逐像素一致性验证和稳定帧性能对照后，再决定是否将实验 kernel 作为默认配置。

## 代码位置

- `src/cuda_detection.cu`：快速黑帽开关、7×7/11×11/15×15/21×21 专用 CUDA kernel、CUDA 形态学 filter 缓存。
- `src/engine.cpp`：逐帧 `fast_blackhat` 标记和检测时间记录。
- `web/index.html`：分段计时显示名称和采集配置选项。
