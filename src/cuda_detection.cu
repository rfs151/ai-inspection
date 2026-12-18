#include "collector.h"
#include "cuda_detection.h"

#include <cuda_runtime.h>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string_view>
#include <tuple>

namespace inspection_cuda {
void label_components(const cv::cuda::GpuMat&, cv::cuda::GpuMat&, unsigned char*, cudaStream_t);
}

cv::MatAllocator* pinned_frame_allocator() {
    static auto* allocator = cv::cuda::HostMem::getAllocator(cv::cuda::HostMem::PAGE_LOCKED);
    return allocator;
}

bool is_pinned_frame(const cv::Mat& frame) {
    return frame.u && frame.u->currAllocator == pinned_frame_allocator();
}

namespace {
void upload_pinned(const cv::Mat& src, cv::cuda::GpuMat& dst, cv::cuda::HostMem& memory,
                   cv::cuda::Stream& stream) {
    if (is_pinned_frame(src)) {
        dst.upload(src, stream);
        return;
    }
    memory.create(src.size(), src.type());
    src.copyTo(memory.createMatHeader());
    dst.upload(memory, stream);
}

// Damage and stain masks can contain many isolated regions on textured/color
// frames. Keep the hash table sparsely loaded to avoid false GPU fallback on
// noisy masks, while bounding the per-pixel linear-probe work in summarize().
constexpr int slots_count = 262144;
constexpr int max_summary_probes = 1024;

struct Summary {
    int label, area, reverse_x, reverse_y, max_x, max_y;
    unsigned maximum;
};

struct Count { int size, overflow; };

struct ComponentMaskRegion {
    int x, y, width, height, label;
    size_t offset;
};

struct ComponentPointRegion {
    int x, y, width, height, label, capacity;
    size_t offset;
};

struct EvidenceCropRegion {
    int x, y, width, height, out_width, out_height, channels;
    size_t offset;
};

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) CV_Error(cv::Error::GpuApiCallError, cudaGetErrorString(status));
}

void record_event(cudaEvent_t& event, cudaStream_t stream) {
    if (!event) check_cuda(cudaEventCreate(&event));
    check_cuda(cudaEventRecord(event, stream));
}

constexpr bool supports_fast_blackhat(int size) {
    return size == 5 || size == 7 || size == 11 || size == 15 || size == 21;
}

bool fast_blackhat_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("INSPECTION_FAST_BLACKHAT");
        return value && std::string_view(value) == "1";
    }();
    return engine_context ? engine_context->options.fast_blackhat.value_or(enabled) : enabled;
}

bool fused_fast_blackhat_enabled() {
    return engine_context && engine_context->options.fused_fast_blackhat.value_or(false);
}

struct RowSpan {
    int radius, level;
};

template<int Radius>
struct EllipseSpans {
    RowSpan rows[2 * Radius + 1];
};

template<int Radius>
EllipseSpans<Radius> ellipse_spans() {
    const auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * Radius + 1, 2 * Radius + 1});
    EllipseSpans<Radius> result{};
    for (int y = 0; y < kernel.rows; ++y) {
        int left = 0;
        while (!kernel.at<unsigned char>(y, left)) ++left;
        const int length = 2 * (Radius - left) + 1;
        int level = 0;
        while ((2 << level) <= length) ++level;
        result.rows[y] = {Radius - left, level};
    }
    return result;
}

__device__ int reflect101(int index, int size) {
    // The halo radius is smaller than the frame dimension.
    return index < 0 ? -index : index >= size ? 2 * size - index - 2 : index;
}

constexpr int blackhat_block_x = 32, blackhat_block_y = 16;

template<bool Erode>
__device__ unsigned char extreme(unsigned char a, unsigned char b) {
    return Erode ? (a < b ? a : b) : (a > b ? a : b);
}

template<int Radius, int Levels, bool Erode>
__global__ void ellipse_extrema(cv::cuda::PtrStepSz<unsigned char> source,
                                cv::cuda::PtrStepSz<unsigned char> original,
                                cv::cuda::PtrStepSz<unsigned char> destination,
                                EllipseSpans<Radius> spans, int contrast) {
    constexpr int tile_width = blackhat_block_x + 2 * Radius;
    constexpr int tile_height = blackhat_block_y + 2 * Radius;
    __shared__ unsigned char tile[Levels][tile_height][tile_width];
    const int origin_x = blockIdx.x * blackhat_block_x;
    const int origin_y = blockIdx.y * blackhat_block_y;
    const int lane = threadIdx.y * blackhat_block_x + threadIdx.x;
    // Load only the tile and halo used by valid output threads in edge blocks.
    const int load_width = min(blackhat_block_x, source.cols - origin_x) + 2 * Radius;
    const int load_height = min(blackhat_block_y, source.rows - origin_y) + 2 * Radius;
    for (int i = lane; i < load_width * load_height; i += blackhat_block_x * blackhat_block_y) {
        const int y = i / load_width, x = i % load_width;
        tile[0][y][x] = source(reflect101(origin_y + y - Radius, source.rows),
                               reflect101(origin_x + x - Radius, source.cols));
    }
    __syncthreads();
    // Store horizontal extrema for spans of 1, 2, 4, ... pixels.
    for (int level = 1; level < Levels; ++level) {
        const int half = 1 << (level - 1);
        const int keep_width = load_width - 2 * half + 1;
        for (int i = lane; i < keep_width * load_height; i += blackhat_block_x * blackhat_block_y) {
            const int y = i / keep_width, x = i % keep_width;
            tile[level][y][x] = extreme<Erode>(tile[level - 1][y][x], tile[level - 1][y][x + half]);
        }
        __syncthreads();
    }
    const int x = origin_x + threadIdx.x, y = origin_y + threadIdx.y;
    if (x >= source.cols || y >= source.rows) return;
    unsigned char value = Erode ? 255 : 0;
    for (int row = 0; row < 2 * Radius + 1; ++row) {
        const auto span = spans.rows[row];
        const int left = threadIdx.x + Radius - span.radius;
        const int right = threadIdx.x + Radius + span.radius + 1 - (1 << span.level);
        const int tile_y = threadIdx.y + row;
        // Overlapping extrema are exact because min and max are idempotent.
        value = extreme<Erode>(value, extreme<Erode>(tile[span.level][tile_y][left],
                                                     tile[span.level][tile_y][right]));
    }
    if constexpr (Erode)
        destination(y, x) = int(value) - original(y, x) > contrast ? 255 : 0;
    else
        destination(y, x) = value;
}

// Exact two-stage blackhat in one CTA launch. Each block loads the source halo
// for both morphology stages, forms the dilated halo in shared memory, then
// reuses the extrema tile to erode it and threshold against the original.
template<int Radius, int Levels>
__global__ void fused_ellipse_blackhat(cv::cuda::PtrStepSz<unsigned char> source,
                                       cv::cuda::PtrStepSz<unsigned char> destination,
                                       EllipseSpans<Radius> spans, int contrast) {
    constexpr int source_width = blackhat_block_x + 4 * Radius;
    constexpr int source_height = blackhat_block_y + 4 * Radius;
    constexpr int max_intermediate_width = blackhat_block_x + 2 * Radius;
    constexpr int max_intermediate_height = blackhat_block_y + 2 * Radius;
    __shared__ unsigned char tile[Levels][source_height][source_width];
    __shared__ unsigned char dilated[max_intermediate_height][max_intermediate_width];
    const int origin_x = blockIdx.x * blackhat_block_x;
    const int origin_y = blockIdx.y * blackhat_block_y;
    const int lane = threadIdx.y * blackhat_block_x + threadIdx.x;
    const int output_width = min(blackhat_block_x, source.cols - origin_x);
    const int output_height = min(blackhat_block_y, source.rows - origin_y);
    const int intermediate_width = output_width + 2 * Radius;
    const int intermediate_height = output_height + 2 * Radius;
    const int load_width = output_width + 4 * Radius;
    const int load_height = output_height + 4 * Radius;
    for (int i = lane; i < load_width * load_height; i += blackhat_block_x * blackhat_block_y) {
        const int y = i / load_width, x = i % load_width;
        tile[0][y][x] = source(reflect101(origin_y + y - 2 * Radius, source.rows),
                               reflect101(origin_x + x - 2 * Radius, source.cols));
    }
    __syncthreads();
    for (int level = 1; level < Levels; ++level) {
        const int half = 1 << (level - 1);
        const int keep_width = load_width - 2 * half + 1;
        for (int i = lane; i < keep_width * load_height; i += blackhat_block_x * blackhat_block_y) {
            const int y = i / keep_width, x = i % keep_width;
            tile[level][y][x] = extreme<false>(tile[level - 1][y][x], tile[level - 1][y][x + half]);
        }
        __syncthreads();
    }
    for (int i = lane; i < intermediate_width * intermediate_height; i += blackhat_block_x * blackhat_block_y) {
        const int x = i % intermediate_width, y = i / intermediate_width;
        const int center_x = reflect101(origin_x + x - Radius, source.cols) - (origin_x - 2 * Radius);
        const int center_y = reflect101(origin_y + y - Radius, source.rows) - (origin_y - 2 * Radius);
        unsigned char value = 0;
        for (int row = 0; row < 2 * Radius + 1; ++row) {
            const auto span = spans.rows[row];
            const int left = center_x - span.radius;
            const int right = center_x + span.radius + 1 - (1 << span.level);
            const int tile_y = center_y - Radius + row;
            value = extreme<false>(value, extreme<false>(tile[span.level][tile_y][left],
                                                         tile[span.level][tile_y][right]));
        }
        dilated[y][x] = value;
    }
    __syncthreads();
    for (int i = lane; i < intermediate_width * intermediate_height; i += blackhat_block_x * blackhat_block_y) {
        const int y = i / intermediate_width, x = i % intermediate_width;
        tile[0][y][x] = dilated[y][x];
    }
    __syncthreads();
    for (int level = 1; level < Levels; ++level) {
        const int half = 1 << (level - 1);
        const int keep_width = intermediate_width - 2 * half + 1;
        for (int i = lane; i < keep_width * intermediate_height; i += blackhat_block_x * blackhat_block_y) {
            const int y = i / keep_width, x = i % keep_width;
            tile[level][y][x] = extreme<true>(tile[level - 1][y][x], tile[level - 1][y][x + half]);
        }
        __syncthreads();
    }
    const int x = origin_x + threadIdx.x, y = origin_y + threadIdx.y;
    if (threadIdx.x >= output_width || threadIdx.y >= output_height) return;
    unsigned char value = 255;
    for (int row = 0; row < 2 * Radius + 1; ++row) {
        const auto span = spans.rows[row];
        const int left = threadIdx.x + Radius - span.radius;
        const int right = threadIdx.x + Radius + span.radius + 1 - (1 << span.level);
        value = extreme<true>(value, extreme<true>(tile[span.level][threadIdx.y + row][left],
                                                   tile[span.level][threadIdx.y + row][right]));
    }
    destination(y, x) = int(value) - source(y, x) > contrast ? 255 : 0;
}

template<int Radius, int Levels>
void fast_blackhat_mask(const cv::cuda::GpuMat& luma, cv::cuda::GpuMat& dilated,
                        cv::cuda::GpuMat& mask, int contrast, cv::cuda::Stream& stream) {
    static const auto spans = ellipse_spans<Radius>();
    dilated.create(luma.size(), CV_8UC1);
    mask.create(luma.size(), CV_8UC1);
    const dim3 block(blackhat_block_x, blackhat_block_y);
    const dim3 grid((luma.cols + block.x - 1) / block.x, (luma.rows + block.y - 1) / block.y);
    const auto raw = cv::cuda::StreamAccessor::getStream(stream);
    ellipse_extrema<Radius, Levels, false><<<grid, block, 0, raw>>>(luma, luma, dilated, spans, contrast);
    check_cuda(cudaGetLastError());
    ellipse_extrema<Radius, Levels, true><<<grid, block, 0, raw>>>(dilated, luma, mask, spans, contrast);
    check_cuda(cudaGetLastError());
}

template<int Radius, int Levels>
void fused_fast_blackhat_mask(const cv::cuda::GpuMat& luma, cv::cuda::GpuMat& mask,
                              int contrast, cv::cuda::Stream& stream) {
    static const auto spans = ellipse_spans<Radius>();
    mask.create(luma.size(), CV_8UC1);
    const dim3 block(blackhat_block_x, blackhat_block_y);
    const dim3 grid((luma.cols + block.x - 1) / block.x, (luma.rows + block.y - 1) / block.y);
    const auto raw = cv::cuda::StreamAccessor::getStream(stream);
    fused_ellipse_blackhat<Radius, Levels><<<grid, block, 0, raw>>>(luma, mask, spans, contrast);
    check_cuda(cudaGetLastError());
}

void fused_fast_blackhat_mask(const cv::cuda::GpuMat& luma, cv::cuda::GpuMat& mask,
                              int size, int contrast, cv::cuda::Stream& stream) {
    switch (size) {
        case 5: fused_fast_blackhat_mask<2, 3>(luma, mask, contrast, stream); break;
        case 7: fused_fast_blackhat_mask<3, 3>(luma, mask, contrast, stream); break;
        case 11: fused_fast_blackhat_mask<5, 4>(luma, mask, contrast, stream); break;
        case 15: fused_fast_blackhat_mask<7, 4>(luma, mask, contrast, stream); break;
        case 21: fused_fast_blackhat_mask<10, 5>(luma, mask, contrast, stream); break;
        default: CV_Error(cv::Error::StsBadArg, "Unsupported fused fast blackhat kernel size");
    }
}

void fast_blackhat_mask(const cv::cuda::GpuMat& luma, cv::cuda::GpuMat& dilated, cv::cuda::GpuMat& mask,
                        int size, int contrast, cv::cuda::Stream& stream) {
    switch (size) {
        case 5: fast_blackhat_mask<2, 3>(luma, dilated, mask, contrast, stream); break;
        case 7: fast_blackhat_mask<3, 3>(luma, dilated, mask, contrast, stream); break;
        case 11: fast_blackhat_mask<5, 4>(luma, dilated, mask, contrast, stream); break;
        case 15: fast_blackhat_mask<7, 4>(luma, dilated, mask, contrast, stream); break;
        case 21: fast_blackhat_mask<10, 5>(luma, dilated, mask, contrast, stream); break;
        default: CV_Error(cv::Error::StsBadArg, "Unsupported fast blackhat kernel size");
    }
}

__global__ void summarize(cv::cuda::PtrStepSz<int> labels, cv::cuda::PtrStepSz<float> delta,
                          Summary* slots, Count* count) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= labels.cols || y >= labels.rows) return;
    const int label = labels(y, x);
    if (label == 0) return;
    // Hash across the full 262144-slot table.
    unsigned slot = (unsigned(label) * 2654435761u) >> 14;
    for (int probe = 0; probe < max_summary_probes; ++probe, slot = (slot + 1) & (slots_count - 1)) {
        auto& summary = slots[slot];
        const int current = atomicCAS(&summary.label, 0, label);
        if (current != 0 && current != label) continue;
        atomicAdd(&summary.area, 1);
        atomicMax(&summary.reverse_x, labels.cols - 1 - x);
        atomicMax(&summary.reverse_y, labels.rows - 1 - y);
        atomicMax(&summary.max_x, x);
        atomicMax(&summary.max_y, y);
        if (delta.data) atomicMax(&summary.maximum, __float_as_uint(delta(y, x)));
        return;
    }
    atomicExch(&count->overflow, 1);
}

__global__ void compact(const Summary* slots, Summary* results, Count* count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots_count && slots[i].label) results[atomicAdd(&count->size, 1)] = slots[i];
}

__global__ void make_component_masks(cv::cuda::PtrStepSzi labels, unsigned char* masks,
                                     const ComponentMaskRegion* regions) {
    const auto region = regions[blockIdx.z];
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < region.width && y < region.height) {
        masks[region.offset + size_t(y) * region.width + x] =
            labels(region.y + y, region.x + x) == region.label ? 255 : 0;
    }
}

__global__ void compact_component_points(cv::cuda::PtrStepSzi labels, const ComponentPointRegion* regions,
                                          int* counts, int* points) {
    const auto region = regions[blockIdx.z];
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < region.width && y < region.height && labels(region.y + y, region.x + x) == region.label) {
        const int index = atomicAdd(counts + blockIdx.z, 1);
        if (index < region.capacity) points[region.offset + index] = y * region.width + x;
    }
}

__global__ void resize_evidence_crops(cv::cuda::PtrStepSz<unsigned char> source,
                                      const EvidenceCropRegion* regions, unsigned char* output) {
    const auto region = regions[blockIdx.z];
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= region.out_width || y >= region.out_height) return;
    const double scale_x = double(region.width) / region.out_width;
    const double scale_y = double(region.height) / region.out_height;
    const double left = x * scale_x, right = (x + 1) * scale_x;
    const double top = y * scale_y, bottom = (y + 1) * scale_y;
    const int first_x = static_cast<int>(floor(left)), last_x = static_cast<int>(ceil(right));
    const int first_y = static_cast<int>(floor(top)), last_y = static_cast<int>(ceil(bottom));
    for (int channel = 0; channel < region.channels; ++channel) {
        double sum = 0, weight_sum = 0;
        for (int sy = first_y; sy < last_y; ++sy) {
            const double wy = fmin(bottom, sy + 1.0) - fmax(top, double(sy));
            for (int sx = first_x; sx < last_x; ++sx) {
                const double wx = fmin(right, sx + 1.0) - fmax(left, double(sx));
                const double weight = wx * wy;
                sum += source(region.y + sy, (region.x + sx) * region.channels + channel) * weight;
                weight_sum += weight;
            }
        }
        const size_t index = region.offset + (size_t(y) * region.out_width + x) * region.channels + channel;
        output[index] = static_cast<unsigned char>(__double2int_rn(sum / weight_sum));
    }
}

// A device shares one exact OpenCV float-Lab lookup across all detection workers.
cv::cuda::GpuMat lab_palette() {
    static std::mutex mutex;
    static std::map<int, cv::cuda::GpuMat> palettes;
    std::lock_guard<std::mutex> lock(mutex);
    const int device = cv::cuda::getDevice();
    auto existing = palettes.find(device);
    if (existing != palettes.end()) return existing->second;

    cv::cuda::GpuMat palette(4096, 4096, CV_32FC3);
    cv::Mat bytes(16, 4096, CV_8UC3), normalized, lab;
    for (int red = 0; red < 256; ++red) {
        auto* pixels = bytes.ptr<cv::Vec3b>();
        for (int green = 0; green < 256; ++green)
            for (int blue = 0; blue < 256; ++blue)
                pixels[green * 256 + blue] = cv::Vec3b(blue, green, red);
        bytes.convertTo(normalized, CV_32F, 1.0 / 255);
        cv::cvtColor(normalized, lab, cv::COLOR_BGR2Lab);
        palette.rowRange(red * 16, red * 16 + 16).upload(lab);
    }
    palettes.emplace(device, palette);
    return palette;
}

__global__ void color_difference(cv::cuda::PtrStepSz<unsigned char> frame, int channels,
                                 cv::cuda::PtrStepSz<float3> palette, cv::cuda::PtrStepSz<float3> reference,
                                 cv::cuda::PtrStepSz<float> delta, cv::cuda::PtrStepSz<unsigned char> mask,
                                 double threshold, double min_chroma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= reference.cols || y >= reference.rows) return;
    const auto* pixel = frame.ptr(y) + x * channels;
    const int index = (pixel[2] << 16) | (pixel[1] << 8) | pixel[0];
    const auto a = palette(index >> 12, index & 4095), b = reference(y, x);
    const float l = a.x - b.x, u = a.y - b.y, v = a.z - b.z;
    const float chroma2 = __fadd_rn(__fmul_rn(u, u), __fmul_rn(v, v));
    const float distance2 = __fadd_rn(__fadd_rn(__fmul_rn(l, l), __fmul_rn(u, u)), __fmul_rn(v, v));
    const float value = chroma2 > min_chroma * min_chroma ? sqrtf(distance2) : 0;
    delta(y, x) = value;
    mask(y, x) = value >= static_cast<float>(threshold) ? 255 : 0;
}

__global__ void rgb_color_difference(cv::cuda::PtrStepSz<unsigned char> frame, int channels,
                                     cv::cuda::PtrStepSz<unsigned char> reference,
                                     cv::cuda::PtrStepSz<float> delta,
                                     cv::cuda::PtrStepSz<unsigned char> mask, int threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= reference.cols || y >= reference.rows) return;
    const auto* current = frame.ptr(y) + x * channels;
    const auto* paper = reference.ptr(y) + x * channels;
    const int d0 = int(current[0]) - int(paper[0]);
    const int d1 = int(current[1]) - int(paper[1]);
    const int d2 = int(current[2]) - int(paper[2]);
    const int spread = max(d0, max(d1, d2)) - min(d0, min(d1, d2));
    const int paper_level = max(32, max(int(paper[0]), max(int(paper[1]), int(paper[2]))));
    delta(y, x) = static_cast<float>(spread);
    mask(y, x) = spread >= threshold && spread >= 0.02 * paper_level ? 255 : 0;
}

dim3 grid_for(int width, int height) {
    return {static_cast<unsigned>((width + 31) / 32), static_cast<unsigned>((height + 7) / 8)};
}

__global__ void downsample_area(cv::cuda::PtrStepSz<unsigned char> source,
                                cv::cuda::PtrStepSz<unsigned char> destination) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= destination.cols || y >= destination.rows) return;
    const int x0 = x * source.cols / destination.cols;
    const int x1 = max(x0 + 1, (x + 1) * source.cols / destination.cols);
    const int y0 = y * source.rows / destination.rows;
    const int y1 = max(y0 + 1, (y + 1) * source.rows / destination.rows);
    int sum = 0, count = 0;
    for (int sy = y0; sy < y1; ++sy)
        for (int sx = x0; sx < x1; ++sx) {
            sum += source(sy, sx);
            ++count;
        }
    destination(y, x) = static_cast<unsigned char>((sum + count / 2) / count);
}

__global__ void upsample_nearest(cv::cuda::PtrStepSz<unsigned char> source,
                                 cv::cuda::PtrStepSz<unsigned char> destination) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < destination.cols && y < destination.rows)
        destination(y, x) = source(y * source.rows / destination.rows,
                                   x * source.cols / destination.cols);
}

__global__ void downsample_color8(cv::cuda::PtrStepSz<uchar3> source,
                                  cv::cuda::PtrStepSz<uchar3> destination) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= destination.cols || y >= destination.rows) return;
    const int x0 = x * source.cols / destination.cols;
    const int x1 = max(x0 + 1, (x + 1) * source.cols / destination.cols);
    const int y0 = y * source.rows / destination.rows;
    const int y1 = max(y0 + 1, (y + 1) * source.rows / destination.rows);
    int b = 0, g = 0, r = 0, count = 0;
    for (int sy = y0; sy < y1; ++sy)
        for (int sx = x0; sx < x1; ++sx) {
            const auto pixel = source(sy, sx);
            b += pixel.x; g += pixel.y; r += pixel.z; ++count;
        }
    destination(y, x) = make_uchar3((b + count / 2) / count,
                                    (g + count / 2) / count,
                                    (r + count / 2) / count);
}

__global__ void downsample_color32(cv::cuda::PtrStepSz<float3> source,
                                   cv::cuda::PtrStepSz<float3> destination) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= destination.cols || y >= destination.rows) return;
    const int x0 = x * source.cols / destination.cols;
    const int x1 = max(x0 + 1, (x + 1) * source.cols / destination.cols);
    const int y0 = y * source.rows / destination.rows;
    const int y1 = max(y0 + 1, (y + 1) * source.rows / destination.rows);
    float c0 = 0, c1 = 0, c2 = 0;
    int count = 0;
    for (int sy = y0; sy < y1; ++sy)
        for (int sx = x0; sx < x1; ++sx) {
            const auto pixel = source(sy, sx);
            c0 += pixel.x; c1 += pixel.y; c2 += pixel.z; ++count;
        }
    destination(y, x) = make_float3(c0 / count, c1 / count, c2 / count);
}
}

CudaDetection::~CudaDetection() {
    drain();
    for (const auto& events : events_) {
        if (events.start) cudaEventDestroy(events.start);
        if (events.end) cudaEventDestroy(events.end);
    }
    for (const auto& events : label_events_) {
        if (events.labeled) cudaEventDestroy(events.labeled);
        if (events.summarized) cudaEventDestroy(events.summarized);
    }
}

void CudaDetection::drain() noexcept {
    // On failure, finish any submitted work before the fallback reuses pinned buffers.
    cudaStreamSynchronize(cv::cuda::StreamAccessor::getStream(stream_));
}

void CudaDetection::begin_profile(bool enabled, bool detailed_labels) {
    profiling_ = enabled;
    profiling_labels_ = enabled && detailed_labels;
    used_fast_blackhat_ = false;
    used_fused_fast_blackhat_ = false;
    batch_wait_ms_ = 0;
    if (enabled) {
        for (auto& events : events_) events.recorded = false;
        if (profiling_labels_)
            for (auto& events : label_events_) events.wait = 0;
    }
}

void CudaDetection::start_phase(CudaPhase phase) {
    if (!profiling_) return;
    auto& events = events_[static_cast<size_t>(phase)];
    if (!events.start) check_cuda(cudaEventCreate(&events.start));
    if (!events.end) check_cuda(cudaEventCreate(&events.end));
    check_cuda(cudaEventRecord(events.start, cv::cuda::StreamAccessor::getStream(stream_)));
}

void CudaDetection::end_phase(CudaPhase phase) {
    if (!profiling_) return;
    auto& events = events_[static_cast<size_t>(phase)];
    check_cuda(cudaEventRecord(events.end, cv::cuda::StreamAccessor::getStream(stream_)));
    events.recorded = true;
}

void CudaDetection::read_profile(CudaTimings& timings, CudaLabelTimings* label_timings) const {
    for (size_t i = 0; i < events_.size(); ++i) {
        const auto& events = events_[i];
        if (events.recorded)
            check_cuda(cudaEventElapsedTime(&timings[i], events.start, events.end));
    }
    if (label_timings) {
        for (size_t i = 0; i < cuda_label_phases.size(); ++i) {
            const auto& phase = events_[static_cast<size_t>(cuda_label_phases[i])];
            if (!phase.recorded) continue;
            const auto& labels = label_events_[i];
            auto& time = (*label_timings)[i];
            check_cuda(cudaEventElapsedTime(&time.label, phase.start, labels.labeled));
            check_cuda(cudaEventElapsedTime(&time.summarize, labels.labeled, labels.summarized));
            check_cuda(cudaEventElapsedTime(&time.readback, labels.summarized, phase.end));
            time.wait = labels.wait;
        }
    }
}

cv::Mat CudaDetection::mono_input_buffer(cv::Size size) {
    host_input_.create(size, CV_8UC1);
    return host_input_.createMatHeader();
}

const cv::cuda::GpuMat& CudaDetection::gray(const cv::Mat& frame, CudaDetection* color) {
    // The capture lease survives all streams using this frame. CPU Mono8
    // conversion already writes into host_input_ and needs no staging copy.
    const bool direct = is_pinned_frame(frame);
    if (!direct && frame.data != host_input_.data) {
        host_input_.create(frame.size(), frame.type());
        frame.copyTo(host_input_.createMatHeader());
    }
    start_phase(CudaPhase::upload);
    if (direct) input_.upload(frame, stream_);
    else input_.upload(host_input_, stream_);
    end_phase(CudaPhase::upload);
    if (color) {
        if (!uploaded_) uploaded_.emplace(cv::cuda::Event::DISABLE_TIMING);
        uploaded_->record(stream_);
        color->stream_.waitEvent(*uploaded_);
        color->input_ = input_;
    }
    if (frame.channels() == 1) return input_;
    start_phase(CudaPhase::grayscale);
    cv::cuda::cvtColor(input_, luma_, frame.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY, 0, stream_);
    end_phase(CudaPhase::grayscale);
    return luma_;
}

void CudaDetection::capture_stage(const ImageStageSink& stages, const char* name, const cv::cuda::GpuMat& image) {
    if (!stages) return;
    stream_.waitForCompletion();
    cv::Mat pixels;
    image.download(pixels);
    stages(name, pixels);
}

const cv::cuda::GpuMat& CudaDetection::dark(const cv::cuda::GpuMat& luma, const cv::Mat& kernel,
                                           int contrast, int close_radius,
                                           bool separate_hair,
                                           const cv::cuda::GpuMat* additional_gpu_mask,
                                           const ImageStageSink& stages) {
    if (luma.cols < kernel.cols || luma.rows < kernel.rows) throw CudaFrameFallback{"small_frame"};
    auto& filters = separate_hair ? hair_filters_ : spot_filters_;
    const bool fast = fast_blackhat_enabled() && supports_fast_blackhat(kernel.cols);
    if (filters.size != kernel.size()) {
        filters.blackhat.release();
        filters.size = kernel.size();
    }
    if (!fast && !filters.blackhat)
        filters.blackhat = cv::cuda::createMorphologyFilter(cv::MORPH_BLACKHAT, CV_8UC1, kernel);
    if (close_radius && close_radius != close_radius_) {
        const int width = 2 * close_radius + 1;
        close_ = cv::cuda::createMorphologyFilter(cv::MORPH_CLOSE, CV_8UC1,
                                                cv::getStructuringElement(cv::MORPH_ELLIPSE, {width, width}));
        close_radius_ = close_radius;
    }
    const auto blackhat_phase = separate_hair ? CudaPhase::hair_blackhat : CudaPhase::blackhat;
    const auto mask_phase = separate_hair ? CudaPhase::hair_mask : CudaPhase::dark_mask;
    start_phase(blackhat_phase);
    if (fast) {
        if (fused_fast_blackhat_enabled()) {
            fused_fast_blackhat_mask(luma, mask_, kernel.cols, contrast, stream_);
            used_fused_fast_blackhat_ = true;
        } else {
            fast_blackhat_mask(luma, blackhat_dilated_, mask_, kernel.cols, contrast, stream_);
        }
        used_fast_blackhat_ = true;
    } else {
        filters.blackhat->apply(luma, residual_, stream_);
        capture_stage(stages, "blackhat", residual_);
    }
    end_phase(blackhat_phase);
    start_phase(mask_phase);
    if (!fast) cv::cuda::threshold(residual_, mask_, contrast, 255, cv::THRESH_BINARY, stream_);
    if (additional_gpu_mask && !additional_gpu_mask->empty()) {
        if (additional_gpu_mask->size() != luma.size() || additional_gpu_mask->type() != CV_8UC1)
            throw std::runtime_error("Large dark GPU mask dimensions do not match the camera frame");
        cv::cuda::bitwise_or(mask_, *additional_gpu_mask, mask_, cv::noArray(), stream_);
    }
    if (close_radius) capture_stage(stages, "threshold", mask_);
    if (close_radius) close_->apply(mask_, residual_, stream_);
    end_phase(mask_phase);
    capture_stage(stages, "candidate-mask", close_radius ? residual_ : mask_);
    return close_radius ? residual_ : mask_;
}

const cv::cuda::GpuMat& CudaDetection::large_dark_mask(const cv::cuda::GpuMat& luma, int contrast,
                                                     const ImageStageSink& stages) {
    constexpr double scale = 0.25;
    constexpr double sigma = 25.0 * scale / 1.4142135623730951;
    constexpr int blur_size = 27; // Two passes approximate the original 6.25 px sigma.
    const cv::Size reduced_size(std::max(1, cvRound(luma.cols * scale)),
                                std::max(1, cvRound(luma.rows * scale)));
    if (!large_dark_blur_) {
        large_dark_blur_ = cv::cuda::createGaussianFilter(CV_8UC1, CV_8UC1, {blur_size, blur_size},
                                                         sigma, sigma, cv::BORDER_REPLICATE);
        large_dark_blur_second_ = cv::cuda::createGaussianFilter(CV_8UC1, CV_8UC1, {blur_size, blur_size},
                                                                sigma, sigma, cv::BORDER_REPLICATE);
    }
    reduced_luma_.create(reduced_size, CV_8UC1);
    start_phase(CudaPhase::large_dark_mask);
    downsample_area<<<grid_for(reduced_size.width, reduced_size.height), dim3(32, 8), 0,
                      cv::cuda::StreamAccessor::getStream(stream_)>>>(luma, reduced_luma_);
    check_cuda(cudaGetLastError());
    large_dark_blur_->apply(reduced_luma_, blur_intermediate_, stream_);
    large_dark_blur_second_->apply(blur_intermediate_, paper_level_, stream_);
    cv::cuda::subtract(paper_level_, reduced_luma_, large_dark_difference_, cv::noArray(), -1, stream_);
    cv::cuda::threshold(large_dark_difference_, reduced_dark_mask_, contrast, 255, cv::THRESH_BINARY, stream_);

    // Most frames have little foreground, so avoid a CPU round trip entirely.
    // Only run exact component filtering when total foreground could contain an
    // over-limit component. This preserves the original per-component rule.
    const int max_area = std::max(1, cvRound(reduced_size.area() * 0.10));
    // countNonZero's scalar overload uses the default stream. Finish our nonblocking
    // stream first so the foreground count always belongs to the current frame.
    stream_.waitForCompletion();
    if (cv::cuda::countNonZero(reduced_dark_mask_) > max_area) {
        host_reduced_dark_mask_.create(reduced_size, CV_8UC1);
        reduced_dark_mask_.download(host_reduced_dark_mask_, stream_);
        stream_.waitForCompletion();
        cv::Mat reduced_mask = host_reduced_dark_mask_.createMatHeader();
        cv::Mat labels, stats, centers;
        const int count = cv::connectedComponentsWithStats(reduced_mask, labels, stats, centers);
        for (int label = 1; label < count; ++label) {
            if (stats.at<int>(label, cv::CC_STAT_AREA) > max_area)
                reduced_mask.setTo(0, labels == label);
        }
        reduced_dark_mask_.upload(host_reduced_dark_mask_, stream_);
    }
    full_dark_mask_.create(luma.size(), CV_8UC1);
    upsample_nearest<<<grid_for(luma.cols, luma.rows), dim3(32, 8), 0,
                       cv::cuda::StreamAccessor::getStream(stream_)>>>(reduced_dark_mask_, full_dark_mask_);
    check_cuda(cudaGetLastError());
    end_phase(CudaPhase::large_dark_mask);
    capture_stage(stages, "candidate-mask", full_dark_mask_);
    return full_dark_mask_;
}

int blackhat_mask_differences(const cv::Mat& image, int size, int contrast, bool fused) {
    if (!supports_fast_blackhat(size) || image.type() != CV_8UC1 ||
        image.cols < size || image.rows < size ||
        contrast < 0 || contrast > 255)
        throw std::runtime_error("Blackhat verification needs Mono8, kernel 5, 7, 11, 15 or 21, and contrast 0–255");
    // Keep OpenCV's reference filter, its internal uploads and the test kernels
    // ordered on the default stream. Verification does not need concurrency.
    auto& stream = cv::cuda::Stream::Null();
    cv::cuda::GpuMat luma(image), dilated, residual, expected, actual;
    const auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size});
    auto filter = cv::cuda::createMorphologyFilter(cv::MORPH_BLACKHAT, CV_8UC1, kernel);
    filter->apply(luma, residual, stream);
    cv::cuda::threshold(residual, expected, contrast, 255, cv::THRESH_BINARY, stream);
    if (fused) fused_fast_blackhat_mask(luma, actual, size, contrast, stream);
    else fast_blackhat_mask(luma, dilated, actual, size, contrast, stream);
    stream.waitForCompletion();
    cv::Mat expected_mask, actual_mask;
    expected.download(expected_mask);
    actual.download(actual_mask);
    return cv::countNonZero(expected_mask != actual_mask);
}

const cv::cuda::GpuMat& CudaDetection::damage(const cv::cuda::GpuMat& luma, int min_gray,
                                             const ImageStageSink& stages) {
    start_phase(CudaPhase::damage_mask);
    cv::cuda::threshold(luma, mask_, min_gray - 1, 255, cv::THRESH_BINARY, stream_);
    end_phase(CudaPhase::damage_mask);
    capture_stage(stages, "candidate-mask", mask_);
    return mask_;
}

const cv::cuda::GpuMat& CudaDetection::stain(const cv::Mat& frame, const cv::Mat& reference,
                                            double threshold, double min_chroma, bool shared_input,
                                            bool rgb_mode, bool downsample,
                                            const ImageStageSink& stages) {
    if (reference.empty() || frame.size() != reference.size()) throw CudaFrameFallback{"color_reference"};
    if (rgb_mode && (frame.type() != CV_8UC3 || reference.type() != CV_8UC3))
        throw CudaFrameFallback{"rgb_color_format"};
    start_phase(CudaPhase::stain_mask);
    if (!rgb_mode && palette_.empty()) palette_ = lab_palette();
    const bool reference_changed = reference_image_.data != reference.data || reference_is_rgb_ != rgb_mode ||
                                   reference_image_.size() != reference.size();
    if (reference_changed) {
        upload_pinned(reference, reference_, host_reference_, stream_);
        reference_image_ = reference;
        reference_is_rgb_ = rgb_mode;
        reference_downsampled_ = false;
    }
    if (!shared_input) upload_pinned(frame, input_, host_input_, stream_);
    const cv::Size process_size = downsample
        ? cv::Size(std::max(1, cvRound(frame.cols * 0.5)), std::max(1, cvRound(frame.rows * 0.5)))
        : frame.size();
    const cv::cuda::GpuMat* frame_gpu = &input_;
    const cv::cuda::GpuMat* reference_gpu = &reference_;
    if (downsample) {
        if (!stain_input_.empty() && stain_input_.size() != process_size) stain_input_.release();
        if (stain_input_.empty()) stain_input_.create(process_size, frame.type());
        if (frame.type() == CV_8UC3) {
            downsample_color8<<<grid_for(process_size.width, process_size.height), dim3(32, 8), 0,
                                cv::cuda::StreamAccessor::getStream(stream_)>>>(input_, stain_input_);
        } else {
            throw CudaFrameFallback{"stain_downsample_format"};
        }
        check_cuda(cudaGetLastError());
        if (!reference_downsampled_ || reference_changed || stain_reference_size_ != process_size) {
            if (!stain_reference_.empty() &&
                (stain_reference_.size() != process_size || stain_reference_.type() != reference.type()))
                stain_reference_.release();
            if (stain_reference_.empty()) stain_reference_.create(process_size, reference.type());
            if (reference.type() == CV_8UC3) {
                downsample_color8<<<grid_for(process_size.width, process_size.height), dim3(32, 8), 0,
                                    cv::cuda::StreamAccessor::getStream(stream_)>>>(reference_, stain_reference_);
            } else if (reference.type() == CV_32FC3) {
                downsample_color32<<<grid_for(process_size.width, process_size.height), dim3(32, 8), 0,
                                     cv::cuda::StreamAccessor::getStream(stream_)>>>(reference_, stain_reference_);
            } else {
                throw CudaFrameFallback{"stain_reference_downsample_format"};
            }
            check_cuda(cudaGetLastError());
            reference_downsampled_ = true;
            stain_reference_size_ = process_size;
        }
        frame_gpu = &stain_input_;
        reference_gpu = &stain_reference_;
    }
    mask_.create(process_size, CV_8UC1);
    delta_.create(process_size, CV_32FC1);
    const auto raw = cv::cuda::StreamAccessor::getStream(stream_);
    if (rgb_mode) {
        rgb_color_difference<<<grid_for(process_size.width, process_size.height), dim3(32, 8), 0, raw>>>(
            *frame_gpu, frame.channels(), *reference_gpu, delta_, mask_, std::max(1, cvRound(threshold)));
    } else {
        color_difference<<<grid_for(process_size.width, process_size.height), dim3(32, 8), 0, raw>>>(
            *frame_gpu, frame.channels(), palette_, *reference_gpu, delta_, mask_, threshold, min_chroma);
    }
    check_cuda(cudaGetLastError());
    capture_stage(stages, "delta-e", delta_);
    if (rgb_mode) {
        // RGB channel spread is intentionally sensitive to small color changes.
        // Remove isolated one- and two-pixel noise before the expensive CCL pass;
        // the recipe's minimum stain area is much larger than this 3x3 footprint.
        if (!rgb_noise_filter_)
            rgb_noise_filter_ = cv::cuda::createMorphologyFilter(
                cv::MORPH_OPEN, CV_8UC1, cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));
        rgb_noise_filter_->apply(mask_, residual_, stream_);
    }
    end_phase(CudaPhase::stain_mask);
    const auto& candidates = rgb_mode ? residual_ : mask_;
    capture_stage(stages, "candidate-mask", candidates);
    return candidates;
}

size_t CudaDetection::label_index(CudaPhase phase) const {
    const auto match = std::find(cuda_label_phases.begin(), cuda_label_phases.end(), phase);
    CV_Assert(match != cuda_label_phases.end());
    return match - cuda_label_phases.begin();
}

// Keep the two dark label images available for geometry after a batched wait.
// Damage only needs summaries and can reuse the ordinary output slot.
static size_t label_output_index(CudaPhase phase, bool deferred) {
    if (!deferred) return 0;
    if (phase == CudaPhase::dark_ccl) return 1;
    if (phase == CudaPhase::hair_ccl) return 2;
    return 0;
}

CudaDetection::LabelOutput& CudaDetection::label_output(CudaPhase phase, bool deferred) {
    return label_outputs_[label_output_index(phase, deferred)];
}

const CudaDetection::LabelOutput& CudaDetection::label_output(CudaPhase phase, bool deferred) const {
    return label_outputs_[label_output_index(phase, deferred)];
}

void CudaDetection::enqueue_labels(const cv::cuda::GpuMat& mask, CudaPhase phase, bool deferred) {
    const bool with_color = phase == CudaPhase::stain_ccl;
    start_phase(phase);
    const auto raw = cv::cuda::StreamAccessor::getStream(stream_);
    auto* profile = profiling_labels_ ? &label_events_[label_index(phase)] : nullptr;
    auto& output = label_output(phase, deferred);
    output.labels.create(mask.size(), CV_32SC1);
    last_pixel_.create(1, 1, CV_8UC1);
    inspection_cuda::label_components(mask, output.labels, last_pixel_.data, raw);
    if (profile) record_event(profile->labeled, raw);
    slots_.create(1, slots_count * sizeof(Summary), CV_8UC1);
    summaries_.create(1, slots_count * sizeof(Summary), CV_8UC1);
    count_.create(1, sizeof(Count), CV_8UC1);
    check_cuda(cudaMemsetAsync(slots_.data, 0, slots_count * sizeof(Summary), raw));
    check_cuda(cudaMemsetAsync(count_.data, 0, sizeof(Count), raw));
    auto* slots = reinterpret_cast<Summary*>(slots_.data);
    auto* summaries = reinterpret_cast<Summary*>(summaries_.data);
    auto* count = reinterpret_cast<Count*>(count_.data);
    cv::cuda::PtrStepSz<float> color_delta;
    if (with_color) color_delta = delta_;
    summarize<<<grid_for(mask.cols, mask.rows), dim3(32, 8), 0, raw>>>(output.labels, color_delta, slots, count);
    check_cuda(cudaGetLastError());
    compact<<<slots_count / 256, 256, 0, raw>>>(slots, summaries, count);
    check_cuda(cudaGetLastError());
    if (profile) record_event(profile->summarized, raw);
    output.count.create(1, sizeof(Count), CV_8UC1);
    output.summaries.create(1, slots_count * sizeof(Summary), CV_8UC1);
    check_cuda(cudaMemcpyAsync(output.count.data, count, sizeof(Count), cudaMemcpyDeviceToHost, raw));
    check_cuda(cudaMemcpyAsync(output.summaries.data, summaries, slots_count * sizeof(Summary),
                               cudaMemcpyDeviceToHost, raw));
    end_phase(phase);
}

double CudaDetection::wait_for_labels() {
    if (!profiling_labels_) {
        stream_.waitForCompletion();
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    stream_.waitForCompletion();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void CudaDetection::finish_label_batch() {
    batch_wait_ms_ = wait_for_labels();
}

std::vector<MaskComponent> CudaDetection::label(const cv::cuda::GpuMat& mask, CudaPhase phase) {
    enqueue_labels(mask, phase, false);
    return finish_labels(phase);
}

std::vector<MaskComponent> CudaDetection::finish_labels(CudaPhase phase) {
    const double wait = wait_for_labels();
    if (profiling_labels_) label_events_[label_index(phase)].wait = wait;
    return read_labels(phase, false);
}

std::vector<MaskComponent> CudaDetection::read_labels(CudaPhase phase, bool deferred) const {
    const auto& output = label_output(phase, deferred);
    Count size{};
    std::memcpy(&size, output.count.data, sizeof(size));
    if (size.overflow) throw CudaFrameFallback{"component_table_overflow"};
    const auto* packed = reinterpret_cast<const Summary*>(output.summaries.data);
    std::vector<MaskComponent> result;
    result.reserve(size.size);
    for (int index = 0; index < size.size; ++index) {
        const auto& item = packed[index];
        const int x = output.labels.cols - 1 - item.reverse_x, y = output.labels.rows - 1 - item.reverse_y;
        float maximum;
        std::memcpy(&maximum, &item.maximum, sizeof(maximum));
        result.push_back({item.label, item.area, {x, y, item.max_x - x + 1, item.max_y - y + 1}, maximum});
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return std::tie(a.box.y, a.box.x, a.label) < std::tie(b.box.y, b.box.x, b.label);
    });
    return result;
}

cv::Mat CudaDetection::component_mask(const MaskComponent& component, CudaPhase phase, bool deferred) const {
    const auto region = label_output(phase, deferred).labels(component.box);
    const size_t row_bytes = region.cols * sizeof(int);
    const size_t needed = row_bytes * region.rows;
    if (needed > static_cast<size_t>(std::numeric_limits<int>::max())) throw CudaFrameFallback{"component_mask_size"};
    if (size_t(host_labels_.cols) < needed)
        host_labels_.create(1, static_cast<int>(std::max<size_t>(needed, 256 * 1024)), CV_8UC1);
    const auto raw = cv::cuda::StreamAccessor::getStream(stream_);
    check_cuda(cudaMemcpy2DAsync(host_labels_.data, row_bytes, region.data, region.step,
                                 row_bytes, region.rows, cudaMemcpyDeviceToHost, raw));
    stream_.waitForCompletion();
    return cv::Mat(region.size(), CV_32SC1, host_labels_.data, row_bytes) == component.label;
}

bool CudaDetection::component_masks(const std::vector<MaskComponent>& components, CudaPhase phase, bool deferred,
                                    std::vector<cv::Mat>& masks) {
    masks.clear();
    if (components.empty()) return true;

    constexpr size_t max_batch_bytes = 64 * 1024 * 1024;
    std::vector<ComponentMaskRegion> regions;
    regions.reserve(components.size());
    size_t total_bytes = 0;
    int max_width = 0, max_height = 0;
    for (const auto& component : components) {
        const auto& labels = label_output(phase, deferred).labels;
        const auto& box = component.box;
        if (box.x < 0 || box.y < 0 || box.width <= 0 || box.height <= 0 ||
            box.x + box.width > labels.cols || box.y + box.height > labels.rows)
            CV_Error(cv::Error::StsBadArg, "Component box is outside the label image");
        const size_t bytes = size_t(box.width) * box.height;
        if (bytes > max_batch_bytes - total_bytes) return false;
        regions.push_back({box.x, box.y, box.width, box.height, component.label, total_bytes});
        total_bytes += bytes;
        max_width = std::max(max_width, box.width);
        max_height = std::max(max_height, box.height);
    }

    const auto& labels = label_output(phase, deferred).labels;
    const size_t regions_bytes = regions.size() * sizeof(ComponentMaskRegion);
    host_component_regions_.create(1, static_cast<int>(regions_bytes), CV_8UC1);
    std::memcpy(host_component_regions_.data, regions.data(), regions_bytes);
    component_regions_.create(1, static_cast<int>(regions_bytes), CV_8UC1);
    component_masks_.create(1, static_cast<int>(total_bytes), CV_8UC1);
    host_component_masks_.create(1, static_cast<int>(total_bytes), CV_8UC1);

    const auto raw = cv::cuda::StreamAccessor::getStream(stream_);
    check_cuda(cudaMemcpyAsync(component_regions_.data, host_component_regions_.data, regions_bytes,
                               cudaMemcpyHostToDevice, raw));
    const dim3 block(32, 8);
    const dim3 grid((max_width + block.x - 1) / block.x, (max_height + block.y - 1) / block.y,
                    static_cast<unsigned>(regions.size()));
    make_component_masks<<<grid, block, 0, raw>>>(labels, component_masks_.data,
                                                  reinterpret_cast<const ComponentMaskRegion*>(component_regions_.data));
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpyAsync(host_component_masks_.data, component_masks_.data, total_bytes,
                               cudaMemcpyDeviceToHost, raw));
    stream_.waitForCompletion();

    masks.reserve(regions.size());
    for (const auto& region : regions) {
        masks.emplace_back(region.height, region.width, CV_8UC1,
                           host_component_masks_.data + region.offset, size_t(region.width));
    }
    return true;
}

bool CudaDetection::component_points(const std::vector<MaskComponent>& components, CudaPhase phase, bool deferred,
                                    std::vector<std::vector<cv::Point>>& points) {
    points.clear();
    if (components.empty()) return true;
    constexpr size_t max_batch_bytes = 64 * 1024 * 1024;
    std::vector<ComponentPointRegion> regions;
    regions.reserve(components.size());
    size_t point_count = 0, roi_bytes = 0;
    int max_width = 0, max_height = 0;
    const auto& labels = label_output(phase, deferred).labels;
    for (const auto& component : components) {
        const auto& box = component.box;
        if (box.x < 0 || box.y < 0 || box.width <= 0 || box.height <= 0 || component.area <= 0 ||
            box.x + box.width > labels.cols || box.y + box.height > labels.rows)
            CV_Error(cv::Error::StsBadArg, "Component box is outside the label image");
        const size_t count = static_cast<size_t>(component.area);
        if (count > (max_batch_bytes / sizeof(int)) - point_count) return false;
        const size_t area = size_t(box.width) * box.height;
        if (area > max_batch_bytes - roi_bytes) return false;
        regions.push_back({box.x, box.y, box.width, box.height, component.label, component.area, point_count});
        point_count += count;
        roi_bytes += area;
        max_width = std::max(max_width, box.width);
        max_height = std::max(max_height, box.height);
    }
    const size_t point_bytes = point_count * sizeof(int);
    // Dense regions are cheaper to transfer as 8-bit masks and scan on the CPU.
    if (point_bytes >= roi_bytes) return false;

    const size_t regions_bytes = regions.size() * sizeof(ComponentPointRegion);
    host_component_point_regions_.create(1, static_cast<int>(regions_bytes), CV_8UC1);
    std::memcpy(host_component_point_regions_.data, regions.data(), regions_bytes);
    component_point_regions_.create(1, static_cast<int>(regions_bytes), CV_8UC1);
    component_point_counts_.create(1, static_cast<int>(regions.size() * sizeof(int)), CV_8UC1);
    component_points_.create(1, static_cast<int>(point_bytes), CV_8UC1);
    host_component_point_counts_.create(1, static_cast<int>(regions.size() * sizeof(int)), CV_8UC1);
    host_component_points_.create(1, static_cast<int>(point_bytes), CV_8UC1);

    const auto raw = cv::cuda::StreamAccessor::getStream(stream_);
    check_cuda(cudaMemcpyAsync(component_point_regions_.data, host_component_point_regions_.data, regions_bytes,
                               cudaMemcpyHostToDevice, raw));
    check_cuda(cudaMemsetAsync(component_point_counts_.data, 0, regions.size() * sizeof(int), raw));
    const dim3 block(32, 8);
    const dim3 grid((max_width + block.x - 1) / block.x, (max_height + block.y - 1) / block.y,
                    static_cast<unsigned>(regions.size()));
    compact_component_points<<<grid, block, 0, raw>>>(labels,
        reinterpret_cast<const ComponentPointRegion*>(component_point_regions_.data),
        reinterpret_cast<int*>(component_point_counts_.data), reinterpret_cast<int*>(component_points_.data));
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpyAsync(host_component_point_counts_.data, component_point_counts_.data,
                               regions.size() * sizeof(int), cudaMemcpyDeviceToHost, raw));
    check_cuda(cudaMemcpyAsync(host_component_points_.data, component_points_.data, point_bytes,
                               cudaMemcpyDeviceToHost, raw));
    stream_.waitForCompletion();

    const auto* counts = reinterpret_cast<const int*>(host_component_point_counts_.data);
    const auto* packed = reinterpret_cast<const int*>(host_component_points_.data);
    points.resize(components.size());
    for (size_t i = 0; i < regions.size(); ++i) {
        if (counts[i] != regions[i].capacity) {
            points.clear();
            return false;
        }
        auto& component = points[i];
        component.reserve(counts[i]);
        for (int j = 0; j < counts[i]; ++j) {
            const int index = packed[regions[i].offset + j];
            component.emplace_back(index % regions[i].width, index / regions[i].width);
        }
        std::sort(component.begin(), component.end(), [](const cv::Point& a, const cv::Point& b) {
            return std::tie(a.y, a.x) < std::tie(b.y, b.x);
        });
    }
    return true;
}

void CudaDetection::crop_evidence(const std::vector<cv::Rect>& regions, std::vector<cv::Mat>& crops) {
    crops.clear();
    if (regions.empty()) return;
    std::vector<EvidenceCropRegion> packed_regions;
    packed_regions.reserve(regions.size());
    size_t total_bytes = 0;
    const int channels = input_.channels();
    for (const auto& region : regions) {
        if (region.x < 0 || region.y < 0 || region.width <= 0 || region.height <= 0 ||
            region.x + region.width > input_.cols || region.y + region.height > input_.rows)
            CV_Error(cv::Error::StsBadArg, "Evidence crop is outside the input image");
        const int longest = std::max(region.width, region.height);
        const double scale = longest > 768 ? 768.0 / longest : 1.0;
        const int out_width = std::max(1, cvRound(region.width * scale));
        const int out_height = std::max(1, cvRound(region.height * scale));
        packed_regions.push_back({region.x, region.y, region.width, region.height,
                                  out_width, out_height, channels, total_bytes});
        total_bytes += size_t(out_width) * out_height * channels;
    }
    if (total_bytes > 16 * 1024 * 1024) CV_Error(cv::Error::StsOutOfRange, "Evidence crops exceed the frame budget");
    const size_t region_bytes = packed_regions.size() * sizeof(EvidenceCropRegion);
    evidence_crop_regions_.create(1, static_cast<int>(region_bytes), CV_8UC1);
    std::memcpy(evidence_crop_regions_.data, packed_regions.data(), region_bytes);
    evidence_crop_regions_gpu_.create(1, static_cast<int>(region_bytes), CV_8UC1);
    evidence_crop_output_.create(1, static_cast<int>(total_bytes), CV_8UC1);
    evidence_crops_.create(1, static_cast<int>(total_bytes), CV_8UC1);
    const auto raw = cv::cuda::StreamAccessor::getStream(stream_);
    check_cuda(cudaMemcpyAsync(evidence_crop_regions_gpu_.data, evidence_crop_regions_.data, region_bytes,
                               cudaMemcpyHostToDevice, raw));
    int max_width = 0, max_height = 0;
    for (const auto& region : packed_regions) {
        max_width = std::max(max_width, region.out_width);
        max_height = std::max(max_height, region.out_height);
    }
    const dim3 block(16, 16);
    const dim3 grid((max_width + block.x - 1) / block.x, (max_height + block.y - 1) / block.y,
                    static_cast<unsigned>(packed_regions.size()));
    resize_evidence_crops<<<grid, block, 0, raw>>>(input_,
        reinterpret_cast<const EvidenceCropRegion*>(evidence_crop_regions_gpu_.data), evidence_crop_output_.data);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpyAsync(evidence_crops_.data, evidence_crop_output_.data, total_bytes,
                               cudaMemcpyDeviceToHost, raw));
    stream_.waitForCompletion();
    crops.reserve(regions.size());
    for (const auto& region : packed_regions) {
        cv::Mat view(region.out_height, region.out_width, CV_MAKETYPE(CV_8U, channels),
                     evidence_crops_.data + region.offset, size_t(region.out_width) * channels);
        crops.push_back(view.clone());
    }
}
