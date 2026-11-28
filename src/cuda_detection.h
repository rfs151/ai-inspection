#pragma once

#include <opencv2/core.hpp>
#include <array>
#include <vector>

enum class CudaPhase {
    upload, grayscale, blackhat, dark_mask, dark_ccl, damage_mask, damage_ccl, stain_mask, stain_ccl, count
};
inline constexpr std::array cuda_phase_names{
    "gpu_upload", "gpu_grayscale", "gpu_blackhat", "gpu_dark_mask", "gpu_dark_ccl",
    "gpu_damage_mask", "gpu_damage_ccl", "gpu_stain_mask", "gpu_stain_ccl"
};
using CudaTimings = std::array<float, static_cast<size_t>(CudaPhase::count)>;

struct MaskComponent {
    int label = 0, area = 0;
    cv::Rect box;
    float maximum = 0;
};

#ifdef WITH_OPENCV_CUDA
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime_api.h>
#include <opencv2/cudafilters.hpp>

struct CudaFrameFallback {
    const char* reason;
};

class CudaDetection {
public:
    ~CudaDetection();
    void drain() noexcept;
    void begin_profile(bool enabled);
    void read_profile(CudaTimings& timings) const;
    const cv::cuda::GpuMat& dark(const cv::cuda::GpuMat& luma, const cv::Mat& kernel,
                                 const cv::Mat& search_area, const cv::Mat& observed, int contrast);
    const cv::cuda::GpuMat& damage(const cv::cuda::GpuMat& luma, const cv::Mat& reference,
                                   const cv::Mat& observed, bool transmitted);
    const cv::cuda::GpuMat& stain(const cv::Mat& frame, const cv::Mat& reference,
                                  const cv::Mat& search_area, double threshold);
    const cv::cuda::GpuMat& gray(const cv::Mat& frame);
    std::vector<MaskComponent> label(const cv::cuda::GpuMat& mask, CudaPhase phase);
    cv::Mat component_mask(const MaskComponent& component) const;

private:
    const cv::cuda::GpuMat& static_mask(const cv::Mat& mask);
    void start_phase(CudaPhase phase);
    void end_phase(CudaPhase phase);

    struct PhaseEvents {
        cudaEvent_t start = nullptr, end = nullptr;
        bool recorded = false;
    };
    std::array<PhaseEvents, cuda_phase_names.size()> events_;
    bool profiling_ = false;

    // Owned by the detector thread. Buffers remain valid until its stream drains.
    mutable cv::cuda::Stream stream_{cudaStreamNonBlocking};
    cv::cuda::HostMem host_input_, host_reference_, host_roi_, host_observed_, host_count_, host_summaries_;
    mutable cv::cuda::HostMem host_labels_;
    cv::cuda::GpuMat last_pixel_, uncertain_;
    cv::cuda::GpuMat input_, luma_, mask_, residual_, roi_, roi_overlap_, observed_, color_, reference_, delta_;
    cv::cuda::GpuMat labels_, slots_, summaries_, count_;
    cv::Mat reference_image_, roi_image_;
    cv::Size dark_kernel_size_;
    cv::Ptr<cv::cuda::Filter> blackhat_, close_, erode_;
};
#else
class CudaDetection;
#endif
