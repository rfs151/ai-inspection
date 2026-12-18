#pragma once

#include <opencv2/core.hpp>
#include <array>
#include <functional>
#include <vector>

enum class CudaPhase {
    upload, grayscale, blackhat, large_dark_mask, dark_mask, dark_ccl, damage_mask, damage_ccl, stain_mask, stain_ccl,
    hair_blackhat, hair_mask, hair_ccl, count
};
inline constexpr std::array cuda_phase_names{
    "gpu_upload", "gpu_grayscale", "gpu_blackhat", "gpu_large_dark_mask", "gpu_dark_mask", "gpu_dark_ccl",
    "gpu_damage_mask", "gpu_damage_ccl", "gpu_stain_mask", "gpu_stain_ccl",
    "gpu_hair_blackhat", "gpu_hair_mask", "gpu_hair_ccl"
};
using CudaTimings = std::array<float, static_cast<size_t>(CudaPhase::count)>;
inline constexpr std::array cuda_label_phases{
    CudaPhase::dark_ccl, CudaPhase::hair_ccl, CudaPhase::damage_ccl, CudaPhase::stain_ccl
};
inline constexpr std::array cuda_label_names{"dark", "hair", "damage", "stain"};

struct CudaLabelTiming {
    float label = 0, summarize = 0, readback = 0;
    double wait = 0;
};

using CudaLabelTimings = std::array<CudaLabelTiming, cuda_label_phases.size()>;
using ImageStageSink = std::function<void(const char*, const cv::Mat&)>;

struct MaskComponent {
    int label = 0, area = 0;
    cv::Rect box;
    float maximum = 0;
};

#ifdef WITH_OPENCV_CUDA
#include <opencv2/core/cuda.hpp>
#include <cuda_runtime_api.h>
#include <optional>
#include <opencv2/cudafilters.hpp>

cv::MatAllocator* pinned_frame_allocator();
bool is_pinned_frame(const cv::Mat& frame);

struct CudaFrameFallback {
    const char* reason;
};

class CudaDetection {
public:
    ~CudaDetection();
    void drain() noexcept;
    void begin_profile(bool enabled, bool detailed_labels);
    void read_profile(CudaTimings& timings, CudaLabelTimings* label_timings) const;
    double batch_wait_ms() const { return batch_wait_ms_; }
    bool used_fast_blackhat() const { return used_fast_blackhat_; }
    bool used_fused_fast_blackhat() const { return used_fused_fast_blackhat_; }
    const cv::cuda::GpuMat& dark(const cv::cuda::GpuMat& luma, const cv::Mat& kernel,
                                 int contrast, int close_radius,
                                 bool separate_hair,
                                 const cv::cuda::GpuMat* additional_gpu_mask = nullptr,
                                 const ImageStageSink& stages = {});
    const cv::cuda::GpuMat& large_dark_mask(const cv::cuda::GpuMat& luma, int contrast,
                                           const ImageStageSink& stages = {});
    const cv::cuda::GpuMat& damage(const cv::cuda::GpuMat& luma, int min_gray,
                                   const ImageStageSink& stages = {});
    const cv::cuda::GpuMat& stain(const cv::Mat& frame, const cv::Mat& reference,
                                  double threshold, double min_chroma, bool shared_input,
                                  bool rgb_mode, bool downsample,
                                  const ImageStageSink& stages = {});
    // Borrowed until the next input is staged on this detector.
    cv::Mat mono_input_buffer(cv::Size size);
    const cv::cuda::GpuMat& gray(const cv::Mat& frame, CudaDetection* color = nullptr);
    std::vector<MaskComponent> finish_labels(CudaPhase phase);
    std::vector<MaskComponent> label(const cv::cuda::GpuMat& mask, CudaPhase phase);
    void enqueue_labels(const cv::cuda::GpuMat& mask, CudaPhase phase, bool deferred);
    void finish_label_batch();
    std::vector<MaskComponent> read_labels(CudaPhase phase, bool deferred) const;
    cv::Mat component_mask(const MaskComponent& component, CudaPhase phase, bool deferred) const;
    bool component_masks(const std::vector<MaskComponent>& components, CudaPhase phase, bool deferred,
                         std::vector<cv::Mat>& masks);
    bool component_points(const std::vector<MaskComponent>& components, CudaPhase phase, bool deferred,
                         std::vector<std::vector<cv::Point>>& points);
    void crop_evidence(const std::vector<cv::Rect>& regions, std::vector<cv::Mat>& crops);

private:
    void capture_stage(const ImageStageSink& stages, const char* name, const cv::cuda::GpuMat& image);
    void start_phase(CudaPhase phase);
    void end_phase(CudaPhase phase);
    double wait_for_labels();

    struct LabelOutput {
        cv::cuda::GpuMat labels;
        cv::cuda::HostMem count, summaries;
    };
    size_t label_index(CudaPhase phase) const;
    LabelOutput& label_output(CudaPhase phase, bool deferred);
    const LabelOutput& label_output(CudaPhase phase, bool deferred) const;

    struct PhaseEvents {
        cudaEvent_t start = nullptr, end = nullptr;
        bool recorded = false;
    };
    struct LabelEvents {
        cudaEvent_t labeled = nullptr, summarized = nullptr;
        double wait = 0;
    };
    std::array<PhaseEvents, cuda_phase_names.size()> events_;
    std::array<LabelEvents, cuda_label_phases.size()> label_events_;
    bool profiling_ = false;
    bool profiling_labels_ = false;
    bool used_fast_blackhat_ = false;
    bool used_fused_fast_blackhat_ = false;
    double batch_wait_ms_ = 0;

    // Owned by the detector thread. Buffers remain valid until its stream drains.
    std::optional<cv::cuda::Event> uploaded_;
    mutable cv::cuda::Stream stream_{cudaStreamNonBlocking};
    cv::cuda::HostMem host_input_, host_reference_;
    cv::cuda::HostMem host_reduced_dark_mask_;
    mutable cv::cuda::HostMem host_labels_;
    cv::cuda::HostMem host_component_regions_, host_component_masks_;
    cv::cuda::HostMem host_component_point_regions_, host_component_point_counts_, host_component_points_;
    cv::cuda::HostMem evidence_crop_regions_, evidence_crops_;
    cv::cuda::GpuMat last_pixel_;
    cv::cuda::GpuMat input_, luma_, mask_, residual_, palette_, reference_,
                     stain_input_, stain_reference_, delta_;
    cv::cuda::GpuMat blackhat_dilated_;
    cv::cuda::GpuMat reduced_luma_, blur_intermediate_, paper_level_, large_dark_difference_, reduced_dark_mask_, full_dark_mask_;
    cv::cuda::GpuMat slots_, summaries_, count_;
    cv::cuda::GpuMat component_regions_, component_masks_;
    cv::cuda::GpuMat component_point_regions_, component_point_counts_, component_points_;
    cv::cuda::GpuMat evidence_crop_regions_gpu_, evidence_crop_output_;
    std::array<LabelOutput, 3> label_outputs_;
    cv::Mat reference_image_;
    bool reference_is_rgb_ = false;
    bool reference_downsampled_ = false;
    cv::Size stain_reference_size_;
    struct DarkFilters {
        cv::Size size;
        cv::Ptr<cv::cuda::Filter> blackhat;
    };
    DarkFilters spot_filters_, hair_filters_;
    cv::Ptr<cv::cuda::Filter> rgb_noise_filter_;
    cv::Ptr<cv::cuda::Filter> large_dark_blur_, large_dark_blur_second_;
    int close_radius_ = 0;
    cv::Ptr<cv::cuda::Filter> close_;
};

int blackhat_mask_differences(const cv::Mat& image, int size, int contrast, bool fused = false);
#else
class CudaDetection;
#endif
