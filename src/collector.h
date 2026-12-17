#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cv { class Mat; }

struct DetectionOptions {
    std::optional<bool> cpu_fast_blackhat, fast_blackhat, fused_fast_blackhat, batch_ccl, batch_component_masks;
    std::optional<bool> gpu_evidence_crop, gpu_geometry, profile, profile_ccl;
    std::optional<bool> warmup;
    std::optional<int> max_evidence_images;
    std::optional<bool> save_full_frame_on_evidence_limit;
    std::optional<bool> skip_on_fallback;
    std::optional<bool> save_ok_original;
};

struct PipelineLimits {
    size_t capture_queue = 4;
    size_t frame_pool = 8;
    size_t writer_queue = 4;
};

enum class InjectionMode { off, automatic, manual };

struct DefectInjection {
    InjectionMode mode = InjectionMode::off;
    double rate = 0;
    char kind = 0;
    std::optional<std::array<double, 4>> rates;
    bool use_detection_limits = false;
};

struct EngineContext {
    std::function<void(const std::string&)> emit;
    std::function<bool(std::string&, bool)> take_command;
    std::function<DefectInjection()> take_injection;
    std::function<void(const cv::Mat&, std::uint64_t)> save_reference_sample;
    const std::atomic_bool* cancelled = nullptr;
    int cuda = -1;
    bool trial_transmitted = false;
    DetectionOptions options;
    PipelineLimits limits;
};

extern thread_local EngineContext* engine_context;

class EngineContextScope {
public:
    explicit EngineContextScope(EngineContext* context) : previous_(engine_context) { engine_context = context; }
    ~EngineContextScope() { engine_context = previous_; }
private:
    EngineContext* previous_;
};

using EngineDispatch = std::function<void(std::vector<std::string>&, EngineContext&)>;
int run_collector(const std::filesystem::path& socket, const std::filesystem::path& data,
                  const EngineDispatch& dispatch, const std::function<bool()>& stopping);
