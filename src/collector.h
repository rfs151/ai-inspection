#pragma once

#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

struct DetectionOptions {
    std::optional<bool> cpu_fast_blackhat, fast_blackhat, batch_ccl, profile, profile_ccl;
    std::optional<bool> warmup;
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
};

struct EngineContext {
    std::function<void(const std::string&)> emit;
    std::function<bool(std::string&, bool)> take_command;
    std::function<DefectInjection()> take_injection;
    const std::atomic_bool* cancelled = nullptr;
    int cuda = -1;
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
