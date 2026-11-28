#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

struct DetectionOptions {
    std::optional<bool> cpu_fast_blackhat, fast_blackhat, batch_ccl, profile, profile_ccl;
};

struct EngineContext {
    std::function<void(const std::string&)> emit;
    std::function<bool(std::string&, bool)> take_command;
    const std::atomic_bool* cancelled = nullptr;
    int cuda = -1;
    DetectionOptions options;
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
