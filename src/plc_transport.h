#pragma once

#include "collector_json.h"

#include <filesystem>
#include <memory>

namespace inspection_plc {

collector_json::Json load_profiles(const std::filesystem::path& database);
const cJSON* find_profile(const cJSON* list, const std::string& id);
const cJSON* result_point(const cJSON* group);

class OutputLock {
public:
    explicit OutputLock(const std::filesystem::path& data);
    ~OutputLock();
    OutputLock(const OutputLock&) = delete;
    OutputLock& operator=(const OutputLock&) = delete;

private:
    int fd_;
};

class Link {
public:
    explicit Link(const cJSON* connection);
    ~Link();
    int read(const cJSON* point);
    void write(const cJSON* point, int value);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class FrameOutput {
public:
    explicit FrameOutput(const std::filesystem::path& data);
    ~FrameOutput();
    void send(int value);
    void flush();
    collector_json::Json status() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace inspection_plc
