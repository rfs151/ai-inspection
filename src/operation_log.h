#pragma once

#include "collector_json.h"

#include <cstdint>
#include <filesystem>
#include <string>

void log_operation(const std::filesystem::path& data, const char* category, const char* level,
                   const char* source, const std::string& message) noexcept;
collector_json::Json operation_log_page(const std::filesystem::path& data, const std::string& category,
                                       const std::string& level, std::int64_t before);
