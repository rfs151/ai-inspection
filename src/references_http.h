#pragma once

#include <filesystem>
#include <string>

namespace httplib { class Server; }

void register_reference_routes(httplib::Server& server, const std::filesystem::path& data,
                               const std::filesystem::path& samples);
bool is_native_reference_read(const std::string& path);
