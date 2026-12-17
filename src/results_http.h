#pragma once

#include <filesystem>

namespace httplib { class Server; }

void register_result_routes(httplib::Server& server, const std::filesystem::path& data);
bool is_native_result_read(const std::string& path);
