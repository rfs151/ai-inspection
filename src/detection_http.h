#pragma once

#include <filesystem>

namespace httplib { class Server; }

void register_detection_routes(httplib::Server& server, const std::filesystem::path& data, int api_port);
