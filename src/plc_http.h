#pragma once

#include <filesystem>

namespace httplib { class Server; }

void register_plc_routes(httplib::Server& server, const std::filesystem::path& data);
