#include "detection_http.h"
#include "operation_log.h"
#include "plc_http.h"
#include "references_http.h"
#include "results_http.h"
#include "threshold_http.h"
#include "web_page.h"
#include "collector_json.h"
#include "web_database.h"

#include <httplib.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <csignal>
#include <charconv>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {

int port_number(const char* value)
{
    const std::string text(value);
    std::size_t parsed = 0;
    const int port = std::stoi(text, &parsed);
    if (parsed != text.size() || port < 1 || port > 65535) {
        throw std::invalid_argument("Invalid HTTP port");
    }
    return port;
}

httplib::Headers end_to_end_headers(const httplib::Headers& headers)
{
    auto forwarded = headers;
    // A Connection field can nominate additional hop-by-hop fields.
    const auto connections = headers.equal_range("Connection");
    for (auto it = connections.first; it != connections.second; ++it) {
        std::istringstream tokens(it->second);
        std::string field;
        while (std::getline(tokens, field, ',')) {
            const auto start = field.find_first_not_of(" \t");
            if (start != std::string::npos) {
                forwarded.erase(field.substr(start, field.find_last_not_of(" \t") - start + 1));
            }
        }
    }
    for (const auto* field : {"Connection", "Keep-Alive", "Proxy-Authenticate", "Proxy-Authorization",
                              "Proxy-Connection", "TE", "Trailer", "Transfer-Encoding", "Upgrade"}) {
        forwarded.erase(field);
    }
    return forwarded;
}

void serve_page(httplib::Response& response, std::string_view page)
{
    response.set_content_provider(page.size(), "text/html; charset=utf-8",
        [page](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
            return sink.write(page.data() + offset, length);
        });
    response.set_header("Cache-Control", "no-cache");
    response.set_header("X-Inspection-Frontend", "embedded");
}

void system_settings(httplib::Server& server, const std::filesystem::path& data)
{
    using namespace collector_json;
    const auto database = data / "inspection.sqlite3";
    constexpr auto table = "workbench_settings";
    const auto handler = [database, table](const httplib::Request& request, httplib::Response& response) {
        auto result = object();
        try {
            if (request.method == "PUT") {
                const auto input = parse_document(request.body);
                const auto* menus = get(input.get(), "visible_menus");
                static const std::set<std::string> allowed{
                    "camera-run-page", "cameras-page", "camera-layout-page", "reference-samples-page",
                    "collector-settings-page", "recipe-page", "detection-trial-page", "results-page",
                    "service-management-page", "data-migration-page", "plc-page", "operation-logs-page"
                };
                std::set<std::string> seen;
                bool valid = cJSON_IsArray(menus) && cJSON_GetArraySize(menus) <= static_cast<int>(allowed.size());
                for (int i = 0; valid && i < cJSON_GetArraySize(menus); ++i) {
                    const auto id = text(cJSON_GetArrayItem(menus, i));
                    valid = allowed.count(id) && seen.insert(id).second;
                }
                const auto* original = get(input.get(), "save_original");
                const auto* save_ok = get(input.get(), "save_ok_images");
                const auto* ng_only = get(input.get(), "show_ng_only");
                if (!valid || (ng_only && !cJSON_IsTrue(ng_only) && !cJSON_IsFalse(ng_only)) ||
                    (original && !cJSON_IsTrue(original) && !cJSON_IsFalse(original)) ||
                    (save_ok && !cJSON_IsTrue(save_ok) && !cJSON_IsFalse(save_ok))) {
                    response.status = 422;
                    put(result.get(), "detail", str("系统配置无效"));
                } else {
                    web_database::Database db(database, web_database::Mode::write);
                    db.execute("INSERT INTO workbench_settings(id,visible_menus,save_original,save_ok_images,show_ng_only) "
                               "VALUES (1,?,?,?,?) ON CONFLICT(id) DO UPDATE SET visible_menus=excluded.visible_menus, "
                               "save_original=CASE WHEN ? THEN excluded.save_original ELSE save_original END, "
                               "save_ok_images=CASE WHEN ? THEN excluded.save_ok_images ELSE save_ok_images END, "
                               "show_ng_only=CASE WHEN ? THEN excluded.show_ng_only ELSE show_ng_only END",
                               {dump(menus), cJSON_IsTrue(original) ? "1" : "0", cJSON_IsTrue(save_ok) ? "1" : "0",
                                cJSON_IsTrue(ng_only) ? "1" : "0", original ? "1" : "0", save_ok ? "1" : "0",
                                ng_only ? "1" : "0"});
                    if (ng_only) put(result.get(), "show_ng_only", copy(ng_only));
                    if (original) put(result.get(), "save_original", copy(original));
                    if (save_ok) put(result.get(), "save_ok_images", copy(save_ok));
                    put(result.get(), "visible_menus", copy(menus));
                }
            } else {
                web_database::Database db(database);
                bool available = false;
                db.select("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                          [&](sqlite3_stmt*) { available = true; }, {table});
                auto menus = copy(nullptr);
                bool save_ok = false, ng_only = false;
                if (available) {
                    db.select("SELECT visible_menus,save_original,save_ok_images,show_ng_only FROM workbench_settings WHERE id=1",
                              [&](sqlite3_stmt* row) {
                                  save_ok = sqlite3_column_int64(row, 2) != 0;
                                  ng_only = sqlite3_column_int64(row, 3) != 0;
                                  menus = parse(web_database::column(row, 0));
                                  put(result.get(), "save_original", boolean(sqlite3_column_int64(row, 1) != 0));
                              });
                }
                put(result.get(), "save_ok_images", boolean(save_ok));
                put(result.get(), "show_ng_only", boolean(ng_only));
                put(result.get(), "visible_menus", std::move(menus));
            }
        } catch (const std::exception& error) {
            std::cerr << "Workbench settings: " << error.what() << '\n';
            response.status = 503;
            result = object();
            put(result.get(), "detail", str("无法读取或保存系统设置"));
        }
        response.set_header("Cache-Control", "no-store");
        response.set_content(dump(result.get()), "application/json");
    };
    server.Get("/api/system-settings", handler);
    server.Put("/api/system-settings", handler);
}

void operation_logs(httplib::Server& server, const std::filesystem::path& data)
{
    server.Get("/api/operation-logs", [data](const auto& request, auto& response) {
        using namespace collector_json;
        const auto cursor = request.has_param("before") ? request.get_param_value("before") : "0";
        std::int64_t before = 0;
        const auto parsed = std::from_chars(cursor.data(), cursor.data() + cursor.size(), before);
        Json result{nullptr, cJSON_Delete};
        if (parsed.ec != std::errc{} || parsed.ptr != cursor.data() + cursor.size() || before < 0) {
            response.status = 422;
            result = parse(R"({"detail":"运行记录翻页参数无效"})");
        } else {
            try {
                result = operation_log_page(data, request.get_param_value("category"),
                                            request.get_param_value("level"), before);
            } catch (const std::exception& error) {
                std::cerr << "Operation logs: " << error.what() << '\n';
                response.status = 503;
                result = parse(R"({"detail":"暂时无法读取运行记录"})");
            }
        }
        response.set_header("Cache-Control", "no-store");
        response.set_content(dump(result.get()), "application/json");
    });
    server.set_post_routing_handler([data](const auto& request, auto& response) {
        if (request.method == "GET" || request.method == "HEAD" || request.method == "OPTIONS") return;
        const auto& path = request.path;
        const char* subject = nullptr;
        if (path == "/api/system-settings") subject = "系统设置";
        else if (path == "/api/plc/settings") subject = "PLC 配置";
        else if (path == "/api/camera-layout-selection" || path.rfind("/api/camera-layouts", 0) == 0) subject = "相机布局";
        else if (path == "/api/collector-settings") subject = "采集配置";
        else if (path == "/api/detection-thresholds") subject = "缺陷检测阈值";
        else if (path == "/api/data-migration/import") subject = "配置导入";
        else if (path == "/api/camera-run/settings" || path == "/api/camera-run/paper-change") subject = "工位设置";
        else if (path == "/api/cameras" || (path.rfind("/api/cameras/", 0) == 0 && request.method != "POST")) subject = "相机配置";
        else if (path.rfind("/api/services/collectors/", 0) == 0 && request.method == "PUT") subject = "采集组部署";
        else if (path.rfind("/api/reference", 0) == 0 && path != "/api/reference-sample-captures") subject = "参考图配置";
        const bool ok = response.status >= 200 && response.status < 300;
        if (subject && ok) {
            if (path == "/api/camera-layout-selection") {
                const auto value = collector_json::parse_document(response.body);
                if (cJSON_IsTrue(collector_json::get(value.get(), "confirmation_required"))) return;
            }
            log_operation(data, "config", "info", "web", std::string(subject) + "已修改 · " + request.method + ' ' + path);
        } else if (path == "/api/plc/connect" || path == "/api/plc/point") {
            std::string message = path == "/api/plc/connect" ? "PLC 连接测试" : "PLC 点位读取";
            message += ok ? "成功" : "失败";
            if (!ok) {
                const auto value = collector_json::parse_document(response.body);
                const auto detail = collector_json::text(collector_json::get(value.get(), "detail"));
                if (!detail.empty()) message += " · " + detail;
            }
            log_operation(data, "plc", ok ? "info" : "warning", "web", message);
        } else if (response.status >= 400 &&
                   (path == "/api/detection/action" || path.rfind("/api/camera-run/", 0) == 0)) {
            const auto value = collector_json::parse_document(response.body);
            const auto detail = collector_json::text(collector_json::get(value.get(), "detail"));
            log_operation(data, "alarm", "warning", "web", "检测操作失败 · " + path + " · " + detail);
        }
    });
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 6) {
        std::cerr << "Usage: inspection_web HOST PORT API_PORT PARENT_PID DATA_DIRECTORY\n";
        return 2;
    }
    try {
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != std::stoi(argv[4])) {
            return 1;
        }

        httplib::Server server;
        const int port = port_number(argv[2]);
        const int api_port = port_number(argv[3]);
        register_detection_routes(server, argv[5], api_port);
        register_result_routes(server, argv[5]);
        register_threshold_routes(server, argv[5]);
        register_reference_routes(server, argv[5], INSPECTION_SAMPLES);
        register_plc_routes(server, argv[5]);
        system_settings(server, argv[5]);
        operation_logs(server, argv[5]);
        auto proxy = [api_port](const httplib::Request& request, httplib::Response& response) {
            if (request.path.rfind("/api/internal/", 0) == 0) {
                response.status = 404;
                response.set_content(R"({"detail":"Not Found"})", "application/json");
                return;
            }
            httplib::Client upstream("127.0.0.1", api_port);
            upstream.set_path_encode(false);
            upstream.set_connection_timeout(2);
            upstream.set_read_timeout(180);
            upstream.set_decompress(false);

            httplib::Request forwarded;
            forwarded.method = request.method;
            forwarded.path = request.target;
            forwarded.body = request.body;
            forwarded.headers = end_to_end_headers(request.headers);
            forwarded.headers.erase("Content-Length");
            forwarded.headers.erase("Expect");
            forwarded.headers.erase("Accept-Encoding");
            forwarded.headers.erase("X-Forwarded-For");
            forwarded.headers.erase("X-Forwarded-Proto");
            forwarded.headers.erase("X-Inspection-Native-Token");
            forwarded.set_header("X-Forwarded-For", request.remote_addr);

            const auto result = upstream.send(forwarded);
            if (!result) {
                response.status = 502;
                response.set_content(R"({"detail":"业务服务暂不可用"})", "application/json");
                return;
            }
            response.status = result->status;
            response.headers = end_to_end_headers(result->headers);
            response.body = std::move(result.value().body);
        };
        server.Get("/", [](const auto&, auto& response) { serve_page(response, inspection_html); });
        server.Get("/detection", [](const auto&, auto& response) { serve_page(response, detection_html); });
        server.Get("/workbench-logo.png", [](const auto&, auto& response) {
            response.set_content(reinterpret_cast<const char*>(workbench_logo), sizeof(workbench_logo), "image/png");
            response.set_header("Cache-Control", "no-cache");
        });
        server.Get("/ui-controls.js", [](const auto&, auto& response) {
            response.set_content(ui_controls, sizeof(ui_controls) - 1, "text/javascript; charset=utf-8");
            response.set_header("Cache-Control", "no-cache");
        });
        server.set_pre_routing_handler([&](const auto& request, auto& response) {
            // Range requests for legacy files are framed by the upstream server.
            // Send its response directly so an already-partial body is not cut twice.
            if ((request.method == "GET" || request.method == "HEAD") && request.has_header("Range") &&
                request.path != "/" && request.path != "/detection" && request.path != "/workbench-logo.png" &&
                request.path != "/ui-controls.js" &&
                !is_native_result_read(request.path) && !is_native_reference_read(request.path) &&
                request.path != "/api/detection/status" &&
                request.path != "/api/detection-thresholds" && request.path != "/api/system-settings" &&
                request.path != "/api/plc/settings" && request.path != "/api/operation-logs") {
                proxy(request, response);
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });
        server.Get(".*", proxy);
        server.Post(".*", proxy);
        server.Put(".*", proxy);
        server.Patch(".*", proxy);
        server.Delete(".*", proxy);
        server.Options(".*", proxy);

        if (!server.bind_to_port(argv[1], port)) {
            std::cerr << "Cannot bind inspection Web frontend to " << argv[1] << ':' << port << '\n';
            return 1;
        }
        return server.listen_after_bind() ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
