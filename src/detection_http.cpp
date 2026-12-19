#include "detection_http.h"
#include "collector_json.h"
#include "camera_action_lock.h"
#include "plc_transport.h"
#include "web_database.h"

#include <httplib.h>
#include <openssl/sha.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

namespace {

using namespace collector_json;
using namespace web_database;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

class ApiError : public std::runtime_error {
public:
    ApiError(int status, const std::string& message) : std::runtime_error(message), status(status) {}
    int status;
};

template<class Handler>
void handle(httplib::Response& response, Handler action)
{
    auto write = [&](const cJSON* result) {
        response.set_header("Cache-Control", "no-store");
        response.set_content(dump(result), "application/json");
    };
    try {
        write(action().get());
    } catch (const std::exception& error) {
        const auto* api = dynamic_cast<const ApiError*>(&error);
        response.status = api ? api->status : 503;
        if (!api) std::cerr << "Detection API: " << error.what() << '\n';
        auto body = object();
        put(body.get(), "detail", str(api ? error.what() : "无法读取采集状态，请查看 Web 服务日志"));
        write(body.get());
    }
}

struct Camera {
    std::string id, name;
    int number, group;
    bool enabled;
};

struct Configuration {
    std::string layout_id, layout_name;
    std::vector<Camera> cameras;
    std::map<int, bool> groups;
    int missing = 0;
};

Configuration read_configuration(const fs::path& data)
{
    Database db(data / "inspection.sqlite3");
    Configuration config;
    auto members = array();
    auto assignments = object();
    db.select("SELECT id, name, cameras, parameters FROM camera_layouts WHERE selected=1",
              [&](sqlite3_stmt* row) {
        config.layout_id = column(row, 0);
        config.layout_name = column(row, 1);
        members = parse(column(row, 2));
        const auto settings = parse(column(row, 3));
        assignments = copy(get(settings.get(), "capture_groups"));
    });

    if (!config.layout_id.empty()) {
        for (int i = 0; i < cJSON_GetArraySize(members.get()); ++i) {
            const auto id = text(cJSON_GetArrayItem(members.get(), i));
            if (id.empty()) continue;
            const int group = number(get(assignments.get(), id.c_str()), -1);
            if (group >= 0) config.groups.emplace(group, false);
        }
        db.select("SELECT d.group_id FROM layout_collector_deployments d JOIN camera_layouts l "
                  "ON l.id=d.layout_id WHERE l.selected=1", [&](sqlite3_stmt* row) {
            const auto found = config.groups.find(sqlite3_column_int64(row, 0));
            if (found != config.groups.end()) found->second = true;
        });
        // Unbound slots are also part of the layout's required cameras.
        config.missing = cJSON_GetArraySize(members.get());
    } else {
        bool migrated = false;
        db.select("SELECT 1 FROM collector_layout_migration WHERE id=1", [&](sqlite3_stmt*) { migrated = true; });
        const auto* configured = std::getenv("INSPECTION_COLLECTOR_GROUPS");
        const fs::path path = configured && *configured ? fs::path(configured) : data / "collector-groups.json";
        if (migrated || (!configured && !fs::exists(path))) {
            config.groups.emplace(1, true);
        } else {
            std::ifstream file(path);
            if (!file) throw std::runtime_error("Cannot open collector deployment configuration");
            std::ostringstream buffer;
            buffer << file.rdbuf();
            const auto groups = parse(buffer.str());
            for (int group = 0; group <= 9; ++group) {
                if (get(groups.get(), std::to_string(group).c_str())) config.groups.emplace(group, true);
            }
        }
    }

    std::map<std::string, int> selected;
    for (int i = 0; i < cJSON_GetArraySize(members.get()); ++i) {
        const auto id = text(cJSON_GetArrayItem(members.get(), i));
        if (!id.empty()) selected.emplace(id, number(get(assignments.get(), id.c_str()), -1));
    }
    const int default_group = config.groups.empty() ? 1 : config.groups.begin()->first;
    db.select("SELECT id, camera_number, enabled, json_extract(config, '$.name'), json_extract(config, '$.mode') "
              "FROM cameras WHERE archived=0 "
              "ORDER BY camera_number", [&](sqlite3_stmt* row) {
        if (config.layout_id.empty() && column(row, 4) == "virtual_line") return;
        const auto id = column(row, 0);
        int group = default_group;
        if (!config.layout_id.empty()) {
            const auto found = selected.find(id);
            if (found == selected.end()) return;
            group = found->second;
            --config.missing;
        }
        config.cameras.push_back({id, column(row, 3), static_cast<int>(sqlite3_column_int64(row, 1)),
                                  group, sqlite3_column_int64(row, 2) != 0});
    });
    return config;
}

std::string layout_prefix(const std::string& id)
{
    if (id.empty()) return {};
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(id.data()), id.size(), digest);
    constexpr char hex[] = "0123456789abcdef";
    std::string prefix;
    for (int i = 0; i < 8; ++i) {
        prefix += hex[digest[i] >> 4];
        prefix += hex[digest[i] & 15];
    }
    return prefix + '-';
}

Json collector_call(const std::string& socket, int group, const cJSON* request,
                    std::chrono::milliseconds timeout)
{
    httplib::Client client(socket, 0);
    client.set_address_family(AF_UNIX);
    client.set_connection_timeout(timeout);
    client.set_read_timeout(timeout);
    client.set_write_timeout(timeout);
    const auto response = client.Post("/rpc", dump(request), "application/json");
    if (!response) {
        const bool timed_out = response.error() == httplib::Error::ConnectionTimeout;
        throw ApiError(timed_out ? 504 : 503, "采集组 " + std::to_string(group) +
                       (timed_out ? " 响应超时" : " 不可用，请检查采集组进程"));
    }
    auto result = parse(response->body);
    if (response->status != 200) {
        const auto detail = text(get(result.get(), "detail"));
        throw ApiError(response->status, detail.empty() ? "采集服务请求失败" : detail);
    }
    return result;
}

struct GroupStatus {
    std::string error;
    Json snapshot{nullptr, cJSON_Delete};
};

std::string collector_socket(const fs::path& data, const std::string& prefix, int group)
{
    return (data / ".collector" / (prefix + "group-" + std::to_string(group) + ".sock")).string();
}

Json group_snapshot(const std::string& socket, int group)
{
    const auto request = parse(R"({"action":"status"})");
    return collector_call(socket, group, request.get(), 800ms);
}

const cJSON* find_job(const cJSON* snapshot, const std::string& id)
{
    const auto* jobs = get(snapshot, "jobs");
    for (int i = 0; i < cJSON_GetArraySize(jobs); ++i) {
        const auto* job = cJSON_GetArrayItem(jobs, i);
        if (text(get(job, "id")) == id) return job;
    }
    return nullptr;
}

Json detection_status(const fs::path& data)
{
    const auto config = read_configuration(data);
    const auto prefix = layout_prefix(config.layout_id);
    std::map<int, GroupStatus> statuses;
    std::vector<std::pair<int, std::future<GroupStatus>>> pending;
    auto finish = [&] {
        for (auto& [group, result] : pending) statuses.emplace(group, result.get());
        pending.clear();
    };
    for (const auto& [group, deployed] : config.groups) {
        if (!deployed) {
            statuses[group].error = "采集组未部署";
            continue;
        }
        pending.emplace_back(group, std::async(std::launch::async, [&, group] {
            try {
                return GroupStatus{"", group_snapshot(collector_socket(data, prefix, group), group)};
            } catch (const std::exception& error) {
                return GroupStatus{error.what(), {nullptr, cJSON_Delete}};
            }
        }));
        if (pending.size() == 16) finish();
    }
    finish();

    auto groups = array();
    auto cameras = array();
    for (const auto& [group, status] : statuses) {
        auto row = object();
        put(row.get(), "group", num(group));
        put(row.get(), "pid", copy(get(status.snapshot.get(), "pid")));
        put(row.get(), "error", str(status.error));
        put(row.get(), "plc", copy(get(status.snapshot.get(), "plc")));
        push(groups.get(), std::move(row));
    }
    for (const auto& camera : config.cameras) {
        const auto group = statuses.find(camera.group);
        const bool online = group != statuses.end() && group->second.error.empty();
        const auto* job = online ? find_job(group->second.snapshot.get(), camera.id) : nullptr;
        const auto* state = get(job, "public");
        auto row = object();
        put(row.get(), "id", str(camera.id));
        put(row.get(), "number", num(camera.number));
        put(row.get(), "name", str(camera.name));
        put(row.get(), "group", camera.group >= 0 ? num(camera.group) : copy(nullptr));
        put(row.get(), "enabled", boolean(camera.enabled));
        put(row.get(), "online", boolean(online));
        put(row.get(), "state", state ? copy(get(state, "state")) : str("stopped"));
        put(row.get(), "batch_number", copy(get(state, "batch_number")));
        put(row.get(), "session", copy(get(job, "session")));
        put(row.get(), "error", copy(get(state, "error")));
        put(row.get(), "frame", copy(get(state, "frame")));
        put(row.get(), "actual_fps", copy(get(state, "actual_fps")));
        put(row.get(), "access_blocked", copy(get(state, "access_blocked")));
        push(cameras.get(), std::move(row));
    }

    auto result = object();
    try {
        const auto profiles = inspection_plc::load_profiles(data / "inspection.sqlite3");
        const auto active = text(get(profiles.get(), "active_connection"));
        const auto* connection = inspection_plc::find_profile(get(profiles.get(), "connections"), active);
        auto plc = object();
        put(plc.get(), "name", copy(get(connection, "name")));
        put(plc.get(), "automatic", boolean(cJSON_IsTrue(get(profiles.get(), "automatic"))));
        put(result.get(), "plc", std::move(plc));
    } catch (const std::exception&) {
        put(result.get(), "plc", copy(nullptr));
    }
    put(result.get(), "layout_id", str(config.layout_id));
    put(result.get(), "layout_name", str(config.layout_name));
    put(result.get(), "missing_cameras", num(config.missing));
    put(result.get(), "groups", std::move(groups));
    put(result.get(), "cameras", std::move(cameras));
    return result;
}

void stop_job(const std::string& socket, int group, const std::string& id)
{
    auto command = object();
    put(command.get(), "action", str("stop"));
    put(command.get(), "id", str(id));
    collector_call(socket, group, command.get(), 4s);
}

Json stop_detection(const fs::path& data, const cJSON* request)
{
    const auto config = read_configuration(data);
    if (config.layout_id != text(get(request, "layout_id"))) {
        throw ApiError(409, "当前布局已变化，请刷新采集检测页面");
    }
    const auto* selected_group = get(request, "group");
    const bool single_group = selected_group && !cJSON_IsNull(selected_group);
    const double selected = number(selected_group, -1);
    if (single_group && (selected < 0 || selected > 9 || std::floor(selected) != selected)) {
        throw ApiError(422, "采集组参数无效");
    }
    if (single_group && !config.groups.count(static_cast<int>(selected))) {
        throw ApiError(404, "当前布局没有该采集组");
    }

    const auto prefix = layout_prefix(config.layout_id);
    std::exception_ptr failed;
    int count = 0;
    for (const auto& [group, deployed] : config.groups) {
        if (single_group && selected != group) continue;
        try {
            if (!deployed) {
                if (single_group) throw ApiError(422, "当前采集组未部署");
                continue;
            }
            const auto socket = collector_socket(data, prefix, group);
            const auto snapshot = group_snapshot(socket, group);
            for (const auto& camera : config.cameras) {
                if (!camera.enabled || camera.group != group ||
                    !cJSON_IsTrue(get(find_job(snapshot.get(), camera.id), "active"))) continue;
                try {
                    stop_job(socket, group, camera.id);
                    ++count;
                } catch (const std::exception&) {
                    if (!failed) failed = std::current_exception();
                }
            }
        } catch (const std::exception&) {
            if (!failed) failed = std::current_exception();
        }
    }
    if (failed) std::rethrow_exception(failed);
    auto result = object();
    put(result.get(), "count", num(count));
    return result;
}

Json execute_detection(const fs::path& data, int api_port, const std::string& token, const std::string& body)
{
    auto request = parse_document(body);
    if (!cJSON_IsObject(request.get()) || !cJSON_GetStringValue(get(request.get(), "layout_id"))) {
        throw ApiError(422, "采集请求缺少布局标识");
    }
    const auto action = text(get(request.get(), "action"));
    if (action != "start" && action != "stop") throw ApiError(422, "采集操作必须为启动或停止");

    CameraActionLock lock(data);
    if (action == "stop") return stop_detection(data, request.get());

    httplib::Client api("127.0.0.1", api_port);
    api.set_connection_timeout(2);
    api.set_read_timeout(120);
    const auto plan = api.Post("/api/internal/detection-plan", {{"X-Inspection-Native-Token", token}},
                               dump(request.get()), "application/json");
    if (!plan) throw ApiError(503, "无法读取检测配置");
    if (plan->status != 200) {
        const auto error = parse(plan->body);
        auto detail = text(get(error.get(), "detail"));
        if (detail.empty()) detail = plan->status == 422 ? "采集操作参数无效" : "无法准备检测任务";
        throw ApiError(plan->status, detail);
    }
    auto result = parse(plan->body);
    const auto* targets = get(result.get(), "jobs");
    std::vector<const cJSON*> started;
    for (int i = 0; i < cJSON_GetArraySize(targets); ++i) {
        const auto* target = cJSON_GetArrayItem(targets, i);
        try {
            auto command = object();
            put(command.get(), "action", str("start"));
            put(command.get(), "job", copy(get(target, "job")));
            collector_call(text(get(target, "socket")), number(get(target, "group")), command.get(), 4s);
            started.push_back(target);
        } catch (const std::exception&) {
            for (const auto* active : started) {
                try {
                    stop_job(text(get(active, "socket")), number(get(active, "group")), text(get(active, "id")));
                } catch (const std::exception& error) {
                    std::cerr << "Cannot roll back detection job " << text(get(active, "id")) << ": " << error.what() << '\n';
                }
            }
            throw;
        }
    }
    cJSON_DeleteItemFromObjectCaseSensitive(result.get(), "jobs");
    return result;
}

} // namespace

void register_detection_routes(httplib::Server& server, const fs::path& data, int api_port)
{
    const char* token = std::getenv("INSPECTION_NATIVE_TOKEN");
    if (!token || !*token) throw std::runtime_error("Missing native Web service credentials");
    server.Get("/api/detection/status", [data](const auto&, auto& response) {
        handle(response, [&] { return detection_status(data); });
    });
    server.Post("/api/detection/action", [data, api_port, token = std::string(token)](const auto& request, auto& response) {
        handle(response, [&] { return execute_detection(data, api_port, token, request.body); });
    });
}
