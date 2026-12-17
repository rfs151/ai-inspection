#include "plc_http.h"
#include "collector_json.h"
#include "web_database.h"
#include "plc_transport.h"

#include <httplib.h>

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <set>

namespace {

using namespace collector_json;
using namespace web_database;
using namespace httplib;
using namespace inspection_plc;
namespace fs = std::filesystem;

class PlcError : public std::runtime_error {
public:
    PlcError(int status, const std::string& message) : std::runtime_error(message), status(status) {}
    int status;
};

std::string required(const cJSON* item, const char* field, std::size_t maximum = 128)
{
    const auto value = text(get(item, field));
    if (value.empty() || value.size() > maximum ||
        value.find_first_not_of(" \t\r\n") == std::string::npos) {
        throw PlcError(422, std::string("PLC 配置字段无效：") + field);
    }
    return value;
}

int integer(const cJSON* item, const char* field, int minimum, int maximum)
{
    const double value = number(get(item, field), -1);
    if (!(value >= minimum && value <= maximum) || std::trunc(value) != value) {
        throw PlcError(422, std::string("PLC 参数超出范围：") + field);
    }
    return static_cast<int>(value);
}

std::string family(const std::string& protocol)
{
    return protocol == "s7" ? "s7" : "modbus";
}

void unique_profile(const cJSON* item, std::set<std::string>& names, std::set<std::string>& ids)
{
    if (!ids.insert(required(item, "id", 80)).second || !names.insert(required(item, "name", 200)).second) {
        throw PlcError(422, "PLC 配置的名称或编号重复");
    }
}

void validate_profiles(const cJSON* config)
{
    const auto* connections = get(config, "connections");
    const auto* groups = get(config, "point_groups");
    if (!cJSON_IsArray(connections) || !cJSON_IsArray(groups) || cJSON_GetArraySize(connections) > 99 ||
        cJSON_GetArraySize(groups) > 99 || !cJSON_GetStringValue(get(config, "active_connection"))) {
        throw PlcError(422, "PLC 连接或点位组配置无效");
    }
    std::set<std::string> group_names, group_ids;
    for (int i = 0; i < cJSON_GetArraySize(groups); ++i) {
        const auto* group = cJSON_GetArrayItem(groups, i);
        unique_profile(group, group_names, group_ids);
        const auto protocol = required(group, "family");
        if (protocol != "s7" && protocol != "modbus") throw PlcError(422, "点位组协议无效");
        const auto* points = get(group, "points");
        if (!cJSON_IsArray(points) || cJSON_GetArraySize(points) > 99) throw PlcError(422, "点位列表无效");
        std::set<std::string> point_names, point_ids;
        for (int j = 0; j < cJSON_GetArraySize(points); ++j) {
            const auto* point = cJSON_GetArrayItem(points, j);
            unique_profile(point, point_names, point_ids);
            const auto type = required(point, "type");
            const auto role = required(point, "role");
            const auto access = required(point, "access");
            if ((type != "bit" && type != "word") ||
                (access != "read" && access != "write" && access != "readwrite") ||
                (role != "result" && role != "delay" && role != "total" &&
                 role != "ok-count" && role != "ng-count" && role != "custom")) {
                throw PlcError(422, "PLC 点位类型、角色或访问权限无效");
            }
            integer(point, "offset", 0, protocol == "s7" && type == "word" ? 65534 : 65535);
            if (protocol == "s7") {
                integer(point, "db", 1, 65535);
                integer(point, "bit", 0, 7);
            }
        }
    }

    std::set<std::string> connection_names, connection_ids;
    for (int i = 0; i < cJSON_GetArraySize(connections); ++i) {
        const auto* connection = cJSON_GetArrayItem(connections, i);
        unique_profile(connection, connection_names, connection_ids);
        const auto protocol = required(connection, "protocol");
        if (protocol == "modbus-rtu") {
            const auto device = required(connection, "serial_port");
            if (device.rfind("/dev/", 0) != 0) throw PlcError(422, "请填写 Linux 串口设备路径");
            integer(connection, "baud", 1200, 115200);
            integer(connection, "unit", 1, 247);
            integer(connection, "stop_bits", 1, 2);
            const auto parity = required(connection, "parity");
            if (parity != "N" && parity != "E" && parity != "O") throw PlcError(422, "串口校验位无效");
        } else if (protocol == "modbus-tcp" || protocol == "s7") {
            required(connection, "host", 253);
            integer(connection, "port", 1, 65535);
            if (protocol == "modbus-tcp") integer(connection, "unit", 0, 255);
            else {
                integer(connection, "rack", 0, 7);
                integer(connection, "slot", 0, 31);
            }
        } else {
            throw PlcError(422, "PLC 连接协议无效");
        }
        integer(connection, "timeout_ms", 100, 5000);
        const auto group_id = text(get(connection, "point_group"));
        if (!group_id.empty()) {
            const auto* group = find_profile(groups, group_id);
            if (!group || text(get(group, "family")) != family(protocol)) {
                throw PlcError(422, "连接与点位组的协议不匹配");
            }
        }
    }
    const auto selected = text(get(config, "active_connection"));
    if (!selected.empty() && !connection_ids.count(selected)) throw PlcError(422, "当前 PLC 连接不存在");
    if (cJSON_IsTrue(get(config, "automatic"))) {
        const auto* connection = find_profile(connections, selected);
        const auto* group = find_profile(groups, text(get(connection, "point_group")));
        if (!connection || !result_point(group)) {
            throw PlcError(422, "启用自动剔除前，请启用 PLC 连接并关联恰好一个可写的 OK/NG 结果点");
        }
    }
}

Json probe(const cJSON* connection, const cJSON* point)
{
    try {
        Link link(connection);
        auto result = object();
        put(result.get(), "connected", boolean(true));
        if (point) put(result.get(), "value", num(link.read(point)));
        return result;
    } catch (const std::exception& error) {
        throw PlcError(502, error.what());
    }
}

template<class Action>
void reply(Response& response, Action action)
{
    try {
        response.set_content(dump(action().get()), "application/json");
    } catch (const std::exception& error) {
        const auto* plc = dynamic_cast<const PlcError*>(&error);
        if (!plc) std::cerr << "PLC API: " << error.what() << '\n';
        response.status = plc ? plc->status : 503;
        auto body = object();
        put(body.get(), "detail", str(plc ? error.what() : "无法保存或读取 PLC 配置"));
        response.set_content(dump(body.get()), "application/json");
    }
    response.set_header("Cache-Control", "no-store");
}

void require_local(const Request& request)
{
    if (!request.has_header("X-Inspection-PLC") ||
        (request.remote_addr != "127.0.0.1" && request.remote_addr != "::1" &&
         request.remote_addr != "::ffff:127.0.0.1")) {
        throw PlcError(403, "请在本机工作台测试 PLC 通讯");
    }
}

} // namespace

void register_plc_routes(Server& server, const fs::path& data)
{
    const auto database = data / "inspection.sqlite3";
    server.Get("/api/plc/settings", [database](const auto&, auto& response) {
        reply(response, [&] { return load_profiles(database); });
    });
    server.Put("/api/plc/settings", [database, data](const auto& request, auto& response) {
        reply(response, [&] {
            auto input = parse_document(request.body);
            validate_profiles(input.get());
            OutputLock lock(data);
            Database db(database, Mode::write);
            db.execute("CREATE TABLE IF NOT EXISTS plc_profiles (id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL)");
            db.execute("INSERT INTO plc_profiles VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET config=excluded.config",
                       {dump(input.get())});
            return input;
        });
    });

    const auto test = [database](const Request& request, Response& response) {
        reply(response, [&] {
            require_local(request);
            const auto data = parse_document(request.body);
            const auto configs = load_profiles(database);
            const auto* connection = find_profile(get(configs.get(), "connections"), required(data.get(), "connection", 80));
            if (!connection) throw PlcError(404, "PLC 连接不存在");
            const cJSON* point = nullptr;
            if (request.path == "/api/plc/point") {
                const auto group_id = text(get(connection, "point_group"));
                if (group_id != required(data.get(), "group", 80)) throw PlcError(409, "点位组已变更，请刷新");
                const auto* group = find_profile(get(configs.get(), "point_groups"), group_id);
                point = find_profile(get(group, "points"), required(data.get(), "point", 80));
                if (!point) throw PlcError(404, "PLC 点位不存在");
                if (text(get(point, "access")) == "write") throw PlcError(422, "此点位为只写");
            }
            return probe(connection, point);
        });
    };
    server.Post("/api/plc/connect", test);
    server.Post("/api/plc/point", test);
}
