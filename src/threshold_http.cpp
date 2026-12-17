#include "threshold_http.h"
#include "collector_json.h"
#include "web_database.h"

#include <httplib.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

using namespace collector_json;
using namespace web_database;

struct Threshold {
    const char* name;
    double fallback, min, max;
    bool integral = false;
    bool min_exclusive = false;
};

constexpr Threshold fields[] = {
    {"spot_mm", 0, 0, 100},
    {"spot_kernel_radius", 3, 1, 15, true},
    {"spot_max_aspect", 4, 1, 100, false, true},
    {"spot_max_length_px", 21, 1, 10000, true},
    {"hair_mm", 0, 0, 10000},
    {"hair_kernel_radius", 10, 1, 15, true},
    {"hair_min_aspect", 4, 1, 100},
    {"hair_max_width_px", 12, 1, 10000, true},
    {"damage_mm2", 0, 0, 1000000},
    {"damage_min_gray", 245, 1, 255, true},
    {"delta_e", 5, 0, 200, false, true},
    {"stain_area_mm2", 0, 0, 1000000},
    {"stain_min_chroma", .25, 0, 100},
    {"contrast", 20, 1, 255, true},
    {"dark_close_radius", 1, 0, 5, true},
    {"min_area", 8, 1, 100000, true},
    {"hair_length", 24, 2, 10000, true},
    {"damage_area", 80, 1, 1000000, true},
};

class InvalidThreshold : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

double threshold_value(const cJSON* field)
{
    if (cJSON_IsNumber(field)) return number(field);
    if (cJSON_IsTrue(field)) return 1;
    if (cJSON_IsFalse(field)) return 0;
    auto value = text(field);
    const auto end = value.find_last_not_of(" \t\r\n");
    if (end != std::string::npos) {
        value.resize(end + 1);
        char* after = nullptr;
        const auto parsed = std::strtod(value.c_str(), &after);
        if (after == value.data() + value.size() && after != value.data()) return parsed;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

Json normalize(const cJSON* input)
{
    if (!cJSON_IsObject(input)) throw InvalidThreshold("缺陷检测阈值须为 JSON 对象");
    auto result = object();
    for (const auto& setting : fields) {
        const auto* field = get(input, setting.name);
        const double value = field ? threshold_value(field) : setting.fallback;
        if (!std::isfinite(value) || value < setting.min || value > setting.max ||
            (setting.min_exclusive && value == setting.min) ||
            (setting.integral && std::trunc(value) != value)) {
            throw InvalidThreshold(std::string("缺陷检测阈值无效：") + setting.name);
        }
        put(result.get(), setting.name, num(value));
    }
    return result;
}

template<class Handler>
void respond(httplib::Response& response, Handler handler)
{
    try {
        response.set_content(dump(handler().get()), "application/json");
    } catch (const std::exception& error) {
        const bool invalid = dynamic_cast<const InvalidThreshold*>(&error) != nullptr;
        if (!invalid) std::cerr << "Threshold API: " << error.what() << '\n';
        auto result = object();
        put(result.get(), "detail", str(invalid ? error.what() : "无法读取或保存缺陷检测阈值"));
        response.status = invalid ? 422 : 500;
        response.set_content(dump(result.get()), "application/json");
    }
}

} // namespace

void register_threshold_routes(httplib::Server& server, const std::filesystem::path& data)
{
    const auto database = data / "inspection.sqlite3";
    server.Get("/api/detection-thresholds", [database](const auto&, auto& response) {
        respond(response, [&] {
            Database db(database);
            auto stored = object();
            db.select("SELECT config FROM detection_thresholds WHERE id=1",
                      [&](sqlite3_stmt* row) { stored = parse(column(row, 0)); });
            return normalize(stored.get());
        });
    });
    server.Put("/api/detection-thresholds", [database](const auto& request, auto& response) {
        respond(response, [&] {
            const auto input = parse_document(request.body);
            auto settings = normalize(input.get());
            Database db(database, Mode::write);
            db.execute("INSERT INTO detection_thresholds VALUES(1, ?) "
                       "ON CONFLICT(id) DO UPDATE SET config=excluded.config", {dump(settings.get())});
            return settings;
        });
    });
}
