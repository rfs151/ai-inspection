#include "results_http.h"
#include "collector_json.h"
#include "evidence_crop.h"
#include "web_database.h"

#include <httplib.h>
#include <openssl/rand.h>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <chrono>
#include <ctime>
#include <map>
#include <iostream>
#include <limits>
#include <mutex>
#include <regex>
#include <thread>

namespace {

using namespace collector_json;
using namespace web_database;
using namespace httplib;
namespace fs = std::filesystem;
using Id = std::int64_t;

Json integer(Id value)
{
    return own(cJSON_CreateRaw(std::to_string(value).c_str()));
}

class ValidationError : public std::runtime_error {
public:
    explicit ValidationError(const std::string& parameter)
        : std::runtime_error("参数无效：" + parameter) {}
};

bool parse_integer(std::string value, Id& result)
{
    const auto start = value.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return false;
    auto end = value.find_last_not_of(" \t\r\n") + 1;
    const auto first = start + (value[start] == '+');
    if (first == end) return false;
    const auto parsed = std::from_chars(value.data() + first, value.data() + end, result);
    return parsed.ec == std::errc{} && parsed.ptr == value.data() + end;
}

Id parameter(const Request& req, const char* name, Id fallback, Id minimum,
             Id maximum = std::numeric_limits<Id>::max())
{
    if (!req.has_param(name)) return fallback;
    Id result;
    if (!parse_integer(req.get_param_value(name), result) || result < minimum || result > maximum) {
        throw ValidationError(name);
    }
    return result;
}

bool boolean_parameter(const Request& req, const char* name, bool fallback)
{
    if (!req.has_param(name)) return fallback;
    auto value = req.get_param_value(name);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value == "1" || value == "true" || value == "on" || value == "yes" || value == "t" || value == "y") return true;
    if (value == "0" || value == "false" || value == "off" || value == "no" || value == "f" || value == "n") return false;
    throw ValidationError(name);
}

void reply(Response& response, Json result, int status = 200)
{
    response.status = status;
    response.set_content(dump(result.get()), "application/json");
}

void failure(Response& response, int status, const std::string& message)
{
    auto body = object();
    put(body.get(), "detail", str(message));
    reply(response, std::move(body), status);
}

template<class Handler>
void json_route(Response& response, Handler handler)
{
    try {
        reply(response, handler());
    } catch (const ValidationError& error) {
        failure(response, 422, error.what());
    } catch (const std::exception& error) {
        std::cerr << "Results API: " << error.what() << '\n';
        failure(response, 500, "读取检测结果失败");
    }
}

struct Filter {
    std::string where;
    std::vector<std::string> parameters;

    void add(const std::string& expression, std::string parameter)
    {
        where += (where.empty() ? " WHERE " : " AND ") + expression;
        parameters.push_back(std::move(parameter));
    }
};

Filter filter(const Request& request)
{
    const auto camera = request.get_param_value("camera_id");
    const auto verdict = request.get_param_value("verdict");
    const auto scope = request.get_param_value("scope");
    Filter query;
    if (!camera.empty()) query.add("camera_id = ?", camera);
    if (!verdict.empty()) {
        if (verdict != "OK" && verdict != "NG" && verdict != "INCOMPLETE") throw ValidationError("verdict");
        query.add("verdict = ?", verdict);
    }
    const auto batch = request.get_param_value("batch");
    if (!batch.empty())
        query.add("coalesce(json_extract(result, '$.batch_number'), json_extract(result, '$.mvs_batch')) = ?", batch);
    const auto start = request.get_param_value("start_date");
    const auto end = request.get_param_value("end_date");
    if (!start.empty()) query.add("created_at >= ?", start);
    if (!end.empty()) query.add("created_at < date(?, '+1 day')", end);
    if (scope == "mvs") {
        query.add("json_extract(result, ?) IS NOT NULL", "$.mvs_batch");
    } else if (!scope.empty() && scope != "all") {
        throw ValidationError("scope");
    }
    return query;
}

Json result_json(sqlite3_stmt* row)
{
    const auto id = column(row, 0);
    auto result = parse(column(row, 7));
    if (!cJSON_IsObject(result.get())) throw std::runtime_error("Invalid stored result");
    const auto url = "/api/results/" + id;
    const auto legacy = text(get(result.get(), "evidence"));
    for (const auto& [field, route] : {std::pair{"full_frame_image", "/full-frame-image"},
                                      {"ok_original_image", "/ok-original"}, {"ng_original_image", "/ng-original"}}) {
        if (!text(get(result.get(), field)).empty()) put(result.get(), field, str(url + route));
    }
    auto* defects = get(result.get(), "defects");
    for (int index = 0; index < cJSON_GetArraySize(defects); ++index) {
        auto* defect = cJSON_GetArrayItem(defects, index);
        const auto local = url + "/image/" + std::to_string(index);
        if (!legacy.empty() || !text(get(defect, "image")).empty()) put(defect, "image", str(local));
        if (!text(get(defect, "original_image")).empty()) put(defect, "original_image", str(local + "/original"));
    }
    put(result.get(), "evidence", copy(get(cJSON_GetArrayItem(defects, 0), "image")));
    auto add = [&](const char* field, Json value) {
        if (!get(result.get(), field)) put(result.get(), field, std::move(value));
    };
    add("id", integer(sqlite3_column_int64(row, 0)));
    add("camera_id", sqlite3_column_text(row, 1) ? str(column(row, 1)) : copy(nullptr));
    add("camera_name", str(column(row, 2)));
    add("camera_number", sqlite3_column_text(row, 8) ? integer(sqlite3_column_int64(row, 8)) : copy(nullptr));
    add("session", str(column(row, 4)));
    add("created_at", str(column(row, 3)));
    add("revision", sqlite3_column_text(row, 5) ? integer(sqlite3_column_int64(row, 5)) : copy(nullptr));
    add("recipe", parse(column(row, 6)));
    return result;
}

Json select_results(Database& db, Filter query, Id limit, Id offset, Id* has_next = nullptr)
{
    auto result = array();
    query.parameters.push_back(std::to_string(limit + (has_next != nullptr)));
    query.parameters.push_back(std::to_string(offset));
    Id read = 0;
    db.select("SELECT id, camera_id, camera_name, created_at, run_id, revision, recipe, result, "
              "(SELECT camera_number FROM cameras WHERE cameras.id=inspections.camera_id) "
              "FROM inspections" + query.where + " ORDER BY id DESC LIMIT ? OFFSET ?", [&](sqlite3_stmt* row) {
        if (read++ < limit) push(result.get(), result_json(row));
    }, query.parameters);
    if (has_next) *has_next = read > limit;
    return result;
}

Id select_integer(Database& db, const std::string& sql, const std::vector<std::string>& arguments = {})
{
    Id result = 0;
    db.select(sql, [&](sqlite3_stmt* row) { result = sqlite3_column_int64(row, 0); }, arguments);
    return result;
}

Json result_page(Database& db, const Request& request)
{
    auto query = filter(request);
    Id page = parameter(request, "page", 1, 1);
    const Id limit = parameter(request, "limit", 30, 1, 100);
    const Id through = request.has_param("through") ? parameter(request, "through", 0, 0)
        : select_integer(db, "SELECT last_id FROM result_sequence WHERE id=1");
    const bool include_total = boolean_parameter(request, "include_total", true);
    query.add("id <= ?", std::to_string(through));
    auto result = object();
    Id has_next = 0;
    if (include_total) {
        const auto total = select_integer(db, "SELECT count(*) FROM inspections" + query.where, query.parameters);
        const Id pages = std::max<Id>(1, total / limit + (total % limit != 0));
        page = std::min(page, pages);
        put(result.get(), "total", integer(total));
        put(result.get(), "pages", integer(pages));
    }
    const auto offset = (page - 1) > std::numeric_limits<Id>::max() / limit
        ? std::numeric_limits<Id>::max() : (page - 1) * limit;
    put(result.get(), "items", select_results(db, query, limit, offset, include_total ? nullptr : &has_next));
    put(result.get(), "page", integer(page));
    put(result.get(), "through", integer(through));
    if (!include_total) put(result.get(), "has_next", boolean(has_next));
    return result;
}

Json inspection_stats(Database& db, const std::string& camera)
{
    Filter query;
    if (!camera.empty()) query.add("camera_id = ?", camera);
    auto counts = parse(R"({"OK":0,"NG":0,"INCOMPLETE":0})");
    db.select("SELECT verdict, count(*) FROM inspections" + query.where + " GROUP BY verdict",
              [&](sqlite3_stmt* row) {
        put(counts.get(), column(row, 0).c_str(), num(sqlite3_column_int64(row, 1)));
    }, query.parameters);
    const auto rate = number(get(counts.get(), "NG")) /
        std::max(1.0, number(get(counts.get(), "OK")) + number(get(counts.get(), "NG")));
    auto defects = object();
    const auto condition = query.where.empty() ? " WHERE " : query.where + " AND ";
    db.select("SELECT json_extract(item.value, '$.type'), count(*) FROM inspections, "
              "json_each(inspections.result, '$.defects') item" +
              condition + "verdict IN ('NG', 'INCOMPLETE') GROUP BY 1", [&](sqlite3_stmt* row) {
        const auto name = column(row, 0);
        put(defects.get(), sqlite3_column_text(row, 0) ? name.c_str() : "null", integer(sqlite3_column_int64(row, 1)));
    }, query.parameters);
    auto result = object();
    put(result.get(), "counts", std::move(counts));
    put(result.get(), "defects", std::move(defects));
    put(result.get(), "ng_rate", num(rate));
    return result;
}

using VerdictCounts = std::array<Id, 3>;

Json counts_json(const VerdictCounts& counts)
{
    auto result = object();
    put(result.get(), "OK", integer(counts[0]));
    put(result.get(), "NG", integer(counts[1]));
    put(result.get(), "INCOMPLETE", integer(counts[2]));
    return result;
}

Json inspection_analysis(Database& db, const Request& request)
{
    const auto minutes = parameter(request, "minutes", 1, 1, 10);
    if (minutes != 1 && minutes != 5 && minutes != 10) throw ValidationError("minutes");
    constexpr Id interval = 10;
    const Id end = (std::time(nullptr) / interval + 1) * interval;
    const Id start = end - minutes * 60;
    std::vector<VerdictCounts> buckets(static_cast<std::size_t>((end - start) / interval));
    struct CameraStats {
        std::string name;
        Id number = 0;
        VerdictCounts counts{};
    };
    std::map<std::string, CameraStats> cameras;
    VerdictCounts totals{};
    db.select(R"(
        SELECT CAST(strftime('%s', i.created_at) AS INTEGER) / 10, i.camera_id, c.camera_number,
               COALESCE(json_extract(c.config, '$.name'), MAX(i.camera_name)), i.verdict, count(*)
        FROM inspections i LEFT JOIN cameras c ON c.id = i.camera_id
        WHERE i.created_at >= strftime('%Y-%m-%dT%H:%M:%S', ?, 'unixepoch')
          AND i.created_at < strftime('%Y-%m-%dT%H:%M:%S', ?, 'unixepoch')
          AND json_extract(i.result, '$.mvs_batch') IS NOT NULL
        GROUP BY 1, 2, 5
    )", [&](sqlite3_stmt* row) {
        const Id index = sqlite3_column_int64(row, 0) - start / interval;
        if (index < 0 || index >= static_cast<Id>(buckets.size())) return;
        const auto verdict = column(row, 4);
        const std::size_t kind = verdict == "OK" ? 0 : verdict == "NG" ? 1 : 2;
        const Id count = sqlite3_column_int64(row, 5);
        auto& camera = cameras[column(row, 1)];
        camera.name = column(row, 3);
        camera.number = sqlite3_column_int64(row, 2);
        camera.counts[kind] += count;
        buckets[index][kind] += count;
        totals[kind] += count;
    }, {std::to_string(start), std::to_string(end)});
    // The camera table spans all rolls and sessions sharing the displayed batch numbers.
    const auto batch_count = request.get_param_value_count("batch");
    if (batch_count) {
        cameras.clear();
        std::vector<std::string> batches;
        std::string placeholders;
        for (size_t i = 0; i < batch_count; ++i) {
            batches.push_back(request.get_param_value("batch", i));
            placeholders += i ? ",?" : "?";
        }
        db.select(R"(
            SELECT i.camera_id, c.camera_number, COALESCE(json_extract(c.config, '$.name'), MAX(i.camera_name)),
                   i.verdict, count(*)
            FROM inspections i LEFT JOIN cameras c ON c.id = i.camera_id
            WHERE json_extract(i.result, '$.batch_number') IN ()" + placeholders +
            ") GROUP BY i.camera_id, i.verdict", [&](sqlite3_stmt* row) {
            auto& camera = cameras[column(row, 0)];
            camera.number = sqlite3_column_int64(row, 1);
            camera.name = column(row, 2);
            const auto verdict = column(row, 3);
            camera.counts[verdict == "OK" ? 0 : verdict == "NG" ? 1 : 2] += sqlite3_column_int64(row, 4);
        }, batches);
    }
    auto time_rows = array();
    for (std::size_t i = 0; i < buckets.size(); ++i) {
        auto row = counts_json(buckets[i]);
        put(row.get(), "start", integer(start + static_cast<Id>(i) * interval));
        push(time_rows.get(), std::move(row));
    }
    auto camera_rows = array();
    for (const auto& entry : cameras) {
        const auto& camera = entry.second;
        auto row = counts_json(camera.counts);
        put(row.get(), "id", str(entry.first));
        put(row.get(), "name", str(camera.name));
        put(row.get(), "number", camera.number > 0 ? integer(camera.number) : copy(nullptr));
        push(camera_rows.get(), std::move(row));
    }
    auto result = object();
    put(result.get(), "counts", counts_json(totals));
    put(result.get(), "buckets", std::move(time_rows));
    put(result.get(), "cameras", std::move(camera_rows));
    return result;
}

constexpr auto frame_route = R"(/api/results/([^/]+)/(full-frame-image|ok-original|ng-original))";
constexpr auto evidence_route = R"(/api/results/([^/]+)/image(?:/([^/]+)(?:/([^/]+))?)?)";
constexpr auto cleanup_route = R"(/api/results/cleanup/([^/]+))";

struct Evidence {
    std::string session;
    Json result{nullptr, cJSON_Delete};
};

Evidence load_evidence(const fs::path& database, const std::string& id, const std::string& verdict)
{
    Id parsed;
    if (!parse_integer(id, parsed)) throw ValidationError("result_id");
    Database db(database);
    Evidence result;
    db.select("SELECT run_id, result FROM inspections WHERE id=? AND (?='' OR verdict=?)",
              [&](sqlite3_stmt* row) {
        result.session = column(row, 0);
        result.result = parse(column(row, 1));
    }, {std::to_string(parsed), verdict, verdict});
    return result;
}

fs::path evidence_file(const fs::path& data, const Evidence& evidence, const std::string& name,
                       const std::regex& pattern)
{
    if (!std::regex_match(name, pattern) || evidence.session.empty() ||
        evidence.session == "." || evidence.session == ".." ||
        evidence.session.find('/') != std::string::npos) return {};
    const auto directory = fs::weakly_canonical(data / "runs") / evidence.session;
    const auto path = directory / name;
    if (fs::is_symlink(directory) || fs::is_symlink(path) || !fs::is_regular_file(path)) return {};
    return path;
}

cv::Mat load_image(const fs::path& path)
{
    return cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
}

void jpeg(Response& response, cv::Mat image, bool thumbnail)
{
    if (thumbnail && !image.empty()) {
        const double scale = std::min({1.0, 192.0 / image.cols, 128.0 / image.rows});
        if (scale < 1) {
            cv::resize(image, image, {std::max(1, cvRound(image.cols * scale)),
                                      std::max(1, cvRound(image.rows * scale))}, 0, 0, cv::INTER_LANCZOS4);
        }
        response.set_header("Cache-Control", "private, max-age=3600");
    }
    std::vector<unsigned char> encoded;
    if (image.empty() || !cv::imencode(".jpg", image, encoded,
            {cv::IMWRITE_JPEG_QUALITY, thumbnail ? 85 : 95})) {
        failure(response, 422, "无法生成图片缩略图");
        return;
    }
    response.set_content(reinterpret_cast<const char*>(encoded.data()), encoded.size(), "image/jpeg");
}

void image_file(Response& response, const fs::path& path, bool original, bool thumbnail, bool download)
{
    if (thumbnail && !download) {
        jpeg(response, load_image(path), true);
        return;
    }
    response.set_file_content(path.string(), path.extension() == ".png" ? "image/png" : "image/jpeg");
    if (original) response.set_header("Content-Disposition", std::string(download ? "attachment" : "inline") +
                                      "; filename=\"" + path.filename().string() + "\"");
}

void frame_image(const fs::path& data, const Request& request, Response& response)
{
    static const std::regex full(R"([0-9]+-full-frame\.jpg)");
    static const std::regex ok(R"([0-9]+-ok-original\.(?:png|jpg))");
    static const std::regex ng(R"([0-9]+-ng-original\.(?:png|jpg))");
    const auto kind = request.matches[2].str();
    const bool original = kind != "full-frame-image";
    const bool is_ok = kind == "ok-original";
    const std::string verdict = !original ? "" : is_ok ? "OK" : "NG";
    const auto stored = load_evidence(data / "inspection.sqlite3", request.matches[1].str(), verdict);
    const char* key = !original ? "full_frame_image" : is_ok ? "ok_original_image" : "ng_original_image";
    const auto path = evidence_file(data, stored, text(get(stored.result.get(), key)), !original ? full : is_ok ? ok : ng);
    const bool thumbnail = boolean_parameter(request, "thumbnail", false);
    const bool download = original && boolean_parameter(request, "download", false);
    if (path.empty()) {
        failure(response, 404, original ? verdict + " 原图不存在" : "整帧检测图不存在");
        return;
    }
    image_file(response, path, original, thumbnail, download);
}

void defect_image(const fs::path& data, const Request& request, Response& response)
{
    static const std::regex marked_file(R"([0-9]+-[0-9]+\.jpg)");
    static const std::regex original_file(R"([0-9]+(?:-[0-9]+)?-original\.jpg)");
    static const std::regex legacy_file(R"([0-9]+\.jpg)");
    const auto stored = load_evidence(data / "inspection.sqlite3", request.matches[1].str(), "");
    Id index = 0;
    if (request.matches[2].matched && !parse_integer(request.matches[2].str(), index)) {
        throw ValidationError("defect_index");
    }
    const auto variant = request.matches[3].matched ? request.matches[3].str() : "marked";
    if (variant != "marked" && variant != "original") throw ValidationError("variant");
    const bool original = variant == "original";
    const bool thumbnail = boolean_parameter(request, "thumbnail", false);
    const auto* defects = get(stored.result.get(), "defects");
    if (index >= 0 && index < cJSON_GetArraySize(defects)) {
        const auto* defect = cJSON_GetArrayItem(defects, static_cast<int>(index));
        const auto path = evidence_file(data, stored, text(get(defect, original ? "original_image" : "image")),
                                        original ? original_file : marked_file);
        if (!path.empty()) {
            image_file(response, path, false, thumbnail, false);
            return;
        }
        const auto legacy = evidence_file(data, stored, text(get(stored.result.get(), "evidence")), legacy_file);
        if (!original && !legacy.empty()) {
            const auto coordinate = [&](const char* key) {
                return static_cast<int>(std::clamp(number(get(defect, key)), -1.0e8, 1.0e8));
            };
            const cv::Rect bounds(coordinate("x"), coordinate("y"), coordinate("width"), coordinate("height"));
            jpeg(response, crop_defect(load_image(legacy), bounds).pixels, thumbnail);
            return;
        }
    }
    failure(response, 404, "缺陷局部图不存在");
}

template<class Handler>
void image_route(Response& response, Handler handler)
{
    try {
        handler();
    } catch (const ValidationError& error) {
        failure(response, 422, error.what());
    } catch (const cv::Exception&) {
        failure(response, 422, "无法读取检测图片");
    } catch (const std::exception& error) {
        std::cerr << "Results image API: " << error.what() << '\n';
        failure(response, 500, "读取检测图片失败");
    }
}

class ResultCleanup {
public:
    explicit ResultCleanup(fs::path data) : data_(std::move(data)) {}
    ~ResultCleanup()
    {
        if (worker_.joinable()) worker_.join();
    }

    void start(const Request& request, Response& response)
    {
        try {
            if (!boolean_parameter(request, "confirm", false)) {
                failure(response, 400, "需要确认清除历史记录");
                return;
            }
            const auto scope = request.has_param("scope") ? request.get_param_value("scope") : "all";
            if (scope != "all" && scope != "mvs") throw ValidationError("scope");
            const std::lock_guard guard(mutex_);
            if (status_ == "running" && scope != scope_) {
                failure(response, 409, "正在清除另一范围的检测记录");
                return;
            }
            if (status_ != "running") {
                if (worker_.joinable()) worker_.join();
                id_ = job_id();
                scope_ = scope;
                deleted_ = 0;
                worker_ = std::thread([this, scope] { run(scope); });
                status_ = "running";
            }
            reply(response, snapshot(), 202);
        } catch (const ValidationError& error) {
            failure(response, 422, error.what());
        } catch (const std::exception& error) {
            std::cerr << "Cannot start result cleanup: " << error.what() << '\n';
            failure(response, 500, "无法启动检测记录清理");
        }
    }

    void status(const Request& request, Response& response)
    {
        const std::lock_guard guard(mutex_);
        if (request.matches[1].str() != id_) {
            failure(response, 404, "清理任务已失效，请刷新检测历史");
            return;
        }
        reply(response, snapshot());
    }

private:
    static std::string job_id()
    {
        unsigned char bytes[16];
        if (RAND_bytes(bytes, sizeof(bytes)) != 1) throw std::runtime_error("Cannot generate cleanup ID");
        constexpr char hex[] = "0123456789abcdef";
        std::string id;
        for (const auto byte : bytes) {
            id += hex[byte >> 4];
            id += hex[byte & 15];
        }
        return id;
    }

    Json snapshot() const
    {
        auto result = object();
        put(result.get(), "id", str(id_));
        put(result.get(), "scope", str(scope_));
        put(result.get(), "status", str(status_));
        put(result.get(), "deleted", integer(deleted_));
        return result;
    }

    void delete_files(Database& db)
    {
        static const std::regex run(R"([0-9a-f]{32})");
        static const std::regex image(R"([0-9]+(?:(?:-[0-9]+)?(?:-original)?\.jpg|-full-frame\.jpg|-(?:ng|ok)-original\.(?:png|jpg)))");
        const auto runs = fs::weakly_canonical(data_ / "runs");
        Id after = 0;
        for (;;) {
            std::vector<std::pair<std::string, std::string>> entries;
            db.select("SELECT rowid, run_id, name FROM evidence_cleanup WHERE rowid > ? ORDER BY rowid LIMIT 250",
                      [&](sqlite3_stmt* row) {
                after = sqlite3_column_int64(row, 0);
                entries.emplace_back(column(row, 1), column(row, 2));
            }, {std::to_string(after)});
            if (entries.empty()) break;
            std::vector<std::pair<std::string, std::string>> finished;
            for (const auto& [id, name] : entries) {
                if (std::regex_match(id, run) && std::regex_match(name, image)) {
                    const auto directory = runs / id;
                    std::error_code error;
                    // Captured run directories are regular directories. Avoid following a moved directory.
                    if (!fs::is_symlink(directory, error)) {
                        error.clear();
                        fs::remove(directory / name, error);
                        if (error) continue;
                    }
                }
                finished.emplace_back(id, name);
            }
            db.execute("BEGIN IMMEDIATE");
            for (const auto& [id, name] : finished) {
                db.execute("DELETE FROM evidence_cleanup WHERE run_id=? AND name=?", {id, name});
            }
            db.execute("COMMIT");
        }
    }

    void run(const std::string& scope)
    {
        std::string status = "completed";
        try {
            Database db(data_ / "inspection.sqlite3", Mode::write);
            const auto through = select_integer(db, "SELECT COALESCE(MAX(id), 0) FROM inspections");
            Id after = 0;
            while (after < through) {
                db.execute("BEGIN IMMEDIATE");
                const Id end = select_integer(db,
                    "SELECT COALESCE(MAX(id), 0) FROM "
                    "(SELECT id FROM inspections WHERE id > ? AND id <= ? ORDER BY id LIMIT 250)",
                    {std::to_string(after), std::to_string(through)});
                if (!end) {
                    db.execute("COMMIT");
                    break;
                }
                const std::vector<std::string> bounds{std::to_string(after), std::to_string(end)};
                std::string condition = "inspections.id > ? AND inspections.id <= ?";
                if (scope == "mvs") condition += " AND json_extract(result, '$.mvs_batch') IS NOT NULL";
                for (const auto* field : {"evidence", "full_frame_image", "ok_original_image", "ng_original_image"}) {
                    const std::string filename = "json_extract(result, '$." + std::string(field) + "')";
                    db.execute("INSERT OR IGNORE INTO evidence_cleanup SELECT run_id," + filename +
                               " FROM inspections WHERE " + condition + " AND " + filename + " <> ''", bounds);
                }
                for (const auto* field : {"image", "original_image"}) {
                    const std::string filename = "json_extract(defect.value, '$." + std::string(field) + "')";
                    db.execute("INSERT OR IGNORE INTO evidence_cleanup SELECT run_id," + filename +
                               " FROM inspections, json_each(result, '$.defects') AS defect WHERE " +
                               condition + " AND " + filename + " <> ''", bounds);
                }
                db.execute("DELETE FROM inspections WHERE " + condition, bounds);
                const auto deleted = db.changes();
                db.execute("COMMIT");
                {
                    const std::lock_guard guard(mutex_);
                    deleted_ += deleted;
                }
                after = end;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            delete_files(db);
        } catch (const std::exception& error) {
            std::cerr << "Cannot clear result history: " << error.what() << '\n';
            status = "failed";
        }
        const std::lock_guard guard(mutex_);
        status_ = std::move(status);
    }

    fs::path data_;
    std::mutex mutex_;
    std::thread worker_;
    std::string id_, scope_, status_;
    Id deleted_ = 0;
};

} // namespace

bool is_native_result_read(const std::string& path)
{
    static const std::regex result_images(std::string(frame_route) + "|" + evidence_route + "|" + cleanup_route);
    return path == "/api/results" || path == "/api/results/page" || path == "/api/results/analysis" || path == "/api/stats" ||
           (path.rfind("/api/results/", 0) == 0 && std::regex_match(path, result_images));
}

void register_result_routes(Server& server, const fs::path& data)
{
    const auto database = data / "inspection.sqlite3";
    server.Get("/api/results/analysis", [database](const Request& request, Response& response) {
        response.set_header("Cache-Control", "no-store");
        json_route(response, [&] {
            Database db(database);
            return inspection_analysis(db, request);
        });
    });
    const auto cleanup = std::make_shared<ResultCleanup>(data);
    server.Delete("/api/results", [cleanup](const Request& request, Response& response) {
        cleanup->start(request, response);
    });
    server.Get(cleanup_route, [cleanup](const Request& request, Response& response) {
        cleanup->status(request, response);
    });
    server.Get(frame_route, [data](const Request& request, Response& response) {
        image_route(response, [&] { frame_image(data, request, response); });
    });
    server.Get(evidence_route, [data](const Request& request, Response& response) {
        image_route(response, [&] { defect_image(data, request, response); });
    });
    server.Get("/api/results", [database](const Request& request, Response& response) {
        json_route(response, [&] {
            auto query = filter(request);
            if (boolean_parameter(request, "latest_per_camera", false)) {
                query.add(R"(id IN (
                    SELECT (SELECT i.id FROM inspections i WHERE i.camera_id = c.id
                            AND json_extract(i.result, ?) IS NOT NULL ORDER BY i.id DESC LIMIT 1)
                    FROM cameras c
                ))", "$.mvs_batch");
            }
            const Id before = parameter(request, "before", 0, 0);
            if (before) query.add("id < ?", std::to_string(before));
            Database db(database);
            return select_results(db, query, parameter(request, "limit", 30, 1, 100), 0);
        });
    });
    server.Get("/api/results/page", [database](const Request& request, Response& response) {
        json_route(response, [&] {
            Database db(database);
            return result_page(db, request);
        });
    });
    server.Get("/api/stats", [database](const Request& request, Response& response) {
        static std::mutex slot;
        const std::unique_lock guard(slot, std::try_to_lock);
        if (!guard) {
            failure(response, 503, "检测统计查询繁忙");
            return;
        }
        json_route(response, [&] {
            Database db(database);
            return inspection_stats(db, request.get_param_value("camera_id"));
        });
    });
}
