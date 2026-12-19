#include "collector.h"
#include "collector_json.h"
#include "operation_log.h"
#include "plc_transport.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <strings.h>
#include <deque>
#include <fstream>
#include <future>
#include <iostream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>

#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <opencv2/imgcodecs.hpp>

namespace {
using Clock = std::chrono::steady_clock;
using namespace collector_json;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

long long now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}
std::string identifier() {
    static constexpr char hex[] = "0123456789abcdef";
    thread_local std::mt19937_64 generator(std::random_device{}());
    std::string result(32, '0');
    for (size_t i = 0; i < 2; ++i) {
        auto value = generator();
        for (size_t n = 0; n < 16; ++n, value >>= 4) result[i * 16 + n] = hex[value & 15u];
    }
    return result;
}
std::string hex_encode(const std::string& bytes) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string output;
    output.reserve(2 * bytes.size());
    for (unsigned char c : bytes) {
        output += hex[c >> 4];
        output += hex[c & 15];
    }
    return output;
}
std::vector<std::string> arguments(const cJSON* args) {
    if (!cJSON_IsArray(args) || cJSON_GetArraySize(args) > 50) throw std::runtime_error("Invalid engine arguments");
    std::vector<std::string> result{"inspection_engine"};
    for (int i = 0; i < cJSON_GetArraySize(args); ++i) {
        const auto* value = cJSON_GetStringValue(cJSON_GetArrayItem(args, i));
        if (!value) throw std::runtime_error("Engine arguments must be strings");
        result.emplace_back(value);
    }
    if (result.size() < 2) throw std::runtime_error("Missing engine command");
    return result;
}
struct RpcError : std::runtime_error {
    RpcError(int http_status, const std::string& message) : std::runtime_error(message), status(http_status) {}
    int status;
};

PipelineLimits job_pipeline_limits(const cJSON* spec) {
    PipelineLimits limits;
    const auto* config = get(spec, "pipeline_limits");
    if (!config) return limits;
    if (!cJSON_IsObject(config)) throw RpcError(422, "相机队列容量配置无效");
    auto read = [config](const char* key, size_t fallback) {
        const auto* field = get(config, key);
        if (!field) return fallback;
        const auto value = number(field);
        if (!(value >= 1 && value <= 64) || value != static_cast<size_t>(value))
            throw RpcError(422, "相机队列容量必须是 1 到 64 的整数");
        return static_cast<size_t>(value);
    };
    return {read("capture_queue", limits.capture_queue), read("frame_pool", limits.frame_pool),
            read("writer_queue", limits.writer_queue)};
}

struct DatabaseError : std::runtime_error {
    DatabaseError(int result, const char* message) : std::runtime_error(message), code(result & 0xff) {}
    int code;
    bool locked() const { return code == SQLITE_BUSY || code == SQLITE_LOCKED; }
};

class Database {
public:
    explicit Database(const fs::path& path) {
        sqlite3* raw = nullptr;
        const int code = sqlite3_open(path.c_str(), &raw);
        db_.reset(raw);
        check(code, SQLITE_OK);
        check(sqlite3_busy_timeout(db_.get(), 5000), SQLITE_OK);
        execute("PRAGMA journal_mode=WAL");
    }
    void check(int code, int expected) const {
        if (code != expected) throw DatabaseError(code, db_ ? sqlite3_errmsg(db_.get()) : "Cannot open SQLite");
    }
    void execute(const char* query) { check(sqlite3_exec(db_.get(), query, nullptr, nullptr, nullptr), SQLITE_OK); }
    auto prepare(const char* query) {
        sqlite3_stmt* raw = nullptr;
        check(sqlite3_prepare_v2(db_.get(), query, -1, &raw, nullptr), SQLITE_OK);
        return std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>(raw, sqlite3_finalize);
    }
    void bind(sqlite3_stmt* statement, int index, const std::string& value) {
        check(sqlite3_bind_text(statement, index, value.c_str(), -1, SQLITE_TRANSIENT), SQLITE_OK);
    }
private:
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db_{nullptr, sqlite3_close};
};

struct Record {
    std::string camera, name, recipe, run, verdict, result;
    long long revision = 0;
    std::function<void(long long)> completed;
    std::string batch;
    long long captured = 0;
    double speed = 0, offset = 0;
};

class Writer {
public:
    explicit Writer(const fs::path& path) : db_(path) {
        db_.prepare("SELECT last_id FROM result_sequence WHERE id=1");
        db_.prepare("SELECT recipe, result FROM inspections LIMIT 0");
        thread_ = std::thread([this] { write(); });
    }
    ~Writer() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        thread_.join();
    }
    void enqueue(Record record) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] { return stopping_ || pending_.size() < 1024; });
        if (stopping_) throw std::runtime_error("SQLite writer is stopping");
        pending_.push_back(std::move(record));
        changed_.notify_all();
    }
    bool waiting_for_lock() const { return waiting_for_lock_.load(); }
private:
    long long save(const std::vector<Record>& batch) {
        db_.execute("BEGIN IMMEDIATE");
        try {
            auto reserve = db_.prepare("UPDATE result_sequence SET last_id=last_id+? WHERE id=1 RETURNING last_id");
            db_.check(sqlite3_bind_int64(reserve.get(), 1, batch.size()), SQLITE_OK);
            db_.check(sqlite3_step(reserve.get()), SQLITE_ROW);
            const auto first = sqlite3_column_int64(reserve.get(), 0) - static_cast<long long>(batch.size()) + 1;
            db_.check(sqlite3_step(reserve.get()), SQLITE_DONE);
            auto insert = db_.prepare("INSERT INTO inspections(id,camera_id,camera_name,created_at,verdict,run_id,revision,recipe,result)"
                                      " VALUES(?,?,?,strftime('%Y-%m-%dT%H:%M:%f+00:00','now'),?,?,?,?,?)");
            auto roll = db_.prepare("SELECT epoch, roll FROM production_rolls WHERE batch=? AND epoch<=?"
                                    " ORDER BY epoch DESC LIMIT 1");
            auto* statement = insert.get();
            long long id = first;
            for (const auto& row : batch) {
                db_.check(sqlite3_bind_int64(statement, 1, id++), SQLITE_OK);
                if (row.camera.empty()) db_.check(sqlite3_bind_null(statement, 2), SQLITE_OK);
                else db_.bind(statement, 2, row.camera);
                db_.bind(statement, 3, row.name);
                db_.bind(statement, 4, row.verdict);
                db_.bind(statement, 5, row.run);
                if (row.revision) db_.check(sqlite3_bind_int64(statement, 6, row.revision), SQLITE_OK);
                else db_.check(sqlite3_bind_null(statement, 6), SQLITE_OK);
                db_.bind(statement, 7, row.recipe);
                if (row.batch.empty()) db_.bind(statement, 8, row.result);
                else db_.bind(statement, 8, roll_result(roll.get(), row));
                db_.check(sqlite3_step(statement), SQLITE_DONE);
                db_.check(sqlite3_reset(statement), SQLITE_OK);
            }
            db_.execute("COMMIT");
            return first;
        } catch (...) {
            try { db_.execute("ROLLBACK"); }
            catch (const std::exception& error) { std::cerr << "Collector SQLite rollback: " << error.what() << '\n'; }
            throw;
        }
    }
    std::string roll_result(sqlite3_stmt* query, const Record& row) {
        db_.bind(query, 1, row.batch);
        db_.check(sqlite3_bind_int64(query, 2, row.captured), SQLITE_OK);
        const auto status = sqlite3_step(query);
        if (status == SQLITE_DONE) {
            db_.check(sqlite3_reset(query), SQLITE_OK);
            return row.result;
        }
        db_.check(status, SQLITE_ROW);
        const auto epoch = sqlite3_column_int64(query, 0);
        const auto* roll_id = sqlite3_column_text(query, 1);
        auto result = parse(row.result);
        put(result.get(), "mvs_batch", str(reinterpret_cast<const char*>(roll_id)));
        db_.check(sqlite3_reset(query), SQLITE_OK);
        const auto scope = text(get(result.get(), "position_scope"));
        if (scope == "host_estimate" || scope == "continuous_session") {
            const double y = (row.captured - epoch) * row.speed / 1000 - row.offset;
            put(result.get(), "roll_y_mm", num(y));
            put(result.get(), "position_scope", str("host_estimate"));
            auto* defects = get(result.get(), "defects");
            for (int i = 0; i < cJSON_GetArraySize(defects); ++i) {
                auto* defect = cJSON_GetArrayItem(defects, i);
                if (get(defect, "longitudinal_mm"))
                    put(defect, "longitudinal_mm", num(y + number(cJSON_GetArrayItem(get(defect, "center_mm"), 1))));
            }
        }
        return dump(result.get());
    }
    void write() {
        while (true) {
            std::vector<Record> batch;
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
                if (pending_.empty()) break;
                changed_.wait_for(lock, 20ms, [this] { return stopping_ || pending_.size() >= 32; });
                while (!pending_.empty() && batch.size() < 64) {
                    batch.push_back(std::move(pending_.front()));
                    pending_.pop_front();
                }
                changed_.notify_all();
            }
            long long first = 0;
            int failures = 0;
            while (true) {
                try {
                    first = save(batch);
                    if (waiting_for_lock_.exchange(false))
                        std::cerr << "Collector SQLite lock released; queued results are being saved\n";
                    break;
                } catch (const DatabaseError& error) {
                    if (error.locked()) {
                        if (!waiting_for_lock_.exchange(true))
                            std::cerr << "Collector SQLite database is locked; retaining " << batch.size()
                                      << " results and retrying\n";
                    } else {
                        waiting_for_lock_ = false;
                        std::cerr << "Collector SQLite commit (" << batch.size() << " results): " << error.what() << '\n';
                        if (++failures >= 3) break;
                    }
                } catch (const std::exception& error) {
                    waiting_for_lock_ = false;
                    std::cerr << "Collector SQLite commit (" << batch.size() << " results): " << error.what() << '\n';
                    if (++failures >= 3) break;
                }
                std::this_thread::sleep_for(250ms);
            }
            for (size_t i = 0; i < batch.size(); ++i) batch[i].completed(first ? first + static_cast<long long>(i) : 0);
        }
    }
    Database db_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Record> pending_;
    bool stopping_ = false;
    std::atomic_bool waiting_for_lock_{false};
    std::thread thread_;
};

struct Job {
    explicit Job(const cJSON* spec)
        : specification(copy(spec)), id(text(get(spec, "id"))), name(text(get(spec, "name"))),
          revision(number(get(spec, "revision"))), recipe(dump(get(spec, "recipe"))),
          args(arguments(get(spec, "args"))), path_index(number(get(spec, "path_index"))),
          cuda(number(get(spec, "cuda"), -1)), trigger(cJSON_IsTrue(get(spec, "trigger"))),
          limits(job_pipeline_limits(spec)) {}
    Json specification;
    std::string id, name, state = "connecting", error, run;
    long long revision;
    std::string recipe;
    std::vector<std::string> args;
    size_t path_index;
    int cuda;
    bool trigger, blocked = false, resumed = false;
    PipelineLimits limits;
    std::atomic_bool cancelled{false}, active{true};
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::string> commands;
    DefectInjection injection;
    std::deque<char> pending_injections;
    bool supports_injection = false;
    unsigned long injection_skipped = 0;
    Json metrics = object(), threads = own(cJSON_CreateNull()), latest_ng = own(cJSON_CreateNull());
    Json requested_threads = own(cJSON_CreateNull());
    std::map<std::string, double> loss_counts;
    long long frame = 0, saved = 0, db_errors = 0, pending = 0;
    long long connecting_since = now_ms();
    long long next_alarm = 0;
    Json warmup = own(cJSON_CreateNull());
    Json line_rate_sdk = own(cJSON_CreateNull());
    int width = 0, height = 0;
    double actual_fps = -1, actual_detect = -1, actual_output = -1;
    double average_fps = -1, average_detect = -1, average_output = -1;
    std::string backend;
    std::string reference_capture_directory;
    int reference_capture_limit = 0, reference_capture_saved = 0;
    std::thread thread;
};

class Collector {
public:
    Collector(const fs::path& data, const EngineDispatch& dispatch, fs::path desired = {})
        : data_(data), dispatch_(dispatch), writer_(data / "inspection.sqlite3"), plc_output_(data),
          desired_(std::move(desired)) {
        if (auto* value = std::getenv("INSPECTION_COLLECTOR_GROUP")) group_ = std::stoi(value);
        log_operation(data_, "system", "info", "collector", "采集组 " + std::to_string(group_) + " 进程启动");
    }
    void restore() {
        if (desired_.empty() || !fs::exists(desired_)) return;
        std::ifstream file(desired_);
        std::ostringstream content;
        content << file.rdbuf();
        auto saved = parse(content.str());
        if (!cJSON_IsArray(saved.get())) throw std::runtime_error("Invalid collector recovery file");
        for (int i = 0; i < cJSON_GetArraySize(saved.get()); ++i) {
            const auto* spec = cJSON_GetArrayItem(saved.get(), i);
            auto id = text(get(spec, "id"));
            desired_jobs_.emplace(std::move(id), copy(spec));
        }
        for (const auto& entry : desired_jobs_) start(entry.second.get(), true);
    }
    ~Collector() {
        for (const auto& entry : jobs_) cancel(*entry.second);
        for (const auto& entry : jobs_) if (entry.second->thread.joinable()) entry.second->thread.join();
        plc_output_.flush();
        log_operation(data_, "system", "info", "collector", "采集组 " + std::to_string(group_) + " 进程退出");
    }

    Json request(const cJSON* command) {
        const auto action = text(get(command, "action"));
        if (action == "health") return parse("{\"status\":\"ok\"}");
        if (action == "command") return execute(command);
        std::lock_guard lock(mutex_);
        if (action == "status") return status();
        const auto id = text(get(command, "id"));
        if (action == "start") return start(get(command, "job"));
        auto found = jobs_.find(id);
        if (action == "ack_access" && found != jobs_.end() && !found->second->active.load()) {
            std::lock_guard guard(found->second->mutex);
            found->second->blocked = false;
            found->second->error.clear();
            return object();
        }
        if (found == jobs_.end() || !found->second->active.load()) {
            if (action == "stop") {
                forget(id);
                return object();
            }
            throw RpcError(409, "采集已停止");
        }
        auto& job = *found->second;
        if (action == "stop") {
            forget(id);
            cancel(job);
        } else if (action == "defect_injection") {
            std::lock_guard guard(job.mutex);
            if (job.cancelled || job.state != "capturing" || !job.supports_injection)
                throw RpcError(409, "请先启动支持缺陷注入的 MVS 虚拟面阵相机");
            if (text(get(command, "session")) != job.run)
                throw RpcError(409, "采集会话已变化，请重新打开缺陷注入");
            const auto mode = text(get(command, "mode"));
            const auto kind = text(get(command, "kind"));
            const auto rate = number(get(command, "rate"), -1);
            if ((mode != "off" && mode != "automatic" && mode != "manual") || !(rate >= 0 && rate <= 100))
                throw RpcError(422, "注入模式或缺陷率无效");
            const auto selected = mode == "manual" ? InjectionMode::manual :
                mode == "automatic" ? InjectionMode::automatic : InjectionMode::off;
            DefectInjection settings{selected, rate, 0, std::nullopt};
            settings.use_detection_limits = selected != InjectionMode::off &&
                cJSON_IsTrue(get(command, "use_detection_limits"));
            if (const auto* rates = get(command, "rates"); rates) {
                if (!cJSON_IsArray(rates) || cJSON_GetArraySize(rates) != 4)
                    throw RpcError(422, "需要提供四种缺陷的注入率");
                settings.rates.emplace();
                for (int i = 0; i < 4; ++i) {
                    const double value = number(cJSON_GetArrayItem(rates, i), -1);
                    if (!(value >= 0 && value <= 100)) throw RpcError(422, "缺陷率必须在 0–100% 之间");
                    (*settings.rates)[i] = value;
                }
            }
            std::string queued;
            const auto* recipe = get(job.specification.get(), "recipe");
            const auto queue_kind = [&](const std::string& name) {
                for (const auto& [key, code] : {std::pair{"black_spot", 'b'}, {"hair", 'h'},
                                               {"damage", 'd'}, {"color_stain", 's'}}) {
                    if (name == key && selected == InjectionMode::manual && cJSON_IsTrue(get(recipe, key))) {
                        if (queued.find(code) == std::string::npos) queued += code;
                        return;
                    }
                }
                throw RpcError(422, "请选择此相机已启用的缺陷类型");
            };
            if (!kind.empty()) queue_kind(kind);
            const auto* kinds = get(command, "kinds");
            for (int i = 0; i < cJSON_GetArraySize(kinds); ++i)
                queue_kind(text(cJSON_GetArrayItem(kinds, i)));
            if (selected == job.injection.mode && job.pending_injections.size() + queued.size() > 32)
                throw RpcError(429, "缺陷注入队列已满");
            if (selected != job.injection.mode) job.pending_injections.clear();
            if (selected != job.injection.mode || settings.use_detection_limits != job.injection.use_detection_limits)
                job.injection_skipped = 0;
            job.injection = settings;
            job.pending_injections.insert(job.pending_injections.end(), queued.begin(), queued.end());
        } else if (action == "reference_capture") {
            std::lock_guard guard(job.mutex);
            if (job.cancelled || job.state != "capturing") throw RpcError(409, "相机当前没有在采集");
            const auto count = number(get(command, "count"));
            const auto directory = text(get(command, "directory"));
            if (count < 1 || count > 500 || count != int(count) || directory.empty())
                throw RpcError(422, "样图数量或目录无效");
            job.reference_capture_directory = directory;
            job.reference_capture_limit = int(count);
            job.reference_capture_saved = 0;
        } else if (action == "trigger" || action == "threads") {
            std::lock_guard guard(job.mutex);
            if (job.cancelled) throw RpcError(409, "采集正在停止");
            if (action == "trigger") {
                if (job.state != "waiting_trigger") throw RpcError(409, "请等待线阵仿真相机进入待触发状态");
                job.commands.emplace_back("trigger");
                job.state = "assembling";
            } else {
                if (job.args[1] != "virtual-area") throw RpcError(409, "当前采集不支持调整仿真线程");
                const auto* counts = get(command, "counts");
                if (cJSON_GetArraySize(counts) != 3) throw RpcError(422, "线程数无效");
                std::string value = "threads";
                for (int i = 0; i < 3; ++i) {
                    const double count = number(cJSON_GetArrayItem(counts, i));
                    if (!(count >= 1 && count <= (i == 2 ? max_writer_threads : 4)) || count != int(count))
                        throw RpcError(422, "采集和检测线程数须为 1–4，写盘线程数须为 1–10");
                    value += " " + std::to_string(int(count));
                }
                if (job.commands.size() >= 32) throw RpcError(429, "仿真控制队列已满");
                job.commands.push_back(value);
                job.requested_threads = copy(counts);
            }
            job.changed.notify_all();
        } else {
            throw RpcError(404, "Unknown collector action");
        }
        return snapshot(job);
    }

private:
    void save_desired() {
        if (desired_.empty()) return;
        auto jobs = array();
        for (const auto& entry : desired_jobs_) push(jobs.get(), copy(entry.second.get()));
        auto temporary = desired_;
        temporary += ".tmp";
        {
            std::ofstream file(temporary, std::ios::trunc);
            file << dump(jobs.get());
            file.close();
            if (!file) throw std::runtime_error("Cannot save collector recovery state");
        }
        fs::rename(temporary, desired_);
    }
    void forget(const std::string& id) {
        auto old = desired_jobs_.extract(id);
        if (old.empty()) return;
        try { save_desired(); }
        catch (...) { desired_jobs_.insert(std::move(old)); throw; }
    }
    Json snapshot(Job& job) {
        std::lock_guard lock(job.mutex);
        auto result = copy(job.specification.get());
        cJSON_DeleteItemFromObjectCaseSensitive(result.get(), "args");
        if (cJSON_IsArray(job.requested_threads.get())) put(result.get(), "requested_threads", copy(job.requested_threads.get()));
        auto state = object();
        const bool active = job.active.load();
        const bool starting_too_long = active && job.state == "connecting" && now_ms() - job.connecting_since >= 20000;
        put(state.get(), "state", str(!active ? "stopped" : job.cancelled ? "stopping" : job.state));
        const bool waiting_for_database = job.pending > 0 && writer_.waiting_for_lock();
        put(state.get(), "error", str(starting_too_long ? "启动超时：SDK 尚未完成打开设备或开始采集" :
            waiting_for_database ? "SQLite 正在等待写锁，待写结果已排队" : job.error));
        put(state.get(), "access_blocked", boolean(job.blocked));
        put(state.get(), "frame", job.frame ? num(job.frame) : copy(nullptr));
        put(state.get(), "detection_backend", job.backend.empty() ? copy(nullptr) : str(job.backend));
        auto dimensions = array();
        push(dimensions.get(), num(job.width));
        push(dimensions.get(), num(job.height));
        put(state.get(), "frame_size", job.width ? std::move(dimensions) : copy(nullptr));
        put(state.get(), "metrics", copy(job.metrics.get()));
        put(state.get(), "threads", copy(job.threads.get()));
        put(state.get(), "latest_ng", copy(job.latest_ng.get()));
        put(state.get(), "db_saved", num(job.saved));
        put(state.get(), "db_errors", num(job.db_errors));
        put(state.get(), "db_pending", num(job.pending));
        put(state.get(), "warmup", copy(job.warmup.get()));
        put(state.get(), "line_rate_sdk", copy(job.line_rate_sdk.get()));
        put(state.get(), "reference_capture_limit", num(job.reference_capture_limit));
        put(state.get(), "reference_capture_saved", num(job.reference_capture_saved));
        if (job.supports_injection) {
            auto injection = object();
            put(injection.get(), "mode", str(job.injection.mode == InjectionMode::manual ? "manual" :
                job.injection.mode == InjectionMode::automatic ? "automatic" : "off"));
            put(injection.get(), "rate", num(job.injection.rate));
            put(injection.get(), "use_detection_limits", boolean(job.injection.use_detection_limits));
            put(injection.get(), "skipped", num(job.injection_skipped));
            if (job.injection.rates) {
                auto rates = array();
                for (double rate : *job.injection.rates) push(rates.get(), num(rate));
                put(injection.get(), "rates", std::move(rates));
            }
            put(state.get(), "defect_injection", std::move(injection));
        }
        put(state.get(), "db_waiting_for_lock", boolean(waiting_for_database));
        put(state.get(), "actual_fps", job.actual_fps < 0 ? copy(nullptr) : num(job.actual_fps));
        put(state.get(), "actual_detect_fps", job.actual_detect < 0 ? copy(nullptr) : num(job.actual_detect));
        put(state.get(), "actual_output_fps", job.actual_output < 0 ? copy(nullptr) : num(job.actual_output));
        put(state.get(), "average_fps", job.average_fps < 0 ? copy(nullptr) : num(job.average_fps));
        put(state.get(), "average_detect_fps", job.average_detect < 0 ? copy(nullptr) : num(job.average_detect));
        put(state.get(), "average_output_fps", job.average_output < 0 ? copy(nullptr) : num(job.average_output));
        put(state.get(), "batch_number", copy(get(job.specification.get(), "batch_number")));
        put(result.get(), "public", std::move(state));
        put(result.get(), "active", boolean(active));
        put(result.get(), "stopping", boolean(job.cancelled && active));
        put(result.get(), "pid", num(getpid()));
        put(result.get(), "session", str(job.run));
        return result;
    }
    Json status() {
        auto result = object();
        put(result.get(), "pid", num(getpid()));
        put(result.get(), "job_detection_options", boolean(true));
        put(result.get(), "job_pipeline_limits", boolean(true));
        put(result.get(), "job_warmup_options", boolean(true));
        put(result.get(), "job_save_ok_original", boolean(true));
        put(result.get(), "plc", plc_output_.status());
        auto jobs = array();
        for (auto& entry : jobs_) push(jobs.get(), snapshot(*entry.second));
        put(result.get(), "jobs", std::move(jobs));
        return result;
    }
    static void cancel(Job& job) {
        job.cancelled = true;
        job.changed.notify_all();
    }
    Json start(const cJSON* specification, bool resumed = false) {
        if (!cJSON_IsObject(specification) || !cJSON_IsObject(get(specification, "recipe")))
            throw RpcError(422, "缺少采集配置");
        auto job = std::make_shared<Job>(specification);
        if (job->id.empty() || job->name.empty() || job->path_index + 1 >= job->args.size() ||
            (job->args[1] != "capture" && job->args[1] != "virtual-line" && job->args[1] != "virtual-area"))
            throw RpcError(422, "采集配置无效");
        auto existing = jobs_.find(job->id);
        if (existing != jobs_.end()) {
            if (existing->second->active) {
                if (existing->second->cancelled) throw RpcError(409, "采集正在停止");
                return snapshot(*existing->second);
            }
            if (existing->second->thread.joinable()) existing->second->thread.join();
        }
        if (job->args[1] == "virtual-area") {
            const auto* demo = get(specification, "demo");
            const auto roll = text(get(demo, "roll"));
            for (const auto& entry : jobs_) {
                if (entry.second->active && entry.second->args[1] == "virtual-area" &&
                    text(get(get(entry.second->specification.get(), "demo"), "roll")) != roll)
                    throw RpcError(409, "请先停止当前仿真");
            }
            for (auto it = jobs_.begin(); it != jobs_.end();) {
                if (!it->second->active && it->second->args[1] == "virtual-area" &&
                    text(get(get(it->second->specification.get(), "demo"), "roll")) != roll) {
                    if (it->second->thread.joinable()) it->second->thread.join();
                    it = jobs_.erase(it);
                } else ++it;
            }
        }
        job->resumed = resumed;
        const bool persist = !resumed && !desired_.empty() && job->args[1] != "virtual-area";
        jobs_[job->id] = job;
        try {
            if (persist) {
                desired_jobs_.insert_or_assign(job->id, copy(specification));
                save_desired();
            }
            job->thread = std::thread([this, job] { supervise(job); });
        } catch (...) {
            jobs_.erase(job->id);
            if (persist) forget(job->id);
            throw;
        }
        log_operation(data_, "detection", "info", "collector",
                      "采集组 " + std::to_string(group_) + " · " + job->name + (resumed ? " 恢复检测" : " 启动检测"));
        return snapshot(*job);
    }
    void tag(Job& job, cJSON* result) {
        // The job keeps the starting camera and recipe configuration.
        const auto* demo = get(job.specification.get(), "demo");
        if (cJSON_IsObject(demo)) {
            put(result, "roll_id", copy(get(demo, "roll")));
            put(result, "workcell", copy(get(get(demo, "settings"), "workcell")));
            put(result, "camera_number", copy(get(get(demo, "camera"), "number")));
        }
        if (group_) put(result, "collector_group", num(group_));
        if (const auto* layout = get(job.specification.get(), "layout_id"))
            put(result, "layout_id", copy(layout));
        if (const auto* settings = get(job.specification.get(), "collection_settings"))
            put(result, "collection_settings", copy(settings));
        if (const auto* limits = get(job.specification.get(), "pipeline_limits"))
            put(result, "pipeline_limits", copy(limits));
    }
    void record(const std::shared_ptr<Job>& job, const std::string& run, Json result) {
        tag(*job, result.get());
        if (const auto* number = get(job->specification.get(), "batch_number"))
            put(result.get(), "batch_number", copy(number));
        const auto* batch = get(job->specification.get(), "batch");
        const auto batch_id = text(get(batch, "id"));
        const auto captured = static_cast<long long>(number(get(result.get(), "captured_at_ms"), now_ms()));
        if (!batch_id.empty()) {
            put(result.get(), "mvs_batch", str(batch_id));
            put(result.get(), "camera_number", copy(get(job->specification.get(), "camera_number")));
        }
        const auto verdict = text(get(result.get(), "verdict"));
        bool report_alarm = false;
        if (verdict == "INCOMPLETE") {
            std::lock_guard lock(job->mutex);
            const auto now = now_ms();
            if (now >= job->next_alarm) {
                job->next_alarm = now + 5000;
                report_alarm = true;
            }
        }
        if (report_alarm) {
            auto detail = text(get(result.get(), "reason"));
            if (detail == "pipeline_loss") detail = "采集或检测流水线丢帧";
            if (detail == "detection_failed") detail = "图像检测失败";
            if (detail == "gpu_fallback_skipped") detail = "GPU 回退，跳过当前帧";
            log_operation(data_, "alarm", "warning", "collector",
                          job->name + " · " + (detail.empty() ? "检测未完成" : detail));
        }
        if (!batch_id.empty() && (verdict == "OK" || verdict == "NG")) {
            plc_output_.send(verdict == "OK" ? 1 : 0);
        }
        const auto frame = static_cast<long long>(number(get(result.get(), "frame")));
        std::string evidence;
        const auto* defects = get(result.get(), "defects");
        int defect_index = 0;
        if (verdict == "NG") {
            for (; defect_index < cJSON_GetArraySize(defects); ++defect_index) {
                if (!text(get(cJSON_GetArrayItem(defects, defect_index), "image")).empty()) {
                    evidence = std::to_string(defect_index);
                    break;
                }
            }
        }
        const auto* crop = get(cJSON_GetArrayItem(defects, defect_index), "crop_mm");
        const double crop_width = number(cJSON_GetArrayItem(crop, 0));
        const double crop_height = number(cJSON_GetArrayItem(crop, 1));
        Record row{job->id, job->name, job->recipe, run, verdict, dump(result.get()), job->revision,
                   [job, frame, evidence, crop_width, crop_height](long long id) {
                       std::lock_guard lock(job->mutex);
                       --job->pending;
                       if (id) {
                           ++job->saved;
                           if (!evidence.empty() && frame >= number(get(job->latest_ng.get(), "frame"))) {
                               auto ng = object();
                               put(ng.get(), "id", num(id));
                               put(ng.get(), "frame", num(frame));
                               put(ng.get(), "image", str("/api/results/" + std::to_string(id) + "/image/" + evidence));
                               if (crop_width > 0 && crop_height > 0) {
                                   auto dimensions = array();
                                   push(dimensions.get(), num(crop_width));
                                   push(dimensions.get(), num(crop_height));
                                   put(ng.get(), "crop_mm", std::move(dimensions));
                               }
                               job->latest_ng = std::move(ng);
                           }
                       } else {
                           ++job->db_errors;
                           job->error = "SQLite 保存失败，请查看对应采集组日志";
                       }
                       job->changed.notify_all();
                   }, batch_id, captured,
                   number(get(job->specification.get(), "transport_speed_m_min"),
                          number(get(get(batch, "settings"), "speed_m_min"))) * 1000 / 60,
                   number(get(job->specification.get(), "offset_mm"))};
        {
            std::lock_guard lock(job->mutex);
            ++job->pending;
        }
        try { writer_.enqueue(std::move(row)); }
        catch (...) {
            std::lock_guard lock(job->mutex);
            --job->pending;
            ++job->db_errors;
            throw;
        }
    }
    void supervise(const std::shared_ptr<Job>& job) {
        while (!job->cancelled) {
            const auto run = identifier();
            {
                std::lock_guard lock(job->mutex);
                job->run = run;
                job->state = "connecting";
                job->pending_injections.clear();
                job->supports_injection = false;
                job->connecting_since = now_ms();
                job->warmup = own(cJSON_CreateNull());
                job->frame = 0;
                job->width = job->height = 0;
                job->metrics = object();
                job->actual_fps = job->actual_detect = job->actual_output = -1;
                job->average_fps = job->average_detect = job->average_output = -1;
                job->backend.clear();
            }
            try {
                auto args = job->args;
                const auto path = data_ / "runs" / run;
                fs::create_directory(path);
                if (job->resumed) {
                    job->resumed = false;
                    record(job, run, parse("{\"verdict\":\"INCOMPLETE\",\"reason\":\"collector_restarted\",\"defects\":[]}"));
                }
                args[job->path_index + 1] = path.string();
                Json previous = object();
                double previous_time = -1;
                Json run_start_metrics = object();
                double run_start_time = -1;
                EngineContext context;
                context.cuda = job->cuda;
                const auto camera_number = static_cast<int>(number(get(job->specification.get(), "camera_number")));
                if (camera_number > 0)
                    context.current_reference = data_ / "reference-samples" / std::to_string(camera_number) / "mean/current.png";
                if (const auto* settings = get(job->specification.get(), "collection_settings")) {
                    const auto threads = [settings](const char* name, int limit) -> std::optional<int> {
                        const double value = number(get(settings, name));
                        if (value >= 1 && value <= limit && value == int(value)) return int(value);
                        return std::nullopt;
                    };
                    context.detect_threads = threads("detect_threads", 4);
                    context.writer_threads = threads("writer_threads", max_writer_threads);
                }
                context.limits = job->limits;
                context.options = detection_options(job->specification.get());
                context.cancelled = &job->cancelled;
                context.take_injection = [job] {
                    std::lock_guard lock(job->mutex);
                    if (job->cancelled) return DefectInjection{};
                    auto injection = job->injection;
                    if (!job->pending_injections.empty()) {
                        injection.kind = job->pending_injections.front();
                        job->pending_injections.pop_front();
                    }
                    return injection;
                };
                context.save_reference_sample = [job](const cv::Mat& image, std::uint64_t frame_number) {
                    std::lock_guard lock(job->mutex);
                    if (job->reference_capture_saved >= job->reference_capture_limit ||
                        job->reference_capture_limit <= 0) return;
                    const auto index = job->reference_capture_saved + 1;
                    std::ostringstream filename;
                    filename << "frame-" << std::setw(4) << std::setfill('0') << index
                             << "-sdk-" << frame_number << ".png";
                    const auto path = fs::path(job->reference_capture_directory) / filename.str();
                    if (!cv::imwrite(path.string(), image, {cv::IMWRITE_PNG_COMPRESSION, 1}))
                        throw std::runtime_error("无法保存参考样图 " + path.string());
                    ++job->reference_capture_saved;
                };
                context.take_command = [job](std::string& command, bool blocking) {
                    std::unique_lock lock(job->mutex);
                    auto ready = [&] { return job->cancelled || !job->commands.empty(); };
                    if (blocking) job->changed.wait(lock, ready);
                    else job->changed.wait_for(lock, 50ms, ready);
                    if (job->cancelled) return false;
                    if (!job->commands.empty()) {
                        command = std::move(job->commands.front());
                        job->commands.pop_front();
                    }
                    return true;
                };
                context.emit = [&](const std::string& line) {
                    auto message = parse(line);
                    const auto event = text(get(message.get(), "event"));
                    if (event == "metrics") {
                        const auto* metrics = get(message.get(), "metrics");
                        const auto sample = number(get(metrics, "sample_time_ms"));
                        auto losses = object();
                        long long missing = 0;
                        {
                            std::lock_guard lock(job->mutex);
                            job->metrics = copy(metrics);
                            if (run_start_time < 0) {
                                run_start_time = sample;
                                run_start_metrics = copy(metrics);
                            } else if (sample > run_start_time) {
                                const double elapsed = sample - run_start_time;
                                auto average = [&](const char* key) {
                                    return std::max(0.0, number(get(metrics, key)) -
                                        number(get(run_start_metrics.get(), key))) * 1000 / elapsed;
                                };
                                job->average_fps = average("received");
                                job->average_detect = average("detected");
                                job->average_output = average("output");
                            }
                            if (previous_time < 0) {
                                previous_time = sample;
                                previous = copy(metrics);
                            } else if (sample - previous_time >= 500) {
                                if (previous_time >= 0) {
                                    auto rate = [&](const char* key) {
                                        return (number(get(metrics, key)) - number(get(previous.get(), key))) * 1000 /
                                               (sample - previous_time);
                                    };
                                    if (number(get(metrics, "received")) > number(get(previous.get(), "received")))
                                        job->actual_fps = rate("received");
                                    if (number(get(metrics, "detected")) > number(get(previous.get(), "detected")))
                                        job->actual_detect = rate("detected");
                                    if (number(get(metrics, "output")) > number(get(previous.get(), "output")))
                                        job->actual_output = rate("output");
                                }
                                previous_time = sample;
                                previous = copy(metrics);
                            }
                            for (const auto* key : {"frame_gaps", "incomplete", "convert_errors", "pool_drops",
                                                    "capture_drops", "writer_drops"}) {
                                const auto delta = number(get(metrics, key)) - job->loss_counts[key];
                                job->loss_counts[key] = number(get(metrics, key));
                                if (delta <= 0) continue;
                                missing += delta;
                                put(losses.get(), key, num(delta));
                            }
                        }
                        if (missing) {
                            auto result = parse("{\"verdict\":\"INCOMPLETE\",\"reason\":\"pipeline_loss\",\"defects\":[]}");
                            put(result.get(), "losses", std::move(losses));
                            put(result.get(), "missing_frames", num(missing));
                            record(job, run, std::move(result));
                        }
                    } else if (event == "ready" || event == "threads") {
                        std::lock_guard lock(job->mutex);
                        if (event == "threads") job->threads = copy(get(message.get(), "counts"));
                        else {
                            job->supports_injection = cJSON_IsTrue(get(message.get(), "defect_injection"));
                            if (const auto* frames = get(message.get(), "warmup_frames")) {
                                job->warmup = object();
                                put(job->warmup.get(), "frames", copy(frames));
                                put(job->warmup.get(), "elapsed_ms", copy(get(message.get(), "warmup_ms")));
                            }
                            job->line_rate_sdk = get(message.get(), "line_rate_sdk")
                                ? copy(get(message.get(), "line_rate_sdk")) : own(cJSON_CreateNull());
                            job->state = job->trigger ? "waiting_trigger" : "capturing";
                            job->error.clear();
                        }
                    } else if (event == "injection_skipped") {
                        std::lock_guard lock(job->mutex);
                        if (job->injection.use_detection_limits)
                            job->injection_skipped += number(get(message.get(), "count"));
                    } else if (event.empty()) {
                        {
                            std::lock_guard lock(job->mutex);
                            const auto frame = number(get(message.get(), "frame"));
                            if (frame >= job->frame) {
                                job->frame = frame;
                                job->backend = text(get(message.get(), "detection_backend"));
                            }
                            job->width = number(get(message.get(), "width"));
                            job->height = number(get(message.get(), "height"));
                            job->state = job->trigger ? "waiting_trigger" : "capturing";
                        }
                        record(job, run, std::move(message));
                    }
                };
                dispatch_(args, context);
                if (!job->cancelled) throw std::runtime_error("采集检测已退出，正在重试");
            } catch (const std::exception& error) {
                if (job->cancelled) break;
                std::cerr << "Camera " << job->id << ": " << error.what() << '\n';
                const std::string detail = error.what();
                bool blocked = detail.find("Open camera (MVS 0x80000203") != std::string::npos ||
                               detail.find("Open camera (MVS 0x80000204") != std::string::npos ||
                               detail.find("Open camera (MVS 0x80000047") != std::string::npos;
                {
                    std::lock_guard lock(job->mutex);
                    job->state = "reconnecting";
                    job->blocked = blocked;
                    job->error = blocked ? detail + "：相机无法以独占模式打开，请断开 MVS 客户端或其他采集程序后再试。" : detail;
                    job->loss_counts.clear();
                }
                try {
                    auto result = parse("{\"verdict\":\"INCOMPLETE\",\"defects\":[]}");
                    put(result.get(), "reason", str(detail));
                    record(job, run, std::move(result));
                } catch (const std::exception& failure) {
                    std::cerr << "Cannot queue camera failure: " << failure.what() << '\n';
                }
                if (blocked) break;
                std::unique_lock lock(job->mutex);
                job->changed.wait_for(lock, 3s, [&] { return job->cancelled.load(); });
            }
        }
        {
            std::unique_lock lock(job->mutex);
            job->changed.wait(lock, [&] { return job->pending == 0; });
            job->active = false;
        }
        plc_output_.flush();
        log_operation(data_, "detection", job->cancelled ? "info" : "warning", "collector",
                      "采集组 " + std::to_string(group_) + " · " + job->name + " 停止检测");
    }
    static DetectionOptions detection_options(const cJSON* specification) {
        const auto* options = get(specification, "detection_options");
        const auto flag = [options](const char* name) -> std::optional<bool> {
            const auto* value = get(options, name);
            if (cJSON_IsTrue(value)) return true;
            if (cJSON_IsFalse(value)) return false;
            return std::nullopt;
        };
        const auto integer = [options](const char* name) -> std::optional<int> {
            const auto* value = get(options, name);
            if (cJSON_IsNumber(value)) return static_cast<int>(cJSON_GetNumberValue(value));
            return std::nullopt;
        };
        return {flag("cpu_fast_blackhat"), flag("large_dark_mask"), flag("reflection_damage"), flag("rgb_stain"),
                flag("rgb_stain_downsample"),
                flag("fast_blackhat"), flag("fused_fast_blackhat"), flag("batch_ccl"),
                flag("batch_component_masks"), flag("gpu_evidence_crop"), flag("gpu_geometry"),
                flag("cpu_mono_before_upload"), flag("cpu_mono_parallel"), flag("cpu_mono_avx2"),
                flag("profile"), flag("profile_ccl"), flag("warmup"),
                integer("max_evidence_images"),
                flag("save_full_frame_on_evidence_limit"), flag("skip_on_fallback"), flag("save_ok_original"),
                flag("save_ok_images")};
    }

    Json execute(const cJSON* command) {
        auto args = arguments(get(command, "args"));
        const auto& name = args[1];
        if (name != "opencv-info" && name != "discover" && name != "validate-reference" &&
            name != "replay" && name != "crop-evidence" && name != "capture-reference" &&
            name != "adapt-reference" && name != "mean-reference-samples" &&
            name != "trial-replay") throw RpcError(422, "不支持该引擎命令");
        std::string payload;
        EngineContext context;
        if (name == "replay") context.options = detection_options(command);
        if (name == "trial-replay") {
            context.cuda = cJSON_IsTrue(get(command, "gpu")) ? 1 : 0;
            context.options = detection_options(command);
        }
        context.emit = [&](const std::string& line) { payload = line; };
        try {
            if (name == "trial-replay") {
                // The detector caches its backend in thread-local storage.
                // A trial must use the backend selected for this request.
                std::async(std::launch::async, [&] { dispatch_(args, context); }).get();
            } else {
                dispatch_(args, context);
            }
        }
        catch (const std::exception& error) { throw RpcError(422, error.what()); }
        if (name == "crop-evidence") {
            auto result = object();
            put(result.get(), "binary_hex", str(hex_encode(payload)));
            return result;
        }
        auto result = parse(payload);
        if (name == "replay") {
            const auto* meta = get(command, "record");
            const auto run = text(get(meta, "run"));
            if (run.empty() || !cJSON_IsObject(get(meta, "recipe")))
                throw RpcError(422, "缺少回放配方或会话");
            auto completion = std::make_shared<std::promise<long long>>();
            auto id = completion->get_future();
            writer_.enqueue({"", "图片回放", dump(get(meta, "recipe")), run,
                             text(get(result.get(), "verdict")), dump(result.get()), 0,
                             [completion](long long value) { completion->set_value(value); }, {}, 0, 0, 0});
            const auto saved = id.get();
            if (!saved) throw RpcError(503, "回放结果未能写入 SQLite");
            auto response = object();
            put(response.get(), "id", num(saved));
            return response;
        }
        return result;
    }

    fs::path data_;
    EngineDispatch dispatch_;
    Writer writer_;
    inspection_plc::FrameOutput plc_output_;
    std::mutex mutex_;
    std::map<std::string, std::shared_ptr<Job>> jobs_;
    fs::path desired_;
    int group_ = 0;
    std::map<std::string, Json> desired_jobs_;
};

std::pair<int, std::string> dispatch_rpc(Collector& service, const std::string& body) {
    try {
        auto request = parse(body);
        return {200, dump(service.request(request.get()).get())};
    } catch (const std::exception& error) {
        auto result = object();
        put(result.get(), "detail", str(error.what()));
        const auto* rpc = dynamic_cast<const RpcError*>(&error);
        return {rpc ? rpc->status : 500, dump(result.get())};
    }
}

void send_all(int socket, std::string_view data) {
    while (!data.empty()) {
        const auto written = send(socket, data.data(), data.size(), MSG_NOSIGNAL);
        if (written <= 0) return;
        data.remove_prefix(written);
    }
}
void serve_one(int socket, Collector& service) {
    const timeval timeout{2, 0};
    setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    std::string input;
    char buffer[4096];
    size_t end;
    while ((end = input.find("\r\n\r\n")) == std::string::npos) {
        const auto length = recv(socket, buffer, sizeof(buffer), 0);
        if (length <= 0) return;
        input.append(buffer, length);
        if (input.size() > 16384) return;
    }
    std::istringstream headers(input.substr(0, end));
    std::string line;
    std::getline(headers, line);
    if (line != "POST /rpc HTTP/1.1\r") return;
    long long content_length = -1;
    while (std::getline(headers, line)) {
        constexpr std::string_view prefix = "Content-Length:";
        if (strncasecmp(line.c_str(), prefix.data(), prefix.size()) == 0) {
            std::istringstream value(line.substr(prefix.size()));
            value >> content_length;
        }
    }
    if (content_length < 0 || content_length > 1024 * 1024) return;
    const size_t required = end + 4 + content_length;
    while (input.size() < required) {
        const auto length = recv(socket, buffer, sizeof(buffer), 0);
        if (length <= 0) return;
        input.append(buffer, length);
    }
    const auto [status, body] = dispatch_rpc(service, input.substr(end + 4, content_length));
    send_all(socket, "HTTP/1.1 " + std::to_string(status) + " Response\r\nConnection: close\r\n"
             "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n");
    send_all(socket, body);
}
}

int run_collector(const fs::path& socket, const fs::path& data, const EngineDispatch& dispatch,
                  const std::function<bool()>& stopping) {
    if (socket == "-" || socket == "--stdio") {
        fs::path desired;
        if (socket == "--stdio") {
            if (auto* value = std::getenv("INSPECTION_TEST_RECOVERY_FILE")) desired = value;
        }
        Collector service(data, dispatch, desired);
        service.restore();
        std::string line;
        while (!stopping() && std::getline(std::cin, line)) {
            const auto [status, body] = dispatch_rpc(service, line);
            std::cout << status << '\t' << body << std::endl;
        }
        return 0;
    }
    auto lock_path = socket;
    lock_path.replace_extension(".lock");
    struct FileLock {
        int fd;
        ~FileLock() { if (fd >= 0) close(fd); }
    } lock{open(lock_path.c_str(), O_CREAT | O_CLOEXEC | O_RDWR, 0600)};
    if (lock.fd < 0 || flock(lock.fd, LOCK_EX | LOCK_NB) != 0)
        throw std::runtime_error("Collector group is already locked or its directory is unavailable");
    if (fs::is_socket(fs::symlink_status(socket))) fs::remove(socket);
    fs::path desired;
    if (const auto* resume = std::getenv("INSPECTION_RESUME_GROUP"); resume && std::string_view(resume) == "1") {
        desired = socket;
        desired.replace_extension(".jobs.json");
    }
    Collector service(data, dispatch, desired);
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (socket.string().size() >= sizeof(address.sun_path)) throw std::runtime_error("Collector socket path is too long");
    std::strcpy(address.sun_path, socket.c_str());
    const int listen_fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (listen_fd < 0) throw std::runtime_error(std::strerror(errno));
    struct Listener {
        int fd;
        fs::path path;
        ~Listener() {
            close(fd);
            if (!path.empty()) {
                std::error_code ignored;
                fs::remove(path, ignored);
            }
        }
    } listener{listen_fd, {}};
    if (bind(listen_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0)
        throw std::runtime_error(std::strerror(errno));
    listener.path = socket;
    if (chmod(socket.c_str(), 0600) != 0 || listen(listen_fd, 32) != 0)
        throw std::runtime_error(std::strerror(errno));
    service.restore();
    std::deque<int> clients;
    std::mutex mutex;
    std::condition_variable queued;
    bool finished = false;
    std::vector<std::thread> threads;
    auto finish = [&] {
        {
            std::lock_guard lock(mutex);
            finished = true;
        }
        queued.notify_all();
        for (auto& thread : threads) thread.join();
    };
    try {
        for (int i = 0; i < 8; ++i) threads.emplace_back([&] {
            while (true) {
                int client;
                {
                    std::unique_lock lock(mutex);
                    queued.wait(lock, [&] { return finished || !clients.empty(); });
                    if (clients.empty()) return;
                    client = clients.front();
                    clients.pop_front();
                }
                try { serve_one(client, service); }
                catch (const std::exception& error) { std::cerr << "Collector RPC: " << error.what() << '\n'; }
                close(client);
            }
        });
        while (!stopping()) {
            pollfd fd{listen_fd, POLLIN, 0};
            if (poll(&fd, 1, 200) <= 0) continue;
            const int client = accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
            if (client < 0) continue;
            std::lock_guard lock(mutex);
            if (clients.size() >= 32) close(client);
            else {
                clients.push_back(client);
                queued.notify_one();
            }
        }
    } catch (...) {
        finish();
        throw;
    }
    finish();
    return 0;
}
