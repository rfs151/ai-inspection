#include "plc_transport.h"
#include "operation_log.h"
#include "web_database.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#ifdef INSPECTION_WITH_MODBUS
#include <modbus.h>
#endif
#include <cerrno>
#include <chrono>
#include <iostream>
#include <mutex>

namespace inspection_plc {

using namespace collector_json;
using namespace web_database;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

Json load_profiles(const fs::path& database)
{
    auto result = parse(R"({"connections":[],"point_groups":[],"active_connection":"","automatic":false})");
    Database db(database);
    bool available = false;
    db.select("SELECT 1 FROM sqlite_master WHERE type='table' AND name='plc_profiles'",
              [&](sqlite3_stmt*) { available = true; });
    if (available) db.select("SELECT config FROM plc_profiles WHERE id=1",
                             [&](sqlite3_stmt* row) { result = parse(column(row, 0)); });
    return result;
}

const cJSON* find_profile(const cJSON* list, const std::string& id)
{
    for (int i = 0; i < cJSON_GetArraySize(list); ++i) {
        const auto* row = cJSON_GetArrayItem(list, i);
        if (text(get(row, "id")) == id) return row;
    }
    return nullptr;
}

const cJSON* result_point(const cJSON* group)
{
    const auto* points = get(group, "points");
    const cJSON* selected = nullptr;
    for (int i = 0; i < cJSON_GetArraySize(points); ++i) {
        const auto* point = cJSON_GetArrayItem(points, i);
        if (text(get(point, "role")) == "result" && text(get(point, "access")) != "read") {
            if (selected) return nullptr;
            selected = point;
        }
    }
    return selected;
}

OutputLock::OutputLock(const fs::path& data)
    : fd_(open((data / ".collector/plc-output.lock").c_str(), O_CREAT | O_CLOEXEC | O_RDWR, 0600))
{
    if (fd_ < 0) throw std::runtime_error("无法锁定 PLC 输出");
    int locked;
    do {
        locked = flock(fd_, LOCK_EX);
    } while (locked < 0 && errno == EINTR);
    if (locked < 0) {
        close(fd_);
        throw std::runtime_error("无法锁定 PLC 输出");
    }
}

OutputLock::~OutputLock() { close(fd_); }

namespace {

class S7Connection {
public:
    explicit S7Connection(const cJSON* profile)
        : library_(dlopen("libsnap7.so", RTLD_NOW | RTLD_LOCAL), close_library)
    {
        if (!library_) throw std::runtime_error("西门子 S7 测试需要安装 Linux Snap7 运行库（libsnap7.so）");
        using Create = std::uintptr_t (*)();
        using Connect = int (*)(std::uintptr_t, const char*, int, int);
        using SetParam = int (*)(std::uintptr_t, int, void*);
        destroy_ = symbol<Destroy>("Cli_Destroy");
        read_ = symbol<Access>("Cli_ReadArea");
        write_ = symbol<Access>("Cli_WriteArea");
        const auto create = symbol<Create>("Cli_Create");
        const auto set = symbol<SetParam>("Cli_SetParam");
        const auto connect = symbol<Connect>("Cli_ConnectTo");
        handle_ = create();
        if (!handle_) throw std::runtime_error("无法创建 S7 客户端");
        try {
            auto port = static_cast<std::uint16_t>(number(get(profile, "port")));
            auto timeout = static_cast<std::int32_t>(number(get(profile, "timeout_ms")));
            check(set(handle_, 2, &port));
            for (const int parameter : {3, 4, 5}) check(set(handle_, parameter, &timeout));
            check(connect(handle_, text(get(profile, "host")).c_str(),
                          number(get(profile, "rack")), number(get(profile, "slot"))));
        } catch (...) {
            destroy_(&handle_);
            throw;
        }
    }
    ~S7Connection() { destroy_(&handle_); }

    int read(const cJSON* point) const
    {
        const bool bit = text(get(point, "type")) == "bit";
        unsigned char bytes[2]{};
        access(read_, point, bytes);
        return bit ? bytes[0] : (bytes[0] << 8) | bytes[1];
    }

    void write(const cJSON* point, int value) const
    {
        const bool bit = text(get(point, "type")) == "bit";
        unsigned char bytes[2]{static_cast<unsigned char>(bit ? value : value >> 8), static_cast<unsigned char>(value)};
        access(write_, point, bytes);
    }

private:
    using Destroy = void (*)(std::uintptr_t*);
    using Access = int (*)(std::uintptr_t, int, int, int, int, int, void*);

    void access(Access operation, const cJSON* point, unsigned char* bytes) const
    {
        const bool bit = text(get(point, "type")) == "bit";
        const int offset = number(get(point, "offset"));
        const int start = bit ? offset * 8 + number(get(point, "bit")) : offset;
        constexpr int data_block = 0x84, bit_size = 0x01, word_size = 0x04;
        check(operation(handle_, data_block, number(get(point, "db")), start, 1, bit ? bit_size : word_size, bytes));
    }

    static void close_library(void* library) { if (library) dlclose(library); }

    template<class Function>
    Function symbol(const char* name)
    {
        const auto address = dlsym(library_.get(), name);
        if (!address) throw std::runtime_error("Snap7 运行库缺少所需接口");
        return reinterpret_cast<Function>(address);
    }

    static void check(int status)
    {
        if (status) throw std::runtime_error("S7 通讯失败，错误码 " + std::to_string(status));
    }

    std::unique_ptr<void, decltype(&close_library)> library_;
    std::uintptr_t handle_ = 0;
    Destroy destroy_ = nullptr;
    Access read_ = nullptr;
    Access write_ = nullptr;
};


#ifdef INSPECTION_WITH_MODBUS
void close_modbus(modbus_t* client)
{
    if (!client) return;
    modbus_close(client);
    modbus_free(client);
}

void verify_modbus(int status)
{
    if (status < 0) throw std::runtime_error(std::string("Modbus 通讯失败：") + modbus_strerror(errno));
}
#endif

} // namespace

struct Link::Impl {
    std::unique_ptr<S7Connection> s7;
#ifdef INSPECTION_WITH_MODBUS
    std::unique_ptr<modbus_t, decltype(&close_modbus)> modbus{nullptr, close_modbus};
#endif

    explicit Impl(const cJSON* profile)
    {
        const auto protocol = text(get(profile, "protocol"));
        if (protocol == "s7") {
            s7 = std::make_unique<S7Connection>(profile);
            return;
        }
#ifdef INSPECTION_WITH_MODBUS
        if (protocol == "modbus-rtu") {
            const auto parity = text(get(profile, "parity"));
            if (parity.empty()) throw std::runtime_error("PLC 串口校验位无效");
            modbus.reset(modbus_new_rtu(text(get(profile, "serial_port")).c_str(), number(get(profile, "baud")),
                                       parity.front(), 8, number(get(profile, "stop_bits"))));
        } else {
            modbus.reset(modbus_new_tcp_pi(text(get(profile, "host")).c_str(),
                         std::to_string(static_cast<int>(number(get(profile, "port")))).c_str()));
        }
        if (!modbus) verify_modbus(-1);
        const int timeout = number(get(profile, "timeout_ms"));
        verify_modbus(modbus_set_slave(modbus.get(), number(get(profile, "unit"))));
        verify_modbus(modbus_set_response_timeout(modbus.get(), timeout / 1000, (timeout % 1000) * 1000));
        verify_modbus(modbus_set_byte_timeout(modbus.get(), 0, 0));
        verify_modbus(modbus_connect(modbus.get()));
#else
        throw std::runtime_error("此服务未编译 Modbus 支持，请安装 libmodbus-dev 后重新构建");
#endif
    }
};

Link::Link(const cJSON* connection) : impl_(std::make_unique<Impl>(connection)) {}
Link::~Link() = default;

int Link::read(const cJSON* point)
{
    if (impl_->s7) return impl_->s7->read(point);
#ifdef INSPECTION_WITH_MODBUS
    const int offset = number(get(point, "offset"));
    if (text(get(point, "type")) == "bit") {
        std::uint8_t bit{};
        verify_modbus(modbus_read_bits(impl_->modbus.get(), offset, 1, &bit));
        return bit;
    }
    std::uint16_t word{};
    verify_modbus(modbus_read_registers(impl_->modbus.get(), offset, 1, &word));
    return word;
#else
    throw std::runtime_error("Modbus 不可用");
#endif
}

void Link::write(const cJSON* point, int value)
{
    if (impl_->s7) {
        impl_->s7->write(point, value);
        return;
    }
#ifdef INSPECTION_WITH_MODBUS
    const int offset = number(get(point, "offset"));
    if (text(get(point, "type")) == "bit") verify_modbus(modbus_write_bit(impl_->modbus.get(), offset, value));
    else verify_modbus(modbus_write_register(impl_->modbus.get(), offset, value));
#else
    throw std::runtime_error("Modbus 不可用");
#endif
}

struct FrameOutput::Impl {
    fs::path database;
    fs::path data;
    mutable std::mutex mutex;
    Json connection{nullptr, cJSON_Delete};
    Json point{nullptr, cJSON_Delete};
    std::unique_ptr<Link> link;
    std::string settings_key, error;
    Clock::time_point reload{}, retry{};
    unsigned long long written = 0, missed = 0;
    unsigned long long interval_ok = 0, interval_ng = 0, interval_missed = 0;
    Clock::time_point next_report = Clock::now() + 5s;
    bool armed = false;

    explicit Impl(const fs::path& directory)
        : database(directory / "inspection.sqlite3"), data(directory) {}

    void flush()
    {
        if (interval_ok || interval_ng || interval_missed) {
            log_operation(data, "plc", interval_missed ? "warning" : "info", "collector",
                "PLC 判定写入 · OK=1 " + std::to_string(interval_ok) + " 帧 · NG=0 " +
                std::to_string(interval_ng) + " 帧 · 未写入 " + std::to_string(interval_missed) + " 帧");
            interval_ok = interval_ng = interval_missed = 0;
        }
        next_report = Clock::now() + 5s;
    }

    void refresh()
    {
        const auto config = load_profiles(database);
        const auto* target = find_profile(get(config.get(), "connections"), text(get(config.get(), "active_connection")));
        const auto* group = find_profile(get(config.get(), "point_groups"), text(get(target, "point_group")));
        const auto* result = result_point(group);
        const bool enabled = cJSON_IsTrue(get(config.get(), "automatic")) && target && result;
        const auto key = enabled ? dump(target) + dump(result) : "";
        if (key == settings_key) return;
        flush();
        settings_key = key;
        armed = enabled;
        connection = copy(target);
        point = copy(result);
        link.reset();
        retry = {};
        error.clear();
    }

    void send(int value)
    {
        std::lock_guard guard(mutex);
        const auto now = Clock::now();
        if (now >= next_report) flush();
        if (!armed && now < reload) return;
        try {
            OutputLock lock(data);
            reload = now + 250ms;
            try {
                refresh();
            } catch (...) {
                armed = false;
                settings_key.clear();
                throw;
            }
            if (!armed) return;
            if (now < retry) {
                ++missed;
                ++interval_missed;
                return;
            }
            if (!link) link = std::make_unique<Link>(connection.get());
            link->write(point.get(), value);
            ++written;
            if (value == 1) ++interval_ok;
            else ++interval_ng;
            if (!error.empty()) log_operation(data, "plc", "info", "collector", "PLC 输出通讯恢复");
            error.clear();
        } catch (const std::exception& failure) {
            ++missed;
            ++interval_missed;
            if (error != failure.what()) {
                std::cerr << "PLC output: " << failure.what() << '\n';
                log_operation(data, "plc", "error", "collector", "PLC 输出通讯失败 · " + std::string(failure.what()));
            }
            error = failure.what();
            link.reset();
            retry = Clock::now() + 500ms;
        }
    }
};

FrameOutput::FrameOutput(const fs::path& data) : impl_(std::make_unique<Impl>(data)) {}
FrameOutput::~FrameOutput() = default;
void FrameOutput::send(int value) { impl_->send(value); }
void FrameOutput::flush()
{
    const std::lock_guard guard(impl_->mutex);
    impl_->flush();
}

Json FrameOutput::status() const
{
    auto result = object();
    const std::unique_lock guard(impl_->mutex, std::try_to_lock);
    if (!guard) {
        put(result.get(), "busy", boolean(true));
        return result;
    }
    put(result.get(), "armed", boolean(impl_->armed));
    put(result.get(), "connected", boolean(static_cast<bool>(impl_->link)));
    put(result.get(), "written", num(impl_->written));
    put(result.get(), "missed", num(impl_->missed));
    put(result.get(), "error", str(impl_->error));
    return result;
}

} // namespace inspection_plc
