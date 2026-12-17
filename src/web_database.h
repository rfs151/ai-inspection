#pragma once

#include "collector_dependencies.h"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace web_database {

enum class Mode { read, write, create };

class Database {
public:
    explicit Database(const std::filesystem::path& path, Mode mode = Mode::read, int timeout = 5000)
    {
        sqlite3* raw = nullptr;
        const int flags = mode == Mode::read ? SQLITE_OPEN_READONLY :
            SQLITE_OPEN_READWRITE | (mode == Mode::create ? SQLITE_OPEN_CREATE : 0);
        const auto status = sqlite3_open_v2(path.c_str(), &raw, flags, nullptr);
        db_.reset(raw);
        check(status, SQLITE_OK);
        check(sqlite3_busy_timeout(db_.get(), timeout), SQLITE_OK);
        if (mode == Mode::read) execute("BEGIN");
    }

    void execute(const std::string& sql, const std::vector<std::string>& parameters = {})
    {
        select(sql, [](sqlite3_stmt*) {}, parameters);
    }

    int changes() const { return sqlite3_changes(db_.get()); }

    template<class Read>
    void select(const std::string& sql, Read read, const std::vector<std::string>& parameters = {})
    {
        sqlite3_stmt* raw = nullptr;
        const auto status = sqlite3_prepare_v2(db_.get(), sql.c_str(), -1, &raw, nullptr);
        const std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> statement(raw, sqlite3_finalize);
        check(status, SQLITE_OK);
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            check(sqlite3_bind_text(raw, static_cast<int>(i + 1), parameters[i].c_str(), -1, SQLITE_TRANSIENT), SQLITE_OK);
        }
        int step;
        while ((step = sqlite3_step(raw)) == SQLITE_ROW) read(raw);
        check(step, SQLITE_DONE);
    }

private:
    void check(int status, int expected) const
    {
        if (status != expected) throw std::runtime_error(db_ ? sqlite3_errmsg(db_.get()) : "Cannot open SQLite");
    }
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db_{nullptr, sqlite3_close};
};

inline std::string column(sqlite3_stmt* statement, int index)
{
    const auto* value = sqlite3_column_text(statement, index);
    return value ? reinterpret_cast<const char*>(value) : "";
}

} // namespace web_database
