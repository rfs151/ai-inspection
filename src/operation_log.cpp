#include "operation_log.h"
#include "web_database.h"

#include <iostream>

namespace {

using namespace collector_json;
using namespace web_database;

void initialize(Database& db)
{
    db.execute("CREATE TABLE IF NOT EXISTS operation_logs ("
               "id INTEGER PRIMARY KEY AUTOINCREMENT, "
               "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
               "category TEXT NOT NULL, level TEXT NOT NULL, source TEXT NOT NULL, message TEXT NOT NULL)");
}

} // namespace

void log_operation(const std::filesystem::path& data, const char* category, const char* level,
                   const char* source, const std::string& message) noexcept
{
    try {
        Database db(data / "operations.sqlite3", Mode::create, 750);
        initialize(db);
        db.execute("INSERT INTO operation_logs(category,level,source,message) VALUES(?,?,?,?)",
                   {category, level, source, message});
    } catch (const std::exception& error) {
        std::cerr << "Operation log: " << error.what() << '\n';
    }
}

collector_json::Json operation_log_page(const std::filesystem::path& data, const std::string& category,
                                       const std::string& level, std::int64_t before)
{
    Database db(data / "operations.sqlite3", Mode::create);
    initialize(db);
    auto items = array();
    int fetched = 0;
    db.select("SELECT id,created_at,category,level,source,message FROM operation_logs "
              "WHERE (?='' OR category=?) AND (?='' OR level=?) AND (?='0' OR id < ?) "
              "ORDER BY id DESC LIMIT 51",
              [&](sqlite3_stmt* row) {
        if (++fetched > 50) return;
        auto entry = object();
        put(entry.get(), "id", own(cJSON_CreateRaw(column(row, 0).c_str())));
        put(entry.get(), "created_at", str(column(row, 1)));
        put(entry.get(), "category", str(column(row, 2)));
        put(entry.get(), "level", str(column(row, 3)));
        put(entry.get(), "source", str(column(row, 4)));
        put(entry.get(), "message", str(column(row, 5)));
        push(items.get(), std::move(entry));
    }, {category, category, level, level, std::to_string(before), std::to_string(before)});
    auto result = object();
    put(result.get(), "items", std::move(items));
    put(result.get(), "has_next", boolean(fetched > 50));
    return result;
}
