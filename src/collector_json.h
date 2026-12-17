#pragma once

#include "collector_dependencies.h"

#include <memory>
#include <stdexcept>
#include <string>

namespace collector_json {

using Json = std::unique_ptr<cJSON, decltype(&cJSON_Delete)>;

inline Json own(cJSON* value) {
    if (!value) throw std::runtime_error("Invalid JSON or JSON allocation failed");
    return {value, cJSON_Delete};
}
inline Json object() { return own(cJSON_CreateObject()); }
inline Json array() { return own(cJSON_CreateArray()); }
inline Json parse(const std::string& value) { return own(cJSON_Parse(value.c_str())); }
inline Json parse_document(const std::string& value) {
    return {value.find('\0') == std::string::npos ? cJSON_ParseWithOpts(value.c_str(), nullptr, 1) : nullptr,
            cJSON_Delete};
}
inline Json str(const std::string& value) { return own(cJSON_CreateString(value.c_str())); }
inline Json num(double value) { return own(cJSON_CreateNumber(value)); }
inline Json boolean(bool value) { return own(cJSON_CreateBool(value)); }
inline Json copy(const cJSON* value) { return own(value ? cJSON_Duplicate(value, 1) : cJSON_CreateNull()); }
inline const cJSON* get(const cJSON* value, const char* key) { return cJSON_GetObjectItemCaseSensitive(value, key); }
inline cJSON* get(cJSON* value, const char* key) { return cJSON_GetObjectItemCaseSensitive(value, key); }
inline std::string text(const cJSON* value) {
    const char* result = cJSON_GetStringValue(value);
    return result ? result : "";
}
inline double number(const cJSON* value, double fallback = 0) {
    return cJSON_IsNumber(value) ? cJSON_GetNumberValue(value) : fallback;
}
inline std::string dump(const cJSON* value) {
    std::unique_ptr<char, decltype(&cJSON_free)> data(cJSON_PrintUnformatted(value), cJSON_free);
    if (!data) throw std::runtime_error("Cannot encode JSON");
    return data.get();
}
inline void put(cJSON* target, const char* key, Json value) {
    cJSON_DeleteItemFromObjectCaseSensitive(target, key);
    if (!cJSON_AddItemToObject(target, key, value.get())) throw std::runtime_error("Cannot add JSON field");
    value.release();
}
inline void push(cJSON* target, Json value) {
    if (!cJSON_AddItemToArray(target, value.get())) throw std::runtime_error("Cannot add JSON item");
    value.release();
}

} // namespace collector_json
