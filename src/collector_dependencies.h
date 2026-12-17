#pragma once

// Ubuntu runtime packages export these public interfaces even before the
// corresponding development headers have been installed.
#if __has_include(<sqlite3.h>)
#include <sqlite3.h>
#else
extern "C" {
struct sqlite3;
struct sqlite3_stmt;
int sqlite3_open(const char*, sqlite3**);
int sqlite3_open_v2(const char*, sqlite3**, int, const char*);
int sqlite3_close(sqlite3*);
int sqlite3_changes(sqlite3*);
int sqlite3_busy_timeout(sqlite3*, int);
const char* sqlite3_errmsg(sqlite3*);
int sqlite3_exec(sqlite3*, const char*, int (*)(void*, int, char**, char**), void*, char**);
int sqlite3_prepare_v2(sqlite3*, const char*, int, sqlite3_stmt**, const char**);
int sqlite3_finalize(sqlite3_stmt*);
int sqlite3_step(sqlite3_stmt*);
int sqlite3_reset(sqlite3_stmt*);
int sqlite3_bind_int64(sqlite3_stmt*, int, long long);
int sqlite3_bind_text(sqlite3_stmt*, int, const char*, int, void (*)(void*));
int sqlite3_bind_null(sqlite3_stmt*, int);
long long sqlite3_column_int64(sqlite3_stmt*, int);
const unsigned char* sqlite3_column_text(sqlite3_stmt*, int);
}
#define SQLITE_OK 0
#define SQLITE_BUSY 5
#define SQLITE_LOCKED 6
#define SQLITE_ROW 100
#define SQLITE_DONE 101
#define SQLITE_OPEN_READONLY 1
#define SQLITE_OPEN_READWRITE 2
#define SQLITE_OPEN_CREATE 4
#define SQLITE_TRANSIENT reinterpret_cast<void (*)(void*)>(-1)
#endif

#if __has_include(<cjson/cJSON.h>)
#include <cjson/cJSON.h>
#else
extern "C" {
struct cJSON;
cJSON* cJSON_Parse(const char*);
cJSON* cJSON_ParseWithOpts(const char*, const char**, int);
void cJSON_Delete(cJSON*);
char* cJSON_PrintUnformatted(const cJSON*);
void cJSON_free(void*);
cJSON* cJSON_CreateObject();
cJSON* cJSON_CreateArray();
cJSON* cJSON_CreateString(const char*);
cJSON* cJSON_CreateRaw(const char*);
cJSON* cJSON_CreateNumber(double);
cJSON* cJSON_CreateBool(int);
cJSON* cJSON_CreateNull();
cJSON* cJSON_Duplicate(const cJSON*, int);
cJSON* cJSON_GetObjectItemCaseSensitive(const cJSON*, const char*);
cJSON* cJSON_GetArrayItem(const cJSON*, int);
int cJSON_GetArraySize(const cJSON*);
const char* cJSON_GetStringValue(const cJSON*);
double cJSON_GetNumberValue(const cJSON*);
int cJSON_IsNumber(const cJSON*);
int cJSON_IsTrue(const cJSON*);
int cJSON_IsFalse(const cJSON*);
int cJSON_IsNull(const cJSON*);
int cJSON_IsArray(const cJSON*);
int cJSON_IsObject(const cJSON*);
int cJSON_AddItemToObject(cJSON*, const char*, cJSON*);
int cJSON_AddItemToArray(cJSON*, cJSON*);
void cJSON_DeleteItemFromObjectCaseSensitive(cJSON*, const char*);
}
#endif
