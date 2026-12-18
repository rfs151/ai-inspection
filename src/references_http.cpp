#include "references_http.h"
#include "camera_action_lock.h"
#include "collector_json.h"
#include "reference_image.h"
#include "web_database.h"

#include <httplib.h>
#include <openssl/evp.h>
#include <openssl/rand.h>

#include <cctype>
#include <cmath>
#include <ctime>
#include <iostream>
#include <map>
#include <regex>
#include <set>

namespace {

using namespace collector_json;
using namespace web_database;
using namespace httplib;
namespace fs = std::filesystem;

class ApiError : public std::runtime_error {
public:
    ApiError(int status, const std::string& message) : std::runtime_error(message), status(status) {}
    int status;
};

std::string lower(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool flag(const Request& request, const std::string& name)
{
    if (!request.has_param(name)) return false;
    const auto value = lower(request.get_param_value(name));
    if (value == "1" || value == "true" || value == "on" || value == "yes" || value == "t" || value == "y") return true;
    if (value == "0" || value == "false" || value == "off" || value == "no" || value == "f" || value == "n") return false;
    throw ApiError(422, "参数无效：" + name);
}

std::string hex(const unsigned char* bytes, std::size_t size)
{
    constexpr char digits[] = "0123456789abcdef";
    std::string value;
    value.reserve(size * 2);
    for (std::size_t i = 0; i < size; ++i) {
        value += digits[bytes[i] >> 4];
        value += digits[bytes[i] & 15];
    }
    return value;
}

std::string digest(const fs::path& path)
{
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr)) throw std::runtime_error("Cannot initialize SHA-256");
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open image");
    char chunk[64 * 1024];
    while (file.read(chunk, sizeof(chunk)) || file.gcount()) {
        if (!EVP_DigestUpdate(ctx.get(), chunk, file.gcount())) throw std::runtime_error("Cannot hash image");
    }
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned int size;
    if (file.bad() || !EVP_DigestFinal_ex(ctx.get(), bytes, &size)) throw std::runtime_error("Cannot hash image");
    return hex(bytes, size);
}

std::string image_id()
{
    unsigned char bytes[16];
    if (RAND_bytes(bytes, sizeof(bytes)) != 1) throw std::runtime_error("Cannot generate image ID");
    return hex(bytes, sizeof(bytes));
}

constexpr auto saved_info_route = R"(/api/references/([^/]+))";
constexpr auto saved_image_route = R"(/api/references/([^/]+)/image)";
constexpr auto sample_info_route = R"(/api/samples/files/([^/]+))";
constexpr auto sample_image_route = R"(/api/samples/files/([^/]+)/image)";
constexpr auto camera_samples_route = R"(/api/reference-samples/([0-9]{1,9}))";
constexpr auto camera_image_route = R"(/api/reference-samples/([0-9]{1,9})/image/(.+))";
constexpr auto camera_mean_route = R"(/api/reference-samples/([0-9]{1,9})/mean/current)";

fs::path saved_reference(const fs::path& data, const std::string& id)
{
    static const std::regex valid(R"([0-9a-f]{32})");
    const auto path = data / "references" / id;
    if (!std::regex_match(id, valid) || fs::is_symlink(path) || !fs::is_regular_file(path)) {
        throw ApiError(404, "参考图不存在");
    }
    return path;
}

bool is_sample(const fs::path& path)
{
    static const std::set<std::string> extensions{".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".pgm", ".ppm"};
    return extensions.count(lower(path.extension().string())) && !fs::is_symlink(path) && fs::is_regular_file(path);
}

fs::path sample_file(const fs::path& samples, const std::string& name)
{
    const auto path = samples / name;
    if (fs::path(name).filename() != name || !is_sample(path)) throw ApiError(404, "模拟样例图片不存在");
    return path;
}

fs::path camera_samples(const fs::path& data, const std::string& number)
{
    const int camera = std::stoi(number);
    if (camera < 1) throw ApiError(404, "相机不存在");
    return data / "reference-samples" / std::to_string(camera);
}

fs::path camera_sample_file(const fs::path& directory, const std::string& relative, bool check_type)
{
    const auto root = fs::weakly_canonical(directory);
    const auto candidate = root / relative;
    std::error_code error;
    const auto path = fs::canonical(candidate, error);
    if (error || fs::is_symlink(candidate) || path == root ||
        std::mismatch(root.begin(), root.end(), path.begin(), path.end()).first != root.end() ||
        !fs::is_regular_file(path) || (check_type && !is_sample(path))) {
        throw ApiError(404, "参考样图不存在");
    }
    return path;
}

std::string uri_path(const fs::path& relative)
{
    std::string result;
    for (const auto& component : relative) {
        if (!result.empty()) result += '/';
        result += encode_uri_component(component.string());
    }
    return result;
}

std::string sample_url(const fs::path& directory, const fs::path& relative)
{
    return "/api/reference-samples/" + directory.filename().string() + "/image/" + uri_path(relative);
}

cv::Mat read_reference(const fs::path& path)
{
    try {
        return load_reference_image(path.c_str());
    } catch (const std::exception& error) {
        throw ApiError(422, error.what());
    }
}

Json image_info(const cv::Mat& image, const fs::path& path)
{
    cv::Mat intensity = image;
    if (image.channels() != 1) {
        cv::cvtColor(image, intensity, image.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
    }
    auto result = object();
    put(result.get(), "width", num(image.cols));
    put(result.get(), "height", num(image.rows));
    put(result.get(), "channels", num(image.channels()));
    put(result.get(), "bits", num(image.depth() == CV_8U ? 8 : 16));
    put(result.get(), "mean_gray", num(std::round(cv::mean(intensity)[0] * 1e6) / 1e6));
    put(result.get(), "format", str(reference_format(path.c_str())));
    put(result.get(), "sha256", str(digest(path)));
    put(result.get(), "path", str(path.string()));
    return result;
}

void serve_image(Response& response, const fs::path& path, bool download, const std::string& base = {})
{
    const auto image = read_reference(path);
    static const std::map<std::string, std::pair<std::string, std::string>> formats{
        {"PNG", {"image/png", "png"}}, {"JPEG", {"image/jpeg", "jpg"}}, {"BMP", {"image/bmp", "bmp"}},
        {"WebP", {"image/webp", "webp"}}, {"TIFF", {"image/tiff", "tif"}}
    };
    const auto found = formats.find(reference_format(path.c_str()));
    const auto media = found != formats.end() ? found->second : std::pair<std::string, std::string>{"application/octet-stream", "img"};
    if (download || (found != formats.end() && media.second != "tif")) {
        response.set_file_content(path.string(), media.first);
        const auto name = base.empty() ? path.filename().string() : base + "." + media.second;
        response.set_header("Content-Disposition", std::string(download ? "attachment" : "inline") +
                            "; filename*=UTF-8''" + encode_uri_component(name));
        return;
    }
    const auto adapted = adapt_reference_pixels(image, 0, 0, "auto");
    std::vector<unsigned char> content;
    if (!cv::imencode(".png", adapted, content, {cv::IMWRITE_PNG_COMPRESSION, 1})) {
        throw ApiError(502, "检测引擎没有返回参考图预览");
    }
    response.set_content(reinterpret_cast<const char*>(content.data()), content.size(), "image/png");
}

std::string load_name(const fs::path& data, const std::string& id)
{
    std::string result;
    Database db(data / "inspection.sqlite3");
    db.select("SELECT original_name FROM reference_files WHERE id=?",
              [&](sqlite3_stmt* row) { result = column(row, 0); }, {id});
    return result;
}

std::string upload_name(const Request& request)
{
    auto value = request.get_header_value("X-Reference-Filename");
    const std::regex encoded(R"(%([0-9a-fA-F]{2}))");
    std::string decoded;
    auto after = value.cbegin();
    for (std::sregex_iterator it(value.cbegin(), value.cend(), encoded), end; it != end; ++it) {
        decoded.append(after, (*it)[0].first);
        decoded += static_cast<char>(std::stoi((*it)[1], nullptr, 16));
        after = (*it)[0].second;
    }
    decoded.append(after, value.cend());
    const auto slash = decoded.find_last_of("/\\");
    if (slash != std::string::npos) decoded.erase(0, slash + 1);
    decoded.erase(std::remove_if(decoded.begin(), decoded.end(), [](unsigned char c) {
        return c < 32 || c == 127;
    }), decoded.end());
    const auto start = decoded.find_first_not_of(' ');
    if (start == std::string::npos) return {};
    decoded = decoded.substr(start, decoded.find_last_not_of(' ') - start + 1);
    std::size_t chars = 0;
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        if ((static_cast<unsigned char>(decoded[i]) & 0xc0) != 0x80 && chars++ == 255) {
            decoded.resize(i);
            break;
        }
    }
    return decoded;
}

template<class Write>
Json create_reference(const fs::path& data, const std::string& original_name, Write write)
{
    const auto id = image_id();
    const auto path = data / "references" / id;
    try {
        const auto image = write(path);
        auto result = image_info(image, path);
        put(result.get(), "reference", str(id));
        put(result.get(), "original_name", str(original_name));
        if (!original_name.empty()) {
            Database db(data / "inspection.sqlite3", Mode::write);
            db.execute("INSERT INTO reference_files VALUES(?,?)", {id, original_name});
        }
        return result;
    } catch (...) {
        std::error_code error;
        fs::remove(path, error);
        throw;
    }
}

template<class Handler>
void run_route(Response& response, Handler handler)
{
    try {
        handler();
    } catch (const std::exception& error) {
        const auto* api = dynamic_cast<const ApiError*>(&error);
        if (!api) std::cerr << "Image API: " << error.what() << '\n';
        auto failure = object();
        put(failure.get(), "detail", str(api ? error.what() : "参考图处理失败"));
        response.status = api ? api->status : 500;
        response.set_content(dump(failure.get()), "application/json");
    }
}

template<class Handler>
void json_route(Response& response, Handler handler)
{
    run_route(response, [&] { response.set_content(dump(handler().get()), "application/json"); });
}

int dimension(const cJSON* input, const char* name)
{
    const auto* value = get(input, name);
    if (!value) return 0;
    const double size = number(value, -1);
    if (size < 0 || size > 32768 || std::floor(size) != size) throw ApiError(422, "参考图目标尺寸无效");
    return static_cast<int>(size);
}

void require_camera(Database& db, const std::string& camera)
{
    bool found = false;
    db.select("SELECT 1 FROM cameras WHERE camera_number=? AND archived=0",
              [&](sqlite3_stmt*) { found = true; }, {camera});
    if (!found) throw ApiError(404, "相机不存在");
}

void write_bytes(const fs::path& path, const char* bytes, std::size_t length)
{
    std::ofstream file(path, std::ios::binary);
    file.write(bytes, length);
    file.close();
    if (!file) throw std::runtime_error("Cannot write reference image");
}

std::string archive_name(const std::string& token)
{
    const auto now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char stamp[20];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
    return std::string("#current-") + stamp + "-" + token.substr(0, 6) + ".png";
}

Json publish_camera_sample(const fs::path& data, const fs::path& directory, const cv::Mat& image,
                           const char* content, std::size_t length, bool activate, bool details)
{
    CameraActionLock lock(data);
    const auto camera = directory.filename().string();
    Database db(data / "inspection.sqlite3", Mode::write);
    require_camera(db, camera);
    const auto id = image_id();
    const auto root = directory / "mean";
    fs::create_directories(root);
    const auto current = root / "current.png";
    const auto temporary = root / (".sample-" + id + ".png");
    const auto backup = root / archive_name(id);
    const auto saved = data / "references" / id;
    bool archived = false, published = false, copied = false;
    try {
        write_bytes(temporary, content, length);
        auto result = details ? image_info(image, temporary) : object();
        put(result.get(), "path", str(current.string()));
        put(result.get(), "reference", str(id));
        db.execute("BEGIN IMMEDIATE");
        require_camera(db, camera);
        fs::copy_file(temporary, saved);
        copied = true;
        db.execute("INSERT INTO reference_files VALUES(?,?)",
                   {id, "camera-" + camera + (activate ? "-reference.png" : "-upload.png")});
        if (activate) {
            // A manually published mean must not replace an existing simulation base.
            db.execute("UPDATE cameras SET config=json_set(config, '$.recipe.reference', "
                       "COALESCE(NULLIF(json_extract(config,'$.recipe.reference'),''),?)), revision=revision+1 "
                       "WHERE camera_number=? AND archived=0", {id, camera});
        }
        if (fs::exists(current)) {
            fs::rename(current, backup);
            archived = true;
        }
        fs::rename(temporary, current);
        published = true;
        db.execute("COMMIT");
        return result;
    } catch (...) {
        std::error_code error;
        if (published) fs::remove(current, error);
        if (archived) fs::rename(backup, current, error);
        if (copied) fs::remove(saved, error);
        fs::remove(temporary, error);
        throw;
    }
}

} // namespace

bool is_native_reference_read(const std::string& path)
{
    static const std::regex images(std::string(saved_info_route) + "|" + saved_image_route +
                                  "|" + sample_info_route + "|" + sample_image_route);
    static const std::regex camera_images(std::string(camera_samples_route) + "|" +
                                          camera_image_route + "|" + camera_mean_route);
    return path == "/api/samples" || path == "/api/samples/white-tissue" ||
           path == "/api/reference-samples/cameras" ||
           (path.rfind("/api/reference-samples/", 0) == 0 && std::regex_match(path, camera_images)) ||
           ((path.rfind("/api/samples/files/", 0) == 0 || path.rfind("/api/references/", 0) == 0) &&
            std::regex_match(path, images));
}

void register_reference_routes(Server& server, const fs::path& data, const fs::path& samples)
{
    server.Get("/api/samples", [samples](const auto&, auto& response) {
        json_route(response, [&] {
            std::vector<std::pair<std::string, std::string>> names;
            for (const auto& entry : fs::directory_iterator(samples)) {
                if (!is_sample(entry.path())) continue;
                const auto name = entry.path().filename().string();
                names.emplace_back(lower(name), name);
            }
            std::sort(names.begin(), names.end());
            auto result = array();
            for (const auto& item : names) push(result.get(), str(item.second));
            return result;
        });
    });
    server.Get("/api/samples/white-tissue", [samples](const auto&, auto& response) {
        response.set_file_content((samples / "white-tissue.png").string(), "image/png");
    });
    server.Get(sample_info_route, [samples](const auto& request, auto& response) {
        json_route(response, [&] {
            const auto path = sample_file(samples, request.matches[1].str());
            return image_info(read_reference(path), path);
        });
    });
    server.Get(sample_image_route, [samples](const auto& request, auto& response) {
        run_route(response, [&] {
            serve_image(response, sample_file(samples, request.matches[1].str()), flag(request, "download"));
        });
    });
    server.Get(saved_info_route, [data](const auto& request, auto& response) {
        json_route(response, [&] {
            const auto id = request.matches[1].str();
            const auto path = saved_reference(data, id);
            auto result = image_info(read_reference(path), path);
            put(result.get(), "original_name", str(load_name(data, id)));
            return result;
        });
    });
    server.Get(saved_image_route, [data](const auto& request, auto& response) {
        run_route(response, [&] {
            const auto id = request.matches[1].str();
            serve_image(response, saved_reference(data, id), flag(request, "download"), "reference-" + id);
        });
    });
    server.Post("/api/references", [data](const auto& request, auto& response) {
        json_route(response, [&] {
            if (request.body.empty()) throw ApiError(422, "请上传图片");
            if (request.body.size() > 24 * 1024 * 1024) throw ApiError(413, "图片大小上限为 24 MiB");
            return create_reference(data, upload_name(request), [&](const fs::path& path) {
                write_bytes(path, request.body.data(), request.body.size());
                return read_reference(path);
            });
        });
    });
    server.Post(R"(/api/references/([^/]+)/adapt)", [data](const auto& request, auto& response) {
        json_route(response, [&] {
            const auto id = request.matches[1].str();
            const auto original = saved_reference(data, id);
            const auto input = parse_document(request.body);
            if (!cJSON_IsObject(input.get())) throw ApiError(422, "须提供参考图调整设置");
            const int width = dimension(input.get(), "width"), height = dimension(input.get(), "height");
            const auto color = get(input.get(), "color") ? text(get(input.get(), "color")) : "auto";
            if (color != "auto" && color != "mono" && color != "color") throw ApiError(422, "参考图色彩模式无效");
            const auto source = read_reference(original);
            cv::Mat image;
            try {
                image = adapt_reference_pixels(source, width, height, color);
            } catch (const std::exception& error) {
                throw ApiError(422, error.what());
            }
            return create_reference(data, load_name(data, id), [&](const fs::path& path) {
                std::vector<unsigned char> content;
                if (!cv::imencode(".png", image, content, {cv::IMWRITE_PNG_COMPRESSION, 1})) {
                    throw ApiError(502, "检测引擎没有返回调整后的参考图");
                }
                write_bytes(path, reinterpret_cast<const char*>(content.data()), content.size());
                return image;
            });
        });
    });
    server.Get("/api/reference-samples/cameras", [data](const auto&, auto& response) {
        json_route(response, [&] {
            Database db(data / "inspection.sqlite3");
            auto cameras = array();
            db.select("SELECT id, camera_number, json_extract(config, '$.name') FROM cameras "
                      "WHERE archived=0 ORDER BY camera_number", [&](sqlite3_stmt* row) {
                auto camera = object();
                put(camera.get(), "id", str(column(row, 0)));
                put(camera.get(), "camera_number", num(sqlite3_column_int64(row, 1)));
                put(camera.get(), "name", str(column(row, 2)));
                push(cameras.get(), std::move(camera));
            });
            auto result = object();
            put(result.get(), "cameras", std::move(cameras));
            return result;
        });
    });
    server.Get(camera_samples_route, [data](const auto& request, auto& response) {
        json_route(response, [&] {
            const auto directory = camera_samples(data, request.matches[1].str());
            std::vector<fs::path> sources;
            if (fs::is_directory(directory)) {
                for (const auto& entry : fs::recursive_directory_iterator(directory)) {
                    if (is_sample(entry.path())) sources.push_back(entry.path());
                }
                std::sort(sources.begin(), sources.end());
            }
            auto images = array();
            for (const auto& source : sources) {
                const auto relative = source.lexically_relative(directory);
                auto item = object();
                put(item.get(), "name", str(source.filename().string()));
                put(item.get(), "path", str(relative.generic_string()));
                put(item.get(), "current", boolean(source.filename() == "current.png" &&
                                                   source.parent_path().filename() == "mean"));
                put(item.get(), "sha256", str(digest(source)));
                put(item.get(), "image", str(sample_url(directory, relative)));
                push(images.get(), std::move(item));
            }
            auto result = object();
            put(result.get(), "images", std::move(images));
            return result;
        });
    });
    server.Get(camera_mean_route, [data](const auto& request, auto& response) {
        json_route(response, [&] {
            const auto directory = camera_samples(data, request.matches[1].str());
            Database db(data / "inspection.sqlite3");
            require_camera(db, directory.filename().string());
            const auto path = directory / "mean/current.png";
            if (fs::is_symlink(path) || !fs::is_regular_file(path)) {
                throw ApiError(404, "此相机没有未归档的采集均值图");
            }
            auto result = image_info(read_reference(path), path);
            put(result.get(), "name", str(path.filename().string()));
            put(result.get(), "image", str(sample_url(directory, "mean/current.png")));
            return result;
        });
    });
    server.Get(camera_image_route, [data](const auto& request, auto& response) {
        run_route(response, [&] {
            const auto directory = camera_samples(data, request.matches[1].str());
            const auto path = camera_sample_file(directory, request.matches[2].str(), true);
            const bool download = flag(request, "download");
            if (!download && flag(request, "thumbnail")) {
                auto image = cv::imread(path.string(), cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
                if (image.empty()) throw ApiError(422, "无法生成图片缩略图");
                const double scale = std::min({1.0, 640.0 / image.cols, 360.0 / image.rows});
                if (scale < 1) {
                    cv::resize(image, image, {std::max(1, cvRound(image.cols * scale)),
                                              std::max(1, cvRound(image.rows * scale))}, 0, 0, cv::INTER_LANCZOS4);
                }
                std::vector<unsigned char> content;
                if (!cv::imencode(".jpg", image, content, {cv::IMWRITE_JPEG_QUALITY, 85})) {
                    throw ApiError(422, "无法生成图片缩略图");
                }
                response.set_header("Cache-Control", request.get_param_value("v") == digest(path) ?
                                                       "private, max-age=86400" : "no-store");
                response.set_content(reinterpret_cast<const char*>(content.data()), content.size(), "image/jpeg");
            } else {
                serve_image(response, path, download);
            }
        });
    });
    server.Delete(camera_image_route, [data](const auto& request, auto& response) {
        run_route(response, [&] {
            const auto directory = camera_samples(data, request.matches[1].str());
            const auto path = camera_sample_file(directory, request.matches[2].str(), false);
            if (path.filename() == "current.png") throw ApiError(409, "当前生效参考图不能删除");
            if (!fs::remove(path)) throw ApiError(404, "参考样图不存在");
            response.status = 204;
        });
    });
    server.Post(R"(/api/reference-samples/([0-9]{1,9})/upload)", [data](const auto& request, auto& response) {
        json_route(response, [&] {
            if (request.is_multipart_form_data()) {
                const auto& files = request.form.files;
                if (files.size() < 2 || files.size() > 500 || files.size() != request.form.get_file_count("images"))
                    throw ApiError(422, "请选择 2–500 张参考图");
                cv::Mat mean;
                std::vector<unsigned char> png;
                try {
                    mean = mean_reference_images(files, [](const auto& part) {
                        const auto& bytes = part.second.content;
                        if (bytes.size() > 24 * 1024 * 1024) throw ApiError(413, "单张图片大小上限为 24 MiB");
                        if (bytes.empty()) throw ApiError(422, "参考图文件为空");
                        cv::Mat buffer(1, static_cast<int>(bytes.size()), CV_8U, const_cast<char*>(bytes.data()));
                        return cv::imdecode(buffer, cv::IMREAD_UNCHANGED);
                    });
                    if (!cv::imencode(".png", mean, png, {cv::IMWRITE_PNG_COMPRESSION, 1}))
                        throw std::runtime_error("无法生成均值图");
                } catch (const ApiError&) {
                    throw;
                } catch (const std::exception& error) {
                    throw ApiError(422, error.what());
                }
                const auto directory = camera_samples(data, request.matches[1].str());
                const bool activate = !request.has_param("activate") || flag(request, "activate");
                return publish_camera_sample(data, directory, mean, reinterpret_cast<const char*>(png.data()),
                                             png.size(), activate, true);
            }
            if (request.body.empty()) throw ApiError(422, "请上传图片");
            if (request.body.size() > 24 * 1024 * 1024) throw ApiError(413, "图片大小上限为 24 MiB");
            const auto directory = camera_samples(data, request.matches[1].str());
            const bool activate = !request.has_param("activate") || flag(request, "activate");
            const std::vector<unsigned char> bytes(request.body.begin(), request.body.end());
            cv::Mat image;
            try {
                image = cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
            } catch (const cv::Exception&) {
                throw ApiError(422, "无法读取参考图");
            }
            if (image.empty() || (image.depth() != CV_8U && image.depth() != CV_16U) ||
                (image.channels() != 1 && image.channels() != 3 && image.channels() != 4)) {
                throw ApiError(422, "无法读取参考图");
            }
            return publish_camera_sample(data, directory, image, request.body.data(), request.body.size(), activate, true);
        });
    });
    server.Post(R"(/api/reference-samples/([0-9]{1,9})/mean)", [data](const auto& request, auto& response) {
        json_route(response, [&] {
            const auto directory = camera_samples(data, request.matches[1].str());
            {
                Database db(data / "inspection.sqlite3");
                require_camera(db, directory.filename().string());
            }
            const auto body = parse_document(request.body);
            const auto* paths = get(body.get(), "paths");
            const auto count = cJSON_GetArraySize(paths);
            if (!cJSON_IsArray(paths) || count < 1 || count > 500) throw ApiError(422, "请提交 1–500 张采集样图");
            std::vector<fs::path> selected;
            std::set<fs::path> unique;
            const auto root = fs::weakly_canonical(directory);
            for (int i = 0; i < count; ++i) {
                const auto relative = fs::path(text(cJSON_GetArrayItem(paths, i)));
                if (relative.empty() || relative.is_absolute() ||
                    std::find(relative.begin(), relative.end(), "..") != relative.end()) {
                    throw ApiError(422, "参考样图路径无效");
                }
                const auto source = camera_sample_file(directory, relative.string(), false);
                if (*source.lexically_relative(root).begin() == "mean" ||
                    source.filename().string().front() == '#' || !is_sample(source) ||
                    lower(source.extension().string()) == ".webp") {
                    throw ApiError(422, "均值处理仅支持未归档的采集样图");
                }
                if (!unique.emplace(source).second) throw ApiError(422, "选中的参考样图不能重复");
                selected.push_back(source);
            }
            cv::Mat result;
            std::vector<unsigned char> content;
            try {
                result = mean_reference_images(selected);
                if (!cv::imencode(".png", result, content, {cv::IMWRITE_PNG_COMPRESSION, 1})) {
                    throw std::runtime_error("无法写入均值参考图");
                }
            } catch (const std::exception& error) {
                throw ApiError(422, error.what());
            }
            return publish_camera_sample(data, directory, result, reinterpret_cast<const char*>(content.data()),
                                         content.size(), true, false);
        });
    });
}
