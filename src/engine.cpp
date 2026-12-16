#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cuda_detection.h"
#include "cpu_blackhat.h"
#include "collector.h"
#include "pipeline.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <csignal>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <poll.h>

#ifdef WITH_MVS
#include <MvCameraControl.h>
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr uint64_t max_image_pixels = uint64_t{16384} * 4096;
volatile std::sig_atomic_t stopped = 0;
FILE* protocol = nullptr;
thread_local std::string result_route;
thread_local EngineContext* engine_context = nullptr;

static bool engine_stopping() {
    return stopped || (engine_context && engine_context->cancelled && engine_context->cancelled->load());
}

static void send_result(const std::string& line) {
    if (engine_context) {
        engine_context->emit(line);
        return;
    }
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if ((!result_route.empty() && std::fprintf(protocol, "%s\t", result_route.c_str()) < 0) ||
        std::fputs(line.c_str(), protocol) < 0 || std::fputc('\n', protocol) == EOF ||
        std::fflush(protocol) != 0)
        throw std::runtime_error("Result pipe closed");
}

struct Recipe {
    std::string enabled;
    int contrast, min_area, hair_length, damage_area;
    cv::Mat reference_mask, color_reference;
    double spot_mm = 0, hair_mm = 0, damage_mm2 = 0, delta_e = 5;

    bool transmitted = false;
    double stain_area_mm2 = 0;
    cv::Mat color_reference_image{};
    int spot_kernel_radius = 0; // Zero preserves the legacy engine command format.
    double spot_max_aspect = 4;
    int spot_max_length_px = 21;
    int hair_kernel_radius = 10;
    double hair_min_aspect = 4;
    int hair_max_width_px = 12;
    int damage_min_gray = 245;
    double stain_min_chroma = 0.25;
    int dark_close_radius = 1;

    bool has(char type) const { return enabled.find(type) != std::string::npos; }
};

static cv::Mat gray(const cv::Mat& image) {
    if (image.empty() || image.depth() != CV_8U)
        throw std::runtime_error("Expected a nonempty 8-bit image");
    if (image.channels() == 1) return image;
    cv::Mat output;
    cv::cvtColor(image, output, image.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
    return output;
}

static cv::Mat bayer_rg8_input(const cv::Mat& bgr) {
    if (bgr.empty() || bgr.depth() != CV_8U || bgr.channels() != 3)
        throw std::runtime_error("BayerRG8 转换需要 8 位三通道彩色图");
    cv::Mat mosaic(bgr.rows, bgr.cols, CV_8UC1);
    for (int y = 0; y < bgr.rows; ++y) {
        const auto* source = bgr.ptr<cv::Vec3b>(y);
        auto* target = mosaic.ptr<uint8_t>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            const int channel = (y & 1) ? ((x & 1) ? 0 : 1) : ((x & 1) ? 1 : 2);
            target[x] = source[x][channel];
        }
    }
    cv::Mat decoded;
    cv::cvtColor(mosaic, decoded, cv::COLOR_BayerRGGB2BGR);
    return decoded;
}

static cv::Mat load_reference_image(const char* path) {
    auto image = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (image.empty() || (image.channels() != 1 && image.channels() != 3 && image.channels() != 4) ||
        (image.depth() != CV_8U && image.depth() != CV_16U))
        throw std::runtime_error("无法读取参考图，请使用可解码的 8 位或 16 位灰度、彩色图（例如 JPEG 或 PNG）");
    return image;
}

static std::string reference_format(const char* path) {
    std::array<unsigned char, 12> magic{};
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(magic.data()), magic.size());
    if (magic[0] == 0xff && magic[1] == 0xd8) return "JPEG";
    if (magic[0] == 0x89 && magic[1] == 'P' && magic[2] == 'N' && magic[3] == 'G') return "PNG";
    if (magic[0] == 'B' && magic[1] == 'M') return "BMP";
    if ((magic[0] == 'I' && magic[1] == 'I' && magic[2] == 42) ||
        (magic[0] == 'M' && magic[1] == 'M' && magic[3] == 42)) return "TIFF";
    if (std::string_view(reinterpret_cast<const char*>(magic.data() + 8), 4) == "WEBP") return "WebP";
    return "其他可读取格式";
}

static void reference_info(const cv::Mat& image, const char* path) {
    cv::Mat grayscale = image;
    if (image.channels() != 1)
        cv::cvtColor(image, grayscale, image.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
    send_result("{\"width\":" + std::to_string(image.cols) + ",\"height\":" + std::to_string(image.rows) +
                ",\"channels\":" + std::to_string(image.channels()) +
                ",\"bits\":" + std::to_string(image.depth() == CV_8U ? 8 : 16) +
                ",\"mean_gray\":" + std::to_string(cv::mean(grayscale)[0]) +
                ",\"format\":\"" + reference_format(path) + "\"}");
}

static void adapt_reference(const char* original, const char* output, int width, int height, std::string_view color) {
    auto image = load_reference_image(original);
    if (!width) width = image.cols;
    if (!height) height = image.rows;
    if (width < 1 || height < 1 || uint64_t(width) * height > max_image_pixels)
        throw std::runtime_error("参考图目标尺寸无效或超过 67108864 像素（16K × 4096）");
    if (image.depth() == CV_16U) image.convertTo(image, CV_8U, 255.0 / 65535);
    if (color == "mono") image = gray(image);
    else if (color == "color" && image.channels() == 1) cv::cvtColor(image, image, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4) cv::cvtColor(image, image, cv::COLOR_BGRA2BGR);
    const int cols = std::min(width, image.cols), rows = std::min(height, image.rows);
    auto centered = image(cv::Rect((image.cols - cols) / 2, (image.rows - rows) / 2, cols, rows));
    cv::Mat adapted;
    const int top = (height - rows) / 2, left = (width - cols) / 2;
    cv::copyMakeBorder(centered, adapted, top, height - rows - top, left, width - cols - left,
                       cv::BORDER_WRAP | cv::BORDER_ISOLATED);
    if (!cv::imwrite(output, adapted, {cv::IMWRITE_PNG_COMPRESSION, 1}))
        throw std::runtime_error("无法写入调整后的参考图");
    reference_info(adapted, output);
}

static void mean_reference_samples(const fs::path& directory, const fs::path& output) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(directory)) {
        const auto filename = entry.path().filename().string();
        if (!entry.is_regular_file() || entry.path().parent_path().filename() == "mean" ||
            (!filename.empty() && filename.front() == '#')) continue;
        const auto extension = entry.path().extension().string();
        if (extension == ".png" || extension == ".jpg" || extension == ".jpeg" || extension == ".bmp" ||
            extension == ".tif" || extension == ".tiff" || extension == ".pgm" || extension == ".ppm")
            files.push_back(entry.path());
    }
    if (files.empty()) throw std::runtime_error("没有可用于均值处理的参考样图");
    std::sort(files.begin(), files.end());
    cv::Mat sum;
    cv::Size size;
    int type = -1;
    for (const auto& path : files) {
        const auto image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
        if (image.empty() || image.depth() != CV_8U) throw std::runtime_error("参考样图须为可解码的 8 位图像");
        if (sum.empty()) {
            size = image.size();
            type = image.type();
            sum = cv::Mat::zeros(size, CV_MAKETYPE(CV_64F, image.channels()));
        } else if (image.size() != size || image.type() != type) {
            throw std::runtime_error("所有参考样图必须具有相同的尺寸和色彩格式");
        }
        cv::Mat converted;
        image.convertTo(converted, sum.type());
        sum += converted;
    }
    cv::Mat mean;
    sum.convertTo(mean, type, 1.0 / files.size());
    if (!cv::imwrite(output.string(), mean, {cv::IMWRITE_PNG_COMPRESSION, 1}))
        throw std::runtime_error("无法写入均值参考图");
    reference_info(mean, output.string().c_str());
}

static cv::Mat silhouette(const cv::Mat& image, const ImageStageSink& stages = {}, double* threshold = nullptr) {
    cv::Mat mask;
    const double cutoff = cv::threshold(image, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    if (threshold) *threshold = cutoff;
    if (stages) stages("silhouette-threshold", mask);
    const auto foreground = size_t(cv::countNonZero(mask));
    if (!foreground || foreground == mask.total())
        throw std::runtime_error("Damage detection needs a bright product against a dark background");
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    mask.setTo(0);
    cv::drawContours(mask, contours, -1, cv::Scalar(255), cv::FILLED);
    return mask;
}

static cv::Mat lab(const cv::Mat& image) {
    if (image.empty() || image.depth() != CV_8U || (image.channels() != 3 && image.channels() != 4))
        throw std::runtime_error("Color staining detection requires a color image");
    cv::Mat bgr = image, linear, color;
    if (image.channels() == 4) cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    bgr.convertTo(linear, CV_32F, 1.0 / 255);
    cv::cvtColor(linear, color, cv::COLOR_BGR2Lab);
    return color;
}

static void set_color_reference(Recipe& recipe, const cv::Mat& image) {
    recipe.color_reference = lab(image);
    recipe.color_reference_image = image;
}

static Recipe recipe_from(char** args, char** physical = nullptr, double stain_area = 0,
                          const char* detection_options = nullptr, bool load_reference = true,
                          cv::Size reference_size = {}) {
    Recipe recipe{args[0], std::stoi(args[1]), std::stoi(args[2]), std::stoi(args[3]),
                  std::stoi(args[4]), {}, {}};
    recipe.stain_area_mm2 = stain_area;
    if (detection_options) {
        std::string values(detection_options);
        const bool only_radius = values.find(',') == std::string::npos;
        std::replace(values.begin(), values.end(), ',', ' ');
        std::istringstream input(values);
        input >> recipe.spot_kernel_radius;
        if (!only_radius)
            input >> recipe.spot_max_aspect >> recipe.spot_max_length_px >> recipe.hair_kernel_radius
                  >> recipe.hair_min_aspect >> recipe.hair_max_width_px >> recipe.damage_min_gray
                  >> recipe.stain_min_chroma >> recipe.dark_close_radius;
        if (!input || (input >> std::ws).peek() != EOF ||
            recipe.spot_kernel_radius < 1 || recipe.spot_kernel_radius > 15 ||
            !(recipe.spot_max_aspect > 1 && recipe.spot_max_aspect <= 100) ||
            recipe.spot_max_length_px < 1 || recipe.spot_max_length_px > 10000 ||
            recipe.hair_kernel_radius < 1 || recipe.hair_kernel_radius > 15 ||
            !(recipe.hair_min_aspect >= 1 && recipe.hair_min_aspect <= 100) ||
            recipe.hair_max_width_px < 1 || recipe.hair_max_width_px > 10000 ||
            recipe.damage_min_gray < 1 || recipe.damage_min_gray > 255 ||
            !(recipe.stain_min_chroma >= 0 && recipe.stain_min_chroma <= 100) ||
            recipe.dark_close_radius < 0 || recipe.dark_close_radius > 5)
            throw std::runtime_error("Invalid detection options");
    }
    if (physical) {
        recipe.spot_mm = std::stod(physical[0]);
        recipe.hair_mm = std::stod(physical[1]);
        recipe.damage_mm2 = std::stod(physical[2]);
        recipe.delta_e = std::stod(physical[3]);
    }
    if (load_reference && args[5][0] && (recipe.has('d') || recipe.has('s'))) {
        auto reference = cv::imread(args[5], cv::IMREAD_UNCHANGED);
        if (!reference.empty() && !reference_size.empty() && reference.size() != reference_size)
            cv::resize(reference, reference, reference_size, 0, 0, cv::INTER_LINEAR);
        if (recipe.has('d')) recipe.reference_mask = silhouette(gray(reference));
        if (recipe.has('s')) set_color_reference(recipe, reference);
    }
    return recipe;
}

struct Fov {
    double width = 0, height = 0;
    bool valid() const { return width > 0 && height > 0 && std::isfinite(width) && std::isfinite(height); }
};

struct Placement {
    double x = 0, y = 0;
    int row = 0;
    bool cumulative = false;
    double frame_pitch = 0;
};

struct LocalImage {
    cv::Mat pixels;
    cv::Rect region;
};

constexpr double defect_frame_margin_mm = 5.0;

static cv::Rect expand_defect_box(cv::Rect box, cv::Size size, Fov fov, double margin_mm) {
    const cv::Rect frame({}, size);
    box &= frame;
    if (!fov.valid() || box.empty()) return box;
    const int x = cvCeil(std::min(double(size.width), margin_mm * size.width / fov.width));
    const int y = cvCeil(std::min(double(size.height), margin_mm * size.height / fov.height));
    return cv::Rect(box.x - x, box.y - y, box.width + 2 * x, box.height + 2 * y) & frame;
}

static cv::Rect defect_crop_region(const cv::Mat& image, const cv::Rect& box, Fov fov = {}) {
    const cv::Rect defect = box & cv::Rect(0, 0, image.cols, image.rows);
    if (image.empty() || defect.empty()) throw std::runtime_error("Invalid defect region");
    auto dimension = [&](int extent, int defect_size, double fov_mm) {
        const int expanded = cvCeil(defect_size * 1.5);
        const int minimum_mm = fov.valid() ? cvCeil(extent * 10.0 / fov_mm) : 0;
        return std::min(extent, std::max({defect_size, expanded, minimum_mm}));
    };
    const int width = dimension(image.cols, defect.width, fov.width);
    const int height = dimension(image.rows, defect.height, fov.height);
    const cv::Rect region(
        std::clamp(defect.x + defect.width / 2 - width / 2, 0, image.cols - width),
        std::clamp(defect.y + defect.height / 2 - height / 2, 0, image.rows - height), width, height);
    // Keep some image outside the annotation so the stroke fits in the crop.
    return region | expand_defect_box(defect, image.size(), fov, defect_frame_margin_mm + 1.0);
}

static cv::Mat crop_defect_pixels(const cv::Mat& image, const cv::Rect& region) {
    cv::Mat crop = image(region);
    const int longest = std::max(crop.cols, crop.rows);
    if (longest > 768) {
        const double scale = 768.0 / longest;
        cv::Mat reduced;
        cv::resize(crop, reduced, {std::max(1, cvRound(crop.cols * scale)),
                                   std::max(1, cvRound(crop.rows * scale))}, 0, 0, cv::INTER_AREA);
        crop = reduced;
    }
    return crop;
}

static LocalImage crop_defect(const cv::Mat& image, const cv::Rect& box, Fov fov = {}) {
    const auto region = defect_crop_region(image, box, fov);
    return {crop_defect_pixels(image, region), region};
}

struct Defect {
    const char* kind;
    cv::Rect box;
    int area;
    double length, width;
    cv::Mat crop;
    cv::Rect region;
    std::string filename;
    double measure_mm = 0, delta_e = 0;
};

static cv::Mat render_full_frame_result(const cv::Mat& image, const std::vector<Defect>& defects) {
    constexpr int max_dimension = 4096;
    const double scale = std::min(1.0, double(max_dimension) / std::max(image.cols, image.rows));
    cv::Mat reduced;
    if (scale < 1) cv::resize(image, reduced, {}, scale, scale, cv::INTER_AREA);
    else reduced = image;

    cv::Mat marked;
    if (reduced.channels() == 1) cv::cvtColor(reduced, marked, cv::COLOR_GRAY2BGR);
    else if (reduced.channels() == 4) cv::cvtColor(reduced, marked, cv::COLOR_BGRA2BGR);
    else marked = reduced.clone();

    for (const auto& defect : defects) {
        const cv::Rect box(cvRound(defect.box.x * scale), cvRound(defect.box.y * scale),
                           std::max(1, cvRound(defect.box.width * scale)),
                           std::max(1, cvRound(defect.box.height * scale)));
        cv::rectangle(marked, box, cv::Scalar(35, 35, 235), 2);
    }
    return marked;
}

struct DetectionTiming {
    CudaTimings cuda{};
    std::optional<CudaLabelTimings> labels;
    double host_input = 0, host_silhouette = 0, host_component_readback = 0;
    double host_geometry = 0, host_evidence_crop = 0, host_cuda_attempt = 0;
    double host_label_batch_wait = 0;
    bool first_frame = false;
};

class DetectionTimer {
public:
    explicit DetectionTimer(double* milliseconds) : milliseconds_(milliseconds) {
        if (milliseconds_) start_ = Clock::now();
    }
    ~DetectionTimer() {
        if (milliseconds_)
            *milliseconds_ += std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }

private:
    double* milliseconds_;
    Clock::time_point start_{};
};

struct SimulatedDefect {
    enum class Shape { original, circle };
    const char* kind;
    cv::Rect box;
    cv::Scalar value;
    double angle = 0;
    double curvature = 0;
    double length = 0;
    int outline_shape = 0;
    Shape shape = Shape::original;
};

struct TissueRoll;
struct SampleEvidence {
    std::shared_ptr<const TissueRoll> tissue;
    std::vector<SimulatedDefect> defects;
};
static cv::Mat render_sample_evidence(const SampleEvidence& sample, cv::Rect region, cv::Size size);

struct Inspection {
    struct Rejection {
        size_t count;
        double measured, limit;
        const char* comparison;
        cv::Rect box;
    };
    unsigned long index = 0;
    uint64_t frame = 0;
    uint64_t position_frame = 0;
    cv::Size size;
    Fov fov;
    Placement placement;
    std::optional<double> roll_y_mm;
    std::optional<int64_t> captured_at_ms;
    double elapsed_ms = 0;
    std::optional<double> capture_queue_wait_ms;
    std::optional<DetectionTiming> timing;
    const char* sample_kind = nullptr;
    const char* simulation_source = nullptr;
    std::vector<SimulatedDefect> simulated_defect{};
    std::optional<SampleEvidence> sample_evidence;
    std::vector<Defect> defects;
    bool detect_error = false;
    bool gpu_fallback_skipped = false;
    bool used_cuda = false;
    bool used_fast_blackhat = false;
    bool used_fused_fast_blackhat = false;
    bool used_fast_cpu_blackhat = false;
    bool used_batched_ccl = false;
    const char* cuda_fallback = nullptr;
    int spot_kernel_size = 0;
    bool evidence_error = false;
    size_t evidence_omitted = 0;
    bool evidence_limit_exceeded = false;
    cv::Mat full_frame_result;
    std::string full_frame_filename;
    std::shared_ptr<cv::Mat> frame_original;
    std::string frame_original_filename;
    char trial_defect = '\0';
    std::vector<std::pair<std::string, cv::Mat>> trial_stages;
    std::map<std::string, int> trial_mask_pixels;
    std::map<std::string, Rejection> trial_rejections;
    std::optional<double> trial_max_delta_e;
    std::optional<double> trial_otsu;
    size_t trial_candidates = 0;
};

static int cuda_device_count() {
#ifdef WITH_OPENCV_CUDA
    try {
        return std::max(0, cv::cuda::getCudaEnabledDeviceCount());
    } catch (const cv::Exception&) {
        return 0;
    }
#else
    return 0;
#endif
}

static bool cuda_requested() {
    if (engine_context && engine_context->cuda >= 0) return engine_context->cuda == 1;
    const char* mode = std::getenv("INSPECTION_OPENCV_CUDA");
    return !mode || std::string(mode) != "0";
}

static int experimental_spot_kernel_size() {
    static const int size = [] {
        const char* value = std::getenv("INSPECTION_SPOT_KERNEL");
        if (!value || !*value) return 0;
        const std::string option(value);
        if (option == "7") return 7;
        if (option == "9") return 9;
        if (option == "21") return 21;
        throw std::runtime_error("INSPECTION_SPOT_KERNEL must be 7, 9 or 21");
    }();
    return size;
}

static const cv::Mat& spot_blackhat_kernel(int size) {
    static const auto kernels = [] {
        std::array<cv::Mat, 16> result;
        for (int radius = 1; radius <= 15; ++radius) {
            const int width = 2 * radius + 1;
            result[radius] = cv::getStructuringElement(cv::MORPH_ELLIPSE, {width, width});
        }
        return result;
    }();
    return kernels[(size - 1) / 2];
}

static cv::Mat opencv_cpu_blackhat_mask(const cv::Mat& luma, const cv::Mat& kernel, int contrast,
                                      const ImageStageSink& stages = {}) {
    cv::Mat residual, mask;
    cv::morphologyEx(luma, residual, cv::MORPH_BLACKHAT, kernel);
    if (stages) stages("blackhat", residual);
    cv::threshold(residual, mask, contrast, 255, cv::THRESH_BINARY);
    return mask;
}

static cv::Mat dark_defect_mask(const cv::Mat& luma, const cv::Mat& kernel, int contrast, bool& used_fast,
                               const ImageStageSink& stages) {
    static const bool fast = [] {
        const char* value = std::getenv("INSPECTION_CPU_FAST_BLACKHAT");
        return !value || std::string(value) == "1";
    }();
    if ((engine_context ? engine_context->options.cpu_fast_blackhat.value_or(fast) : fast) && supports_fast_cpu_blackhat(luma, kernel.cols)) {
        used_fast = true;
        return fast_cpu_blackhat_mask(luma, kernel, contrast);
    }
    return opencv_cpu_blackhat_mask(luma, kernel, contrast, stages);
}

static std::vector<MaskComponent> cpu_components(const cv::Mat& mask, cv::Mat& labels) {
    cv::Mat stats, centers;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centers);
    std::vector<MaskComponent> components;
    components.reserve(count - 1);
    for (int i = 1; i < count; ++i) {
        const int* row = stats.ptr<int>(i);
        components.push_back({i, row[cv::CC_STAT_AREA], {row[0], row[1], row[2], row[3]}, 0});
    }
    return components;
}

static int default_max_evidence_images() {
    static const int value = [] {
        const char* text = std::getenv("INSPECTION_MAX_EVIDENCE_IMAGES");
        if (!text) return 10;
        char* end = nullptr;
        const long parsed = std::strtol(text, &end, 10);
        return end != text && *end == '\0' ? static_cast<int>(std::clamp(parsed, 1L, 1000L)) : 10;
    }();
    return value;
}

static bool default_save_full_frame_on_evidence_limit() {
    static const bool value = [] {
        const char* text = std::getenv("INSPECTION_SAVE_FULL_FRAME_ON_EVIDENCE_LIMIT");
        return text && std::string(text) == "1";
    }();
    return value;
}

static bool default_skip_on_gpu_fallback() {
    static const bool value = [] {
        const char* text = std::getenv("INSPECTION_SKIP_ON_GPU_FALLBACK");
        return text && std::string(text) == "1";
    }();
    return value;
}

static void inspect_frame(Inspection& result, const cv::Mat& image, const Recipe& recipe,
                          const cv::Mat& tissue_roi, CudaDetection* gpu) {
    if (image.empty() || image.depth() != CV_8U)
        throw std::runtime_error("Expected a nonempty 8-bit image");
    const bool needs_silhouette = (recipe.has('d') && !recipe.transmitted) || !tissue_roi.empty();
    const auto luma = !gpu || needs_silhouette ? gray(image) : cv::Mat{};
    const bool calibrated = result.fov.valid();
    if (!calibrated && ((recipe.has('b') && recipe.spot_mm > 0) ||
                        (recipe.has('h') && recipe.hair_mm > 0) ||
                        (recipe.has('d') && recipe.damage_mm2 > 0) ||
                        (recipe.has('s') && recipe.stain_area_mm2 > 0)))
        throw std::runtime_error("Physical thresholds require calibrated FOV width and height");
    const double x_mm = calibrated ? result.fov.width / image.cols : 0;
    const double y_mm = calibrated ? result.fov.height / image.rows : 0;
    const size_t max_evidence_images = static_cast<size_t>(engine_context
        ? engine_context->options.max_evidence_images.value_or(default_max_evidence_images())
        : default_max_evidence_images());
    const bool save_full_frame_on_limit = engine_context
        ? engine_context->options.save_full_frame_on_evidence_limit.value_or(default_save_full_frame_on_evidence_limit())
        : default_save_full_frame_on_evidence_limit();
    const bool gpu_evidence_crop = gpu && engine_context && engine_context->options.gpu_evidence_crop.value_or(false);
    const bool gpu_geometry = gpu && engine_context && engine_context->options.gpu_geometry.value_or(false);
    if (recipe.has('d') && !recipe.transmitted && recipe.reference_mask.size() != image.size())
        throw std::runtime_error("Damage reference size differs from image size");
    auto* timing = result.timing ? &*result.timing : nullptr;
    cv::Mat observed;
    // Only an explicit inspection ROI limits other detectors. Damage owns its reference silhouette.
    const bool dark = recipe.has('b') || recipe.has('h');
    const bool damage = recipe.has('d');
    const auto add_stage = [&](const char* name, const cv::Mat& pixels) {
        if (pixels.empty()) return;
        const double scale = std::min(1.0, 4096.0 / std::max(pixels.cols, pixels.rows));
        cv::Mat preview;
        if (scale < 1) cv::resize(pixels, preview, {std::max(1, cvRound(pixels.cols * scale)),
                                                  std::max(1, cvRound(pixels.rows * scale))}, 0, 0, cv::INTER_AREA);
        else preview = pixels.clone();
        if (preview.depth() == CV_32F) preview.convertTo(preview, CV_8U);
        result.trial_stages.emplace_back(name, std::move(preview));
    };
    const auto capture = [&](const char* name, const cv::Mat& pixels) {
        const std::string_view stage = name;
        if (stage == "delta-e") {
            double maximum = 0;
            cv::minMaxLoc(pixels, nullptr, &maximum);
            result.trial_max_delta_e = maximum;
            const cv::Mat chroma = pixels > 0;
            result.trial_mask_pixels["chroma-mask"] = cv::countNonZero(chroma);
            add_stage("chroma-mask", chroma);
        }
        if (stage == "threshold" || stage == "roi-filtered" || stage == "candidate-mask")
            result.trial_mask_pixels[name] = cv::countNonZero(pixels);
        add_stage(name, pixels);
    };
    const auto reject = [&](const char* parameter, double measured, const char* comparison, double limit,
                            const cv::Rect& box) {
        ++result.trial_rejections.try_emplace(parameter, Inspection::Rejection{0, measured, limit, comparison, box})
              .first->second.count;
    };
    const ImageStageSink stages = result.trial_defect ? ImageStageSink(capture) : ImageStageSink{};
    const ImageStageSink no_stages;
    const auto capture_components = [&](const std::vector<MaskComponent>& components) {
        result.trial_candidates = components.size();
        const auto& mask = result.trial_stages.back().second;
        cv::Mat preview;
        cv::cvtColor(mask, preview, cv::COLOR_GRAY2BGR);
        const double x = double(mask.cols) / image.cols, y = double(mask.rows) / image.rows;
        for (const auto& component : components) {
            const auto& box = component.box;
            cv::rectangle(preview, cv::Rect(cvRound(box.x * x), cvRound(box.y * y),
                                          std::max(1, cvRound(box.width * x)), std::max(1, cvRound(box.height * y))),
                          cv::Scalar(0, 180, 255), 1);
        }
        result.trial_stages.emplace_back("components", std::move(preview));
    };
    if (stages) {
        if (result.trial_defect == 's') {
            capture("input", image);
            capture("reference", recipe.color_reference_image);
        } else {
            capture("grayscale", luma.empty() ? gray(image) : luma);
        }
    }
    if (needs_silhouette) {
        const DetectionTimer timer(timing ? &timing->host_silhouette : nullptr);
        if (result.trial_defect == 'd' && !recipe.transmitted) {
            capture("reference-silhouette", recipe.reference_mask);
            observed = silhouette(luma, stages, &result.trial_otsu.emplace());
            capture("observed-silhouette", observed);
        } else observed = silhouette(luma);
    }
    struct DarkPass {
        int size;
        bool spots, hairs;
        CudaPhase phase;
    };
    std::array<DarkPass, 2> dark_passes{};
    size_t dark_count = 0;
    if (dark) {
        const bool spots = recipe.has('b'), hairs = recipe.has('h');
        const int spot_size = !spots ? 0 : recipe.spot_kernel_radius ?
            2 * recipe.spot_kernel_radius + 1 : !hairs ? experimental_spot_kernel_size() : 0;
        result.spot_kernel_size = spot_size;
        const int hair_size = 2 * recipe.hair_kernel_radius + 1;
        const int effective_spot_size = spot_size ? spot_size : 21;
        if (spots && hairs && effective_spot_size != hair_size) {
            dark_passes[dark_count++] = {effective_spot_size, true, false, CudaPhase::dark_ccl};
            dark_passes[dark_count++] = {hair_size, false, true, CudaPhase::hair_ccl};
        } else {
            dark_passes[dark_count++] = {spots ? effective_spot_size : hair_size, spots, hairs, CudaPhase::dark_ccl};
        }
    }
#ifdef WITH_OPENCV_CUDA
    const cv::cuda::GpuMat* gpu_luma = nullptr;
    if (gpu && (dark || damage)) {
        const DetectionTimer timer(timing ? &timing->host_input : nullptr);
        gpu_luma = &gpu->gray(image);
    }
    const auto dark_mask = [&](const cv::Mat& kernel, const DarkPass& pass) -> const cv::cuda::GpuMat& {
        const bool trace = (pass.spots && result.trial_defect == 'b') || (pass.hairs && result.trial_defect == 'h');
        return gpu->dark(*gpu_luma, kernel, tissue_roi, observed, recipe.contrast,
                         recipe.dark_close_radius, pass.phase == CudaPhase::hair_ccl, trace ? stages : no_stages);
    };
    const auto damage_mask = [&]() -> const cv::cuda::GpuMat& {
        return gpu->damage(*gpu_luma, recipe.reference_mask, observed, recipe.transmitted, recipe.damage_min_gray,
                           result.trial_defect == 'd' ? stages : no_stages);
    };
    static const bool batch_enabled = [] {
        const char* value = std::getenv("INSPECTION_BATCH_CCL");
        return value && std::string(value) == "1";
    }();
    static const bool batch_component_masks_enabled = [] {
        const char* value = std::getenv("INSPECTION_BATCH_COMPONENT_MASKS");
        return value && std::string(value) == "1";
    }();
    // Reference paths can submit additional pinned uploads between labels.
    // Keep their original synchronization until those buffers are batched too.
    const bool use_batch = engine_context ? engine_context->options.batch_ccl.value_or(batch_enabled) : batch_enabled;
    const bool use_batch_component_masks = engine_context
        ? engine_context->options.batch_component_masks.value_or(batch_component_masks_enabled)
        : batch_component_masks_enabled;
    const bool batch = use_batch && gpu && dark_count + damage > 1 &&
                       tissue_roi.empty() && !recipe.has('s') && (!damage || recipe.transmitted);
    if (batch) {
        for (size_t i = 0; i < dark_count; ++i) {
            const auto& pass = dark_passes[i];
            gpu->enqueue_labels(dark_mask(spot_blackhat_kernel(pass.size), pass), pass.phase, true);
        }
        if (damage) gpu->enqueue_labels(damage_mask(), CudaPhase::damage_ccl, true);
        gpu->finish_label_batch();
        result.used_batched_ccl = true;
    }
#endif
    constexpr size_t crop_budget = 16 * 1024 * 1024;
    size_t crop_bytes = 0;
    size_t evidence_images = 0;
    std::vector<size_t> pending_gpu_crops;
    auto record = [&](const char* kind, cv::Rect box, int area, double length, double width,
                      double measured_mm = 0, double delta = 0) {
        const DetectionTimer timer(timing ? &timing->host_evidence_crop : nullptr);
        const auto region = defect_crop_region(image, box, result.fov);
        Defect defect{kind, box, area, length, width, {}, region, {}, measured_mm, delta};
        if (evidence_images >= max_evidence_images) {
            ++result.evidence_omitted;
            result.evidence_limit_exceeded = true;
        } else {
            const int longest = std::max(region.width, region.height);
            const double scale = longest > 768 ? 768.0 / longest : 1.0;
            const size_t output_width = std::max(1, cvRound(region.width * scale));
            const size_t output_height = std::max(1, cvRound(region.height * scale));
            const size_t bytes = output_width * output_height * image.elemSize();
            if (bytes <= crop_budget - crop_bytes) {
                if (gpu_evidence_crop) {
                    pending_gpu_crops.push_back(result.defects.size());
                } else {
                    const auto crop = crop_defect_pixels(image, region);
                    defect.crop = crop.clone();
                }
                crop_bytes += bytes;
                ++evidence_images;
            } else {
                ++result.evidence_omitted;
            }
        }
        result.defects.push_back(std::move(defect));
    };
    for (size_t index = 0; index < dark_count; ++index) {
        const auto& pass = dark_passes[index];
        const auto& kernel = spot_blackhat_kernel(pass.size);
        const bool spots = pass.spots, hairs = pass.hairs;
        const bool trace = (spots && result.trial_defect == 'b') || (hairs && result.trial_defect == 'h');
        cv::Mat labels;
        std::vector<MaskComponent> components;
#ifdef WITH_OPENCV_CUDA
        if (gpu) {
            components = batch ? gpu->read_labels(pass.phase, true)
                               : gpu->label(dark_mask(kernel, pass), pass.phase);
        }
        else
#endif
        {
            cv::Mat mask = dark_defect_mask(luma, kernel, recipe.contrast, result.used_fast_cpu_blackhat,
                                           trace ? stages : no_stages);
            if (trace && (!tissue_roi.empty() || recipe.dark_close_radius)) capture("threshold", mask);
            if (!tissue_roi.empty()) {
                cv::Mat common, interior;
                cv::bitwise_and(tissue_roi, observed, common);
                cv::erode(common, interior, kernel);
                cv::bitwise_and(mask, interior, mask);
                if (trace && recipe.dark_close_radius) capture("roi-filtered", mask);
            }
            if (recipe.dark_close_radius)
                cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, spot_blackhat_kernel(2 * recipe.dark_close_radius + 1));
            if (trace) capture("candidate-mask", mask);
            components = cpu_components(mask, labels);
        }
        if (trace) capture_components(components);

        std::vector<MaskComponent> geometry_components;
        for (size_t component_index = 0; component_index < components.size(); ++component_index) {
            const auto& component = components[component_index];
            const double diameter = 2 * std::sqrt(component.area * x_mm * y_mm / CV_PI);
            const bool spot_candidate = spots &&
                (recipe.spot_mm > 0 ? diameter >= recipe.spot_mm : component.area >= recipe.min_area);
            const double max_length = 1 + (component.area - 1) * std::sqrt(2.0);
            const bool hair_candidate = hairs && max_length >= recipe.hair_min_aspect &&
                (recipe.hair_mm > 0 || max_length >= recipe.hair_length);
            if (spot_candidate || hair_candidate) {
                geometry_components.push_back(component);
            }
        }
        std::vector<cv::Mat> batched_component_masks;
        bool component_masks_batched = false;
        std::vector<std::vector<cv::Point>> batched_component_points;
        bool component_points_batched = false;
#ifdef WITH_OPENCV_CUDA
        if (gpu && gpu_geometry && !geometry_components.empty()) {
            const DetectionTimer timer(timing ? &timing->host_component_readback : nullptr);
            component_points_batched = gpu->component_points(geometry_components, pass.phase, batch,
                                                             batched_component_points);
        }
        if (gpu && !component_points_batched && use_batch_component_masks && !geometry_components.empty()) {
            const DetectionTimer timer(timing ? &timing->host_component_readback : nullptr);
            component_masks_batched = gpu->component_masks(geometry_components, pass.phase, batch,
                                                           batched_component_masks);
        }
#endif
        size_t geometry_index = 0;
        for (const auto& component : components) {
            const auto& box = component.box;
            const int area = component.area;
            const double diameter = 2 * std::sqrt(area * x_mm * y_mm / CV_PI);
            const bool spot_candidate = spots &&
                (recipe.spot_mm > 0 ? diameter >= recipe.spot_mm : area >= recipe.min_area);
            // A curved 8-connected strand can be longer than its box diagonal.
            const double max_length = 1 + (area - 1) * std::sqrt(2.0);
            const bool hair_candidate = hairs && max_length >= recipe.hair_min_aspect &&
                (recipe.hair_mm > 0 || max_length >= recipe.hair_length);
            if (trace && result.trial_defect == 'b' && !spot_candidate) {
                if (recipe.spot_mm > 0) reject("spot_mm", diameter, ">=", recipe.spot_mm, box);
                else reject("min_area", area, ">=", recipe.min_area, box);
            }
            if (trace && result.trial_defect == 'h' && !spot_candidate && !hair_candidate) {
                if (max_length < recipe.hair_min_aspect)
                    reject("hair_aspect_bound", max_length, ">=", recipe.hair_min_aspect, box);
                else reject("hair_length_bound", max_length, ">=", recipe.hair_length, box);
            }
            if (!spot_candidate && !hair_candidate) continue;
            std::vector<cv::Point> points;
            cv::Mat component_pixels;
            if (component_points_batched) {
                points = std::move(batched_component_points[geometry_index]);
            }
#ifdef WITH_OPENCV_CUDA
            if (gpu && !component_points_batched) {
                if (component_masks_batched) component_pixels = batched_component_masks[geometry_index];
                else {
                    const DetectionTimer timer(timing ? &timing->host_component_readback : nullptr);
                    component_pixels = gpu->component_mask(component, pass.phase, batch);
                }
            }
            else
#endif
            if (!gpu && !component_points_batched) component_pixels = labels(box) == component.label;
            ++geometry_index;
            const DetectionTimer timer(timing ? &timing->host_geometry : nullptr);
            if (!component_points_batched) cv::findNonZero(component_pixels, points);
            const auto rect = cv::minAreaRect(points);
            const double length = std::max(rect.size.width, rect.size.height) + 1;
            const double width = std::min(rect.size.width, rect.size.height) + 1;
            double hair_length = length, hair_width = width, curved_mm = 0;
            if (hair_candidate && (length < recipe.hair_min_aspect * width || width > recipe.hair_max_width_px)
                && area < 0.35 * length * width) {
                if (component_pixels.empty()) {
                    component_pixels = cv::Mat::zeros(box.size(), CV_8U);
                    for (const auto& point : points) component_pixels.at<uchar>(point) = 255;
                }
                std::vector<std::vector<cv::Point>> contours;
                cv::findContours(component_pixels, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                if (contours.size() == 1 && contours.front().size() > 1) {
                    // Both edges follow a thin strand. Half their perimeter estimates its arc length.
                    const auto& contour = contours.front();
                    hair_length = 1 + cv::arcLength(contour, true) / 2;
                    hair_width = std::max(1.0, area / hair_length);
                    if (calibrated) {
                        auto previous = contour.back();
                        for (const auto& point : contour) {
                            curved_mm += 0.5 * std::hypot((point.x - previous.x) * x_mm,
                                                         (point.y - previous.y) * y_mm);
                            previous = point;
                        }
                    }
                }
            }
            const bool hair_shape = hairs && hair_length >= recipe.hair_min_aspect * hair_width &&
                hair_width <= recipe.hair_max_width_px;
            if (trace && result.trial_defect == 'h' && !hair_shape) {
                if (hair_length < recipe.hair_min_aspect * hair_width)
                    reject("hair_min_aspect", hair_length / hair_width, ">=", recipe.hair_min_aspect, box);
                else reject("hair_max_width_px", hair_width, "<=", recipe.hair_max_width_px, box);
            }
            if (trace && result.trial_defect == 'b' && spot_candidate) {
                if (hair_shape) reject("hair_shape", hair_length / hair_width, ">=", recipe.hair_min_aspect, box);
                else if (length >= recipe.spot_max_aspect * width)
                    reject("spot_max_aspect", length / width, "<", recipe.spot_max_aspect, box);
                else if (recipe.spot_mm <= 0 && length > recipe.spot_max_length_px)
                    reject("spot_max_length_px", length, "<=", recipe.spot_max_length_px, box);
            }
            if (hair_shape) {
                double measured = curved_mm;
                if (calibrated && curved_mm == 0) {
                    std::vector<cv::Point2f> physical;
                    physical.reserve(points.size());
                    for (const auto& point : points)
                        physical.emplace_back(point.x * x_mm, point.y * y_mm);
                    const auto dimensions = cv::minAreaRect(physical).size;
                    measured = std::max(dimensions.width, dimensions.height);
                }
                if (recipe.hair_mm > 0 ? measured >= recipe.hair_mm : hair_length >= recipe.hair_length)
                    record("hair", box, area, hair_length, hair_width, measured);
                else if (trace && result.trial_defect == 'h') {
                    if (recipe.hair_mm > 0) reject("hair_mm", measured, ">=", recipe.hair_mm, box);
                    else reject("hair_length", hair_length, ">=", recipe.hair_length, box);
                }
            } else if (length < recipe.spot_max_aspect * width &&
                       (recipe.spot_mm > 0 || length <= recipe.spot_max_length_px)) {
                if (spot_candidate)
                    record("black_spot", box, area, length, width, diameter);
            }
        }
    }
    if (damage) {
        std::vector<MaskComponent> components;
#ifdef WITH_OPENCV_CUDA
        if (gpu) components = batch ? gpu->read_labels(CudaPhase::damage_ccl, true)
                                    : gpu->label(damage_mask(), CudaPhase::damage_ccl);
        else
#endif
        {
            cv::Mat outside, missing, labels;
            if (recipe.transmitted) missing = luma >= recipe.damage_min_gray;
            else {
                cv::bitwise_not(observed, outside);
                cv::bitwise_and(outside, recipe.reference_mask, missing);
            }
            if (result.trial_defect == 'd') capture("candidate-mask", missing);
            components = cpu_components(missing, labels);
        }
        if (result.trial_defect == 'd') capture_components(components);
        for (const auto& component : components) {
            const auto& box = component.box;
            const double area = component.area * x_mm * y_mm;
            if (recipe.damage_mm2 > 0 ? area >= recipe.damage_mm2 : component.area >= recipe.damage_area)
                record("damage", box, component.area, std::max(box.width, box.height),
                       std::min(box.width, box.height), area);
            else if (result.trial_defect == 'd') {
                if (recipe.damage_mm2 > 0) reject("damage_mm2", area, ">=", recipe.damage_mm2, box);
                else reject("damage_area", component.area, ">=", recipe.damage_area, box);
            }
        }
    }
    if (recipe.has('s')) {
        if (recipe.color_reference.size() != image.size())
            throw std::runtime_error("Color reference size differs from image size");
        cv::Mat delta, labels;
        std::vector<MaskComponent> components;
#ifdef WITH_OPENCV_CUDA
        if (gpu) components = gpu->label(gpu->stain(image, recipe.color_reference_image, tissue_roi,
                                                    recipe.delta_e, recipe.stain_min_chroma,
                                                    result.trial_defect == 's' ? stages : no_stages),
                                         CudaPhase::stain_ccl);
        else
#endif
        {
            const cv::Mat difference = lab(image) - recipe.color_reference;
            delta.create(image.size(), CV_32F);
            for (int y = 0; y < image.rows; ++y) {
                const auto* diff = difference.ptr<cv::Vec3f>(y);
                auto* row = delta.ptr<float>(y);
                for (int x = 0; x < image.cols; ++x) {
                    const auto& v = diff[x];
                    const double chroma = v[1] * v[1] + v[2] * v[2];
                    row[x] = chroma > recipe.stain_min_chroma * recipe.stain_min_chroma ? std::sqrt(v.dot(v)) : 0;
                }
            }
            cv::Mat mask = delta >= recipe.delta_e;
            if (result.trial_defect == 's') {
                capture("delta-e", delta);
                if (!tissue_roi.empty()) capture("threshold", mask);
            }
            if (!tissue_roi.empty()) cv::bitwise_and(mask, tissue_roi, mask);
            if (result.trial_defect == 's') capture("candidate-mask", mask);
            components = cpu_components(mask, labels);
        }
        if (result.trial_defect == 's') capture_components(components);
        for (const auto& component : components) {
            const auto& box = component.box;
            const double area_mm2 = component.area * x_mm * y_mm;
            if (area_mm2 < recipe.stain_area_mm2) {
                if (result.trial_defect == 's')
                    reject("stain_area_mm2", area_mm2, ">=", recipe.stain_area_mm2, box);
                continue;
            }
            double maximum = component.maximum;
            if (!gpu) cv::minMaxLoc(delta(box), nullptr, &maximum, nullptr, nullptr, labels(box) == component.label);
            record("color_stain", box, component.area, std::max(box.width, box.height),
                   std::min(box.width, box.height), area_mm2, maximum);
        }
    }
#ifdef WITH_OPENCV_CUDA
    if (gpu && !pending_gpu_crops.empty()) {
        std::vector<cv::Rect> regions;
        regions.reserve(pending_gpu_crops.size());
        for (const auto index : pending_gpu_crops) regions.push_back(result.defects[index].region);
        std::vector<cv::Mat> crops;
        const DetectionTimer timer(timing ? &timing->host_evidence_crop : nullptr);
        gpu->crop_evidence(regions, crops);
        for (size_t i = 0; i < pending_gpu_crops.size(); ++i) {
            auto& defect = result.defects[pending_gpu_crops[i]];
            defect.crop = std::move(crops[i]);
        }
    }
#endif
    if (result.evidence_limit_exceeded && save_full_frame_on_limit) {
        const DetectionTimer timer(timing ? &timing->host_evidence_crop : nullptr);
        result.full_frame_result = render_full_frame_result(image, result.defects);
    }
}

static void inspect(Inspection& result, const cv::Mat& image, const Recipe& recipe,
                           const cv::Mat& tissue_roi = {}, bool warmup = false) {
    const auto start = Clock::now();
    result.used_cuda = false;
    result.used_fast_blackhat = false;
    result.used_fast_cpu_blackhat = false;
    result.used_batched_ccl = false;
    result.gpu_fallback_skipped = false;
    result.evidence_limit_exceeded = false;
    result.full_frame_result.release();
    result.full_frame_filename.clear();
    result.cuda_fallback = nullptr;
    static const bool default_profile = [] {
        const char* value = std::getenv("INSPECTION_PROFILE");
        return value && std::string(value) == "1";
    }();
    const bool profile = engine_context ? engine_context->options.profile.value_or(default_profile) : default_profile;
    if (profile) {
        thread_local bool first_frame = true;
        result.timing.emplace().first_frame = !warmup && first_frame;
        if (!warmup) first_frame = false;
    }
#ifdef WITH_OPENCV_CUDA
    static const bool default_profile_labels = [] {
        const char* value = std::getenv("INSPECTION_PROFILE_CCL");
        return value && std::string(value) == "1";
    }();
    const bool profile_labels = engine_context ? engine_context->options.profile_ccl.value_or(default_profile_labels)
                                               : default_profile_labels;
    thread_local const bool requested = cuda_requested();
    thread_local const bool available = requested && cuda_device_count() > 0;
    thread_local bool enabled = available;
    if (requested && !available) result.cuda_fallback = "device_unavailable";
    else if (available && !enabled) result.cuda_fallback = "detector_disabled";
    else if (enabled && image.isSubmatrix()) result.cuda_fallback = "submatrix";
    if (enabled && !image.isSubmatrix()) {
        const DetectionTimer timer(result.timing ? &result.timing->host_cuda_attempt : nullptr);
        try {
            thread_local CudaDetection gpu;
            if (result.timing && profile_labels) result.timing->labels.emplace();
            gpu.begin_profile(profile, profile_labels);
            try {
                inspect_frame(result, image, recipe, tissue_roi, &gpu);
                if (warmup) gpu.drain();
                if (result.timing) {
                    auto& timing = *result.timing;
                    gpu.read_profile(timing.cuda, timing.labels ? &*timing.labels : nullptr);
                    timing.host_label_batch_wait = gpu.batch_wait_ms();
                }
                result.used_fast_blackhat = gpu.used_fast_blackhat();
                result.used_fused_fast_blackhat = gpu.used_fused_fast_blackhat();
            } catch (...) {
                gpu.drain();
                throw;
            }
            result.used_cuda = true;
        } catch (const CudaFrameFallback& fallback) {
            result.cuda_fallback = fallback.reason;
        } catch (const cv::Exception& error) {
            if (warmup) throw;
            enabled = false;
            result.cuda_fallback = "opencv_error";
            std::cerr << "OpenCV CUDA failed; using CPU for this detector: " << error.what() << '\n';
        }
    }
#else
    if (cuda_requested()) result.cuda_fallback = "not_built";
#endif
    const bool skip_on_fallback = engine_context
        ? engine_context->options.skip_on_fallback.value_or(default_skip_on_gpu_fallback())
        : default_skip_on_gpu_fallback();
    if (!result.used_cuda && !warmup && cuda_requested() && result.cuda_fallback && skip_on_fallback) {
        result.trial_stages.clear();
        result.defects.clear();
        result.evidence_omitted = 0;
        result.evidence_limit_exceeded = false;
        result.full_frame_result.release();
        result.used_batched_ccl = false;
        result.gpu_fallback_skipped = true;
        result.detect_error = true;
    } else if (!result.used_cuda && (!warmup || !cuda_requested())) {
        result.trial_stages.clear();
        result.trial_mask_pixels.clear();
        result.trial_rejections.clear();
        result.trial_max_delta_e.reset();
        result.trial_otsu.reset();
        result.trial_candidates = 0;
        result.defects.clear();
        result.evidence_omitted = 0;
        result.evidence_limit_exceeded = false;
        result.full_frame_result.release();
        inspect_frame(result, image, recipe, tissue_roi, nullptr);
    }
    result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void write_inspection(Inspection& result, const fs::path& output) {
    auto write = [&](const cv::Mat& image, const std::string& name, const std::string& extension = ".jpg",
                     const std::vector<int>& params = {}) -> std::string {
        const auto pending = output / (name + ".tmp" + extension);
        try {
            if (!cv::imwrite(pending.string(), image, params)) throw std::runtime_error("Cannot write inspection image");
            fs::rename(pending, output / (name + extension));
            return name + extension;
        } catch (const std::exception& error) {
            result.evidence_error = true;
            std::error_code ignored;
            fs::remove(pending, ignored);
            std::cerr << error.what() << '\n';
            return {};
        }
    };
    for (size_t i = 0; i < result.defects.size(); ++i) {
        auto& defect = result.defects[i];
        if (defect.crop.empty()) continue;
        const std::string stem = std::to_string(result.index) + "-" + std::to_string(i);
        cv::Mat crop = defect.crop;
        if (result.sample_evidence) {
            try {
                crop = render_sample_evidence(*result.sample_evidence, defect.region, crop.size());
            } catch (const cv::Exception& error) {
                result.evidence_error = true;
                std::cerr << error.what() << '\n';
                continue;
            }
        }
        cv::Mat marked;
        if (crop.channels() == 1) cv::cvtColor(crop, marked, cv::COLOR_GRAY2BGR);
        else if (crop.channels() == 4) cv::cvtColor(crop, marked, cv::COLOR_BGRA2BGR);
        else marked = crop.clone();
        const auto overlap = expand_defect_box(defect.box, result.size, result.fov, defect_frame_margin_mm) & defect.region;
        const double sx = double(marked.cols) / defect.region.width;
        const double sy = double(marked.rows) / defect.region.height;
        const double x0 = (overlap.x - defect.region.x) * sx;
        const double y0 = (overlap.y - defect.region.y) * sy;
        const double x1 = (overlap.br().x - defect.region.x) * sx;
        const double y1 = (overlap.br().y - defect.region.y) * sy;
        // OpenCV centers the two-pixel stroke on the rectangle. Draw it outside
        // the measured clearance and round outward when mapping to the JPEG.
        const bool calibrated = result.fov.valid();
        const int left = std::clamp(calibrated ? cvFloor(x0) - 2 : cvRound(x0), 0, marked.cols - 1);
        const int top = std::clamp(calibrated ? cvFloor(y0) - 2 : cvRound(y0), 0, marked.rows - 1);
        const int right = std::clamp(calibrated ? cvCeil(x1) + 1 : cvRound(x1) - 1, left, marked.cols - 1);
        const int bottom = std::clamp(calibrated ? cvCeil(y1) + 1 : cvRound(y1) - 1, top, marked.rows - 1);
        cv::rectangle(marked, cv::Point(left, top), cv::Point(right, bottom), cv::Scalar(35, 35, 235), 2);
        defect.filename = write(marked, stem);
    }
    if (!result.full_frame_result.empty())
        result.full_frame_filename = write(result.full_frame_result,
                                           std::to_string(result.index) + "-full-frame");
    if (result.frame_original)
        result.frame_original_filename = write(*result.frame_original, std::to_string(result.index) +
                                               (result.defects.empty() ? "-ok-original" : "-ng-original"),
                                            ".png", {cv::IMWRITE_PNG_COMPRESSION, 1});
}

static void publish_inspection(const Inspection& result) {
    const char* verdict = result.detect_error ? "INCOMPLETE" : (result.defects.empty() ? "OK" : "NG");
    std::ostringstream json;
    json << std::setprecision(10) << "{\"verdict\":\"" << verdict << "\",\"frame\":" << result.frame
         << ",\"width\":" << result.size.width << ",\"height\":" << result.size.height
         << ",\"elapsed_ms\":" << result.elapsed_ms;
    if (result.capture_queue_wait_ms)
        json << ",\"capture_queue_wait_ms\":" << *result.capture_queue_wait_ms;
    if (result.placement.row) {
        json << ",\"station_row\":" << result.placement.row
             << ",\"position_scope\":\"" << (result.roll_y_mm ? "host_estimate" : result.placement.cumulative ?
                 (result.placement.frame_pitch > 0 ? "shared_roll" :
                  (result.sample_kind ? "simulation_session" : "continuous_session")) : "frame") << '"';
    }
    if (result.roll_y_mm)
        json << ",\"roll_y_mm\":" << *result.roll_y_mm;
    else if (result.placement.frame_pitch > 0)
        json << ",\"roll_y_mm\":" << result.placement.y + result.position_frame * result.placement.frame_pitch;
    if (result.captured_at_ms)
        json << ",\"captured_at_ms\":" << *result.captured_at_ms;
    if (result.sample_kind) json << ",\"sample_kind\":\"" << result.sample_kind << '"';
    if (result.simulation_source) json << ",\"simulation_source\":\"" << result.simulation_source << '"';
    if (result.simulation_source) {
        json << ",\"simulated_defects\":[";
        for (size_t i = 0; i < result.simulated_defect.size(); ++i) {
            if (i) json << ',';
            const auto& item = result.simulated_defect[i];
            json << "{\"type\":\"" << item.kind << "\",\"x\":" << item.box.x << ",\"y\":" << item.box.y
                 << ",\"width\":" << item.box.width << ",\"height\":" << item.box.height << '}';
        }
        json << ']';
    }
    const char* backend = result.gpu_fallback_skipped ? "gpu_skipped" : result.used_cuda ? "gpu" : "cpu";
    json << ",\"detection_backend\":\"" << backend << '"';
    if (result.used_fast_blackhat) json << ",\"fast_blackhat\":true";
    if (result.used_fused_fast_blackhat) json << ",\"fused_fast_blackhat\":true";
    if (result.used_fast_cpu_blackhat) json << ",\"fast_cpu_blackhat\":true";
    if (result.used_cuda && result.used_batched_ccl) json << ",\"batched_ccl\":true";
    if (result.cuda_fallback) json << ",\"cuda_fallback\":\"" << result.cuda_fallback << '"';
    if (result.spot_kernel_size) json << ",\"spot_kernel_size\":" << result.spot_kernel_size;
    if (result.timing) {
        const auto& timing = *result.timing;
        json << ",\"timing_ms\":{\"first_frame\":" << (timing.first_frame ? "true" : "false")
             << ",\"host_cuda_attempt\":" << timing.host_cuda_attempt
             << ",\"host_input\":" << timing.host_input
             << ",\"host_silhouette\":" << timing.host_silhouette
             << ",\"host_component_readback\":" << timing.host_component_readback
             << ",\"host_geometry\":" << timing.host_geometry
             << ",\"host_evidence_crop\":" << timing.host_evidence_crop;
        if (result.used_cuda) {
            for (size_t i = 0; i < timing.cuda.size(); ++i)
                json << ",\"" << cuda_phase_names[i] << "\":" << timing.cuda[i];
            if (timing.labels) {
                json << ",\"host_label_batch_wait\":" << timing.host_label_batch_wait;
                for (size_t i = 0; i < timing.labels->size(); ++i) {
                    const char* name = cuda_label_names[i];
                    const auto& label = (*timing.labels)[i];
                    json << ",\"gpu_" << name << "_ccl_label\":" << label.label
                         << ",\"gpu_" << name << "_ccl_summarize\":" << label.summarize
                         << ",\"gpu_" << name << "_ccl_readback\":" << label.readback
                         << ",\"host_" << name << "_ccl_wait\":" << label.wait;
                }
            }
        }
        json << '}';
    }
    if (result.gpu_fallback_skipped)
        json << ",\"reason\":\"gpu_fallback_skipped\",\"gpu_fallback_skipped\":true,\"alert\":\"GPU 回退后跳过当前帧，当前帧未检\"";
    else if (result.detect_error) json << ",\"reason\":\"detection_failed\"";
    if (result.evidence_error) json << ",\"evidence_error\":true";
    if (result.evidence_omitted) json << ",\"evidence_omitted\":" << result.evidence_omitted;
    if (result.evidence_limit_exceeded) json << ",\"evidence_limit_exceeded\":true";
    if (!result.full_frame_filename.empty())
        json << ",\"full_frame_image\":\"" << result.full_frame_filename << '"';
    if (!result.frame_original_filename.empty())
        json << (result.defects.empty() ? ",\"ok_original_image\":\"" : ",\"ng_original_image\":\"")
             << result.frame_original_filename << '"';
    if (!result.trial_stages.empty()) {
        json << ",\"stages\":[";
        for (size_t i = 0; i < result.trial_stages.size(); ++i)
            json << (i ? "," : "") << '"' << result.trial_stages[i].first << '"';
        json << ']';
        json << ",\"diagnostic\":{\"candidates\":" << result.trial_candidates << ",\"mask_pixels\":{";
        const char* separator = "";
        for (const auto& [stage, count] : result.trial_mask_pixels) {
            json << separator << '"' << stage << "\":" << count;
            separator = ",";
        }
        json << "},\"rejections\":[";
        separator = "";
        for (const auto& [parameter, rejection] : result.trial_rejections) {
            const auto& [count, measured, limit, comparison, box] = rejection;
            json << separator << "{\"parameter\":\"" << parameter << "\",\"count\":" << count
                 << ",\"measured\":" << measured << ",\"limit\":" << limit << ",\"comparison\":\"" << comparison
                 << "\",\"box\":[" << box.x << ',' << box.y << ',' << box.width << ',' << box.height << "]}";
            separator = ",";
        }
        json << ']';
        if (result.trial_max_delta_e) json << ",\"max_delta_e\":" << *result.trial_max_delta_e;
        if (result.trial_otsu) json << ",\"otsu_threshold\":" << *result.trial_otsu;
        json << '}';
    }
    json << ",\"defects\":[";
    for (size_t i = 0; i < result.defects.size(); ++i) {
        const auto& d = result.defects[i];
        json << (i ? "," : "") << "{\"type\":\"" << d.kind << "\",\"x\":" << d.box.x
             << ",\"y\":" << d.box.y << ",\"width\":" << d.box.width << ",\"height\":" << d.box.height
             << ",\"area\":" << d.area << ",\"length_px\":" << d.length << ",\"width_px\":" << d.width
             << ",\"image\":\"" << d.filename << '"';
        if (d.delta_e > 0) json << ",\"delta_e\":" << d.delta_e;
        if (d.measure_mm > 0) {
            const std::string kind = d.kind;
            const char* unit = (kind == "damage" || kind == "color_stain") ? "area_mm2" : (kind == "hair" ? "length_mm" : "diameter_mm");
            json << ",\"" << unit << "\":" << d.measure_mm;
        }
        if (result.fov.valid()) {
            const double x_scale = result.fov.width / result.size.width;
            const double y_scale = result.fov.height / result.size.height;
            const double x = (d.box.x + d.box.width / 2.0) * x_scale;
            const double y = (d.box.y + d.box.height / 2.0) * y_scale;
            json << ",\"center_mm\":[" << x << ',' << y << ']'
                 << ",\"crop_mm\":[" << d.region.width * x_scale << ',' << d.region.height * y_scale << ']';
            if (result.placement.row) {
                json << ",\"cross_mm\":" << result.placement.x + x;
                if (result.roll_y_mm)
                    json << ",\"longitudinal_mm\":" << *result.roll_y_mm + y;
                else if (result.placement.cumulative)
                    json << ",\"longitudinal_mm\":"
                         << result.placement.y + result.position_frame * (result.placement.frame_pitch > 0 ? result.placement.frame_pitch : result.fov.height) + y;
            }
        }
        json << '}';
    }
    json << "]}";
    send_result(json.str());
}

struct PipelineCounters {
    std::atomic<uint64_t> received{0}, frame_gaps{0}, incomplete{0}, lost_packets{0}, sdk_errors{0};
    std::atomic<uint64_t> pool_drops{0}, capture_drops{0}, convert_errors{0};
    std::atomic<uint64_t> detected{0}, detection_errors{0}, gpu_fallback_drops{0}, writer_drops{0}, evidence_omitted{0};
    std::atomic<uint64_t> output{0}, write_errors{0};
};

struct CapturedFrame {
    std::shared_ptr<cv::Mat> image;
    unsigned long index;
    uint64_t frame;
    const char* sample_kind;
    uint64_t position_frame = 0;
    std::optional<double> roll_y_mm = std::nullopt;
    std::optional<int64_t> captured_at_ms = std::nullopt;
    const char* simulation_source = nullptr;
    std::vector<SimulatedDefect> simulated_defect{};
    std::optional<SampleEvidence> sample_evidence = std::nullopt;
    Clock::time_point queued_at = Clock::now();
};

class Workers {
public:
    static constexpr size_t limit = 4;

    template<class Work>
    void resize(size_t count, Work work) {
        if (count < 1 || count > limit) throw std::runtime_error("Invalid worker count");
        for (size_t i = count; i < size_; ++i) slots_[i].retiring = true;
        while (size_ > count) slots_[--size_].thread.join();
        while (size_ < count) {
            auto& slot = slots_[size_];
            slot.retiring = false;
            slot.thread = std::thread(work, size_, std::cref(slot.retiring));
            ++size_;
        }
    }

    void join() {
        while (size_) slots_[--size_].thread.join();
    }

    void stop() {
        for (auto& slot : slots_) slot.retiring = true;
        join();
    }

    ~Workers() { stop(); }

private:
    struct Slot {
        std::atomic_bool retiring{false};
        std::thread thread;
    };
    std::array<Slot, limit> slots_;
    size_t size_ = 0;
};

class Pipeline {
public:
    Pipeline(const Recipe& recipe, const fs::path& destination, Fov fov, cv::Mat mask = {}, Placement placement = {},
             int detect_delay = 0, int write_delay = 0, int detectors = 1, int writers = 1, cv::Mat warmup = {})
        : recipe_(recipe), destination_(destination), mask_(std::move(mask)), fov_(fov), placement_(placement),
          detect_delay_(detect_delay), write_delay_(write_delay), warmup_image_(std::move(warmup)) {
        for (const char* stage : {"gpu_path_wall", "host_input", "host_silhouette", "host_component_readback",
                                  "host_geometry", "host_evidence_crop"})
            detect_stage_times_.try_emplace(stage);
        for (const char* stage : cuda_phase_names) detect_stage_times_.try_emplace(stage);
        for (const char* stage : {"evidence_write", "result_publish"}) write_stage_times_.try_emplace(stage);
        resize(detectors, writers);
        if (!warmup_image_.empty()) {
            std::unique_lock lock(warmup_mutex_);
            warmup_done_.wait(lock, [&] { return warmed_threads_ == detectors; });
            warmup_image_.release();
        }
    }

    ~Pipeline() {
        captures_.close();
        detectors_.join();
        results_.close();
        writers_.join();
        if (healthy()) {
            try { metrics(); }
            catch (const std::exception& error) { std::cerr << error.what() << '\n'; }
        }
    }

    void resize(int detectors, int writers) {
        writers_.resize(writers, [this](size_t index, const auto& retiring) {
            EngineContextScope scope(context_);
            write_jobs(index, retiring.get());
        });
        detectors_.resize(detectors, [this](size_t, const auto& retiring) {
            EngineContextScope scope(context_);
            // Copy under the lock so a later resize never observes a partial release.
            cv::Mat warmup;
            {
                std::lock_guard lock(warmup_mutex_);
                warmup = warmup_image_;
            }
            if (!warmup.empty()) {
                warm_detector(warmup);
                std::lock_guard lock(warmup_mutex_);
                ++warmed_threads_;
                warmup_done_.notify_one();
            }
            detect_frames(retiring.get());
        });
    }

    int warmed_frames() const { return warmed_frames_.load(); }

    PipelineCounters counters;

    std::shared_ptr<cv::Mat> acquire() {
        auto slot = pool_.acquire();
        if (!slot) ++counters.pool_drops;
        return slot;
    }

    void submit(CapturedFrame frame) {
        if (!captures_.push(std::move(frame))) ++counters.capture_drops;
    }

    bool healthy() const { return !writer_failed_.load(); }

private:
    EngineContext* context_ = engine_context;
    void warm_detector(const cv::Mat& image) {
        try {
            const bool gpu = cuda_requested();
            auto warm_recipe = recipe_;
            if (warm_recipe.has('s') && warm_recipe.color_reference.empty())
                ::set_color_reference(warm_recipe, image);
            for (int frame = 0; frame < (gpu ? 8 : 1) && !engine_stopping(); ++frame) {
                Inspection scratch;
                scratch.size = image.size();
                scratch.fov = fov_;
                scratch.placement = placement_;
                inspect(scratch, image, warm_recipe, mask_, true);
                if (gpu && !scratch.used_cuda) {
                    std::cerr << "CUDA warmup unavailable: "
                              << (scratch.cuda_fallback ? scratch.cuda_fallback : "no CUDA path") << '\n';
                    break;
                }
                ++warmed_frames_;
            }
        } catch (const std::exception& error) {
            std::cerr << "Detection warmup failed: " << error.what() << '\n';
        }
    }

    class Timings {
    public:
        void add(Clock::time_point start) {
            add(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
        void add(double milliseconds) {
            std::lock_guard lock(mutex_);
            values_[count_++ % values_.size()] = milliseconds;
        }

        std::pair<double, double> percentiles() {
            std::lock_guard lock(mutex_);
            const auto size = std::min(count_, values_.size());
            if (size == 0) return {};
            auto ordered = values_;
            std::sort(ordered.begin(), ordered.begin() + size);
            return {ordered[(95 * size + 99) / 100 - 1], ordered[(99 * size + 99) / 100 - 1]};
        }

        size_t count() {
            std::lock_guard lock(mutex_);
            return count_;
        }

    private:
        std::mutex mutex_;
        std::array<double, 128> values_{};
        size_t count_ = 0;
    };

    static void append_stage_percentiles(std::ostringstream& msg, const char* key,
                                         std::map<std::string, Timings>& stages, bool p95) {
        msg << ",\"" << key << "\":{";
        bool first = true;
        for (auto& [name, times] : stages) {
            if (!times.count()) continue;
            const auto values = times.percentiles();
            if (!first) msg << ',';
            msg << '"' << name << "\":" << (p95 ? values.first : values.second);
            first = false;
        }
        msg << '}';
    }

    void record_detection_stages(const Inspection& result) {
        if (!result.timing) return;
        const auto& timing = *result.timing;
        const auto add = [this](const char* name, double value) {
            if (value > 0) detect_stage_times_.at(name).add(value);
        };
        if (result.used_cuda) add("gpu_path_wall", timing.host_cuda_attempt);
        add("host_input", timing.host_input);
        add("host_silhouette", timing.host_silhouette);
        add("host_component_readback", timing.host_component_readback);
        add("host_geometry", timing.host_geometry);
        add("host_evidence_crop", timing.host_evidence_crop);
        if (result.used_cuda)
            for (size_t i = 0; i < timing.cuda.size(); ++i)
                add(cuda_phase_names[i], timing.cuda[i]);
    }

    void detect_frames(const std::atomic_bool& retiring) {
        CapturedFrame frame{};
        while (!retiring.load()) {
            const auto state = captures_.pop_for(frame, std::chrono::milliseconds(50));
            if (state == BoundedQueue<CapturedFrame>::Read::closed) break;
            if (state == BoundedQueue<CapturedFrame>::Read::timeout) continue;
            Inspection result;
            result.index = frame.index;
            result.frame = frame.frame;
            result.position_frame = frame.position_frame;
            result.roll_y_mm = frame.roll_y_mm;
            result.captured_at_ms = frame.captured_at_ms;
            result.size = frame.image->size();
            result.fov = fov_;
            result.placement = placement_;
            result.sample_kind = frame.sample_kind;
            result.simulation_source = frame.simulation_source;
            result.simulated_defect = std::move(frame.simulated_defect);
            result.sample_evidence = std::move(frame.sample_evidence);
            result.capture_queue_wait_ms = std::chrono::duration<double, std::milli>(
                Clock::now() - frame.queued_at).count();
            try {
                if (detect_delay_) std::this_thread::sleep_for(std::chrono::milliseconds(detect_delay_));
                inspect(result, *frame.image, recipe_, mask_);
                detect_times_.add(result.elapsed_ms);
                record_detection_stages(result);
                if (result.gpu_fallback_skipped) ++counters.gpu_fallback_drops;
                else ++counters.detected;
            } catch (const std::exception& error) {
                std::cerr << error.what() << '\n';
                result.defects.clear();
                result.detect_error = true;
                ++counters.detection_errors;
            }
            if (!result.detect_error && (save_ok_original_ || !result.defects.empty()))
                result.frame_original = std::move(frame.image);
            else
                frame.image.reset();
            counters.evidence_omitted += result.evidence_omitted;
            if (!results_.push(std::move(result))) ++counters.writer_drops;
        }
    }

    void metrics() {
        const auto [capture_depth, capture_peak] = captures_.levels();
        const auto [writer_depth, writer_peak] = results_.levels();
        const auto [detect_p95, detect_p99] = detect_times_.percentiles();
        const auto [write_p95, write_p99] = write_times_.percentiles();
        std::ostringstream msg;
        msg << "{\"event\":\"metrics\",\"metrics\":{"
            << "\"sample_time_ms\":" << std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now().time_since_epoch()).count()
            << ",\"received\":" << counters.received
            << ",\"frame_gaps\":" << counters.frame_gaps
            << ",\"incomplete\":" << counters.incomplete
            << ",\"lost_packets\":" << counters.lost_packets
            << ",\"sdk_errors\":" << counters.sdk_errors
            << ",\"convert_errors\":" << counters.convert_errors
            << ",\"pool_drops\":" << counters.pool_drops
            << ",\"capture_drops\":" << counters.capture_drops
            << ",\"detected\":" << counters.detected
            << ",\"detection_errors\":" << counters.detection_errors
            << ",\"gpu_fallback_drops\":" << counters.gpu_fallback_drops
            << ",\"writer_drops\":" << counters.writer_drops
            << ",\"write_errors\":" << counters.write_errors
            << ",\"evidence_omitted\":" << counters.evidence_omitted
            << ",\"output\":" << counters.output
            << ",\"frame_pool\":" << limits_.frame_pool
            << ",\"capture_depth\":" << capture_depth << ",\"capture_peak\":" << capture_peak
            << ",\"writer_depth\":" << writer_depth << ",\"writer_peak\":" << writer_peak
            << ",\"detect_p95_ms\":" << detect_p95 << ",\"detect_p99_ms\":" << detect_p99
            << ",\"write_p95_ms\":" << write_p95 << ",\"write_p99_ms\":" << write_p99;
        append_stage_percentiles(msg, "detect_stage_p95_ms", detect_stage_times_, true);
        append_stage_percentiles(msg, "detect_stage_p99_ms", detect_stage_times_, false);
        append_stage_percentiles(msg, "write_stage_p95_ms", write_stage_times_, true);
        append_stage_percentiles(msg, "write_stage_p99_ms", write_stage_times_, false);
        msg << ",\"queue_limit\":" << limits_.capture_queue
            << ",\"capture_queue_limit\":" << limits_.capture_queue
            << ",\"writer_queue_limit\":" << limits_.writer_queue << "}}";
        send_result(msg.str());
    }

    void write_jobs(size_t index, const std::atomic_bool& retiring) {
        result_route = route_;
        try {
            Inspection job;
            auto next = Clock::now();
            while (!retiring.load()) {
                const auto state = results_.pop_for(job, std::chrono::milliseconds(50));
                if (state == BoundedQueue<Inspection>::Read::closed) break;
                if (state == BoundedQueue<Inspection>::Read::item) {
                    const auto start = Clock::now();
                    if (write_delay_) std::this_thread::sleep_for(std::chrono::milliseconds(write_delay_));
                    const auto evidence_start = Clock::now();
                    write_inspection(job, destination_);
                    write_stage_times_.at("evidence_write").add(evidence_start);
                    write_times_.add(start);
                    if (job.evidence_error) ++counters.write_errors;
                    const auto publish_start = Clock::now();
                    publish_inspection(job);
                    write_stage_times_.at("result_publish").add(publish_start);
                    ++counters.output;
                    job = {};
                }
                if (index == 0 && Clock::now() >= next) {
                    metrics();
                    next = Clock::now() + std::chrono::seconds(1);
                }
            }
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            writer_failed_ = true;
            results_.close();
        }
    }

    const std::string route_ = result_route;
    Recipe recipe_;
    fs::path destination_;
    cv::Mat mask_;
    Fov fov_;
    Placement placement_;
    const PipelineLimits limits_ = context_ ? context_->limits : PipelineLimits{};
    const bool save_ok_original_ = context_ && context_->options.save_ok_original.value_or(false);
    FramePool pool_{limits_.frame_pool};
    BoundedQueue<CapturedFrame> captures_{limits_.capture_queue};
    BoundedQueue<Inspection> results_{limits_.writer_queue};
    std::atomic_bool writer_failed_{false};
    int detect_delay_, write_delay_;
    Timings detect_times_, write_times_;
    std::map<std::string, Timings> detect_stage_times_, write_stage_times_;
    cv::Mat warmup_image_;
    std::mutex warmup_mutex_;
    std::condition_variable warmup_done_;
    int warmed_threads_ = 0;
    std::atomic_int warmed_frames_{0};
    Workers writers_, detectors_;
};

static std::array<cv::Mat, 3> tissue_samples(const cv::Mat& clean, const cv::Rect& paper, bool right) {
    std::array<cv::Mat, 3> samples{clean, clean.clone(), clean.clone()};
    cv::Mat& contaminated = samples[1];
    const cv::Point spot(paper.x + paper.width * (right ? 2 : 1) / 4,
                         paper.y + paper.height / (right ? 2 : 3));
    cv::ellipse(contaminated, spot, {6, 5}, 24, 0, 360, cv::Scalar(47), cv::FILLED, cv::LINE_AA);
    const int length = std::max(32, paper.width / 5);
    const cv::Point hair(paper.x + paper.width / (right ? 4 : 2),
                         paper.y + paper.height * (right ? 1 : 2) / 3);
    std::vector<cv::Point> strand;
    for (int x = 0; x <= length; ++x) {
        const double progress = double(x) / length;
        strand.emplace_back(hair.x + x, hair.y - x / 4 + cvRound(3 * std::sin(progress * CV_PI)));
    }
    cv::polylines(contaminated, strand, false, cv::Scalar(37), 1, cv::LINE_8);

    cv::Mat& torn = samples[2];
    const int x = paper.x + 2 * paper.width / 3;
    const int y = paper.y + paper.height;
    const int span = std::max(14, paper.width / 8);
    const int depth = std::max(9, paper.height / 9);
    const std::vector<cv::Point> notch{{x - span/2, y + 2}, {x - span/3, y - depth/3},
        {x - span/4, y - depth/2}, {x, y - depth}, {x + span/6, y - 2*depth/3},
        {x + span/4, y - 3*depth/4}, {x + span/2, y + 2}};
    cv::fillPoly(torn, std::vector<std::vector<cv::Point>>{notch}, cv::Scalar(std::min<int>(40, clean.at<uint8_t>(0, 0))));
    return samples;
}

static cv::Mat stained_tissue(const cv::Mat& clean, const cv::Rect& paper) {
    cv::Mat stain = clean.clone();
    cv::Mat feather = cv::Mat::zeros(clean.size(), CV_8UC1);
    cv::ellipse(feather, {paper.x + 3 * paper.width / 5, paper.y + paper.height / 2},
                {std::max(4, paper.width / 30), std::max(4, paper.height / 34)}, 28, 0, 360,
                cv::Scalar(255), cv::FILLED, cv::LINE_AA);
    cv::GaussianBlur(feather, feather, {0, 0}, 2);
    for (int y = 0; y < stain.rows; ++y) {
        auto* row = stain.ptr<cv::Vec3b>(y);
        const auto* mask = feather.ptr<uint8_t>(y);
        for (int x = 0; x < stain.cols; ++x) {
            const double weight = mask[x] / 255.0;
            row[x][0] = cv::saturate_cast<uint8_t>(row[x][0] - 28 * weight);
            row[x][1] = cv::saturate_cast<uint8_t>(row[x][1] - 13 * weight);
            row[x][2] = cv::saturate_cast<uint8_t>(row[x][2] + 4 * weight);
        }
    }
    return stain;
}

static void simulate_line(int width, int height, int line_rate, bool frame_trigger,
                          const fs::path& output, const std::string& asset,
                          const std::string& selection, Recipe recipe, Fov fov,
                          const std::string& view = "full", Placement placement = {}) {
    if (width < 128 || width > 8192 || height < 128 || height > 8192 ||
        line_rate < 10 || line_rate > 100000)
        throw std::runtime_error("Invalid virtual line dimensions or line rate");

    cv::Mat clean = cv::imread(asset, cv::IMREAD_GRAYSCALE);
    if (clean.empty()) throw std::runtime_error("Cannot read white tissue sample");
    const bool split = view == "left" || view == "right";
    cv::resize(clean, clean, {split ? 2 * width : width, height}, 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(clean, clean, {0, 0}, 0.9);
    if (split) clean = clean(cv::Rect(view == "right" ? width : 0, 0, width, height)).clone();
    const cv::Mat paper_mask = silhouette(clean);
    const auto paper = cv::boundingRect(paper_mask);
    std::vector<cv::Mat> samples;
    std::vector<const char*> kinds;
    if (view == "color") {
        cv::Mat color;
        cv::cvtColor(clean, color, cv::COLOR_GRAY2BGR);
        samples = {color, stained_tissue(color, paper)};
        kinds = {"clean", "stained"};
        if (recipe.has('s') && recipe.color_reference.empty()) set_color_reference(recipe, color);
    } else {
        const auto mono_samples = tissue_samples(clean, paper, view == "right");
        samples.assign(mono_samples.begin(), mono_samples.end());
        kinds = {"clean", "contaminated", "torn"};
        if (recipe.has('d') && recipe.reference_mask.empty()) recipe.reference_mask = paper_mask;
    }
    const auto fixed = std::find(kinds.begin(), kinds.end(), selection);
    if (selection != "cycle" && fixed == kinds.end()) throw std::runtime_error("Invalid white tissue sample");

    send_result("{\"event\":\"ready\"}");
    placement.cumulative = true;
    Pipeline pipeline(recipe, output, fov, paper_mask, placement);
    const int batch = std::clamp(line_rate / 200, 1, 64);
    std::string command;
    unsigned long index = 0;
    while (!engine_stopping() && pipeline.healthy()) {
        if (frame_trigger) {
            if (engine_context) {
                if (!engine_context->take_command(command, true)) break;
            } else if (!std::getline(std::cin, command) || stopped) break;
            if (command != "trigger") continue;
        }
        const auto started = Clock::now();
        const size_t sample = fixed == kinds.end() ? index % samples.size() : size_t(fixed - kinds.begin());
        auto image = pipeline.acquire();
        if (image) image->create(height, width, samples[sample].type());
        for (int y = 0; y < height && !engine_stopping(); ++y) {
            if (image) samples[sample].row(y).copyTo(image->row(y));
            const int rows = y + 1;
            if (rows % batch == 0 || rows == height) {
                const std::chrono::duration<double> target(double(rows) / line_rate);
                std::this_thread::sleep_until(started + std::chrono::duration_cast<Clock::duration>(target));
            }
        }
        if (engine_stopping()) break;
        ++index;
        ++pipeline.counters.received;
        if (image) pipeline.submit({std::move(image), index, index, kinds[sample], index - 1});
    }
}

struct TissueRoll {
    int width, height, row, workcell;
    Fov fov;
    double origin_x;
    cv::Mat clean;
    cv::Mat texture;

    bool color;

    TissueRoll(const char* path, int cols, int rows, int station_row, int cell_width, Fov view, double x,
               std::optional<bool> color_mode = std::nullopt, bool preserve_texture = false)
        : width(cols), height(rows), row(station_row), workcell(cell_width), fov(view), origin_x(x),
          color(color_mode.value_or(station_row == 2)) {
        clean = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (clean.empty()) throw std::runtime_error("Cannot read white tissue sample");
        clean = clean(cv::Rect(clean.cols / 4, clean.rows / 4, clean.cols / 2, clean.rows / 2)).clone();
        cv::resize(clean, clean, {width, height}, 0, 0, cv::INTER_LINEAR);
        if (preserve_texture) {
            if (color) {
                const auto original = cv::imread(path, cv::IMREAD_COLOR);
                const cv::Rect paper(original.cols / 4, original.rows / 4, original.cols / 2, original.rows / 2);
                cv::resize(original(paper), texture, {width, height}, 0, 0, cv::INTER_LINEAR);
            } else {
                texture = clean.clone();
            }
        }
        clean.convertTo(clean, CV_8U, 0.12, 193);
        if (color) cv::cvtColor(clean, clean, cv::COLOR_GRAY2BGR);
    }

    void draw_frame(cv::Mat& image, double y0) const {
        clean.copyTo(image);
        draw_defects(image, y0, {});
    }

    void draw_defects(cv::Mat& image, double y0, cv::Point origin) const {
        const double scale_x = width / fov.width, scale_y = height / fov.height;
        const double repeat = workcell == 3000 ? 3000 : 400;
        auto draw = [&](double x, double phase, double rx, double ry, const cv::Scalar& value) {
            if (x + rx < origin_x || x - rx >= origin_x + fov.width) return;
            for (double y = phase + std::max(0.0, std::ceil((y0 - ry - phase) / repeat)) * repeat;
                 y < y0 + fov.height + ry; y += repeat) {
                cv::ellipse(image, cv::Point(cvRound((x - origin_x) * scale_x), cvRound((y - y0) * scale_y)) - origin,
                            {rx == 0 ? 0 : std::max(1, cvRound(rx * scale_x)), std::max(1, cvRound(ry * scale_y))},
                            0, 0, 360, value, cv::FILLED);
            }
        };
        if (workcell == 3000) {
            if (color) {
                for (int x = 500; x < workcell; x += 500)
                    draw(x, 320 + x / 3, 2, 1.5, cv::Scalar(155, 199, 235));
            } else {
                for (int x = 375; x < workcell; x += 375) {
                    draw(x, 80 + x / 3, 0.20, 0.20, cv::Scalar(30));
                    draw(x + 100, 160 + x / 3, 0, 3.5, cv::Scalar(38));
                    draw(x + 150, 240 + x / 3, 0.9, 0.85, cv::Scalar(255));
                }
            }
        } else if (color) {
            draw(100, 320, 2, 1.5, cv::Scalar(155, 199, 235));
        } else {
            draw(150, 80, 0.20, 0.20, cv::Scalar(30));
            draw(225, 160, 0, 3.5, cv::Scalar(38));
            draw(74, 240, 0.9, 0.85, cv::Scalar(255));
        }
    }
};

static void paint_simulated_defect(cv::Mat& image, const SimulatedDefect& defect, cv::Point origin = {}) {
    const auto& box = defect.box;
    const cv::Rect visible = (box - origin) & cv::Rect({}, image.size());
    if (visible.empty()) return;
    if (defect.shape == SimulatedDefect::Shape::circle) {
        const int radius = box.width / 2;
        cv::circle(image, box.tl() + cv::Point(radius, radius) - origin,
                   radius, defect.value, cv::FILLED, cv::LINE_8);
        return;
    }
    const auto kind = std::string_view(defect.kind);
    if (kind == "hair") {
        const cv::Point2d center(box.x + box.width / 2.0, box.y + box.height / 2.0);
        const double length = std::max(1.0, defect.length);
        const double radians = defect.angle * CV_PI / 180.0;
        const cv::Point2d direction(std::cos(radians), std::sin(radians));
        const cv::Point2d normal(-direction.y, direction.x);
        std::vector<cv::Point> strand;
        for (int i = 0; i <= 32; ++i) {
            const double t = i / 32.0;
            const double bow = defect.curvature * std::sin(t * CV_PI);
            const auto point = center + direction * ((t - 0.5) * length) + normal * bow - cv::Point2d(origin);
            strand.emplace_back(cvRound(point.x), cvRound(point.y));
        }
        cv::polylines(image, strand, false, defect.value, 1, cv::LINE_8);
    } else if (defect.outline_shape != 0) {
        // Vertices are percentages of the injection box.
        static const std::vector<cv::Point> outlines[] = {
            {{0, 85}, {36, 0}, {100, 98}},
            {{4, 0}, {100, 12}, {94, 100}, {0, 86}},
            {{46, 0}, {100, 42}, {56, 100}, {0, 65}},
            {{0, 25}, {31, 0}, {100, 10}, {71, 43}, {100, 77}, {47, 100}, {7, 75}},
        };
        std::vector<cv::Point> contour;
        const auto& outline = outlines[defect.outline_shape - 1];
        contour.reserve(outline.size());
        const int turns = cvRound(defect.angle / 45.0) % 4;
        for (auto point : outline) {
            for (int i = 0; i < turns; ++i) point = {100 - point.y, point.x};
            contour.emplace_back(box.x + cvRound(point.x * (box.width - 1) / 100.0) - origin.x,
                                 box.y + cvRound(point.y * (box.height - 1) / 100.0) - origin.y);
        }
        cv::fillPoly(image, std::vector<std::vector<cv::Point>>{contour}, defect.value, cv::LINE_8);
    } else if (kind == "black_spot") {
        cv::ellipse(image, cv::Point(box.x + box.width / 2, box.y + box.height / 2) - origin,
                    {std::max(1, box.width / 2), std::max(1, box.height / 2)}, defect.angle,
                    0, 360, defect.value, cv::FILLED, cv::LINE_AA);
    } else {
        cv::ellipse(image, cv::Point(box.x + box.width / 2, box.y + box.height / 2) - origin,
                    {(box.width - 1) / 2, (box.height - 1) / 2}, 0, 0, 360, defect.value, cv::FILLED);
    }
}

static cv::Mat render_sample_evidence(const SampleEvidence& sample, cv::Rect region, cv::Size size) {
    auto crop = sample.tissue->texture(region).clone();
    for (const auto& defect : sample.defects) paint_simulated_defect(crop, defect, region.tl());
    if (crop.size() != size) cv::resize(crop, crop, size, 0, 0, cv::INTER_AREA);
    return crop;
}

static void simulate_area(char** args, Recipe recipe, std::array<int, 3> threads, int workcell,
                          std::optional<bool> color_mode) {
    const fs::path output = args[0];
    const auto epoch = Clock::time_point(std::chrono::milliseconds(std::stoll(args[6])));
    const int drop_every = std::stoi(args[14]);
    const int width = std::stoi(args[2]), height = std::stoi(args[3]), row = std::stoi(args[11]);
    const double fps = std::stod(args[4]), speed = std::stod(args[5]), offset_y = std::stod(args[10]);
    const Fov fov{std::stod(args[7]), std::stod(args[8])};
    if (!fov.valid() || width < 128 || height < 128 || width > (workcell == 3000 ? 16384 : 8192) || height > 4096 ||
        !std::isfinite(fps) || fps <= 0 || fps > (workcell == 3000 ? 500 : 240) || !std::isfinite(speed) || speed <= 0)
        throw std::runtime_error("Invalid virtual area geometry");
    const TissueRoll sample(args[1], width, height, row, workcell, fov, std::stod(args[9]), color_mode);
    const double pitch = speed / fps;
    if (sample.color) {
        if (recipe.has('s') && recipe.color_reference.empty()) set_color_reference(recipe, sample.clean);
    } else if (recipe.reference_mask.empty()) {
        recipe.transmitted = true;
    }
    const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1 / fps));
    Pipeline pipeline(recipe, output, sample.fov, {},
                      {sample.origin_x, -offset_y, sample.row, true, pitch},
                      std::stoi(args[12]), std::stoi(args[13]), threads[1], threads[2]);
    BoundedQueue<uint64_t> pending(4);
    Workers gatherers;
    auto capture = [&](size_t, const auto& retiring) {
        uint64_t k;
        while (!retiring.get().load()) {
            const auto state = pending.pop_for(k, std::chrono::milliseconds(50));
            if (state == BoundedQueue<uint64_t>::Read::closed) break;
            if (state == BoundedQueue<uint64_t>::Read::timeout) continue;
            try {
                ++pipeline.counters.received;
                auto image = pipeline.acquire();
                if (!image) continue;
                sample.draw_frame(*image, k * pitch - offset_y);
                pipeline.submit({std::move(image), static_cast<unsigned long>(k + 1), k + 1, "area_roll", k});
            } catch (const std::exception& error) {
                ++pipeline.counters.convert_errors;
                std::cerr << error.what() << '\n';
            }
        }
    };
    auto report = [&] {
        send_result("{\"event\":\"threads\",\"counts\":[" + std::to_string(threads[0]) + "," +
                    std::to_string(threads[1]) + "," + std::to_string(threads[2]) + "]}");
    };
    gatherers.resize(threads[0], capture);
    send_result("{\"event\":\"ready\"}");
    report();
    std::string input;
    auto apply_control = [&](const std::string& line) {
        std::istringstream command(line);
        std::string action;
        std::array<int, 3> requested{};
        if (command >> action >> requested[0] >> requested[1] >> requested[2] && action == "threads"
            && std::all_of(requested.begin(), requested.end(), [](int n) { return n >= 1 && n <= 4; })) {
            gatherers.resize(requested[0], capture);
            pipeline.resize(requested[1], requested[2]);
            threads = requested;
            report();
        }
    };
    auto poll_control = [&] {
        if (engine_context) {
            std::string line;
            if (!engine_context->take_command(line, false)) return false;
            if (!line.empty()) apply_control(line);
            return true;
        }
        pollfd descriptor{STDIN_FILENO, POLLIN, 0};
        if (poll(&descriptor, 1, 50) <= 0) return true;
        char buffer[256];
        const auto length = read(STDIN_FILENO, buffer, sizeof(buffer));
        if (length <= 0) return false;
        input.append(buffer, length);
        auto end = input.find('\n');
        while (end != std::string::npos) {
            apply_control(input.substr(0, end));
            input.erase(0, end + 1);
            end = input.find('\n');
        }
        if (input.size() > 256) input.clear();
        return true;
    };
    std::atomic_bool control_failed{false};
    Workers controller;
    auto* context = engine_context;
    controller.resize(1, [&](size_t, const auto& retiring) {
        EngineContextScope scope(context);
        try {
            while (!retiring.get().load() && poll_control()) {}
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            control_failed = true;
        }
    });
    for (uint64_t k = 0; !engine_stopping() && !control_failed && pipeline.healthy(); ++k) {
        const auto target = epoch + period * static_cast<int64_t>(k);
        while (!engine_stopping() && !control_failed && Clock::now() < target)
            std::this_thread::sleep_until(std::min(target, Clock::now() + std::chrono::milliseconds(50)));
        if (engine_stopping() || control_failed) break;
        if (Clock::now() - target >= period) {
            const auto skipped = (Clock::now() - target) / period;
            pipeline.counters.frame_gaps += skipped;
            k += skipped - 1;
            continue;
        }
        if (drop_every > 0 && (k + 1) % drop_every == 0) {
            ++pipeline.counters.frame_gaps;
            continue;
        }
        if (!pending.push(std::move(k))) ++pipeline.counters.frame_gaps;
    }
    controller.stop();
    pending.close();
    gatherers.join();
}

#ifdef WITH_MVS
static void check(int code, const char* action) {
    if (code != MV_OK) {
        std::ostringstream message;
        message << action << " (MVS 0x" << std::hex << static_cast<unsigned int>(code) << ")";
        throw std::runtime_error(message.str());
    }
}

struct Mvs {
    inline static std::mutex mutex;
    inline static unsigned users = 0;
    Mvs() {
        std::lock_guard lock(mutex);
        if (!users) check(MV_CC_Initialize(), "Initialize");
        ++users;
    }
    ~Mvs() {
        std::lock_guard lock(mutex);
        if (!--users) MV_CC_Finalize();
    }
};

struct Camera {
    void* handle = nullptr;
    bool open = false, grabbing = false;
    ~Camera() { close(); }

    void close() {
        if (!handle) return;
        if (grabbing) report_close_status(MV_CC_StopGrabbing(handle), "Stop camera capture");
        if (open) report_close_status(MV_CC_CloseDevice(handle), "Close camera");
        report_close_status(MV_CC_DestroyHandle(handle), "Destroy camera handle");
        handle = nullptr;
    }

private:
    static void report_close_status(int code, const char* action) {
        if (code != MV_OK) std::fprintf(stderr, "%s (MVS 0x%x)\n", action, static_cast<unsigned int>(code));
    }
};

template<size_t N>
static std::string field(const unsigned char (&value)[N]) {
    return {value, std::find(value, value + N, 0)};
}

struct Device {
    std::string mode, serial, address, interface, model;
};

static bool is_virtual_gige(const MV_CC_DEVICE_INFO& info) {
    return info.nTLayerType == MV_VIR_GIGE_DEVICE ||
           (info.nTLayerType == MV_GIGE_DEVICE && info.SpecialInfo.stGigEInfo.nGenTLType == 1);
}

static Device identify(const MV_CC_DEVICE_INFO& info) {
    if (info.nTLayerType == MV_GENTL_CXP_DEVICE) {
        const auto& d = info.SpecialInfo.stCXPInfo;
        return {"card", field(d.chSerialNumber), "", field(d.chInterfaceID), field(d.chModelName)};
    }
    if (info.nTLayerType == MV_GENTL_CAMERALINK_DEVICE) {
        const auto& d = info.SpecialInfo.stCMLInfo;
        return {"card", field(d.chSerialNumber), "", field(d.chInterfaceID), field(d.chModelName)};
    }
    if (info.nTLayerType == MV_GENTL_XOF_DEVICE) {
        const auto& d = info.SpecialInfo.stXoFInfo;
        return {"card", field(d.chSerialNumber), "", field(d.chInterfaceID), field(d.chModelName)};
    }
    const auto& d = info.SpecialInfo.stGigEInfo;
    const unsigned ip = d.nCurrentIp;
    return {"gige", field(d.chSerialNumber),
            std::to_string(ip >> 24) + "." + std::to_string((ip >> 16) & 255) + "." +
            std::to_string((ip >> 8) & 255) + "." + std::to_string(ip & 255), "", field(d.chModelName)};
}

static std::string quote(const std::string& value) {
    std::string result = "\"";
    for (const unsigned char ch : value) {
        if (ch == '"' || ch == '\\') result += '\\';
        if (ch >= 32 && ch <= 126) result += char(ch);
    }
    return result + '"';
}

static void append_dimensions(std::ostream& result, MV_CC_DEVICE_INFO* device) {
    Camera camera;
    int status = MV_CC_CreateHandle(&camera.handle, device);
    if (status == MV_OK) {
        status = MV_CC_OpenDevice(camera.handle, MV_ACCESS_Monitor);
        // Some virtual devices only implement the default access mode.
        if (status != MV_OK && is_virtual_gige(*device))
            status = MV_CC_OpenDevice(camera.handle);
    }
    if (status != MV_OK) {
        std::ostringstream error;
        error << "MVS 0x" << std::hex << static_cast<unsigned>(status);
        result << ",\"query_error\":" << quote(error.str());
        return;
    }
    camera.open = true;
    for (const auto& item : {std::pair{"Width", "width"}, std::pair{"Height", "height"},
                            std::pair{"WidthMax", "width_max"}, std::pair{"HeightMax", "height_max"}}) {
        MVCC_INTVALUE_EX value{};
        if (MV_CC_GetIntValueEx(camera.handle, item.first, &value) == MV_OK && value.nCurValue > 0) {
            result << ",\"" << item.second << "\":" << value.nCurValue;
            if (std::string_view(item.first) == "Width" || std::string_view(item.first) == "Height") {
                result << ",\"" << item.second << "_min\":" << value.nMin
                       << ",\"" << item.second << "_limit\":" << value.nMax
                       << ",\"" << item.second << "_step\":" << value.nInc;
            }
        }
    }
    if (is_virtual_gige(*device)) {
        MVCC_ENUMVALUE formats{};
        if (MV_CC_GetEnumValue(camera.handle, "PixelFormat", &formats) == MV_OK) {
            result << ",\"pixel_formats\":[";
            bool first = true;
            for (const auto& [value, name] : {
                     std::pair{PixelType_Gvsp_Mono8, "Mono8"},
                     {PixelType_Gvsp_BayerRG8, "BayerRG8"}, {PixelType_Gvsp_BayerBG8, "BayerBG8"},
                     {PixelType_Gvsp_BayerGR8, "BayerGR8"}, {PixelType_Gvsp_BayerGB8, "BayerGB8"},
                     {PixelType_Gvsp_RGB8_Packed, "RGB8Packed"}, {PixelType_Gvsp_BGR8_Packed, "BGR8Packed"}}) {
                auto* end = formats.nSupportValue + std::min<size_t>(formats.nSupportedNum, std::size(formats.nSupportValue));
                if (std::find(formats.nSupportValue, end, value) != end) {
                    if (!first) result << ',';
                    result << quote(name);
                    first = false;
                }
            }
            result << ']';
        }
    }
}

struct CameraScan {
    std::string mode = "area";
    int width = 0, height = 0, rate = 0;
    Fov fov;
    Placement placement;
    double speed = 0;
    long long epoch_ms = 0;
    int detectors = 1, writers = 1;
    std::optional<int> offset_x = std::nullopt;
};

struct LineRateDiagnostics {
    int requested = 0;
    int write_status = MV_OK;
    int configured_status = MV_OK;
    int64_t configured = 0;
    int resulting_status = MV_OK;
    int64_t resulting = 0;
    int frame_status = MV_OK;
    double frame_rate = 0;
};

static LineRateDiagnostics configure_scan(void* handle, const CameraScan& scan) {
    LineRateDiagnostics diagnostics;
    MVCC_INTVALUE_EX offset{};
    if (scan.offset_x) {
        const int status = MV_CC_GetIntValueEx(handle, "OffsetX", &offset);
        if (status != MV_OK && *scan.offset_x != 0) check(status, "Read OffsetX");
        // A previous ROI can limit the maximum width until its offset is cleared.
        if (status == MV_OK && offset.nCurValue != 0)
            check(MV_CC_SetIntValueEx(handle, "OffsetX", 0), "Reset OffsetX");
    }
    if (scan.width > 0) check(MV_CC_SetIntValueEx(handle, "Width", scan.width), "Set acquisition width");
    if (scan.offset_x && *scan.offset_x != 0)
        check(MV_CC_SetIntValueEx(handle, "OffsetX", *scan.offset_x), "Set OffsetX");
    if (scan.mode == "area") {
        if (scan.height > 0) check(MV_CC_SetIntValueEx(handle, "Height", scan.height), "Set acquisition height");
        check(MV_CC_SetEnumValueByString(handle, "TriggerMode", "Off"), "Select continuous acquisition");
        return diagnostics;
    }
    check(MV_CC_SetIntValueEx(handle, "Height", scan.height), "Set acquisition height");
    if (scan.mode == "line_device") return diagnostics;
    if (scan.mode != "line_internal") throw std::runtime_error("Invalid camera scan configuration");
    check(MV_CC_SetEnumValueByString(handle, "TriggerSelector", "LineStart"), "Select line trigger");
    check(MV_CC_SetEnumValueByString(handle, "TriggerMode", "Off"), "Use internal line clock");
    if (MV_CC_SetEnumValueByString(handle, "TriggerSelector", "FrameBurstStart") == MV_OK ||
        MV_CC_SetEnumValueByString(handle, "TriggerSelector", "FrameStart") == MV_OK)
        check(MV_CC_SetEnumValueByString(handle, "TriggerMode", "Off"), "Disable frame trigger");
    bool enabled = false;
    if (MV_CC_GetBoolValue(handle, "AcquisitionLineRateEnable", &enabled) == MV_OK && !enabled)
        check(MV_CC_SetBoolValue(handle, "AcquisitionLineRateEnable", true), "Enable line rate");
    diagnostics.requested = scan.rate;
    diagnostics.write_status = MV_CC_SetIntValueEx(handle, "AcquisitionLineRate", scan.rate);
    if (diagnostics.write_status != MV_OK)
        std::cerr << "Line-rate SDK requested=" << diagnostics.requested << " write_rc=0x"
                  << std::hex << std::uppercase << static_cast<uint32_t>(diagnostics.write_status)
                  << std::dec << '\n';
    check(diagnostics.write_status, "Set internal line rate");

    MVCC_INTVALUE_EX configured_rate{};
    diagnostics.configured_status = MV_CC_GetIntValueEx(handle, "AcquisitionLineRate", &configured_rate);
    if (diagnostics.configured_status == MV_OK) diagnostics.configured = configured_rate.nCurValue;
    MVCC_INTVALUE_EX resulting_rate{};
    diagnostics.resulting_status = MV_CC_GetIntValueEx(handle, "ResultingLineRate", &resulting_rate);
    if (diagnostics.resulting_status == MV_OK) diagnostics.resulting = resulting_rate.nCurValue;
    MVCC_FLOATVALUE resulting_fps{};
    diagnostics.frame_status = MV_CC_GetFloatValue(handle, "ResultingFrameRate", &resulting_fps);
    if (diagnostics.frame_status == MV_OK) diagnostics.frame_rate = resulting_fps.fCurValue;
    std::cerr << "Line-rate SDK requested=" << diagnostics.requested
              << " write_rc=0x" << std::hex << diagnostics.write_status << std::dec
              << " configured=" << (diagnostics.configured_status == MV_OK ? std::to_string(diagnostics.configured) : "unavailable")
              << " configured_rc=0x" << std::hex << diagnostics.configured_status << std::dec
              << " resulting_line=" << (diagnostics.resulting_status == MV_OK ? std::to_string(diagnostics.resulting) : "unavailable")
              << " resulting_line_rc=0x" << std::hex << diagnostics.resulting_status << std::dec
              << " resulting_fps=" << (diagnostics.frame_status == MV_OK ? std::to_string(diagnostics.frame_rate) : "unavailable")
              << " resulting_fps_rc=0x" << std::hex << diagnostics.frame_status << std::dec << '\n';
    return diagnostics;
}

static cv::Mat camera_warmup_image(void* handle) {
    MVCC_INTVALUE_EX width{}, height{};
    MVCC_ENUMVALUE pixel{};
    if (MV_CC_GetIntValueEx(handle, "Width", &width) != MV_OK ||
        MV_CC_GetIntValueEx(handle, "Height", &height) != MV_OK ||
        MV_CC_GetEnumValue(handle, "PixelFormat", &pixel) != MV_OK ||
        width.nCurValue <= 0 || height.nCurValue <= 0 ||
        uint64_t(width.nCurValue) > max_image_pixels / uint64_t(height.nCurValue))
        return {};
    const int width_px = static_cast<int>(width.nCurValue);
    const int height_px = static_cast<int>(height.nCurValue);
    const bool mono = pixel.nCurValue == PixelType_Gvsp_Mono8;
    cv::Mat image(height_px, width_px, mono ? CV_8UC1 : CV_8UC3, cv::Scalar::all(200));
    cv::circle(image, {width_px / 4, height_px / 4}, 2, cv::Scalar::all(24), cv::FILLED);
    cv::line(image, {width_px / 2, height_px / 3}, {width_px / 2, height_px / 2}, cv::Scalar::all(24), 2);
    cv::circle(image, {width_px * 3 / 4, height_px / 2}, 4, cv::Scalar::all(255), cv::FILLED);
    return image;
}

class DefectSimulator {
public:
    DefectSimulator(cv::Mat clean, const Recipe& recipe, Fov fov, bool use_reference_mask)
        : clean_(std::move(clean)), mask_(use_reference_mask ? recipe.reference_mask : cv::Mat{}), fov_(fov) {
        if (clean_.depth() != CV_8U || (clean_.channels() != 1 && clean_.channels() != 3))
            throw std::runtime_error("仿真参考图须为 8 位灰度或彩色图，请先在设备配置中适配");
        surface_ = mask_.empty() ? cv::Rect({}, clean_.size()) : cv::boundingRect(mask_);
        if (surface_.empty()) return;
        if (clean_.channels() == 1) {
            if (recipe.has('b')) add('b', "black_spot", 0.27, 0.27, {5, 5});
            if (recipe.has('h')) add('h', "hair", 5.5, 0, {48, 1});
            if (recipe.has('d')) add('d', "damage", 1.8, 1.7, {25, 30});
        } else if (recipe.has('s')) {
            add('s', "color_stain", 3, 2, {36, 24});
        }
    }

    cv::Size size() const { return clean_.size(); }
    int channels() const { return clean_.channels(); }
    const cv::Mat& clean() const { return clean_; }

    std::vector<SimulatedDefect> draw(cv::Mat& image, const DefectInjection& injection,
                                      const Recipe& detection_recipe, Fov detection_fov) {
        clean_.copyTo(image);
        std::vector<SimulatedDefect> defects;
        if (marks_.empty() || injection.mode == InjectionMode::off) return defects;
        char selected = injection.kind;
        if (injection.mode == InjectionMode::automatic && !injection.rates) {
            if (!std::bernoulli_distribution(injection.rate / 100)(rng_)) return defects;
            selected = marks_[std::uniform_int_distribution<size_t>(0, marks_.size() - 1)(rng_)].code;
        }
        size_t skipped = 0;
        for (const auto& mark : marks_) {
            bool inject = mark.code == selected;
            if (injection.mode == InjectionMode::automatic && injection.rates) {
                const auto index = std::string_view("bhds").find(mark.code);
                inject = std::bernoulli_distribution((*injection.rates)[index] / 100)(rng_);
            }
            if (!inject) continue;
            auto defect = injection.use_detection_limits
                ? draw_configured(image, mark, detection_recipe, detection_fov) : draw_mark(image, mark);
            if (defect) defects.push_back(*defect);
            else if (injection.use_detection_limits) ++skipped;
        }
        if (skipped)
            send_result("{\"event\":\"injection_skipped\",\"count\":" + std::to_string(skipped) + "}");
        return defects;
    }

private:
    struct Mark {
        char code;
        const char* name;
        cv::Size size;
    };

    static cv::Size hair_box_size(double length, double angle, double curvature) {
        const double radians = angle * CV_PI / 180;
        const int pad = cvCeil(std::abs(curvature)) + 3;
        return {cvCeil(std::abs(std::cos(radians)) * length + 2 * pad),
                cvCeil(std::abs(std::sin(radians)) * length + 2 * pad)};
    }

    std::optional<SimulatedDefect> draw_configured(cv::Mat& image, const Mark& mark, const Recipe& recipe, Fov fov) {
        const double pitch_x = fov.valid() ? fov.width / image.cols : 0;
        const double pitch_y = fov.valid() ? fov.height / image.rows : 0;
        const double pixel_area = pitch_x * pitch_y;
        const bool dark = mark.code == 'b' || mark.code == 'h';
        if (dark && recipe.contrast == 255) return std::nullopt;
        double required_area = 1;
        if (mark.code == 'b')
            required_area = recipe.spot_mm > 0 ? CV_PI * recipe.spot_mm * recipe.spot_mm / (4 * pixel_area)
                                               : recipe.min_area;
        else if (mark.code == 'd')
            required_area = recipe.damage_mm2 > 0 ? recipe.damage_mm2 / pixel_area : recipe.damage_area;
        else if (mark.code == 's' && recipe.stain_area_mm2 > 0)
            required_area = recipe.stain_area_mm2 / pixel_area;
        if (required_area > surface_.area()) return std::nullopt;

        const int padding = std::max(recipe.spot_kernel_radius, recipe.hair_kernel_radius) * 2 +
                            recipe.dark_close_radius * 2 + 4;
        const cv::Rect frame({}, image.size());
        constexpr int attempts = 12;
        static const cv::Scalar colors[] = {
            {0, 0, 255}, {255, 0, 0}, {0, 255, 0}, {255, 0, 255}, {0, 255, 255}, {255, 255, 0},
            {0, 0, 0}, {255, 255, 255},
        };
        const auto random = [&](int min, int max) { return std::uniform_int_distribution<int>(min, max)(rng_); };
        const size_t color_start = random(0, std::size(colors) - 1);
        const int outline_start = random(0, 4);
        for (int attempt = 0; attempt < attempts && !engine_stopping(); ++attempt) {
            const bool retry_near_minimum = attempt >= attempts - 4;
            SimulatedDefect defect{mark.name, {}, {}};
            cv::Size size;
            if (mark.code == 'h') {
                if (recipe.hair_max_width_px < 2) return std::nullopt;
                defect.angle = retry_near_minimum ? (attempt % 2) * 90 : random(0, 179);
                const double radians = defect.angle * CV_PI / 180;
                const double pitch = std::hypot(pitch_x * std::cos(radians), pitch_y * std::sin(radians));
                const double minimum = recipe.hair_mm > 0 ? 1 + recipe.hair_mm / pitch : recipe.hair_length;
                const double min_length = std::max({12.0, minimum, 2 * recipe.hair_min_aspect});
                if (min_length > std::hypot(surface_.width, surface_.height)) continue;
                const double max_length = std::max(2 * min_length, 2.0 * mark.size.width);
                defect.length = retry_near_minimum ? cvCeil(min_length) : random(cvCeil(min_length), cvCeil(max_length));
                const double max_bow = std::min({0.10 * defect.length, double(recipe.hair_max_width_px - 1),
                                                 defect.length / recipe.hair_min_aspect - 1});
                if (max_bow < 1) continue;
                const double bow = retry_near_minimum ? 1 : std::uniform_real_distribution<double>(1, max_bow)(rng_);
                defect.curvature = random(0, 1) ? bow : -bow;
                size = hair_box_size(defect.length, defect.angle, defect.curvature);
            } else if (mark.code == 'b') {
                int max_diameter = std::min(surface_.width, surface_.height);
                if (recipe.spot_mm <= 0) max_diameter = std::min(max_diameter, recipe.spot_max_length_px);
                const int max_radius = (max_diameter - 1) / 2;
                const int min_radius = int(std::sqrt(required_area / CV_PI));
                if (min_radius > max_radius) return std::nullopt;
                const int sampling_limit = std::min(max_radius, std::max(min_radius + 1, recipe.spot_kernel_radius));
                const int radius = retry_near_minimum ? std::min(sampling_limit, min_radius + attempt - (attempts - 4)) :
                    random(min_radius, sampling_limit);
                size = {2 * radius + 1, 2 * radius + 1};
                defect.shape = SimulatedDefect::Shape::circle;
            } else {
                // The sampled outline fills only part of its bounding box.
                const int side = cvCeil(std::sqrt(required_area * 2));
                const int min_width = std::max(1, cvCeil(required_area / surface_.height));
                if (min_width > surface_.width) return std::nullopt;
                const int base_width = std::clamp(side, min_width, surface_.width);
                const int width_limit = std::min(surface_.width, 2 * std::max(base_width, mark.size.width));
                size.width = retry_near_minimum ? base_width : random(base_width, width_limit);
                const int min_height = cvCeil(required_area / size.width);
                const int height_limit = std::min(surface_.height, 2 * std::max({side, min_height, mark.size.height}));
                if (min_height > height_limit) continue;
                size.height = retry_near_minimum ? std::clamp(size.width, min_height, height_limit) :
                    random(min_height, height_limit);
                defect.outline_shape = (outline_start + attempt) % 5;
                defect.angle = random(0, 3) * 45;
            }
            const auto position = random_position(size);
            if (!position) continue;
            const cv::Rect box(*position, size);
            defect.box = box;
            defect.value = mark.code == 's' ? colors[(color_start + attempt) % std::size(colors)] :
                cv::Scalar::all(mark.code == 'd' ? random(recipe.damage_min_gray, 255) :
                    retry_near_minimum ? 0 : random(0, 115));
            const cv::Rect padded(box.x - padding, box.y - padding,
                                  box.width + 2 * padding, box.height + 2 * padding);
            const auto region = padded & frame;
            cv::Mat patch = image(region).clone();
            paint_simulated_defect(patch, defect, region.tl());

            Recipe local = recipe;
            if (!local.color_reference.empty()) local.color_reference = local.color_reference(region);
            Inspection result;
            result.size = region.size();
            if (fov.valid()) result.fov = {pitch_x * region.width, pitch_y * region.height};
            inspect_frame(result, patch, local, {}, nullptr);
            const auto local_box = box - region.tl();
            const auto matches = [&](const Defect& candidate) {
                if (std::string_view(candidate.kind) != mark.name) return false;
                const cv::Point center(candidate.box.x + candidate.box.width / 2,
                                       candidate.box.y + candidate.box.height / 2);
                return local_box.contains(center) && (mark.code == 'h' || candidate.box.contains(local_box.tl() +
                    cv::Point(local_box.width / 2, local_box.height / 2)));
            };
            if (std::any_of(result.defects.begin(), result.defects.end(), matches)) {
                paint_simulated_defect(image, defect);
                return defect;
            }
        }
        return std::nullopt;
    }

    std::optional<SimulatedDefect> draw_mark(cv::Mat& image, const Mark& mark) {
        cv::Size size = mark.size;
        double angle = std::uniform_real_distribution<double>(0, 180)(rng_);
        double curvature = 0;
        double hair_length = 0;
        if (mark.code == 'b') {
            const double scale = std::uniform_real_distribution<double>(0.55, 1.65)(rng_);
            size.width = std::max(3, cvRound(size.width * scale));
            size.height = std::max(3, cvRound(size.height * std::uniform_real_distribution<double>(0.55, 1.65)(rng_)));
        } else if (mark.code == 'h') {
            const double scale = std::uniform_real_distribution<double>(0.65, 1.45)(rng_);
            hair_length = std::max(12, cvRound(size.width * scale));
            curvature = std::uniform_real_distribution<double>(-0.10, 0.10)(rng_) * hair_length;
            size = hair_box_size(hair_length, angle, curvature);
        } else if (mark.code == 's') {
            const double scale = std::uniform_real_distribution<double>(0.75, 1.65)(rng_);
            const double aspect = std::uniform_real_distribution<double>(0.8, 1.25)(rng_);
            size.width = std::max(3, cvRound(size.width * scale * aspect));
            size.height = std::max(3, cvRound(size.height * scale / aspect));
        }
        if (mark.code != 'h') {
            size.width = std::min(size.width, surface_.width);
            size.height = std::min(size.height, surface_.height);
        }
        auto position = random_position(size);
        if (!position) return std::nullopt;
        cv::Rect box(*position, size);
        cv::Scalar value = cv::Scalar::all(mark.code == 'd' ? 255 : 24);
        if (mark.code == 'b') value = cv::Scalar::all(std::uniform_int_distribution<int>(18, 115)(rng_));
        if (mark.code == 'h') value = cv::Scalar::all(std::uniform_int_distribution<int>(20, 105)(rng_));
        if (mark.code == 's') {
            static const cv::Scalar colors[] = {
                {90, 120, 225}, {65, 167, 87}, {210, 132, 76},
                {174, 89, 157}, {51, 169, 224}, {56, 97, 145},
            };
            value = colors[std::uniform_int_distribution<size_t>(0, std::size(colors) - 1)(rng_)];
        }
        SimulatedDefect defect{mark.name, box, value, angle, curvature, hair_length};
        if (mark.code == 'd' || mark.code == 's')
            defect.outline_shape = std::uniform_int_distribution<int>(0, 4)(rng_);
        paint_simulated_defect(image, defect);
        return defect;
    }

    void add(char code, const char* name, double width, double height, cv::Size fallback) {
        const auto pixels = [&](double mm, int resolution, double extent, int default_size, int limit) {
            return cvRound(std::clamp(fov_.valid() ? mm * resolution / extent : double(default_size),
                                      1., double(limit)));
        };
        marks_.push_back({code, name, {pixels(width, clean_.cols, fov_.width, fallback.width, surface_.width),
                                      pixels(height, clean_.rows, fov_.height, fallback.height, surface_.height)}});
    }

    std::optional<cv::Point> random_position(cv::Size size) {
        if (size.width > surface_.width || size.height > surface_.height) return std::nullopt;
        const int margin_x = std::min(16, (surface_.width - size.width) / 2);
        const int margin_y = std::min(16, (surface_.height - size.height) / 2);
        std::uniform_int_distribution<int> x(surface_.x + margin_x, surface_.br().x - size.width - margin_x);
        std::uniform_int_distribution<int> y(surface_.y + margin_y, surface_.br().y - size.height - margin_y);
        for (int attempt = 0; attempt < 32; ++attempt) {
            const cv::Point position{x(rng_), y(rng_)};
            if (mask_.empty() || cv::countNonZero(mask_(cv::Rect(position, size))) == size.area())
                return position;
        }
        // Find valid placements for irregular product masks that occupy little of their bounding box.
        cv::Mat valid;
        cv::erode(mask_, valid, cv::Mat::ones(size, CV_8U), {0, 0}, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
        std::vector<cv::Point> positions;
        cv::findNonZero(valid, positions);
        if (positions.empty()) return std::nullopt;
        return positions[std::uniform_int_distribution<size_t>(0, positions.size() - 1)(rng_)];
    }

    cv::Mat clean_, mask_;
    Fov fov_;
    cv::Rect surface_;
    std::vector<Mark> marks_;
    std::mt19937 rng_{std::random_device{}()};
};

static void capture(char** args, const Recipe& recipe, const CameraScan& scan = {},
                    const std::atomic_bool* cancelled = nullptr, bool reference_only = false,
                    const char* reference_path = "", bool connection_test = false) {
    const std::string mode = args[0], serial = args[1], address = args[2], interface = args[3];
    const bool sample_mode = mode == "virtual-gige-sample";
    const std::string pixel = args[4];
    const fs::path output = args[5];
    const auto fps = std::stof(args[6]);
    const auto exposure = std::stof(args[7]);
    const auto gain = std::stof(args[8]);
    unsigned int types = MV_GIGE_DEVICE | MV_VIR_GIGE_DEVICE;
    constexpr unsigned int card_types = MV_GENTL_CXP_DEVICE | MV_GENTL_CAMERALINK_DEVICE | MV_GENTL_XOF_DEVICE;
    if (mode == "card") types = card_types;
    if (mode == "discover") types |= card_types;
    const auto stopping = [&] { return stopped || (cancelled && cancelled->load()); };
    static std::mutex open_mutex;
    std::optional<Mvs> sdk;
    if (!cancelled || engine_context) sdk.emplace();
    std::unique_lock opening(open_mutex);
    if (stopping()) return;
    MV_CC_DEVICE_INFO_LIST list{};
    check(MV_CC_EnumDevices(types, &list), "Enumerate cameras");
    MV_CC_DEVICE_INFO* selected = nullptr;
    bool first = true;
    std::ostringstream discovered;
    if (mode == "discover") discovered << '[';
    for (unsigned i = 0; i < list.nDeviceNum; ++i) {
        auto* device = list.pDeviceInfo[i];
        const auto id = identify(*device);
        if (mode == "discover") {
            discovered << (first ? "" : ",") << "{\"mode\":" << quote(id.mode) << ",\"serial\":" << quote(id.serial)
                      << ",\"ip\":" << quote(id.address) << ",\"interface\":" << quote(id.interface)
                       << ",\"model\":" << quote(id.model)
                       << ",\"mvs_virtual\":" << (is_virtual_gige(*device) ? "true" : "false");
            append_dimensions(discovered, device);
            discovered << '}';
            first = false;
        } else if ((id.mode == mode || ((mode == "virtual-gige" || sample_mode) && is_virtual_gige(*device))) &&
                   (serial.empty() || id.serial == serial) &&
                   (address.empty() || id.address == address) && (interface.empty() || id.interface == interface)) {
            if (selected) throw std::runtime_error("More than one camera matches the binding");
            selected = device;
        }
    }
    if (mode == "discover") {
        discovered << "]";
        send_result(discovered.str());
        return;
    }
    if (!selected) throw std::runtime_error("No camera matches the binding");
    Camera camera;
    check(MV_CC_CreateHandle(&camera.handle, selected), "Create camera handle");
    check(MV_CC_OpenDevice(camera.handle, MV_ACCESS_Exclusive), "Open camera");
    camera.open = true;
    if (connection_test) {
        camera.close();
        send_result("{\"connected\":true}");
        return;
    }
    const auto line_rate_diagnostics = configure_scan(camera.handle, scan);
    std::string line_rate_json;
    if (scan.mode == "line_internal") {
        auto sdk_code = [](int code) {
            std::ostringstream value;
            value << "\"0x" << std::hex << std::uppercase << static_cast<uint32_t>(code) << "\"";
            return value.str();
        };
        auto sdk_value = [](int status, const std::string& value) {
            return status == MV_OK ? value : std::string("null");
        };
        line_rate_json = ",\"line_rate_sdk\":{\"requested\":" + std::to_string(line_rate_diagnostics.requested) +
            ",\"write_rc\":" + sdk_code(line_rate_diagnostics.write_status) +
            ",\"configured\":" + sdk_value(line_rate_diagnostics.configured_status, std::to_string(line_rate_diagnostics.configured)) +
            ",\"configured_rc\":" + sdk_code(line_rate_diagnostics.configured_status) +
            ",\"resulting_line\":" + sdk_value(line_rate_diagnostics.resulting_status, std::to_string(line_rate_diagnostics.resulting)) +
            ",\"resulting_line_rc\":" + sdk_code(line_rate_diagnostics.resulting_status) +
            ",\"resulting_fps\":" + sdk_value(line_rate_diagnostics.frame_status, std::to_string(line_rate_diagnostics.frame_rate)) +
            ",\"resulting_fps_rc\":" + sdk_code(line_rate_diagnostics.frame_status) + "}";
    }
    const bool virtual_device = is_virtual_gige(*selected);
    if (pixel != "Auto") {
        int status = MV_CC_SetEnumValueByString(camera.handle, "PixelFormat", pixel.c_str());
        // MVS may expose the same packed RGB/BGR format under either symbolic name.
        if (status != MV_OK && (pixel == "RGB8" || pixel == "BGR8" ||
                                pixel == "RGB8Packed" || pixel == "BGR8Packed")) {
            const auto format = pixel.front() == 'R' ? PixelType_Gvsp_RGB8_Packed : PixelType_Gvsp_BGR8_Packed;
            status = MV_CC_SetEnumValue(camera.handle, "PixelFormat", format);
        }
        check(status, "Set pixel format");
    }
    if (exposure > 0) {
        check(MV_CC_SetEnumValueByString(camera.handle, "ExposureAuto", "Off"), "Disable auto exposure");
        check(MV_CC_SetFloatValue(camera.handle, "ExposureTime", exposure), "Set exposure");
    }
    if (gain >= 0) {
        check(MV_CC_SetEnumValueByString(camera.handle, "GainAuto", "Off"), "Disable auto gain");
        check(MV_CC_SetFloatValue(camera.handle, "Gain", gain), "Set gain");
    }
    if (fps > 0 && scan.mode == "area") {
        bool frame_rate_enabled = false;
        const int frame_rate_status = MV_CC_GetBoolValue(camera.handle, "AcquisitionFrameRateEnable",
                                                          &frame_rate_enabled);
        if (frame_rate_status == MV_OK) {
            int set_status = frame_rate_enabled ? MV_OK :
                MV_CC_SetBoolValue(camera.handle, "AcquisitionFrameRateEnable", true);
            if (set_status == MV_OK)
                set_status = MV_CC_SetFloatValue(camera.handle, "AcquisitionFrameRate", fps);
            if (set_status != MV_OK && !virtual_device)
                check(set_status, "Set camera frame rate");
        } else if (!virtual_device) {
            check(frame_rate_status, "Read camera frame rate capability");
        }
    }
    auto dimension = [&](const char* name, int configured) {
        if (configured > 0) return int64_t(configured);
        MVCC_INTVALUE_EX value{};
        return MV_CC_GetIntValueEx(camera.handle, name, &value) == MV_OK ? int64_t(value.nCurValue) : 0;
    };
    Recipe capture_recipe = recipe;
    std::shared_ptr<TissueRoll> tissue;
    std::optional<DefectSimulator> simulation;
    if (virtual_device && !reference_only &&
        (scan.mode == "area" || scan.mode == "line_internal" || scan.mode == "line_device")) {
        capture_recipe.transmitted = recipe.has('d');
        capture_recipe.reference_mask.release(); // Simulated holes use the same bright-pixel test for either source.
      if (scan.mode != "area") {
        if (!reference_path[0]) throw std::runtime_error("MVS 虚拟线阵相机需要先保存良品参考图");
        simulation.emplace(load_reference_image(reference_path), recipe, scan.fov, true);
      } else if (sample_mode) {
            const auto width = dimension("Width", scan.width), height = dimension("Height", scan.height);
            if (width < 1 || height < 1 || uint64_t(width) > max_image_pixels / uint64_t(height))
                throw std::runtime_error("无法获取内置样例所需的相机帧尺寸");
            const bool color = recipe.has('s');
            const Fov view = scan.fov.valid() ? scan.fov : Fov{300, 300.0 * height / width};
            fs::path sample = WHITE_TISSUE_SAMPLE;
            if (reference_path[0]) {
                const fs::path filename = reference_path;
                if (filename != filename.filename() || filename == "." || filename == "..")
                    throw std::runtime_error("模拟样例必须是 samples 目录中的图片文件名");
                sample = sample.parent_path() / filename;
                if (fs::is_symlink(sample) || !fs::is_regular_file(sample))
                    throw std::runtime_error("找不到所选模拟样例图片");
            }
            tissue = std::make_shared<TissueRoll>(sample.c_str(), width, height, color ? 2 : 1, 300, view,
                                                  scan.fov.valid() ? scan.placement.x : 0, color, true);
            if (color) set_color_reference(capture_recipe, tissue->clean);
            simulation.emplace(tissue->clean, recipe, view, false);
        } else {
            if (!reference_path[0]) throw std::runtime_error("MVS 虚拟相机需要先保存良品参考图");
            simulation.emplace(load_reference_image(reference_path), recipe, scan.fov, true);
        }
    }
    const auto reference_size = simulation ? simulation->size() :
        recipe.has('s') ? recipe.color_reference.size() : recipe.reference_mask.size();
    if (!reference_size.empty()) {
        const auto width = dimension("Width", scan.width);
        const auto height = dimension("Height", scan.height);
        if ((width && width != reference_size.width) || (height && height != reference_size.height))
            throw std::runtime_error("参考图尺寸与相机帧尺寸不同，请在设备配置中调整参考图");
    }
    cv::Mat warmup;
#ifdef WITH_OPENCV_CUDA
    const bool gpu_mode = cuda_requested();
    const bool default_warmup = gpu_mode;
#else
    const bool default_warmup = false;
#endif
    const bool use_warmup = engine_context ? engine_context->options.warmup.value_or(default_warmup) : default_warmup;
    if (!reference_only && use_warmup) {
        try {
            warmup = tissue ? tissue->clean : simulation ? simulation->clean() : camera_warmup_image(camera.handle);
            if (warmup.empty()) std::cerr << "Detection warmup skipped: camera dimensions or pixel format unavailable\n";
        } catch (const cv::Exception& error) {
            std::cerr << "Detection warmup image unavailable: " << error.what() << '\n';
        }
    }
    opening.unlock();
    int detectors = scan.detectors;
#ifdef WITH_OPENCV_CUDA
    // A grouped camera owns one detector and one CUDA stream. Other cameras
    // still run their capture, detection and writing on separate threads.
    if (cancelled && gpu_mode) detectors = 1;
#endif
    const auto warmup_started = Clock::now();
    std::optional<Pipeline> pipeline;
    if (!reference_only)
        pipeline.emplace(capture_recipe, output, scan.fov, cv::Mat{}, scan.placement, 0, 0, detectors,
                         scan.writers, std::move(warmup));
    PipelineCounters reference_counters;
    auto& counters = pipeline ? pipeline->counters : reference_counters;
    // Release the SDK connection before draining queued detections and evidence.
    struct CloseBeforeDrain {
        Camera& camera;
        ~CloseBeforeDrain() { camera.close(); }
    } close_before_drain{camera};
    if (stopping()) return;
    const auto warmup_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - warmup_started).count();
    int start_status;
    {
        std::lock_guard lock(open_mutex);
        if (stopping()) return;
        start_status = MV_CC_StartGrabbing(camera.handle);
    }
    check(start_status, "Start camera capture");
    camera.grabbing = true;
    if (pipeline) {
        send_result("{\"event\":\"ready\",\"warmup_frames\":" + std::to_string(pipeline->warmed_frames()) +
                    ",\"warmup_ms\":" + std::to_string(warmup_ms) +
                    line_rate_json +
                    (simulation ? ",\"defect_injection\":true}" : "}"));
        send_result("{\"event\":\"threads\",\"counts\":[1," + std::to_string(detectors) + "," +
                    std::to_string(scan.writers) + "]}");
    }
    unsigned long index = 0;
    uint64_t previous = 0, position_frame = 0;
    auto last_frame_at = Clock::now();
    const auto reference_deadline = last_frame_at + std::chrono::seconds(8);
    const bool track_roll = scan.mode == "area" && scan.speed > 0 && scan.fov.valid() && scan.placement.row;
    const auto roll_origin = scan.speed > 0
        ? Clock::time_point(std::chrono::milliseconds(scan.epoch_ms)) : last_frame_at;
    const double roll_speed = scan.speed > 0 ? scan.speed : 250;
    // Virtual GigE may miss a polling interval while its host generates the next frame.
    const auto virtual_idle_limit = std::chrono::duration<double>(fps > 0 ? std::max(5.0, 3.0 / fps) : 5.0);
    while (!stopping() && (!pipeline || pipeline->healthy())) {
        if (reference_only && Clock::now() >= reference_deadline)
            throw std::runtime_error("采集参考图超时：未收到完整帧，请检查相机或触发信号");
        MV_FRAME_OUT frame{};
        const int status = MV_CC_GetImageBuffer(camera.handle, &frame, 1000);
        if (stopping()) {
            if (status == MV_OK) MV_CC_FreeImageBuffer(camera.handle, &frame);
            break;
        }
        const auto received_at = Clock::now();
        if (status != MV_OK) {
            if (static_cast<unsigned>(status) == MV_E_NODATA &&
                (reference_only || scan.mode != "area" || (virtual_device && received_at - last_frame_at < virtual_idle_limit)))
                continue;
            ++counters.sdk_errors;
            check(status, "Read camera frame");
        }
        last_frame_at = received_at;
        const double roll_y = std::chrono::duration<double>(received_at - roll_origin).count() * roll_speed -
                              scan.placement.y;
        ++counters.received;
        ++index;
        std::shared_ptr<cv::Mat> image;
        std::vector<SimulatedDefect> simulated_defect;
        const auto info = frame.stFrameInfo;
        const uint64_t frame_number = info.nFrameNum;
        if (index > 1) {
            uint64_t advance = 1;
            if (frame_number > previous) advance = frame_number - previous;
            else if (previous >= 0xf000 && previous <= 0xffff && frame_number < 0x1000)
                advance = 0x10000 - previous + frame_number;
            else if (previous >= 0xfffff000 && frame_number < 0x1000)
                advance = 0x100000000ULL - previous + frame_number;
            counters.frame_gaps += advance - 1;
            position_frame += advance;
        }
        previous = frame_number;
        {
            struct Release {
                void* handle;
                MV_FRAME_OUT& frame;
                ~Release() { MV_CC_FreeImageBuffer(handle, &frame); }
            } release{camera.handle, frame};
            if (info.nLostPacket) {
                ++counters.incomplete;
                counters.lost_packets += info.nLostPacket;
                continue;
            }
            const uint64_t source_size = info.nFrameLenEx ? info.nFrameLenEx : info.nFrameLen;
            const auto size = uint64_t(info.nWidth) * info.nHeight;
            if (!size || !frame.pBufAddr || source_size > std::numeric_limits<unsigned int>::max() ||
                size > max_image_pixels) {
                ++counters.convert_errors;
                continue;
            }
            image = pipeline ? pipeline->acquire() : std::make_shared<cv::Mat>();
            if (!image) continue;
            const bool mono = info.enPixelType == PixelType_Gvsp_Mono8 && source_size == size;
            if (simulation && (simulation->size() != cv::Size(info.nWidth, info.nHeight) ||
                               simulation->channels() != (mono ? 1 : 3)))
                throw std::runtime_error("仿真底图尺寸或色彩通道与相机实际输出不同");
            try {
                if (simulation) {
                    const auto injection = engine_context && engine_context->take_injection
                        ? engine_context->take_injection() : DefectInjection{};
                    simulated_defect = simulation->draw(*image, injection, capture_recipe, scan.fov);
                } else if (mono) {
                    image->create(info.nHeight, info.nWidth, CV_8UC1);
                    std::copy_n(frame.pBufAddr, size, image->data);
                } else {
                    image->create(info.nHeight, info.nWidth, CV_8UC3);
                    MV_CC_PIXEL_CONVERT_PARAM_EX convert{};
                    convert.nWidth = info.nWidth;
                    convert.nHeight = info.nHeight;
                    convert.enSrcPixelType = info.enPixelType;
                    convert.pSrcData = frame.pBufAddr;
                    convert.nSrcDataLen = source_size;
                    convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
                    convert.pDstBuffer = image->data;
                    convert.nDstBufferSize = size * 3;
                    check(MV_CC_ConvertPixelTypeEx(camera.handle, &convert), "Convert camera pixels");
                    if (convert.nDstLen != size * 3) throw std::runtime_error("Unexpected converted frame length");
                }
            } catch (const std::exception& error) {
                ++counters.convert_errors;
                std::cerr << error.what() << '\n';
                continue;
            }
        }
        if (!reference_only && engine_context && engine_context->save_reference_sample)
            engine_context->save_reference_sample(*image, frame_number);
        if (reference_only) {
            camera.close();
            if (!cv::imwrite(output.string(), *image, {cv::IMWRITE_PNG_COMPRESSION, 1}))
                throw std::runtime_error("无法写入参考图");
            send_result("{\"width\":" + std::to_string(image->cols) +
                        ",\"height\":" + std::to_string(image->rows) + "}");
            return;
        }
        pipeline->submit({std::move(image), index, frame_number,
                         simulation && scan.mode == "area" ? "area_roll" : nullptr, position_frame,
                         track_roll ? std::optional<double>{roll_y} : std::nullopt,
                         std::chrono::duration_cast<std::chrono::milliseconds>(received_at.time_since_epoch()).count(),
                         tissue ? "white_tissue" : simulation ? "camera_reference" : nullptr, simulated_defect,
                         tissue ? std::optional<SampleEvidence>{SampleEvidence{tissue, simulated_defect}} : std::nullopt});
    }
    if (reference_only) throw std::runtime_error("参考图采集已取消");
}

static void capture_command(int argc, char** argv, const std::atomic_bool* cancelled = nullptr,
                            bool reference_only = false) {
    CameraScan scan;
    std::optional<int> offset_x;
    if (std::string_view(argv[argc - 1]).substr(0, 11) == "--offset-x=")
        offset_x = std::stoi(argv[--argc] + 11);
    if (argc >= 23)
        scan = {argv[17], std::stoi(argv[18]), std::stoi(argv[19]), std::stoi(argv[20]),
                {std::stod(argv[21]), std::stod(argv[22])}, {}};
    scan.offset_x = offset_x;
    if (argc >= 31)
        scan.placement = {std::stod(argv[27]), std::stod(argv[28]), std::stoi(argv[29]),
                          std::stoi(argv[30]) != 0};
    if (argc >= 35) {
        scan.speed = std::stod(argv[31]);
        scan.epoch_ms = std::stoll(argv[32]);
        scan.detectors = std::stoi(argv[33]);
        scan.writers = std::stoi(argv[34]);
    }
    const bool has_spot_radius = argc == 33 || argc == 37;
    const double stain_area = (argc == 32 || argc == 36 || has_spot_radius) ?
                              std::stod(argv[argc - (has_spot_radius ? 2 : 1)]) :
                              (scan.speed > 0 && scan.fov.valid() ? 1 : 0);
    const bool sample = std::string_view(argv[2]) == "virtual-gige-sample";
    auto recipe = reference_only ? Recipe{} : recipe_from(argv + 11, argc >= 31 ? argv + 23 : nullptr,
                                                        stain_area, has_spot_radius ? argv[argc - 1] : nullptr, !sample);
    capture(argv + 2, recipe, scan, cancelled, reference_only, reference_only ? "" : argv[16]);
}

static void capture_group() {
    std::signal(SIGPIPE, SIG_IGN);
    Mvs sdk;
    struct Worker {
        std::atomic_bool cancelled{false};
        std::atomic_bool finished{false};
        std::thread thread;
    };
    std::map<std::string, std::unique_ptr<Worker>> workers;
    struct JoinWorkers {
        decltype(workers)& active;
        ~JoinWorkers() {
            for (auto& entry : active) entry.second->cancelled = true;
            for (auto& entry : active)
                if (entry.second->thread.joinable()) entry.second->thread.join();
        }
    } join_workers{workers};
    // Poll the control pipe so termination also works while stdin is idle.
    std::string buffer;
    while (!stopped) {
        pollfd input{STDIN_FILENO, POLLIN, 0};
        if (poll(&input, 1, 100) <= 0) continue;
        char chunk[4096];
        const auto count = read(STDIN_FILENO, chunk, sizeof(chunk));
        if (count <= 0) break;
        buffer.append(chunk, count);
        size_t newline;
        while ((newline = buffer.find('\n')) != std::string::npos) {
            std::istringstream command(buffer.substr(0, newline));
            buffer.erase(0, newline + 1);
            std::string action, route;
            command >> action >> route;
            if (route.empty()) continue;
            for (auto it = workers.begin(); it != workers.end();) {
                if (it->second->finished.load()) {
                    it->second->thread.join();
                    it = workers.erase(it);
                } else {
                    ++it;
                }
            }
            const auto existing = workers.find(route);
            if (action == "stop") {
                if (existing != workers.end()) existing->second->cancelled = true;
                continue;
            }
            if (action != "start" || existing != workers.end()) continue;
            std::vector<std::string> args{"inspection_engine", "capture"};
            std::string arg;
            while (command >> std::quoted(arg)) args.push_back(arg);
            auto& worker = workers[route];
            worker = std::make_unique<Worker>();
            worker->thread = std::thread([route, args = std::move(args), state = worker.get()]() mutable {
                result_route = route;
                std::string error;
                try {
                    if (args.size() != 36 && args.size() != 37 && args.size() != 38)
                        throw std::runtime_error("Invalid grouped capture arguments");
                    std::vector<char*> argv;
                    for (auto& value : args) argv.push_back(value.data());
                    capture_command(argv.size(), argv.data(), &state->cancelled);
                } catch (const std::exception& failure) {
                    error = failure.what();
                }
                try {
                    send_result("{\"event\":\"ended\",\"error\":" + quote(error) + "}");
                } catch (const std::exception&) {
                    // The controller closed the result pipe while exiting.
                }
                state->finished = true;
            });
        }
    }
}

#endif

static int engine_command(int argc, char** argv) {
        const std::string command = argc > 1 ? argv[1] : "";
        if (command == "interfaces" && argc == 2) {
#ifdef WITH_MVS
            Mvs sdk;
            MV_INTERFACE_INFO_LIST interfaces{};
            check(MV_CC_EnumInterfaces(MV_CXP_INTERFACE | MV_CAMERALINK_INTERFACE | MV_XOF_INTERFACE |
                                       MV_XOC_INTERFACE | MV_VIR_INTERFACE, &interfaces),
                  "Enumerate frame grabber interfaces");
            std::ostringstream result;
            result << '[';
            for (unsigned i = 0; i < interfaces.nInterfaceNum; ++i) {
                const auto* item = interfaces.pInterfaceInfos[i];
                if (i) result << ',';
                result << "{\"id\":" << quote(field(item->chInterfaceID))
                       << ",\"name\":" << quote(field(item->chDisplayName))
                       << ",\"model\":" << quote(field(item->chModelName))
                       << ",\"serial\":" << quote(field(item->chSerialNumber)) << '}';
            }
            result << ']';
            send_result(result.str());
#else
            send_result("[]");
#endif
        } else if (command == "opencv-info" && argc == 2) {
#ifdef WITH_OPENCV_CUDA
            const bool built_with_cuda = true;
#else
            const bool built_with_cuda = false;
#endif
            const int devices = cuda_device_count();
            std::ostringstream info;
            info << std::boolalpha << "{\"opencv_version\":\"" << CV_VERSION
                 << "\",\"cuda_built\":" << built_with_cuda << ",\"cuda_devices\":" << devices
                 << ",\"cuda_enabled\":" << (devices > 0 && cuda_requested()) << "}";
            send_result(info.str());
#ifdef WITH_OPENCV_CUDA
        } else if (command == "verify-blackhat" && argc >= 5 && (argc - 2) % 3 == 0) {
            if (!cuda_device_count()) throw std::runtime_error("No CUDA device available for blackhat verification");
            int status = 0;
            for (int index = 2; index < argc; index += 3) {
                const auto image = gray(cv::imread(argv[index], cv::IMREAD_UNCHANGED));
                const int size = std::stoi(argv[index + 1]), contrast = std::stoi(argv[index + 2]);
                const int differences = blackhat_mask_differences(image, size, contrast);
                const int fused_differences = blackhat_mask_differences(image, size, contrast, true);
                send_result("{\"differences\":" + std::to_string(differences) +
                            ",\"fused_differences\":" + std::to_string(fused_differences) +
                            ",\"pixels\":" + std::to_string(image.total()) + "}");
                if (differences != 0 || fused_differences != 0) status = 1;
            }
            return status;
        } else if (command == "verify-gpu-postprocess" && argc == 2) {
            if (!cuda_device_count()) throw std::runtime_error("No CUDA device available for postprocess verification");
            cv::Mat frame(1200, 1800, CV_8UC3);
            cv::RNG random(12345);
            random.fill(frame, cv::RNG::UNIFORM, 0, 256);
            CudaDetection gpu;
            gpu.gray(frame);
            const std::vector<cv::Rect> regions{{21, 35, 1150, 720}, {1350, 800, 300, 240}};
            std::vector<cv::Mat> crops;
            gpu.crop_evidence(regions, crops);
            int crop_max_difference = 0;
            for (size_t i = 0; i < regions.size(); ++i) {
                const auto expected = crop_defect_pixels(frame, regions[i]);
                cv::Mat delta;
                cv::absdiff(expected, crops[i], delta);
                double maximum = 0;
                cv::minMaxLoc(delta.reshape(1), nullptr, &maximum);
                crop_max_difference = std::max(crop_max_difference, static_cast<int>(maximum));
            }

            cv::Mat mask = cv::Mat::zeros(1024, 1024, CV_8UC1);
            for (int i = 0; i < 12; ++i)
                cv::line(mask, {30 + i * 7, 50 + i * 35}, {360 + i * 3, 280 + i * 35},
                         cv::Scalar(255), 1, cv::LINE_8);
            cv::cuda::GpuMat gpu_mask;
            gpu_mask.upload(mask);
            const auto components = gpu.label(gpu_mask, CudaPhase::dark_ccl);
            std::vector<std::vector<cv::Point>> points;
            const bool compacted = gpu.component_points(components, CudaPhase::dark_ccl, false, points);
            int geometry_mismatches = compacted ? 0 : 1;
            if (compacted) {
                for (size_t i = 0; i < components.size(); ++i) {
                    const auto expected_mask = gpu.component_mask(components[i], CudaPhase::dark_ccl, false);
                    std::vector<cv::Point> expected_points;
                    cv::findNonZero(expected_mask, expected_points);
                    if (expected_points != points[i]) {
                        ++geometry_mismatches;
                        continue;
                    }
                    const auto a = cv::minAreaRect(expected_points), b = cv::minAreaRect(points[i]);
                    if (a.center != b.center || a.size != b.size || a.angle != b.angle) ++geometry_mismatches;
                }
            }
            constexpr int repeats = 20;
            const auto measure = [](auto&& operation) {
                const auto begin = std::chrono::steady_clock::now();
                operation();
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            };
            auto cpu_crop = [&] { for (const auto& region : regions) (void)crop_defect_pixels(frame, region); };
            auto gpu_crop = [&] { std::vector<cv::Mat> output; gpu.crop_evidence(regions, output); };
            cpu_crop(); gpu_crop();
            double cpu_crop_ms = 0, gpu_crop_ms = 0;
            for (int i = 0; i < repeats; ++i) {
                cpu_crop_ms += measure(cpu_crop);
                gpu_crop_ms += measure(gpu_crop);
            }
            auto cpu_geometry = [&] {
                std::vector<cv::Mat> masks;
                if (!gpu.component_masks(components, CudaPhase::dark_ccl, false, masks))
                    throw std::runtime_error("Synthetic geometry masks exceeded their batch budget");
                for (const auto& component_mask : masks) {
                    std::vector<cv::Point> input_points;
                    cv::findNonZero(component_mask, input_points);
                    (void)cv::minAreaRect(input_points);
                }
            };
            auto gpu_geometry_measure = [&] {
                std::vector<std::vector<cv::Point>> input_points;
                if (!gpu.component_points(components, CudaPhase::dark_ccl, false, input_points))
                    throw std::runtime_error("Synthetic point compaction was not applicable");
                for (const auto& component_points : input_points) (void)cv::minAreaRect(component_points);
            };
            cpu_geometry(); gpu_geometry_measure();
            double cpu_geometry_ms = 0, gpu_geometry_ms = 0;
            for (int i = 0; i < repeats; ++i) {
                cpu_geometry_ms += measure(cpu_geometry);
                gpu_geometry_ms += measure(gpu_geometry_measure);
            }
            send_result("{\"crop_max_pixel_difference\":" + std::to_string(crop_max_difference) +
                        ",\"geometry_components\":" + std::to_string(components.size()) +
                        ",\"geometry_mismatches\":" + std::to_string(geometry_mismatches) +
                        ",\"geometry_compacted\":" + (compacted ? "true" : "false") +
                        ",\"crop_cpu_ms_per_iteration\":" + std::to_string(cpu_crop_ms / repeats) +
                        ",\"crop_gpu_ms_per_iteration\":" + std::to_string(gpu_crop_ms / repeats) +
                        ",\"geometry_cpu_ms_per_iteration\":" + std::to_string(cpu_geometry_ms / repeats) +
                        ",\"geometry_gpu_ms_per_iteration\":" + std::to_string(gpu_geometry_ms / repeats) + "}");
            return crop_max_difference > 1 || geometry_mismatches ? 1 : 0;
#endif
        } else if (command == "verify-cpu-blackhat" && argc >= 5 && (argc - 2) % 3 == 0) {
            int status = 0;
            for (int index = 2; index < argc; index += 3) {
                const auto image = gray(cv::imread(argv[index], cv::IMREAD_UNCHANGED));
                const int size = std::stoi(argv[index + 1]), contrast = std::stoi(argv[index + 2]);
                if (!supports_fast_cpu_blackhat(image, size) || contrast < 0 || contrast > 255)
                    throw std::runtime_error("CPU blackhat verification needs Mono8, kernel 7 or 21, and contrast 0–255");
                const auto& kernel = spot_blackhat_kernel(size);
                const auto expected = opencv_cpu_blackhat_mask(image, kernel, contrast);
                const auto actual = fast_cpu_blackhat_mask(image, kernel, contrast);
                const int differences = cv::countNonZero(expected != actual);
                send_result("{\"differences\":" + std::to_string(differences) +
                            ",\"pixels\":" + std::to_string(image.total()) + "}");
                if (differences != 0) status = 1;
            }
            return status;
        } else if (command == "validate-reference" && argc == 3) {
            reference_info(load_reference_image(argv[2]), argv[2]);
        } else if (command == "adapt-reference" && argc == 7) {
            adapt_reference(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]), argv[6]);
        } else if (command == "mean-reference-samples" && argc == 4) {
            mean_reference_samples(argv[2], argv[3]);
        } else if (command == "crop-evidence" && argc == 7) {
            const cv::Mat image = cv::imread(argv[2], cv::IMREAD_COLOR);
            const cv::Rect box(std::stoi(argv[3]), std::stoi(argv[4]),
                               std::stoi(argv[5]), std::stoi(argv[6]));
            std::vector<unsigned char> encoded;
            if (!cv::imencode(".jpg", crop_defect(image, box).pixels, encoded))
                throw std::runtime_error("Cannot encode defect crop");
            if (engine_context)
                engine_context->emit(std::string(encoded.begin(), encoded.end()));
            else if (std::fwrite(encoded.data(), 1, encoded.size(), protocol) != encoded.size() ||
                std::fflush(protocol) != 0)
                throw std::runtime_error("Cannot encode defect crop");
        } else if (command == "virtual-area" && (argc == 27 || (argc >= 30 && argc <= 34))) {
            const auto threads = argc >= 30 ? std::array{std::stoi(argv[27]), std::stoi(argv[28]), std::stoi(argv[29])}
                                            : std::array{1, 1, 1};
            std::optional<bool> color_mode;
            if (argc == 34) {
                const std::string role = argv[33];
                if (role != "mono" && role != "color") throw std::runtime_error("Invalid virtual area sensor mode");
                color_mode = role == "color";
            }
            simulate_area(argv + 2, recipe_from(argv + 17, argv + 23, argc >= 32 ? std::stod(argv[31]) : 1,
                                                argc >= 33 ? argv[32] : nullptr),
                          threads, argc >= 31 ? std::stoi(argv[30]) : 300, color_mode);
        } else if (command == "virtual-line" && (argc == 15 || argc == 17 || argc == 25 || argc == 26 || argc == 27)) {
            std::string trigger = argv[5];
            if (trigger != "On" && trigger != "Off") throw std::runtime_error("Invalid trigger mode");
            simulate_line(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]),
                          trigger == "On", argv[6], argv[7], argv[8], recipe_from(argv + 9, argc >= 25 ? argv + 17 : nullptr,
                                      argc >= 26 ? std::stod(argv[25]) : 0, argc == 27 ? argv[26] : nullptr),
                          argc >= 17 ? Fov{std::stod(argv[15]), std::stod(argv[16])} : Fov{},
                          argc >= 25 ? argv[21] : "full",
                          argc >= 25 ? Placement{std::stod(argv[22]), std::stod(argv[23]), std::stoi(argv[24])}
                                     : Placement{});
        } else if ((command == "replay" && (argc == 10 || argc == 16 || argc == 17 || argc == 18)) ||
                   (command == "trial-replay" && (argc == 22 || argc == 23))) {
            const bool trial = command == "trial-replay";
            auto image = cv::imread(argv[2], cv::IMREAD_UNCHANGED);
            if (trial) {
                if (image.empty() || image.depth() != CV_8U ||
                    (image.channels() != 1 && image.channels() != 3 && image.channels() != 4))
                    throw std::runtime_error("请上传 8 位灰度、三通道或四通道彩色待检图");
                const int channels = std::stoi(argv[20]);
                const std::string pixel_format = argv[21];
                if (channels == 1 && image.channels() > 1)
                    image = gray(image);
                else if (channels == 3) {
                    if (image.channels() == 4) cv::cvtColor(image, image, cv::COLOR_BGRA2BGR);
                    if (pixel_format == "BayerRG8") image = bayer_rg8_input(image);
                }
                if (channels && image.channels() != channels)
                    throw std::runtime_error("待检图的黑白或彩色通道与相机配置不同");
            }
            Inspection result;
            result.index = result.frame = 1;
            result.size = image.size();
            if (argc >= 16) result.fov = {std::stod(argv[10]), std::stod(argv[11])};
            const auto recipe = recipe_from(argv + 4, argc >= 16 ? argv + 12 : nullptr,
                                            argc >= 17 ? std::stod(argv[16]) : 0, argc >= 18 ? argv[17] : nullptr,
                                            true, trial ? image.size() : cv::Size{});
            if (trial && argc == 23) {
                const std::string_view selected = argv[22];
                if (selected.size() != 1 || std::string_view("bhds").find(selected.front()) == std::string_view::npos ||
                    !recipe.has(selected.front()))
                    throw std::runtime_error("试检缺陷类型未启用或无效");
                result.trial_defect = selected.front();
            }
            inspect(result, image, recipe);
            if (!trial && !result.detect_error && !result.defects.empty())
                result.frame_original = std::make_shared<cv::Mat>(image);
            write_inspection(result, argv[3]);
            if (trial) {
                if (result.trial_defect && !result.detect_error) {
                    const std::string_view kind = result.trial_defect == 'b' ? "black_spot" :
                        result.trial_defect == 'h' ? "hair" : result.trial_defect == 'd' ? "damage" : "color_stain";
                    std::vector<Defect> selected;
                    for (const auto& defect : result.defects)
                        if (defect.kind == kind) selected.push_back(defect);
                    result.trial_stages.emplace_back("detections", render_full_frame_result(image, selected));
                    for (const auto& [name, pixels] : result.trial_stages)
                        if (!cv::imwrite((fs::path(argv[3]) / ("stage-" + name + ".png")).string(),
                                         pixels, {cv::IMWRITE_PNG_COMPRESSION, 1}))
                            throw std::runtime_error("无法保存试检中间图");
                }
                cv::Mat preview;
                const auto scale = 1600.0 / std::max(image.cols, image.rows);
                if (scale < 1) cv::resize(image, preview, {std::max(1, cvRound(image.cols * scale)),
                                                         std::max(1, cvRound(image.rows * scale))}, 0, 0, cv::INTER_AREA);
                else preview = image;
                if (!cv::imwrite((fs::path(argv[3]) / "preview.jpg").string(), preview))
                    throw std::runtime_error("无法保存试检预览");
            }
            publish_inspection(result);
#ifdef WITH_MVS
        } else if (command == "discover" && argc == 2) {
            std::string mode = "discover", zero = "0", empty;
            char* args[] = {mode.data(), empty.data(), empty.data(), empty.data(), empty.data(),
                            empty.data(), zero.data(), zero.data(), zero.data()};
            capture(args, {});
        } else if (command == "test-card-connection" && argc == 4) {
            if (!*argv[2] || !*argv[3]) throw std::runtime_error("Camera serial and interface are required");
            std::string mode = "card", zero = "0", empty;
            char* args[] = {mode.data(), argv[2], empty.data(), argv[3], empty.data(),
                            empty.data(), zero.data(), zero.data(), zero.data()};
            capture(args, {}, {}, nullptr, false, "", true);
        } else if ((command == "capture" || command == "capture-reference") &&
                   (argc == 17 || argc == 23 || argc == 31 || argc == 32 || argc == 33 ||
                    argc == 35 || argc == 36 || argc == 37 ||
                    ((argc == 34 || argc == 38) && std::string_view(argv[argc - 1]).substr(0, 11) == "--offset-x="))) {
            capture_command(argc, argv, engine_context ? engine_context->cancelled : nullptr,
                            command == "capture-reference");
        } else if (command == "capture-group" && argc == 2) {
            capture_group();
#endif
        } else {
            throw std::runtime_error("Invalid command or engine built without MVS");
        }
        return 0;
}

int main(int argc, char** argv) {
    const int output = dup(STDOUT_FILENO);
    if (output < 0) return 1;
    protocol = fdopen(output, "w");
    // Some MVS builds print diagnostics to stdout, even for successful discovery.
    if (!protocol || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;
    std::signal(SIGTERM, [](int) { stopped = 1; });
    std::signal(SIGINT, [](int) { stopped = 1; });
    cv::setNumThreads(1);
    try {
        if (argc == 4 && std::string_view(argv[1]) == "collector") {
            if ((std::string_view(argv[2]) == "-" || std::string_view(argv[2]) == "--stdio")) dup2(fileno(protocol), STDOUT_FILENO);
            return run_collector(argv[2], argv[3], [](std::vector<std::string>& args, EngineContext& context) {
                EngineContextScope scope(&context);
                std::vector<char*> raw;
                for (auto& argument : args) raw.push_back(argument.data());
                if (engine_command(raw.size(), raw.data())) throw std::runtime_error("Engine command failed");
            }, [] { return stopped != 0; });
        }
        return engine_command(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
