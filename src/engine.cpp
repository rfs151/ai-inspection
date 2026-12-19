#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cuda_detection.h"
#include "cpu_blackhat.h"
#include "cpu_mono.h"
#include "collector.h"
#include "pipeline.h"
#include "evidence_crop.h"
#include "reference_image.h"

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
#include <future>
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
    cv::Mat color_reference;
    double spot_mm = 0, hair_mm = 0, damage_mm2 = 0, delta_e = 5;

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
    cv::Mat output;
    if (image.empty() || image.depth() != CV_8U)
        throw std::runtime_error("Expected a nonempty 8-bit image");
    if (image.channels() == 1) return image;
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
    const auto adapted = adapt_reference_pixels(load_reference_image(original), width, height, color);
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
    const auto mean = mean_reference_images(files);
    if (!cv::imwrite(output.string(), mean, {cv::IMWRITE_PNG_COMPRESSION, 1}))
        throw std::runtime_error("无法写入均值参考图");
    reference_info(mean, output.string().c_str());
}

// Only used to place injected defects on the product in an MVS reference image.
// It must never restrict the area inspected by a detector.
#ifdef WITH_MVS
static cv::Mat injection_surface(const cv::Mat& image) {
    cv::Mat mask;
    cv::threshold(gray(image), mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    const auto foreground = size_t(cv::countNonZero(mask));
    if (!foreground || foreground == mask.total()) return {};
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    mask.setTo(0);
    cv::drawContours(mask, contours, -1, cv::Scalar(255), cv::FILLED);
    return mask;
}
#endif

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
                  std::stoi(args[4]), {}};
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
    if (load_reference && args[5][0] && recipe.has('s')) {
        auto reference = cv::imread(args[5], cv::IMREAD_UNCHANGED);
        if (!reference.empty() && !reference_size.empty() && reference.size() != reference_size)
            cv::resize(reference, reference, reference_size, 0, 0, cv::INTER_LINEAR);
        set_color_reference(recipe, reference);
    }
    return recipe;
}

struct Placement {
    double x = 0, y = 0;
    int row = 0;
    bool cumulative = false;
    double frame_pitch = 0;
};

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
    double host_input = 0, host_grayscale = 0, host_component_readback = 0;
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

// Phase bits select horizontal and vertical reflection. Cache only the
// horizontal copy: line acquisition can read either buffer bottom-to-top.
struct MirrorFrames {
    cv::Mat horizontal, mean;

    explicit MirrorFrames(const cv::Mat& base) {
        if (base.depth() != CV_8U || (base.channels() != 1 && base.channels() != 3))
            throw std::runtime_error("底图必须为 8 位灰度或三通道彩色图");
        cv::flip(base, horizontal, 1);
        if (engine_context && !engine_context->current_reference.empty() &&
            fs::is_regular_file(engine_context->current_reference)) {
            mean = load_reference_image(engine_context->current_reference.c_str());
            if (mean.size() != base.size() || mean.type() != base.type())
                throw std::runtime_error("mean/current.png 与底图尺寸或通道不一致，请重新保存底图");
            return;
        }
        mean.create(base.size(), base.type());
        const int bytes = base.cols * base.channels();
        for (int y = 0; y < (base.rows + 1) / 2; ++y) {
            const int opposite = base.rows - 1 - y;
            const auto *a = base.ptr(y), *b = horizontal.ptr(y);
            const auto *c = base.ptr(opposite), *d = horizontal.ptr(opposite);
            auto* row = mean.ptr(y);
            for (int i = 0; i < bytes; ++i)
                row[i] = static_cast<uchar>((a[i] + b[i] + c[i] + d[i] + 2) / 4);
            if (y != opposite) mean.row(y).copyTo(mean.row(opposite));
        }
        // Auto-sized SDK samples can only be fitted after the device opens.
        // Publish without replacing a mean saved concurrently by the operator.
        if (engine_context && !engine_context->current_reference.empty()) {
            const auto& current = engine_context->current_reference;
            fs::create_directories(current.parent_path());
            const auto temporary = current.parent_path() / (".mirror-" + std::to_string(getpid()) +
                "-" + std::to_string(Clock::now().time_since_epoch().count()) + ".png");
            try {
                if (!cv::imwrite(temporary.string(), mean, {cv::IMWRITE_PNG_COMPRESSION, 1}))
                    throw std::runtime_error("无法写入镜像均值参考图");
                std::error_code error;
                fs::create_hard_link(temporary, current, error);
                if (error && error != std::errc::file_exists)
                    throw fs::filesystem_error("无法发布均值参考图", current, error);
            } catch (...) {
                std::error_code ignored;
                fs::remove(temporary, ignored);
                throw;
            }
            fs::remove(temporary);
        }
    }
};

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
    bool algorithm_only = false;
    std::vector<double> algorithm_samples;
    std::optional<double> capture_queue_wait_ms;
    std::optional<DetectionTiming> timing;
    const char* sample_kind = nullptr;
    const char* simulation_source = nullptr;
    std::vector<SimulatedDefect> simulated_defect{};
    std::vector<Defect> defects;
    bool detect_error = false;
    bool gpu_fallback_skipped = false;
    bool used_cuda = false;
    bool used_cpu_mono_upload = false;
    bool pinned_capture_upload = false;
    MonoConversion mono_conversion;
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
    const char* damage_method = nullptr;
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
        if (option == "5") return 5;
        if (option == "7") return 7;
        if (option == "9") return 9;
        if (option == "21") return 21;
        throw std::runtime_error("INSPECTION_SPOT_KERNEL must be 5, 7, 9 or 21");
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

static cv::Mat large_dark_defect_mask(const cv::Mat& luma, int contrast) {
    // This is a broad-defect path, so estimate brightness at quarter resolution.
    // The 6.25 px blur sigma corresponds to the previous 25 px sigma after scaling,
    // while reducing the expensive blur and threshold work by about 16x.
    constexpr double scale = 0.25;
    cv::Mat reduced, paper_level, difference, reduced_mask, mask;
    cv::resize(luma, reduced, {}, scale, scale, cv::INTER_AREA);
    cv::GaussianBlur(reduced, paper_level, cv::Size(0, 0), 25.0 * scale, 25.0 * scale,
                     cv::BORDER_REPLICATE);
    cv::subtract(paper_level, reduced, difference);
    cv::threshold(difference, reduced_mask, contrast, 255, cv::THRESH_BINARY);

    // Discard near-frame-sized regions (usually background/illumination failure)
    // before expanding the mask. This also prevents a single enormous dark component
    // from entering the full-resolution connected-component pass.
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(reduced_mask, labels, stats, centers);
    const int max_area = std::max(1, cvRound(reduced.total() * 0.10));
    for (int label = 1; label < count; ++label) {
        if (stats.at<int>(label, cv::CC_STAT_AREA) > max_area)
            reduced_mask.setTo(0, labels == label);
    }
    cv::resize(reduced_mask, mask, luma.size(), 0, 0, cv::INTER_NEAREST);
    return mask;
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

static bool reflection_damage() {
    return engine_context && engine_context->options.reflection_damage.value_or(false);
}

#ifdef WITH_OPENCV_CUDA
static bool cpu_mono_upload(const Recipe& recipe) {
    static const bool enabled = [] {
        const char* value = std::getenv("INSPECTION_CPU_MONO_BEFORE_UPLOAD");
        return value && std::string_view(value) == "1";
    }();
    return !recipe.has('s') && (engine_context
        ? engine_context->options.cpu_mono_before_upload.value_or(false) : enabled);
}
#endif

static void inspect_frame(Inspection& result, const cv::Mat& image, const Recipe& recipe,
                          CudaDetection* gpu, CudaDetection* color_gpu = nullptr) {
#ifndef WITH_OPENCV_CUDA
    (void)color_gpu;
#endif
    if (image.empty() || image.depth() != CV_8U)
        throw std::runtime_error("Expected a nonempty 8-bit image");
    const bool reflection_damage_enabled = recipe.has('d') && reflection_damage();
    if (recipe.has('d')) result.damage_method = reflection_damage_enabled ? "reflection" : "transmission";
    const bool rgb_stain_enabled = recipe.has('s') && engine_context &&
        engine_context->options.rgb_stain.value_or(false);
    const bool rgb_stain_downsample = recipe.has('s') && engine_context &&
        engine_context->options.rgb_stain_downsample.value_or(false);
    const bool large_dark_enabled = engine_context &&
        engine_context->options.large_dark_mask.value_or(false);
    const bool grayscale = recipe.has('b') || recipe.has('h') || recipe.has('d');
    auto* timing = result.timing ? &*result.timing : nullptr;
    cv::Mat luma;
#ifdef WITH_OPENCV_CUDA
    const bool cpu_mono = gpu && grayscale && image.channels() > 1 && cpu_mono_upload(recipe);
    if (cpu_mono) {
        const DetectionTimer timer(timing ? &timing->host_grayscale : nullptr);
        luma = gpu->mono_input_buffer(image.size());
        result.mono_conversion = convert_upload_mono(image, luma,
            engine_context && engine_context->options.cpu_mono_parallel.value_or(false),
            engine_context && engine_context->options.cpu_mono_avx2.value_or(false));
    }
#else
    constexpr bool cpu_mono = false;
#endif
    if (!gpu && grayscale)
        luma = gray(image);
    if (recipe.has('s') && (recipe.color_reference.size() != image.size() || image.channels() < 3))
        throw std::runtime_error("Expected a color image and matching color reference");
    const bool calibrated = result.fov.valid();
    const double x_mm = calibrated ? result.fov.width / image.cols : 0;
    const double y_mm = calibrated ? result.fov.height / image.rows : 0;
    const cv::Size stain_process_size = rgb_stain_downsample
        ? cv::Size(std::max(1, cvRound(image.cols * 0.5)), std::max(1, cvRound(image.rows * 0.5)))
        : image.size();
    const double stain_scale_x = double(image.cols) / stain_process_size.width;
    const double stain_scale_y = double(image.rows) / stain_process_size.height;
    const double stain_x_mm = calibrated ? x_mm * stain_scale_x : 0;
    const double stain_y_mm = calibrated ? y_mm * stain_scale_y : 0;
    if (!calibrated && ((recipe.has('b') && recipe.spot_mm > 0) ||
                        (recipe.has('h') && recipe.hair_mm > 0) ||
                        (recipe.has('d') && recipe.damage_mm2 > 0) ||
                        (recipe.has('s') && recipe.stain_area_mm2 > 0)))
        throw std::runtime_error("Physical thresholds require calibrated FOV width and height");
    const size_t max_evidence_images = static_cast<size_t>(engine_context
        ? engine_context->options.max_evidence_images.value_or(default_max_evidence_images())
        : default_max_evidence_images());
    const bool save_full_frame_on_limit = engine_context
        ? engine_context->options.save_full_frame_on_evidence_limit.value_or(default_save_full_frame_on_evidence_limit())
        : default_save_full_frame_on_evidence_limit();
    // The GPU has only Mono8 in this mode. Crop the original color frame on the host.
    const bool gpu_evidence_crop = gpu && !cpu_mono && engine_context &&
        engine_context->options.gpu_evidence_crop.value_or(false);
    const bool gpu_geometry = gpu && engine_context && engine_context->options.gpu_geometry.value_or(false);
    const bool dark = recipe.has('b') || recipe.has('h');
    const bool damage = recipe.has('d');
    const bool need_dark_mask = (large_dark_enabled && dark) || reflection_damage_enabled;
    cv::Mat broad_dark_mask;
    if (need_dark_mask && !gpu) broad_dark_mask = large_dark_defect_mask(luma, recipe.contrast);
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
        if (stage == "delta-e" || stage == "rgb-difference") {
            double maximum = 0;
            cv::minMaxLoc(pixels, nullptr, &maximum);
            result.trial_max_delta_e = maximum;
            const cv::Mat chroma = pixels > 0;
            result.trial_mask_pixels["chroma-mask"] = cv::countNonZero(chroma);
            if (stage == "delta-e") add_stage("chroma-mask", chroma);
        }
        if (stage == "threshold" || stage == "candidate-mask")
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
    cv::Mat delta, labels_color;
    const auto cpu_stain = [&] {
        cv::Mat reduced_frame, reduced_reference;
        const cv::Mat* stain_frame = &image;
        const cv::Mat* stain_reference = rgb_stain_enabled ? &recipe.color_reference_image : &recipe.color_reference;
        if (rgb_stain_downsample) {
            cv::resize(image, reduced_frame, stain_process_size, 0, 0, cv::INTER_AREA);
            cv::resize(*stain_reference, reduced_reference, stain_process_size, 0, 0, cv::INTER_AREA);
            stain_frame = &reduced_frame;
            stain_reference = &reduced_reference;
        }
        delta.create(stain_frame->size(), CV_32F);
        cv::Mat mask(stain_frame->size(), CV_8UC1);
        if (rgb_stain_enabled) {
            // Signed channel deltas preserve the direction of a paper tint change.
            // The range of those deltas is normalized to the reference paper level.
            const cv::Mat& reference_bgr = *stain_reference;
            if (reference_bgr.size() != stain_frame->size() || reference_bgr.type() != stain_frame->type())
                throw std::runtime_error("RGB stain detection needs a matching color reference image");
            for (int y = 0; y < stain_frame->rows; ++y) {
                const auto* current = stain_frame->ptr<cv::Vec3b>(y);
                const auto* reference = reference_bgr.ptr<cv::Vec3b>(y);
                auto* scores = delta.ptr<float>(y);
                auto* candidates = mask.ptr<unsigned char>(y);
                for (int x = 0; x < stain_frame->cols; ++x) {
                    const int d0 = int(current[x][0]) - int(reference[x][0]);
                    const int d1 = int(current[x][1]) - int(reference[x][1]);
                    const int d2 = int(current[x][2]) - int(reference[x][2]);
                    const int spread = std::max({d0, d1, d2}) - std::min({d0, d1, d2});
                    const int paper = std::max({int(reference[x][0]), int(reference[x][1]),
                                                int(reference[x][2]), 32});
                    const double normalized = double(spread) / paper;
                    scores[x] = static_cast<float>(spread);
                    candidates[x] = spread >= std::max(1, cvRound(recipe.delta_e)) && normalized >= 0.02
                        ? 255 : 0;
                }
            }
        } else {
            const cv::Mat difference = lab(*stain_frame) - *stain_reference;
            for (int y = 0; y < stain_frame->rows; ++y) {
                const auto* diff = difference.ptr<cv::Vec3f>(y);
                auto* row = delta.ptr<float>(y);
                for (int x = 0; x < stain_frame->cols; ++x) {
                    const auto& v = diff[x];
                    const double chroma = v[1] * v[1] + v[2] * v[2];
                    row[x] = chroma > recipe.stain_min_chroma * recipe.stain_min_chroma ? std::sqrt(v.dot(v)) : 0;
                }
            }
            mask = delta >= recipe.delta_e;
        }
        if (result.trial_defect == 's') {
            capture(rgb_stain_enabled ? "rgb-difference" : "delta-e", delta);
            capture("threshold", mask);
        }
        if (result.trial_defect == 's') capture("candidate-mask", mask);
        return cpu_components(mask, labels_color);
    };
    std::future<std::vector<MaskComponent>> color_task;
    if (!gpu && grayscale && recipe.has('s'))
        color_task = std::async(std::launch::async, cpu_stain);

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
    const auto stain_mask = [&](CudaDetection& detector) -> const cv::cuda::GpuMat& {
        const cv::Mat& reference = rgb_stain_enabled ? recipe.color_reference_image : recipe.color_reference;
        return detector.stain(image, reference, recipe.delta_e,
                              recipe.stain_min_chroma, color_gpu != nullptr, rgb_stain_enabled,
                              rgb_stain_downsample,
                              result.trial_defect == 's' ? stages : no_stages);
    };
    const cv::cuda::GpuMat* gpu_luma = nullptr;
    if (gpu && (dark || damage)) {
        const DetectionTimer timer(timing ? &timing->host_input : nullptr);
        gpu_luma = &gpu->gray(cpu_mono ? luma : image, color_gpu);
        result.used_cpu_mono_upload = cpu_mono;
    }
    const cv::cuda::GpuMat* gpu_broad_dark_mask = nullptr;
    if (gpu && need_dark_mask)
        gpu_broad_dark_mask = &gpu->large_dark_mask(*gpu_luma, recipe.contrast,
            result.trial_defect == 'd' ? stages : no_stages);
    if (color_gpu) {
        color_gpu->enqueue_labels(stain_mask(*color_gpu), CudaPhase::stain_ccl, false);
    }
    const auto dark_mask = [&](const cv::Mat& kernel, const DarkPass& pass) -> const cv::cuda::GpuMat& {
        const bool trace = (pass.spots && result.trial_defect == 'b') || (pass.hairs && result.trial_defect == 'h');
        const bool supplement = large_dark_enabled && pass.phase == CudaPhase::dark_ccl;
        return gpu->dark(*gpu_luma, kernel, recipe.contrast,
                         recipe.dark_close_radius, pass.phase == CudaPhase::hair_ccl,
                         supplement ? gpu_broad_dark_mask : nullptr,
                         trace ? stages : no_stages);
    };
    const auto damage_mask = [&]() -> const cv::cuda::GpuMat& {
        if (reflection_damage_enabled) return *gpu_broad_dark_mask;
        return gpu->damage(*gpu_luma, recipe.damage_min_gray,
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
    const bool use_batch = engine_context ? engine_context->options.batch_ccl.value_or(batch_enabled) : batch_enabled;
    const bool use_batch_component_masks = engine_context
        ? engine_context->options.batch_component_masks.value_or(batch_component_masks_enabled)
        : batch_component_masks_enabled;
    const bool batch = use_batch && gpu && dark_count + damage > 1 && !recipe.has('s');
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
    std::vector<std::pair<cv::Rect, std::vector<cv::Point>>> detected_hairs;
    std::vector<size_t> pending_gpu_crops;
    auto record = [&](const char* kind, cv::Rect box, int area, double length, double width,
                      double measured_mm = 0, double delta = 0) {
        if (result.algorithm_only) return;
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
            if (large_dark_enabled && index == 0) {
                cv::bitwise_or(mask, broad_dark_mask, mask);
            }
            if (trace && recipe.dark_close_radius) capture("threshold", mask);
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
                if (recipe.hair_mm > 0 ? measured >= recipe.hair_mm : hair_length >= recipe.hair_length) {
                    record("hair", box, area, hair_length, hair_width, measured);
                    if (recipe.has('s')) detected_hairs.emplace_back(box, std::move(points));
                } else if (trace && result.trial_defect == 'h') {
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
            cv::Mat missing, labels;
            if (reflection_damage_enabled) missing = broad_dark_mask;
            else missing = luma >= recipe.damage_min_gray;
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
        std::vector<MaskComponent> components;
#ifdef WITH_OPENCV_CUDA
        if (color_gpu) components = color_gpu->finish_labels(CudaPhase::stain_ccl);
        else if (gpu) components = gpu->label(stain_mask(*gpu), CudaPhase::stain_ccl);
        else
#endif
        if (color_task.valid()) components = color_task.get();
        else components = cpu_stain();
        if (result.trial_defect == 's') capture_components(components);
        for (const auto& component : components) {
            const auto& reduced_box = component.box;
            const int x0 = std::clamp(cvFloor(reduced_box.x * stain_scale_x), 0, image.cols);
            const int y0 = std::clamp(cvFloor(reduced_box.y * stain_scale_y), 0, image.rows);
            const int x1 = std::clamp(cvCeil((reduced_box.x + reduced_box.width) * stain_scale_x), x0, image.cols);
            const int y1 = std::clamp(cvCeil((reduced_box.y + reduced_box.height) * stain_scale_y), y0, image.rows);
            const cv::Rect box(x0, y0, x1 - x0, y1 - y0);
            const double area_mm2 = component.area * stain_x_mm * stain_y_mm;
            if (area_mm2 < recipe.stain_area_mm2) {
                if (result.trial_defect == 's')
                    reject("stain_area_mm2", area_mm2, ">=", recipe.stain_area_mm2, box);
                continue;
            }
            // Estimate strand thickness from occupied area, including diagonal strands.
            const double span = std::hypot(box.width, box.height);
            const double thickness = component.area * stain_scale_x * stain_scale_y / span;
            if (!detected_hairs.empty() && thickness <= recipe.hair_max_width_px &&
                span >= recipe.hair_min_aspect * thickness) {
                // Allow two source pixels for antialiasing and mask alignment.
                const int radius = cvCeil(2.0 / std::min(stain_scale_x, stain_scale_y));
                cv::Mat nearby;
                for (const auto& [hair_box, points] : detected_hairs) {
                    if ((box & hair_box).empty()) continue;
                    if (nearby.empty())
                        nearby = cv::Mat::zeros(reduced_box.height + 2 * radius, reduced_box.width + 2 * radius, CV_8U);
                    for (const auto& point : points) {
                        const int x = cvFloor((point.x + hair_box.x) / stain_scale_x) - reduced_box.x;
                        const int y = cvFloor((point.y + hair_box.y) / stain_scale_y) - reduced_box.y;
                        if (x >= -radius && y >= -radius && x < reduced_box.width + radius && y < reduced_box.height + radius)
                            nearby.at<uchar>(y + radius, x + radius) = 255;
                    }
                }
                if (!nearby.empty()) {
                    cv::dilate(nearby, nearby, cv::Mat(), {-1, -1}, radius);
                    cv::Mat pixels;
#ifdef WITH_OPENCV_CUDA
                    if (gpu) pixels = (color_gpu ? *color_gpu : *gpu).component_mask(component, CudaPhase::stain_ccl, false);
                    else
#endif
                    pixels = labels_color(reduced_box) == component.label;
                    const auto aligned = nearby(cv::Rect(radius, radius, reduced_box.width, reduced_box.height));
                    if (cv::countNonZero(pixels & aligned) >= 0.8 * component.area) continue;
                }
            }
            double maximum = component.maximum;
            if (!gpu) cv::minMaxLoc(delta(reduced_box), nullptr, &maximum, nullptr, nullptr,
                                    labels_color(reduced_box) == component.label);
            const int source_area = std::max(1, cvRound(component.area * stain_scale_x * stain_scale_y));
            record("color_stain", box, source_area, std::max(box.width, box.height),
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

static void inspect(Inspection& result, const cv::Mat& image, const Recipe& recipe, bool warmup = false) {
    const auto start = Clock::now();
    result.used_cuda = false;
    result.used_cpu_mono_upload = false;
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
            thread_local std::optional<CudaDetection> color;
            const bool mixed = recipe.has('s') && (recipe.has('b') || recipe.has('h') || recipe.has('d'));
            if (mixed && !color) color.emplace();
            if (!mixed) color.reset();
            if (color) color->begin_profile(profile, profile_labels);
            if (result.timing && profile_labels) result.timing->labels.emplace();
            gpu.begin_profile(profile, profile_labels);
            try {
                inspect_frame(result, image, recipe, &gpu, color ? &*color : nullptr);
                if (warmup) gpu.drain();
                if (result.timing) {
                    auto& timing = *result.timing;
                    gpu.read_profile(timing.cuda, timing.labels ? &*timing.labels : nullptr);
                    if (color) color->read_profile(timing.cuda, timing.labels ? &*timing.labels : nullptr);
                    timing.host_label_batch_wait = gpu.batch_wait_ms();
                }
                result.pinned_capture_upload = !result.used_cpu_mono_upload && is_pinned_frame(image);
                result.used_fast_blackhat = gpu.used_fast_blackhat();
                result.used_fused_fast_blackhat = gpu.used_fused_fast_blackhat();
            } catch (...) {
                gpu.drain();
                if (color) color->drain();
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
        result.trial_candidates = 0;
        result.defects.clear();
        result.evidence_omitted = 0;
        result.evidence_limit_exceeded = false;
        result.full_frame_result.release();
        inspect_frame(result, image, recipe, nullptr);
    }
    result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void write_inspection(Inspection& result, const fs::path& output, bool lossless) {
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
                                               lossless ? ".png" : ".jpg",
                                               {lossless ? cv::IMWRITE_PNG_COMPRESSION : cv::IMWRITE_JPEG_QUALITY,
                                                lossless ? 1 : 85});
}

static void publish_inspection(const Inspection& result) {
    const char* verdict = result.detect_error ? "INCOMPLETE" : (result.defects.empty() ? "OK" : "NG");
    std::ostringstream json;
    json << std::setprecision(10) << "{\"verdict\":\"" << verdict << "\",\"frame\":" << result.frame
         << ",\"width\":" << result.size.width << ",\"height\":" << result.size.height
         << ",\"elapsed_ms\":" << result.elapsed_ms;
    if (result.fov.valid())
        json << ",\"fov_mm\":[" << result.fov.width << ',' << result.fov.height << ']';
    if (!result.algorithm_samples.empty()) {
        json << R"(,"algorithm_samples_ms":[)";
        for (size_t i = 0; i < result.algorithm_samples.size(); ++i) {
            if (i) json << ',';
            json << result.algorithm_samples[i];
        }
        json << ']';
    }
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
        static constexpr const char* orientations[] = {"original", "horizontal", "vertical", "both"};
        json << ",\"simulation_orientation\":\"" << orientations[(result.index - 1) % 4] << '"';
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
    if (result.used_cuda && result.pinned_capture_upload) json << ",\"pinned_capture_upload\":true";
    if (result.used_cuda && result.used_cpu_mono_upload) {
        json << ",\"cpu_mono_before_upload\":true,\"cpu_mono_threads\":" << result.mono_conversion.threads
             << ",\"cpu_mono_avx2\":" << (result.mono_conversion.avx2 ? "true" : "false");
    }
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
             << ",\"host_grayscale\":" << timing.host_grayscale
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
    if (result.damage_method) json << ",\"damage_method\":\"" << result.damage_method << '"';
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
    std::shared_ptr<FramePool::Buffer> image;
    unsigned long index;
    uint64_t frame;
    const char* sample_kind;
    uint64_t position_frame = 0;
    std::optional<double> roll_y_mm = std::nullopt;
    std::optional<int64_t> captured_at_ms = std::nullopt;
    const char* simulation_source = nullptr;
    std::vector<SimulatedDefect> simulated_defect{};
    Clock::time_point queued_at = Clock::now();
};

template<size_t limit = 4>
class Workers {
public:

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
    Pipeline(const Recipe& recipe, const fs::path& destination, Fov fov, Placement placement = {},
             int detect_delay = 0, int write_delay = 0, int detectors = 1, int writers = 1, cv::Mat warmup = {})
        : recipe_(recipe), destination_(destination), fov_(fov), placement_(placement),
          detect_delay_(detect_delay), write_delay_(write_delay), warmup_image_(std::move(warmup)) {
        for (const char* stage : {"gpu_path_wall", "host_input", "host_grayscale", "host_component_readback",
                                  "host_geometry", "host_evidence_crop"})
            detect_stage_times_.try_emplace(stage);
        for (const char* stage : cuda_phase_names) detect_stage_times_.try_emplace(stage);
        for (const char* stage : {"evidence_write", "result_publish"}) write_stage_times_.try_emplace(stage);
        pool_.prepare_upload_buffers(warmup_image_, capture_allocator(warmup_image_.channels()));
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

    std::shared_ptr<FramePool::Buffer> acquire(int channels) {
        auto slot = pool_.acquire(capture_allocator(channels));
        if (!slot) ++counters.pool_drops;
        return slot;
    }

    void submit(CapturedFrame frame) {
        if (!captures_.push(std::move(frame))) ++counters.capture_drops;
    }

    bool healthy() const { return !writer_failed_.load(); }

private:
    EngineContext* context_ = engine_context;
    cv::MatAllocator* capture_allocator(int channels) const {
#ifdef WITH_OPENCV_CUDA
        if (gpu_capture_ && (channels == 1 || !convert_to_mono_)) return pinned_frame_allocator();
#else
        (void)channels;
#endif
        return nullptr;
    }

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
                inspect(scratch, image, warm_recipe, true);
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
        add("host_grayscale", timing.host_grayscale);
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
            result.size = frame.image->pixels.size();
            result.fov = fov_;
            result.placement = placement_;
            result.sample_kind = frame.sample_kind;
            result.simulation_source = frame.simulation_source;
            result.simulated_defect = std::move(frame.simulated_defect);
            result.capture_queue_wait_ms = std::chrono::duration<double, std::milli>(
                Clock::now() - frame.queued_at).count();
            try {
                if (detect_delay_) std::this_thread::sleep_for(std::chrono::milliseconds(detect_delay_));
                inspect(result, frame.image->pixels, recipe_);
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
            if (!result.detect_error && (!result.defects.empty() || save_ok_images_)) {
                result.frame_original = pool_.handoff(frame.image);
            }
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
                    write_inspection(job, destination_, save_lossless_);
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
    Fov fov_;
    Placement placement_;
    const PipelineLimits limits_ = context_ ? context_->limits : PipelineLimits{};
    const bool save_ok_images_ = context_ && context_->options.save_ok_images.value_or(false);
    const bool save_lossless_ = context_ && context_->options.save_ok_original.value_or(false);
#ifdef WITH_OPENCV_CUDA
    const bool gpu_capture_ = cuda_requested() && cuda_device_count() > 0;
    const bool convert_to_mono_ = cpu_mono_upload(recipe_);
#endif
    // Include buffers for queued originals, active writers and detector handoffs.
    FramePool pool_{limits_.frame_pool, limits_.writer_queue + max_writer_threads + 4};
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
    Workers<max_writer_threads> writers_;
    Workers<> detectors_;
};

// SDK and software line sources differ only in how they produce a complete frame.
struct CaptureWorkers {
    int detectors, writers;
    bool warmup;

    explicit CaptureWorkers(int detect_count = 1, int writer_count = 1)
        : detectors(detect_count), writers(writer_count), warmup(false) {
        if (engine_context) {
            detectors = engine_context->detect_threads.value_or(detectors);
            writers = engine_context->writer_threads.value_or(writers);
        }
#ifdef WITH_OPENCV_CUDA
        if (cuda_requested()) {
            // A single worker schedules both streams for mixed recipes.
            detectors = 1;
            warmup = true;
        }
#endif
        if (engine_context) warmup = engine_context->options.warmup.value_or(warmup);
    }

    void ready(const Pipeline& pipeline, long long elapsed_ms, const std::string& details = {}) const {
        send_result("{\"event\":\"ready\",\"warmup_frames\":" + std::to_string(pipeline.warmed_frames()) +
                    ",\"warmup_ms\":" + std::to_string(elapsed_ms) + details + "}");
        send_result("{\"event\":\"threads\",\"counts\":[1," + std::to_string(detectors) + "," +
                    std::to_string(writers) + "]}");
    }
};

// Like scripts/sim/defect_sim.py, rasterize coverage at subpixel resolution
// and blend with the local paper texture. Only the defect patch is supersampled.
static void draw_line_sample(cv::Mat& image, char injected, Fov fov, cv::RNG& rng) {
    if (!injected) return;
    const double px = fov.valid() ? image.cols / fov.width : 18.0;
    const int limit = std::min({image.cols, image.rows, 512}) - 12;
    constexpr int scale = 4;
    const auto draw = [&](char type) {
        const bool hair = type == 'h', stain = type == 's', tear = type == 'd';
        const double mm = hair ? rng.uniform(5., 12.) : stain ? rng.uniform(1.6, 3.) :
                          tear ? rng.uniform(2., 5.) : rng.uniform(0.2, 0.5);
        const double size = std::clamp(mm * px, hair ? 32. : tear || stain ? 14. : 3., double(limit));
        const int side = cvCeil(size) + 12;
        const int x = rng.uniform(0, image.cols - side + 1);
        const int y = tear ? image.rows - side : rng.uniform(0, image.rows - side + 1);
        cv::Mat mask = cv::Mat::zeros(side * scale, side * scale, CV_8U);
        const double phase = rng.uniform(0., 2 * CV_PI);
        double angle = rng.uniform(0., CV_PI);
        if (hair) {
            const int steps = std::max(4, cvCeil(size / std::max(2., 0.2 * px)));
            const double step = size / steps;
            const double curl = rng.gaussian(4 * CV_PI / 180) * mm / steps;
            const double width = std::clamp(0.05 * px * rng.uniform(0.85, 1.15), 0.8, 4.);
            std::vector<cv::Point2f> path(1);
            for (int i = 0; i < steps; ++i) {
                path.push_back(path.back() + cv::Point2f(step * std::cos(angle), step * std::sin(angle)));
                angle += curl + rng.gaussian(0.017 * std::sqrt(mm / steps));
            }
            const auto bounds = cv::boundingRect(path);
            const cv::Point2f shift((side - bounds.width) * 0.5 - bounds.x,
                                    (side - bounds.height) * 0.5 - bounds.y);
            const double frequency = rng.uniform(0.5, 2.);
            for (int i = 0; i < steps; ++i) {
                const double t = (i + 0.5) / steps;
                const double taper = 0.55 + 0.45 * std::min(1., std::min(t, 1 - t) / 0.12);
                const double w = width * taper * (1 + 0.12 * std::sin(phase + frequency * 2 * CV_PI * t));
                cv::line(mask, (path[i] + shift) * scale, (path[i + 1] + shift) * scale,
                         255, std::max(1, cvRound(w * scale) - 1), cv::LINE_AA);
            }
        } else {
            const double aspect = rng.uniform(1., stain ? 2.4 : 1.3);
            std::vector<cv::Point> contour;
            for (int i = 0; i < 64; ++i) {
                const double t = i * CV_PI / 32;
                const double radius = size * 0.5 * (1 + 0.07 * std::cos(3 * t + phase) +
                    0.045 * std::sin(5 * t - phase) + (tear || stain ? rng.uniform(-0.12, 0.12) : 0));
                const double u = radius * std::cos(t), v = radius * std::sin(t) / aspect;
                contour.emplace_back(cvRound(scale * (side * 0.5 + u * std::cos(angle) - v * std::sin(angle))),
                    cvRound(scale * (side * (tear ? 0.9 : 0.5) + u * std::sin(angle) + v * std::cos(angle))));
            }
            cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{contour}, 255);
        }
        cv::Mat alpha;
        cv::resize(mask, alpha, {side, side}, 0, 0, cv::INTER_AREA);
        cv::GaussianBlur(alpha, alpha, {}, stain ? 1.5 : 0.6);
        const bool bright = tear && !reflection_damage();
        const double contrast = bright ? 1. : rng.uniform(0.6, 0.93);
        const cv::Vec3d dye = stain ? cv::Vec3d(rng.uniform(35., 210.), rng.uniform(50., 175.),
                                                rng.uniform(70., 235.)) :
                              bright ? cv::Vec3d::all(255) : cv::Vec3d(rng.uniform(0., 19.),
                                                rng.uniform(0., 12.), rng.uniform(0., 22.));
        const int channels = image.channels();
        for (int j = 0; j < side; ++j) {
            auto* row = image.ptr<uchar>(y + j) + x * channels;
            const auto* coverage = alpha.ptr<uchar>(j);
            for (int i = 0; i < side; ++i) {
                if (!coverage[i]) continue;
                const double texture = bright ? 1. : 0.88 + 0.12 * std::sin(phase + i * 0.21 + j * 0.13);
                const double weight = contrast * texture * coverage[i] / 255.;
                for (int c = 0; c < channels; ++c) {
                    auto& pixel = row[i * channels + c];
                    pixel = cv::saturate_cast<uchar>(pixel + weight * (dye[c] - pixel));
                }
            }
        }
    };
    draw(injected);
}

static cv::Mat simulation_base(const std::string& path, int width, int height,
                               std::string_view view, bool from_reference) {
    const bool color = view == "color";
    cv::Mat clean = cv::imread(path, color ? cv::IMREAD_COLOR : cv::IMREAD_GRAYSCALE);
    if (clean.empty()) throw std::runtime_error("无法读取仿真底图");
    // An adapted camera reference already covers exactly the camera's view.
    const bool split = !from_reference && (view == "left" || view == "right");
    if (from_reference && clean.size() != cv::Size(width, height))
        throw std::runtime_error("线阵仿真底图与帧尺寸不符，请在设备配置中适配");
    if (!from_reference) cv::resize(clean, clean, {split ? 2 * width : width, height}, 0, 0, cv::INTER_AREA);
    if (split) clean = clean(cv::Rect(view == "right" ? width : 0, 0, width, height)).clone();
    return clean;
}

static void simulate_line(int width, int height, int line_rate, bool frame_trigger,
                          const fs::path& output, const std::string& asset,
                          const std::string& selection, Recipe recipe, Fov fov,
                          const std::string& view = "full", Placement placement = {}, const char* reference = "") {
    if (width < 128 || width > 16384 || height < 128 || height > 8192 ||
        line_rate < 10 || line_rate > 100000)
        throw std::runtime_error("Invalid virtual line dimensions or line rate");

    const bool color = view == "color";
    const bool from_reference = reference[0] != 0;
    const auto clean = simulation_base(from_reference ? reference : asset, width, height, view, from_reference);
    const MirrorFrames mirrors(clean);
    if (recipe.has('s')) set_color_reference(recipe, mirrors.mean);
    std::vector<const char*> kinds{"clean", "contaminated", "torn"};
    if (color) kinds.push_back("stained");
    cv::RNG rng(std::random_device{}());
    const auto fixed = std::find(kinds.begin(), kinds.end(), selection);
    if (selection != "cycle" && fixed == kinds.end()) throw std::runtime_error("Invalid white tissue sample");

    placement.cumulative = true;
    const CaptureWorkers workers;
    const auto warmup_started = Clock::now();
    Pipeline pipeline(recipe, output, fov, placement, 0, 0, workers.detectors, workers.writers,
                      workers.warmup ? mirrors.mean : cv::Mat{});
    if (engine_stopping()) return;
    workers.ready(pipeline, std::chrono::duration_cast<std::chrono::milliseconds>(
                      Clock::now() - warmup_started).count(), ",\"defect_injection\":true");
    const int batch = std::clamp(line_rate / 200, 1, 64);
    const auto frame_period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(double(height) / line_rate));
    auto next_frame_deadline = Clock::now();
    std::string command;
    unsigned long index = 0;
    while (!engine_stopping() && pipeline.healthy()) {
        if (frame_trigger) {
            if (engine_context) {
                if (!engine_context->take_command(command, true)) break;
            } else if (!std::getline(std::cin, command) || stopped) break;
            if (command != "trigger") continue;
        }
        const auto now = Clock::now();
        const auto started = std::max(next_frame_deadline, now);
        next_frame_deadline = started + frame_period;
        auto image = pipeline.acquire(clean.channels());
        const auto& source = (index & 1) ? mirrors.horizontal : clean;
        if (image) image->pixels.create(height, width, clean.type());
        for (int y = 0; y < height && !engine_stopping(); ++y) {
            if (image) source.row((index & 2) ? height - 1 - y : y).copyTo(image->pixels.row(y));
            const int rows = y + 1;
            if (rows % batch == 0 || rows == height) {
                const std::chrono::duration<double> target(double(rows) / line_rate);
                std::this_thread::sleep_until(started + std::chrono::duration_cast<Clock::duration>(target));
            }
        }
        if (engine_stopping()) break;
        if (next_frame_deadline < Clock::now()) next_frame_deadline = Clock::now();
        ++index;
        ++pipeline.counters.received;
        if (image) {
            const auto injection = engine_context && engine_context->take_injection
                ? engine_context->take_injection() : DefectInjection{};
            char injected = 0;
            const char* sample_kind = "clean";
            if (injection.mode == InjectionMode::manual) {
                injected = injection.kind;
            } else if (injection.mode == InjectionMode::automatic) {
                    const auto enabled = [&](char kind) {
                        if (!recipe.has(kind)) return 0.0;
                        const size_t slot = std::string_view("bhds").find(kind);
                        return injection.rates ? (*injection.rates)[slot] : injection.rate;
                    };
                    std::vector<char> eligible;
                    std::vector<double> weights;
                    for (char kind : std::string_view("bhds")) {
                        if (kind == 's' && !color) continue;
                        const double rate = enabled(kind);
                        if (rate > 0) { eligible.push_back(kind); weights.push_back(rate); }
                    }
                    double total = 0;
                    for (double rate : weights) total += rate;
                    if (total > 0 && rng.uniform(0., 100.) < std::min(100., total)) {
                        double pick = rng.uniform(0., total);
                        size_t chosen = 0;
                        while (chosen + 1 < weights.size() && pick >= weights[chosen]) pick -= weights[chosen++];
                        injected = eligible[chosen];
                    }
            }
            if (injected) {
                draw_line_sample(image->pixels, injected, fov, rng);
                sample_kind = injected == 'b' ? "black_spot" : injected == 'h' ? "hair" :
                              injected == 'd' ? "torn" : "stained";
            }
            pipeline.submit({std::move(image), index, index, sample_kind, index - 1, {}, {},
                             from_reference ? "camera_reference" : "white_tissue"});
        }
    }
}

struct TissueRoll {
    int width, height, row, workcell;
    Fov fov;
    double origin_x;
    cv::Mat clean;

    bool color;

    TissueRoll(const char* path, int cols, int rows, int station_row, int cell_width, Fov view, double x,
               std::optional<bool> color_mode = std::nullopt)
        : width(cols), height(rows), row(station_row), workcell(cell_width), fov(view), origin_x(x),
          color(color_mode.value_or(station_row == 2)) {
        clean = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (clean.empty()) throw std::runtime_error("Cannot read white tissue sample");
        clean = clean(cv::Rect(clean.cols / 4, clean.rows / 4, clean.cols / 2, clean.rows / 2)).clone();
        cv::resize(clean, clean, {width, height}, 0, 0, cv::INTER_LINEAR);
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
    }
    const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1 / fps));
    Pipeline pipeline(recipe, output, sample.fov,
                      {sample.origin_x, -offset_y, sample.row, true, pitch},
                      std::stoi(args[12]), std::stoi(args[13]), threads[1], threads[2]);
    BoundedQueue<uint64_t> pending(4);
    Workers<> gatherers;
    auto capture = [&](size_t, const auto& retiring) {
        uint64_t k;
        while (!retiring.get().load()) {
            const auto state = pending.pop_for(k, std::chrono::milliseconds(50));
            if (state == BoundedQueue<uint64_t>::Read::closed) break;
            if (state == BoundedQueue<uint64_t>::Read::timeout) continue;
            try {
                ++pipeline.counters.received;
                auto image = pipeline.acquire(sample.clean.channels());
                if (!image) continue;
                sample.draw_frame(image->pixels, k * pitch - offset_y);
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
            && requested[0] >= 1 && requested[0] <= 4 && requested[1] >= 1 && requested[1] <= 4
            && requested[2] >= 1 && requested[2] <= max_writer_threads) {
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

#ifdef MV_GENTL_VIR_DEVICE
static bool is_virtual_xof(const MV_CC_DEVICE_INFO& info) {
    return info.nTLayerType == MV_GENTL_VIR_DEVICE && field(info.SpecialInfo.stVirInfo.chTLType) == "VIRTLXoF";
}
#else
static bool is_virtual_xof(const MV_CC_DEVICE_INFO&) { return false; }
#endif

static Device identify(const MV_CC_DEVICE_INFO& info) {
#ifdef MV_GENTL_VIR_DEVICE
    if (is_virtual_xof(info)) {
        const auto& d = info.SpecialInfo.stVirInfo;
        return {"card", field(d.chSerialNumber), "", field(d.chInterfaceID), field(d.chModelName)};
    }
#endif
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
        if (status != MV_OK && (is_virtual_gige(*device) || is_virtual_xof(*device)))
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
    if (is_virtual_gige(*device) || is_virtual_xof(*device)) {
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

static LineRateDiagnostics configure_scan(void* handle, const CameraScan& scan, bool virtual_xof) {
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
    // Virtual XoF may supply the frame height at the grabber instead of the camera.
    const int height_status = MV_CC_SetIntValueEx(handle, "Height", scan.height);
    if (!virtual_xof || static_cast<unsigned>(height_status) != MV_E_GC_ACCESS)
        check(height_status, "Set acquisition height");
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

static cv::Mat camera_warmup_image(void* handle, int grabber_height) {
    MVCC_INTVALUE_EX width{}, height{};
    MVCC_ENUMVALUE pixel{};
    if (MV_CC_GetIntValueEx(handle, "Height", &height) != MV_OK)
        height.nCurValue = grabber_height;
    if (MV_CC_GetIntValueEx(handle, "Width", &width) != MV_OK ||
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
        : clean_(std::move(clean)), fov_(fov) {
        if (clean_.depth() != CV_8U || (clean_.channels() != 1 && clean_.channels() != 3))
            throw std::runtime_error("仿真参考图须为 8 位灰度或彩色图，请先在设备配置中适配");
        mirrors_.emplace(clean_);
        if (use_reference_mask && recipe.has('d')) mask_ = injection_surface(clean_);
        surface_ = mask_.empty() ? cv::Rect({}, clean_.size()) : cv::boundingRect(mask_);
        if (surface_.empty()) return;
        if (recipe.has('b')) add('b', "black_spot", 0.27, 0.27, {5, 5});
        if (recipe.has('h')) add('h', "hair", 5.5, 0, {48, 1});
        if (recipe.has('d')) add('d', "damage", 1.8, 1.7, {25, 30});
        if (clean_.channels() == 3 && recipe.has('s')) {
            add('s', "color_stain", 3, 2, {36, 24});
        }
    }

    cv::Size size() const { return clean_.size(); }
    int channels() const { return clean_.channels(); }
    const cv::Mat& mean() const { return mirrors_->mean; }

    std::vector<SimulatedDefect> draw(cv::Mat& image, const DefectInjection& injection,
                                      const Recipe& detection_recipe, Fov detection_fov, unsigned phase) {
        phase_ = phase;
        const auto& source = (phase & 1) ? mirrors_->horizontal : clean_;
        if (phase & 2) cv::flip(source, image, 0);
        else source.copyTo(image);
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
                cv::Scalar::all(mark.code == 'd' ? (reflection_damage() ? 40 : random(recipe.damage_min_gray, 255)) :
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
            inspect_frame(result, patch, local, nullptr);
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
        cv::Scalar value = cv::Scalar::all(mark.code == 'd' ? (reflection_damage() ? 40 : 255) : 24);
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

    cv::Point mirrored_position(cv::Point point, cv::Size size) const {
        if (phase_ & 1) point.x = clean_.cols - point.x - size.width;
        if (phase_ & 2) point.y = clean_.rows - point.y - size.height;
        return point;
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
                return mirrored_position(position, size);
        }
        // Find valid placements for irregular product masks that occupy little of their bounding box.
        cv::Mat valid;
        cv::erode(mask_, valid, cv::Mat::ones(size, CV_8U), {0, 0}, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
        std::vector<cv::Point> positions;
        cv::findNonZero(valid, positions);
        if (positions.empty()) return std::nullopt;
        return mirrored_position(positions[std::uniform_int_distribution<size_t>(0, positions.size() - 1)(rng_)], size);
    }

    cv::Mat clean_, mask_;
    std::optional<MirrorFrames> mirrors_;
    unsigned phase_ = 0;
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
#ifdef MV_GENTL_VIR_DEVICE
    if (mode == "card" || mode == "discover") types |= MV_GENTL_VIR_DEVICE;
#endif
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
#ifdef MV_GENTL_VIR_DEVICE
        if (device->nTLayerType == MV_GENTL_VIR_DEVICE && !is_virtual_xof(*device)) continue;
#endif
        const auto id = identify(*device);
        if (mode == "discover") {
            discovered << (first ? "" : ",") << "{\"mode\":" << quote(id.mode) << ",\"serial\":" << quote(id.serial)
                      << ",\"ip\":" << quote(id.address) << ",\"interface\":" << quote(id.interface)
                       << ",\"model\":" << quote(id.model)
                       << ",\"mvs_virtual\":" << ((is_virtual_gige(*device) || is_virtual_xof(*device)) ? "true" : "false");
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
    const bool virtual_xof = is_virtual_xof(*selected);
    const auto line_rate_diagnostics = configure_scan(camera.handle, scan, virtual_xof);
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
    std::optional<DefectSimulator> simulation;
    if (virtual_device && !reference_only &&
        (scan.mode == "area" || scan.mode == "line_internal" || scan.mode == "line_device")) {
        if (sample_mode) {
            const auto width = dimension("Width", scan.width), height = dimension("Height", scan.height);
            if (width < 1 || height < 1 || uint64_t(width) > max_image_pixels / uint64_t(height))
                throw std::runtime_error("无法获取内置样例所需的相机帧尺寸");
            MVCC_ENUMVALUE format{};
            if (pixel == "Auto") check(MV_CC_GetEnumValue(camera.handle, "PixelFormat", &format), "Read pixel format");
            const bool color = pixel == "Auto" ? format.nCurValue != PixelType_Gvsp_Mono8 : pixel != "Mono8";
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
            auto base = simulation_base(sample.string(), width, height, color ? "color" : "full", false);
            simulation.emplace(std::move(base), recipe, view, false);
        } else {
            if (!reference_path[0]) throw std::runtime_error("MVS 虚拟相机需要先保存良品参考图");
            simulation.emplace(load_reference_image(reference_path), recipe, scan.fov, true);
        }
    }
    if (simulation && recipe.has('s')) set_color_reference(capture_recipe, simulation->mean());
    const auto reference_size = simulation ? simulation->size() : recipe.color_reference.size();
    if (!reference_size.empty()) {
        const auto width = dimension("Width", scan.width);
        const auto height = dimension("Height", scan.height);
        if ((width && width != reference_size.width) || (height && height != reference_size.height))
            throw std::runtime_error("参考图尺寸与相机帧尺寸不同，请在设备配置中调整参考图");
    }
    cv::Mat warmup;
    const CaptureWorkers workers(scan.detectors, scan.writers);
    if (!reference_only && workers.warmup) {
        try {
            const int grabber_height = virtual_xof && scan.mode != "area" ? scan.height : 0;
            warmup = simulation ? simulation->mean() :
                     camera_warmup_image(camera.handle, grabber_height);
            if (warmup.empty()) std::cerr << "Detection warmup skipped: camera dimensions or pixel format unavailable\n";
        } catch (const cv::Exception& error) {
            std::cerr << "Detection warmup image unavailable: " << error.what() << '\n';
        }
    }
    opening.unlock();
    const auto warmup_started = Clock::now();
    std::optional<Pipeline> pipeline;
    if (!reference_only)
        pipeline.emplace(capture_recipe, output, scan.fov, scan.placement, 0, 0, workers.detectors,
                         workers.writers, std::move(warmup));
    PipelineCounters reference_counters;
    auto& counters = pipeline ? pipeline->counters : reference_counters;
    // Release the SDK connection before draining queued detections and evidence.
    struct CloseBeforeDrain {
        Camera& camera;
        ~CloseBeforeDrain() {
            // MVS virtual cameras update a shared connection registry on open and close.
            std::lock_guard lock(open_mutex);
            camera.close();
        }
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
        workers.ready(*pipeline, warmup_ms, line_rate_json + (simulation ? ",\"defect_injection\":true" : ""));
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
        std::shared_ptr<FramePool::Buffer> image;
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
            if (virtual_xof && scan.mode != "area" && scan.height > 0 && info.nHeight != scan.height)
                throw std::runtime_error("虚拟 XoF 采集卡实际帧高为 " + std::to_string(info.nHeight) +
                                         " 行，请调整相机配置");
            const uint64_t source_size = info.nFrameLenEx ? info.nFrameLenEx : info.nFrameLen;
            const auto size = uint64_t(info.nWidth) * info.nHeight;
            if (!size || !frame.pBufAddr || source_size > std::numeric_limits<unsigned int>::max() ||
                size > max_image_pixels) {
                ++counters.convert_errors;
                continue;
            }
            const bool mono = info.enPixelType == PixelType_Gvsp_Mono8 && source_size == size;
            image = pipeline ? pipeline->acquire(mono ? 1 : 3) : std::make_shared<FramePool::Buffer>();
            if (!image) continue;
            if (simulation && (simulation->size() != cv::Size(info.nWidth, info.nHeight) ||
                               simulation->channels() != (mono ? 1 : 3)))
                throw std::runtime_error("仿真底图尺寸或色彩通道与相机实际输出不同");
            try {
                if (simulation) {
                    const auto injection = engine_context && engine_context->take_injection
                        ? engine_context->take_injection() : DefectInjection{};
                    simulated_defect = simulation->draw(image->pixels, injection, capture_recipe, scan.fov, (index - 1) % 4);
                } else if (mono) {
                    image->pixels.create(info.nHeight, info.nWidth, CV_8UC1);
                    std::copy_n(frame.pBufAddr, size, image->pixels.data);
                } else {
                    image->pixels.create(info.nHeight, info.nWidth, CV_8UC3);
                    MV_CC_PIXEL_CONVERT_PARAM_EX convert{};
                    convert.nWidth = info.nWidth;
                    convert.nHeight = info.nHeight;
                    convert.enSrcPixelType = info.enPixelType;
                    convert.pSrcData = frame.pBufAddr;
                    convert.nSrcDataLen = source_size;
                    convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
                    convert.pDstBuffer = image->pixels.data;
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
            engine_context->save_reference_sample(image->pixels, frame_number);
        if (reference_only) {
            {
                std::lock_guard lock(open_mutex);
                camera.close();
            }
            if (!cv::imwrite(output.string(), image->pixels, {cv::IMWRITE_PNG_COMPRESSION, 1}))
                throw std::runtime_error("无法写入参考图");
            send_result("{\"width\":" + std::to_string(image->pixels.cols) +
                        ",\"height\":" + std::to_string(image->pixels.rows) + "}");
            return;
        }
        pipeline->submit({std::move(image), index, frame_number,
                         simulation && scan.mode == "area" ? "area_roll" : nullptr, position_frame,
                         track_roll ? std::optional<double>{roll_y} : std::nullopt,
                         std::chrono::duration_cast<std::chrono::milliseconds>(received_at.time_since_epoch()).count(),
                         sample_mode ? "white_tissue" : simulation ? "camera_reference" : nullptr, simulated_defect});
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
        } else if (command == "mirror-reference" && (argc == 4 || argc == 7)) {
            const auto base = argc == 4 ? load_reference_image(argv[2])
                                        : simulation_base(argv[2], std::stoi(argv[4]), std::stoi(argv[5]), argv[6], false);
            const MirrorFrames frames(base);
            if (!cv::imwrite(argv[3], frames.mean, {cv::IMWRITE_PNG_COMPRESSION, 1}))
                throw std::runtime_error("无法写入镜像均值参考图");
            reference_info(frames.mean, argv[3]);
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
                                      argc >= 26 ? std::stod(argv[25]) : 0, argc == 27 ? argv[26] : nullptr, false),
                          argc >= 17 ? Fov{std::stod(argv[15]), std::stod(argv[16])} : Fov{},
                          argc >= 25 ? argv[21] : "full",
                          argc >= 25 ? Placement{std::stod(argv[22]), std::stod(argv[23]), std::stoi(argv[24])}
                                     : Placement{}, argv[14]);
        } else if ((command == "replay" && (argc == 10 || argc == 16 || argc == 17 || argc == 18)) ||
                   (command == "trial-replay" && argc >= 22 && argc <= 25)) {
            const bool trial = command == "trial-replay";
            auto image = cv::imread(argv[2], cv::IMREAD_UNCHANGED);
            if (trial) {
                if (image.empty() || image.depth() != CV_8U ||
                    (image.channels() != 1 && image.channels() != 3 && image.channels() != 4))
                    throw std::runtime_error("请上传 8 位灰度、三通道或四通道彩色待检图");
                const bool detect_color_stain = std::string_view(argv[4]).find('s') != std::string_view::npos;
                const std::string pixel_format = argv[21];
                if (!detect_color_stain && image.channels() > 1) {
                    image = gray(image);
                } else if (detect_color_stain) {
                    if (image.channels() == 1)
                        throw std::runtime_error("异色脏污检测不支持 Mono8 灰度待检图，请上传彩色图片");
                    if (image.channels() == 4) cv::cvtColor(image, image, cv::COLOR_BGRA2BGR);
                    if (pixel_format == "BayerRG8") image = bayer_rg8_input(image);
                }
            }
            Inspection result;
            result.index = result.frame = 1;
            result.size = image.size();
            if (argc >= 16) result.fov = {std::stod(argv[10]), std::stod(argv[11])};
            const auto recipe = recipe_from(argv + 4, argc >= 16 ? argv + 12 : nullptr,
                                            argc >= 17 ? std::stod(argv[16]) : 0, argc >= 18 ? argv[17] : nullptr,
                                            true, trial ? image.size() : cv::Size{});
            if (trial && (argc == 23 || argc == 25)) {
                const std::string_view selected = argv[22];
                if (selected.size() != 1 || std::string_view("bhds").find(selected.front()) == std::string_view::npos ||
                    !recipe.has(selected.front()))
                    throw std::runtime_error("试检缺陷类型未启用或无效");
                result.trial_defect = selected.front();
            }
            if (trial && argc >= 24) {
                const bool preheat = std::stoi(argv[argc - 2]) != 0;
                const int repeats = std::stoi(argv[argc - 1]);
                if (repeats < 1 || repeats > 100) throw std::runtime_error("试检次数须为 1 到 100");
                for (int i = preheat ? -1 : 0; i < repeats; ++i) {
                    Inspection sample;
                    sample.size = result.size;
                    sample.fov = result.fov;
                    sample.algorithm_only = true;
                    inspect(sample, image, recipe);
                    if (sample.detect_error) {
                        result = std::move(sample);
                        result.index = result.frame = 1;
                        break;
                    }
                    if (i >= 0) result.algorithm_samples.push_back(sample.elapsed_ms);
                }
            }
            // Generate evidence and diagnostic images once outside the benchmark.
            if (!result.detect_error) inspect(result, image, recipe);
            if (!trial && !result.detect_error &&
                (!result.defects.empty() || (engine_context && engine_context->options.save_ok_images.value_or(false))))
                result.frame_original = std::make_shared<cv::Mat>(image);
            write_inspection(result, argv[3], engine_context && engine_context->options.save_ok_original.value_or(false));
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
