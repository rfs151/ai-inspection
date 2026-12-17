#pragma once

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <vector>
#include <stdexcept>
#include <string>
#include <string_view>

inline constexpr std::uint64_t max_reference_pixels = std::uint64_t{16384} * 4096;

inline cv::Mat load_reference_image(const char* path) {
    auto image = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (image.empty() || (image.channels() != 1 && image.channels() != 3 && image.channels() != 4) ||
        (image.depth() != CV_8U && image.depth() != CV_16U))
        throw std::runtime_error("无法读取参考图，请使用可解码的 8 位或 16 位灰度、彩色图（例如 JPEG 或 PNG）");
    return image;
}

inline std::string reference_format(const char* path) {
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

inline cv::Mat adapt_reference_pixels(cv::Mat image, int width, int height, std::string_view color)
{
    if (!width) width = image.cols;
    if (!height) height = image.rows;
    if (width < 1 || height < 1 || uint64_t(width) * height > max_reference_pixels)
        throw std::runtime_error("参考图目标尺寸无效或超过 67108864 像素（16K × 4096）");
    if (image.depth() == CV_16U) image.convertTo(image, CV_8U, 255.0 / 65535);
    if (color == "mono" && image.channels() != 1)
        cv::cvtColor(image, image, image.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
    else if (color == "color" && image.channels() == 1) cv::cvtColor(image, image, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4) cv::cvtColor(image, image, cv::COLOR_BGRA2BGR);
    const int cols = std::min(width, image.cols), rows = std::min(height, image.rows);
    auto centered = image(cv::Rect((image.cols - cols) / 2, (image.rows - rows) / 2, cols, rows));
    cv::Mat adapted;
    const int top = (height - rows) / 2, left = (width - cols) / 2;
    cv::copyMakeBorder(centered, adapted, top, height - rows - top, left, width - cols - left,
                       cv::BORDER_WRAP | cv::BORDER_ISOLATED);
    return adapted;
}

template<class Images, class Decode>
inline cv::Mat mean_reference_images(const Images& files, Decode decode)
{
    if (files.empty()) throw std::runtime_error("没有可用于均值处理的参考样图");
    cv::Mat sum;
    cv::Size size;
    int type = -1;
    for (const auto& file : files) {
        const cv::Mat image = decode(file);
        if (image.empty() || (image.depth() != CV_8U && image.depth() != CV_16U) ||
            (image.channels() != 1 && image.channels() != 3 && image.channels() != 4))
            throw std::runtime_error("参考样图须为可解码的 8 位或 16 位灰度或彩色图像");
        if (sum.empty()) {
            size = image.size();
            type = image.type();
            sum = cv::Mat::zeros(size, CV_MAKETYPE(CV_64F, image.channels()));
        } else if (image.size() != size || image.type() != type) {
            throw std::runtime_error("所有参考样图必须具有相同的尺寸和色彩格式");
        }
        cv::add(sum, image, sum, cv::noArray(), CV_64F);
    }
    cv::Mat mean;
    sum.convertTo(mean, type, 1.0 / files.size());
    return mean;
}

inline cv::Mat mean_reference_images(const std::vector<std::filesystem::path>& files)
{
    return mean_reference_images(files, [](const auto& path) {
        return cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    });
}
