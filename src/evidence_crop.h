#pragma once

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

struct Fov {
    double width = 0, height = 0;
    bool valid() const { return width > 0 && height > 0 && std::isfinite(width) && std::isfinite(height); }
};

struct LocalImage {
    cv::Mat pixels;
    cv::Rect region;
};

constexpr double defect_frame_margin_mm = 5.0;

inline cv::Rect expand_defect_box(cv::Rect box, cv::Size size, Fov fov, double margin_mm) {
    const cv::Rect frame({}, size);
    box &= frame;
    if (!fov.valid() || box.empty()) return box;
    const int x = cvCeil(std::min(double(size.width), margin_mm * size.width / fov.width));
    const int y = cvCeil(std::min(double(size.height), margin_mm * size.height / fov.height));
    return cv::Rect(box.x - x, box.y - y, box.width + 2 * x, box.height + 2 * y) & frame;
}

inline cv::Rect defect_crop_region(const cv::Mat& image, const cv::Rect& box, Fov fov = {}) {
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

inline cv::Mat crop_defect_pixels(const cv::Mat& image, const cv::Rect& region) {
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

inline LocalImage crop_defect(const cv::Mat& image, const cv::Rect& box, Fov fov = {}) {
    const auto region = defect_crop_region(image, box, fov);
    return {crop_defect_pixels(image, region), region};
}
