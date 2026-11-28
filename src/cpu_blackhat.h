#pragma once

#include <opencv2/core.hpp>

bool supports_fast_cpu_blackhat(const cv::Mat& image, int size);
cv::Mat fast_cpu_blackhat_mask(const cv::Mat& image, const cv::Mat& kernel, int contrast);
