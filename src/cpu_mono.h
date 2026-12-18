#pragma once

#include <opencv2/core.hpp>

struct MonoConversion {
    int threads = 1;
    bool avx2 = false;
};

// Output must be the caller's preallocated Mono8 upload buffer.
MonoConversion convert_upload_mono(const cv::Mat& image, cv::Mat output, bool parallel, bool avx2);
