#include "cpu_mono.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define MONO_AVX2
#include <immintrin.h>
#endif

namespace {
#ifdef MONO_AVX2
// Match OpenCV's 15-bit BGR-to-gray coefficients and round only once.
constexpr int blue = 3735, green = 19235, red = 9798, rounding = 1 << 14;

template<int Channels>
__attribute__((target("avx2")))
void convert_avx2(const cv::Mat& src, cv::Mat& dst) {
    const auto bg = _mm256_set1_epi32(blue | (green << 16));
    const auto r = _mm256_set1_epi32(red);
    const auto bias = _mm256_set1_epi32(rounding);
    // Each lane reads four pixels. Overlap the two loads for BGR so the
    // last load ends exactly at the eighth pixel, including at row edges.
    constexpr int h = 16 - 4 * Channels;
    constexpr int c = Channels;
    const auto bg_index = _mm256_setr_epi8(
        0,-1,1,-1, c,-1,c+1,-1, 2*c,-1,2*c+1,-1, 3*c,-1,3*c+1,-1,
        h,-1,h+1,-1, h+c,-1,h+c+1,-1, h+2*c,-1,h+2*c+1,-1, h+3*c,-1,h+3*c+1,-1);
    const auto r_index = _mm256_setr_epi8(
        2,-1,-1,-1, c+2,-1,-1,-1, 2*c+2,-1,-1,-1, 3*c+2,-1,-1,-1,
        h+2,-1,-1,-1, h+c+2,-1,-1,-1, h+2*c+2,-1,-1,-1, h+3*c+2,-1,-1,-1);
    for (int y = 0; y < src.rows; ++y) {
        const auto* in = src.ptr(y);
        auto* out = dst.ptr(y);
        int x = 0;
        for (; x + 8 <= src.cols; x += 8, in += 8 * Channels) {
            const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in));
            const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + 8 * Channels - 16));
            const auto pixels = _mm256_set_m128i(hi, lo);
            const auto sum_bg = _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, bg_index), bg);
            const auto sum_r = _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, r_index), r);
            const auto gray = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(sum_bg, sum_r), bias), 15);
            const auto words = _mm_packs_epi32(_mm256_castsi256_si128(gray), _mm256_extracti128_si256(gray, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x), _mm_packus_epi16(words, words));
        }
        for (; x < src.cols; ++x, in += Channels)
            out[x] = (in[0] * blue + in[1] * green + in[2] * red + rounding) >> 15;
    }
}
#endif

void convert_rows(const cv::Mat& src, cv::Mat dst, bool avx2) {
#ifdef MONO_AVX2
    if (avx2) {
        if (src.channels() == 3) convert_avx2<3>(src, dst);
        else convert_avx2<4>(src, dst);
        return;
    }
#else
    (void)avx2;
#endif
    cv::cvtColor(src, dst, src.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
}

// One team per detector. The submitting thread processes the first stripe.
// Reuse workers across frames without changing global OpenCV thread settings.
class MonoWorkers {
    std::array<std::thread, 3> workers_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    unsigned generation_ = 0;
    int pending_ = 0;
    bool stopping_ = false;
    const cv::Mat* src_ = nullptr;
    cv::Mat* dst_ = nullptr;
    MonoConversion mode_;
    std::exception_ptr error_;

    void stripe(int index) {
        try {
            const int begin = src_->rows * index / mode_.threads;
            const int end = src_->rows * (index + 1) / mode_.threads;
            convert_rows(src_->rowRange(begin, end), dst_->rowRange(begin, end), mode_.avx2);
        } catch (...) {
            std::lock_guard lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }

    void worker(int index) {
        unsigned seen = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            if (index >= mode_.threads) continue;
            lock.unlock();
            stripe(index);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

public:
    ~MonoWorkers() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& thread : workers_) if (thread.joinable()) thread.join();
    }

    void run(const cv::Mat& src, cv::Mat& dst, MonoConversion mode) {
        std::unique_lock lock(mutex_);
        for (int i = 1; i < mode.threads; ++i)
            if (!workers_[i-1].joinable()) workers_[i-1] = std::thread(&MonoWorkers::worker, this, i);
        src_ = &src;
        dst_ = &dst;
        mode_ = mode;
        error_ = nullptr;
        pending_ = mode.threads - 1;
        ++generation_;
        lock.unlock();
        ready_.notify_all();
        stripe(0);
        lock.lock();
        done_.wait(lock, [&] { return pending_ == 0; });
        if (error_) std::rethrow_exception(error_);
    }
};
} // namespace

MonoConversion convert_upload_mono(const cv::Mat& image, cv::Mat output, bool parallel, bool avx2) {
    CV_Assert((image.type() == CV_8UC3 || image.type() == CV_8UC4) && !image.empty() &&
              output.type() == CV_8UC1 && image.size() == output.size());
    MonoConversion mode;
#ifdef MONO_AVX2
    mode.avx2 = avx2 && __builtin_cpu_supports("avx2");
#else
    (void)avx2;
#endif
    if (parallel) {
        static const int limit = std::clamp(std::thread::hardware_concurrency(), 1u, 4u);
        mode.threads = std::min(limit, image.rows);
    }
    if (mode.threads > 1) {
        thread_local MonoWorkers workers;
        workers.run(image, output, mode);
    } else {
        convert_rows(image, output, mode.avx2);
    }
    return mode;
}
