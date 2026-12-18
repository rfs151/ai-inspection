#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#include <opencv2/core.hpp>

template<class T>
class BoundedQueue {
public:
    enum class Read { item, timeout, closed };

    explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}

    bool push(T&& value) {
        std::lock_guard lock(mutex_);
        if (closed_ || items_.size() == capacity_) return false;
        items_.push_back(std::move(value));
        high_water_ = std::max(high_water_, items_.size());
        changed_.notify_one();
        return true;
    }

    bool pop(T& value) {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return closed_ || !items_.empty(); });
        return take(value) == Read::item;
    }

    Read pop_for(T& value, std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        if (!changed_.wait_for(lock, timeout, [&] { return closed_ || !items_.empty(); }))
            return Read::timeout;
        return take(value);
    }

    void close() {
        std::lock_guard lock(mutex_);
        closed_ = true;
        changed_.notify_all();
    }

    std::pair<size_t, size_t> levels() {
        std::lock_guard lock(mutex_);
        return {items_.size(), high_water_};
    }

private:
    Read take(T& value) {
        if (items_.empty()) return Read::closed;
        value = std::move(items_.front());
        items_.pop_front();
        return Read::item;
    }

    size_t capacity_, high_water_ = 0;
    bool closed_ = false;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<T> items_;
};

// Capture and writers share reusable pixel buffers. A handoff releases the
// capture quota immediately, but the buffer stays busy until its writer exits.
class FramePool {
public:
    struct Buffer {
        cv::Mat pixels;
    private:
        friend class FramePool;
        bool writing = false;
        std::atomic_bool busy{false};
    };

    FramePool(size_t capacity, size_t writer_slots)
        : slots_(capacity + writer_slots), available_(capacity), upload_slots_(std::min<size_t>(capacity, 3)) {}

    // Allocate before acquisition starts. cudaHostAlloc during capture can
    // stall an in-flight upload long enough to fill the detection queue.
    void prepare_upload_buffers(const cv::Mat& sample, cv::MatAllocator* allocator) {
        if (!allocator || sample.empty()) return;
        for (size_t i = 0; i < upload_slots_; ++i) {
            auto& pixels = slots_[i].pixels;
            pixels.allocator = allocator;
            pixels.create(sample.size(), sample.type());
        }
    }

    std::shared_ptr<Buffer> acquire(cv::MatAllocator* upload_allocator) {
        size_t remaining = available_.load();
        do {
            if (!remaining) return {};
        } while (!available_.compare_exchange_weak(remaining, remaining - 1));
        for (size_t i = 0; i < slots_.size(); ++i) {
            auto& slot = slots_[i];
            bool available = false;
            if (slot.busy.compare_exchange_strong(available, true)) {
                // Pin only the first few buffers, even when writers fall behind.
                // Mat::create falls back to the default allocator on failure.
                if (i < upload_slots_ && slot.pixels.empty()) slot.pixels.allocator = upload_allocator;
                return {&slot, [this](Buffer* buffer) {
                    const bool writing = buffer->writing;
                    buffer->writing = false;
                    buffer->busy.store(false);
                    if (!writing) ++available_;
                }};
            }
        }
        ++available_;
        return {};
    }

    std::shared_ptr<cv::Mat> handoff(const std::shared_ptr<Buffer>& buffer) {
        buffer->writing = true;
        ++available_;
        return {buffer, &buffer->pixels};
    }

private:
    std::vector<Buffer> slots_;
    std::atomic_size_t available_;
    const size_t upload_slots_;
};
