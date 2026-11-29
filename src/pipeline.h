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

class FramePool {
public:
    explicit FramePool(size_t capacity) : slots_(capacity) {}

    std::shared_ptr<cv::Mat> acquire() {
        for (auto& slot : slots_) {
            bool available = false;
            if (slot.in_use.compare_exchange_strong(available, true)) {
                return {&slot.image, [entry = &slot](cv::Mat*) { entry->in_use.store(false); }};
            }
        }
        return {};
    }

private:
    struct Slot {
        cv::Mat image;
        std::atomic_bool in_use{false};
    };
    std::vector<Slot> slots_;
};
