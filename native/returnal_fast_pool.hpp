#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace returnal_fast {

// Low-latency reusable worker pool for parallel bands and CPU/NPU overlap.
// All worker threads stay resident across frames and park cleanly when idle.
class ThreadPool {
public:
    explicit ThreadPool(int threads) : count_(threads > 1 ? threads : 1) {
        if (count_ > 1) {
            try {
                workers_.reserve(size_t(count_ - 1));
                for (int id = 1; id < count_; ++id)
                    workers_.emplace_back([this, id] { worker_loop(id); });
            } catch (...) {
                stop();
                throw;
            }
        }
    }

    ~ThreadPool() { stop(); }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return count_; }

    // Run `fn(band, count_)` synchronously across all `count_` threads (band 0 on caller).
    template <typename Fn>
    void parallel_for(Fn&& fn) {
        if (count_ == 1) {
            fn(0, 1);
            return;
        }
        auto task = [&](int band) { fn(band, count_); };
        dispatch_sync(task);
    }

    // Launch `fn(band, worker_count)` asynchronously on background workers 1..(count_-1)
    // so the calling thread can run another task (e.g. Hexagon NPU graph.execute()).
    // Must be paired with wait_async() before any subsequent pool call.
    template <typename Fn>
    void launch_async_workers(Fn&& fn) {
        if (count_ == 1) {
            fn(0, 1);
            return;
        }
        const int bg = count_ - 1;
        async_fn_ = [f = std::forward<Fn>(fn), bg](int id) { f(id - 1, bg); };
        current_fn_ = &async_fn_;
        remaining_.store(bg, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++generation_;
        }
        cv_.notify_all();
    }

    void wait_async() {
        if (count_ == 1) return;
        wait_remaining();
        current_fn_ = nullptr;
        async_fn_ = nullptr;
    }

private:
    void dispatch_sync(std::function<void(int)> task) {
        current_fn_ = &task;
        const int bg = count_ - 1;
        remaining_.store(bg, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++generation_;
        }
        cv_.notify_all();
        task(0);
        wait_remaining();
        current_fn_ = nullptr;
    }

    void wait_remaining() {
        // Brief spin before sleeping avoids kernel wakeup latency without starving live games.
        for (int spin = 0; spin < 200; ++spin) {
            if (remaining_.load(std::memory_order_acquire) == 0) return;
            #if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
            #endif
        }
        std::unique_lock<std::mutex> lock(done_mutex_);
        done_cv_.wait(lock, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
    }

    void worker_loop(int id) {
        #ifdef _WIN32
        // Yield CPU priority to foreground games so overlay never causes game frame-time stutter.
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        #endif
        size_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this, seen] { return stopping_ || generation_ != seen; });
                if (stopping_) return;
                seen = generation_;
            }
            (*current_fn_)(id);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(done_mutex_);
                done_cv_.notify_one();
            }
        }
    }

    int count_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::mutex done_mutex_;
    std::condition_variable done_cv_;
    size_t generation_ = 0;
    bool stopping_ = false;
    std::atomic<int> remaining_{0};
    std::function<void(int)>* current_fn_ = nullptr;
    std::function<void(int)> async_fn_;
};

} // namespace returnal_fast
