#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace shadowbar::hy_engine {

/// Persistent zero-syscall spin-hybrid worker pool for low-latency layer barriers.
class WorkerPool {
public:
    explicit WorkerPool(size_t num_threads = 0);
    ~WorkerPool();

    WorkerPool(const WorkerPool &) = delete;
    WorkerPool &operator=(const WorkerPool &) = delete;

    size_t threadCount() const { return total_threads_; }

    /// Runs `fn(begin, end)` across all worker threads including caller.
    void parallelFor(size_t total_items,
                     const std::function<void(size_t begin, size_t end)> &fn);

private:
    void workerLoop(size_t worker_id);

    size_t total_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;

    const std::function<void(size_t, size_t)> *current_fn_ = nullptr;
    size_t current_items_ = 0;
    size_t current_chunk_ = 64;

    // Separate hot atomics onto distinct 64B cache lines to prevent false sharing
    // across worker threads during dynamic work-stealing and barrier completion.
    alignas(64) std::atomic<size_t> next_item_{0};
    alignas(64) std::atomic<uint64_t> generation_{0};
    alignas(64) std::atomic<size_t> active_remaining_{0};
    alignas(64) std::atomic<size_t> sleeping_workers_{0};
    alignas(64) std::atomic<bool> done_waiting_{false};
    alignas(64) std::atomic<bool> stop_{false};
};

} // namespace shadowbar::hy_engine
