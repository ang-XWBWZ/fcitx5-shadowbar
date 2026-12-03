#include "hy_engine/thread_pool.hpp"
#include "hy_engine/pal.hpp"

#include <algorithm>

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace shadowbar::hy_engine {

namespace {

inline void cpuRelax() {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    _mm_pause();
#elif (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__aarch64__) || defined(__arm__))
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

} // namespace

WorkerPool::WorkerPool(size_t num_threads) {
    const size_t perf = pal::queryPerfCoreCount();
    const size_t desired =
        (num_threads > 0) ? num_threads : std::max<size_t>(1, perf);
    total_threads_ = std::clamp<size_t>(desired, 1, 64);
    for (size_t i = 1; i < total_threads_; ++i) {
        workers_.emplace_back([this, i]() { workerLoop(i); });
    }
}

WorkerPool::~WorkerPool() {
    stop_.store(true, std::memory_order_seq_cst);
    generation_.fetch_add(1, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(mu_);
        cv_work_.notify_all();
    }
    for (auto &t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void WorkerPool::parallelFor(
    size_t total_items,
    const std::function<void(size_t begin, size_t end)> &fn) {
    if (total_items == 0) {
        return;
    }
    if (total_threads_ <= 1 || total_items < 8) {
        fn(0, total_items);
        return;
    }

    current_fn_ = &fn;
    current_items_ = total_items;
    // Small workloads (e.g. 16 heads or 32 batch tokens) use fine 1-2 item chunks
    // so no straggler thread takes 2x items; large row matrices align to 8 rows
    // to match 8-row SIMD unrolling while balancing Zen 5 + Zen 5c cores.
    size_t chunk = 1;
    if (total_items >= total_threads_ * 12) {
        chunk = total_items / (total_threads_ * 5);
        chunk = std::max<size_t>(8, (chunk + 7) & ~size_t(7));
    } else if (total_items > total_threads_ * 4) {
        chunk = std::max<size_t>(1, total_items / (total_threads_ * 3));
    } else if (total_items > total_threads_ * 2) {
        chunk = 2;
    } else {
        chunk = 1;
    }
    current_chunk_ = chunk;
    next_item_.store(0, std::memory_order_relaxed);
    done_waiting_.store(false, std::memory_order_relaxed);
    active_remaining_.store(total_threads_, std::memory_order_release);
    generation_.fetch_add(1, std::memory_order_seq_cst);

    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_work_.notify_all();
    }

    // Caller pulls chunks dynamically alongside workers.
    for (;;) {
        const size_t begin = next_item_.fetch_add(chunk, std::memory_order_relaxed);
        if (begin >= total_items) {
            break;
        }
        const size_t end = std::min(total_items, begin + chunk);
        fn(begin, end);
    }

    if (active_remaining_.fetch_sub(1, std::memory_order_acq_rel) > 1) {
        for (int spin = 0; spin < 16384; ++spin) {
            if (active_remaining_.load(std::memory_order_acquire) == 0) {
                return;
            }
            cpuRelax();
        }
        done_waiting_.store(true, std::memory_order_seq_cst);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() {
            return active_remaining_.load(std::memory_order_acquire) == 0;
        });
        done_waiting_.store(false, std::memory_order_relaxed);
    }
}

void WorkerPool::workerLoop(size_t worker_id) {
    uint64_t seen_gen = 0;
    for (;;) {
        bool ready = false;
        // Brief active spin (~250 us across pauses) eliminates futex wakeups inside layers
        // while releasing SMT siblings much sooner when idle.
        for (int spin = 0; spin < 16384; ++spin) {
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
            if (generation_.load(std::memory_order_acquire) != seen_gen) {
                ready = true;
                break;
            }
            cpuRelax();
        }

        if (!ready) {
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       generation_.load(std::memory_order_seq_cst) != seen_gen;
            });
            lk.unlock();
            sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
        }

        seen_gen = generation_.load(std::memory_order_acquire);
        const auto *fn = current_fn_;
        const size_t total_items = current_items_;
        const size_t chunk = current_chunk_;
        (void)worker_id;

        if (fn) {
            for (;;) {
                const size_t begin = next_item_.fetch_add(chunk, std::memory_order_relaxed);
                if (begin >= total_items) {
                    break;
                }
                const size_t end = std::min(total_items, begin + chunk);
                (*fn)(begin, end);
            }
        }

        if (active_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (done_waiting_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }
}

} // namespace shadowbar::hy_engine
