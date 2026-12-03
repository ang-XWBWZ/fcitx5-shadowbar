#pragma once

#include "hy_engine/bpe_tokenizer.hpp"
#include "hy_engine/hunyuan_dense.hpp"
#include "hy_engine/translation_cache.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace shadowbar::hy_engine {

struct TranslationInFlight;

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.8f;
    int top_k = 20;
    uint32_t seed = 42;
    float repeat_penalty = 1.0f;     // llama-style; 1.0 = disabled
    float presence_penalty = 0.0f;   // OpenAI-style additive penalty (per seen token)
    float frequency_penalty = 0.0f;  // OpenAI-style additive penalty (scaled by count)
};

/// Samples next token ID from logits using top-k, top-p, and temperature (greedy if temp <= 0).
int32_t sampleNextToken(std::vector<float> &logits,
                        const SamplingParams &params,
                        std::mt19937 &rng);

/// High-level multi-slot continuous-batching translation engine combining
/// `HunyuanDenseModel`, `GgufBpeTokenizer`, per-slot LCP KV cache reuse,
/// and dynamic prefill+decode micro-batching across concurrent callers.
class StandaloneTranslatorRuntime {
public:
    StandaloneTranslatorRuntime();
    ~StandaloneTranslatorRuntime();

    StandaloneTranslatorRuntime(const StandaloneTranslatorRuntime &) = delete;
    StandaloneTranslatorRuntime &operator=(const StandaloneTranslatorRuntime &) = delete;

    bool load(const std::string &model_path,
              size_t max_ctx = 2048,
              size_t threads = 10,
              std::string *error = nullptr,
              size_t max_slots = 16);

    bool loadFromFd(int fd,
                    const std::string &display_name,
                    size_t max_ctx = 2048,
                    size_t threads = 0,
                    std::string *error = nullptr,
                    size_t max_slots = 4);

    void unload();

    bool enableNpuPrefill(const std::string &pdi_path,
                          const std::string &insts_path,
                          size_t batch_tokens = 64,
                          size_t npu_mlp_slices = 4,
                          const std::string &dev_path = "/dev/accel/accel0",
                          std::string *error = nullptr,
                          size_t npu_down_chunks = 2,
                          bool enable_attn_proj = true);
    const HunyuanDenseModel &model() const { return model_; }

    struct GenerateStats {
        int prompt_tokens = 0;
        int cached_prefix_tokens = 0;
        int completion_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        bool truncated = false;
        ForwardProfile profile;
    };

    void setCacheConfig(bool enabled, long ttl_sec, size_t max_entries, bool persist, const std::string &dir);
    void setIdleResidentSec(long sec);
    TranslationCacheStats cacheStats() const;
    void clearCache();

    /// Thread-safe concurrent generation; concurrent calls coalesce automatically
    /// inside the continuous-batching scheduler up to `maxSlots()` parallel sequences.
    bool generateChat(const std::vector<std::pair<std::string, std::string>> &messages,
                      int max_tokens,
                      const SamplingParams &sampling,
                      const std::function<void(const std::string &piece)> &on_piece,
                      std::string &full_output,
                      GenerateStats *stats = nullptr);

    const GgufBpeTokenizer &tokenizer() const { return tokenizer_; }
    const HyMt2ModelConfig &config() const { return model_.config(); }
    size_t maxSlots() const { return max_slots_; }
    size_t activeSlotsCount() const { return active_slots_count_.load(std::memory_order_relaxed); }
    bool isBusy() const { return activeSlotsCount() > 0; }
    std::vector<bool> slotBusyStates() const;

    /// Read-only JSON snapshot: basic info, runtime/occupancy, workload, speed,
    /// cache and system resources. Performs no mutation and accepts no parameters;
    /// intended for monitoring only.
    std::string statusJson() const;

private:
    struct PendingRequest;
    struct SequenceSlot;

    void startScheduler();
    void stopScheduler();
    void schedulerLoop();
    void idleLoop();
    void ensureModelLoadedLocked(std::string *error);

    HunyuanDenseModel model_;
    GgufBpeTokenizer tokenizer_;
    size_t max_ctx_ = 2048;
    size_t max_slots_ = 0;
    std::vector<SequenceSlot> slots_;

    TranslationCache cache_;
    long idle_sec_ = 0;
    std::string model_path_;
    int model_fd_ = -1;
    size_t load_threads_ = 10;

    // Remembered NPU config so idle unload -> reload restores XDNA2 offload automatically.
    bool npu_configured_ = false;
    std::string npu_pdi_path_;
    std::string npu_insts_path_;
    size_t npu_batch_tokens_ = 64;
    size_t npu_mlp_slices_ = 4;
    std::string npu_dev_path_ = "/dev/accel/accel0";
    size_t npu_down_chunks_ = 2;
    bool npu_enable_attn_proj_ = true;

    std::atomic<bool> model_loaded_{false};
    std::atomic<bool> stop_idle_{false};
    std::thread idle_thread_;
    std::atomic<long long> last_activity_ms_{0};
    std::mutex flight_mu_;
    std::unordered_map<std::string, std::shared_ptr<TranslationInFlight>> flights_;

    mutable std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<PendingRequest>> waiting_queue_;
    bool stop_scheduler_ = false;
    std::thread scheduler_thread_;
    std::atomic<size_t> active_slots_count_{0};

    // ---- read-only status metrics (guarded by stats_mu_) ----
    std::chrono::steady_clock::time_point start_time_;
    mutable std::mutex stats_mu_;
    uint64_t req_total_ = 0;
    uint64_t req_inference_ = 0;
    uint64_t req_errors_ = 0;
    uint64_t tok_prompt_total_ = 0;
    uint64_t tok_completion_total_ = 0;
    uint64_t tok_cached_prefix_total_ = 0;
    double prefill_ms_total_ = 0.0;
    double decode_ms_total_ = 0.0;
    int last_prompt_ = 0;
    int last_completion_ = 0;
    int last_cached_prefix_ = 0;
    double last_prefill_ms_ = 0.0;
    double last_decode_ms_ = 0.0;
    double last_tok_s_ = 0.0;
    long long last_req_wall_ms_ = 0;
};

/// Multi-threaded HTTP/1.1 server exposing `/health`, `/status`, `/slots`, and concurrent `/v1/chat/completions`.
/// `host` selects the bind address; pass "0.0.0.0" to listen on all interfaces (default loopback).
int runHttpServer(StandaloneTranslatorRuntime &runtime, int port,
                  const std::string &host = "127.0.0.1");

} // namespace shadowbar::hy_engine
