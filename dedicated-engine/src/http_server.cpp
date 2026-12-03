#include "hy_engine/http_server.hpp"
#include "hy_engine/config.hpp"
#include "hy_engine/pal.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#ifndef _WIN32
#include <unistd.h>
#else
#include <process.h>
#endif

namespace shadowbar::hy_engine {

struct TranslationInFlight {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    std::string output;
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

static long long nowMsHC() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

namespace {

int32_t sampleNextTokenSpan(const float *logits,
                            size_t n,
                            const SamplingParams &params,
                            std::mt19937 &rng) {
    if (!logits || n == 0) {
        return 0;
    }
    if (params.temperature <= 1e-4f || params.top_k == 1) {
        size_t best = 0;
        float best_val = logits[0];
        for (size_t i = 1; i < n; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best = i;
            }
        }
        return static_cast<int32_t>(best);
    }

    const size_t k =
        (params.top_k > 0) ? std::min<size_t>(static_cast<size_t>(params.top_k), n)
                           : std::min<size_t>(40, n);

    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        cands.emplace_back(logits[i], static_cast<int32_t>(i));
    }
    std::partial_sort(
        cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
        [](const auto &a, const auto &b) { return a.first > b.first; });
    cands.resize(k);

    const float inv_t = 1.0f / std::max(1e-4f, params.temperature);
    const float max_l = cands.front().first;
    double sum_p = 0.0;
    std::vector<double> probs(k);
    for (size_t i = 0; i < k; ++i) {
        probs[i] = std::exp(static_cast<double>((cands[i].first - max_l) * inv_t));
        sum_p += probs[i];
    }
    const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 1.0;
    for (double &p : probs) {
        p *= inv_sum;
    }

    size_t keep = k;
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(params.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }

    std::discrete_distribution<size_t> dist(probs.begin(),
                                            probs.begin() + static_cast<std::ptrdiff_t>(keep));
    return cands[dist(rng)].second;
}

// Returns the length of the prefix of `s` that ends on a complete UTF-8 code
// point boundary, holding back any trailing incomplete multibyte sequence.
// GPT-2 byte-level BPE can split one character across several tokens, so a
// streamed piece may end mid-character; nlohmann::json::dump() would throw
// (incomplete UTF-8) if that piece is serialized. Buffer until it is complete.
size_t utf8CompletePrefixLen(const std::string &s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    size_t back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = static_cast<unsigned char>(s[i - 1]);
        if ((c & 0xC0) == 0x80) { --i; ++back; }
        else break;
    }
    if (i == 0) return 0;  // only continuation bytes; malformed
    const size_t leadpos = i - 1;
    const unsigned char lead = static_cast<unsigned char>(s[leadpos]);
    size_t need;
    if ((lead & 0x80) == 0x00) need = 1;
    else if ((lead & 0xE0) == 0xC0) need = 2;
    else if ((lead & 0xF0) == 0xE0) need = 3;
    else if ((lead & 0xF8) == 0xF0) need = 4;
    else return leadpos;  // invalid lead byte; hold from here
    if (leadpos + need <= n) return n;  // trailing sequence complete
    return leadpos;                     // trailing sequence incomplete
}

// Applies llama-style repeat penalty and OpenAI-style presence/frequency
// penalties to a mutable logits row, using a recent-token window.
void applySamplingPenalties(float *logits, size_t vocab,
                            const std::deque<int32_t> &recent,
                            const SamplingParams &sp) {
    if (sp.repeat_penalty == 1.0f && sp.presence_penalty == 0.0f &&
        sp.frequency_penalty == 0.0f) {
        return;
    }
    std::unordered_map<int32_t, int> counts;
    counts.reserve(recent.size());
    for (int32_t id : recent) {
        if (id >= 0 && static_cast<size_t>(id) < vocab) ++counts[id];
    }
    for (const auto &kv : counts) {
        const int32_t id = kv.first;
        const int cnt = kv.second;
        float l = logits[id];
        if (sp.repeat_penalty != 1.0f) {
            l = (l > 0.0f) ? l / sp.repeat_penalty : l * sp.repeat_penalty;
        }
        if (sp.presence_penalty != 0.0f) l -= sp.presence_penalty;
        if (sp.frequency_penalty != 0.0f) l -= sp.frequency_penalty * static_cast<float>(cnt);
        logits[id] = l;
    }
}

} // namespace

int32_t sampleNextToken(std::vector<float> &logits,
                        const SamplingParams &params,
                        std::mt19937 &rng) {
    return sampleNextTokenSpan(logits.data(), logits.size(), params, rng);
}

struct StandaloneTranslatorRuntime::PendingRequest {
    std::vector<int32_t> prompt_tokens;
    int max_tokens = 256;
    SamplingParams sampling;
    std::function<void(const std::string &piece)> on_piece;
    std::string full_output;
    GenerateStats *stats = nullptr;

    std::mutex mu;
    std::condition_variable cv;
    bool finished = false;
    bool ok = false;
};

struct StandaloneTranslatorRuntime::SequenceSlot {
    HunyuanKVCache kv;
    std::vector<int32_t> cached_prompt_tokens;
    std::deque<int32_t> recent_ids;  // recent token window for sampling penalties

    bool active = false;
    bool prefilling = false;
    std::shared_ptr<PendingRequest> req;
    size_t lcp = 0;
    size_t prompt_cursor = 0;
    size_t decode_pos = 0;
    int limit = 1;
    int comp_count = 0;
    int32_t next_token = 0;
    bool hit_eos = false;
    std::mt19937 rng{42};
    std::chrono::steady_clock::time_point t_start;
    std::chrono::steady_clock::time_point t_first_token;
    bool has_first_token = false;
};

StandaloneTranslatorRuntime::StandaloneTranslatorRuntime()
    : start_time_(std::chrono::steady_clock::now()) {}

StandaloneTranslatorRuntime::~StandaloneTranslatorRuntime() {
    unload();
}

void StandaloneTranslatorRuntime::unload() {
    stopScheduler();
    model_.unload();
    slots_.clear();
    model_loaded_.store(false);
#ifndef _WIN32
    if (model_fd_ >= 0) {
        ::close(model_fd_);
        model_fd_ = -1;
    }
#endif
}

void StandaloneTranslatorRuntime::startScheduler() {
    stopScheduler();
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stop_scheduler_ = false;
    }
    scheduler_thread_ = std::thread(&StandaloneTranslatorRuntime::schedulerLoop, this);
}

void StandaloneTranslatorRuntime::stopScheduler() {
    stop_idle_.store(true);
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stop_scheduler_ = true;
        for (auto &req : waiting_queue_) {
            std::lock_guard<std::mutex> rlk(req->mu);
            req->ok = false;
            req->finished = true;
            req->cv.notify_all();
        }
        waiting_queue_.clear();
    }
    queue_cv_.notify_all();
    if (scheduler_thread_.joinable()) {
        scheduler_thread_.join();
    }
    if (idle_thread_.joinable()) {
        idle_thread_.join();
    }
}

std::vector<bool> StandaloneTranslatorRuntime::slotBusyStates() const {
    std::lock_guard<std::mutex> lk(queue_mu_);
    std::vector<bool> res(slots_.size(), false);
    for (size_t i = 0; i < slots_.size(); ++i) {
        res[i] = slots_[i].active;
    }
    return res;
}

bool StandaloneTranslatorRuntime::load(const std::string &model_path,
                                       size_t max_ctx,
                                       size_t threads,
                                       std::string *error,
                                       size_t max_slots) {
    unload();
    if (!tokenizer_.loadFromGguf(model_path, error)) {
        return false;
    }
    if (!model_.loadFromGguf(model_path, threads, error)) {
        return false;
    }
    model_path_ = model_path;
    load_threads_ = threads;
    model_loaded_.store(true);
    last_activity_ms_.store(nowMsHC());
    max_ctx_ = std::max<size_t>(256, max_ctx);
    const size_t n_slots = std::max<size_t>(1, max_slots);
    max_slots_ = n_slots;
    slots_.clear();
    slots_.resize(n_slots);
    // Pre-allocate slot 0 so single-request latency pays zero allocation overhead.
    slots_[0].kv = model_.createKvCache(max_ctx_);
    startScheduler();
    stop_idle_.store(false);
    if (idle_thread_.joinable()) {
        idle_thread_.join();
    }
    idle_thread_ = std::thread(&StandaloneTranslatorRuntime::idleLoop, this);
    return true;
}

bool StandaloneTranslatorRuntime::loadFromFd(int fd,
                                             const std::string &display_name,
                                             size_t max_ctx,
                                             size_t threads,
                                             std::string *error,
                                             size_t max_slots) {
#ifdef _WIN32
    (void)fd;
    (void)display_name;
    (void)max_ctx;
    (void)threads;
    (void)max_slots;
    if (error) *error = "loadFromFd is only supported on POSIX/Android";
    return false;
#else
    unload();
    if (fd < 0) {
        if (error) *error = "invalid file descriptor";
        return false;
    }
    const int dup_fd = ::dup(fd);
    if (dup_fd < 0) {
        if (error) *error = "dup(fd) failed";
        return false;
    }
    if (!tokenizer_.loadFromFd(dup_fd, error) ||
        !model_.loadFromFd(dup_fd, threads, error)) {
        ::close(dup_fd);
        return false;
    }
    model_fd_ = dup_fd;
    model_path_ = display_name.empty() ? ("fd://" + std::to_string(fd)) : display_name;
    load_threads_ = threads;
    model_loaded_.store(true);
    last_activity_ms_.store(nowMsHC());
    max_ctx_ = std::max<size_t>(256, max_ctx);
    const size_t n_slots = std::max<size_t>(1, max_slots);
    max_slots_ = n_slots;
    slots_.clear();
    slots_.resize(n_slots);
    slots_[0].kv = model_.createKvCache(max_ctx_);
    startScheduler();
    stop_idle_.store(false);
    if (idle_thread_.joinable()) {
        idle_thread_.join();
    }
    idle_thread_ = std::thread(&StandaloneTranslatorRuntime::idleLoop, this);
    return true;
#endif
}

void StandaloneTranslatorRuntime::schedulerLoop() {
    using Clock = std::chrono::steady_clock;
    constexpr size_t kMaxBatchTokens = 64;

    const size_t vocab_size = model_.vocabSize();
    const int32_t eos_id = tokenizer_.eosId();
    const int32_t eot_id = 120008;
    const int32_t bos_id = tokenizer_.bosId();

    BatchWorkspace ws;
    std::vector<float> single_logits;
    std::vector<HunyuanKVCache *> slot_kv_ptrs(slots_.size(), nullptr);

    auto finish_slot = [&](SequenceSlot &slot, bool ok) {
        const auto req = slot.req;
        if (req && req->stats) {
            const auto t_end = Clock::now();
            const double prefill_ms =
                slot.has_first_token
                    ? std::chrono::duration<double, std::milli>(slot.t_first_token - slot.t_start)
                          .count()
                    : std::chrono::duration<double, std::milli>(t_end - slot.t_start).count();
            const double decode_ms =
                slot.has_first_token
                    ? std::chrono::duration<double, std::milli>(t_end - slot.t_first_token).count()
                    : 0.0;
            req->stats->prompt_tokens = static_cast<int>(req->prompt_tokens.size());
            req->stats->cached_prefix_tokens = static_cast<int>(slot.lcp);
            req->stats->completion_tokens = slot.comp_count;
            req->stats->prefill_ms = prefill_ms;
            req->stats->decode_ms = decode_ms;
            req->stats->truncated = (!slot.hit_eos && slot.comp_count >= slot.limit);
        }
        slot.active = false;
        slot.prefilling = false;
        slot.req.reset();
        if (req) {
            std::lock_guard<std::mutex> rlk(req->mu);
            req->ok = ok;
            req->finished = true;
            req->cv.notify_all();
        }
    };

    for (;;) {
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [&]() {
                if (stop_scheduler_) return true;
                if (!waiting_queue_.empty()) return true;
                for (const auto &s : slots_) {
                    if (s.active) return true;
                }
                return false;
            });
            if (stop_scheduler_) {
                for (auto &s : slots_) {
                    if (s.active) finish_slot(s, false);
                }
                active_slots_count_.store(0, std::memory_order_relaxed);
                return;
            }

            // Admit waiting requests into idle slots (prefer longest LCP prefix cache hit).
            while (!waiting_queue_.empty()) {
                size_t best_slot = slots_.size();
                size_t best_lcp = 0;
                const auto &req = waiting_queue_.front();
                for (size_t i = 0; i < slots_.size(); ++i) {
                    if (slots_[i].active) continue;
                    size_t lcp = 0;
                    const size_t lim =
                        std::min(slots_[i].cached_prompt_tokens.size(), req->prompt_tokens.size());
                    while (lcp < lim && slots_[i].cached_prompt_tokens[lcp] == req->prompt_tokens[lcp]) {
                        ++lcp;
                    }
                    if (best_slot == slots_.size() || lcp > best_lcp) {
                        best_slot = i;
                        best_lcp = lcp;
                    }
                }
                if (best_slot == slots_.size()) {
                    break;
                }
                waiting_queue_.pop_front();

                auto &s = slots_[best_slot];
                if (s.kv.max_seq == 0) {
                    s.kv = model_.createKvCache(max_ctx_);
                }
                if (best_lcp >= req->prompt_tokens.size()) {
                    best_lcp = req->prompt_tokens.size() - 1;
                }
                s.active = true;
                s.prefilling = true;
                s.req = req;
                s.lcp = best_lcp;
                s.prompt_cursor = best_lcp;
                s.decode_pos = req->prompt_tokens.size();
                s.limit = std::clamp(
                    req->max_tokens, 1,
                    static_cast<int>(s.kv.max_seq - req->prompt_tokens.size()));
                s.comp_count = 0;
                s.next_token = 0;
                s.hit_eos = false;
                s.rng.seed(req->sampling.seed);
                s.t_start = Clock::now();
                s.has_first_token = false;
                s.cached_prompt_tokens = req->prompt_tokens;
                s.recent_ids.clear();
                {
                    const size_t keep = std::min<size_t>(64, req->prompt_tokens.size());
                    for (size_t ri = req->prompt_tokens.size() - keep;
                         ri < req->prompt_tokens.size(); ++ri) {
                        s.recent_ids.push_back(req->prompt_tokens[ri]);
                    }
                }
                slot_kv_ptrs[best_slot] = &s.kv;
            }

            size_t active_cnt = 0;
            for (const auto &s : slots_) {
                if (s.active) ++active_cnt;
            }
            active_slots_count_.store(active_cnt, std::memory_order_relaxed);
        }

        // Assemble mixed decode + prefill token batch across all active slots.
        std::vector<BatchTokenInput> batch;
        std::vector<size_t> logit_slots;
        batch.reserve(kMaxBatchTokens);
        logit_slots.reserve(slots_.size());

        // 1) All ready decoding slots contribute 1 token each.
        for (size_t i = 0; i < slots_.size() && batch.size() < kMaxBatchTokens; ++i) {
            auto &s = slots_[i];
            if (!s.active || s.prefilling) continue;
            batch.push_back({s.next_token, i, s.decode_pos, true});
            logit_slots.push_back(i);
            ++s.decode_pos;
        }

        // 2) Prefilling slots consume remaining batch capacity cleanly.
        for (size_t i = 0; i < slots_.size() && batch.size() < kMaxBatchTokens; ++i) {
            auto &s = slots_[i];
            if (!s.active || !s.prefilling) continue;
            const size_t total = s.req->prompt_tokens.size();
            while (s.prompt_cursor < total && batch.size() < kMaxBatchTokens) {
                const bool is_last = (s.prompt_cursor + 1 == total);
                batch.push_back({s.req->prompt_tokens[s.prompt_cursor], i, s.prompt_cursor, is_last});
                ++s.prompt_cursor;
                if (is_last) {
                    s.prefilling = false;
                    logit_slots.push_back(i);
                    break;
                }
            }
        }

        if (batch.empty()) {
            continue;
        }

        bool step_ok = false;
        ForwardProfile step_prof;
        bool want_prof = false;
        for (const auto &s : slots_) {
            if (s.active && s.req && s.req->stats) {
                want_prof = true;
                break;
            }
        }
        if (batch.size() == 1) {
            const auto &it = batch[0];
            step_ok = model_.forwardToken(
                it.token_id, it.pos, slots_[it.slot_idx].kv,
                it.need_logits ? &single_logits : nullptr, nullptr,
                want_prof ? &step_prof : nullptr);
        } else {
            step_ok = model_.stepBatch(
                batch.data(), batch.size(), slot_kv_ptrs.data(), slots_.size(), ws,
                want_prof ? &step_prof : nullptr);
        }

        if (!step_ok) {
            std::lock_guard<std::mutex> lk(queue_mu_);
            for (const auto &it : batch) {
                if (slots_[it.slot_idx].active) {
                    finish_slot(slots_[it.slot_idx], false);
                }
            }
            continue;
        }

        if (want_prof) {
            for (auto &s : slots_) {
                if (s.active && s.req && s.req->stats) {
                    auto &p = s.req->stats->profile;
                    p.embd_ms += step_prof.embd_ms;
                    p.qkv_ms += step_prof.qkv_ms;
                    p.rope_norm_ms += step_prof.rope_norm_ms;
                    p.attn_ms += step_prof.attn_ms;
                    p.wo_ms += step_prof.wo_ms;
                    p.mlp_ms += step_prof.mlp_ms;
                    p.lm_head_ms += step_prof.lm_head_ms;
                }
            }
        }

        // Sample next tokens & trigger per-request completion/callbacks outside lock.
        std::vector<size_t> slots_to_finish;
        for (size_t k = 0; k < logit_slots.size(); ++k) {
            const size_t s_idx = logit_slots[k];
            auto &s = slots_[s_idx];
            if (!s.active) continue;
            if (!s.has_first_token) {
                s.t_first_token = Clock::now();
                s.has_first_token = true;
            }
            float *logits_ptr = (batch.size() == 1)
                                    ? single_logits.data()
                                    : (ws.logits_batch.data() + k * vocab_size);
            applySamplingPenalties(logits_ptr, vocab_size, s.recent_ids, s.req->sampling);
            const int32_t tok =
                sampleNextTokenSpan(logits_ptr, vocab_size, s.req->sampling, s.rng);
            if (tok == eos_id || tok == eot_id || tok == bos_id) {
                s.hit_eos = true;
                slots_to_finish.push_back(s_idx);
                continue;
            }
            ++s.comp_count;
            const std::string piece = tokenizer_.decodePiece(tok, true);
            if (!piece.empty()) {
                s.req->full_output += piece;
                if (s.req->on_piece) {
                    try {
                        s.req->on_piece(piece);
                    } catch (...) {
                        // A client callback must never terminate the scheduler thread.
                    }
                }
            }
            s.next_token = tok;
            s.recent_ids.push_back(tok);
            if (s.recent_ids.size() > 64) s.recent_ids.pop_front();
            if (s.comp_count >= s.limit || s.decode_pos >= s.kv.max_seq) {
                slots_to_finish.push_back(s_idx);
            }
        }

        if (!slots_to_finish.empty()) {
            std::lock_guard<std::mutex> lk(queue_mu_);
            for (const size_t s_idx : slots_to_finish) {
                if (slots_[s_idx].active) {
                    finish_slot(slots_[s_idx], true);
                }
            }
            size_t active_cnt = 0;
            for (const auto &s : slots_) {
                if (s.active) ++active_cnt;
            }
            active_slots_count_.store(active_cnt, std::memory_order_relaxed);
        }
    }
}

void StandaloneTranslatorRuntime::setCacheConfig(bool enabled, long ttl_sec, size_t max_entries,
                                                bool persist, const std::string &dir) {
    cache_.configure(enabled, ttl_sec, max_entries, persist, dir);
}

void StandaloneTranslatorRuntime::setIdleResidentSec(long sec) { idle_sec_ = sec; }

TranslationCacheStats StandaloneTranslatorRuntime::cacheStats() const { return cache_.stats(); }

void StandaloneTranslatorRuntime::clearCache() { cache_.clear(); }

bool StandaloneTranslatorRuntime::enableNpuPrefill(const std::string &pdi_path,
                                                   const std::string &insts_path,
                                                   size_t batch_tokens,
                                                   size_t npu_mlp_slices,
                                                   const std::string &dev_path,
                                                   std::string *error,
                                                   size_t npu_down_chunks,
                                                   bool enable_attn_proj) {
    if (!model_.enableNpuPrefill(pdi_path, insts_path, batch_tokens, npu_mlp_slices,
                                 dev_path, error, npu_down_chunks, enable_attn_proj)) {
        return false;
    }
    npu_configured_ = true;
    npu_pdi_path_ = pdi_path;
    npu_insts_path_ = insts_path;
    npu_batch_tokens_ = batch_tokens;
    npu_mlp_slices_ = npu_mlp_slices;
    npu_dev_path_ = dev_path;
    npu_down_chunks_ = npu_down_chunks;
    npu_enable_attn_proj_ = enable_attn_proj;
    return true;
}

void StandaloneTranslatorRuntime::ensureModelLoadedLocked(std::string *error) {
    if (model_loaded_.load()) return;
    std::string err;
    const bool loaded = (model_fd_ >= 0)
                            ? model_.loadFromFd(model_fd_, load_threads_, &err)
                            : model_.loadFromGguf(model_path_, load_threads_, &err);
    if (!loaded) {
        if (error) *error = err;
        return;
    }
    if (npu_configured_) {
        std::string nerr;
        if (!model_.enableNpuPrefill(npu_pdi_path_, npu_insts_path_, npu_batch_tokens_,
                                     npu_mlp_slices_, npu_dev_path_, &nerr,
                                     npu_down_chunks_, npu_enable_attn_proj_)) {
            std::cerr << "[hy-engine] warn: NPU reload fallback to CPU (" << nerr << ")"
                      << std::endl;
        }
    }
    for (size_t i = 0; i < slots_.size(); ++i) {
        slots_[i].kv = HunyuanKVCache{};
        slots_[i].cached_prompt_tokens.clear();
    }
    if (!slots_.empty()) {
        slots_[0].kv = model_.createKvCache(max_ctx_);
    }
    model_loaded_.store(true);
    std::cerr << "[hy-engine] model reloaded" << std::endl;
}

void StandaloneTranslatorRuntime::idleLoop() {
    while (!stop_idle_.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (stop_idle_.load()) break;
        if (idle_sec_ <= 0 || !model_loaded_.load()) continue;
        if (nowMsHC() - last_activity_ms_.load() < idle_sec_ * 1000) continue;
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_scheduler_) break;
        if (!waiting_queue_.empty()) continue;
        size_t active = 0;
        for (auto &s : slots_) { if (s.active) ++active; }
        if (active > 0) continue;
        model_.unload();
        for (auto &s : slots_) {
            s.kv = HunyuanKVCache{};
            s.cached_prompt_tokens.clear();
        }
        model_loaded_.store(false);
        std::cerr << "[hy-engine] idle " << idle_sec_ << "s, model unloaded" << std::endl;
    }
}

bool StandaloneTranslatorRuntime::generateChat(
    const std::vector<std::pair<std::string, std::string>> &messages,
    int max_tokens,
    const SamplingParams &sampling,
    const std::function<void(const std::string &piece)> &on_piece,
    std::string &full_output,
    GenerateStats *stats) {
    full_output.clear();
    if (slots_.empty()) return false;
    last_activity_ms_.store(nowMsHC());
    { std::lock_guard<std::mutex> lk(stats_mu_); ++req_total_; }

    const bool use_cache = cache_.enabled();
    std::string ckey;
    if (use_cache) {
        ckey = makeTranslationCacheKey(messages);
        CachedTranslation hit;
        if (cache_.lookup(ckey, hit)) {
            full_output = hit.output;
            if (on_piece) on_piece(hit.output);
            if (stats) {
                stats->prompt_tokens = hit.prompt_tokens;
                stats->completion_tokens = hit.completion_tokens;
                stats->cached_prefix_tokens = hit.prompt_tokens;
            }
            last_activity_ms_.store(nowMsHC());
            return true;
        }
    }

    std::shared_ptr<TranslationInFlight> flight;
    bool owner = false;
    if (use_cache) {
        std::lock_guard<std::mutex> lk(flight_mu_);
        auto it = flights_.find(ckey);
        if (it != flights_.end()) {
            flight = it->second;
        } else {
            flight = std::make_shared<TranslationInFlight>();
            flights_[ckey] = flight;
            owner = true;
        }
    }
    if (use_cache && !owner) {
        std::unique_lock<std::mutex> lk(flight->mu);
        flight->cv.wait(lk, [&]() { return flight->done; });
        if (flight->ok) {
            full_output = flight->output;
            if (on_piece) on_piece(full_output);
            if (stats) {
                stats->prompt_tokens = flight->prompt_tokens;
                stats->completion_tokens = flight->completion_tokens;
            }
        }
        return flight->ok;
    }

    bool ok = false;
    std::string outp;
    int ptok = 0;
    int ctok = 0;
    {
        std::vector<int32_t> prompt_tokens = tokenizer_.encodeChatPrompt(messages, true);
        if (!prompt_tokens.empty() && prompt_tokens.size() < max_ctx_) {
            GenerateStats local_stats;
            auto req = std::make_shared<PendingRequest>();
            req->prompt_tokens = std::move(prompt_tokens);
            req->max_tokens = max_tokens;
            req->sampling = sampling;
            req->on_piece = on_piece;
            req->stats = &local_stats;
            bool queued = false;
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                if (!stop_scheduler_) {
                    if (!model_loaded_.load()) {
                        std::string lerr;
                        ensureModelLoadedLocked(&lerr);
                    }
                    if (model_loaded_.load()) {
                        waiting_queue_.push_back(req);
                        queued = true;
                    }
                }
            }
            if (queued) {
                queue_cv_.notify_one();
                {
                    std::unique_lock<std::mutex> lk(req->mu);
                    req->cv.wait(lk, [&]() { return req->finished; });
                }
                ok = req->ok;
                if (ok) {
                    outp = std::move(req->full_output);
                    ptok = local_stats.prompt_tokens;
                    ctok = local_stats.completion_tokens;
                    if (stats) *stats = local_stats;
                    std::lock_guard<std::mutex> lk(stats_mu_);
                    ++req_inference_;
                    tok_prompt_total_ += static_cast<uint64_t>(local_stats.prompt_tokens);
                    tok_completion_total_ += static_cast<uint64_t>(local_stats.completion_tokens);
                    tok_cached_prefix_total_ += static_cast<uint64_t>(local_stats.cached_prefix_tokens);
                    prefill_ms_total_ += local_stats.prefill_ms;
                    decode_ms_total_ += local_stats.decode_ms;
                    last_prompt_ = local_stats.prompt_tokens;
                    last_completion_ = local_stats.completion_tokens;
                    last_cached_prefix_ = local_stats.cached_prefix_tokens;
                    last_prefill_ms_ = local_stats.prefill_ms;
                    last_decode_ms_ = local_stats.decode_ms;
                    const double _tot_ms = local_stats.prefill_ms + local_stats.decode_ms;
                    last_tok_s_ = _tot_ms > 0.0 ? local_stats.completion_tokens * 1000.0 / _tot_ms : 0.0;
                    last_req_wall_ms_ = nowMsHC();
                } else {
                    std::lock_guard<std::mutex> lk(stats_mu_);
                    ++req_errors_;
                }
            }
        }
    }
    if (ok) full_output = outp;

    if (use_cache && owner) {
        if (ok) {
            CachedTranslation v;
            v.output = outp;
            v.prompt_tokens = ptok;
            v.completion_tokens = ctok;
            std::string src;
            for (const auto &m : messages) {
                if (!src.empty()) src += " | ";
                src += m.second;
            }
            cache_.store(ckey, src, v);
        }
        {
            std::lock_guard<std::mutex> lk(flight_mu_);
            flights_.erase(ckey);
        }
        {
            std::lock_guard<std::mutex> lk(flight->mu);
            flight->done = true;
            flight->ok = ok;
            flight->output = outp;
            flight->prompt_tokens = ptok;
            flight->completion_tokens = ctok;
        }
        flight->cv.notify_all();
    }
    last_activity_ms_.store(nowMsHC());
    return ok;
}

std::string StandaloneTranslatorRuntime::statusJson() const {
    using namespace std::chrono;
    nlohmann::json j;
    j["service"] = "shadowbar-hy-engine";
    j["version"] = "0.1.0-m1";
    j["read_only"] = true;
#ifdef _WIN32
    j["pid"] = static_cast<long>(_getpid());
#else
    j["pid"] = static_cast<long>(::getpid());
#endif
    const long long now_wall = nowMsHC();
    j["time_ms"] = now_wall;
    {
        std::time_t tt = std::time(nullptr);
        std::tm tmv{};
#ifdef _WIN32
        localtime_s(&tmv, &tt);
#else
        localtime_r(&tt, &tmv);
#endif
        char buf[40];
        std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S%z", &tmv);
        j["time"] = std::string(buf);
    }
    j["uptime_sec"] =
        duration_cast<duration<double>>(steady_clock::now() - start_time_).count();

    // ---- basic info ----
    const HyMt2ModelConfig &mc = model_.config();
    std::string base = model_path_;
    const auto slash = base.find_last_of('/');
    if (slash != std::string::npos) base = base.substr(slash + 1);
    nlohmann::json basic;
    basic["model_file"] = base;
    basic["model_path"] = model_path_;
    basic["architecture"] = mc.architecture;
    basic["n_layers"] = mc.block_count;
    basic["n_embd"] = mc.embedding_length;
    basic["n_ff"] = mc.feed_forward_length;
    basic["n_head"] = mc.head_count;
    basic["n_head_kv"] = mc.head_count_kv;
    basic["key_length"] = mc.key_length;
    basic["value_length"] = mc.value_length;
    basic["vocab_size"] = model_.vocabSize();
    basic["ctx_max"] = max_ctx_;
    basic["threads"] = load_threads_;
    basic["slots_max"] = max_slots_;
    basic["backend"] = model_.isNpuPrefillEnabled() ? "npu+cpu" : "cpu";
    basic["isa"] = isaName(isaLevel());
    basic["cpu_caps"] = formatCpuCapabilities(detectCpuCapabilities());
    j["basic"] = basic;

    // ---- runtime / occupancy ----
    const std::vector<bool> states = slotBusyStates();
    nlohmann::json jslots = nlohmann::json::array();
    for (size_t i = 0; i < states.size(); ++i) {
        nlohmann::json s;
        s["id"] = i;
        s["processing"] = states[i];
        jslots.push_back(s);
    }
    size_t waiting = 0;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        waiting = waiting_queue_.size();
    }
    const size_t active = active_slots_count_.load(std::memory_order_relaxed);
    nlohmann::json rt;
    rt["model_loaded"] = model_loaded_.load();
    rt["busy"] = active > 0;
    rt["slots_active"] = active;
    rt["slots_max"] = max_slots_;
    rt["waiting_queue"] = waiting;
    rt["slots"] = jslots;
    j["runtime"] = rt;

    // ---- workload + speed ----
    nlohmann::json wl;
    nlohmann::json sp;
    nlohmann::json last;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        wl["requests_total"] = req_total_;
        wl["requests_inference"] = req_inference_;
        wl["requests_errors"] = req_errors_;
        wl["prompt_tokens_total"] = tok_prompt_total_;
        wl["completion_tokens_total"] = tok_completion_total_;
        wl["cached_prefix_tokens_total"] = tok_cached_prefix_total_;
        wl["avg_prompt_tokens"] =
            req_inference_ ? static_cast<double>(tok_prompt_total_) / req_inference_ : 0.0;
        wl["avg_completion_tokens"] =
            req_inference_ ? static_cast<double>(tok_completion_total_) / req_inference_ : 0.0;
        const double total_ms = prefill_ms_total_ + decode_ms_total_;
        sp["avg_prefill_ms"] = req_inference_ ? prefill_ms_total_ / req_inference_ : 0.0;
        sp["avg_decode_ms"] = req_inference_ ? decode_ms_total_ / req_inference_ : 0.0;
        sp["avg_tok_per_s"] =
            total_ms > 0.0 ? static_cast<double>(tok_completion_total_) * 1000.0 / total_ms : 0.0;
        last["prompt_tokens"] = last_prompt_;
        last["completion_tokens"] = last_completion_;
        last["cached_prefix_tokens"] = last_cached_prefix_;
        last["prefill_ms"] = last_prefill_ms_;
        last["decode_ms"] = last_decode_ms_;
        last["tok_per_s"] = last_tok_s_;
        last["ago_sec"] = last_req_wall_ms_
                              ? static_cast<double>(now_wall - last_req_wall_ms_) / 1000.0
                              : -1.0;
        sp["last"] = last;
    }
    j["workload"] = wl;
    j["speed"] = sp;

    // ---- translation cache ----
    const TranslationCacheStats cs = cacheStats();
    nlohmann::json ca;
    ca["entries"] = cs.entries;
    ca["hits"] = cs.hits;
    ca["misses"] = cs.misses;
    ca["stores"] = cs.stores;
    ca["evictions"] = cs.evictions;
    const double lookups = static_cast<double>(cs.hits + cs.misses);
    ca["hit_rate"] = lookups > 0.0 ? static_cast<double>(cs.hits) / lookups : 0.0;
    j["cache"] = ca;

    // ---- system resources ----
    const pal::SystemMetrics sm = pal::querySystemMetrics();
    nlohmann::json sys;
    sys["rss_mb"] = sm.rss_mb;
    sys["loadavg_1m"] = sm.loadavg_1m;
    sys["loadavg_5m"] = sm.loadavg_5m;
    sys["loadavg_15m"] = sm.loadavg_15m;
    sys["host_uptime_sec"] = sm.host_uptime_sec;
    sys["cpu_count"] = sm.cpu_count;
    sys["mem_total_mb"] = sm.mem_total_mb;
    sys["mem_available_mb"] = sm.mem_available_mb;
    if (sm.thermal_celsius > 0.0) {
        sys["thermal_celsius"] = sm.thermal_celsius;
    }
    j["system"] = sys;

    return j.dump();
}

namespace {

bool sendAll(pal::SocketFd fd, const char *data, size_t len) {
    return pal::netSendAll(fd, data, len);
}

void sendHttpJson(pal::SocketFd fd, int status, const std::string &body) {
    const char *reason = (status == 200) ? "OK" : "Bad Request";
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + reason +
                      "\r\nContent-Type: application/json\r\n"
                      "Content-Length: " +
                      std::to_string(body.size()) +
                      "\r\nConnection: close\r\n\r\n";
    sendAll(fd, hdr.data(), hdr.size());
    sendAll(fd, body.data(), body.size());
}

std::string toLowerAscii(std::string s) {
    for (char &ch : s) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return s;
}

bool readHttpRequest(pal::SocketFd fd, std::string &method, std::string &path, std::string &body) {
    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const int n = pal::netRecv(fd, buf, sizeof(buf));
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 256u * 1024u) {
            return false;
        }
    }

    const std::string headers = raw.substr(0, hdr_end);
    const size_t line_end = headers.find("\r\n");
    const std::string req_line =
        (line_end == std::string::npos) ? headers : headers.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos
                                                  : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        return false;
    }
    method = req_line.substr(0, sp1);
    path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);

    size_t content_len = 0;
    const std::string lower_hdrs = toLowerAscii(headers);
    if (const size_t cl_pos = lower_hdrs.find("content-length:");
        cl_pos != std::string::npos) {
        content_len = static_cast<size_t>(
            std::strtoull(lower_hdrs.c_str() + cl_pos + 15, nullptr, 10));
    }

    body = raw.substr(hdr_end + 4);
    while (body.size() < content_len) {
        const int n = pal::netRecv(fd, buf, sizeof(buf));
        if (n <= 0) {
            break;
        }
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_len && content_len > 0) {
        body.resize(content_len);
    }
    return true;
}

} // namespace

int runHttpServer(StandaloneTranslatorRuntime &runtime, int port, const std::string &host) {
    const pal::SocketFd srv = pal::netBindAndListen(host, port, 64);
    if (srv == pal::kInvalidSocket) {
        std::cerr << "Error: failed to bind/listen on " << host << ":" << port << "\n";
        return 1;
    }

    std::cout << "shadowbar-hy-engine listening on http://" << host << ":" << port
              << " (max_slots=" << runtime.maxSlots() << ")\n"
              << std::flush;

    std::atomic<size_t> active_handlers{0};
    const size_t max_handlers = std::max<size_t>(32, runtime.maxSlots() * 4);

    auto handle_client = [&](pal::SocketFd cli) {
        struct HandlerGuard {
            pal::SocketFd fd;
            std::atomic<size_t> &cnt;
            ~HandlerGuard() {
                pal::netClose(fd);
                cnt.fetch_sub(1, std::memory_order_relaxed);
            }
        } guard{cli, active_handlers};

        std::string method, path, body;
        if (!readHttpRequest(cli, method, path, body)) {
            return;
        }

        if (method == "GET" && path == "/health") {
            const bool npu_on = runtime.model().isNpuPrefillEnabled();
            nlohmann::json hj = {
                {"status", "ok"},
                {"backend", npu_on ? "npu+cpu" : "cpu"},
                {"npu_enabled", npu_on},
            };
            sendHttpJson(cli, 200, hj.dump());
            return;
        }

        if (path == "/status" || path == "/stats") {
            if (method != "GET") {
                sendHttpJson(cli, 405,
                             R"({"error":"method_not_allowed","hint":"read-only; use GET"})");
                return;
            }
            sendHttpJson(cli, 200, runtime.statusJson());
            return;
        }

        if (method == "GET" && path == "/slots") {
            const auto states = runtime.slotBusyStates();
            nlohmann::json arr = nlohmann::json::array();
            for (size_t i = 0; i < states.size(); ++i) {
                arr.push_back({{"id", i}, {"is_processing", states[i]}});
            }
            sendHttpJson(cli, 200, arr.dump());
            return;
        }

        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            sendHttpJson(
                cli, 200,
                R"({"object":"list","data":[{"id":"hy-mt2-1.8b-2bit","object":"model"}]})");
            return;
        }

        if (method == "GET" && path == "/cache/stats") {
            const auto st = runtime.cacheStats();
            nlohmann::json j = {{"entries", st.entries}, {"hits", st.hits}, {"misses", st.misses},
                                {"stores", st.stores}, {"evictions", st.evictions}};
            sendHttpJson(cli, 200, j.dump());
            return;
        }

        if (method == "POST" && path == "/cache/clear") {
            runtime.clearCache();
            sendHttpJson(cli, 200, R"({"status":"cleared"})");
            return;
        }

        if (method == "POST" && path == "/v1/chat/completions") {
            try {
                const auto j = nlohmann::json::parse(body);
                std::vector<std::pair<std::string, std::string>> msgs;
                if (j.contains("messages") && j["messages"].is_array()) {
                    for (const auto &m : j["messages"]) {
                        msgs.emplace_back(m.value("role", "user"),
                                          m.value("content", ""));
                    }
                }
                SamplingParams sp;
                sp.temperature = j.value("temperature", 0.7f);
                sp.top_p = j.value("top_p", 0.8f);
                sp.top_k = j.value("top_k", 20);
                sp.seed = j.value("seed", 42u);
                sp.repeat_penalty =
                    j.value("repeat_penalty", j.value("repetition_penalty", 1.0f));
                sp.presence_penalty = j.value("presence_penalty", 0.0f);
                sp.frequency_penalty = j.value("frequency_penalty", 0.0f);
                const int max_tokens = j.value("max_tokens", 512);
                const bool stream = j.value("stream", false);

                if (stream) {
                    const std::string hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Connection: close\r\n\r\n";
                    sendAll(cli, hdr.data(), hdr.size());

                    std::string full_out;
                    StandaloneTranslatorRuntime::GenerateStats stats;
                    std::string stream_buf;
                    auto flush_stream = [&](bool final) {
                        const size_t cut =
                            final ? stream_buf.size() : utf8CompletePrefixLen(stream_buf);
                        if (cut == 0) return;
                        nlohmann::json ev = {
                            {"choices",
                             nlohmann::json::array(
                                 {{{"index", 0},
                                   {"delta", {{"content", stream_buf.substr(0, cut)}}}}})}};
                        const std::string frame =
                            "data: " +
                            ev.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                            "\n\n";
                        sendAll(cli, frame.data(), frame.size());
                        stream_buf.erase(0, cut);
                    };
                    runtime.generateChat(
                        msgs, max_tokens, sp,
                        [&](const std::string &piece) {
                            stream_buf += piece;
                            flush_stream(false);
                        },
                        full_out, &stats);
                    flush_stream(true);

                    nlohmann::json final_ev = {
                        {"choices",
                         nlohmann::json::array(
                             {{{"index", 0},
                               {"delta", nlohmann::json::object()},
                               {"finish_reason", stats.truncated ? "length" : "stop"}}})},
                        {"usage",
                         {{"prompt_tokens", stats.prompt_tokens},
                          {"completion_tokens", stats.completion_tokens},
                          {"total_tokens",
                           stats.prompt_tokens + stats.completion_tokens},
                          {"prompt_tokens_details", {{"cached_tokens", stats.cached_prefix_tokens}}}}}};
                    const std::string end_frames =
                        "data: " +
                        final_ev.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                        "\n\ndata: [DONE]\n\n";
                    sendAll(cli, end_frames.data(), end_frames.size());
                } else {
                    std::string full_out;
                    StandaloneTranslatorRuntime::GenerateStats stats;
                    runtime.generateChat(msgs, max_tokens, sp, {}, full_out, &stats);
                    nlohmann::json resp = {
                        {"choices",
                         nlohmann::json::array(
                             {{{"index", 0},
                               {"message",
                                {{"role", "assistant"}, {"content", full_out}}},
                               {"finish_reason", stats.truncated ? "length" : "stop"}}})},
                        {"usage",
                         {{"prompt_tokens", stats.prompt_tokens},
                          {"completion_tokens", stats.completion_tokens},
                          {"total_tokens",
                           stats.prompt_tokens + stats.completion_tokens},
                          {"prompt_tokens_details", {{"cached_tokens", stats.cached_prefix_tokens}}}}}};
                    sendHttpJson(
                        cli, 200,
                        resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
                }
            } catch (const std::exception &e) {
                nlohmann::json err = {{"error", {{"message", e.what()}}}};
                sendHttpJson(cli, 400, err.dump());
            }
            return;
        }

        sendHttpJson(cli, 404, R"({"error":"not found"})");
    };

    for (;;) {
        const pal::SocketFd cli = pal::netAccept(srv);
        if (cli == pal::kInvalidSocket) {
            continue;
        }
        if (active_handlers.load(std::memory_order_relaxed) >= max_handlers) {
            sendHttpJson(cli, 503, R"({"error":"server busy"})");
            pal::netClose(cli);
            continue;
        }
        active_handlers.fetch_add(1, std::memory_order_relaxed);
        std::thread(handle_client, cli).detach();
    }

    pal::netClose(srv);
    return 0;
}

} // namespace shadowbar::hy_engine
