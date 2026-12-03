#pragma once

#include "hy_engine/gguf_loader.hpp"
#include "hy_engine/npu_q2_gemm.hpp"
#include "hy_engine/pal.hpp"
#include "hy_engine/q2_0c.hpp"
#include "hy_engine/q6_k.hpp"
#include "hy_engine/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shadowbar::hy_engine {

/// Per-layer weights for `hunyuan-dense` (`Hy-MT2-1.8B-2Bit`).
struct HunyuanLayerWeights {
    const float *attn_norm = nullptr;
    const float *ffn_norm = nullptr;
    const float *attn_q_norm = nullptr;
    const float *attn_k_norm = nullptr;

    RepackedQ2_0CMatrix wq;
    RepackedQ2_0CMatrix wk;
    RepackedQ2_0CMatrix wv;
    RepackedQ2_0CMatrix wo;
    RepackedQ2_0CMatrix w_gate;
    RepackedQ2_0CMatrix w_up;
    RepackedQ2_0CMatrix w_down;

    std::vector<NpuQ2GemmEngine::WeightSlice> npu_mlp_slices; // [w_gate(3), w_up(3)]
    std::vector<const NpuQ2GemmEngine::WeightSlice *> npu_mlp_ptrs;
    std::vector<NpuQ2GemmEngine::WeightSlice> npu_down_slices; // K-chunks of 2048x2048 for w_down
    std::vector<const NpuQ2GemmEngine::WeightSlice *> npu_down_ptrs;
    std::optional<NpuQ2GemmEngine::WeightSlice> npu_wq;
    std::optional<NpuQ2GemmEngine::WeightSlice> npu_wo;
};

/// Contiguous FP32 KV cache across all transformer layers for a single sequence slot.
struct HunyuanKVCache {
    size_t n_layers = 0;
    size_t kv_dim = 0;
    size_t max_seq = 0;
    size_t cur_len = 0;

    std::vector<float> k_buf;
    std::vector<float> v_buf;

    void allocate(size_t layers, size_t kv_hidden_dim, size_t max_ctx_len);
    void clear() { cur_len = 0; }

    float *kPtr(size_t layer, size_t pos) {
        return k_buf.data() + (layer * max_seq + pos) * kv_dim;
    }
    const float *kPtr(size_t layer, size_t pos) const {
        return k_buf.data() + (layer * max_seq + pos) * kv_dim;
    }
    float *vPtr(size_t layer, size_t pos) {
        return v_buf.data() + (layer * max_seq + pos) * kv_dim;
    }
    const float *vPtr(size_t layer, size_t pos) const {
        return v_buf.data() + (layer * max_seq + pos) * kv_dim;
    }
};

/// One token entry inside a continuous-batching mixed prefill/decode step.
struct BatchTokenInput {
    int32_t token_id = 0;
    size_t slot_idx = 0;
    size_t pos = 0;
    bool need_logits = false;
};

/// Reusable scratch workspace for `HunyuanDenseModel::stepBatch` across continuous iterations.
struct BatchWorkspace {
    std::vector<float> h_batch;
    std::vector<float> q_batch;
    std::vector<float> k_batch;
    std::vector<float> v_batch;
    std::vector<float> attn_batch;
    std::vector<float> proj_batch;
    std::vector<float> gate_batch;
    std::vector<float> up_batch;
    std::vector<QuantizedActivation> acts_embd;
    std::vector<QuantizedActivation> acts_ff;
    std::vector<QuantizedActivation> acts_logits;
    std::vector<float> batch_cos;
    std::vector<float> batch_sin;
    std::vector<float> logits_batch; // [num_logit_tokens * vocab_size]
};

/// Per-operator phase breakdown accumulated across decode/prefill steps.
struct ForwardProfile {
    double embd_ms = 0.0;
    double qkv_ms = 0.0;
    double rope_norm_ms = 0.0;
    double attn_ms = 0.0;
    double wo_ms = 0.0;
    double mlp_ms = 0.0;
    double lm_head_ms = 0.0;
};

/// Dedicated `hunyuan-dense` 2-bit runtime with zero-copy mmap for `Q6_K`/`F32`
/// and load-time repacked `Q2_0C` projection weights.
class HunyuanDenseModel {
public:
    HunyuanDenseModel() = default;
    ~HunyuanDenseModel();

    /// Releases repacked weights / mmap / scratch so the object can be reloaded later.
    void unload();

    HunyuanDenseModel(const HunyuanDenseModel &) = delete;
    HunyuanDenseModel &operator=(const HunyuanDenseModel &) = delete;

    /// Loads `Hy-MT2-1.8B-2Bit.gguf` and repacks all 224 `Q2_0C` matrices in parallel.
    bool loadFromGguf(const std::string &path,
                      size_t num_threads = 10,
                      std::string *error = nullptr);

    /// Loads `Hy-MT2-1.8B-2Bit.gguf` directly from an open POSIX/Android SAF file descriptor.
    bool loadFromFd(int fd,
                    size_t num_threads = 0,
                    std::string *error = nullptr);

    /// Enables 32-core XDNA2 NPU heterogeneous offload during `prefillTokens`
    /// using a single unified `2048x2048` NPU kernel (zero PDI context switches).
    bool enableNpuPrefill(const std::string &pdi_path,
                          const std::string &insts_path,
                          size_t batch_tokens = 64,
                          size_t npu_mlp_slices = 3,
                          const std::string &dev_path = "/dev/accel/accel0",
                          std::string *error = nullptr,
                          size_t npu_down_chunks = 1,
                          bool enable_attn_proj = false);

    bool isNpuPrefillEnabled() const;
    const NpuQ2GemmEngine *npuEngine() const { return npu_engine_.get(); }

    const HyMt2ModelConfig &config() const { return summary_.config; }
    size_t vocabSize() const { return vocab_size_; }

    /// Allocates a KV cache sized for `max_ctx_len` tokens.
    HunyuanKVCache createKvCache(size_t max_ctx_len = 2048) const;

    /// Evaluates one token at `pos`, writing KV cache and optionally computing logits.
    bool forwardToken(int32_t token_id,
                      size_t pos,
                      HunyuanKVCache &kv,
                      std::vector<float> *logits_out,
                      int32_t *argmax_token = nullptr,
                      ForwardProfile *prof = nullptr);

    /// Evaluates a prompt sequence starting at `start_pos`, computing logits only on the final token.
    bool prefillTokens(const std::vector<int32_t> &tokens,
                       size_t start_pos,
                       HunyuanKVCache &kv,
                       std::vector<float> *last_logits_out,
                       int32_t *argmax_token = nullptr,
                       ForwardProfile *prof = nullptr);

    /// Continuous-batching step over mixed prefill + decode tokens belonging to multiple slots.
    /// Produces row-major logits in `ws.logits_batch` for tokens with `need_logits == true`
    /// in order of appearance.
    bool stepBatch(const BatchTokenInput *items,
                   size_t n_tok,
                   HunyuanKVCache *const *slot_kvs,
                   size_t num_slots,
                   BatchWorkspace &ws,
                   ForwardProfile *prof = nullptr);

    /// Exposed building blocks for unit testing (`NeoX` RoPE & per-head RMSNorm).
    static void applyRopeNeoxInPlace(float *vec,
                                     size_t n_heads,
                                     size_t head_dim,
                                     size_t pos,
                                     float freq_base);
    static void rmsNormHeadsInPlace(float *vec,
                                    size_t n_heads,
                                    size_t head_dim,
                                    const float *weight,
                                    float eps);

private:
    void releaseMmap();
    bool loadFromMappedFile(size_t num_threads, std::string *error);

    GgufFileSummary summary_;
    pal::MappedFile mapped_file_;

    const BlockQ6_K *tok_embd_ = nullptr;
    RepackedQ6_KMatrix lm_head_;
    const float *output_norm_ = nullptr;
    size_t vocab_size_ = 0;
    std::vector<HunyuanLayerWeights> layers_;
    std::unique_ptr<WorkerPool> pool_;
    std::unique_ptr<NpuQ2GemmEngine> npu_engine_;
    size_t npu_mlp_slice_count_ = 3;
    size_t npu_down_chunk_count_ = 1;
    bool npu_enable_attn_proj_ = false;
    std::vector<float> rope_inv_freq_;

    // Single-slot reusable scratch buffers (eliminates per-token allocations).
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    std::vector<float> hidden_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> proj_out_;
    std::vector<float> gate_buf_;
    std::vector<float> ff_buf_;
    QuantizedActivation act_embd_;
    QuantizedActivation act_ff_;
};

} // namespace shadowbar::hy_engine
