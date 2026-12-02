#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace shadowbar::hy_engine {

class WorkerPool;

/// Number of quantized weights stored in one GGML `Q2_0C` block.
inline constexpr size_t kQ2_0CBlockSize = 512;

/// Activation quantization group size aligned to 1 AVX-512 ZMM weight tile (256 weights).
inline constexpr size_t kActQuantGroupSize = 256;

/// GGML tensor type ID observed in `Hy-MT2-1.8B-2Bit.gguf` for `Q2_0C`.
inline constexpr uint32_t kGgmlTypeQ2_0C = 40;

#pragma pack(push, 1)
/// Binary layout of a GGML `Q2_0C` block: 2-byte IEEE-754 fp16 scale + 128 bytes of 2-bit codes.
/// Each 2-bit code `q` in `[0, 3]` encodes weight `(2 * q - 3) * d` (`{-3, -1, +1, +3} * d`).
struct BlockQ2_0C {
    uint16_t d_f16;
    uint8_t qs[kQ2_0CBlockSize / 4];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ2_0C) == 130, "BlockQ2_0C must match 130-byte packed layout");

/// Converts an IEEE-754 binary16 bit pattern to IEEE-754 binary32 float.
float fp16ToFp32(uint16_t bits);

/// Returns true when every `Q2_0C` block within a tensor row shares identical fp16 scale bits.
bool verifyRowPerChannelScale(const BlockQ2_0C *row_blocks, size_t blocks_per_row);

/// Scalar reference dequantizer matching `dequantize_row_q2_0c` bit-for-bit.
/// Requires `n_cols % kQ2_0CBlockSize == 0`.
void dequantizeRowQ2_0C(const BlockQ2_0C *src, float *dst, size_t n_cols);

/// FP32 scalar reference GEMV directly over raw `BlockQ2_0C` matrix (`n_rows x n_cols`).
void gemvQ2_0CFp32Ref(const BlockQ2_0C *weights,
                      const float *x,
                      float *y,
                      size_t n_rows,
                      size_t n_cols);

/// 64-byte aligned buffer wrapper for SIMD-friendly weight and activation storage.
template <typename T>
struct AlignedBuffer {
    struct Deleter {
        void operator()(T *p) const noexcept;
    };
    std::unique_ptr<T[], Deleter> ptr;
    size_t count = 0;

    void allocate(size_t n);
    T *data() { return ptr.get(); }
    const T *data() const { return ptr.get(); }
};

/// Int8 per-256-group quantized activation with hoisted `-3 * sum(x)` offset term.
struct QuantizedActivation {
    AlignedBuffer<int8_t> q;
    AlignedBuffer<float> group_scales;
    AlignedBuffer<float> group_neg3;
    float neg3_weighted_sum = 0.0f;
    size_t n_cols = 0;
};

/// Quantizes `x[0..n_cols)` into 256-element symmetric int8 groups + bias term.
void quantizeActivationQ256(const float *x, size_t n_cols, QuantizedActivation &out);

/// Fused RMSNorm (`weight * x / rms`) + Q256 quantization in a single pass.
void rmsNormAndQuantizeQ256(const float *x,
                             const float *norm_weight,
                             size_t n_cols,
                             float eps,
                             QuantizedActivation &out);

/// Load-time repacked `Q2_0C` weight matrix with hoisted per-channel fp32 scales
/// and 64-byte de-interleaved AVX-512VNNI-ready tiles (256 weights = 64 bytes/tile).
struct RepackedQ2_0CMatrix {
    size_t n_rows = 0;
    size_t n_cols = 0;
    AlignedBuffer<uint8_t> packed_qs;
    AlignedBuffer<float> row_scales;

    /// Repacks raw GGUF `BlockQ2_0C` weights (`n_rows * (n_cols / 512)` blocks).
    /// Returns false if dimensions are invalid or any row violates per-channel constant `d`.
    bool repackFromBlocks(const BlockQ2_0C *src, size_t rows, size_t cols);

    size_t rowBytes() const { return n_cols / 4; }
};

/// Reference scalar GEMV operating on `RepackedQ2_0CMatrix` and `QuantizedActivation`.
void gemvQ2_0CRepackedScalar(const RepackedQ2_0CMatrix &w,
                             const QuantizedActivation &act,
                             float *out);

/// Runtime-dispatched (AVX-512VNNI 4-row unrolled on Zen 5, else scalar) repacked GEMV.
void gemvQ2_0CRepacked(const RepackedQ2_0CMatrix &w,
                       const QuantizedActivation &act,
                       float *out,
                       WorkerPool *pool = nullptr);

/// Batched GEMM over `n_tokens` quantized activation vectors (`acts[0..n_tokens)`),
/// reading each repacked weight row once and writing `out[t * out_stride + r]`.
void gemmQ2_0CRepacked(const RepackedQ2_0CMatrix &w,
                       const QuantizedActivation *acts,
                       size_t n_tokens,
                       float *out,
                       size_t out_stride,
                       WorkerPool *pool = nullptr);

/// Batched GEMM over `n_tokens` quantized activation vectors (`acts[0..n_tokens)`),
/// reading each repacked weight row once and accumulating `out[t * out_stride + r] += ...`.
void gemmQ2_0CRepackedAccum(const RepackedQ2_0CMatrix &w,
                            const QuantizedActivation *acts,
                            size_t n_tokens,
                            float *out,
                            size_t out_stride,
                            WorkerPool *pool = nullptr);

/// Fused batched QKV projections sharing one panel pack and one WorkerPool barrier.
void fusedBatchQkvQ2_0C(const RepackedQ2_0CMatrix &wq,
                        const RepackedQ2_0CMatrix &wk,
                        const RepackedQ2_0CMatrix &wv,
                        const QuantizedActivation *acts,
                        size_t n_tokens,
                        float *q_out,
                        size_t q_stride,
                        float *k_out,
                        size_t k_stride,
                        float *v_out,
                        size_t v_stride,
                        WorkerPool *pool = nullptr);

/// Fused batched Gate/Up projections + SwiGLU activation (`silu(gate) * up`) into `up_out`,
/// sharing one panel pack, one WorkerPool barrier, and L1-resident gate scratch.
void fusedBatchSwigluMlpQ2_0C(const RepackedQ2_0CMatrix &w_gate,
                              const RepackedQ2_0CMatrix &w_up,
                              const QuantizedActivation *acts,
                              size_t n_tokens,
                              float *up_out,
                              size_t up_stride,
                              WorkerPool *pool = nullptr);

/// Row-range and optional K-tile-range variant of `gemmQ2_0CRepacked` computing
/// `[row_begin, row_begin + row_count)` across 256-element K-tiles `[col_tile_begin, col_tile_end)`
/// into `out[t * out_stride + row]` for heterogeneous CPU+NPU execution.
void gemmQ2_0CRepackedRange(const RepackedQ2_0CMatrix &w,
                            size_t row_begin,
                            size_t row_count,
                            const QuantizedActivation *acts,
                            size_t n_tokens,
                            float *out,
                            size_t out_stride,
                            WorkerPool *pool = nullptr,
                            size_t col_tile_begin = 0,
                            size_t col_tile_end = 0);

/// Fused RMSNorm + QKV projections sharing a single quantized activation buffer.
void fusedRmsNormQkvQ2_0C(const float *hidden_in,
                          const float *attn_norm_weight,
                          float rms_eps,
                          const RepackedQ2_0CMatrix &wq,
                          const RepackedQ2_0CMatrix &wk,
                          const RepackedQ2_0CMatrix &wv,
                          QuantizedActivation &scratch_act,
                          float *q_out,
                          float *k_out,
                          float *v_out,
                          WorkerPool *pool = nullptr);

/// Fused RMSNorm + Gate/Up projections + `silu(gate) * up` SwiGLU activation.
void fusedRmsNormSwigluMlpQ2_0C(const float *hidden_in,
                               const float *ffn_norm_weight,
                               float rms_eps,
                               const RepackedQ2_0CMatrix &w_gate,
                               const RepackedQ2_0CMatrix &w_up,
                               QuantizedActivation &scratch_act,
                               float *gate_scratch,
                               float *up_out,
                               WorkerPool *pool = nullptr);

} // namespace shadowbar::hy_engine
