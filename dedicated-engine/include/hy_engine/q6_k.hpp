#pragma once

#include "hy_engine/q2_0c.hpp"

#include <cstddef>
#include <cstdint>

namespace shadowbar::hy_engine {

class WorkerPool;

inline constexpr size_t kQ6_KBlockSize = 256;
inline constexpr uint32_t kGgmlTypeQ6_K = 14;

#pragma pack(push, 1)
/// Binary layout of GGML `block_q6_K` (256 weights in 210 bytes = 6.5625 bpw).
struct BlockQ6_K {
    uint8_t ql[kQ6_KBlockSize / 2];      // lower 4 bits
    uint8_t qh[kQ6_KBlockSize / 4];      // upper 2 bits
    int8_t scales[kQ6_KBlockSize / 16];  // 16 int8 sub-block scales
    uint16_t d_f16;                      // fp16 super-block scale
};
#pragma pack(pop)

static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

/// Dequantizes a single `Q6_K` row (`n_cols` must be a multiple of 256) into `dst`.
void dequantizeRowQ6_K(const BlockQ6_K *src, float *dst, size_t n_cols);

/// FP32 reference GEMV for `Q6_K` weight matrix (`n_rows x n_cols`) against float `x`.
void gemvQ6_KFp32Ref(const BlockQ6_K *weights,
                     const float *x,
                     float *y,
                     size_t n_rows,
                     size_t n_cols);

/// Parallelized fast GEMV for `Q6_K` (`n_rows x n_cols`) against Q256-quantized activations.
void gemvQ6_KQ256(const BlockQ6_K *weights,
                  const QuantizedActivation &act,
                  float *y,
                  size_t n_rows,
                  WorkerPool *pool = nullptr);

/// Load-time repacked `Q6_K` matrix with 64-byte cacheline-aligned per-block payload:
/// per block (`192` bytes = 3 cachelines): `ql[128]` followed by `qh_packed[64]`,
/// plus pre-converted `float d` and `int8_t scales[16]`.
struct RepackedQ6_KMatrix {
    size_t n_rows = 0;
    size_t n_cols = 0;
    size_t blocks_per_row = 0;
    AlignedBuffer<uint8_t> packed_qs;   // n_rows * blocks_per_row * 192 (64B aligned)
    AlignedBuffer<float> block_scales;  // n_rows * blocks_per_row
    AlignedBuffer<int8_t> sub_scales;   // n_rows * blocks_per_row * 16

    bool repackFromBlocks(const BlockQ6_K *src,
                          size_t rows,
                          size_t cols,
                          WorkerPool *pool = nullptr);
};

/// 4-row unrolled AVX-512VNNI GEMV over 64-byte aligned `RepackedQ6_KMatrix`.
void gemvRepackedQ6_KQ256(const RepackedQ6_KMatrix &w,
                          const QuantizedActivation &act,
                          float *y,
                          WorkerPool *pool = nullptr);

/// Batched GEMM over `n_tokens` quantized activations (`acts[0..n_tokens)`), reading
/// and unpacking each `RepackedQ6_KMatrix` row once and writing `out[t * out_stride + r]`.
void gemmRepackedQ6_KQ256(const RepackedQ6_KMatrix &w,
                          const QuantizedActivation *acts,
                          size_t n_tokens,
                          float *out,
                          size_t out_stride,
                          WorkerPool *pool = nullptr);

} // namespace shadowbar::hy_engine
