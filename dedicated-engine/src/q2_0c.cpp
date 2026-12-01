#include "hy_engine/q2_0c.hpp"

#include "hy_engine/cpu_caps.hpp"
#include "hy_engine/thread_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace shadowbar::hy_engine {

template <typename T>
void AlignedBuffer<T>::Deleter::operator()(T *p) const noexcept {
    std::free(p);
}

template <typename T>
void AlignedBuffer<T>::allocate(size_t n) {
    if (n == 0) {
        ptr.reset();
        count = 0;
        return;
    }
    const size_t raw_bytes = n * sizeof(T);
    const size_t aligned_bytes = ((raw_bytes + 63) / 64) * 64;
    void *mem = std::aligned_alloc(64, aligned_bytes);
    if (!mem) {
        throw std::bad_alloc();
    }
    std::memset(mem, 0, aligned_bytes);
    ptr.reset(static_cast<T *>(mem));
    count = n;
}

template struct AlignedBuffer<uint8_t>;
template struct AlignedBuffer<int8_t>;
template struct AlignedBuffer<float>;

float fp16ToFp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

bool verifyRowPerChannelScale(const BlockQ2_0C *row_blocks, size_t blocks_per_row) {
    if (!row_blocks || blocks_per_row == 0) {
        return false;
    }
    const uint16_t d0 = row_blocks[0].d_f16;
    for (size_t i = 1; i < blocks_per_row; ++i) {
        if (row_blocks[i].d_f16 != d0) {
            return false;
        }
    }
    return true;
}

void dequantizeRowQ2_0C(const BlockQ2_0C *src, float *dst, size_t n_cols) {
    assert(n_cols % kQ2_0CBlockSize == 0);
    const size_t nb = n_cols / kQ2_0CBlockSize;
    for (size_t b = 0; b < nb; ++b) {
        const float d = fp16ToFp32(src[b].d_f16);
        float *out = dst + b * kQ2_0CBlockSize;
        for (size_t j = 0; j < kQ2_0CBlockSize; j += 4) {
            const uint8_t byte = src[b].qs[j / 4];
            out[j + 0] = static_cast<float>(static_cast<int>((byte >> 0) & 3) * 2 - 3) * d;
            out[j + 1] = static_cast<float>(static_cast<int>((byte >> 2) & 3) * 2 - 3) * d;
            out[j + 2] = static_cast<float>(static_cast<int>((byte >> 4) & 3) * 2 - 3) * d;
            out[j + 3] = static_cast<float>(static_cast<int>((byte >> 6) & 3) * 2 - 3) * d;
        }
    }
}

void gemvQ2_0CFp32Ref(const BlockQ2_0C *weights,
                      const float *x,
                      float *y,
                      size_t n_rows,
                      size_t n_cols) {
    assert(n_cols % kQ2_0CBlockSize == 0);
    const size_t blocks_per_row = n_cols / kQ2_0CBlockSize;
    for (size_t r = 0; r < n_rows; ++r) {
        const BlockQ2_0C *row = weights + r * blocks_per_row;
        float acc = 0.0f;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float d = fp16ToFp32(row[b].d_f16);
            const float *xb = x + b * kQ2_0CBlockSize;
            float bsum = 0.0f;
            for (size_t j = 0; j < kQ2_0CBlockSize; j += 4) {
                const uint8_t byte = row[b].qs[j / 4];
                bsum += static_cast<float>(static_cast<int>((byte >> 0) & 3) * 2 - 3) * xb[j + 0];
                bsum += static_cast<float>(static_cast<int>((byte >> 2) & 3) * 2 - 3) * xb[j + 1];
                bsum += static_cast<float>(static_cast<int>((byte >> 4) & 3) * 2 - 3) * xb[j + 2];
                bsum += static_cast<float>(static_cast<int>((byte >> 6) & 3) * 2 - 3) * xb[j + 3];
            }
            acc += bsum * d;
        }
        y[r] = acc;
    }
}

void quantizeActivationQ256(const float *x, size_t n_cols, QuantizedActivation &out) {
    assert(n_cols % kActQuantGroupSize == 0);
    const size_t n_groups = n_cols / kActQuantGroupSize;
    if (out.n_cols != n_cols) {
        out.q.allocate(n_cols);
        out.group_scales.allocate(n_groups);
        out.group_neg3.allocate(n_groups);
        out.n_cols = n_cols;
    }

    float total_weighted_sum = 0.0f;
    for (size_t g = 0; g < n_groups; ++g) {
        const float *xg = x + g * kActQuantGroupSize;
        int8_t *qg = out.q.data() + g * kActQuantGroupSize;
        float amax = 0.0f;
        for (size_t k = 0; k < kActQuantGroupSize; ++k) {
            amax = std::max(amax, std::fabs(xg[k]));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out.group_scales.data()[g] = d;

        int32_t gsum = 0;
        for (size_t k = 0; k < kActQuantGroupSize; ++k) {
            const long v = std::lround(xg[k] * inv_d);
            const int8_t qi = static_cast<int8_t>(std::clamp<long>(v, -127, 127));
            qg[k] = qi;
            gsum += qi;
        }
        const float gs = d * static_cast<float>(gsum);
        out.group_neg3.data()[g] = -3.0f * gs;
        total_weighted_sum += gs;
    }
    out.neg3_weighted_sum = -3.0f * total_weighted_sum;
}

void rmsNormAndQuantizeQ256(const float *x,
                             const float *norm_weight,
                             size_t n_cols,
                             float eps,
                             QuantizedActivation &out) {
    assert(n_cols % kActQuantGroupSize == 0);
    const size_t n_groups = n_cols / kActQuantGroupSize;
    if (out.n_cols != n_cols) {
        out.q.allocate(n_cols);
        out.group_scales.allocate(n_groups);
        out.group_neg3.allocate(n_groups);
        out.n_cols = n_cols;
    }

    double sq_sum = 0.0;
    for (size_t k = 0; k < n_cols; ++k) {
        const double v = static_cast<double>(x[k]);
        sq_sum += v * v;
    }
    const float inv_rms =
        1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(n_cols)) + eps);

    float total_weighted_sum = 0.0f;
    for (size_t g = 0; g < n_groups; ++g) {
        const size_t base = g * kActQuantGroupSize;
        int8_t *qg = out.q.data() + base;
        float amax = 0.0f;
        float tmp[kActQuantGroupSize];
        for (size_t k = 0; k < kActQuantGroupSize; ++k) {
            const float val = x[base + k] * inv_rms * norm_weight[base + k];
            tmp[k] = val;
            amax = std::max(amax, std::fabs(val));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out.group_scales.data()[g] = d;

        int32_t gsum = 0;
        for (size_t k = 0; k < kActQuantGroupSize; ++k) {
            const long v = std::lround(tmp[k] * inv_d);
            const int8_t qi = static_cast<int8_t>(std::clamp<long>(v, -127, 127));
            qg[k] = qi;
            gsum += qi;
        }
        const float gs = d * static_cast<float>(gsum);
        out.group_neg3.data()[g] = -3.0f * gs;
        total_weighted_sum += gs;
    }
    out.neg3_weighted_sum = -3.0f * total_weighted_sum;
}

bool RepackedQ2_0CMatrix::repackFromBlocks(const BlockQ2_0C *src, size_t rows, size_t cols) {
    if (!src || rows == 0 || cols == 0 || (cols % kQ2_0CBlockSize) != 0) {
        return false;
    }
    const size_t blocks_per_row = cols / kQ2_0CBlockSize;
    n_rows = rows;
    n_cols = cols;
    packed_qs.allocate(rows * (cols / 4));
    row_scales.allocate(rows);

    const size_t tiles_per_row = cols / 256; // 1 tile = 64 bytes = 256 weights
    for (size_t r = 0; r < rows; ++r) {
        const BlockQ2_0C *row_src = src + r * blocks_per_row;
        if (!verifyRowPerChannelScale(row_src, blocks_per_row)) {
            return false;
        }
        row_scales.data()[r] = fp16ToFp32(row_src[0].d_f16);

        uint8_t *row_dst = packed_qs.data() + r * rowBytes();
        for (size_t t = 0; t < tiles_per_row; ++t) {
            const size_t blk = t / 2;
            const size_t blk_half_byte_off = (t & 1u) * 64; // 256 weights = 64 raw bytes
            const uint8_t *raw = row_src[blk].qs + blk_half_byte_off;
            uint8_t *tile_dst = row_dst + t * 64;

            // De-interleave 64 raw bytes (256 weights) so byte j stores:
            //   bits 1:0 = w[0 + j], bits 3:2 = w[64 + j],
            //   bits 5:4 = w[128 + j], bits 7:6 = w[192 + j].
            auto extract_q = [&](size_t idx) -> uint8_t {
                return (raw[idx / 4] >> ((idx & 3u) * 2)) & 0x03u;
            };
            for (size_t j = 0; j < 64; ++j) {
                const uint8_t q0 = extract_q(j);
                const uint8_t q1 = extract_q(64 + j);
                const uint8_t q2 = extract_q(128 + j);
                const uint8_t q3 = extract_q(192 + j);
                tile_dst[j] = static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
            }
        }
    }
    return true;
}

void gemvQ2_0CRepackedScalar(const RepackedQ2_0CMatrix &w,
                             const QuantizedActivation &act,
                             float *out) {
    assert(w.n_cols == act.n_cols);
    const size_t n_tiles = w.n_cols / 256;
    const size_t r_bytes = w.rowBytes();
    const float bias_x = act.neg3_weighted_sum;

    for (size_t r = 0; r < w.n_rows; ++r) {
        const uint8_t *row_w = w.packed_qs.data() + r * r_bytes;
        float pos2_sum = 0.0f;
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint8_t *tile = row_w + t * 64;
            const int8_t *xt = act.q.data() + t * 256;
            int32_t tile_dot = 0;
            for (size_t j = 0; j < 64; ++j) {
                const uint8_t p = tile[j];
                tile_dot += static_cast<int32_t>((p >> 0) & 3) * xt[j];
                tile_dot += static_cast<int32_t>((p >> 2) & 3) * xt[64 + j];
                tile_dot += static_cast<int32_t>((p >> 4) & 3) * xt[128 + j];
                tile_dot += static_cast<int32_t>((p >> 6) & 3) * xt[192 + j];
            }
            pos2_sum += static_cast<float>(tile_dot) * act.group_scales.data()[t];
        }
        out[r] = w.row_scales.data()[r] * (2.0f * pos2_sum + bias_x);
    }
}

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline __m512i dpbusdQ2Vnni(__m512i acc, __m512i u, __m512i x) {
    return _mm512_dpbusd_epi32(acc, u, x);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m512i dpbusdQ2Bw(__m512i acc, __m512i u, __m512i x) {
    // Q2_0C weights are 0..3 and activations [-127, 127], so pairwise products fit in int16_t (<= 762).
    const __m512i prod16 = _mm512_maddubs_epi16(u, x);
    const __m512i sum32 = _mm512_madd_epi16(prod16, _mm512_set1_epi16(1));
    return _mm512_add_epi32(acc, sum32);
}

#define SHADOWBAR_DEFINE_Q2_GEMV_AVX512(SUFFIX, TARGET_STR, DPBUSD_FN)                         \
__attribute__((always_inline, target(TARGET_STR)))                                             \
inline int32_t tileDot##SUFFIX(const uint8_t *tile_ptr,                                        \
                               const __m512i &x0,                                              \
                               const __m512i &x1,                                              \
                               const __m512i &x2,                                              \
                               const __m512i &x3,                                              \
                               const __m512i &mask_03) {                                       \
    const __m512i raw = _mm512_load_si512(tile_ptr);                                           \
    const __m512i q0 = _mm512_and_si512(raw, mask_03);                                         \
    const __m512i q1 = _mm512_and_si512(_mm512_srli_epi16(raw, 2), mask_03);                   \
    const __m512i q2 = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_03);                   \
    const __m512i q3 = _mm512_and_si512(_mm512_srli_epi16(raw, 6), mask_03);                   \
    __m512i acc = _mm512_setzero_si512();                                                      \
    acc = DPBUSD_FN(acc, q0, x0);                                                              \
    acc = DPBUSD_FN(acc, q1, x1);                                                              \
    acc = DPBUSD_FN(acc, q2, x2);                                                              \
    acc = DPBUSD_FN(acc, q3, x3);                                                              \
    return _mm512_reduce_add_epi32(acc);                                                       \
}                                                                                              \
                                                                                               \
__attribute__((target(TARGET_STR)))                                                            \
void gemvRange##SUFFIX(const RepackedQ2_0CMatrix &w,                                           \
                       const QuantizedActivation &act,                                         \
                       float *out,                                                             \
                       size_t row_begin,                                                       \
                       size_t row_end) {                                                       \
    const size_t n_tiles = w.n_cols / 256;                                                     \
    const size_t r_bytes = w.rowBytes();                                                       \
    const float bias_x = act.neg3_weighted_sum;                                                \
    const __m512i mask_03 = _mm512_set1_epi8(0x03);                                            \
                                                                                               \
    size_t r = row_begin;                                                                      \
    for (; r + 4 <= row_end; r += 4) {                                                         \
        const uint8_t *w0 = w.packed_qs.data() + (r + 0) * r_bytes;                            \
        const uint8_t *w1 = w.packed_qs.data() + (r + 1) * r_bytes;                            \
        const uint8_t *w2 = w.packed_qs.data() + (r + 2) * r_bytes;                            \
        const uint8_t *w3 = w.packed_qs.data() + (r + 3) * r_bytes;                            \
                                                                                               \
        float pos0 = 0.0f;                                                                     \
        float pos1 = 0.0f;                                                                     \
        float pos2 = 0.0f;                                                                     \
        float pos3 = 0.0f;                                                                     \
                                                                                               \
        for (size_t t = 0; t < n_tiles; ++t) {                                                 \
            if (r + 8 < row_end) {                                                             \
                _mm_prefetch(reinterpret_cast<const char *>(                                   \
                                 w.packed_qs.data() + (r + 8) * r_bytes + t * 64),             \
                             _MM_HINT_T0);                                                     \
            }                                                                                  \
            const int8_t *xt = act.q.data() + t * 256;                                         \
            const __m512i x0 = _mm512_load_si512(xt + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xt + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xt + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xt + 192);                                    \
                                                                                               \
            const float dx = act.group_scales.data()[t];                                       \
            pos0 += static_cast<float>(tileDot##SUFFIX(w0 + t * 64, x0, x1, x2, x3, mask_03)) * dx; \
            pos1 += static_cast<float>(tileDot##SUFFIX(w1 + t * 64, x0, x1, x2, x3, mask_03)) * dx; \
            pos2 += static_cast<float>(tileDot##SUFFIX(w2 + t * 64, x0, x1, x2, x3, mask_03)) * dx; \
            pos3 += static_cast<float>(tileDot##SUFFIX(w3 + t * 64, x0, x1, x2, x3, mask_03)) * dx; \
        }                                                                                      \
                                                                                               \
        out[r + 0] = w.row_scales.data()[r + 0] * (2.0f * pos0 + bias_x);                      \
        out[r + 1] = w.row_scales.data()[r + 1] * (2.0f * pos1 + bias_x);                      \
        out[r + 2] = w.row_scales.data()[r + 2] * (2.0f * pos2 + bias_x);                      \
        out[r + 3] = w.row_scales.data()[r + 3] * (2.0f * pos3 + bias_x);                      \
    }                                                                                          \
                                                                                               \
    for (; r < row_end; ++r) {                                                                 \
        const uint8_t *rw = w.packed_qs.data() + r * r_bytes;                                  \
        float pos = 0.0f;                                                                      \
        for (size_t t = 0; t < n_tiles; ++t) {                                                 \
            if (r + 8 < row_end) {                                                             \
                _mm_prefetch(reinterpret_cast<const char *>(                                   \
                                 w.packed_qs.data() + (r + 8) * r_bytes + t * 64),             \
                             _MM_HINT_T0);                                                     \
            }                                                                                  \
            const int8_t *xt = act.q.data() + t * 256;                                         \
            const __m512i x0 = _mm512_load_si512(xt + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xt + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xt + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xt + 192);                                    \
            pos += static_cast<float>(tileDot##SUFFIX(rw + t * 64, x0, x1, x2, x3, mask_03)) * \
                   act.group_scales.data()[t];                                                 \
        }                                                                                      \
        out[r] = w.row_scales.data()[r] * (2.0f * pos + bias_x);                               \
    }                                                                                          \
}

SHADOWBAR_DEFINE_Q2_GEMV_AVX512(Avx512Vnni, "avx512f,avx512bw,avx512vl,avx512vnni", dpbusdQ2Vnni)
SHADOWBAR_DEFINE_Q2_GEMV_AVX512(Avx512Bw, "avx512f,avx512bw,avx512vl", dpbusdQ2Bw)
#undef SHADOWBAR_DEFINE_Q2_GEMV_AVX512
#endif

void gemvRangeScalar(const RepackedQ2_0CMatrix &w,
                     const QuantizedActivation &act,
                     float *out,
                     size_t row_begin,
                     size_t row_end) {
    const size_t n_tiles = w.n_cols / 256;
    const size_t r_bytes = w.rowBytes();
    const float bias_x = act.neg3_weighted_sum;
    for (size_t r = row_begin; r < row_end; ++r) {
        const uint8_t *row_w = w.packed_qs.data() + r * r_bytes;
        float pos2_sum = 0.0f;
        for (size_t t = 0; t < n_tiles; ++t) {
            const uint8_t *tile = row_w + t * 64;
            const int8_t *xt = act.q.data() + t * 256;
            int32_t tile_dot = 0;
            for (size_t j = 0; j < 64; ++j) {
                const uint8_t p = tile[j];
                tile_dot += static_cast<int32_t>((p >> 0) & 3) * xt[j];
                tile_dot += static_cast<int32_t>((p >> 2) & 3) * xt[64 + j];
                tile_dot += static_cast<int32_t>((p >> 4) & 3) * xt[128 + j];
                tile_dot += static_cast<int32_t>((p >> 6) & 3) * xt[192 + j];
            }
            pos2_sum += static_cast<float>(tile_dot) * act.group_scales.data()[t];
        }
        out[r] = w.row_scales.data()[r] * (2.0f * pos2_sum + bias_x);
    }
}

bool hasAvx512Vnni() {
    static const bool hw = []() {
        const CpuCapabilities c = detectCpuCapabilities();
        return c.avx512f && c.avx512bw && c.avx512vl && c.avx512vnni;
    }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::Bw) return false;
    return hw;
}

bool hasAvx512Bw() {
    static const bool hw = []() {
        const CpuCapabilities c = detectCpuCapabilities();
        return c.avx512f && c.avx512bw && c.avx512vl;
    }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::Vnni) return false;
    return hw;
}

} // namespace

void gemvQ2_0CRepacked(const RepackedQ2_0CMatrix &w,
                       const QuantizedActivation &act,
                       float *out,
                       WorkerPool *pool) {
    assert(w.n_cols == act.n_cols);
    auto run_range = [&](size_t begin, size_t end) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
        if (hasAvx512Vnni()) {
            gemvRangeAvx512Vnni(w, act, out, begin, end);
            return;
        }
        if (hasAvx512Bw()) {
            gemvRangeAvx512Bw(w, act, out, begin, end);
            return;
        }
#endif
        gemvRangeScalar(w, act, out, begin, end);
    };

    if (pool) {
        pool->parallelFor(w.n_rows, run_range);
    } else {
        run_range(0, w.n_rows);
    }
}

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m128i hsum4Epi32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
    const __m256i b0 = _mm256_add_epi32(_mm512_castsi512_si256(a0),
                                        _mm512_extracti64x4_epi64(a0, 1));
    const __m256i b1 = _mm256_add_epi32(_mm512_castsi512_si256(a1),
                                        _mm512_extracti64x4_epi64(a1, 1));
    const __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(a2),
                                        _mm512_extracti64x4_epi64(a2, 1));
    const __m256i b3 = _mm256_add_epi32(_mm512_castsi512_si256(a3),
                                        _mm512_extracti64x4_epi64(a3, 1));
    const __m128i c0 = _mm_add_epi32(_mm256_castsi256_si128(b0),
                                     _mm256_extracti128_si256(b0, 1));
    const __m128i c1 = _mm_add_epi32(_mm256_castsi256_si128(b1),
                                     _mm256_extracti128_si256(b1, 1));
    const __m128i c2 = _mm_add_epi32(_mm256_castsi256_si128(b2),
                                     _mm256_extracti128_si256(b2, 1));
    const __m128i c3 = _mm_add_epi32(_mm256_castsi256_si128(b3),
                                     _mm256_extracti128_si256(b3, 1));
    const __m128i h01 = _mm_hadd_epi32(c0, c1);
    const __m128i h23 = _mm_hadd_epi32(c2, c3);
    return _mm_hadd_epi32(h01, h23);
}

float computeBiasRange(const QuantizedActivation &act,
                       size_t tile_begin,
                       size_t tile_end,
                       size_t n_tiles) {
    if (tile_begin == 0 && tile_end == n_tiles) {
        return act.neg3_weighted_sum;
    }
    float bias = 0.0f;
    const float *gn3 = act.group_neg3.data();
    for (size_t t = tile_begin; t < tile_end; ++t) {
        bias += gn3[t];
    }
    return bias;
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m512i extractQ2Quadrant(__m512i raw, int q, __m512i mask_03) {
    if (q == 0) return _mm512_and_si512(raw, mask_03);
    if (q == 1) return _mm512_and_si512(_mm512_srli_epi16(raw, 2), mask_03);
    if (q == 2) return _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_03);
    return _mm512_and_si512(_mm512_srli_epi16(raw, 6), mask_03);
}

#define SHADOWBAR_DEFINE_Q2_GEMM_AVX512(SUFFIX, TARGET_STR, DPBUSD_FN)                         \
__attribute__((always_inline, target(TARGET_STR)))                                             \
inline int32_t dotRawQ2Row##SUFFIX(__m512i raw,                                                \
                                   __m512i x0,                                                 \
                                   __m512i x1,                                                 \
                                   __m512i x2,                                                 \
                                   __m512i x3,                                                 \
                                   __m512i mask_03) {                                          \
    __m512i acc = DPBUSD_FN(_mm512_setzero_si512(), extractQ2Quadrant(raw, 0, mask_03), x0);   \
    acc = DPBUSD_FN(acc, extractQ2Quadrant(raw, 1, mask_03), x1);                              \
    acc = DPBUSD_FN(acc, extractQ2Quadrant(raw, 2, mask_03), x2);                              \
    acc = DPBUSD_FN(acc, extractQ2Quadrant(raw, 3, mask_03), x3);                              \
    return _mm512_reduce_add_epi32(acc);                                                       \
}                                                                                              \
                                                                                               \
__attribute__((target(TARGET_STR)))                                                            \
void gemmBatchPanelRange##SUFFIX(const RepackedQ2_0CMatrix &w,                                 \
                                 const int8_t *panel_q,                                        \
                                 const float *panel_scales,                                    \
                                 const float *chunk_bias,                                      \
                                 size_t tb,                                                    \
                                 size_t b_cnt,                                                 \
                                 float *out,                                                   \
                                 size_t out_stride,                                            \
                                 size_t row_begin,                                             \
                                 size_t row_end,                                               \
                                 size_t t_begin,                                               \
                                 size_t t_end) {                                               \
    constexpr size_t kMaxB = 32;                                                               \
    const size_t r_bytes = w.rowBytes();                                                       \
    const size_t t_count = t_end - t_begin;                                                    \
    const __m512i mask_03 = _mm512_set1_epi8(0x03);                                            \
                                                                                               \
    size_t r = row_begin;                                                                      \
    for (; r + 4 <= row_end; r += 4) {                                                         \
        const uint8_t *rw0 = w.packed_qs.data() + (r + 0) * r_bytes;                           \
        const uint8_t *rw1 = w.packed_qs.data() + (r + 1) * r_bytes;                           \
        const uint8_t *rw2 = w.packed_qs.data() + (r + 2) * r_bytes;                           \
        const uint8_t *rw3 = w.packed_qs.data() + (r + 3) * r_bytes;                           \
        const float dw0 = w.row_scales.data()[r + 0];                                          \
        const float dw1 = w.row_scales.data()[r + 1];                                          \
        const float dw2 = w.row_scales.data()[r + 2];                                          \
        const float dw3 = w.row_scales.data()[r + 3];                                          \
        alignas(64) float pos0[kMaxB] = {};                                                    \
        alignas(64) float pos1[kMaxB] = {};                                                    \
        alignas(64) float pos2[kMaxB] = {};                                                    \
        alignas(64) float pos3[kMaxB] = {};                                                    \
                                                                                               \
        for (size_t tr = 0; tr < t_count; ++tr) {                                              \
            const size_t t = t_begin + tr;                                                     \
            const __m512i raw0 = _mm512_load_si512(rw0 + t * 64);                              \
            const __m512i raw1 = _mm512_load_si512(rw1 + t * 64);                              \
            const __m512i raw2 = _mm512_load_si512(rw2 + t * 64);                              \
            const __m512i raw3 = _mm512_load_si512(rw3 + t * 64);                              \
            const int8_t *xt_tile = panel_q + tr * (b_cnt * 256);                              \
            const float *dx_tile = panel_scales + tr * b_cnt;                                  \
                                                                                               \
            size_t k = 0;                                                                      \
            for (; k + 4 <= b_cnt; k += 4) {                                                   \
                __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(),            \
                        a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();            \
                __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(),            \
                        a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();            \
                __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512(),            \
                        a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();            \
                __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512(),            \
                        a32 = _mm512_setzero_si512(), a33 = _mm512_setzero_si512();            \
                                                                                               \
                const int8_t *xt0 = xt_tile + (k + 0) * 256;                                   \
                const int8_t *xt1 = xt_tile + (k + 1) * 256;                                   \
                const int8_t *xt2 = xt_tile + (k + 2) * 256;                                   \
                const int8_t *xt3 = xt_tile + (k + 3) * 256;                                   \
                                                                                               \
                for (int q = 0; q < 4; ++q) {                                                  \
                    const size_t qoff = static_cast<size_t>(q) * 64;                           \
                    const __m512i x0 = _mm512_load_si512(xt0 + qoff);                          \
                    const __m512i x1 = _mm512_load_si512(xt1 + qoff);                          \
                    const __m512i x2 = _mm512_load_si512(xt2 + qoff);                          \
                    const __m512i x3 = _mm512_load_si512(xt3 + qoff);                          \
                                                                                               \
                    const __m512i w0 = extractQ2Quadrant(raw0, q, mask_03);                    \
                    a00 = DPBUSD_FN(a00, w0, x0);                                              \
                    a01 = DPBUSD_FN(a01, w0, x1);                                              \
                    a02 = DPBUSD_FN(a02, w0, x2);                                              \
                    a03 = DPBUSD_FN(a03, w0, x3);                                              \
                                                                                               \
                    const __m512i w1 = extractQ2Quadrant(raw1, q, mask_03);                    \
                    a10 = DPBUSD_FN(a10, w1, x0);                                              \
                    a11 = DPBUSD_FN(a11, w1, x1);                                              \
                    a12 = DPBUSD_FN(a12, w1, x2);                                              \
                    a13 = DPBUSD_FN(a13, w1, x3);                                              \
                                                                                               \
                    const __m512i w2 = extractQ2Quadrant(raw2, q, mask_03);                    \
                    a20 = DPBUSD_FN(a20, w2, x0);                                              \
                    a21 = DPBUSD_FN(a21, w2, x1);                                              \
                    a22 = DPBUSD_FN(a22, w2, x2);                                              \
                    a23 = DPBUSD_FN(a23, w2, x3);                                              \
                                                                                               \
                    const __m512i w3 = extractQ2Quadrant(raw3, q, mask_03);                    \
                    a30 = DPBUSD_FN(a30, w3, x0);                                              \
                    a31 = DPBUSD_FN(a31, w3, x1);                                              \
                    a32 = DPBUSD_FN(a32, w3, x2);                                              \
                    a33 = DPBUSD_FN(a33, w3, x3);                                              \
                }                                                                              \
                                                                                               \
                const __m128 dx4 = _mm_loadu_ps(dx_tile + k);                                  \
                _mm_store_ps(pos0 + k,                                                         \
                             _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(hsum4Epi32(a00, a01, a02, a03)), dx4), \
                                        _mm_load_ps(pos0 + k)));                               \
                _mm_store_ps(pos1 + k,                                                         \
                             _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(hsum4Epi32(a10, a11, a12, a13)), dx4), \
                                        _mm_load_ps(pos1 + k)));                               \
                _mm_store_ps(pos2 + k,                                                         \
                             _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(hsum4Epi32(a20, a21, a22, a23)), dx4), \
                                        _mm_load_ps(pos2 + k)));                               \
                _mm_store_ps(pos3 + k,                                                         \
                             _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(hsum4Epi32(a30, a31, a32, a33)), dx4), \
                                        _mm_load_ps(pos3 + k)));                               \
            }                                                                                  \
            for (; k < b_cnt; ++k) {                                                           \
                const int8_t *xt = xt_tile + k * 256;                                          \
                const __m512i x0 = _mm512_load_si512(xt + 0);                                  \
                const __m512i x1 = _mm512_load_si512(xt + 64);                                 \
                const __m512i x2 = _mm512_load_si512(xt + 128);                                \
                const __m512i x3 = _mm512_load_si512(xt + 192);                                \
                const float dx = dx_tile[k];                                                   \
                pos0[k] += static_cast<float>(dotRawQ2Row##SUFFIX(raw0, x0, x1, x2, x3, mask_03)) * dx; \
                pos1[k] += static_cast<float>(dotRawQ2Row##SUFFIX(raw1, x0, x1, x2, x3, mask_03)) * dx; \
                pos2[k] += static_cast<float>(dotRawQ2Row##SUFFIX(raw2, x0, x1, x2, x3, mask_03)) * dx; \
                pos3[k] += static_cast<float>(dotRawQ2Row##SUFFIX(raw3, x0, x1, x2, x3, mask_03)) * dx; \
            }                                                                                  \
        }                                                                                      \
                                                                                               \
        for (size_t k = 0; k < b_cnt; ++k) {                                                   \
            const float bias = chunk_bias[k];                                                  \
            float *ok = out + (tb + k) * out_stride + r;                                       \
            ok[0] = dw0 * (2.0f * pos0[k] + bias);                                             \
            ok[1] = dw1 * (2.0f * pos1[k] + bias);                                             \
            ok[2] = dw2 * (2.0f * pos2[k] + bias);                                             \
            ok[3] = dw3 * (2.0f * pos3[k] + bias);                                             \
        }                                                                                      \
    }                                                                                          \
                                                                                               \
    for (; r < row_end; ++r) {                                                                 \
        const uint8_t *rw = w.packed_qs.data() + r * r_bytes;                                  \
        const float dw = w.row_scales.data()[r];                                               \
        alignas(64) float pos_acc[kMaxB] = {};                                                 \
        for (size_t tr = 0; tr < t_count; ++tr) {                                              \
            const size_t t = t_begin + tr;                                                     \
            const __m512i raw = _mm512_load_si512(rw + t * 64);                                \
            const __m512i q0 = extractQ2Quadrant(raw, 0, mask_03);                             \
            const __m512i q1 = extractQ2Quadrant(raw, 1, mask_03);                             \
            const __m512i q2 = extractQ2Quadrant(raw, 2, mask_03);                             \
            const __m512i q3 = extractQ2Quadrant(raw, 3, mask_03);                             \
            const int8_t *xt_tile = panel_q + tr * (b_cnt * 256);                              \
            const float *dx_tile = panel_scales + tr * b_cnt;                                  \
            for (size_t k = 0; k < b_cnt; ++k) {                                               \
                const int8_t *xt = xt_tile + k * 256;                                          \
                __m512i acc = DPBUSD_FN(_mm512_setzero_si512(), q0, _mm512_load_si512(xt + 0));\
                acc = DPBUSD_FN(acc, q1, _mm512_load_si512(xt + 64));                          \
                acc = DPBUSD_FN(acc, q2, _mm512_load_si512(xt + 128));                         \
                acc = DPBUSD_FN(acc, q3, _mm512_load_si512(xt + 192));                         \
                pos_acc[k] += static_cast<float>(_mm512_reduce_add_epi32(acc)) * dx_tile[k];   \
            }                                                                                  \
        }                                                                                      \
        for (size_t k = 0; k < b_cnt; ++k) {                                                   \
            out[(tb + k) * out_stride + r] = dw * (2.0f * pos_acc[k] + chunk_bias[k]);         \
        }                                                                                      \
    }                                                                                          \
}

SHADOWBAR_DEFINE_Q2_GEMM_AVX512(Avx512Vnni, "avx512f,avx512bw,avx512vl,avx512vnni", dpbusdQ2Vnni)
SHADOWBAR_DEFINE_Q2_GEMM_AVX512(Avx512Bw, "avx512f,avx512bw,avx512vl", dpbusdQ2Bw)
#undef SHADOWBAR_DEFINE_Q2_GEMM_AVX512

#endif

void gemmBatchRangeScalar(const RepackedQ2_0CMatrix &w,
                          const QuantizedActivation *acts,
                          size_t n_tokens,
                          float *out,
                          size_t out_stride,
                          size_t row_begin,
                          size_t row_end,
                          size_t tile_begin,
                          size_t tile_end) {
    const size_t n_tiles = w.n_cols / 256;
    const size_t t_end = (tile_end == 0) ? n_tiles : std::min(tile_end, n_tiles);
    const size_t t_begin = std::min(tile_begin, t_end);
    const size_t r_bytes = w.rowBytes();
    if (t_begin == 0 && t_end == n_tiles) {
        for (size_t k = 0; k < n_tokens; ++k) {
            gemvRangeScalar(w, acts[k], out + k * out_stride, row_begin, row_end);
        }
        return;
    }
    for (size_t k = 0; k < n_tokens; ++k) {
        const QuantizedActivation &act = acts[k];
        const float bias_x = computeBiasRange(act, t_begin, t_end, n_tiles);
        float *dst = out + k * out_stride;
        for (size_t r = row_begin; r < row_end; ++r) {
            const uint8_t *row_w = w.packed_qs.data() + r * r_bytes;
            float pos2_sum = 0.0f;
            for (size_t t = t_begin; t < t_end; ++t) {
                const uint8_t *tile = row_w + t * 64;
                const int8_t *xt = act.q.data() + t * 256;
                int32_t tile_dot = 0;
                for (size_t j = 0; j < 64; ++j) {
                    const uint8_t p = tile[j];
                    tile_dot += static_cast<int32_t>((p >> 0) & 3) * xt[j];
                    tile_dot += static_cast<int32_t>((p >> 2) & 3) * xt[64 + j];
                    tile_dot += static_cast<int32_t>((p >> 4) & 3) * xt[128 + j];
                    tile_dot += static_cast<int32_t>((p >> 6) & 3) * xt[192 + j];
                }
                pos2_sum += static_cast<float>(tile_dot) * act.group_scales.data()[t];
            }
            dst[r] = w.row_scales.data()[r] * (2.0f * pos2_sum + bias_x);
        }
    }
}

} // namespace

void gemmQ2_0CRepacked(const RepackedQ2_0CMatrix &w,
                       const QuantizedActivation *acts,
                       size_t n_tokens,
                       float *out,
                       size_t out_stride,
                       WorkerPool *pool) {
    gemmQ2_0CRepackedRange(w, 0, w.n_rows, acts, n_tokens, out, out_stride, pool, 0, 0);
}

void gemmQ2_0CRepackedRange(const RepackedQ2_0CMatrix &w,
                            size_t row_begin,
                            size_t row_count,
                            const QuantizedActivation *acts,
                            size_t n_tokens,
                            float *out,
                            size_t out_stride,
                            WorkerPool *pool,
                            size_t col_tile_begin,
                            size_t col_tile_end) {
    if (n_tokens == 0 || row_count == 0 || row_begin >= w.n_rows) {
        return;
    }
    const size_t n_tiles = w.n_cols / 256;
    const size_t t_end = (col_tile_end == 0) ? n_tiles : std::min(col_tile_end, n_tiles);
    const size_t t_begin = std::min(col_tile_begin, t_end);
    const size_t row_end_clamped = std::min(w.n_rows, row_begin + row_count);
    const size_t clamped_count = row_end_clamped - row_begin;
    if (n_tokens == 1 && row_begin == 0 && clamped_count == w.n_rows &&
        t_begin == 0 && t_end == n_tiles) {
        gemvQ2_0CRepacked(w, acts[0], out, pool);
        return;
    }

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    const bool use_vnni = hasAvx512Vnni();
    const bool use_bw = !use_vnni && hasAvx512Bw();
    if (use_vnni || use_bw) {
        constexpr size_t kPanelB = 32;
        const size_t t_count = t_end - t_begin;
        // Pack tokens into an L1/L2-contiguous tile-major panel shared read-only across workers.
        // Note: only use caller-thread panel when rows fit multi-token reuse cleanly.
        thread_local AlignedBuffer<int8_t> tls_panel_q;
        thread_local std::vector<float> tls_panel_scales;
        const size_t max_b = std::min(n_tokens, kPanelB);
        const size_t need_q = t_count * max_b * 256;
        if (tls_panel_q.count < need_q) {
            tls_panel_q.allocate(need_q);
        }
        if (tls_panel_scales.size() < t_count * max_b) {
            tls_panel_scales.resize(t_count * max_b);
        }

        for (size_t tb = 0; tb < n_tokens; tb += kPanelB) {
            const size_t b_cnt = std::min(kPanelB, n_tokens - tb);
            float chunk_bias[kPanelB];
            for (size_t k = 0; k < b_cnt; ++k) {
                chunk_bias[k] = computeBiasRange(acts[tb + k], t_begin, t_end, n_tiles);
            }
            for (size_t tr = 0; tr < t_count; ++tr) {
                const size_t t = t_begin + tr;
                int8_t *dst_q = tls_panel_q.data() + tr * (b_cnt * 256);
                float *dst_s = tls_panel_scales.data() + tr * b_cnt;
                for (size_t k = 0; k < b_cnt; ++k) {
                    std::memcpy(dst_q + k * 256, acts[tb + k].q.data() + t * 256, 256);
                    dst_s[k] = acts[tb + k].group_scales.data()[t];
                }
            }
            const int8_t *pq = tls_panel_q.data();
            const float *ps = tls_panel_scales.data();
            auto run_panel = [&](size_t rel_begin, size_t rel_end) {
                if (use_vnni) {
                    gemmBatchPanelRangeAvx512Vnni(
                        w, pq, ps, chunk_bias, tb, b_cnt, out, out_stride,
                        row_begin + rel_begin, row_begin + rel_end, t_begin, t_end);
                } else {
                    gemmBatchPanelRangeAvx512Bw(
                        w, pq, ps, chunk_bias, tb, b_cnt, out, out_stride,
                        row_begin + rel_begin, row_begin + rel_end, t_begin, t_end);
                }
            };
            if (pool) {
                pool->parallelFor(clamped_count, run_panel);
            } else {
                run_panel(0, clamped_count);
            }
        }
        return;
    }
#endif

    auto run_range = [&](size_t rel_begin, size_t rel_end) {
        const size_t abs_begin = row_begin + rel_begin;
        const size_t abs_end = row_begin + rel_end;
        gemmBatchRangeScalar(w, acts, n_tokens, out, out_stride, abs_begin, abs_end,
                             col_tile_begin, t_end);
    };
    if (pool) {
        pool->parallelFor(clamped_count, run_range);
    } else {
        run_range(0, clamped_count);
    }
}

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
                          WorkerPool *pool) {
    rmsNormAndQuantizeQ256(hidden_in, attn_norm_weight, wq.n_cols, rms_eps, scratch_act);

    const size_t total_rows = wq.n_rows + wk.n_rows + wv.n_rows;
    auto run_range = [&](size_t begin, size_t end) {
        auto dispatch = [&](const RepackedQ2_0CMatrix &mat, float *dst, size_t b, size_t e) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
            if (hasAvx512Vnni()) {
                gemvRangeAvx512Vnni(mat, scratch_act, dst, b, e);
                return;
            }
            if (hasAvx512Bw()) {
                gemvRangeAvx512Bw(mat, scratch_act, dst, b, e);
                return;
            }
#endif
            gemvRangeScalar(mat, scratch_act, dst, b, e);
        };

        const size_t q_end = wq.n_rows;
        const size_t k_end = q_end + wk.n_rows;

        if (begin < q_end) {
            dispatch(wq, q_out, begin, std::min(end, q_end));
        }
        if (end > q_end && begin < k_end) {
            dispatch(wk, k_out, std::max(begin, q_end) - q_end,
                     std::min(end, k_end) - q_end);
        }
        if (end > k_end) {
            dispatch(wv, v_out, std::max(begin, k_end) - k_end, end - k_end);
        }
    };

    if (pool) {
        pool->parallelFor(total_rows, run_range);
    } else {
        run_range(0, total_rows);
    }
}

void fusedRmsNormSwigluMlpQ2_0C(const float *hidden_in,
                               const float *ffn_norm_weight,
                               float rms_eps,
                               const RepackedQ2_0CMatrix &w_gate,
                               const RepackedQ2_0CMatrix &w_up,
                               QuantizedActivation &scratch_act,
                               float *gate_scratch,
                               float *up_out,
                               WorkerPool *pool) {
    assert(w_gate.n_rows == w_up.n_rows);
    assert(w_gate.n_cols == w_up.n_cols);
    rmsNormAndQuantizeQ256(hidden_in, ffn_norm_weight, w_gate.n_cols, rms_eps, scratch_act);

    const size_t n_ff = w_gate.n_rows;
    auto run_range = [&](size_t begin, size_t end) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
        if (hasAvx512Vnni()) {
            gemvRangeAvx512Vnni(w_gate, scratch_act, gate_scratch, begin, end);
            gemvRangeAvx512Vnni(w_up, scratch_act, up_out, begin, end);
        } else if (hasAvx512Bw()) {
            gemvRangeAvx512Bw(w_gate, scratch_act, gate_scratch, begin, end);
            gemvRangeAvx512Bw(w_up, scratch_act, up_out, begin, end);
        } else
#endif
        {
            gemvRangeScalar(w_gate, scratch_act, gate_scratch, begin, end);
            gemvRangeScalar(w_up, scratch_act, up_out, begin, end);
        }

        for (size_t i = begin; i < end; ++i) {
            const float g = gate_scratch[i];
            const float silu = g / (1.0f + std::exp(-g));
            up_out[i] = silu * up_out[i];
        }
    };

    if (pool) {
        pool->parallelFor(n_ff, run_range);
    } else {
        run_range(0, n_ff);
    }
}

} // namespace shadowbar::hy_engine
