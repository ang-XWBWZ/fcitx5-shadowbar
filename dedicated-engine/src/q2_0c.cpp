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
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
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

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m512 absPs512(__m512 v, __m512i abs_mask_i) {
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask_i));
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m512i quantStore16Avx512(__m512 v,
                                  __m512 inv_d_v,
                                  __m512i abs_mask_i,
                                  __m512 zero_v,
                                  __m512 half_v,
                                  __m512i one_i,
                                  __m512i min_q,
                                  __m512i max_q,
                                  int8_t *dst,
                                  __m512i sum_i32) {
    const __m512 s = _mm512_mul_ps(v, inv_d_v);
    const __m512 t = _mm512_roundscale_ps(s, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m512 frac = absPs512(_mm512_sub_ps(s, t), abs_mask_i);
    const __mmask16 rup = _mm512_cmp_ps_mask(frac, half_v, _CMP_GE_OQ);
    const __mmask16 neg = _mm512_cmp_ps_mask(s, zero_v, _CMP_LT_OQ);
    __m512i qi = _mm512_cvttps_epi32(t);
    qi = _mm512_mask_add_epi32(qi, static_cast<__mmask16>(rup & ~neg), qi, one_i);
    qi = _mm512_mask_sub_epi32(qi, static_cast<__mmask16>(rup & neg), qi, one_i);
    qi = _mm512_min_epi32(_mm512_max_epi32(qi, min_q), max_q);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), _mm512_cvtepi32_epi8(qi));
    return _mm512_add_epi32(sum_i32, qi);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m512 loadNorm16Avx512(const float *x, const float *nw, __m512 inv_rms_v) {
    return _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x), inv_rms_v), _mm512_loadu_ps(nw));
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline void quantizeGroup256Avx512(const float *vals,
                                  int8_t *qg,
                                  float &group_scale_out,
                                  float &group_neg3_out,
                                  float &gs_out) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 zero_v = _mm512_setzero_ps();
    const __m512 half_v = _mm512_set1_ps(0.5f);
    const __m512i one_i = _mm512_set1_epi32(1);
    const __m512i min_q = _mm512_set1_epi32(-127);
    const __m512i max_q = _mm512_set1_epi32(127);

    // Keep all 256 floats across 16 ZMM registers (no stack tmp[256] spill).
    const __m512 v0 = _mm512_loadu_ps(vals + 0);
    const __m512 v1 = _mm512_loadu_ps(vals + 16);
    const __m512 v2 = _mm512_loadu_ps(vals + 32);
    const __m512 v3 = _mm512_loadu_ps(vals + 48);
    const __m512 v4 = _mm512_loadu_ps(vals + 64);
    const __m512 v5 = _mm512_loadu_ps(vals + 80);
    const __m512 v6 = _mm512_loadu_ps(vals + 96);
    const __m512 v7 = _mm512_loadu_ps(vals + 112);
    const __m512 v8 = _mm512_loadu_ps(vals + 128);
    const __m512 v9 = _mm512_loadu_ps(vals + 144);
    const __m512 v10 = _mm512_loadu_ps(vals + 160);
    const __m512 v11 = _mm512_loadu_ps(vals + 176);
    const __m512 v12 = _mm512_loadu_ps(vals + 192);
    const __m512 v13 = _mm512_loadu_ps(vals + 208);
    const __m512 v14 = _mm512_loadu_ps(vals + 224);
    const __m512 v15 = _mm512_loadu_ps(vals + 240);

    __m512 mx0 = _mm512_max_ps(absPs512(v0, abs_mask), absPs512(v1, abs_mask));
    __m512 mx1 = _mm512_max_ps(absPs512(v2, abs_mask), absPs512(v3, abs_mask));
    __m512 mx2 = _mm512_max_ps(absPs512(v4, abs_mask), absPs512(v5, abs_mask));
    __m512 mx3 = _mm512_max_ps(absPs512(v6, abs_mask), absPs512(v7, abs_mask));
    mx0 = _mm512_max_ps(mx0, _mm512_max_ps(absPs512(v8, abs_mask), absPs512(v9, abs_mask)));
    mx1 = _mm512_max_ps(mx1, _mm512_max_ps(absPs512(v10, abs_mask), absPs512(v11, abs_mask)));
    mx2 = _mm512_max_ps(mx2, _mm512_max_ps(absPs512(v12, abs_mask), absPs512(v13, abs_mask)));
    mx3 = _mm512_max_ps(mx3, _mm512_max_ps(absPs512(v14, abs_mask), absPs512(v15, abs_mask)));
    mx0 = _mm512_max_ps(_mm512_max_ps(mx0, mx1), _mm512_max_ps(mx2, mx3));
    const float amax = _mm512_reduce_max_ps(mx0);

    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    group_scale_out = d;
    const __m512 inv_d_v = _mm512_set1_ps(inv_d);

    __m512i sum_i32 = _mm512_setzero_si512();
    sum_i32 = quantStore16Avx512(v0, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 0, sum_i32);
    sum_i32 = quantStore16Avx512(v1, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 16, sum_i32);
    sum_i32 = quantStore16Avx512(v2, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 32, sum_i32);
    sum_i32 = quantStore16Avx512(v3, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 48, sum_i32);
    sum_i32 = quantStore16Avx512(v4, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 64, sum_i32);
    sum_i32 = quantStore16Avx512(v5, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 80, sum_i32);
    sum_i32 = quantStore16Avx512(v6, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 96, sum_i32);
    sum_i32 = quantStore16Avx512(v7, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 112, sum_i32);
    sum_i32 = quantStore16Avx512(v8, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 128, sum_i32);
    sum_i32 = quantStore16Avx512(v9, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 144, sum_i32);
    sum_i32 = quantStore16Avx512(v10, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 160, sum_i32);
    sum_i32 = quantStore16Avx512(v11, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 176, sum_i32);
    sum_i32 = quantStore16Avx512(v12, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 192, sum_i32);
    sum_i32 = quantStore16Avx512(v13, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 208, sum_i32);
    sum_i32 = quantStore16Avx512(v14, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 224, sum_i32);
    sum_i32 = quantStore16Avx512(v15, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 240, sum_i32);

    const int32_t gsum = _mm512_reduce_add_epi32(sum_i32);
    const float gs = d * static_cast<float>(gsum);
    group_neg3_out = -3.0f * gs;
    gs_out = gs;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
void quantizeActivationQ256Avx512(const float *x, size_t n_cols, QuantizedActivation &out) {
    const size_t n_groups = n_cols / kActQuantGroupSize;
    float total_weighted_sum = 0.0f;
    for (size_t g = 0; g < n_groups; ++g) {
        float gs = 0.0f;
        quantizeGroup256Avx512(x + g * kActQuantGroupSize,
                               out.q.data() + g * kActQuantGroupSize,
                               out.group_scales.data()[g],
                               out.group_neg3.data()[g],
                               gs);
        total_weighted_sum += gs;
    }
    out.neg3_weighted_sum = -3.0f * total_weighted_sum;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
void rmsNormAndQuantizeQ256Avx512(const float *x,
                                  const float *norm_weight,
                                  size_t n_cols,
                                  float eps,
                                  QuantizedActivation &out) {
    __m512d sq0 = _mm512_setzero_pd();
    __m512d sq1 = _mm512_setzero_pd();
    __m512d sq2 = _mm512_setzero_pd();
    __m512d sq3 = _mm512_setzero_pd();
    for (size_t k = 0; k < n_cols; k += 32) {
        const __m512d a0 = _mm512_cvtps_pd(_mm256_loadu_ps(x + k + 0));
        const __m512d a1 = _mm512_cvtps_pd(_mm256_loadu_ps(x + k + 8));
        const __m512d a2 = _mm512_cvtps_pd(_mm256_loadu_ps(x + k + 16));
        const __m512d a3 = _mm512_cvtps_pd(_mm256_loadu_ps(x + k + 24));
        sq0 = _mm512_fmadd_pd(a0, a0, sq0);
        sq1 = _mm512_fmadd_pd(a1, a1, sq1);
        sq2 = _mm512_fmadd_pd(a2, a2, sq2);
        sq3 = _mm512_fmadd_pd(a3, a3, sq3);
    }
    sq0 = _mm512_add_pd(_mm512_add_pd(sq0, sq1), _mm512_add_pd(sq2, sq3));
    const double sq_sum = _mm512_reduce_add_pd(sq0);
    const float inv_rms =
        1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(n_cols)) + eps);
    const __m512 inv_rms_v = _mm512_set1_ps(inv_rms);

    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 zero_v = _mm512_setzero_ps();
    const __m512 half_v = _mm512_set1_ps(0.5f);
    const __m512i one_i = _mm512_set1_epi32(1);
    const __m512i min_q = _mm512_set1_epi32(-127);
    const __m512i max_q = _mm512_set1_epi32(127);

    const size_t n_groups = n_cols / kActQuantGroupSize;
    float total_weighted_sum = 0.0f;
    for (size_t g = 0; g < n_groups; ++g) {
        const size_t base = g * kActQuantGroupSize;
        int8_t *qg = out.q.data() + base;
        const __m512 v0 = loadNorm16Avx512(x + base + 0, norm_weight + base + 0, inv_rms_v);
        const __m512 v1 = loadNorm16Avx512(x + base + 16, norm_weight + base + 16, inv_rms_v);
        const __m512 v2 = loadNorm16Avx512(x + base + 32, norm_weight + base + 32, inv_rms_v);
        const __m512 v3 = loadNorm16Avx512(x + base + 48, norm_weight + base + 48, inv_rms_v);
        const __m512 v4 = loadNorm16Avx512(x + base + 64, norm_weight + base + 64, inv_rms_v);
        const __m512 v5 = loadNorm16Avx512(x + base + 80, norm_weight + base + 80, inv_rms_v);
        const __m512 v6 = loadNorm16Avx512(x + base + 96, norm_weight + base + 96, inv_rms_v);
        const __m512 v7 = loadNorm16Avx512(x + base + 112, norm_weight + base + 112, inv_rms_v);
        const __m512 v8 = loadNorm16Avx512(x + base + 128, norm_weight + base + 128, inv_rms_v);
        const __m512 v9 = loadNorm16Avx512(x + base + 144, norm_weight + base + 144, inv_rms_v);
        const __m512 v10 = loadNorm16Avx512(x + base + 160, norm_weight + base + 160, inv_rms_v);
        const __m512 v11 = loadNorm16Avx512(x + base + 176, norm_weight + base + 176, inv_rms_v);
        const __m512 v12 = loadNorm16Avx512(x + base + 192, norm_weight + base + 192, inv_rms_v);
        const __m512 v13 = loadNorm16Avx512(x + base + 208, norm_weight + base + 208, inv_rms_v);
        const __m512 v14 = loadNorm16Avx512(x + base + 224, norm_weight + base + 224, inv_rms_v);
        const __m512 v15 = loadNorm16Avx512(x + base + 240, norm_weight + base + 240, inv_rms_v);

        __m512 mx0 = _mm512_max_ps(absPs512(v0, abs_mask), absPs512(v1, abs_mask));
        __m512 mx1 = _mm512_max_ps(absPs512(v2, abs_mask), absPs512(v3, abs_mask));
        __m512 mx2 = _mm512_max_ps(absPs512(v4, abs_mask), absPs512(v5, abs_mask));
        __m512 mx3 = _mm512_max_ps(absPs512(v6, abs_mask), absPs512(v7, abs_mask));
        mx0 = _mm512_max_ps(mx0, _mm512_max_ps(absPs512(v8, abs_mask), absPs512(v9, abs_mask)));
        mx1 = _mm512_max_ps(mx1, _mm512_max_ps(absPs512(v10, abs_mask), absPs512(v11, abs_mask)));
        mx2 = _mm512_max_ps(mx2, _mm512_max_ps(absPs512(v12, abs_mask), absPs512(v13, abs_mask)));
        mx3 = _mm512_max_ps(mx3, _mm512_max_ps(absPs512(v14, abs_mask), absPs512(v15, abs_mask)));
        mx0 = _mm512_max_ps(_mm512_max_ps(mx0, mx1), _mm512_max_ps(mx2, mx3));
        const float amax = _mm512_reduce_max_ps(mx0);

        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out.group_scales.data()[g] = d;
        const __m512 inv_d_v = _mm512_set1_ps(inv_d);

        __m512i sum_i32 = _mm512_setzero_si512();
        sum_i32 = quantStore16Avx512(v0, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 0, sum_i32);
        sum_i32 = quantStore16Avx512(v1, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 16, sum_i32);
        sum_i32 = quantStore16Avx512(v2, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 32, sum_i32);
        sum_i32 = quantStore16Avx512(v3, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 48, sum_i32);
        sum_i32 = quantStore16Avx512(v4, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 64, sum_i32);
        sum_i32 = quantStore16Avx512(v5, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 80, sum_i32);
        sum_i32 = quantStore16Avx512(v6, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 96, sum_i32);
        sum_i32 = quantStore16Avx512(v7, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 112, sum_i32);
        sum_i32 = quantStore16Avx512(v8, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 128, sum_i32);
        sum_i32 = quantStore16Avx512(v9, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 144, sum_i32);
        sum_i32 = quantStore16Avx512(v10, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 160, sum_i32);
        sum_i32 = quantStore16Avx512(v11, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 176, sum_i32);
        sum_i32 = quantStore16Avx512(v12, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 192, sum_i32);
        sum_i32 = quantStore16Avx512(v13, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 208, sum_i32);
        sum_i32 = quantStore16Avx512(v14, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 224, sum_i32);
        sum_i32 = quantStore16Avx512(v15, inv_d_v, abs_mask, zero_v, half_v, one_i, min_q, max_q, qg + 240, sum_i32);

        const int32_t gsum = _mm512_reduce_add_epi32(sum_i32);
        const float gs = d * static_cast<float>(gsum);
        out.group_neg3.data()[g] = -3.0f * gs;
        total_weighted_sum += gs;
    }
    out.neg3_weighted_sum = -3.0f * total_weighted_sum;
}

bool canUseAvx512ActQuant() {
    static const bool hw = []() {
        const CpuCapabilities c = detectCpuCapabilities();
        return c.avx512f && c.avx512bw && c.avx512vl;
    }();
    return hw && isaLevel() != IsaLevel::Scalar;
}

#endif

} // namespace

void quantizeActivationQ256(const float *x, size_t n_cols, QuantizedActivation &out) {
    assert(n_cols % kActQuantGroupSize == 0);
    const size_t n_groups = n_cols / kActQuantGroupSize;
    if (out.n_cols != n_cols) {
        out.q.allocate(n_cols);
        out.group_scales.allocate(n_groups);
        out.group_neg3.allocate(n_groups);
        out.n_cols = n_cols;
    }

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    if (canUseAvx512ActQuant()) {
        quantizeActivationQ256Avx512(x, n_cols, out);
        return;
    }
#endif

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

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    if (canUseAvx512ActQuant()) {
        rmsNormAndQuantizeQ256Avx512(x, norm_weight, n_cols, eps, out);
        return;
    }
#endif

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

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m256 hi256Ps(__m512 a) {
    return _mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(a), 1));
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m128 hsum4Ps(__m512 a0, __m512 a1, __m512 a2, __m512 a3) {
    const __m256 b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), hi256Ps(a0));
    const __m256 b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), hi256Ps(a1));
    const __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), hi256Ps(a2));
    const __m256 b3 = _mm256_add_ps(_mm512_castps512_ps256(a3), hi256Ps(a3));
    const __m128 c0 = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1));
    const __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps(b1, 1));
    const __m128 c2 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
    const __m128 c3 = _mm_add_ps(_mm256_castps256_ps128(b3), _mm256_extractf128_ps(b3, 1));
    const __m128 h01 = _mm_hadd_ps(c0, c1);
    const __m128 h23 = _mm_hadd_ps(c2, c3);
    return _mm_hadd_ps(h01, h23);
}

#define SHADOWBAR_DEFINE_Q2_GEMV_AVX512(SUFFIX, TARGET_STR, DPBUSD_FN)                         \
__attribute__((always_inline, target(TARGET_STR)))                                             \
inline __m512i tileDotVec##SUFFIX(const uint8_t *tile_ptr,                                     \
                                  const __m512i &x0,                                           \
                                  const __m512i &x1,                                           \
                                  const __m512i &x2,                                           \
                                  const __m512i &x3,                                           \
                                  const __m512i &mask_03) {                                    \
    const __m512i raw = _mm512_load_si512(tile_ptr);                                           \
    const __m512i q0 = _mm512_and_si512(raw, mask_03);                                         \
    const __m512i q1 = _mm512_and_si512(_mm512_srli_epi16(raw, 2), mask_03);                   \
    const __m512i q2 = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_03);                   \
    const __m512i q3 = _mm512_and_si512(_mm512_srli_epi16(raw, 6), mask_03);                   \
    __m512i acc = DPBUSD_FN(_mm512_setzero_si512(), q0, x0);                                   \
    acc = DPBUSD_FN(acc, q1, x1);                                                              \
    acc = DPBUSD_FN(acc, q2, x2);                                                              \
    return DPBUSD_FN(acc, q3, x3);                                                             \
}                                                                                              \
                                                                                               \
__attribute__((always_inline, target(TARGET_STR)))                                             \
inline void accum4RowsTile##SUFFIX(const uint8_t *w0,                                          \
                                   const uint8_t *w1,                                          \
                                   const uint8_t *w2,                                          \
                                   const uint8_t *w3,                                          \
                                   const __m512i &x0,                                          \
                                   const __m512i &x1,                                          \
                                   const __m512i &x2,                                          \
                                   const __m512i &x3,                                          \
                                   const __m512i &mask_03,                                     \
                                   const __m512 &dx_vec,                                       \
                                   __m512 &accf0,                                              \
                                   __m512 &accf1,                                              \
                                   __m512 &accf2,                                              \
                                   __m512 &accf3) {                                            \
    const __m512i raw0 = _mm512_load_si512(w0);                                                \
    const __m512i raw1 = _mm512_load_si512(w1);                                                \
    const __m512i raw2 = _mm512_load_si512(w2);                                                \
    const __m512i raw3 = _mm512_load_si512(w3);                                                \
                                                                                               \
    __m512i a0 = DPBUSD_FN(_mm512_setzero_si512(), _mm512_and_si512(raw0, mask_03), x0);       \
    __m512i a1 = DPBUSD_FN(_mm512_setzero_si512(), _mm512_and_si512(raw1, mask_03), x0);       \
    __m512i a2 = DPBUSD_FN(_mm512_setzero_si512(), _mm512_and_si512(raw2, mask_03), x0);       \
    __m512i a3 = DPBUSD_FN(_mm512_setzero_si512(), _mm512_and_si512(raw3, mask_03), x0);       \
                                                                                               \
    a0 = DPBUSD_FN(a0, _mm512_and_si512(_mm512_srli_epi16(raw0, 2), mask_03), x1);             \
    a1 = DPBUSD_FN(a1, _mm512_and_si512(_mm512_srli_epi16(raw1, 2), mask_03), x1);             \
    a2 = DPBUSD_FN(a2, _mm512_and_si512(_mm512_srli_epi16(raw2, 2), mask_03), x1);             \
    a3 = DPBUSD_FN(a3, _mm512_and_si512(_mm512_srli_epi16(raw3, 2), mask_03), x1);             \
                                                                                               \
    a0 = DPBUSD_FN(a0, _mm512_and_si512(_mm512_srli_epi16(raw0, 4), mask_03), x2);             \
    a1 = DPBUSD_FN(a1, _mm512_and_si512(_mm512_srli_epi16(raw1, 4), mask_03), x2);             \
    a2 = DPBUSD_FN(a2, _mm512_and_si512(_mm512_srli_epi16(raw2, 4), mask_03), x2);             \
    a3 = DPBUSD_FN(a3, _mm512_and_si512(_mm512_srli_epi16(raw3, 4), mask_03), x2);             \
                                                                                               \
    a0 = DPBUSD_FN(a0, _mm512_and_si512(_mm512_srli_epi16(raw0, 6), mask_03), x3);             \
    a1 = DPBUSD_FN(a1, _mm512_and_si512(_mm512_srli_epi16(raw1, 6), mask_03), x3);             \
    a2 = DPBUSD_FN(a2, _mm512_and_si512(_mm512_srli_epi16(raw2, 6), mask_03), x3);             \
    a3 = DPBUSD_FN(a3, _mm512_and_si512(_mm512_srli_epi16(raw3, 6), mask_03), x3);             \
                                                                                               \
    accf0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), dx_vec, accf0);                            \
    accf1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), dx_vec, accf1);                            \
    accf2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), dx_vec, accf2);                            \
    accf3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), dx_vec, accf3);                            \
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
    const __m128 two_4 = _mm_set1_ps(2.0f);                                                    \
    const __m128 bias_4 = _mm_set1_ps(bias_x);                                                 \
                                                                                               \
    size_t r = row_begin;                                                                      \
    for (; r + 8 <= row_end; r += 8) {                                                         \
        const uint8_t *w0 = w.packed_qs.data() + (r + 0) * r_bytes;                            \
        const uint8_t *w1 = w.packed_qs.data() + (r + 1) * r_bytes;                            \
        const uint8_t *w2 = w.packed_qs.data() + (r + 2) * r_bytes;                            \
        const uint8_t *w3 = w.packed_qs.data() + (r + 3) * r_bytes;                            \
        const uint8_t *w4 = w.packed_qs.data() + (r + 4) * r_bytes;                            \
        const uint8_t *w5 = w.packed_qs.data() + (r + 5) * r_bytes;                            \
        const uint8_t *w6 = w.packed_qs.data() + (r + 6) * r_bytes;                            \
        const uint8_t *w7 = w.packed_qs.data() + (r + 7) * r_bytes;                            \
                                                                                               \
        __m512 accf0 = _mm512_setzero_ps(), accf1 = _mm512_setzero_ps(),                       \
               accf2 = _mm512_setzero_ps(), accf3 = _mm512_setzero_ps();                       \
        __m512 accf4 = _mm512_setzero_ps(), accf5 = _mm512_setzero_ps(),                       \
               accf6 = _mm512_setzero_ps(), accf7 = _mm512_setzero_ps();                       \
                                                                                               \
        for (size_t t = 0; t < n_tiles; ++t) {                                                 \
            if (r + 16 <= row_end) {                                                           \
                _mm_prefetch(reinterpret_cast<const char *>(w0 + 8 * r_bytes + t * 64),        \
                             _MM_HINT_T0);                                                     \
                _mm_prefetch(reinterpret_cast<const char *>(w4 + 8 * r_bytes + t * 64),        \
                             _MM_HINT_T0);                                                     \
            }                                                                                  \
            const int8_t *xt = act.q.data() + t * 256;                                         \
            const __m512i x0 = _mm512_load_si512(xt + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xt + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xt + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xt + 192);                                    \
            const __m512 dx_vec = _mm512_set1_ps(act.group_scales.data()[t]);                  \
                                                                                               \
            accum4RowsTile##SUFFIX(w0 + t * 64, w1 + t * 64, w2 + t * 64, w3 + t * 64,         \
                                   x0, x1, x2, x3, mask_03, dx_vec,                            \
                                   accf0, accf1, accf2, accf3);                                \
            accum4RowsTile##SUFFIX(w4 + t * 64, w5 + t * 64, w6 + t * 64, w7 + t * 64,         \
                                   x0, x1, x2, x3, mask_03, dx_vec,                            \
                                   accf4, accf5, accf6, accf7);                                \
        }                                                                                      \
                                                                                               \
        const __m128 pos03 = hsum4Ps(accf0, accf1, accf2, accf3);                              \
        const __m128 pos47 = hsum4Ps(accf4, accf5, accf6, accf7);                              \
        const __m128 dw03 = _mm_loadu_ps(w.row_scales.data() + r + 0);                         \
        const __m128 dw47 = _mm_loadu_ps(w.row_scales.data() + r + 4);                         \
        _mm_storeu_ps(out + r + 0, _mm_mul_ps(dw03, _mm_add_ps(_mm_mul_ps(two_4, pos03), bias_4))); \
        _mm_storeu_ps(out + r + 4, _mm_mul_ps(dw47, _mm_add_ps(_mm_mul_ps(two_4, pos47), bias_4))); \
    }                                                                                          \
                                                                                               \
    for (; r + 4 <= row_end; r += 4) {                                                         \
        const uint8_t *w0 = w.packed_qs.data() + (r + 0) * r_bytes;                            \
        const uint8_t *w1 = w.packed_qs.data() + (r + 1) * r_bytes;                            \
        const uint8_t *w2 = w.packed_qs.data() + (r + 2) * r_bytes;                            \
        const uint8_t *w3 = w.packed_qs.data() + (r + 3) * r_bytes;                            \
                                                                                               \
        __m512 accf0 = _mm512_setzero_ps(), accf1 = _mm512_setzero_ps(),                       \
               accf2 = _mm512_setzero_ps(), accf3 = _mm512_setzero_ps();                       \
        for (size_t t = 0; t < n_tiles; ++t) {                                                 \
            const int8_t *xt = act.q.data() + t * 256;                                         \
            const __m512i x0 = _mm512_load_si512(xt + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xt + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xt + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xt + 192);                                    \
            const __m512 dx_vec = _mm512_set1_ps(act.group_scales.data()[t]);                  \
            accum4RowsTile##SUFFIX(w0 + t * 64, w1 + t * 64, w2 + t * 64, w3 + t * 64,         \
                                   x0, x1, x2, x3, mask_03, dx_vec,                            \
                                   accf0, accf1, accf2, accf3);                                \
        }                                                                                      \
        const __m128 pos03 = hsum4Ps(accf0, accf1, accf2, accf3);                              \
        const __m128 dw03 = _mm_loadu_ps(w.row_scales.data() + r);                             \
        _mm_storeu_ps(out + r, _mm_mul_ps(dw03, _mm_add_ps(_mm_mul_ps(two_4, pos03), bias_4))); \
    }                                                                                          \
                                                                                               \
    for (; r < row_end; ++r) {                                                                 \
        const uint8_t *rw = w.packed_qs.data() + r * r_bytes;                                  \
        __m512 accf = _mm512_setzero_ps();                                                     \
        for (size_t t = 0; t < n_tiles; ++t) {                                                 \
            const int8_t *xt = act.q.data() + t * 256;                                         \
            const __m512i x0 = _mm512_load_si512(xt + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xt + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xt + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xt + 192);                                    \
            const __m512i ai = tileDotVec##SUFFIX(rw + t * 64, x0, x1, x2, x3, mask_03);       \
            const __m512 dx_vec = _mm512_set1_ps(act.group_scales.data()[t]);                  \
            accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ai), dx_vec, accf);                      \
        }                                                                                      \
        const float pos = _mm512_reduce_add_ps(accf);                                          \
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

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
bool hasArmI8mm() {
    static const bool hw = []() { return detectCpuCapabilities().arm_i8mm; }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::ArmDotProd || l == IsaLevel::ArmNeon) return false;
    return hw;
}

bool hasArmDotProd() {
    static const bool hw = []() { return detectCpuCapabilities().arm_dotprod; }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::ArmNeon) return false;
    return hw;
}

bool hasArmNeon() {
    static const bool hw = []() { return detectCpuCapabilities().neon; }();
    return hw && isaLevel() != IsaLevel::Scalar;
}

#  if defined(__clang__)
#    define SHADOWBAR_ARM_DOTPROD_ATTR __attribute__((always_inline, target("dotprod")))
#    define SHADOWBAR_ARM_I8MM_ATTR __attribute__((always_inline, target("i8mm")))
#    define SHADOWBAR_ARM_DOTPROD_FN __attribute__((target("dotprod")))
#    define SHADOWBAR_ARM_I8MM_FN __attribute__((target("i8mm")))
#  else
#    define SHADOWBAR_ARM_DOTPROD_ATTR __attribute__((always_inline, target("+dotprod")))
#    define SHADOWBAR_ARM_I8MM_ATTR __attribute__((always_inline, target("+i8mm")))
#    define SHADOWBAR_ARM_DOTPROD_FN __attribute__((target("+dotprod")))
#    define SHADOWBAR_ARM_I8MM_FN __attribute__((target("+i8mm")))
#  endif

__attribute__((always_inline))
inline int32x4_t dot16Q2Neon(int32x4_t acc, uint8x16_t u, int8x16_t x) {
    const int8x16_t qs = vreinterpretq_s8_u8(u);
    int16x8_t prod = vmull_s8(vget_low_s8(qs), vget_low_s8(x));
    prod = vmlal_high_s8(prod, qs, x);
    return vpadalq_s16(acc, prod);
}

SHADOWBAR_ARM_DOTPROD_ATTR
inline int32x4_t dot16Q2DotProd(int32x4_t acc, uint8x16_t u, int8x16_t x) {
    return vdotq_s32(acc, vreinterpretq_s8_u8(u), x);
}

SHADOWBAR_ARM_I8MM_ATTR
inline int32x4_t dot16Q2I8mm(int32x4_t acc, uint8x16_t u, int8x16_t x) {
    return vusdotq_s32(acc, u, x);
}

#define SHADOWBAR_DEFINE_Q2_ARM_KERNELS(SUFFIX, FN_ATTR, DOT_FN)                              \
    FN_ATTR void gemvRange##SUFFIX(const RepackedQ2_0CMatrix &w,                              \
                                   const QuantizedActivation &act,                            \
                                   float *out,                                                \
                                   size_t row_begin,                                          \
                                   size_t row_end) {                                          \
        const size_t n_tiles = w.n_cols / 256;                                                \
        const size_t r_bytes = w.rowBytes();                                                  \
        const float bias_x = act.neg3_weighted_sum;                                           \
        const uint8x16_t mask3 = vdupq_n_u8(0x03u);                                           \
        size_t r = row_begin;                                                                 \
        for (; r + 4 <= row_end; r += 4) {                                                    \
            const uint8_t *rw0 = w.packed_qs.data() + (r + 0) * r_bytes;                      \
            const uint8_t *rw1 = w.packed_qs.data() + (r + 1) * r_bytes;                      \
            const uint8_t *rw2 = w.packed_qs.data() + (r + 2) * r_bytes;                      \
            const uint8_t *rw3 = w.packed_qs.data() + (r + 3) * r_bytes;                      \
            float32x4_t accf = vdupq_n_f32(0.0f);                                             \
            for (size_t t = 0; t < n_tiles; ++t) {                                            \
                const int8_t *xt = act.q.data() + t * 256;                                    \
                const uint8_t *t0 = rw0 + t * 64;                                             \
                const uint8_t *t1 = rw1 + t * 64;                                             \
                const uint8_t *t2 = rw2 + t * 64;                                             \
                const uint8_t *t3 = rw3 + t * 64;                                             \
                int32x4_t a0 = vdupq_n_s32(0);                                                \
                int32x4_t a1 = vdupq_n_s32(0);                                                \
                int32x4_t a2 = vdupq_n_s32(0);                                                \
                int32x4_t a3 = vdupq_n_s32(0);                                                \
                for (size_t j = 0; j < 64; j += 16) {                                         \
                    const int8x16_t x0 = vld1q_s8(xt + j);                                    \
                    const int8x16_t x1 = vld1q_s8(xt + 64 + j);                               \
                    const int8x16_t x2 = vld1q_s8(xt + 128 + j);                              \
                    const int8x16_t x3 = vld1q_s8(xt + 192 + j);                              \
                    const uint8x16_t r0 = vld1q_u8(t0 + j);                                   \
                    const uint8x16_t r1 = vld1q_u8(t1 + j);                                   \
                    const uint8x16_t r2 = vld1q_u8(t2 + j);                                   \
                    const uint8x16_t r3 = vld1q_u8(t3 + j);                                   \
                    a0 = DOT_FN(a0, vandq_u8(r0, mask3), x0);                                 \
                    a0 = DOT_FN(a0, vandq_u8(vshrq_n_u8(r0, 2), mask3), x1);                  \
                    a0 = DOT_FN(a0, vandq_u8(vshrq_n_u8(r0, 4), mask3), x2);                  \
                    a0 = DOT_FN(a0, vshrq_n_u8(r0, 6), x3);                                   \
                    a1 = DOT_FN(a1, vandq_u8(r1, mask3), x0);                                 \
                    a1 = DOT_FN(a1, vandq_u8(vshrq_n_u8(r1, 2), mask3), x1);                  \
                    a1 = DOT_FN(a1, vandq_u8(vshrq_n_u8(r1, 4), mask3), x2);                  \
                    a1 = DOT_FN(a1, vshrq_n_u8(r1, 6), x3);                                   \
                    a2 = DOT_FN(a2, vandq_u8(r2, mask3), x0);                                 \
                    a2 = DOT_FN(a2, vandq_u8(vshrq_n_u8(r2, 2), mask3), x1);                  \
                    a2 = DOT_FN(a2, vandq_u8(vshrq_n_u8(r2, 4), mask3), x2);                  \
                    a2 = DOT_FN(a2, vshrq_n_u8(r2, 6), x3);                                   \
                    a3 = DOT_FN(a3, vandq_u8(r3, mask3), x0);                                 \
                    a3 = DOT_FN(a3, vandq_u8(vshrq_n_u8(r3, 2), mask3), x1);                  \
                    a3 = DOT_FN(a3, vandq_u8(vshrq_n_u8(r3, 4), mask3), x2);                  \
                    a3 = DOT_FN(a3, vshrq_n_u8(r3, 6), x3);                                   \
                }                                                                             \
                const int32x4_t dots = {vaddvq_s32(a0), vaddvq_s32(a1),                       \
                                        vaddvq_s32(a2), vaddvq_s32(a3)};                      \
                const float32x4_t sc = vdupq_n_f32(act.group_scales.data()[t]);               \
                accf = vfmaq_f32(accf, vcvtq_f32_s32(dots), sc);                              \
            }                                                                                 \
            const float32x4_t rs = vld1q_f32(w.row_scales.data() + r);                        \
            const float32x4_t sum = vfmaq_f32(vdupq_n_f32(bias_x), accf, vdupq_n_f32(2.0f));  \
            vst1q_f32(out + r, vmulq_f32(rs, sum));                                           \
        }                                                                                     \
        for (; r < row_end; ++r) {                                                            \
            const uint8_t *row_w = w.packed_qs.data() + r * r_bytes;                          \
            float pos2_sum = 0.0f;                                                            \
            for (size_t t = 0; t < n_tiles; ++t) {                                            \
                const uint8_t *tile = row_w + t * 64;                                         \
                const int8_t *xt = act.q.data() + t * 256;                                    \
                int32x4_t a = vdupq_n_s32(0);                                                 \
                for (size_t j = 0; j < 64; j += 16) {                                         \
                    const uint8x16_t raw = vld1q_u8(tile + j);                                \
                    a = DOT_FN(a, vandq_u8(raw, mask3), vld1q_s8(xt + j));                    \
                    a = DOT_FN(a, vandq_u8(vshrq_n_u8(raw, 2), mask3), vld1q_s8(xt + 64 + j));\
                    a = DOT_FN(a, vandq_u8(vshrq_n_u8(raw, 4), mask3), vld1q_s8(xt + 128 + j));\
                    a = DOT_FN(a, vshrq_n_u8(raw, 6), vld1q_s8(xt + 192 + j));                \
                }                                                                             \
                pos2_sum += static_cast<float>(vaddvq_s32(a)) * act.group_scales.data()[t];   \
            }                                                                                 \
            out[r] = w.row_scales.data()[r] * (2.0f * pos2_sum + bias_x);                     \
        }                                                                                     \
    }                                                                                         \
    FN_ATTR void gemmBatchRange##SUFFIX(const RepackedQ2_0CMatrix &w,                         \
                                        const QuantizedActivation *acts,                      \
                                        size_t n_tokens,                                      \
                                        float *out,                                           \
                                        size_t out_stride,                                    \
                                        size_t row_begin,                                     \
                                        size_t row_end,                                       \
                                        size_t tile_begin,                                    \
                                        size_t tile_end,                                      \
                                        bool accum) {                                         \
        const size_t n_tiles = w.n_cols / 256;                                                \
        const size_t t_end = (tile_end == 0) ? n_tiles : std::min(tile_end, n_tiles);         \
        const size_t t_begin = std::min(tile_begin, t_end);                                   \
        if (!accum && t_begin == 0 && t_end == n_tiles) {                                     \
            for (size_t k = 0; k < n_tokens; ++k) {                                           \
                gemvRange##SUFFIX(w, acts[k], out + k * out_stride, row_begin, row_end);       \
            }                                                                                 \
            return;                                                                           \
        }                                                                                     \
        const size_t r_bytes = w.rowBytes();                                                  \
        const uint8x16_t mask3 = vdupq_n_u8(0x03u);                                           \
        for (size_t k = 0; k < n_tokens; ++k) {                                               \
            const QuantizedActivation &act = acts[k];                                         \
            const float bias_x = computeBiasRange(act, t_begin, t_end, n_tiles);              \
            float *dst = out + k * out_stride;                                                \
            for (size_t r = row_begin; r < row_end; ++r) {                                    \
                const uint8_t *row_w = w.packed_qs.data() + r * r_bytes;                      \
                float pos2_sum = 0.0f;                                                        \
                for (size_t t = t_begin; t < t_end; ++t) {                                    \
                    const uint8_t *tile = row_w + t * 64;                                     \
                    const int8_t *xt = act.q.data() + t * 256;                                \
                    int32x4_t a = vdupq_n_s32(0);                                             \
                    for (size_t j = 0; j < 64; j += 16) {                                     \
                        const uint8x16_t raw = vld1q_u8(tile + j);                            \
                        a = DOT_FN(a, vandq_u8(raw, mask3), vld1q_s8(xt + j));                \
                        a = DOT_FN(a, vandq_u8(vshrq_n_u8(raw, 2), mask3), vld1q_s8(xt + 64 + j)); \
                        a = DOT_FN(a, vandq_u8(vshrq_n_u8(raw, 4), mask3), vld1q_s8(xt + 128 + j)); \
                        a = DOT_FN(a, vshrq_n_u8(raw, 6), vld1q_s8(xt + 192 + j));            \
                    }                                                                         \
                    pos2_sum += static_cast<float>(vaddvq_s32(a)) * act.group_scales.data()[t]; \
                }                                                                             \
                const float val = w.row_scales.data()[r] * (2.0f * pos2_sum + bias_x);        \
                dst[r] = accum ? (dst[r] + val) : val;                                        \
            }                                                                                 \
        }                                                                                     \
    }

SHADOWBAR_DEFINE_Q2_ARM_KERNELS(ArmI8mm, SHADOWBAR_ARM_I8MM_FN, dot16Q2I8mm)
SHADOWBAR_DEFINE_Q2_ARM_KERNELS(ArmDotProd, SHADOWBAR_ARM_DOTPROD_FN, dot16Q2DotProd)
SHADOWBAR_DEFINE_Q2_ARM_KERNELS(ArmNeon, , dot16Q2Neon)
#undef SHADOWBAR_DEFINE_Q2_ARM_KERNELS
#endif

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
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        if (hasArmI8mm()) {
            gemvRangeArmI8mm(w, act, out, begin, end);
            return;
        }
        if (hasArmDotProd()) {
            gemvRangeArmDotProd(w, act, out, begin, end);
            return;
        }
        if (hasArmNeon()) {
            gemvRangeArmNeon(w, act, out, begin, end);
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
                                 size_t t_end,                                                 \
                                 bool accum = false,                                           \
                                 size_t out_row_base = 0) {                                    \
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
            float *ok = out + (tb + k) * out_stride + (r - out_row_base);                      \
            const float v0 = dw0 * (2.0f * pos0[k] + bias);                                    \
            const float v1 = dw1 * (2.0f * pos1[k] + bias);                                    \
            const float v2 = dw2 * (2.0f * pos2[k] + bias);                                    \
            const float v3 = dw3 * (2.0f * pos3[k] + bias);                                    \
            if (accum) {                                                                       \
                ok[0] += v0;                                                                   \
                ok[1] += v1;                                                                   \
                ok[2] += v2;                                                                   \
                ok[3] += v3;                                                                   \
            } else {                                                                           \
                ok[0] = v0;                                                                    \
                ok[1] = v1;                                                                    \
                ok[2] = v2;                                                                    \
                ok[3] = v3;                                                                    \
            }                                                                                  \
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
            const float v = dw * (2.0f * pos_acc[k] + chunk_bias[k]);                          \
            if (accum) {                                                                       \
                out[(tb + k) * out_stride + (r - out_row_base)] += v;                          \
            } else {                                                                           \
                out[(tb + k) * out_stride + (r - out_row_base)] = v;                           \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
}                                                                                              \
                                                                                               \
__attribute__((target(TARGET_STR)))                                                            \
void fusedSwigluRange##SUFFIX(const RepackedQ2_0CMatrix &w_gate,                               \
                              const RepackedQ2_0CMatrix &w_up,                                 \
                              const QuantizedActivation &act,                                  \
                              float *up_out,                                                   \
                              size_t row_begin,                                                \
                              size_t row_end) {                                                \
    const size_t n_tiles = w_gate.n_cols / 256;                                                \
    const size_t r_bytes = w_gate.rowBytes();                                                  \
    const float bias_x = act.neg3_weighted_sum;                                                \
    const __m512i mask_03 = _mm512_set1_epi8(0x03);                                            \
    const __m128 two_4 = _mm_set1_ps(2.0f);                                                    \
    const __m128 bias_4 = _mm_set1_ps(bias_x);                                                 \
                                                                                               \
    size_t r = row_begin;                                                                      \
    for (; r + 4 <= row_end; r += 4) {                                                         \
        const uint8_t *wg0 = w_gate.packed_qs.data() + (r + 0) * r_bytes;                      \
        const uint8_t *wg1 = w_gate.packed_qs.data() + (r + 1) * r_bytes;                      \
        const uint8_t *wg2 = w_gate.packed_qs.data() + (r + 2) * r_bytes;                      \
        const uint8_t *wg3 = w_gate.packed_qs.data() + (r + 3) * r_bytes;                      \
        const uint8_t *wu0 = w_up.packed_qs.data() + (r + 0) * r_bytes;                        \
        const uint8_t *wu1 = w_up.packed_qs.data() + (r + 1) * r_bytes;                        \
        const uint8_t *wu2 = w_up.packed_qs.data() + (r + 2) * r_bytes;                        \
        const uint8_t *wu3 = w_up.packed_qs.data() + (r + 3) * r_bytes;                        \
                                                                                               \
        __m512 acc_g0 = _mm512_setzero_ps(), acc_g1 = _mm512_setzero_ps(),                     \
               acc_g2 = _mm512_setzero_ps(), acc_g3 = _mm512_setzero_ps();                     \
        __m512 acc_u0 = _mm512_setzero_ps(), acc_u1 = _mm512_setzero_ps(),                     \
               acc_u2 = _mm512_setzero_ps(), acc_u3 = _mm512_setzero_ps();                     \
                                                                                               \
        for (size_t t = 0; t < n_tiles; ++t) {                                                 \
            if (r + 8 <= row_end) {                                                            \
                _mm_prefetch(reinterpret_cast<const char *>(wg0 + 4 * r_bytes + t * 64),       \
                             _MM_HINT_T0);                                                     \
                _mm_prefetch(reinterpret_cast<const char *>(wu0 + 4 * r_bytes + t * 64),       \
                             _MM_HINT_T0);                                                     \
            }                                                                                  \
            const int8_t *xt = act.q.data() + t * 256;                                         \
            const __m512i x0 = _mm512_load_si512(xt + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xt + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xt + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xt + 192);                                    \
            const __m512 dx_vec = _mm512_set1_ps(act.group_scales.data()[t]);                  \
                                                                                               \
            accum4RowsTile##SUFFIX(wg0 + t * 64, wg1 + t * 64, wg2 + t * 64, wg3 + t * 64,     \
                                   x0, x1, x2, x3, mask_03, dx_vec,                            \
                                   acc_g0, acc_g1, acc_g2, acc_g3);                            \
            accum4RowsTile##SUFFIX(wu0 + t * 64, wu1 + t * 64, wu2 + t * 64, wu3 + t * 64,     \
                                   x0, x1, x2, x3, mask_03, dx_vec,                            \
                                   acc_u0, acc_u1, acc_u2, acc_u3);                            \
        }                                                                                      \
                                                                                               \
        const __m128 g_pos = hsum4Ps(acc_g0, acc_g1, acc_g2, acc_g3);                          \
        const __m128 u_pos = hsum4Ps(acc_u0, acc_u1, acc_u2, acc_u3);                          \
        const __m128 dg = _mm_loadu_ps(w_gate.row_scales.data() + r);                          \
        const __m128 du = _mm_loadu_ps(w_up.row_scales.data() + r);                            \
        alignas(16) float gs[4], us[4];                                                        \
        _mm_store_ps(gs, _mm_mul_ps(dg, _mm_add_ps(_mm_mul_ps(two_4, g_pos), bias_4)));        \
        _mm_store_ps(us, _mm_mul_ps(du, _mm_add_ps(_mm_mul_ps(two_4, u_pos), bias_4)));        \
        for (int i = 0; i < 4; ++i) {                                                          \
            const float g = gs[i];                                                             \
            up_out[r + i] = (g / (1.0f + std::exp(-g))) * us[i];                               \
        }                                                                                      \
    }                                                                                          \
                                                                                               \
    for (; r < row_end; ++r) {                                                                 \
        const uint8_t *rwg = w_gate.packed_qs.data() + r * r_bytes;                            \
        const uint8_t *rwu = w_up.packed_qs.data() + r * r_bytes;                              \
        __m512 acc_g = _mm512_setzero_ps(), acc_u = _mm512_setzero_ps();                       \
        for (size_t t = 0; t < n_tiles; ++t) {                                                 \
            const int8_t *xt = act.q.data() + t * 256;                                         \
            const __m512i x0 = _mm512_load_si512(xt + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xt + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xt + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xt + 192);                                    \
            const __m512 dx_vec = _mm512_set1_ps(act.group_scales.data()[t]);                  \
            const __m512i ag = tileDotVec##SUFFIX(rwg + t * 64, x0, x1, x2, x3, mask_03);      \
            const __m512i au = tileDotVec##SUFFIX(rwu + t * 64, x0, x1, x2, x3, mask_03);      \
            acc_g = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ag), dx_vec, acc_g);                    \
            acc_u = _mm512_fmadd_ps(_mm512_cvtepi32_ps(au), dx_vec, acc_u);                    \
        }                                                                                      \
        const float g = w_gate.row_scales.data()[r] * (2.0f * _mm512_reduce_add_ps(acc_g) + bias_x); \
        const float u = w_up.row_scales.data()[r] * (2.0f * _mm512_reduce_add_ps(acc_u) + bias_x); \
        up_out[r] = (g / (1.0f + std::exp(-g))) * u;                                           \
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

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
__attribute__((always_inline, target("avx512f")))
inline __m512 fastExpNegAvx512(__m512 g) {
    // Computes exp(-g) accurately (< 2e-7 rel error for |g| < 87).
    const __m512 x = _mm512_sub_ps(_mm512_setzero_ps(), g);
    const __m512 lo_clamp = _mm512_set1_ps(-87.0f);
    const __m512 hi_clamp = _mm512_set1_ps(87.0f);
    const __m512 xc = _mm512_min_ps(_mm512_max_ps(x, lo_clamp), hi_clamp);

    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.42860682030941723e-6f);

    const __m512 nf = _mm512_roundscale_ps(_mm512_mul_ps(xc, log2e),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(nf, ln2_hi, xc);
    r = _mm512_fnmadd_ps(nf, ln2_lo, r);

    // Degree-6 Horner polynomial for exp(r), |r| <= ln(2)/2
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.0f / 720.0f), r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    const __m512i ni = _mm512_cvtps_epi32(nf);
    const __m512i pow2n = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2n));
}

__attribute__((target("avx512f")))
void siluMulArrayAvx512(const float *gate, float *up_inout, size_t n) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 lo_cut = _mm512_set1_ps(-87.0f);
    const __m512 hi_cut = _mm512_set1_ps(87.0f);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 g = _mm512_loadu_ps(gate + i);
        const __m512 u = _mm512_loadu_ps(up_inout + i);
        const __m512 e = fastExpNegAvx512(g);
        __m512 silu = _mm512_div_ps(g, _mm512_add_ps(one, e));
        silu = _mm512_mask_mov_ps(silu, _mm512_cmp_ps_mask(g, lo_cut, _CMP_LT_OQ), _mm512_setzero_ps());
        silu = _mm512_mask_mov_ps(silu, _mm512_cmp_ps_mask(g, hi_cut, _CMP_GT_OQ), g);
        _mm512_storeu_ps(up_inout + i, _mm512_mul_ps(silu, u));
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        up_inout[i] = (g / (1.0f + std::exp(-g))) * up_inout[i];
    }
}

void packBatchPanelChunk(const QuantizedActivation *acts,
                         size_t tb,
                         size_t b_cnt,
                         size_t t_begin,
                         size_t t_end,
                         size_t n_tiles,
                         AlignedBuffer<int8_t> &tls_panel_q,
                         std::vector<float> &tls_panel_scales,
                         float *chunk_bias) {
    const size_t t_count = t_end - t_begin;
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
}
#endif

void gemmQ2_0CRepackedRangeImpl(const RepackedQ2_0CMatrix &w,
                                size_t row_begin,
                                size_t row_count,
                                const QuantizedActivation *acts,
                                size_t n_tokens,
                                float *out,
                                size_t out_stride,
                                WorkerPool *pool,
                                size_t col_tile_begin,
                                size_t col_tile_end,
                                bool accum) {
    if (n_tokens == 0 || row_count == 0 || row_begin >= w.n_rows) {
        return;
    }
    const size_t n_tiles = w.n_cols / 256;
    const size_t t_end = (col_tile_end == 0) ? n_tiles : std::min(col_tile_end, n_tiles);
    const size_t t_begin = std::min(col_tile_begin, t_end);
    const size_t row_end_clamped = std::min(w.n_rows, row_begin + row_count);
    const size_t clamped_count = row_end_clamped - row_begin;
    if (!accum && n_tokens == 1 && row_begin == 0 && clamped_count == w.n_rows &&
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
            packBatchPanelChunk(acts, tb, b_cnt, t_begin, t_end, n_tiles,
                                tls_panel_q, tls_panel_scales, chunk_bias);
            const int8_t *pq = tls_panel_q.data();
            const float *ps = tls_panel_scales.data();
            auto run_panel = [&](size_t rel_begin, size_t rel_end) {
                if (use_vnni) {
                    gemmBatchPanelRangeAvx512Vnni(
                        w, pq, ps, chunk_bias, tb, b_cnt, out, out_stride,
                        row_begin + rel_begin, row_begin + rel_end, t_begin, t_end, accum);
                } else {
                    gemmBatchPanelRangeAvx512Bw(
                        w, pq, ps, chunk_bias, tb, b_cnt, out, out_stride,
                        row_begin + rel_begin, row_begin + rel_end, t_begin, t_end, accum);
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
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        if (hasArmI8mm()) {
            gemmBatchRangeArmI8mm(w, acts, n_tokens, out, out_stride, abs_begin, abs_end,
                                  col_tile_begin, t_end, accum);
            return;
        }
        if (hasArmDotProd()) {
            gemmBatchRangeArmDotProd(w, acts, n_tokens, out, out_stride, abs_begin, abs_end,
                                     col_tile_begin, t_end, accum);
            return;
        }
        if (hasArmNeon()) {
            gemmBatchRangeArmNeon(w, acts, n_tokens, out, out_stride, abs_begin, abs_end,
                                  col_tile_begin, t_end, accum);
            return;
        }
#endif
        if (!accum) {
            gemmBatchRangeScalar(w, acts, n_tokens, out, out_stride, abs_begin, abs_end,
                                 col_tile_begin, t_end);
        } else {
            const size_t r_bytes = w.rowBytes();
            for (size_t k = 0; k < n_tokens; ++k) {
                const QuantizedActivation &act = acts[k];
                const float bias_x = computeBiasRange(act, t_begin, t_end, n_tiles);
                float *dst = out + k * out_stride;
                for (size_t r = abs_begin; r < abs_end; ++r) {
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
                    dst[r] += w.row_scales.data()[r] * (2.0f * pos2_sum + bias_x);
                }
            }
        }
    };
    if (pool) {
        pool->parallelFor(clamped_count, run_range);
    } else {
        run_range(0, clamped_count);
    }
}

} // namespace

void gemmQ2_0CRepacked(const RepackedQ2_0CMatrix &w,
                       const QuantizedActivation *acts,
                       size_t n_tokens,
                       float *out,
                       size_t out_stride,
                       WorkerPool *pool) {
    gemmQ2_0CRepackedRangeImpl(w, 0, w.n_rows, acts, n_tokens, out, out_stride, pool, 0, 0, false);
}

void gemmQ2_0CRepackedAccum(const RepackedQ2_0CMatrix &w,
                            const QuantizedActivation *acts,
                            size_t n_tokens,
                            float *out,
                            size_t out_stride,
                            WorkerPool *pool) {
    gemmQ2_0CRepackedRangeImpl(w, 0, w.n_rows, acts, n_tokens, out, out_stride, pool, 0, 0, true);
}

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
                        WorkerPool *pool) {
    if (n_tokens == 0) {
        return;
    }
    const size_t n_tiles = wq.n_cols / 256;
    const size_t total_rows = wq.n_rows + wk.n_rows + wv.n_rows;

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    const bool use_vnni = hasAvx512Vnni();
    const bool use_bw = !use_vnni && hasAvx512Bw();
    if (use_vnni || use_bw) {
        constexpr size_t kPanelB = 32;
        thread_local AlignedBuffer<int8_t> tls_panel_q;
        thread_local std::vector<float> tls_panel_scales;
        const size_t max_b = std::min(n_tokens, kPanelB);
        const size_t need_q = n_tiles * max_b * 256;
        if (tls_panel_q.count < need_q) {
            tls_panel_q.allocate(need_q);
        }
        if (tls_panel_scales.size() < n_tiles * max_b) {
            tls_panel_scales.resize(n_tiles * max_b);
        }

        for (size_t tb = 0; tb < n_tokens; tb += kPanelB) {
            const size_t b_cnt = std::min(kPanelB, n_tokens - tb);
            float chunk_bias[kPanelB];
            packBatchPanelChunk(acts, tb, b_cnt, 0, n_tiles, n_tiles,
                                tls_panel_q, tls_panel_scales, chunk_bias);
            const int8_t *pq = tls_panel_q.data();
            const float *ps = tls_panel_scales.data();

            auto run_panel = [&](size_t begin, size_t end) {
                auto dispatch = [&](const RepackedQ2_0CMatrix &mat, float *dst, size_t stride,
                                    size_t b, size_t e) {
                    if (use_vnni) {
                        gemmBatchPanelRangeAvx512Vnni(mat, pq, ps, chunk_bias, tb, b_cnt, dst,
                                                      stride, b, e, 0, n_tiles, false);
                    } else {
                        gemmBatchPanelRangeAvx512Bw(mat, pq, ps, chunk_bias, tb, b_cnt, dst,
                                                    stride, b, e, 0, n_tiles, false);
                    }
                };
                const size_t q_end = wq.n_rows;
                const size_t k_end = q_end + wk.n_rows;
                if (begin < q_end) {
                    dispatch(wq, q_out, q_stride, begin, std::min(end, q_end));
                }
                if (end > q_end && begin < k_end) {
                    dispatch(wk, k_out, k_stride, std::max(begin, q_end) - q_end,
                             std::min(end, k_end) - q_end);
                }
                if (end > k_end) {
                    dispatch(wv, v_out, v_stride, std::max(begin, k_end) - k_end, end - k_end);
                }
            };
            if (pool) {
                pool->parallelFor(total_rows, run_panel);
            } else {
                run_panel(0, total_rows);
            }
        }
        return;
    }
#endif

    gemmQ2_0CRepacked(wq, acts, n_tokens, q_out, q_stride, pool);
    gemmQ2_0CRepacked(wk, acts, n_tokens, k_out, k_stride, pool);
    gemmQ2_0CRepacked(wv, acts, n_tokens, v_out, v_stride, pool);
}

void fusedBatchSwigluMlpQ2_0C(const RepackedQ2_0CMatrix &w_gate,
                              const RepackedQ2_0CMatrix &w_up,
                              const QuantizedActivation *acts,
                              size_t n_tokens,
                              float *up_out,
                              size_t up_stride,
                              WorkerPool *pool) {
    assert(w_gate.n_rows == w_up.n_rows);
    assert(w_gate.n_cols == w_up.n_cols);
    if (n_tokens == 0) {
        return;
    }
    const size_t n_ff = w_gate.n_rows;
    const size_t n_tiles = w_gate.n_cols / 256;

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    const bool use_vnni = hasAvx512Vnni();
    const bool use_bw = !use_vnni && hasAvx512Bw();
    if (use_vnni || use_bw) {
        constexpr size_t kPanelB = 32;
        constexpr size_t kGateRowTile = 64;
        thread_local AlignedBuffer<int8_t> tls_panel_q;
        thread_local std::vector<float> tls_panel_scales;
        const size_t max_b = std::min(n_tokens, kPanelB);
        const size_t need_q = n_tiles * max_b * 256;
        if (tls_panel_q.count < need_q) {
            tls_panel_q.allocate(need_q);
        }
        if (tls_panel_scales.size() < n_tiles * max_b) {
            tls_panel_scales.resize(n_tiles * max_b);
        }

        for (size_t tb = 0; tb < n_tokens; tb += kPanelB) {
            const size_t b_cnt = std::min(kPanelB, n_tokens - tb);
            float chunk_bias[kPanelB];
            packBatchPanelChunk(acts, tb, b_cnt, 0, n_tiles, n_tiles,
                                tls_panel_q, tls_panel_scales, chunk_bias);
            const int8_t *pq = tls_panel_q.data();
            const float *ps = tls_panel_scales.data();

            auto run_panel = [&](size_t begin, size_t end) {
                alignas(64) float gate_tmp[kPanelB * kGateRowTile];
                for (size_t r0 = begin; r0 < end; r0 += kGateRowTile) {
                    const size_t r1 = std::min(end, r0 + kGateRowTile);
                    const size_t r_cnt = r1 - r0;
                    if (use_vnni) {
                        gemmBatchPanelRangeAvx512Vnni(
                            w_gate, pq, ps, chunk_bias, 0, b_cnt, gate_tmp, kGateRowTile,
                            r0, r1, 0, n_tiles, false, r0);
                        gemmBatchPanelRangeAvx512Vnni(
                            w_up, pq, ps, chunk_bias, tb, b_cnt, up_out, up_stride,
                            r0, r1, 0, n_tiles, false, 0);
                    } else {
                        gemmBatchPanelRangeAvx512Bw(
                            w_gate, pq, ps, chunk_bias, 0, b_cnt, gate_tmp, kGateRowTile,
                            r0, r1, 0, n_tiles, false, r0);
                        gemmBatchPanelRangeAvx512Bw(
                            w_up, pq, ps, chunk_bias, tb, b_cnt, up_out, up_stride,
                            r0, r1, 0, n_tiles, false, 0);
                    }
                    for (size_t k = 0; k < b_cnt; ++k) {
                        siluMulArrayAvx512(gate_tmp + k * kGateRowTile,
                                           up_out + (tb + k) * up_stride + r0, r_cnt);
                    }
                }
            };
            if (pool) {
                pool->parallelFor(n_ff, run_panel);
            } else {
                run_panel(0, n_ff);
            }
        }
        return;
    }
#endif

    std::vector<float> gate_tmp(n_tokens * n_ff);
    gemmQ2_0CRepacked(w_gate, acts, n_tokens, gate_tmp.data(), n_ff, pool);
    gemmQ2_0CRepacked(w_up, acts, n_tokens, up_out, up_stride, pool);
    for (size_t k = 0; k < n_tokens; ++k) {
        const float *gt = gate_tmp.data() + k * n_ff;
        float *ut = up_out + k * up_stride;
        for (size_t i = 0; i < n_ff; ++i) {
            const float g = gt[i];
            ut[i] = (g / (1.0f + std::exp(-g))) * ut[i];
        }
    }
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
    gemmQ2_0CRepackedRangeImpl(w, row_begin, row_count, acts, n_tokens, out, out_stride, pool,
                               col_tile_begin, col_tile_end, false);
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
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
            if (hasArmI8mm()) {
                gemvRangeArmI8mm(mat, scratch_act, dst, b, e);
                return;
            }
            if (hasArmDotProd()) {
                gemvRangeArmDotProd(mat, scratch_act, dst, b, e);
                return;
            }
            if (hasArmNeon()) {
                gemvRangeArmNeon(mat, scratch_act, dst, b, e);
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
            (void)gate_scratch;
            fusedSwigluRangeAvx512Vnni(w_gate, w_up, scratch_act, up_out, begin, end);
            return;
        }
        if (hasAvx512Bw()) {
            (void)gate_scratch;
            fusedSwigluRangeAvx512Bw(w_gate, w_up, scratch_act, up_out, begin, end);
            return;
        }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        if (hasArmI8mm()) {
            gemvRangeArmI8mm(w_gate, scratch_act, gate_scratch, begin, end);
            gemvRangeArmI8mm(w_up, scratch_act, up_out, begin, end);
        } else if (hasArmDotProd()) {
            gemvRangeArmDotProd(w_gate, scratch_act, gate_scratch, begin, end);
            gemvRangeArmDotProd(w_up, scratch_act, up_out, begin, end);
        } else if (hasArmNeon()) {
            gemvRangeArmNeon(w_gate, scratch_act, gate_scratch, begin, end);
            gemvRangeArmNeon(w_up, scratch_act, up_out, begin, end);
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
