#include "hy_engine/q6_k.hpp"

#include "hy_engine/cpu_caps.hpp"
#include "hy_engine/thread_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace shadowbar::hy_engine {

void dequantizeRowQ6_K(const BlockQ6_K *src, float *dst, size_t n_cols) {
    assert(n_cols % kQ6_KBlockSize == 0);
    const size_t nb = n_cols / kQ6_KBlockSize;

    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16ToFp32(src[i].d_f16);
        const uint8_t *ql = src[i].ql;
        const uint8_t *qh = src[i].qh;
        const int8_t *sc = src[i].scales;
        float *y = dst + i * kQ6_KBlockSize;

        for (size_t n = 0; n < kQ6_KBlockSize; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>(
                    ((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                const int8_t q2 = static_cast<int8_t>(
                    ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                const int8_t q3 = static_cast<int8_t>(
                    ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                const int8_t q4 = static_cast<int8_t>(
                    ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void gemvQ6_KFp32Ref(const BlockQ6_K *weights,
                     const float *x,
                     float *y,
                     size_t n_rows,
                     size_t n_cols) {
    assert(n_cols % kQ6_KBlockSize == 0);
    const size_t nb = n_cols / kQ6_KBlockSize;
    std::vector<float> tmp(n_cols);
    for (size_t r = 0; r < n_rows; ++r) {
        dequantizeRowQ6_K(weights + r * nb, tmp.data(), n_cols);
        double sum = 0.0;
        for (size_t c = 0; c < n_cols; ++c) {
            sum += static_cast<double>(tmp[c]) * static_cast<double>(x[c]);
        }
        y[r] = static_cast<float>(sum);
    }
}

namespace {

void gemvQ6KRangeScalar(const BlockQ6_K *weights,
                        const QuantizedActivation &act,
                        float *y,
                        size_t row_begin,
                        size_t row_end) {
    const size_t nb = act.n_cols / kQ6_KBlockSize;
    for (size_t r = row_begin; r < row_end; ++r) {
        const BlockQ6_K *row = weights + r * nb;
        float sumf = 0.0f;
        for (size_t i = 0; i < nb; ++i) {
            const float d = fp16ToFp32(row[i].d_f16) * act.group_scales.data()[i];
            const uint8_t *ql = row[i].ql;
            const uint8_t *qh = row[i].qh;
            const int8_t *sc = row[i].scales;
            const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;

            int32_t block_sum = 0;
            for (int n = 0; n < 2; ++n) {
                int32_t s[8] = {};
                for (int l = 0; l < 16; ++l) {
                    const int8_t q1 = static_cast<int8_t>(
                        ((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    const int8_t q2 = static_cast<int8_t>(
                        ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    const int8_t q3 = static_cast<int8_t>(
                        ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    const int8_t q4 = static_cast<int8_t>(
                        ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    s[0] += q1 * xq[l + 0];
                    s[2] += q2 * xq[l + 32];
                    s[4] += q3 * xq[l + 64];
                    s[6] += q4 * xq[l + 96];

                    const int l2 = l + 16;
                    const int8_t r1 = static_cast<int8_t>(
                        ((ql[l2 + 0] & 0x0F) | (((qh[l2] >> 0) & 3) << 4)) - 32);
                    const int8_t r2 = static_cast<int8_t>(
                        ((ql[l2 + 32] & 0x0F) | (((qh[l2] >> 2) & 3) << 4)) - 32);
                    const int8_t r3 = static_cast<int8_t>(
                        ((ql[l2 + 0] >> 4) | (((qh[l2] >> 4) & 3) << 4)) - 32);
                    const int8_t r4 = static_cast<int8_t>(
                        ((ql[l2 + 32] >> 4) | (((qh[l2] >> 6) & 3) << 4)) - 32);
                    s[1] += r1 * xq[l2 + 0];
                    s[3] += r2 * xq[l2 + 32];
                    s[5] += r3 * xq[l2 + 64];
                    s[7] += r4 * xq[l2 + 96];
                }
                for (int k = 0; k < 8; ++k) {
                    block_sum += static_cast<int32_t>(sc[k]) * s[k];
                }
                ql += 64;
                qh += 32;
                sc += 8;
                xq += 128;
            }
            sumf += d * static_cast<float>(block_sum);
        }
        y[r] = sumf;
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline __m512i dpbusdQ6Vnni(__m512i acc, __m512i u, __m512i x) {
    return _mm512_dpbusd_epi32(acc, u, x);
}

__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m512i dpbusdQ6Bw(__m512i acc, __m512i u, __m512i x) {
    // Q6_K u is 0..63 and x is int8_t [-127, 127], so adjacent pairwise products fit in int16_t (<= 16002).
    const __m512i prod16 = _mm512_maddubs_epi16(u, x);
    const __m512i sum32 = _mm512_madd_epi16(prod16, _mm512_set1_epi16(1));
    return _mm512_add_epi32(acc, sum32);
}

#define SHADOWBAR_DEFINE_Q6_GEMV_AVX512(SUFFIX, TARGET_STR, DPBUSD_FN)                         \
__attribute__((always_inline, target(TARGET_STR)))                                             \
inline int32_t q6kHalfBlockDot##SUFFIX(const uint8_t *ql,                                      \
                                       const uint8_t *qh,                                      \
                                       const int8_t *sc,                                       \
                                       const __m512i &x_0,                                     \
                                       const __m512i &x_1,                                     \
                                       const __m512i &m0f,                                     \
                                       const __m256i &m03_256,                                 \
                                       const __m512i &perm_lo,                                 \
                                       const __m512i &perm_hi,                                 \
                                       const __m128i &bs4_0,                                   \
                                       const __m128i &bs4_1) {                                 \
    const __m512i ql_vec = _mm512_loadu_si512(ql);                                             \
    const __m256i qh_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));          \
                                                                                               \
    const __m512i ql_lo = _mm512_and_si512(ql_vec, m0f);                                       \
    const __m512i ql_hi = _mm512_and_si512(_mm512_srli_epi16(ql_vec, 4), m0f);                 \
                                                                                               \
    const __m256i qh_0 = _mm256_and_si256(qh_256, m03_256);                                    \
    const __m256i qh_1 = _mm256_and_si256(_mm256_srli_epi16(qh_256, 2), m03_256);              \
    const __m512i qh_lo64 =                                                                    \
        _mm512_slli_epi16(_mm512_inserti64x4(_mm512_castsi256_si512(qh_0), qh_1, 1), 4);       \
                                                                                               \
    const __m256i qh_2 = _mm256_and_si256(_mm256_srli_epi16(qh_256, 4), m03_256);              \
    const __m256i qh_3 = _mm256_and_si256(_mm256_srli_epi16(qh_256, 6), m03_256);              \
    const __m512i qh_hi64 =                                                                    \
        _mm512_slli_epi16(_mm512_inserti64x4(_mm512_castsi256_si512(qh_2), qh_3, 1), 4);       \
                                                                                               \
    const __m512i u_0 = _mm512_or_si512(ql_lo, qh_lo64);                                       \
    const __m512i u_1 = _mm512_or_si512(ql_hi, qh_hi64);                                       \
                                                                                               \
    const __m512i d0 = DPBUSD_FN(_mm512_setzero_si512(), u_0, x_0);                            \
    const __m512i d1 = DPBUSD_FN(_mm512_setzero_si512(), u_1, x_1);                            \
                                                                                               \
    const __m128i sc_raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sc));            \
    const __m512i sc_32_lo8 =                                                                  \
        _mm512_castsi256_si512(_mm256_cvtepi8_epi32(sc_raw8));                                 \
    const __m512i sc_vec0 = _mm512_permutexvar_epi32(perm_lo, sc_32_lo8);                      \
    const __m512i sc_vec1 = _mm512_permutexvar_epi32(perm_hi, sc_32_lo8);                      \
                                                                                               \
    const __m512i weighted_sum_u =                                                             \
        _mm512_add_epi32(_mm512_mullo_epi32(d0, sc_vec0), _mm512_mullo_epi32(d1, sc_vec1));    \
    const int32_t sum_u_total = _mm512_reduce_add_epi32(weighted_sum_u);                       \
                                                                                               \
    const __m128i sc_16 = _mm_cvtepi8_epi16(sc_raw8);                                          \
    const __m128i sc_b0 = _mm_madd_epi16(sc_16, bs4_0);                                        \
    const __m128i sc_b1 = _mm_madd_epi16(_mm_srli_si128(sc_16, 8), bs4_1);                     \
    const __m128i sb_sum = _mm_add_epi32(sc_b0, sc_b1);                                        \
    const __m128i sb_hi = _mm_unpackhi_epi64(sb_sum, sb_sum);                                  \
    const __m128i sb_tot = _mm_add_epi32(sb_sum, sb_hi);                                       \
    const int32_t sum_sc_bs =                                                                  \
        _mm_cvtsi128_si32(sb_tot) + _mm_extract_epi32(sb_tot, 1);                              \
                                                                                               \
    return sum_u_total - 32 * sum_sc_bs;                                                       \
}                                                                                              \
                                                                                               \
__attribute__((target(TARGET_STR)))                                                            \
void gemvQ6KRange##SUFFIX(const BlockQ6_K *weights,                                            \
                           const QuantizedActivation &act,                                     \
                           float *y,                                                           \
                           size_t row_begin,                                                   \
                           size_t row_end) {                                                   \
    const size_t nb = act.n_cols / kQ6_KBlockSize;                                             \
    const __m512i m0f = _mm512_set1_epi8(0x0F);                                                \
    const __m256i m03_256 = _mm256_set1_epi8(0x03);                                            \
    const __m512i perm_lo = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3); \
    const __m512i perm_hi = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7); \
                                                                                               \
    alignas(64) int16_t bsums_buf[4096 / 16];                                                  \
    const size_t total_sub16 = act.n_cols / 16;                                                \
    assert(total_sub16 <= sizeof(bsums_buf) / sizeof(bsums_buf[0]));                           \
    for (size_t g = 0; g < total_sub16; ++g) {                                                 \
        const int8_t *xp = act.q.data() + g * 16;                                              \
        int16_t s = 0;                                                                         \
        for (int k = 0; k < 16; ++k) {                                                         \
            s = static_cast<int16_t>(s + xp[k]);                                               \
        }                                                                                      \
        bsums_buf[g] = s;                                                                      \
    }                                                                                          \
                                                                                               \
    size_t r = row_begin;                                                                      \
    for (; r + 4 <= row_end; r += 4) {                                                         \
        const BlockQ6_K *row0 = weights + (r + 0) * nb;                                        \
        const BlockQ6_K *row1 = weights + (r + 1) * nb;                                        \
        const BlockQ6_K *row2 = weights + (r + 2) * nb;                                        \
        const BlockQ6_K *row3 = weights + (r + 3) * nb;                                        \
        if (r + 8 < row_end) {                                                                 \
            _mm_prefetch(reinterpret_cast<const char *>(weights + (r + 8) * nb), _MM_HINT_T0); \
            _mm_prefetch(reinterpret_cast<const char *>(weights + (r + 10) * nb), _MM_HINT_T0);\
        }                                                                                      \
                                                                                               \
        float sum0 = 0.0f;                                                                     \
        float sum1 = 0.0f;                                                                     \
        float sum2 = 0.0f;                                                                     \
        float sum3 = 0.0f;                                                                     \
                                                                                               \
        for (size_t i = 0; i < nb; ++i) {                                                      \
            const float dx = act.group_scales.data()[i];                                       \
            const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;                              \
            const int16_t *bs = bsums_buf + i * 16;                                            \
                                                                                               \
            int32_t bs_acc0 = 0;                                                               \
            int32_t bs_acc1 = 0;                                                               \
            int32_t bs_acc2 = 0;                                                               \
            int32_t bs_acc3 = 0;                                                               \
            for (int n = 0; n < 2; ++n) {                                                      \
                const __m512i x_0 = _mm512_load_si512(xq + 0);                                 \
                const __m512i x_1 = _mm512_load_si512(xq + 64);                                \
                const __m128i bs4_0 =                                                          \
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(bs + 0));                \
                const __m128i bs4_1 =                                                          \
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(bs + 4));                \
                                                                                               \
                bs_acc0 += q6kHalfBlockDot##SUFFIX(                                            \
                    row0[i].ql + n * 64, row0[i].qh + n * 32, row0[i].scales + n * 8,          \
                    x_0, x_1, m0f, m03_256, perm_lo, perm_hi, bs4_0, bs4_1);                   \
                bs_acc1 += q6kHalfBlockDot##SUFFIX(                                            \
                    row1[i].ql + n * 64, row1[i].qh + n * 32, row1[i].scales + n * 8,          \
                    x_0, x_1, m0f, m03_256, perm_lo, perm_hi, bs4_0, bs4_1);                   \
                bs_acc2 += q6kHalfBlockDot##SUFFIX(                                            \
                    row2[i].ql + n * 64, row2[i].qh + n * 32, row2[i].scales + n * 8,          \
                    x_0, x_1, m0f, m03_256, perm_lo, perm_hi, bs4_0, bs4_1);                   \
                bs_acc3 += q6kHalfBlockDot##SUFFIX(                                            \
                    row3[i].ql + n * 64, row3[i].qh + n * 32, row3[i].scales + n * 8,          \
                    x_0, x_1, m0f, m03_256, perm_lo, perm_hi, bs4_0, bs4_1);                   \
                                                                                               \
                xq += 128;                                                                     \
                bs += 8;                                                                       \
            }                                                                                  \
            sum0 += fp16ToFp32(row0[i].d_f16) * dx * static_cast<float>(bs_acc0);              \
            sum1 += fp16ToFp32(row1[i].d_f16) * dx * static_cast<float>(bs_acc1);              \
            sum2 += fp16ToFp32(row2[i].d_f16) * dx * static_cast<float>(bs_acc2);              \
            sum3 += fp16ToFp32(row3[i].d_f16) * dx * static_cast<float>(bs_acc3);              \
        }                                                                                      \
        y[r + 0] = sum0;                                                                       \
        y[r + 1] = sum1;                                                                       \
        y[r + 2] = sum2;                                                                       \
        y[r + 3] = sum3;                                                                       \
    }                                                                                          \
                                                                                               \
    for (; r < row_end; ++r) {                                                                 \
        const BlockQ6_K *row = weights + r * nb;                                               \
        float sumf = 0.0f;                                                                     \
        for (size_t i = 0; i < nb; ++i) {                                                      \
            const float dx = act.group_scales.data()[i];                                       \
            const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;                              \
            const int16_t *bs = bsums_buf + i * 16;                                            \
                                                                                               \
            int32_t block_sum = 0;                                                             \
            for (int n = 0; n < 2; ++n) {                                                      \
                const __m512i x_0 = _mm512_load_si512(xq + 0);                                 \
                const __m512i x_1 = _mm512_load_si512(xq + 64);                                \
                const __m128i bs4_0 =                                                          \
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(bs + 0));                \
                const __m128i bs4_1 =                                                          \
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(bs + 4));                \
                                                                                               \
                block_sum += q6kHalfBlockDot##SUFFIX(                                          \
                    row[i].ql + n * 64, row[i].qh + n * 32, row[i].scales + n * 8,             \
                    x_0, x_1, m0f, m03_256, perm_lo, perm_hi, bs4_0, bs4_1);                   \
                xq += 128;                                                                     \
                bs += 8;                                                                       \
            }                                                                                  \
            sumf += fp16ToFp32(row[i].d_f16) * dx * static_cast<float>(block_sum);             \
        }                                                                                      \
        y[r] = sumf;                                                                           \
    }                                                                                          \
}                                                                                              \
                                                                                               \
__attribute__((always_inline, target(TARGET_STR)))                                             \
inline int32_t repackedQ6KBlockDot##SUFFIX(const uint8_t *blk_qs,                              \
                                           const int8_t *sc,                                   \
                                           const __m512i &x0,                                  \
                                           const __m512i &x1,                                  \
                                           const __m512i &x2,                                  \
                                           const __m512i &x3,                                  \
                                           const __m512i &m0f,                                 \
                                           const __m512i &m30,                                 \
                                           const __m512i &m0c,                                 \
                                           const __m512i &mc0,                                 \
                                           const __m512i &perm_lo,                             \
                                           const __m512i &perm_hi,                             \
                                           const __m256i &bs_vec) {                            \
    const __m512i ql0 = _mm512_load_si512(blk_qs + 0);                                         \
    const __m512i ql1 = _mm512_load_si512(blk_qs + 64);                                        \
    const __m512i qh = _mm512_load_si512(blk_qs + 128);                                        \
                                                                                               \
    const __m512i u0 = _mm512_or_si512(_mm512_and_si512(ql0, m0f),                             \
                                       _mm512_slli_epi16(_mm512_and_si512(qh, _mm512_set1_epi8(0x03)), 4)); \
    const __m512i u1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql0, 4), m0f),       \
                                       _mm512_slli_epi16(_mm512_and_si512(qh, m0c), 2));       \
    const __m512i u2 = _mm512_or_si512(_mm512_and_si512(ql1, m0f),                             \
                                       _mm512_and_si512(qh, m30));                             \
    const __m512i u3 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql1, 4), m0f),       \
                                       _mm512_srli_epi16(_mm512_and_si512(qh, mc0), 2));       \
                                                                                               \
    const __m512i d0 = DPBUSD_FN(_mm512_setzero_si512(), u0, x0);                              \
    const __m512i d1 = DPBUSD_FN(_mm512_setzero_si512(), u1, x1);                              \
    const __m512i d2 = DPBUSD_FN(_mm512_setzero_si512(), u2, x2);                              \
    const __m512i d3 = DPBUSD_FN(_mm512_setzero_si512(), u3, x3);                              \
                                                                                               \
    const __m128i sc_raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sc));           \
    const __m512i sc_lo8 = _mm512_castsi256_si512(_mm256_cvtepi8_epi32(sc_raw16));             \
    const __m512i sc_hi8 =                                                                     \
        _mm512_castsi256_si512(_mm256_cvtepi8_epi32(_mm_srli_si128(sc_raw16, 8)));             \
                                                                                               \
    const __m512i w0 = _mm512_permutexvar_epi32(perm_lo, sc_lo8);                              \
    const __m512i w1 = _mm512_permutexvar_epi32(perm_hi, sc_lo8);                              \
    const __m512i w2 = _mm512_permutexvar_epi32(perm_lo, sc_hi8);                              \
    const __m512i w3 = _mm512_permutexvar_epi32(perm_hi, sc_hi8);                              \
                                                                                               \
    const __m512i s01 =                                                                        \
        _mm512_add_epi32(_mm512_mullo_epi32(d0, w0), _mm512_mullo_epi32(d1, w1));              \
    const __m512i s23 =                                                                        \
        _mm512_add_epi32(_mm512_mullo_epi32(d2, w2), _mm512_mullo_epi32(d3, w3));              \
    const int32_t sum_u = _mm512_reduce_add_epi32(_mm512_add_epi32(s01, s23));                 \
                                                                                               \
    const __m256i sc_16 = _mm256_cvtepi8_epi16(sc_raw16);                                      \
    const __m256i sb_32 = _mm256_madd_epi16(sc_16, bs_vec);                                    \
    const __m128i sb_128 =                                                                     \
        _mm_add_epi32(_mm256_castsi256_si128(sb_32), _mm256_extracti128_si256(sb_32, 1));      \
    const __m128i sb_64 = _mm_add_epi32(sb_128, _mm_unpackhi_epi64(sb_128, sb_128));           \
    const int32_t sum_sc_bs = _mm_cvtsi128_si32(sb_64) + _mm_extract_epi32(sb_64, 1);          \
                                                                                               \
    return sum_u - 32 * sum_sc_bs;                                                             \
}                                                                                              \
                                                                                               \
__attribute__((target(TARGET_STR)))                                                            \
void gemvRepackedQ6KRange##SUFFIX(const RepackedQ6_KMatrix &w,                                 \
                                   const QuantizedActivation &act,                             \
                                   const int16_t *bsums_buf,                                   \
                                   float *y,                                                   \
                                   size_t row_begin,                                           \
                                   size_t row_end) {                                           \
    const size_t nb = w.blocks_per_row;                                                        \
    const __m512i m0f = _mm512_set1_epi8(0x0F);                                                \
    const __m512i m0c = _mm512_set1_epi8(0x0C);                                                \
    const __m512i m30 = _mm512_set1_epi8(0x30);                                                \
    const __m512i mc0 = _mm512_set1_epi8(static_cast<char>(0xC0));                             \
    const __m512i perm_lo = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3); \
    const __m512i perm_hi = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7); \
                                                                                               \
    const size_t r_qbytes = nb * 192;                                                          \
    size_t r = row_begin;                                                                      \
    for (; r + 4 <= row_end; r += 4) {                                                         \
        const uint8_t *q0 = w.packed_qs.data() + (r + 0) * r_qbytes;                           \
        const uint8_t *q1 = w.packed_qs.data() + (r + 1) * r_qbytes;                           \
        const uint8_t *q2 = w.packed_qs.data() + (r + 2) * r_qbytes;                           \
        const uint8_t *q3 = w.packed_qs.data() + (r + 3) * r_qbytes;                           \
                                                                                               \
        const float *d0 = w.block_scales.data() + (r + 0) * nb;                                \
        const float *d1 = w.block_scales.data() + (r + 1) * nb;                                \
        const float *d2 = w.block_scales.data() + (r + 2) * nb;                                \
        const float *d3 = w.block_scales.data() + (r + 3) * nb;                                \
                                                                                               \
        const int8_t *s0 = w.sub_scales.data() + (r + 0) * nb * 16;                            \
        const int8_t *s1 = w.sub_scales.data() + (r + 1) * nb * 16;                            \
        const int8_t *s2 = w.sub_scales.data() + (r + 2) * nb * 16;                            \
        const int8_t *s3 = w.sub_scales.data() + (r + 3) * nb * 16;                            \
                                                                                               \
        if (r + 8 < row_end) {                                                                 \
            _mm_prefetch(reinterpret_cast<const char *>(w.packed_qs.data() + (r + 8) * r_qbytes),  \
                         _MM_HINT_T0);                                                         \
            _mm_prefetch(reinterpret_cast<const char *>(w.packed_qs.data() + (r + 10) * r_qbytes), \
                         _MM_HINT_T0);                                                         \
        }                                                                                      \
                                                                                               \
        float sum0 = 0.0f;                                                                     \
        float sum1 = 0.0f;                                                                     \
        float sum2 = 0.0f;                                                                     \
        float sum3 = 0.0f;                                                                     \
                                                                                               \
        for (size_t i = 0; i < nb; ++i) {                                                      \
            const float dx = act.group_scales.data()[i];                                       \
            const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;                              \
            const __m512i x0 = _mm512_load_si512(xq + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xq + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xq + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xq + 192);                                    \
            const __m256i bs_vec =                                                             \
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bsums_buf + i * 16));     \
                                                                                               \
            const int32_t dot0 = repackedQ6KBlockDot##SUFFIX(                                  \
                q0 + i * 192, s0 + i * 16, x0, x1, x2, x3,                                     \
                m0f, m30, m0c, mc0, perm_lo, perm_hi, bs_vec);                                 \
            const int32_t dot1 = repackedQ6KBlockDot##SUFFIX(                                  \
                q1 + i * 192, s1 + i * 16, x0, x1, x2, x3,                                     \
                m0f, m30, m0c, mc0, perm_lo, perm_hi, bs_vec);                                 \
            const int32_t dot2 = repackedQ6KBlockDot##SUFFIX(                                  \
                q2 + i * 192, s2 + i * 16, x0, x1, x2, x3,                                     \
                m0f, m30, m0c, mc0, perm_lo, perm_hi, bs_vec);                                 \
            const int32_t dot3 = repackedQ6KBlockDot##SUFFIX(                                  \
                q3 + i * 192, s3 + i * 16, x0, x1, x2, x3,                                     \
                m0f, m30, m0c, mc0, perm_lo, perm_hi, bs_vec);                                 \
                                                                                               \
            sum0 += d0[i] * dx * static_cast<float>(dot0);                                     \
            sum1 += d1[i] * dx * static_cast<float>(dot1);                                     \
            sum2 += d2[i] * dx * static_cast<float>(dot2);                                     \
            sum3 += d3[i] * dx * static_cast<float>(dot3);                                     \
        }                                                                                      \
        y[r + 0] = sum0;                                                                       \
        y[r + 1] = sum1;                                                                       \
        y[r + 2] = sum2;                                                                       \
        y[r + 3] = sum3;                                                                       \
    }                                                                                          \
                                                                                               \
    for (; r < row_end; ++r) {                                                                 \
        const uint8_t *qr = w.packed_qs.data() + r * r_qbytes;                                 \
        const float *dr = w.block_scales.data() + r * nb;                                      \
        const int8_t *sr = w.sub_scales.data() + r * nb * 16;                                  \
        float sumf = 0.0f;                                                                     \
        for (size_t i = 0; i < nb; ++i) {                                                      \
            const float dx = act.group_scales.data()[i];                                       \
            const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;                              \
            const __m512i x0 = _mm512_load_si512(xq + 0);                                      \
            const __m512i x1 = _mm512_load_si512(xq + 64);                                     \
            const __m512i x2 = _mm512_load_si512(xq + 128);                                    \
            const __m512i x3 = _mm512_load_si512(xq + 192);                                    \
            const __m256i bs_vec =                                                             \
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bsums_buf + i * 16));     \
            const int32_t dot = repackedQ6KBlockDot##SUFFIX(                                   \
                qr + i * 192, sr + i * 16, x0, x1, x2, x3,                                     \
                m0f, m30, m0c, mc0, perm_lo, perm_hi, bs_vec);                                 \
            sumf += dr[i] * dx * static_cast<float>(dot);                                      \
        }                                                                                      \
        y[r] = sumf;                                                                           \
    }                                                                                          \
}

SHADOWBAR_DEFINE_Q6_GEMV_AVX512(Avx512Vnni, "avx512f,avx512bw,avx512vl,avx512vnni", dpbusdQ6Vnni)
SHADOWBAR_DEFINE_Q6_GEMV_AVX512(Avx512Bw, "avx512f,avx512bw,avx512vl", dpbusdQ6Bw)
#undef SHADOWBAR_DEFINE_Q6_GEMV_AVX512
#endif

void gemvRepackedQ6KRangeScalar(const RepackedQ6_KMatrix &w,
                                 const QuantizedActivation &act,
                                 float *y,
                                 size_t row_begin,
                                 size_t row_end) {
    const size_t nb = w.blocks_per_row;
    const size_t r_qbytes = nb * 192;
    for (size_t r = row_begin; r < row_end; ++r) {
        const uint8_t *qr = w.packed_qs.data() + r * r_qbytes;
        const float *dr = w.block_scales.data() + r * nb;
        const int8_t *sr = w.sub_scales.data() + r * nb * 16;
        float sumf = 0.0f;
        for (size_t i = 0; i < nb; ++i) {
            const uint8_t *blk = qr + i * 192;
            const int8_t *sc = sr + i * 16;
            const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;
            int32_t bsum = 0;
            for (int k = 0; k < 64; ++k) {
                const uint8_t h = blk[128 + k];
                const int8_t q0 = static_cast<int8_t>(((blk[k] & 0x0Fu) | ((h & 0x03u) << 4)) - 32);
                const int8_t q1 = static_cast<int8_t>(((blk[k] >> 4) | (((h >> 2) & 0x03u) << 4)) - 32);
                const int8_t q2 = static_cast<int8_t>(((blk[64 + k] & 0x0Fu) | (((h >> 4) & 0x03u) << 4)) - 32);
                const int8_t q3 = static_cast<int8_t>(((blk[64 + k] >> 4) | (((h >> 6) & 0x03u) << 4)) - 32);
                bsum += static_cast<int32_t>(sc[k / 16]) * q0 * xq[k];
                bsum += static_cast<int32_t>(sc[4 + k / 16]) * q1 * xq[64 + k];
                bsum += static_cast<int32_t>(sc[8 + k / 16]) * q2 * xq[128 + k];
                bsum += static_cast<int32_t>(sc[12 + k / 16]) * q3 * xq[192 + k];
            }
            sumf += dr[i] * act.group_scales.data()[i] * static_cast<float>(bsum);
        }
        y[r] = sumf;
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl")))
inline __m128i q6kHsum4Epi32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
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
    return _mm_hadd_epi32(_mm_hadd_epi32(c0, c1), _mm_hadd_epi32(c2, c3));
}

__attribute__((always_inline, target("avx2")))
inline __m128i q6kHsum4Madd256(__m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    const __m128i d0 = _mm_add_epi32(_mm256_castsi256_si128(s0),
                                     _mm256_extracti128_si256(s0, 1));
    const __m128i d1 = _mm_add_epi32(_mm256_castsi256_si128(s1),
                                     _mm256_extracti128_si256(s1, 1));
    const __m128i d2 = _mm_add_epi32(_mm256_castsi256_si128(s2),
                                     _mm256_extracti128_si256(s2, 1));
    const __m128i d3 = _mm_add_epi32(_mm256_castsi256_si128(s3),
                                     _mm256_extracti128_si256(s3, 1));
    return _mm_hadd_epi32(_mm_hadd_epi32(d0, d1), _mm_hadd_epi32(d2, d3));
}

#define SHADOWBAR_DEFINE_Q6_GEMM_AVX512(SUFFIX, TARGET_STR, DPBUSD_FN)                         \
__attribute__((always_inline, target(TARGET_STR)))                                             \
inline __m512i q6kBlockWeightedU##SUFFIX(const int8_t *xq,                                     \
                                         const __m512i &u0,                                    \
                                         const __m512i &u1,                                    \
                                         const __m512i &u2,                                    \
                                         const __m512i &u3,                                    \
                                         const __m512i &w0,                                    \
                                         const __m512i &w1,                                    \
                                         const __m512i &w2,                                    \
                                         const __m512i &w3) {                                  \
    const __m512i d0 = DPBUSD_FN(_mm512_setzero_si512(), u0, _mm512_load_si512(xq + 0));       \
    const __m512i d1 = DPBUSD_FN(_mm512_setzero_si512(), u1, _mm512_load_si512(xq + 64));      \
    const __m512i d2 = DPBUSD_FN(_mm512_setzero_si512(), u2, _mm512_load_si512(xq + 128));     \
    const __m512i d3 = DPBUSD_FN(_mm512_setzero_si512(), u3, _mm512_load_si512(xq + 192));     \
    const __m512i s01 =                                                                        \
        _mm512_add_epi32(_mm512_mullo_epi32(d0, w0), _mm512_mullo_epi32(d1, w1));              \
    const __m512i s23 =                                                                        \
        _mm512_add_epi32(_mm512_mullo_epi32(d2, w2), _mm512_mullo_epi32(d3, w3));              \
    return _mm512_add_epi32(s01, s23);                                                         \
}                                                                                              \
                                                                                               \
__attribute__((target(TARGET_STR)))                                                            \
void gemmRepackedQ6KRange##SUFFIX(const RepackedQ6_KMatrix &w,                                 \
                                   const QuantizedActivation *acts,                            \
                                   const int16_t *all_bsums,                                   \
                                   size_t bsum_stride,                                         \
                                   size_t n_tokens,                                            \
                                   float *out,                                                 \
                                   size_t out_stride,                                          \
                                   size_t row_begin,                                           \
                                   size_t row_end) {                                           \
    const size_t nb = w.blocks_per_row;                                                        \
    const __m512i m0f = _mm512_set1_epi8(0x0F);                                                \
    const __m512i m03 = _mm512_set1_epi8(0x03);                                                \
    const __m512i m0c = _mm512_set1_epi8(0x0C);                                                \
    const __m512i m30 = _mm512_set1_epi8(0x30);                                                \
    const __m512i mc0 = _mm512_set1_epi8(static_cast<char>(0xC0));                             \
    const __m512i perm_lo = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3); \
    const __m512i perm_hi = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7); \
    const __m128i k32 = _mm_set1_epi32(32);                                                    \
                                                                                               \
    constexpr size_t kMaxB = 32;                                                               \
    const size_t r_qbytes = nb * 192;                                                          \
                                                                                               \
    for (size_t tb = 0; tb < n_tokens; tb += kMaxB) {                                          \
        const size_t b_cnt = std::min(kMaxB, n_tokens - tb);                                   \
        const int16_t *bsums_base = all_bsums + tb * bsum_stride;                              \
                                                                                               \
        for (size_t r = row_begin; r < row_end; ++r) {                                         \
            const uint8_t *qr = w.packed_qs.data() + r * r_qbytes;                             \
            const float *dr = w.block_scales.data() + r * nb;                                  \
            const int8_t *sr = w.sub_scales.data() + r * nb * 16;                              \
            alignas(16) float acc[kMaxB] = {};                                                 \
            for (size_t i = 0; i < nb; ++i) {                                                  \
                const uint8_t *blk_qs = qr + i * 192;                                          \
                if (r + 2 < row_end) {                                                         \
                    _mm_prefetch(reinterpret_cast<const char *>(blk_qs + 2 * r_qbytes),        \
                                 _MM_HINT_T0);                                                 \
                    _mm_prefetch(reinterpret_cast<const char *>(blk_qs + 2 * r_qbytes + 64),   \
                                 _MM_HINT_T0);                                                 \
                    _mm_prefetch(reinterpret_cast<const char *>(blk_qs + 2 * r_qbytes + 128),  \
                                 _MM_HINT_T0);                                                 \
                }                                                                              \
                const int8_t *sc = sr + i * 16;                                                \
                const __m512i ql0 = _mm512_load_si512(blk_qs + 0);                             \
                const __m512i ql1 = _mm512_load_si512(blk_qs + 64);                            \
                const __m512i qh = _mm512_load_si512(blk_qs + 128);                            \
                                                                                               \
                const __m512i u0 = _mm512_or_si512(                                            \
                    _mm512_and_si512(ql0, m0f),                                                \
                    _mm512_slli_epi16(_mm512_and_si512(qh, m03), 4));                          \
                const __m512i u1 = _mm512_or_si512(                                            \
                    _mm512_and_si512(_mm512_srli_epi16(ql0, 4), m0f),                          \
                    _mm512_slli_epi16(_mm512_and_si512(qh, m0c), 2));                          \
                const __m512i u2 = _mm512_or_si512(                                            \
                    _mm512_and_si512(ql1, m0f),                                                \
                    _mm512_and_si512(qh, m30));                                                \
                const __m512i u3 = _mm512_or_si512(                                            \
                    _mm512_and_si512(_mm512_srli_epi16(ql1, 4), m0f),                          \
                    _mm512_srli_epi16(_mm512_and_si512(qh, mc0), 2));                          \
                                                                                               \
                const __m128i sc_raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sc)); \
                const __m512i sc_lo8 = _mm512_castsi256_si512(_mm256_cvtepi8_epi32(sc_raw16)); \
                const __m512i sc_hi8 = _mm512_castsi256_si512(                                 \
                    _mm256_cvtepi8_epi32(_mm_srli_si128(sc_raw16, 8)));                        \
                const __m512i w0 = _mm512_permutexvar_epi32(perm_lo, sc_lo8);                  \
                const __m512i w1 = _mm512_permutexvar_epi32(perm_hi, sc_lo8);                  \
                const __m512i w2 = _mm512_permutexvar_epi32(perm_lo, sc_hi8);                  \
                const __m512i w3 = _mm512_permutexvar_epi32(perm_hi, sc_hi8);                  \
                const __m256i sc_16 = _mm256_cvtepi8_epi16(sc_raw16);                          \
                const float d_block = dr[i];                                                   \
                                                                                               \
                size_t k = 0;                                                                  \
                for (; k + 4 <= b_cnt; k += 4) {                                               \
                    const size_t xoff = i * kQ6_KBlockSize;                                    \
                    const __m128i su4 = q6kHsum4Epi32(                                         \
                        q6kBlockWeightedU##SUFFIX(acts[tb + k + 0].q.data() + xoff, u0, u1, u2, u3, w0, w1, w2, w3), \
                        q6kBlockWeightedU##SUFFIX(acts[tb + k + 1].q.data() + xoff, u0, u1, u2, u3, w0, w1, w2, w3), \
                        q6kBlockWeightedU##SUFFIX(acts[tb + k + 2].q.data() + xoff, u0, u1, u2, u3, w0, w1, w2, w3), \
                        q6kBlockWeightedU##SUFFIX(acts[tb + k + 3].q.data() + xoff, u0, u1, u2, u3, w0, w1, w2, w3)); \
                    const __m128i sb4 = q6kHsum4Madd256(                                      \
                        _mm256_madd_epi16(sc_16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bsums_base + (k + 0) * bsum_stride + i * 16))), \
                        _mm256_madd_epi16(sc_16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bsums_base + (k + 1) * bsum_stride + i * 16))), \
                        _mm256_madd_epi16(sc_16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bsums_base + (k + 2) * bsum_stride + i * 16))), \
                        _mm256_madd_epi16(sc_16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bsums_base + (k + 3) * bsum_stride + i * 16)))); \
                    const __m128i dot4 = _mm_sub_epi32(su4, _mm_mullo_epi32(k32, sb4));        \
                    const __m128 dx4 = _mm_set_ps(                                             \
                        acts[tb + k + 3].group_scales.data()[i] * d_block,                     \
                        acts[tb + k + 2].group_scales.data()[i] * d_block,                     \
                        acts[tb + k + 1].group_scales.data()[i] * d_block,                     \
                        acts[tb + k + 0].group_scales.data()[i] * d_block);                    \
                    _mm_store_ps(                                                              \
                        acc + k,                                                               \
                        _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(dot4), dx4), _mm_load_ps(acc + k))); \
                }                                                                              \
                for (; k < b_cnt; ++k) {                                                       \
                    const QuantizedActivation &act = acts[tb + k];                             \
                    const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;                      \
                    const int32_t sum_u = _mm512_reduce_add_epi32(                             \
                        q6kBlockWeightedU##SUFFIX(xq, u0, u1, u2, u3, w0, w1, w2, w3));        \
                                                                                               \
                    const __m256i bs_vec = _mm256_loadu_si256(                                 \
                        reinterpret_cast<const __m256i *>(bsums_base + k * bsum_stride + i * 16)); \
                    const __m256i sb_32 = _mm256_madd_epi16(sc_16, bs_vec);                    \
                    const __m128i sb_128 = _mm_add_epi32(                                      \
                        _mm256_castsi256_si128(sb_32), _mm256_extracti128_si256(sb_32, 1));    \
                    const __m128i sb_64 = _mm_add_epi32(sb_128, _mm_unpackhi_epi64(sb_128, sb_128)); \
                    const int32_t sum_sc_bs =                                                  \
                        _mm_cvtsi128_si32(sb_64) + _mm_extract_epi32(sb_64, 1);              \
                                                                                               \
                    const int32_t dot = sum_u - 32 * sum_sc_bs;                                \
                    acc[k] += d_block * act.group_scales.data()[i] * static_cast<float>(dot);  \
                }                                                                              \
            }                                                                                  \
            for (size_t k = 0; k < b_cnt; ++k) {                                               \
                out[(tb + k) * out_stride + r] = acc[k];                                       \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
}

SHADOWBAR_DEFINE_Q6_GEMM_AVX512(Avx512Vnni, "avx512f,avx512bw,avx512vl,avx512vnni", dpbusdQ6Vnni)
SHADOWBAR_DEFINE_Q6_GEMM_AVX512(Avx512Bw, "avx512f,avx512bw,avx512vl", dpbusdQ6Bw)
#undef SHADOWBAR_DEFINE_Q6_GEMM_AVX512
#endif

void gemmRepackedQ6KRangeScalar(const RepackedQ6_KMatrix &w,
                                 const QuantizedActivation *acts,
                                 size_t n_tokens,
                                 float *out,
                                 size_t out_stride,
                                 size_t row_begin,
                                 size_t row_end) {
    const size_t nb = w.blocks_per_row;
    const size_t r_qbytes = nb * 192;
    for (size_t r = row_begin; r < row_end; ++r) {
        const uint8_t *qr = w.packed_qs.data() + r * r_qbytes;
        const float *dr = w.block_scales.data() + r * nb;
        const int8_t *sr = w.sub_scales.data() + r * nb * 16;
        for (size_t k = 0; k < n_tokens; ++k) {
            const QuantizedActivation &act = acts[k];
            float sumf = 0.0f;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t *blk = qr + i * 192;
                const int8_t *sc = sr + i * 16;
                const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;
                int32_t bsum = 0;
                for (int j = 0; j < 64; ++j) {
                    const uint8_t h = blk[128 + j];
                    const int8_t q0 = static_cast<int8_t>(((blk[j] & 0x0Fu) | ((h & 0x03u) << 4)) - 32);
                    const int8_t q1 = static_cast<int8_t>(((blk[j] >> 4) | (((h >> 2) & 0x03u) << 4)) - 32);
                    const int8_t q2 = static_cast<int8_t>(((blk[64 + j] & 0x0Fu) | (((h >> 4) & 0x03u) << 4)) - 32);
                    const int8_t q3 = static_cast<int8_t>(((blk[64 + j] >> 4) | (((h >> 6) & 0x03u) << 4)) - 32);
                    bsum += static_cast<int32_t>(sc[j / 16]) * q0 * xq[j];
                    bsum += static_cast<int32_t>(sc[4 + j / 16]) * q1 * xq[64 + j];
                    bsum += static_cast<int32_t>(sc[8 + j / 16]) * q2 * xq[128 + j];
                    bsum += static_cast<int32_t>(sc[12 + j / 16]) * q3 * xq[192 + j];
                }
                sumf += dr[i] * act.group_scales.data()[i] * static_cast<float>(bsum);
            }
            out[k * out_stride + r] = sumf;
        }
    }
}

bool hasAvx512VnniQ6K() {
    static const bool hw = []() {
        const CpuCapabilities c = detectCpuCapabilities();
        return c.avx512f && c.avx512bw && c.avx512vl && c.avx512vnni;
    }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::Bw) return false;
    return hw;
}

bool hasAvx512BwQ6K() {
    static const bool hw = []() {
        const CpuCapabilities c = detectCpuCapabilities();
        return c.avx512f && c.avx512bw && c.avx512vl;
    }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::Vnni) return false;
    return hw;
}

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
bool hasArmI8mmQ6K() {
    static const bool hw = []() { return detectCpuCapabilities().arm_i8mm; }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::ArmDotProd || l == IsaLevel::ArmNeon) return false;
    return hw;
}

bool hasArmDotProdQ6K() {
    static const bool hw = []() { return detectCpuCapabilities().arm_dotprod; }();
    const IsaLevel l = isaLevel();
    if (l == IsaLevel::Scalar || l == IsaLevel::ArmNeon) return false;
    return hw;
}

bool hasArmNeonQ6K() {
    static const bool hw = []() { return detectCpuCapabilities().neon; }();
    return hw && isaLevel() != IsaLevel::Scalar;
}

#  if defined(__clang__)
#    define SHADOWBAR_Q6_DOTPROD_ATTR __attribute__((always_inline, target("dotprod")))
#    define SHADOWBAR_Q6_I8MM_ATTR __attribute__((always_inline, target("i8mm")))
#    define SHADOWBAR_Q6_DOTPROD_FN __attribute__((target("dotprod")))
#    define SHADOWBAR_Q6_I8MM_FN __attribute__((target("i8mm")))
#  else
#    define SHADOWBAR_Q6_DOTPROD_ATTR __attribute__((always_inline, target("+dotprod")))
#    define SHADOWBAR_Q6_I8MM_ATTR __attribute__((always_inline, target("+i8mm")))
#    define SHADOWBAR_Q6_DOTPROD_FN __attribute__((target("+dotprod")))
#    define SHADOWBAR_Q6_I8MM_FN __attribute__((target("+i8mm")))
#  endif

__attribute__((always_inline))
inline int32_t dot16Q6Neon(uint8x16_t u, int8x16_t x) {
    const int8x16_t us = vreinterpretq_s8_u8(u);
    int16x8_t prod = vmull_s8(vget_low_s8(us), vget_low_s8(x));
    prod = vmlal_high_s8(prod, us, x);
    return vaddvq_s32(vpaddlq_s16(prod));
}

SHADOWBAR_Q6_DOTPROD_ATTR
inline int32_t dot16Q6DotProd(uint8x16_t u, int8x16_t x) {
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(u), x));
}

SHADOWBAR_Q6_I8MM_ATTR
inline int32_t dot16Q6I8mm(uint8x16_t u, int8x16_t x) {
    return vaddvq_s32(vusdotq_s32(vdupq_n_s32(0), u, x));
}

#define SHADOWBAR_DEFINE_Q6_ARM_KERNELS(SUFFIX, FN_ATTR, DOT_FN)                              \
    FN_ATTR void gemvRepackedQ6KRange##SUFFIX(const RepackedQ6_KMatrix &w,                    \
                                              const QuantizedActivation &act,                 \
                                              const int16_t *bsums,                           \
                                              float *y,                                       \
                                              size_t row_begin,                               \
                                              size_t row_end) {                               \
        const size_t nb = w.blocks_per_row;                                                   \
        const size_t r_qbytes = nb * 192;                                                     \
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);                                          \
        const uint8x16_t mask03 = vdupq_n_u8(0x03u);                                          \
        for (size_t r = row_begin; r < row_end; ++r) {                                        \
            const uint8_t *qr = w.packed_qs.data() + r * r_qbytes;                            \
            const float *dr = w.block_scales.data() + r * nb;                                 \
            const int8_t *sr = w.sub_scales.data() + r * nb * 16;                             \
            float sumf = 0.0f;                                                                \
            for (size_t i = 0; i < nb; ++i) {                                                 \
                const uint8_t *blk = qr + i * 192;                                            \
                const int8_t *sc = sr + i * 16;                                               \
                const int8_t *xq = act.q.data() + i * kQ6_KBlockSize;                         \
                const int16_t *bs = bsums + i * 16;                                           \
                int32_t bsum = 0;                                                             \
                for (int s = 0; s < 4; ++s) {                                                 \
                    const int j = s * 16;                                                     \
                    const uint8x16_t ql0 = vld1q_u8(blk + j);                                 \
                    const uint8x16_t ql1 = vld1q_u8(blk + 64 + j);                            \
                    const uint8x16_t qh = vld1q_u8(blk + 128 + j);                            \
                    const uint8x16_t u0 = vorrq_u8(vandq_u8(ql0, mask0f),                     \
                                                   vshlq_n_u8(vandq_u8(qh, mask03), 4));      \
                    const uint8x16_t u1 = vorrq_u8(vshrq_n_u8(ql0, 4),                        \
                                                   vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 2), mask03), 4)); \
                    const uint8x16_t u2 = vorrq_u8(vandq_u8(ql1, mask0f),                     \
                                                   vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 4), mask03), 4)); \
                    const uint8x16_t u3 = vorrq_u8(vshrq_n_u8(ql1, 4),                        \
                                                   vshlq_n_u8(vshrq_n_u8(qh, 6), 4));         \
                    const int32_t d0 = DOT_FN(u0, vld1q_s8(xq + j)) - 32 * bs[0 + s];         \
                    const int32_t d1 = DOT_FN(u1, vld1q_s8(xq + 64 + j)) - 32 * bs[4 + s];    \
                    const int32_t d2 = DOT_FN(u2, vld1q_s8(xq + 128 + j)) - 32 * bs[8 + s];   \
                    const int32_t d3 = DOT_FN(u3, vld1q_s8(xq + 192 + j)) - 32 * bs[12 + s];  \
                    bsum += static_cast<int32_t>(sc[0 + s]) * d0;                             \
                    bsum += static_cast<int32_t>(sc[4 + s]) * d1;                             \
                    bsum += static_cast<int32_t>(sc[8 + s]) * d2;                             \
                    bsum += static_cast<int32_t>(sc[12 + s]) * d3;                            \
                }                                                                             \
                sumf += dr[i] * act.group_scales.data()[i] * static_cast<float>(bsum);        \
            }                                                                                 \
            y[r] = sumf;                                                                      \
        }                                                                                     \
    }                                                                                         \
    FN_ATTR void gemmRepackedQ6KRange##SUFFIX(const RepackedQ6_KMatrix &w,                    \
                                              const QuantizedActivation *acts,                \
                                              const int16_t *all_bsums,                       \
                                              size_t total_sub16,                             \
                                              size_t n_tokens,                                \
                                              float *out,                                     \
                                              size_t out_stride,                              \
                                              size_t row_begin,                               \
                                              size_t row_end) {                               \
        for (size_t k = 0; k < n_tokens; ++k) {                                               \
            const int16_t *bs = all_bsums + k * total_sub16;                                  \
            const size_t nb = w.blocks_per_row;                                               \
            const size_t r_qbytes = nb * 192;                                                 \
            const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);                                      \
            const uint8x16_t mask03 = vdupq_n_u8(0x03u);                                      \
            for (size_t r = row_begin; r < row_end; ++r) {                                    \
                const uint8_t *qr = w.packed_qs.data() + r * r_qbytes;                        \
                const float *dr = w.block_scales.data() + r * nb;                             \
                const int8_t *sr = w.sub_scales.data() + r * nb * 16;                         \
                float sumf = 0.0f;                                                            \
                for (size_t i = 0; i < nb; ++i) {                                             \
                    const uint8_t *blk = qr + i * 192;                                        \
                    const int8_t *sc = sr + i * 16;                                           \
                    const int8_t *xq = acts[k].q.data() + i * kQ6_KBlockSize;                 \
                    const int16_t *bsi = bs + i * 16;                                         \
                    int32_t bsum = 0;                                                         \
                    for (int s = 0; s < 4; ++s) {                                             \
                        const int j = s * 16;                                                 \
                        const uint8x16_t ql0 = vld1q_u8(blk + j);                             \
                        const uint8x16_t ql1 = vld1q_u8(blk + 64 + j);                        \
                        const uint8x16_t qh = vld1q_u8(blk + 128 + j);                        \
                        const uint8x16_t u0 = vorrq_u8(vandq_u8(ql0, mask0f),                 \
                                                       vshlq_n_u8(vandq_u8(qh, mask03), 4));  \
                        const uint8x16_t u1 = vorrq_u8(vshrq_n_u8(ql0, 4),                    \
                                                       vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 2), mask03), 4)); \
                        const uint8x16_t u2 = vorrq_u8(vandq_u8(ql1, mask0f),                 \
                                                       vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 4), mask03), 4)); \
                        const uint8x16_t u3 = vorrq_u8(vshrq_n_u8(ql1, 4),                    \
                                                       vshlq_n_u8(vshrq_n_u8(qh, 6), 4));     \
                        const int32_t d0 = DOT_FN(u0, vld1q_s8(xq + j)) - 32 * bsi[0 + s];    \
                        const int32_t d1 = DOT_FN(u1, vld1q_s8(xq + 64 + j)) - 32 * bsi[4 + s]; \
                        const int32_t d2 = DOT_FN(u2, vld1q_s8(xq + 128 + j)) - 32 * bsi[8 + s]; \
                        const int32_t d3 = DOT_FN(u3, vld1q_s8(xq + 192 + j)) - 32 * bsi[12 + s]; \
                        bsum += static_cast<int32_t>(sc[0 + s]) * d0;                         \
                        bsum += static_cast<int32_t>(sc[4 + s]) * d1;                         \
                        bsum += static_cast<int32_t>(sc[8 + s]) * d2;                         \
                        bsum += static_cast<int32_t>(sc[12 + s]) * d3;                        \
                    }                                                                         \
                    sumf += dr[i] * acts[k].group_scales.data()[i] * static_cast<float>(bsum); \
                }                                                                             \
                out[k * out_stride + r] = sumf;                                               \
            }                                                                                 \
        }                                                                                     \
    }

SHADOWBAR_DEFINE_Q6_ARM_KERNELS(ArmI8mm, SHADOWBAR_Q6_I8MM_FN, dot16Q6I8mm)
SHADOWBAR_DEFINE_Q6_ARM_KERNELS(ArmDotProd, SHADOWBAR_Q6_DOTPROD_FN, dot16Q6DotProd)
SHADOWBAR_DEFINE_Q6_ARM_KERNELS(ArmNeon, , dot16Q6Neon)
#undef SHADOWBAR_DEFINE_Q6_ARM_KERNELS
#endif

void computeActBsums16(const QuantizedActivation &act, int16_t *out, size_t total_sub16) {
    for (size_t g = 0; g < total_sub16; ++g) {
        const int8_t *xp = act.q.data() + g * 16;
        int16_t s = 0;
        for (int k = 0; k < 16; ++k) {
            s = static_cast<int16_t>(s + xp[k]);
        }
        out[g] = s;
    }
}

} // namespace

void gemvQ6_KQ256(const BlockQ6_K *weights,
                  const QuantizedActivation &act,
                  float *y,
                  size_t n_rows,
                  WorkerPool *pool) {
    assert(act.n_cols % kQ6_KBlockSize == 0);
    auto run_range = [&](size_t begin, size_t end) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
        if (act.n_cols <= 4096) {
            if (hasAvx512VnniQ6K()) {
                gemvQ6KRangeAvx512Vnni(weights, act, y, begin, end);
                return;
            }
            if (hasAvx512BwQ6K()) {
                gemvQ6KRangeAvx512Bw(weights, act, y, begin, end);
                return;
            }
        }
#endif
        gemvQ6KRangeScalar(weights, act, y, begin, end);
    };

    if (pool) {
        pool->parallelFor(n_rows, run_range);
    } else {
        run_range(0, n_rows);
    }
}

bool RepackedQ6_KMatrix::repackFromBlocks(const BlockQ6_K *src,
                                          size_t rows,
                                          size_t cols,
                                          WorkerPool *pool) {
    if (!src || rows == 0 || cols == 0 || (cols % kQ6_KBlockSize) != 0) {
        return false;
    }
    n_rows = rows;
    n_cols = cols;
    blocks_per_row = cols / kQ6_KBlockSize;
    packed_qs.allocate(rows * blocks_per_row * 192);
    block_scales.allocate(rows * blocks_per_row);
    sub_scales.allocate(rows * blocks_per_row * 16);

    auto repack_rows = [&](size_t begin, size_t end) {
        for (size_t r = begin; r < end; ++r) {
            const BlockQ6_K *src_row = src + r * blocks_per_row;
            uint8_t *dst_q = packed_qs.data() + r * blocks_per_row * 192;
            float *dst_d = block_scales.data() + r * blocks_per_row;
            int8_t *dst_sc = sub_scales.data() + r * blocks_per_row * 16;

            for (size_t i = 0; i < blocks_per_row; ++i) {
                const BlockQ6_K &b = src_row[i];
                dst_d[i] = fp16ToFp32(b.d_f16);
                std::memcpy(dst_sc + i * 16, b.scales, 16);

                uint8_t *blk = dst_q + i * 192;
                // Pack 128 bytes of ql ordered as 64B (n=0) + 64B (n=1).
                std::memcpy(blk, b.ql, 128);
                // Pack 64 bytes of qh so byte k holds all 4 quadrants of weight k + 64*q:
                //   bits 1:0 = qh[k]   bits 1:0 (weight k)
                //   bits 3:2 = qh[k]   bits 5:4 (weight 64+k)
                //   bits 5:4 = qh[32+k] bits 1:0 (weight 128+k)
                //   bits 7:6 = qh[32+k] bits 5:4 (weight 192+k)
                // wait: n=0 uses qh[0..31] bits 0..1 (0..31), 2..3 (32..63), 4..5 (64..95), 6..7 (96..127)!
                for (int k = 0; k < 32; ++k) {
                    const uint8_t h0 = b.qh[k];
                    const uint8_t h1 = b.qh[32 + k];
                    const uint8_t p0 = static_cast<uint8_t>(
                        ((h0 >> 0) & 0x03u) |
                        (((h0 >> 4) & 0x03u) << 2) |
                        (((h1 >> 0) & 0x03u) << 4) |
                        (((h1 >> 4) & 0x03u) << 6));
                    const uint8_t p1 = static_cast<uint8_t>(
                        ((h0 >> 2) & 0x03u) |
                        (((h0 >> 6) & 0x03u) << 2) |
                        (((h1 >> 2) & 0x03u) << 4) |
                        (((h1 >> 6) & 0x03u) << 6));
                    blk[128 + k] = p0;
                    blk[128 + 32 + k] = p1;
                }
            }
        }
    };

    if (pool) {
        pool->parallelFor(rows, repack_rows);
    } else {
        repack_rows(0, rows);
    }
    return true;
}

void gemvRepackedQ6_KQ256(const RepackedQ6_KMatrix &w,
                          const QuantizedActivation &act,
                          float *y,
                          WorkerPool *pool) {
    assert(w.n_cols == act.n_cols);
    const size_t total_sub16 = act.n_cols / 16;
    alignas(64) int16_t bsums_buf[4096 / 16];
    if (act.n_cols <= 4096) {
        computeActBsums16(act, bsums_buf, total_sub16);
    }
    auto run_range = [&](size_t begin, size_t end) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
        if (act.n_cols <= 4096) {
            if (hasAvx512VnniQ6K()) {
                gemvRepackedQ6KRangeAvx512Vnni(w, act, bsums_buf, y, begin, end);
                return;
            }
            if (hasAvx512BwQ6K()) {
                gemvRepackedQ6KRangeAvx512Bw(w, act, bsums_buf, y, begin, end);
                return;
            }
        }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        if (act.n_cols <= 4096) {
            if (hasArmI8mmQ6K()) {
                gemvRepackedQ6KRangeArmI8mm(w, act, bsums_buf, y, begin, end);
                return;
            }
            if (hasArmDotProdQ6K()) {
                gemvRepackedQ6KRangeArmDotProd(w, act, bsums_buf, y, begin, end);
                return;
            }
            if (hasArmNeonQ6K()) {
                gemvRepackedQ6KRangeArmNeon(w, act, bsums_buf, y, begin, end);
                return;
            }
        }
#endif
        gemvRepackedQ6KRangeScalar(w, act, y, begin, end);
    };

    if (pool) {
        pool->parallelFor(w.n_rows, run_range);
    } else {
        run_range(0, w.n_rows);
    }
}

void gemmRepackedQ6_KQ256(const RepackedQ6_KMatrix &w,
                          const QuantizedActivation *acts,
                          size_t n_tokens,
                          float *out,
                          size_t out_stride,
                          WorkerPool *pool) {
    if (n_tokens == 0) {
        return;
    }
    if (n_tokens == 1 && out_stride >= w.n_rows) {
        gemvRepackedQ6_KQ256(w, acts[0], out, pool);
        return;
    }
    assert(w.n_cols == acts[0].n_cols);
    const size_t total_sub16 = w.n_cols / 16;
    thread_local std::vector<int16_t> tls_bsums;
    int16_t *all_bsums = nullptr;
    if (w.n_cols <= 4096) {
        tls_bsums.resize(n_tokens * total_sub16);
        all_bsums = tls_bsums.data();
        auto fill_bsums = [&](size_t begin, size_t end) {
            for (size_t k = begin; k < end; ++k) {
                computeActBsums16(acts[k], all_bsums + k * total_sub16, total_sub16);
            }
        };
        if (pool && n_tokens >= 4) {
            pool->parallelFor(n_tokens, fill_bsums);
        } else {
            fill_bsums(0, n_tokens);
        }
    }
    auto run_range = [&](size_t begin, size_t end) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
        if (w.n_cols <= 4096) {
            if (hasAvx512VnniQ6K()) {
                gemmRepackedQ6KRangeAvx512Vnni(
                    w, acts, all_bsums, total_sub16, n_tokens, out, out_stride, begin, end);
                return;
            }
            if (hasAvx512BwQ6K()) {
                gemmRepackedQ6KRangeAvx512Bw(
                    w, acts, all_bsums, total_sub16, n_tokens, out, out_stride, begin, end);
                return;
            }
        }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        if (w.n_cols <= 4096) {
            if (hasArmI8mmQ6K()) {
                gemmRepackedQ6KRangeArmI8mm(
                    w, acts, all_bsums, total_sub16, n_tokens, out, out_stride, begin, end);
                return;
            }
            if (hasArmDotProdQ6K()) {
                gemmRepackedQ6KRangeArmDotProd(
                    w, acts, all_bsums, total_sub16, n_tokens, out, out_stride, begin, end);
                return;
            }
            if (hasArmNeonQ6K()) {
                gemmRepackedQ6KRangeArmNeon(
                    w, acts, all_bsums, total_sub16, n_tokens, out, out_stride, begin, end);
                return;
            }
        }
#endif
        gemmRepackedQ6KRangeScalar(w, acts, n_tokens, out, out_stride, begin, end);
    };

    if (pool) {
        pool->parallelFor(w.n_rows, run_range);
    } else {
        run_range(0, w.n_rows);
    }
}

void computeActBsums16(const QuantizedActivation &act, int16_t *out, size_t total_sub16) {
    for (size_t g = 0; g < total_sub16; ++g) {
        const int8_t *xp = act.q.data() + g * 16;
        int16_t s = 0;
        for (int k = 0; k < 16; ++k) {
            s = static_cast<int16_t>(s + xp[k]);
        }
        out[g] = s;
    }
}

} // namespace shadowbar::hy_engine
