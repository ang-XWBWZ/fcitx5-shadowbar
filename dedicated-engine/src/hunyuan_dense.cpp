#include "hy_engine/hunyuan_dense.hpp"
#include "hy_engine/cpu_caps.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <unordered_map>

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace shadowbar::hy_engine {

namespace {

inline double elapsedMs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

void computeRopeCosSin(const float *inv_freq,
                       size_t half_dim,
                       size_t pos,
                       float *cos_out,
                       float *sin_out) {
    const float p = static_cast<float>(pos);
    for (size_t d = 0; d < half_dim; ++d) {
        const float angle = p * inv_freq[d];
        cos_out[d] = std::cos(angle);
        sin_out[d] = std::sin(angle);
    }
}

void applyRopeNeoxCached(float *vec,
                         size_t n_heads,
                         size_t head_dim,
                         const float *cs,
                         const float *sn) {
    const size_t half = head_dim / 2;
    for (size_t h = 0; h < n_heads; ++h) {
        float *vh = vec + h * head_dim;
        for (size_t d = 0; d < half; ++d) {
            const float x0 = vh[d];
            const float x1 = vh[d + half];
            vh[d] = x0 * cs[d] - x1 * sn[d];
            vh[d + half] = x0 * sn[d] + x1 * cs[d];
        }
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx512f")))
inline float dotProductAvx512F(const float *a, const float *b, size_t n) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t d = 0;
    for (; d + 32 <= n; d += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d + 16), _mm512_loadu_ps(b + d + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    float res = _mm512_reduce_add_ps(acc0);
    for (; d < n; ++d) {
        res += a[d] * b[d];
    }
    return res;
}

__attribute__((target("avx512f")))
inline void accumScaledAvx512F(float *dst, const float *src, float scale, size_t n) {
    const __m512 vs = _mm512_set1_ps(scale);
    size_t d = 0;
    for (; d + 16 <= n; d += 16) {
        __m512 acc = _mm512_loadu_ps(dst + d);
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(src + d), vs, acc);
        _mm512_storeu_ps(dst + d, acc);
    }
    for (; d < n; ++d) {
        dst[d] += scale * src[d];
    }
}
__attribute__((target("avx512f")))
inline void dotProduct4Avx512F(const float *q0,
                               const float *q1,
                               const float *q2,
                               const float *q3,
                               const float *k,
                               size_t n,
                               float &s0,
                               float &s1,
                               float &s2,
                               float &s3) {
    __m512 a0 = _mm512_setzero_ps();
    __m512 a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps();
    __m512 a3 = _mm512_setzero_ps();
    size_t d = 0;
    for (; d + 16 <= n; d += 16) {
        const __m512 kv = _mm512_loadu_ps(k + d);
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), kv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), kv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), kv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), kv, a3);
    }
    s0 = _mm512_reduce_add_ps(a0);
    s1 = _mm512_reduce_add_ps(a1);
    s2 = _mm512_reduce_add_ps(a2);
    s3 = _mm512_reduce_add_ps(a3);
    for (; d < n; ++d) {
        const float kv = k[d];
        s0 += q0[d] * kv;
        s1 += q1[d] * kv;
        s2 += q2[d] * kv;
        s3 += q3[d] * kv;
    }
}

__attribute__((target("avx512f")))
inline void accumScaled4Avx512F(float *o0,
                                 float *o1,
                                 float *o2,
                                 float *o3,
                                 const float *v,
                                 float w0,
                                 float w1,
                                 float w2,
                                 float w3,
                                 size_t n) {
    const __m512 vw0 = _mm512_set1_ps(w0);
    const __m512 vw1 = _mm512_set1_ps(w1);
    const __m512 vw2 = _mm512_set1_ps(w2);
    const __m512 vw3 = _mm512_set1_ps(w3);
    size_t d = 0;
    for (; d + 16 <= n; d += 16) {
        const __m512 vv = _mm512_loadu_ps(v + d);
        _mm512_storeu_ps(o0 + d, _mm512_fmadd_ps(vv, vw0, _mm512_loadu_ps(o0 + d)));
        _mm512_storeu_ps(o1 + d, _mm512_fmadd_ps(vv, vw1, _mm512_loadu_ps(o1 + d)));
        _mm512_storeu_ps(o2 + d, _mm512_fmadd_ps(vv, vw2, _mm512_loadu_ps(o2 + d)));
        _mm512_storeu_ps(o3 + d, _mm512_fmadd_ps(vv, vw3, _mm512_loadu_ps(o3 + d)));
    }
    for (; d < n; ++d) {
        const float vv = v[d];
        o0[d] += w0 * vv;
        o1[d] += w1 * vv;
        o2[d] += w2 * vv;
        o3[d] += w3 * vv;
    }
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
inline float dotProductNeon(const float *a, const float *b, size_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t d = 0;
    for (; d + 8 <= n; d += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    float res = vaddvq_f32(acc0);
    for (; d < n; ++d) {
        res += a[d] * b[d];
    }
    return res;
}

inline void accumScaledNeon(float *dst, const float *src, float scale, size_t n) {
    const float32x4_t vs = vdupq_n_f32(scale);
    size_t d = 0;
    for (; d + 8 <= n; d += 8) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vs));
        vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(src + d + 4), vs));
    }
    for (; d < n; ++d) {
        dst[d] += scale * src[d];
    }
}
#endif

inline float dotProductSimd(const float *a, const float *b, size_t n, bool use_avx512f) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    if (use_avx512f) {
        return dotProductAvx512F(a, b, n);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    (void)use_avx512f;
    return dotProductNeon(a, b, n);
#else
    (void)use_avx512f;
#endif
    float dot = 0.0f;
    for (size_t d = 0; d < n; ++d) {
        dot += a[d] * b[d];
    }
    return dot;
}

inline void accumScaledSimd(float *dst, const float *src, float scale, size_t n, bool use_avx512f) {
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    if (use_avx512f) {
        accumScaledAvx512F(dst, src, scale, n);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    (void)use_avx512f;
    accumScaledNeon(dst, src, scale, n);
    return;
#else
    (void)use_avx512f;
#endif
    for (size_t d = 0; d < n; ++d) {
        dst[d] += scale * src[d];
    }
}

void rmsNormVectorInPlace(float *vec, const float *weight, size_t n, float eps) {
    double sq_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(vec[i]);
        sq_sum += v * v;
    }
    const float inv_rms =
        1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(n)) + eps);
    for (size_t i = 0; i < n; ++i) {
        vec[i] = vec[i] * inv_rms * weight[i];
    }
}

void gqaAttentionSingleQuery(const float *q,
                             const HunyuanKVCache &kv,
                             size_t layer,
                             size_t cur_seq_len,
                             size_t n_head,
                             size_t n_head_kv,
                             size_t head_dim,
                             float kq_scale,
                             float *out,
                             WorkerPool *pool,
                             bool use_avx512f) {
    const size_t n_rep = n_head / n_head_kv;
    const size_t kv_dim = n_head_kv * head_dim;

    auto run_heads = [&](size_t h_begin, size_t h_end) {
        thread_local std::vector<float> probs;
        if (probs.size() < cur_seq_len) {
            probs.resize(cur_seq_len);
        }
        for (size_t h = h_begin; h < h_end; ++h) {
            const float *qh = q + h * head_dim;
            const size_t kvh = h / n_rep;
            const size_t kvh_off = kvh * head_dim;
            float *oh = out + h * head_dim;

            float max_score = -std::numeric_limits<float>::infinity();
            for (size_t t = 0; t < cur_seq_len; ++t) {
                const float *kh =
                    kv.k_buf.data() + (layer * kv.max_seq + t) * kv_dim + kvh_off;
                const float s = dotProductSimd(qh, kh, head_dim, use_avx512f) * kq_scale;
                probs[t] = s;
                max_score = std::max(max_score, s);
            }

            float sum_exp = 0.0f;
            for (size_t t = 0; t < cur_seq_len; ++t) {
                const float e = std::exp(probs[t] - max_score);
                probs[t] = e;
                sum_exp += e;
            }
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            for (size_t t = 0; t < cur_seq_len; ++t) {
                probs[t] *= inv_sum;
            }

            std::memset(oh, 0, head_dim * sizeof(float));
            for (size_t t = 0; t < cur_seq_len; ++t) {
                const float p = probs[t];
                const float *vh =
                    kv.v_buf.data() + (layer * kv.max_seq + t) * kv_dim + kvh_off;
                accumScaledSimd(oh, vh, p, head_dim, use_avx512f);
            }
        }
    };

    if (pool) {
        pool->parallelFor(n_head, run_heads);
    } else {
        run_heads(0, n_head);
    }
}

void gqaAttentionMixedBatch(const float *q_batch,
                            const BatchTokenInput *items,
                            HunyuanKVCache *const *slot_kvs,
                            size_t layer,
                            size_t n_tok,
                            size_t n_head,
                            size_t n_head_kv,
                            size_t head_dim,
                            float kq_scale,
                            float *attn_batch,
                            WorkerPool *pool,
                            bool use_avx512f) {
    const size_t q_dim = n_head * head_dim;
    const size_t kv_dim = n_head_kv * head_dim;
    const size_t n_rep = n_head / n_head_kv;
    size_t max_len = 1;
    for (size_t t = 0; t < n_tok; ++t) {
        max_len = std::max(max_len, items[t].pos + 1);
    }

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    // Group 4 Q-heads sharing the same KV head when enough (token, kv_head) tasks exist
    // to saturate the worker pool, cutting KV-cache DRAM/L3 reads by 4x.
    if (use_avx512f && n_rep == 4 && n_tok * n_head_kv >= 8) {
        const size_t total_kv_tasks = n_tok * n_head_kv;
        auto run_kv_tasks = [&](size_t begin, size_t end) {
            thread_local std::vector<float> probs4;
            if (probs4.size() < 4 * max_len) {
                probs4.resize(4 * max_len);
            }
            float *p0 = probs4.data() + 0 * max_len;
            float *p1 = probs4.data() + 1 * max_len;
            float *p2 = probs4.data() + 2 * max_len;
            float *p3 = probs4.data() + 3 * max_len;

            for (size_t idx = begin; idx < end; ++idx) {
                const size_t t = idx / n_head_kv;
                const size_t kvh = idx % n_head_kv;
                const BatchTokenInput &it = items[t];
                const HunyuanKVCache &kv = *slot_kvs[it.slot_idx];
                const size_t seq_len = it.pos + 1;
                const size_t h_base = kvh * 4;
                const float *q0 = q_batch + t * q_dim + (h_base + 0) * head_dim;
                const float *q1 = q_batch + t * q_dim + (h_base + 1) * head_dim;
                const float *q2 = q_batch + t * q_dim + (h_base + 2) * head_dim;
                const float *q3 = q_batch + t * q_dim + (h_base + 3) * head_dim;
                const size_t kvh_off = kvh * head_dim;
                const size_t layer_kv_base = layer * kv.max_seq;

                float m0 = -std::numeric_limits<float>::infinity();
                float m1 = -std::numeric_limits<float>::infinity();
                float m2 = -std::numeric_limits<float>::infinity();
                float m3 = -std::numeric_limits<float>::infinity();
                for (size_t p = 0; p < seq_len; ++p) {
                    const float *kh = kv.k_buf.data() + (layer_kv_base + p) * kv_dim + kvh_off;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    dotProduct4Avx512F(q0, q1, q2, q3, kh, head_dim, s0, s1, s2, s3);
                    s0 *= kq_scale;
                    s1 *= kq_scale;
                    s2 *= kq_scale;
                    s3 *= kq_scale;
                    p0[p] = s0;
                    p1[p] = s1;
                    p2[p] = s2;
                    p3[p] = s3;
                    m0 = std::max(m0, s0);
                    m1 = std::max(m1, s1);
                    m2 = std::max(m2, s2);
                    m3 = std::max(m3, s3);
                }

                float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
                for (size_t p = 0; p < seq_len; ++p) {
                    const float e0 = std::exp(p0[p] - m0);
                    const float e1 = std::exp(p1[p] - m1);
                    const float e2 = std::exp(p2[p] - m2);
                    const float e3 = std::exp(p3[p] - m3);
                    p0[p] = e0;
                    p1[p] = e1;
                    p2[p] = e2;
                    p3[p] = e3;
                    sum0 += e0;
                    sum1 += e1;
                    sum2 += e2;
                    sum3 += e3;
                }
                const float inv0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
                const float inv1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
                const float inv2 = (sum2 > 0.0f) ? (1.0f / sum2) : 0.0f;
                const float inv3 = (sum3 > 0.0f) ? (1.0f / sum3) : 0.0f;
                for (size_t p = 0; p < seq_len; ++p) {
                    p0[p] *= inv0;
                    p1[p] *= inv1;
                    p2[p] *= inv2;
                    p3[p] *= inv3;
                }

                float *o0 = attn_batch + t * q_dim + (h_base + 0) * head_dim;
                float *o1 = attn_batch + t * q_dim + (h_base + 1) * head_dim;
                float *o2 = attn_batch + t * q_dim + (h_base + 2) * head_dim;
                float *o3 = attn_batch + t * q_dim + (h_base + 3) * head_dim;
                std::memset(o0, 0, 4 * head_dim * sizeof(float));
                for (size_t p = 0; p < seq_len; ++p) {
                    const float *vh = kv.v_buf.data() + (layer_kv_base + p) * kv_dim + kvh_off;
                    accumScaled4Avx512F(o0, o1, o2, o3, vh, p0[p], p1[p], p2[p], p3[p], head_dim);
                }
            }
        };
        if (pool) {
            pool->parallelFor(total_kv_tasks, run_kv_tasks);
        } else {
            run_kv_tasks(0, total_kv_tasks);
        }
        return;
    }
#endif

    const size_t total_tasks = n_tok * n_head;

    auto run_tasks = [&](size_t begin, size_t end) {
        thread_local std::vector<float> probs;
        if (probs.size() < max_len) {
            probs.resize(max_len);
        }
        for (size_t idx = begin; idx < end; ++idx) {
            const size_t t = idx / n_head;
            const size_t h = idx % n_head;
            const BatchTokenInput &it = items[t];
            const HunyuanKVCache &kv = *slot_kvs[it.slot_idx];
            const size_t seq_len = it.pos + 1;
            const float *qh = q_batch + t * q_dim + h * head_dim;
            const size_t kvh_off = (h / n_rep) * head_dim;
            float *oh = attn_batch + t * q_dim + h * head_dim;

            float max_score = -std::numeric_limits<float>::infinity();
            for (size_t p = 0; p < seq_len; ++p) {
                const float *kh =
                    kv.k_buf.data() + (layer * kv.max_seq + p) * kv_dim + kvh_off;
                const float s = dotProductSimd(qh, kh, head_dim, use_avx512f) * kq_scale;
                probs[p] = s;
                max_score = std::max(max_score, s);
            }

            float sum_exp = 0.0f;
            for (size_t p = 0; p < seq_len; ++p) {
                const float e = std::exp(probs[p] - max_score);
                probs[p] = e;
                sum_exp += e;
            }
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            for (size_t p = 0; p < seq_len; ++p) {
                probs[p] *= inv_sum;
            }

            std::memset(oh, 0, head_dim * sizeof(float));
            for (size_t p = 0; p < seq_len; ++p) {
                const float w = probs[p];
                const float *vh =
                    kv.v_buf.data() + (layer * kv.max_seq + p) * kv_dim + kvh_off;
                accumScaledSimd(oh, vh, w, head_dim, use_avx512f);
            }
        }
    };

    if (pool) {
        pool->parallelFor(total_tasks, run_tasks);
    } else {
        run_tasks(0, total_tasks);
    }
}

bool hasAvx512F() {
    static const bool ok = []() {
        return detectCpuCapabilities().avx512f;
    }();
    return ok;
}

} // namespace

void HunyuanKVCache::allocate(size_t layers, size_t kv_hidden_dim, size_t max_ctx_len) {
    n_layers = layers;
    kv_dim = kv_hidden_dim;
    max_seq = max_ctx_len;
    cur_len = 0;
    const size_t total = layers * max_ctx_len * kv_hidden_dim;
    k_buf.assign(total, 0.0f);
    v_buf.assign(total, 0.0f);
}

HunyuanDenseModel::~HunyuanDenseModel() {
    releaseMmap();
}

void HunyuanDenseModel::releaseMmap() {
    mapped_file_.close();
}

void HunyuanDenseModel::unload() {
    layers_.clear();
    lm_head_ = RepackedQ6_KMatrix{};
    tok_embd_ = nullptr;
    output_norm_ = nullptr;
    vocab_size_ = 0;
    npu_engine_.reset();
    pool_.reset();
    rope_inv_freq_.clear();
    rope_cos_.clear();
    rope_sin_.clear();
    hidden_.clear();
    q_.clear();
    k_.clear();
    v_.clear();
    attn_out_.clear();
    proj_out_.clear();
    gate_buf_.clear();
    ff_buf_.clear();
    summary_ = GgufFileSummary{};
    releaseMmap();
}

bool HunyuanDenseModel::loadFromGguf(const std::string &path,
                                     size_t num_threads,
                                     std::string *error) {
    releaseMmap();
    layers_.clear();
    if (!mapped_file_.openPath(path, error)) {
        return false;
    }
    return loadFromMappedFile(num_threads, error);
}

bool HunyuanDenseModel::loadFromFd(int fd,
                                   size_t num_threads,
                                   std::string *error) {
    releaseMmap();
    layers_.clear();
    if (!mapped_file_.openFromFd(fd, error)) {
        return false;
    }
    return loadFromMappedFile(num_threads, error);
}

bool HunyuanDenseModel::loadFromMappedFile(size_t num_threads, std::string *error) {
    if (!parseGgufFromMemory(mapped_file_.data(), mapped_file_.size(), summary_, error)) {
        releaseMmap();
        return false;
    }
    const auto &c = summary_.config;
    if (c.architecture != "hunyuan-dense" || c.block_count == 0 ||
        c.embedding_length == 0 || c.feed_forward_length == 0 ||
        c.head_count == 0 || c.head_count_kv == 0) {
        releaseMmap();
        if (error) {
            *error = "unsupported or incomplete hunyuan-dense GGUF metadata";
        }
        return false;
    }

    std::unordered_map<std::string, const GgufTensorInfo *> by_name;
    by_name.reserve(summary_.tensors.size());
    for (const auto &t : summary_.tensors) {
        by_name.emplace(t.name, &t);
    }

    const uint8_t *data_base = mapped_file_.data() + summary_.data_section_offset;
    auto ptr_for = [&](const GgufTensorInfo *t) -> const void * {
        return data_base + t->offset;
    };
    auto find_tensor = [&](const std::string &name, uint32_t expected_type) -> const GgufTensorInfo * {
        auto it = by_name.find(name);
        if (it == by_name.end() || it->second->ggml_type != expected_type) {
            return nullptr;
        }
        return it->second;
    };

    const GgufTensorInfo *embd_t = find_tensor("token_embd.weight", kGgmlTypeQ6_K);
    const GgufTensorInfo *out_norm_t = find_tensor("output_norm.weight", 0);
    if (!embd_t || !out_norm_t || embd_t->dims.size() != 2 ||
        embd_t->dims[0] != c.embedding_length) {
        releaseMmap();
        if (error) {
            *error = "missing token_embd.weight (Q6_K) or output_norm.weight (F32)";
        }
        return false;
    }

    tok_embd_ = static_cast<const BlockQ6_K *>(ptr_for(embd_t));
    output_norm_ = static_cast<const float *>(ptr_for(out_norm_t));
    vocab_size_ = static_cast<size_t>(embd_t->dims[1]);

    pool_ = std::make_unique<WorkerPool>(num_threads);

    struct RepackJob {
        const BlockQ2_0C *src = nullptr;
        RepackedQ2_0CMatrix *dst = nullptr;
        size_t rows = 0;
        size_t cols = 0;
    };
    std::vector<RepackJob> repack_jobs;
    repack_jobs.reserve(static_cast<size_t>(c.block_count) * 7);

    layers_.resize(c.block_count);
    const size_t head_dim = c.key_length ? c.key_length : (c.embedding_length / c.head_count);
    const size_t kv_dim = c.head_count_kv * head_dim;

    for (uint32_t il = 0; il < c.block_count; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto &lw = layers_[il];

        const auto *an = find_tensor(p + "attn_norm.weight", 0);
        const auto *fn = find_tensor(p + "ffn_norm.weight", 0);
        const auto *qn = find_tensor(p + "attn_q_norm.weight", 0);
        const auto *kn = find_tensor(p + "attn_k_norm.weight", 0);
        const auto *wq = find_tensor(p + "attn_q.weight", kGgmlTypeQ2_0C);
        const auto *wk = find_tensor(p + "attn_k.weight", kGgmlTypeQ2_0C);
        const auto *wv = find_tensor(p + "attn_v.weight", kGgmlTypeQ2_0C);
        const auto *wo = find_tensor(p + "attn_output.weight", kGgmlTypeQ2_0C);
        const auto *wg = find_tensor(p + "ffn_gate.weight", kGgmlTypeQ2_0C);
        const auto *wu = find_tensor(p + "ffn_up.weight", kGgmlTypeQ2_0C);
        const auto *wd = find_tensor(p + "ffn_down.weight", kGgmlTypeQ2_0C);

        if (!an || !fn || !qn || !kn || !wq || !wk || !wv || !wo || !wg || !wu || !wd) {
            releaseMmap();
            if (error) {
                *error = "missing expected tensor in layer " + std::to_string(il);
            }
            return false;
        }

        lw.attn_norm = static_cast<const float *>(ptr_for(an));
        lw.ffn_norm = static_cast<const float *>(ptr_for(fn));
        lw.attn_q_norm = static_cast<const float *>(ptr_for(qn));
        lw.attn_k_norm = static_cast<const float *>(ptr_for(kn));

        auto queue_repack = [&](const GgufTensorInfo *t, RepackedQ2_0CMatrix &dst,
                                size_t rows, size_t cols) {
            if (t->dims.size() != 2 || t->dims[0] != cols || t->dims[1] != rows) {
                return false;
            }
            repack_jobs.push_back(
                {static_cast<const BlockQ2_0C *>(ptr_for(t)), &dst, rows, cols});
            return true;
        };

        if (!queue_repack(wq, lw.wq, c.head_count * head_dim, c.embedding_length) ||
            !queue_repack(wk, lw.wk, kv_dim, c.embedding_length) ||
            !queue_repack(wv, lw.wv, kv_dim, c.embedding_length) ||
            !queue_repack(wo, lw.wo, c.embedding_length, c.head_count * head_dim) ||
            !queue_repack(wg, lw.w_gate, c.feed_forward_length, c.embedding_length) ||
            !queue_repack(wu, lw.w_up, c.feed_forward_length, c.embedding_length) ||
            !queue_repack(wd, lw.w_down, c.embedding_length, c.feed_forward_length)) {
            releaseMmap();
            if (error) {
                *error = "invalid Q2_0C tensor dimensions in layer " + std::to_string(il);
            }
            return false;
        }
    }

    std::atomic<bool> repack_ok{true};
    pool_->parallelFor(repack_jobs.size(), [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const auto &j = repack_jobs[i];
            if (!j.dst->repackFromBlocks(j.src, j.rows, j.cols)) {
                repack_ok.store(false, std::memory_order_relaxed);
            }
        }
    });
    if (!repack_ok.load(std::memory_order_relaxed) ||
        !lm_head_.repackFromBlocks(tok_embd_, vocab_size_, c.embedding_length, pool_.get())) {
        releaseMmap();
        if (error) {
            *error = "failed to repack Q2_0C or Q6_K weights";
        }
        return false;
    }

    const size_t q_dim = c.head_count * head_dim;
    const float freq_base = c.rope_freq_base > 0.0f ? c.rope_freq_base : 10000.0f;
    rope_inv_freq_.resize(head_dim / 2);
    for (size_t d = 0; d < head_dim / 2; ++d) {
        rope_inv_freq_[d] = static_cast<float>(std::pow(
            static_cast<double>(freq_base),
            -2.0 * static_cast<double>(d) / static_cast<double>(head_dim)));
    }
    rope_cos_.resize(head_dim / 2);
    rope_sin_.resize(head_dim / 2);

    hidden_.resize(c.embedding_length);
    q_.resize(q_dim);
    k_.resize(kv_dim);
    v_.resize(kv_dim);
    attn_out_.resize(q_dim);
    proj_out_.resize(c.embedding_length);
    gate_buf_.resize(c.feed_forward_length);
    ff_buf_.resize(c.feed_forward_length);

    return true;
}

bool HunyuanDenseModel::enableNpuPrefill(const std::string &pdi_path,
                                         const std::string &insts_path,
                                         size_t batch_tokens,
                                         size_t npu_mlp_slices,
                                         const std::string &dev_path,
                                         std::string *error,
                                         size_t npu_down_chunks,
                                         bool enable_attn_proj) {
    if (layers_.empty()) {
        if (error) *error = "model must be loaded before enabling NPU prefill";
        return false;
    }
    auto engine = std::make_unique<NpuQ2GemmEngine>();
    if (!engine->init(pdi_path, insts_path, batch_tokens, dev_path, error,
                      NpuQ2GemmEngine::kSliceM, NpuQ2GemmEngine::kSliceK)) {
        return false;
    }

    constexpr size_t kSliceM = NpuQ2GemmEngine::kSliceM;
    constexpr size_t kSliceK = NpuQ2GemmEngine::kSliceK;

    for (auto &lw : layers_) {
        lw.npu_wq.reset();
        lw.npu_wo.reset();
        lw.npu_mlp_slices.clear();
        lw.npu_mlp_ptrs.clear();
        lw.npu_down_slices.clear();
        lw.npu_down_ptrs.clear();

        if (enable_attn_proj) {
            if (lw.wq.n_cols == kSliceK && lw.wq.n_rows == kSliceM) {
                NpuQ2GemmEngine::WeightSlice ws;
                if (!engine->packWeightSlice(lw.wq, 0, ws, error, pool_.get(), 0)) {
                    return false;
                }
                lw.npu_wq = std::move(ws);
            }
            if (lw.wo.n_cols == kSliceK && lw.wo.n_rows == kSliceM) {
                NpuQ2GemmEngine::WeightSlice ws;
                if (!engine->packWeightSlice(lw.wo, 0, ws, error, pool_.get(), 0)) {
                    return false;
                }
                lw.npu_wo = std::move(ws);
            }
        }
        if (lw.w_gate.n_cols == kSliceK && (lw.w_gate.n_rows % kSliceM) == 0 &&
            lw.w_up.n_cols == kSliceK && (lw.w_up.n_rows % kSliceM) == 0) {
            const size_t gate_slices = lw.w_gate.n_rows / kSliceM;
            const size_t up_slices = lw.w_up.n_rows / kSliceM;
            const size_t wanted = std::min(npu_mlp_slices, gate_slices + up_slices);
            lw.npu_mlp_slices.resize(wanted);
            lw.npu_mlp_ptrs.resize(wanted);
            for (size_t s = 0; s < wanted; ++s) {
                const bool is_gate = (s < gate_slices);
                const RepackedQ2_0CMatrix &src = is_gate ? lw.w_gate : lw.w_up;
                const size_t r_off = (is_gate ? s : (s - gate_slices)) * kSliceM;
                if (!engine->packWeightSlice(
                        src, r_off, lw.npu_mlp_slices[s], error, pool_.get(), 0)) {
                    return false;
                }
                lw.npu_mlp_ptrs[s] = &lw.npu_mlp_slices[s];
            }
        }
        if (npu_down_chunks > 0 && lw.w_down.n_rows == kSliceM &&
            (lw.w_down.n_cols % kSliceK) == 0) {
            const size_t total_chunks = lw.w_down.n_cols / kSliceK;
            const size_t wanted_down = std::min(npu_down_chunks, total_chunks);
            lw.npu_down_slices.resize(wanted_down);
            lw.npu_down_ptrs.resize(wanted_down);
            for (size_t c = 0; c < wanted_down; ++c) {
                if (!engine->packWeightSlice(
                        lw.w_down, 0, lw.npu_down_slices[c], error, pool_.get(), c * kSliceK)) {
                    return false;
                }
                lw.npu_down_ptrs[c] = &lw.npu_down_slices[c];
            }
        }
    }

    npu_mlp_slice_count_ = npu_mlp_slices;
    npu_down_chunk_count_ = npu_down_chunks;
    npu_enable_attn_proj_ = enable_attn_proj;
    npu_engine_ = std::move(engine);
    return true;
}

bool HunyuanDenseModel::isNpuPrefillEnabled() const {
    return npu_engine_ && npu_engine_->valid();
}

HunyuanKVCache HunyuanDenseModel::createKvCache(size_t max_ctx_len) const {
    const auto &c = summary_.config;
    const size_t head_dim = c.key_length ? c.key_length : (c.embedding_length / c.head_count);
    HunyuanKVCache kv;
    kv.allocate(c.block_count, c.head_count_kv * head_dim, max_ctx_len);
    return kv;
}

void HunyuanDenseModel::applyRopeNeoxInPlace(float *vec,
                                             size_t n_heads,
                                             size_t head_dim,
                                             size_t pos,
                                             float freq_base) {
    const size_t half = head_dim / 2;
    const double p = static_cast<double>(pos);
    const double base = static_cast<double>(freq_base);
    for (size_t d = 0; d < half; ++d) {
        const double inv_freq = std::pow(base, -2.0 * static_cast<double>(d) /
                                                   static_cast<double>(head_dim));
        const double angle = p * inv_freq;
        const float cs = static_cast<float>(std::cos(angle));
        const float sn = static_cast<float>(std::sin(angle));
        for (size_t h = 0; h < n_heads; ++h) {
            float *vh = vec + h * head_dim;
            const float x0 = vh[d];
            const float x1 = vh[d + half];
            vh[d] = x0 * cs - x1 * sn;
            vh[d + half] = x0 * sn + x1 * cs;
        }
    }
}

void HunyuanDenseModel::rmsNormHeadsInPlace(float *vec,
                                            size_t n_heads,
                                            size_t head_dim,
                                            const float *weight,
                                            float eps) {
    for (size_t h = 0; h < n_heads; ++h) {
        rmsNormVectorInPlace(vec + h * head_dim, weight, head_dim, eps);
    }
}

bool HunyuanDenseModel::forwardToken(int32_t token_id,
                                     size_t pos,
                                     HunyuanKVCache &kv,
                                     std::vector<float> *logits_out,
                                     int32_t *argmax_token,
                                     ForwardProfile *prof) {
    using Clock = std::chrono::steady_clock;
    const auto &c = summary_.config;
    if (layers_.empty() || token_id < 0 ||
        static_cast<size_t>(token_id) >= vocab_size_ || pos >= kv.max_seq) {
        return false;
    }

    const size_t n_embd = c.embedding_length;
    const size_t head_dim = c.key_length ? c.key_length : (n_embd / c.head_count);
    const size_t kv_dim = c.head_count_kv * head_dim;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float eps = c.rms_norm_eps > 0.0f ? c.rms_norm_eps : 1e-5f;
    const bool avx512f = hasAvx512F();

    const auto t_e0 = Clock::now();
    const size_t blocks_per_embd = n_embd / kQ6_KBlockSize;
    dequantizeRowQ6_K(tok_embd_ + static_cast<size_t>(token_id) * blocks_per_embd,
                      hidden_.data(), n_embd);
    computeRopeCosSin(rope_inv_freq_.data(), head_dim / 2, pos, rope_cos_.data(),
                      rope_sin_.data());
    if (prof) prof->embd_ms += elapsedMs(t_e0);

    for (size_t il = 0; il < c.block_count; ++il) {
        const auto &lw = layers_[il];

        const auto t0 = Clock::now();
        fusedRmsNormQkvQ2_0C(hidden_.data(), lw.attn_norm, eps, lw.wq, lw.wk, lw.wv,
                             act_embd_, q_.data(), k_.data(), v_.data(), pool_.get());
        if (prof) prof->qkv_ms += elapsedMs(t0);

        const auto t1 = Clock::now();
        applyRopeNeoxCached(q_.data(), c.head_count, head_dim, rope_cos_.data(),
                            rope_sin_.data());
        applyRopeNeoxCached(k_.data(), c.head_count_kv, head_dim, rope_cos_.data(),
                            rope_sin_.data());
        rmsNormHeadsInPlace(q_.data(), c.head_count, head_dim, lw.attn_q_norm, eps);
        rmsNormHeadsInPlace(k_.data(), c.head_count_kv, head_dim, lw.attn_k_norm, eps);
        std::memcpy(kv.kPtr(il, pos), k_.data(), kv_dim * sizeof(float));
        std::memcpy(kv.vPtr(il, pos), v_.data(), kv_dim * sizeof(float));
        if (prof) prof->rope_norm_ms += elapsedMs(t1);

        const auto t2 = Clock::now();
        gqaAttentionSingleQuery(q_.data(), kv, il, pos + 1, c.head_count,
                                c.head_count_kv, head_dim, kq_scale, attn_out_.data(),
                                pool_.get(), avx512f);
        if (prof) prof->attn_ms += elapsedMs(t2);

        const auto t3 = Clock::now();
        quantizeActivationQ256(attn_out_.data(), c.head_count * head_dim, act_embd_);
        gemvQ2_0CRepacked(lw.wo, act_embd_, proj_out_.data(), pool_.get());
        for (size_t i = 0; i < n_embd; ++i) {
            hidden_[i] += proj_out_[i];
        }
        if (prof) prof->wo_ms += elapsedMs(t3);

        const auto t4 = Clock::now();
        fusedRmsNormSwigluMlpQ2_0C(hidden_.data(), lw.ffn_norm, eps, lw.w_gate, lw.w_up,
                                   act_embd_, gate_buf_.data(), ff_buf_.data(), pool_.get());
        quantizeActivationQ256(ff_buf_.data(), c.feed_forward_length, act_ff_);
        gemvQ2_0CRepacked(lw.w_down, act_ff_, proj_out_.data(), pool_.get());
        for (size_t i = 0; i < n_embd; ++i) {
            hidden_[i] += proj_out_[i];
        }
        if (prof) prof->mlp_ms += elapsedMs(t4);
    }
    kv.cur_len = std::max(kv.cur_len, pos + 1);

    if (logits_out || argmax_token) {
        const auto t5 = Clock::now();
        rmsNormVectorInPlace(hidden_.data(), output_norm_, n_embd, eps);
        quantizeActivationQ256(hidden_.data(), n_embd, act_embd_);
        std::vector<float> local_logits;
        std::vector<float> &logits = logits_out ? *logits_out : local_logits;
        logits.resize(vocab_size_);
        gemvRepackedQ6_KQ256(lm_head_, act_embd_, logits.data(), pool_.get());
        if (argmax_token) {
            size_t best_id = 0;
            float best_val = logits[0];
            for (size_t v = 1; v < vocab_size_; ++v) {
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    best_id = v;
                }
            }
            *argmax_token = static_cast<int32_t>(best_id);
        }
        if (prof) prof->lm_head_ms += elapsedMs(t5);
    }

    return true;
}

bool HunyuanDenseModel::stepBatch(const BatchTokenInput *items,
                                  size_t n_tok,
                                  HunyuanKVCache *const *slot_kvs,
                                  size_t num_slots,
                                  BatchWorkspace &ws,
                                  ForwardProfile *prof) {
    using Clock = std::chrono::steady_clock;
    const auto &c = summary_.config;
    if (layers_.empty() || n_tok == 0 || !items || !slot_kvs || num_slots == 0) {
        return false;
    }

    std::vector<size_t> logit_indices;
    logit_indices.reserve(n_tok);
    for (size_t t = 0; t < n_tok; ++t) {
        const auto &it = items[t];
        if (it.token_id < 0 || static_cast<size_t>(it.token_id) >= vocab_size_ ||
            it.slot_idx >= num_slots || !slot_kvs[it.slot_idx] ||
            it.pos >= slot_kvs[it.slot_idx]->max_seq) {
            return false;
        }
        if (it.need_logits) {
            logit_indices.push_back(t);
        }
    }

    const size_t n_embd = c.embedding_length;
    const size_t head_dim = c.key_length ? c.key_length : (n_embd / c.head_count);
    const size_t q_dim = c.head_count * head_dim;
    const size_t kv_dim = c.head_count_kv * head_dim;
    const size_t n_ff = c.feed_forward_length;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float eps = c.rms_norm_eps > 0.0f ? c.rms_norm_eps : 1e-5f;
    const bool avx512f = hasAvx512F();
    const bool use_npu = npu_engine_ && npu_engine_->valid() && n_tok >= 32;
    const size_t npu_b = use_npu ? npu_engine_->batchTokens() : 0;

    auto ensure_vec = [](auto &vec, size_t needed) {
        if (vec.size() < needed) {
            vec.resize(needed);
        }
    };
    ensure_vec(ws.h_batch, n_tok * n_embd);
    ensure_vec(ws.q_batch, n_tok * q_dim);
    ensure_vec(ws.k_batch, n_tok * kv_dim);
    ensure_vec(ws.v_batch, n_tok * kv_dim);
    ensure_vec(ws.attn_batch, n_tok * q_dim);
    ensure_vec(ws.proj_batch, n_tok * n_embd);
    ensure_vec(ws.gate_batch, n_tok * n_ff);
    ensure_vec(ws.up_batch, n_tok * n_ff);
    ensure_vec(ws.acts_embd, n_tok);
    ensure_vec(ws.acts_ff, n_tok);
    ensure_vec(ws.batch_cos, n_tok * (head_dim / 2));
    ensure_vec(ws.batch_sin, n_tok * (head_dim / 2));

    float *h_batch = ws.h_batch.data();
    float *q_batch = ws.q_batch.data();
    float *k_batch = ws.k_batch.data();
    float *v_batch = ws.v_batch.data();
    float *attn_batch = ws.attn_batch.data();
    float *proj_batch = ws.proj_batch.data();
    float *gate_batch = ws.gate_batch.data();
    float *up_batch = ws.up_batch.data();
    QuantizedActivation *acts_embd = ws.acts_embd.data();
    QuantizedActivation *acts_ff = ws.acts_ff.data();
    float *batch_cos = ws.batch_cos.data();
    float *batch_sin = ws.batch_sin.data();

    auto run_tokens = [&](size_t count, const auto &fn) {
        if (pool_ && pool_->threadCount() > 1 && count >= 4) {
            pool_->parallelFor(count, fn);
        } else {
            fn(0, count);
        }
    };

    const auto te0 = Clock::now();
    const size_t blocks_per_embd = n_embd / kQ6_KBlockSize;
    run_tokens(n_tok, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
            dequantizeRowQ6_K(
                tok_embd_ + static_cast<size_t>(items[t].token_id) * blocks_per_embd,
                h_batch + t * n_embd, n_embd);
            computeRopeCosSin(rope_inv_freq_.data(), head_dim / 2, items[t].pos,
                              batch_cos + t * (head_dim / 2),
                              batch_sin + t * (head_dim / 2));
        }
    });
    if (prof) prof->embd_ms += elapsedMs(te0);

    for (size_t il = 0; il < c.block_count; ++il) {
        const auto &lw = layers_[il];

        const auto t0 = Clock::now();
        run_tokens(n_tok, [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t) {
                rmsNormAndQuantizeQ256(h_batch + t * n_embd, lw.attn_norm, n_embd,
                                       eps, acts_embd[t]);
            }
        });
        if (use_npu && npu_enable_attn_proj_ && lw.npu_wq.has_value()) {
            const NpuQ2GemmEngine::WeightSlice *wq_ptr = &(*lw.npu_wq);
            for (size_t off = 0; off < n_tok; off += npu_b) {
                const size_t cnt = std::min(npu_b, n_tok - off);
                if (cnt >= 16) {
                    npu_engine_->packActivations(acts_embd + off, cnt, pool_.get());
                    auto cpu_kv = std::async(std::launch::async, [&]() {
                        gemmQ2_0CRepacked(lw.wk, acts_embd + off, cnt,
                                          k_batch + off * kv_dim, kv_dim, pool_.get());
                        gemmQ2_0CRepacked(lw.wv, acts_embd + off, cnt,
                                          v_batch + off * kv_dim, kv_dim, pool_.get());
                    });
                    float *q_out = q_batch + off * q_dim;
                    if (!npu_engine_->runSlicesAsync(&wq_ptr, 1, cnt, &q_out, q_dim)) {
                        cpu_kv.get();
                        return false;
                    }
                    cpu_kv.get();
                } else {
                    gemmQ2_0CRepacked(lw.wq, acts_embd + off, cnt,
                                      q_batch + off * q_dim, q_dim, pool_.get());
                    gemmQ2_0CRepacked(lw.wk, acts_embd + off, cnt,
                                      k_batch + off * kv_dim, kv_dim, pool_.get());
                    gemmQ2_0CRepacked(lw.wv, acts_embd + off, cnt,
                                      v_batch + off * kv_dim, kv_dim, pool_.get());
                }
            }
        } else {
            fusedBatchQkvQ2_0C(lw.wq, lw.wk, lw.wv, acts_embd, n_tok, q_batch, q_dim, k_batch,
                               kv_dim, v_batch, kv_dim, pool_.get());
        }
        if (prof) prof->qkv_ms += elapsedMs(t0);

        const auto t1 = Clock::now();
        run_tokens(n_tok, [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t) {
                const BatchTokenInput &it = items[t];
                HunyuanKVCache &kv = *slot_kvs[it.slot_idx];
                float *qt = q_batch + t * q_dim;
                float *kt = k_batch + t * kv_dim;
                float *vt = v_batch + t * kv_dim;

                applyRopeNeoxCached(qt, c.head_count, head_dim,
                                    batch_cos + t * (head_dim / 2),
                                    batch_sin + t * (head_dim / 2));
                applyRopeNeoxCached(kt, c.head_count_kv, head_dim,
                                    batch_cos + t * (head_dim / 2),
                                    batch_sin + t * (head_dim / 2));
                rmsNormHeadsInPlace(qt, c.head_count, head_dim, lw.attn_q_norm, eps);
                rmsNormHeadsInPlace(kt, c.head_count_kv, head_dim, lw.attn_k_norm, eps);

                std::memcpy(kv.kPtr(il, it.pos), kt, kv_dim * sizeof(float));
                std::memcpy(kv.vPtr(il, it.pos), vt, kv_dim * sizeof(float));
            }
        });
        if (prof) prof->rope_norm_ms += elapsedMs(t1);

        const auto t2 = Clock::now();
        gqaAttentionMixedBatch(q_batch, items, slot_kvs, il, n_tok,
                               c.head_count, c.head_count_kv, head_dim, kq_scale,
                               attn_batch, pool_.get(), avx512f);
        if (prof) prof->attn_ms += elapsedMs(t2);

        const auto t3 = Clock::now();
        run_tokens(n_tok, [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t) {
                quantizeActivationQ256(attn_batch + t * q_dim, q_dim, acts_embd[t]);
            }
        });
        if (use_npu && npu_enable_attn_proj_ && lw.npu_wo.has_value() && n_tok >= 32) {
            const NpuQ2GemmEngine::WeightSlice *wo_ptr = &(*lw.npu_wo);
            for (size_t off = 0; off < n_tok; off += npu_b) {
                const size_t cnt = std::min(npu_b, n_tok - off);
                if (cnt >= 32) {
                    npu_engine_->packActivations(acts_embd + off, cnt, pool_.get());
                    float *p_out = proj_batch + off * n_embd;
                    if (!npu_engine_->runSlicesAsync(&wo_ptr, 1, cnt, &p_out, n_embd)) {
                        return false;
                    }
                } else {
                    gemmQ2_0CRepacked(lw.wo, acts_embd + off, cnt,
                                      proj_batch + off * n_embd, n_embd, pool_.get());
                }
            }
            run_tokens(n_tok, [&](size_t begin, size_t end) {
                for (size_t t = begin; t < end; ++t) {
                    float *h_t = h_batch + t * n_embd;
                    const float *p_t = proj_batch + t * n_embd;
                    for (size_t i = 0; i < n_embd; ++i) {
                        h_t[i] += p_t[i];
                    }
                }
            });
        } else {
            gemmQ2_0CRepackedAccum(lw.wo, acts_embd, n_tok, h_batch, n_embd, pool_.get());
        }
        if (prof) prof->wo_ms += elapsedMs(t3);

        const auto t4 = Clock::now();
        run_tokens(n_tok, [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t) {
                rmsNormAndQuantizeQ256(h_batch + t * n_embd, lw.ffn_norm, n_embd,
                                       eps, acts_embd[t]);
            }
        });
        if (use_npu && !lw.npu_mlp_ptrs.empty()) {
            constexpr size_t kSliceM = NpuQ2GemmEngine::kSliceM;
            const size_t gate_slices = lw.w_gate.n_rows / kSliceM;
            const size_t n_npu = std::min(npu_mlp_slice_count_, lw.npu_mlp_ptrs.size());
            std::vector<float *> npu_out_ptrs(n_npu);
            for (size_t off = 0; off < n_tok; off += npu_b) {
                const size_t cnt = std::min(npu_b, n_tok - off);
                if (cnt < 16) {
                    gemmQ2_0CRepacked(lw.w_gate, acts_embd + off, cnt,
                                      gate_batch + off * n_ff, n_ff, pool_.get());
                    gemmQ2_0CRepacked(lw.w_up, acts_embd + off, cnt,
                                      up_batch + off * n_ff, n_ff, pool_.get());
                    continue;
                }
                for (size_t s = 0; s < n_npu; ++s) {
                    npu_out_ptrs[s] = (s < gate_slices)
                                          ? (gate_batch + off * n_ff + s * kSliceM)
                                          : (up_batch + off * n_ff + (s - gate_slices) * kSliceM);
                }
                npu_engine_->packActivations(acts_embd + off, cnt, pool_.get());
                auto cpu_tail = std::async(std::launch::async, [&]() {
                    if (n_npu < gate_slices) {
                        const size_t g_start = n_npu * kSliceM;
                        gemmQ2_0CRepackedRange(lw.w_gate, g_start, n_ff - g_start,
                                               acts_embd + off, cnt,
                                               gate_batch + off * n_ff, n_ff, pool_.get());
                        gemmQ2_0CRepacked(lw.w_up, acts_embd + off, cnt,
                                          up_batch + off * n_ff, n_ff, pool_.get());
                    } else {
                        const size_t u_start = (n_npu - gate_slices) * kSliceM;
                        if (u_start < n_ff) {
                            gemmQ2_0CRepackedRange(lw.w_up, u_start, n_ff - u_start,
                                                   acts_embd + off, cnt,
                                                   up_batch + off * n_ff, n_ff, pool_.get());
                        }
                    }
                });
                if (!npu_engine_->runSlicesAsync(lw.npu_mlp_ptrs.data(), n_npu, cnt,
                                                 npu_out_ptrs.data(), n_ff)) {
                    cpu_tail.get();
                    return false;
                }
                cpu_tail.get();
            }
            run_tokens(n_tok, [&](size_t begin, size_t end) {
                for (size_t t = begin; t < end; ++t) {
                    float *gt = gate_batch + t * n_ff;
                    float *ut = up_batch + t * n_ff;
                    for (size_t i = 0; i < n_ff; ++i) {
                        const float g = gt[i];
                        ut[i] = (g / (1.0f + std::exp(-g))) * ut[i];
                    }
                    quantizeActivationQ256(ut, n_ff, acts_ff[t]);
                }
            });
        } else {
            fusedBatchSwigluMlpQ2_0C(lw.w_gate, lw.w_up, acts_embd, n_tok, up_batch, n_ff,
                                     pool_.get());
            run_tokens(n_tok, [&](size_t begin, size_t end) {
                for (size_t t = begin; t < end; ++t) {
                    quantizeActivationQ256(up_batch + t * n_ff, n_ff, acts_ff[t]);
                }
            });
        }
        const bool use_npu_down_layer =
            use_npu && !lw.npu_down_ptrs.empty() && npu_down_chunk_count_ > 0;
        const size_t n_down_chunks =
            use_npu_down_layer ? std::min(npu_down_chunk_count_, lw.npu_down_ptrs.size()) : 0;
        if (n_down_chunks > 0) {
            constexpr size_t kSliceK = NpuQ2GemmEngine::kSliceK;
            constexpr size_t kTilesPerChunk = kSliceK / 256; // 8
            const size_t total_k_tiles = n_ff / 256;
            const size_t cpu_tile_begin = n_down_chunks * kTilesPerChunk;
            float *d0_base = gate_batch;
            float *d1_base = up_batch;

            for (size_t off = 0; off < n_tok; off += npu_b) {
                const size_t cnt = std::min(npu_b, n_tok - off);
                float *p_base = proj_batch + off * n_embd;
                float *d0_off = d0_base + off * n_embd;
                float *d1_off = d1_base + off * n_embd;
                if (cnt < 16) {
                    gemmQ2_0CRepacked(lw.w_down, acts_ff + off, cnt, p_base, n_embd, pool_.get());
                    std::memset(d0_off, 0, cnt * n_embd * sizeof(float));
                    if (n_down_chunks >= 2) {
                        std::memset(d1_off, 0, cnt * n_embd * sizeof(float));
                    }
                    continue;
                }

                npu_engine_->packActivations(acts_ff + off, cnt, pool_.get(), 0);
                std::future<void> cpu_tail;
                if (cpu_tile_begin < total_k_tiles) {
                    cpu_tail = std::async(std::launch::async, [&]() {
                        gemmQ2_0CRepackedRange(lw.w_down, 0, n_embd, acts_ff + off, cnt, p_base,
                                               n_embd, pool_.get(), cpu_tile_begin, total_k_tiles);
                    });
                }

                float *chunk_dst[3] = {d0_off, d1_off, p_base};
                for (size_t c_idx = 0; c_idx < n_down_chunks; ++c_idx) {
                    if (c_idx > 0) {
                        npu_engine_->packActivations(acts_ff + off, cnt,
                                                     cpu_tail.valid() ? nullptr : pool_.get(),
                                                     c_idx * kSliceK);
                    }
                    if (!npu_engine_->runSlicesAsync(&lw.npu_down_ptrs[c_idx], 1, cnt,
                                                     &chunk_dst[c_idx], n_embd)) {
                        if (cpu_tail.valid()) cpu_tail.get();
                        return false;
                    }
                }
                if (cpu_tail.valid()) {
                    cpu_tail.get();
                }
            }
            run_tokens(n_tok, [&](size_t begin, size_t end) {
                for (size_t t = begin; t < end; ++t) {
                    float *h_t = h_batch + t * n_embd;
                    const float *p_t = proj_batch + t * n_embd;
                    const float *d0_t = d0_base + t * n_embd;
                    if (n_down_chunks >= 2) {
                        const float *d1_t = d1_base + t * n_embd;
                        for (size_t i = 0; i < n_embd; ++i) {
                            h_t[i] += p_t[i] + d0_t[i] + d1_t[i];
                        }
                    } else {
                        for (size_t i = 0; i < n_embd; ++i) {
                            h_t[i] += p_t[i] + d0_t[i];
                        }
                    }
                }
            });
        } else {
            gemmQ2_0CRepackedAccum(lw.w_down, acts_ff, n_tok, h_batch, n_embd, pool_.get());
        }
        if (prof) prof->mlp_ms += elapsedMs(t4);
    }

    for (size_t t = 0; t < n_tok; ++t) {
        auto &kv = *slot_kvs[items[t].slot_idx];
        kv.cur_len = std::max(kv.cur_len, items[t].pos + 1);
    }

    if (!logit_indices.empty()) {
        const auto t5 = Clock::now();
        const size_t n_logits = logit_indices.size();
        ensure_vec(ws.acts_logits, n_logits);
        run_tokens(n_logits, [&](size_t begin, size_t end) {
            for (size_t k = begin; k < end; ++k) {
                const size_t t = logit_indices[k];
                float *dst_norm = proj_batch + k * n_embd;
                std::memcpy(dst_norm, h_batch + t * n_embd, n_embd * sizeof(float));
                rmsNormVectorInPlace(dst_norm, output_norm_, n_embd, eps);
                quantizeActivationQ256(dst_norm, n_embd, ws.acts_logits[k]);
            }
        });
        ws.logits_batch.resize(n_logits * vocab_size_);
        gemmRepackedQ6_KQ256(lm_head_, ws.acts_logits.data(), n_logits,
                              ws.logits_batch.data(), vocab_size_, pool_.get());
        if (prof) prof->lm_head_ms += elapsedMs(t5);
    }
    return true;
}

bool HunyuanDenseModel::prefillTokens(const std::vector<int32_t> &tokens,
                                      size_t start_pos,
                                      HunyuanKVCache &kv,
                                      std::vector<float> *last_logits_out,
                                      int32_t *argmax_token,
                                      ForwardProfile *prof) {
    const size_t n_tok = tokens.size();
    if (layers_.empty() || n_tok == 0 || start_pos + n_tok > kv.max_seq) {
        return false;
    }
    if (n_tok == 1) {
        return forwardToken(tokens[0], start_pos, kv, last_logits_out, argmax_token, prof);
    }

    std::vector<BatchTokenInput> items(n_tok);
    for (size_t t = 0; t < n_tok; ++t) {
        items[t] = {tokens[t], 0, start_pos + t,
                    (t + 1 == n_tok) && (last_logits_out || argmax_token)};
    }
    HunyuanKVCache *kv_ptr = &kv;
    BatchWorkspace ws;
    if (!stepBatch(items.data(), n_tok, &kv_ptr, 1, ws, prof)) {
        return false;
    }

    if (last_logits_out || argmax_token) {
        const float *logits_src = ws.logits_batch.data();
        if (last_logits_out) {
            last_logits_out->assign(logits_src, logits_src + vocab_size_);
        }
        if (argmax_token) {
            size_t best_id = 0;
            float best_val = logits_src[0];
            for (size_t v = 1; v < vocab_size_; ++v) {
                if (logits_src[v] > best_val) {
                    best_val = logits_src[v];
                    best_id = v;
                }
            }
            *argmax_token = static_cast<int32_t>(best_id);
        }
    }
    return true;
}

} // namespace shadowbar::hy_engine
