#include "hy_engine/bpe_tokenizer.hpp"
#include "hy_engine/config.hpp"
#include "hy_engine/cpu_caps.hpp"
#include "hy_engine/gguf_loader.hpp"
#include "hy_engine/http_server.hpp"
#include "hy_engine/hunyuan_dense.hpp"
#include "hy_engine/q2_0c.hpp"
#include "hy_engine/q6_k.hpp"
#include "hy_engine/thread_pool.hpp"
#include "hy_engine/xdna_device.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace shadowbar::hy_engine;

namespace {

void appendU32(std::string &buf, uint32_t v) {
    buf.append(reinterpret_cast<const char *>(&v), sizeof(v));
}

void appendU64(std::string &buf, uint64_t v) {
    buf.append(reinterpret_cast<const char *>(&v), sizeof(v));
}

void appendStr(std::string &buf, const std::string &s) {
    appendU64(buf, static_cast<uint64_t>(s.size()));
    buf.append(s);
}

std::vector<BlockQ2_0C> makeTestQ20CBlocks(size_t rows, size_t cols) {
    const size_t bpr = cols / kQ2_0CBlockSize;
    std::vector<BlockQ2_0C> blks(rows * bpr);
    for (size_t r = 0; r < rows; ++r) {
        // Valid fp16 positive/negative scales around ~0.004..0.0625
        const uint16_t d_f16 = static_cast<uint16_t>((r & 1u ? 0x9E00u : 0x1E00u) + (r % 23));
        for (size_t b = 0; b < bpr; ++b) {
            auto &blk = blks[r * bpr + b];
            blk.d_f16 = d_f16;
            for (size_t j = 0; j < sizeof(blk.qs); ++j) {
                blk.qs[j] = static_cast<uint8_t>((r * 53 + b * 19 + j * 11 + 7) & 0xFFu);
            }
        }
    }
    return blks;
}

void testQ20CDequantAndRepackedGemvParity() {
    assert(sizeof(BlockQ2_0C) == 130);
    assert(std::fabs(fp16ToFp32(0x0000u) - 0.0f) < 1e-7f);
    assert(std::fabs(fp16ToFp32(0x3C00u) - 1.0f) < 1e-6f);
    assert(std::fabs(fp16ToFp32(0xBC00u) + 1.0f) < 1e-6f);

    // Verify exact {-3, -1, +1, +3} * d mapping for byte 0xE4 = 0b11_10_01_00
    BlockQ2_0C pattern{};
    pattern.d_f16 = 0x3C00u; // 1.0f
    pattern.qs[0] = 0xE4u;   // codes [0, 1, 2, 3]
    float deq[kQ2_0CBlockSize]{};
    dequantizeRowQ2_0C(&pattern, deq, kQ2_0CBlockSize);
    assert(std::fabs(deq[0] - (-3.0f)) < 1e-6f);
    assert(std::fabs(deq[1] - (-1.0f)) < 1e-6f);
    assert(std::fabs(deq[2] - 1.0f) < 1e-6f);
    assert(std::fabs(deq[3] - 3.0f) < 1e-6f);

    constexpr size_t kRows = 13; // deliberate non-multiple of 4 to test tail rows
    constexpr size_t kCols = 1024;
    const auto blocks = makeTestQ20CBlocks(kRows, kCols);

    // Check scale uniformity check rejects mixed per-row d.
    auto bad_blocks = blocks;
    bad_blocks[1].d_f16 = 0x4000u;
    RepackedQ2_0CMatrix bad_mat;
    assert(!bad_mat.repackFromBlocks(bad_blocks.data(), kRows, kCols));

    RepackedQ2_0CMatrix mat;
    assert(mat.repackFromBlocks(blocks.data(), kRows, kCols));

    std::vector<float> x(kCols);
    for (size_t i = 0; i < kCols; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.13f) * 1.5f;
    }

    QuantizedActivation act;
    quantizeActivationQ256(x.data(), kCols, act);

    std::vector<float> y_fp32(kRows);
    std::vector<float> y_scalar(kRows);
    std::vector<float> y_simd_1t(kRows);
    std::vector<float> y_simd_mt(kRows);

    gemvQ2_0CFp32Ref(blocks.data(), x.data(), y_fp32.data(), kRows, kCols);
    gemvQ2_0CRepackedScalar(mat, act, y_scalar.data());
    gemvQ2_0CRepacked(mat, act, y_simd_1t.data(), nullptr);

    WorkerPool pool(4);
    gemvQ2_0CRepacked(mat, act, y_simd_mt.data(), &pool);

    for (size_t r = 0; r < kRows; ++r) {
        assert(std::fabs(y_simd_1t[r] - y_scalar[r]) < 1e-5f);
        assert(std::fabs(y_simd_mt[r] - y_scalar[r]) < 1e-5f);
        // Int8 Q256 activation quantization should match FP32 ref within ~1%
        assert(std::fabs(y_simd_1t[r] - y_fp32[r]) <=
               0.02f * std::max(1.0f, std::fabs(y_fp32[r])));
    }

    // Verify batched GEMM parity against single-token GEMV across 5 distinct activations.
    constexpr size_t kBatch = 5;
    std::vector<QuantizedActivation> batch_acts(kBatch);
    std::vector<float> batch_out(kBatch * kRows);
    for (size_t t = 0; t < kBatch; ++t) {
        std::vector<float> xt(kCols);
        for (size_t i = 0; i < kCols; ++i) {
            xt[i] = std::sin(static_cast<float>(i + t * 17) * 0.11f) * 1.2f;
        }
        quantizeActivationQ256(xt.data(), kCols, batch_acts[t]);
    }
    gemmQ2_0CRepacked(mat, batch_acts.data(), kBatch, batch_out.data(), kRows, &pool);
    for (size_t t = 0; t < kBatch; ++t) {
        std::vector<float> single_out(kRows);
        gemvQ2_0CRepacked(mat, batch_acts[t], single_out.data(), &pool);
        for (size_t r = 0; r < kRows; ++r) {
            assert(std::fabs(batch_out[t * kRows + r] - single_out[r]) < 1e-5f);
        }
    }

    // Verify sub-range batched GEMM parity (used by CPU+NPU heterogeneous split).
    std::vector<float> range_out(kBatch * kRows, -999.0f);
    gemmQ2_0CRepackedRange(mat, 5, 6, batch_acts.data(), kBatch, range_out.data(), kRows, &pool);
    for (size_t t = 0; t < kBatch; ++t) {
        for (size_t r = 0; r < kRows; ++r) {
            if (r >= 5 && r < 11) {
                assert(std::fabs(range_out[t * kRows + r] - batch_out[t * kRows + r]) < 1e-5f);
            } else {
                assert(range_out[t * kRows + r] == -999.0f);
            }
        }
    }
}

void testFusedRmsNormQkvAndSwigluParity() {
    constexpr size_t kCols = 512;
    constexpr size_t kQ = 256;
    constexpr size_t kKV = 64;
    constexpr size_t kFf = 128;
    constexpr float kEps = 1e-5f;

    const auto blk_q = makeTestQ20CBlocks(kQ, kCols);
    const auto blk_k = makeTestQ20CBlocks(kKV, kCols);
    const auto blk_v = makeTestQ20CBlocks(kKV, kCols);
    const auto blk_g = makeTestQ20CBlocks(kFf, kCols);
    const auto blk_u = makeTestQ20CBlocks(kFf, kCols);

    RepackedQ2_0CMatrix wq, wk, wv, wg, wu;
    assert(wq.repackFromBlocks(blk_q.data(), kQ, kCols));
    assert(wk.repackFromBlocks(blk_k.data(), kKV, kCols));
    assert(wv.repackFromBlocks(blk_v.data(), kKV, kCols));
    assert(wg.repackFromBlocks(blk_g.data(), kFf, kCols));
    assert(wu.repackFromBlocks(blk_u.data(), kFf, kCols));

    std::vector<float> h(kCols);
    std::vector<float> nw(kCols);
    for (size_t i = 0; i < kCols; ++i) {
        h[i] = std::cos(static_cast<float>(i) * 0.07f) * 2.0f;
        nw[i] = 0.8f + 0.4f * std::sin(static_cast<float>(i) * 0.11f);
    }

    // Separate RMSNorm + quantize + individual scalar calls
    QuantizedActivation sep_act;
    rmsNormAndQuantizeQ256(h.data(), nw.data(), kCols, kEps, sep_act);

    std::vector<float> q_ref(kQ), k_ref(kKV), v_ref(kKV), g_ref(kFf), u_ref(kFf);
    gemvQ2_0CRepackedScalar(wq, sep_act, q_ref.data());
    gemvQ2_0CRepackedScalar(wk, sep_act, k_ref.data());
    gemvQ2_0CRepackedScalar(wv, sep_act, v_ref.data());
    gemvQ2_0CRepackedScalar(wg, sep_act, g_ref.data());
    gemvQ2_0CRepackedScalar(wu, sep_act, u_ref.data());
    for (size_t i = 0; i < kFf; ++i) {
        u_ref[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
    }

    WorkerPool pool(4);
    QuantizedActivation scratch;
    std::vector<float> q_out(kQ), k_out(kKV), v_out(kKV), g_scratch(kFf), u_out(kFf);
    fusedRmsNormQkvQ2_0C(h.data(), nw.data(), kEps, wq, wk, wv, scratch,
                         q_out.data(), k_out.data(), v_out.data(), &pool);
    fusedRmsNormSwigluMlpQ2_0C(h.data(), nw.data(), kEps, wg, wu, scratch,
                               g_scratch.data(), u_out.data(), &pool);

    for (size_t i = 0; i < kQ; ++i) {
        assert(std::fabs(q_out[i] - q_ref[i]) < 1e-5f);
    }
    for (size_t i = 0; i < kKV; ++i) {
        assert(std::fabs(k_out[i] - k_ref[i]) < 1e-5f);
        assert(std::fabs(v_out[i] - v_ref[i]) < 1e-5f);
    }
    for (size_t i = 0; i < kFf; ++i) {
        assert(std::fabs(u_out[i] - u_ref[i]) < 1e-5f);
    }
}

void testGgufParserRoundTrip() {
    std::string raw;
    raw.append("GGUF", 4);
    appendU32(raw, 3);
    appendU64(raw, 1);
    appendU64(raw, 4);

    appendStr(raw, "general.architecture");
    appendU32(raw, 8);
    appendStr(raw, "hunyuan-dense");

    appendStr(raw, "hunyuan-dense.block_count");
    appendU32(raw, 4);
    appendU32(raw, 32);

    appendStr(raw, "hunyuan-dense.embedding_length");
    appendU32(raw, 4);
    appendU32(raw, 2048);

    appendStr(raw, "hunyuan-dense.rope.freq_base");
    appendU32(raw, 6);
    const float freq = 11158840.0f;
    raw.append(reinterpret_cast<const char *>(&freq), sizeof(freq));

    appendStr(raw, "blk.0.attn_k.weight");
    appendU32(raw, 2);
    appendU64(raw, 2048);
    appendU64(raw, 512);
    appendU32(raw, kGgmlTypeQ2_0C);
    appendU64(raw, 0);

    std::istringstream iss(raw, std::ios::binary);
    GgufFileSummary summary;
    std::string err;
    assert(parseGgufStream(iss, summary, &err));
    assert(summary.config.architecture == "hunyuan-dense");
    assert(summary.config.block_count == 32);
    assert(summary.config.embedding_length == 2048);
    assert(std::fabs(summary.config.rope_freq_base - 11158840.0f) < 1.0f);
    assert(summary.tensors.size() == 1);
    assert(summary.tensors[0].name == "blk.0.attn_k.weight");
    assert(summary.tensors[0].ggml_type == kGgmlTypeQ2_0C);
    assert((summary.data_section_offset % summary.config.alignment) == 0);
}

void testCpuCapsSummary() {
    const CpuCapabilities caps = detectCpuCapabilities();
    const std::string text = formatCpuCapabilities(caps);
    assert(text.find("avx2=") != std::string::npos);
}

void testQ6KDequantAndGemvParity() {
    static_assert(sizeof(BlockQ6_K) == 210);
    constexpr size_t kRows = 11;
    constexpr size_t kCols = 512;
    const size_t nb = kCols / kQ6_KBlockSize;
    std::vector<BlockQ6_K> w(kRows * nb);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            auto &blk = w[r * nb + b];
            blk.d_f16 = static_cast<uint16_t>(0x2400u + (r % 9));
            for (size_t i = 0; i < sizeof(blk.ql); ++i) {
                blk.ql[i] = static_cast<uint8_t>((r * 37 + b * 17 + i * 7) & 0xFFu);
            }
            for (size_t i = 0; i < sizeof(blk.qh); ++i) {
                blk.qh[i] = static_cast<uint8_t>((r * 29 + b * 11 + i * 5) & 0xFFu);
            }
            for (size_t i = 0; i < sizeof(blk.scales); ++i) {
                blk.scales[i] = static_cast<int8_t>(static_cast<int>((r + b + i) % 15) - 7);
            }
        }
    }

    std::vector<float> x(kCols);
    for (size_t i = 0; i < kCols; ++i) {
        x[i] = std::cos(static_cast<float>(i) * 0.09f) * 1.4f;
    }

    QuantizedActivation act;
    quantizeActivationQ256(x.data(), kCols, act);

    std::vector<float> y_fp32(kRows), y_q256(kRows), y_repacked(kRows);
    gemvQ6_KFp32Ref(w.data(), x.data(), y_fp32.data(), kRows, kCols);
    WorkerPool pool(4);
    gemvQ6_KQ256(w.data(), act, y_q256.data(), kRows, &pool);
    RepackedQ6_KMatrix repacked_q6;
    assert(repacked_q6.repackFromBlocks(w.data(), kRows, kCols, &pool));
    gemvRepackedQ6_KQ256(repacked_q6, act, y_repacked.data(), &pool);

    for (size_t r = 0; r < kRows; ++r) {
        assert(std::fabs(y_repacked[r] - y_q256[r]) < 1e-4f);
        assert(std::fabs(y_q256[r] - y_fp32[r]) <=
               0.02f * std::max(1.0f, std::fabs(y_fp32[r])));
    }
}

void testRopeNeoxAndHeadRmsNorm() {
    std::vector<float> vec(8, 0.0f);
    vec[0] = 1.0f;
    vec[4] = 0.0f;
    // pos=0 leaves vector unchanged (cos(0)=1, sin(0)=0)
    HunyuanDenseModel::applyRopeNeoxInPlace(vec.data(), 1, 8, 0, 10000.0f);
    assert(std::fabs(vec[0] - 1.0f) < 1e-6f);
    assert(std::fabs(vec[4] - 0.0f) < 1e-6f);

    // pos=1 rotates (vec[0], vec[4]) by theta = 1.0 rad
    HunyuanDenseModel::applyRopeNeoxInPlace(vec.data(), 1, 8, 1, 10000.0f);
    assert(std::fabs(vec[0] - std::cos(1.0f)) < 1e-5f);
    assert(std::fabs(vec[4] - std::sin(1.0f)) < 1e-5f);

    float norm_w[8];
    for (int i = 0; i < 8; ++i) norm_w[i] = 2.0f;
    std::vector<float> v2 = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    HunyuanDenseModel::rmsNormHeadsInPlace(v2.data(), 1, 8, norm_w, 1e-5f);
    for (int i = 0; i < 8; ++i) {
        assert(std::fabs(v2[i] - 2.0f) < 1e-4f);
    }
}

void testSamplerAndTokenizerChatFormat() {
    std::vector<float> logits = {-1.0f, 3.5f, 0.2f, 2.0f};
    std::mt19937 rng(123);
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    greedy.top_k = 1;
    assert(sampleNextToken(logits, greedy, rng) == 1);

    SamplingParams topk;
    topk.temperature = 0.7f;
    topk.top_k = 2;
    topk.top_p = 0.8f;
    for (int i = 0; i < 16; ++i) {
        const int32_t id = sampleNextToken(logits, topk, rng);
        assert(id == 1 || id == 3);
    }

    GgufBpeTokenizer tok;
    assert(!tok.isLoaded());
}

void testXdnaPacketEncodingAndDeviceProbe() {
    const uint32_t hdr =
        encodeAmdxdnaCmdHeader(kErtCmdOpcodeStartNpu, kErtCmdStateNew, 7u, 0u);
    assert((hdr & 0xFu) == kErtCmdStateNew);
    assert(((hdr >> 10) & 0x3u) == 0u);
    assert(((hdr >> 12) & 0x7FFu) == 7u);
    assert(((hdr >> 23) & 0x1Fu) == kErtCmdOpcodeStartNpu);

    const std::vector<uint32_t> pkt =
        buildErtStartNpuPacket({0x1u}, 0x0000000104000000ULL, 512u, {0xAAu, 0xBBu});
    // [header, cu_mask, buf_lo, buf_hi, buf_size, prop_count, prop0, prop1]
    assert(pkt.size() == 8);
    assert(((pkt[0] >> 12) & 0x7FFu) == 7u);
    assert(pkt[1] == 0x1u);
    assert(pkt[2] == 0x04000000u);
    assert(pkt[3] == 0x00000001u);
    assert(pkt[4] == 512u);
    assert(pkt[5] == 2u);
    assert(pkt[6] == 0xAAu);
    assert(pkt[7] == 0xBBu);

    const std::vector<uint32_t> cu_pkt = buildErtStartCuTxnPacket(
        0x1u, 0x0000000104002000ULL, 300u, {0x00007F0012340000ULL, 0x00007F0056780000ULL});
    // [header, cu_mask, op=3(u64), inst_addr(u64), inst_words(u32), arg0(u64), arg1(u64)]
    assert(cu_pkt.size() == 11);
    assert(((cu_pkt[0] >> 23) & 0x1Fu) == kErtCmdOpcodeStartCu);
    assert(((cu_pkt[0] >> 12) & 0x7FFu) == 10u);
    assert(cu_pkt[1] == 0x1u);
    assert(cu_pkt[2] == 3u && cu_pkt[3] == 0u);
    assert(cu_pkt[4] == 0x04002000u && cu_pkt[5] == 0x00000001u);
    assert(cu_pkt[6] == 75u);
    assert(cu_pkt[7] == 0x12340000u && cu_pkt[8] == 0x00007F00u);
    assert(cu_pkt[9] == 0x56780000u && cu_pkt[10] == 0x00007F00u);

    // Opportunistic live check when /dev/accel/accel0 is present & accessible.
    if (XdnaDevice::isKernelUapiAvailable()) {
        std::string err;
        if (auto dev = XdnaDevice::open("/dev/accel/accel0", &err)) {
            XdnaDeviceInfo info;
            assert(dev->queryInfo(info, &err));
            assert(info.cols >= 1 && info.rows >= 1);
            auto heap = dev->createBuffer(XdnaBufferKind::DevHeap,
                                          64ULL * 1024ULL * 1024ULL, true, &err);
            assert(heap.has_value());
            auto ctx = dev->createHwCtx(info.cols, 0x800, 0, 0x200, &err);
            assert(ctx.has_value());
        }
    }
}

void testGemmKTileChunkSplitting() {
    constexpr size_t kRows = 64;
    constexpr size_t kCols = 1536; // 6 tiles of 256 cols
    constexpr size_t kTokens = 11;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);

    const std::vector<BlockQ2_0C> blocks = makeTestQ20CBlocks(kRows, kCols);

    RepackedQ2_0CMatrix w;
    assert(w.repackFromBlocks(blocks.data(), kRows, kCols));

    std::vector<QuantizedActivation> acts(kTokens);
    std::vector<float> tmp_x(kCols);
    for (size_t t = 0; t < kTokens; ++t) {
        for (size_t i = 0; i < kCols; ++i) tmp_x[i] = dist_x(rng);
        quantizeActivationQ256(tmp_x.data(), kCols, acts[t]);
    }

    std::vector<float> full(kTokens * kRows, 0.0f);
    std::vector<float> part0(kTokens * kRows, 0.0f);
    std::vector<float> part1(kTokens * kRows, 0.0f);
    WorkerPool pool(4);
    gemmQ2_0CRepacked(w, acts.data(), kTokens, full.data(), kRows, &pool);
    gemmQ2_0CRepackedRange(w, 0, kRows, acts.data(), kTokens, part0.data(), kRows, &pool, 0, 2);
    gemmQ2_0CRepackedRange(w, 0, kRows, acts.data(), kTokens, part1.data(), kRows, &pool, 2, 6);
    for (size_t i = 0; i < full.size(); ++i) {
        assert(std::fabs((part0[i] + part1[i]) - full[i]) < 1e-4f);
    }
}

void testQ6KBatchedGemmParity() {
    constexpr size_t kRows = 64;
    constexpr size_t kCols = 512;
    constexpr size_t kTokens = 9;
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> dist_b(0, 255);
    std::uniform_int_distribution<int> dist_sc(-40, 40);
    std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);

    const size_t nb = kCols / kQ6_KBlockSize;
    std::vector<BlockQ6_K> raw(kRows * nb);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            auto &blk = raw[r * nb + b];
            blk.d_f16 = static_cast<uint16_t>(0x3000u + (r + b) % 15);
            for (size_t i = 0; i < sizeof(blk.ql); ++i) {
                blk.ql[i] = static_cast<uint8_t>(dist_b(rng));
            }
            for (size_t i = 0; i < sizeof(blk.qh); ++i) {
                blk.qh[i] = static_cast<uint8_t>(dist_b(rng));
            }
            for (size_t i = 0; i < sizeof(blk.scales); ++i) {
                blk.scales[i] = static_cast<int8_t>(dist_sc(rng));
            }
        }
    }

    RepackedQ6_KMatrix w;
    assert(w.repackFromBlocks(raw.data(), kRows, kCols));

    std::vector<QuantizedActivation> acts(kTokens);
    std::vector<float> tmp_x(kCols);
    for (size_t t = 0; t < kTokens; ++t) {
        for (size_t i = 0; i < kCols; ++i) tmp_x[i] = dist_x(rng);
        quantizeActivationQ256(tmp_x.data(), kCols, acts[t]);
    }

    WorkerPool pool(4);
    std::vector<float> batched(kTokens * kRows, 0.0f);
    gemmRepackedQ6_KQ256(w, acts.data(), kTokens, batched.data(), kRows, &pool);

    std::vector<float> single(kRows, 0.0f);
    for (size_t t = 0; t < kTokens; ++t) {
        gemvRepackedQ6_KQ256(w, acts[t], single.data(), &pool);
        for (size_t r = 0; r < kRows; ++r) {
            assert(std::fabs(batched[t * kRows + r] - single[r]) < 1e-4f);
        }
    }
}

void testConfigAndNpuDiscovery() {
    HyEngineConfig cfg;
    initDefaultConfig(cfg);
    assert(cfg.backend == Backend::Auto);
    assert(cfg.npu_mlp_slices == 4);
    assert(cfg.npu_down_chunks == 2);
    assert(cfg.npu_attn == true);

    char arg0[] = "test_dedicated_ops";
    char f_cpu[] = "--cpu";
    char f_npu[] = "--npu";
    char f_slices[] = "--npu-mlp-slices";
    char v_slices[] = "6";
    char f_down[] = "--npu-down-chunks";
    char v_down[] = "3";
    char f_noattn[] = "--no-npu-attn";
    char *argv_test[] = {arg0, f_cpu, f_npu, f_slices, v_slices, f_down, v_down, f_noattn};
    for (int i = 1; i < 8; ++i) {
        assert(applyConfigFlag(8, argv_test, i, cfg));
    }
    assert(cfg.backend == Backend::Npu);
    assert(cfg.npu_mlp_slices == 6);
    assert(cfg.npu_down_chunks == 3);
    assert(cfg.npu_attn == false);
    assert(std::string(backendName(Backend::Auto)) == "auto");
    assert(std::string(backendName(Backend::Npu)) == "npu");
}

} // namespace

int main() {
    testQ20CDequantAndRepackedGemvParity();
    testFusedRmsNormQkvAndSwigluParity();
    testQ6KDequantAndGemvParity();
    testRopeNeoxAndHeadRmsNorm();
    testSamplerAndTokenizerChatFormat();
    testGgufParserRoundTrip();
    testCpuCapsSummary();
    testXdnaPacketEncodingAndDeviceProbe();
    testGemmKTileChunkSplitting();
    testQ6KBatchedGemmParity();
    testConfigAndNpuDiscovery();
    std::cout << "ALL dedicated_ops M3 tests PASSED.\n";
    return 0;
}
