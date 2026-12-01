#include "hy_engine/bpe_tokenizer.hpp"
#include "hy_engine/config.hpp"
#include "hy_engine/cpu_caps.hpp"
#include "hy_engine/gguf_loader.hpp"
#include "hy_engine/http_server.hpp"
#include "hy_engine/hunyuan_dense.hpp"
#include "hy_engine/npu_q2_gemm.hpp"
#include "hy_engine/q2_0c.hpp"
#include "hy_engine/thread_pool.hpp"
#include "hy_engine/xdna_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void printProfileLine(const char *tag, const shadowbar::hy_engine::ForwardProfile &p) {
    const double sum = p.embd_ms + p.qkv_ms + p.rope_norm_ms + p.attn_ms +
                       p.wo_ms + p.mlp_ms + p.lm_head_ms;
    std::cout << tag << ": total=" << sum << "ms [embd=" << p.embd_ms
              << " qkv=" << p.qkv_ms << " rope_norm=" << p.rope_norm_ms
              << " attn=" << p.attn_ms << " wo=" << p.wo_ms
              << " mlp=" << p.mlp_ms << " lm_head=" << p.lm_head_ms << "]\n";
}

struct NpuPrefillOpts {
    std::string pdi_path;
    std::string insts_path;
    size_t mlp_slices = 4;
    size_t down_chunks = 2;
    bool enable_attn_proj = true;
    bool explicit_flag = false;
    bool enabled() const { return !pdi_path.empty() && !insts_path.empty(); }
};

bool parsePrefillFlag(int argc, char **argv, int &i, NpuPrefillOpts &opts) {
    const std::string a = argv[i];
    if (a == "--npu-prefill" && i + 2 < argc) {
        opts.pdi_path = argv[++i];
        opts.insts_path = argv[++i];
        opts.explicit_flag = true;
        if (i + 1 < argc && argv[i + 1][0] != '-') {
            opts.mlp_slices = static_cast<size_t>(std::atoi(argv[++i]));
        }
        return true;
    }
    if (a == "--npu-down" && i + 1 < argc) {
        opts.down_chunks = static_cast<size_t>(std::atoi(argv[++i]));
        return true;
    }
    if (a == "--npu-attn") {
        opts.enable_attn_proj = true;
        return true;
    }
    return false;
}

NpuPrefillOpts mergeNpuOpts(const shadowbar::hy_engine::HyEngineConfig &cfg,
                            const NpuPrefillOpts &cli_opts) {
    NpuPrefillOpts out;
    out.pdi_path = !cli_opts.pdi_path.empty() ? cli_opts.pdi_path : cfg.npu_pdi;
    out.insts_path = !cli_opts.insts_path.empty() ? cli_opts.insts_path : cfg.npu_insts;
    out.mlp_slices = cli_opts.explicit_flag ? cli_opts.mlp_slices : cfg.npu_mlp_slices;
    out.down_chunks = cli_opts.explicit_flag ? cli_opts.down_chunks : cfg.npu_down_chunks;
    out.enable_attn_proj = cfg.npu_attn || cli_opts.enable_attn_proj;
    out.explicit_flag = cli_opts.explicit_flag;
    return out;
}

template <typename Target>
bool maybeEnableNpuForTarget(Target &target,
                             const shadowbar::hy_engine::HyEngineConfig &cfg,
                             const NpuPrefillOpts &cli_opts,
                             const char *argv0,
                             std::string &note_out,
                             std::string *err_out) {
    using namespace shadowbar::hy_engine;
    const NpuPrefillOpts opts = mergeNpuOpts(cfg, cli_opts);
    const bool strict = opts.explicit_flag || (cfg.backend == Backend::Npu);

    if (!opts.explicit_flag && cfg.backend == Backend::Cpu) {
        note_out = "cpu";
        return true;
    }

    std::string pdi = opts.pdi_path;
    std::string insts = opts.insts_path;
    if (pdi.empty() || insts.empty()) {
        if (!findDefaultNpuArtifacts(pdi, insts, argv0)) {
            if (strict) {
                if (err_out) *err_out = "未找到 XDNA2 NPU 固件 (kernel.pdi / insts.bin)，请用 --npu-prefill 或安装 npu 固件";
                return false;
            }
            note_out = "cpu (no-pdi)";
            return true;
        }
    }

    std::string nerr;
    if (!target.enableNpuPrefill(pdi, insts, 64, opts.mlp_slices, cfg.npu_device, &nerr,
                                 opts.down_chunks, opts.enable_attn_proj)) {
        if (strict) {
            if (err_out) *err_out = nerr.empty() ? "failed to enable XDNA2 NPU" : nerr;
            return false;
        }
        note_out = "cpu (npu-unavailable)";
        return true;
    }
    note_out = "npu+cpu";
    return true;
}

int runEvalTokens(const std::string &model_path,
                  const std::string &tokens_csv,
                  size_t gen_steps,
                  size_t threads,
                  bool profile,
                  const shadowbar::hy_engine::HyEngineConfig &cfg,
                  const NpuPrefillOpts &npu_opts,
                  const char *argv0) {
    using namespace shadowbar::hy_engine;
    using Clock = std::chrono::steady_clock;

    std::vector<int32_t> prompt_tokens;
    std::stringstream ss(tokens_csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            prompt_tokens.push_back(std::atoi(tok.c_str()));
        }
    }
    if (prompt_tokens.empty()) {
        std::cerr << "Error: empty token list\n";
        return 1;
    }

    const auto t_load0 = Clock::now();
    HunyuanDenseModel model;
    std::string err;
    if (!model.loadFromGguf(model_path, threads, &err)) {
        std::cerr << "Error loading model: " << err << "\n";
        return 1;
    }
    std::string npu_note;
    if (!maybeEnableNpuForTarget(model, cfg, npu_opts, argv0, npu_note, &err)) {
        std::cerr << "Error enabling NPU prefill: " << err << "\n";
        return 1;
    }
    const double load_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_load0).count();

    auto kv = model.createKvCache(std::max<size_t>(512, prompt_tokens.size() + gen_steps + 16));
    std::vector<float> logits;
    int32_t next_tok = 0;
    ForwardProfile pf_prof, dec_prof;

    const auto t_pf0 = Clock::now();
    if (!model.prefillTokens(prompt_tokens, 0, kv, &logits, &next_tok,
                             profile ? &pf_prof : nullptr)) {
        std::cerr << "Error during prefillTokens\n";
        return 1;
    }
    const double prefill_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_pf0).count();

    const int32_t eos_id = static_cast<int32_t>(model.config().eos_token_id);
    std::vector<int32_t> generated;
    if (next_tok != eos_id) {
        generated.push_back(next_tok);
    }

    const auto t_dec0 = Clock::now();
    size_t pos = prompt_tokens.size();
    size_t dec_steps = 0;
    for (size_t s = 1; s < gen_steps && next_tok != eos_id; ++s) {
        if (!model.forwardToken(next_tok, pos, kv, &logits, &next_tok,
                                profile ? &dec_prof : nullptr)) {
            std::cerr << "Error during decode step " << s << "\n";
            return 1;
        }
        ++pos;
        ++dec_steps;
        if (next_tok == eos_id) {
            break;
        }
        generated.push_back(next_tok);
    }
    const double decode_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();

    std::cout << std::fixed << std::setprecision(2)
              << "load_repack_ms=" << load_ms
              << " prefill_ms=" << prefill_ms
              << " (" << prompt_tokens.size() << " tok)";
    if (dec_steps > 0 && decode_ms > 0.0) {
        std::cout << " decode_tok_s=" << (dec_steps * 1000.0 / decode_ms)
                  << " (" << dec_steps << " tok in " << decode_ms << " ms)";
    }
    std::cout << "\ngenerated_ids=";
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << generated[i];
    }
    std::cout << "\n";
    if (profile) {
        printProfileLine("prefill_prof", pf_prof);
        printProfileLine("decode_prof", dec_prof);
    }
    return 0;
}

int runStandaloneTranslate(const std::string &model_path,
                           const std::string &prompt_text,
                           int max_tokens,
                           size_t threads,
                           bool profile,
                           const shadowbar::hy_engine::HyEngineConfig &cfg,
                           const NpuPrefillOpts &npu_opts,
                           const char *argv0) {
    using namespace shadowbar::hy_engine;
    using Clock = std::chrono::steady_clock;

    const auto t0 = Clock::now();
    StandaloneTranslatorRuntime rt;
    std::string err;
    if (!rt.load(model_path, 2048, threads, &err)) {
        std::cerr << "Error loading runtime: " << err << "\n";
        return 1;
    }
    std::string npu_note;
    if (!maybeEnableNpuForTarget(rt, cfg, npu_opts, argv0, npu_note, &err)) {
        std::cerr << "Error enabling NPU prefill: " << err << "\n";
        return 1;
    }
    const double load_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.top_k = 1;
    std::string output;
    StandaloneTranslatorRuntime::GenerateStats stats;
    const std::vector<std::pair<std::string, std::string>> msgs = {{"user", prompt_text}};
    if (!rt.generateChat(msgs, max_tokens, sp, {}, output, &stats)) {
        std::cerr << "Error generating translation\n";
        return 1;
    }

    const double dec_tok_s =
        (stats.decode_ms > 0.0 && stats.completion_tokens > 1)
            ? ((stats.completion_tokens - 1) * 1000.0 / stats.decode_ms)
            : 0.0;
    std::cout << std::fixed << std::setprecision(2)
              << "load_ms=" << load_ms
              << " prompt_tok=" << stats.prompt_tokens
              << " cached_prefix=" << stats.cached_prefix_tokens
              << " prefill_ms=" << stats.prefill_ms
              << " gen_tok=" << stats.completion_tokens
              << " decode_ms=" << stats.decode_ms
              << " decode_tok_s=" << dec_tok_s << "\n"
              << output << "\n";
    if (profile) {
        printProfileLine("phase_prof", stats.profile);
        if (rt.model().isNpuPrefillEnabled() && rt.model().npuEngine()) {
            double watts = 0.0;
            XdnaDeviceInfo info;
            std::string dummy;
            rt.model().npuEngine()->device().queryPowerWatts(watts, &dummy);
            rt.model().npuEngine()->device().queryInfo(info, &dummy);
            std::cout << "npu_prefill: " << formatXdnaDeviceInfo(info)
                      << " power=" << watts << "W\n";
        }
    }
    return 0;
}

int runConcurrentBench(const std::string &model_path,
                       size_t concurrency,
                       int max_tokens,
                       size_t threads,
                       const shadowbar::hy_engine::HyEngineConfig &cfg,
                       const NpuPrefillOpts &npu_opts,
                       const char *argv0) {
    using namespace shadowbar::hy_engine;
    using Clock = std::chrono::steady_clock;

    if (concurrency == 0) {
        std::cerr << "Invalid concurrency=0\n";
        return 1;
    }

    static const char *kTopics[] = {
        "Artificial intelligence hardware acceleration combines heterogeneous CPU vector engines with dedicated neural processing units to achieve higher energy efficiency, lower thermal throttling, and balanced system throughput across desktop Linux devices.",
        "Distributed continuous batching schedulers aggregate active autoregressive token generation steps alongside incoming prefill sequences into shared matrix multiplications, maximizing compute intensity and memory bandwidth reuse.",
        "Modern kernel drivers expose direct user-space command queues and DMA buffer synchronization primitives so dedicated accelerators can execute batched integer dot products concurrently with host SIMD threads.",
        "Low-bit quantization schemes such as two-bit per-channel weight packing shrink transformer footprints below system last-level cache boundaries while preserving translation fluency across dozens of language pairs.",
        "Spatial dataflow arrays partition matrix dimensions across two-dimensional compute tile grids interconnected by high-bandwidth memory routers, eliminating host cache contention under multi-tenant serving workloads.",
        "Asynchronous streaming endpoints decouple network socket handling from neural scheduler iterations, enabling tens of concurrent clients to receive low-jitter server-sent events simultaneously.",
        "Balanced CPU and accelerator partitioning dynamically shifts projection slices between vector cores and NPU arrays according to active request batch sizes and real-time thermal envelopes.",
        "Zero-copy memory mapping combined with parallel weight repacking cuts cold model initialization overhead down to a few hundred milliseconds on NVMe storage and modern desktop processors.",
    };
    const size_t n_topics = sizeof(kTopics) / sizeof(kTopics[0]);

    std::vector<std::vector<std::pair<std::string, std::string>>> prompts(concurrency);
    for (size_t i = 0; i < concurrency; ++i) {
        std::string text = "Segment " + std::to_string(i + 1) +
                           " — Translate accurately into Chinese: " +
                           kTopics[i % n_topics];
        prompts[i] = {{"user", std::move(text)}};
    }

    const auto t_load0 = Clock::now();
    StandaloneTranslatorRuntime rt;
    std::string err;
    const size_t slots = std::max<size_t>(16, concurrency);
    if (!rt.load(model_path, 1024, threads, &err, slots)) {
        std::cerr << "Error loading runtime: " << err << "\n";
        return 1;
    }
    std::string npu_note;
    if (!maybeEnableNpuForTarget(rt, cfg, npu_opts, argv0, npu_note, &err)) {
        std::cerr << "Error enabling NPU prefill: " << err << "\n";
        return 1;
    }
    const double load_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_load0).count();

    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.top_k = 1;

    // Warm up caches once (not counted in comparison).
    {
        std::string warm_out;
        rt.generateChat({{"user", "Warmup: Hello world."}}, 4, sp, {}, warm_out, nullptr);
    }

    // Mode A: Serial baseline (simulates 1-slot blocking server)
    std::vector<std::string> serial_outs(concurrency);
    size_t serial_gen_toks = 0;
    size_t serial_prompt_toks = 0;
    const auto ts0 = Clock::now();
    for (size_t i = 0; i < concurrency; ++i) {
        StandaloneTranslatorRuntime::GenerateStats st;
        if (!rt.generateChat(prompts[i], max_tokens, sp, {}, serial_outs[i], &st)) {
            std::cerr << "Serial request " << i << " failed\n";
            return 1;
        }
        serial_gen_toks += static_cast<size_t>(st.completion_tokens);
        serial_prompt_toks += static_cast<size_t>(st.prompt_tokens);
    }
    const double serial_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();

    // Mode B: True Concurrent Continuous Batching (fresh prompts with unique tag so zero LCP cheat)
    std::vector<std::vector<std::pair<std::string, std::string>>> conc_prompts(concurrency);
    for (size_t i = 0; i < concurrency; ++i) {
        std::string text = "Batch #" + std::to_string(i + 1) +
                           " — Translate accurately into Chinese: " +
                           kTopics[i % n_topics];
        conc_prompts[i] = {{"user", std::move(text)}};
    }

    std::vector<std::string> conc_outs(concurrency);
    std::vector<StandaloneTranslatorRuntime::GenerateStats> conc_stats(concurrency);
    std::vector<std::thread> clients;
    clients.reserve(concurrency);
    std::atomic<bool> start_go{false};
    std::atomic<size_t> ready_cnt{0};
    std::atomic<size_t> fail_cnt{0};

    for (size_t i = 0; i < concurrency; ++i) {
        clients.emplace_back([&, i]() {
            ready_cnt.fetch_add(1, std::memory_order_release);
            while (!start_go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            if (!rt.generateChat(conc_prompts[i], max_tokens, sp, {}, conc_outs[i], &conc_stats[i])) {
                fail_cnt.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    while (ready_cnt.load(std::memory_order_acquire) < concurrency) {
        std::this_thread::yield();
    }
    const auto tc0 = Clock::now();
    start_go.store(true, std::memory_order_release);
    for (auto &th : clients) {
        th.join();
    }
    const double conc_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();

    if (fail_cnt.load() > 0) {
        std::cerr << "Concurrent benchmark failures: " << fail_cnt.load() << "\n";
        return 1;
    }

    size_t conc_gen_toks = 0;
    size_t conc_prompt_toks = 0;
    double sum_ttft = 0.0;
    double sum_lat = 0.0;
    for (size_t i = 0; i < concurrency; ++i) {
        conc_gen_toks += static_cast<size_t>(conc_stats[i].completion_tokens);
        conc_prompt_toks += static_cast<size_t>(conc_stats[i].prompt_tokens);
        sum_ttft += conc_stats[i].prefill_ms;
        sum_lat += conc_stats[i].prefill_ms + conc_stats[i].decode_ms;
    }

    const double serial_gen_tps = serial_gen_toks * 1000.0 / serial_ms;
    const double conc_gen_tps = conc_gen_toks * 1000.0 / conc_ms;
    const double serial_all_tps = (serial_prompt_toks + serial_gen_toks) * 1000.0 / serial_ms;
    const double conc_all_tps = (conc_prompt_toks + conc_gen_toks) * 1000.0 / conc_ms;

    std::cout << std::fixed << std::setprecision(2)
              << "load_ms=" << load_ms
              << " concurrency=" << concurrency
              << " threads=" << threads
              << " npu=" << (rt.model().isNpuPrefillEnabled() ? "ON" : "OFF") << "\n"
              << "  Serial (1-slot)     : wall=" << serial_ms << " ms, gen_tok=" << serial_gen_toks
              << ", agg_gen=" << serial_gen_tps << " tok/s, agg_total=" << serial_all_tps
              << " tok/s\n"
              << "  Concurrent (batched): wall=" << conc_ms << " ms, gen_tok=" << conc_gen_toks
              << ", agg_gen=" << conc_gen_tps << " tok/s, agg_total=" << conc_all_tps
              << " tok/s (" << (conc_gen_tps / serial_gen_tps) << "x gen speedup, "
              << (serial_ms / conc_ms) << "x wall speedup)\n"
              << "  Latency (concurrent): avg_ttft=" << (sum_ttft / concurrency)
              << " ms, avg_e2e=" << (sum_lat / concurrency) << " ms\n"
              << "  Sample[0] serial    : " << serial_outs[0].substr(0, 120) << "\n"
              << "  Sample[0] concurrent: " << conc_outs[0].substr(0, 120) << "\n";
    printProfileLine("  Batch profile[0]    ", conc_stats[0].profile);

    if (rt.model().isNpuPrefillEnabled() && rt.model().npuEngine()) {
        double watts = 0.0;
        XdnaDeviceInfo info;
        std::string dummy;
        rt.model().npuEngine()->device().queryPowerWatts(watts, &dummy);
        rt.model().npuEngine()->device().queryInfo(info, &dummy);
        std::cout << "  NPU state           : " << formatXdnaDeviceInfo(info)
                  << " power=" << watts << "W\n";
    }
    return 0;
}

int runMatrixBench(size_t threads) {
    using namespace shadowbar::hy_engine;
    using Clock = std::chrono::steady_clock;

    constexpr size_t kEmbd = 2048;
    constexpr size_t kKvOut = 512;
    constexpr size_t kFf = 6144;
    constexpr size_t kIters = 160;

    auto make_blocks = [](size_t rows, size_t cols) {
        const size_t nblk = rows * (cols / kQ2_0CBlockSize);
        std::vector<BlockQ2_0C> blks(nblk);
        for (size_t r = 0; r < rows; ++r) {
            const uint16_t d = static_cast<uint16_t>(0x3000u + (r % 17));
            for (size_t b = 0; b < cols / kQ2_0CBlockSize; ++b) {
                auto &blk = blks[r * (cols / kQ2_0CBlockSize) + b];
                blk.d_f16 = d;
                for (size_t j = 0; j < sizeof(blk.qs); ++j) {
                    blk.qs[j] = static_cast<uint8_t>((r * 31 + b * 17 + j * 13) & 0xFFu);
                }
            }
        }
        return blks;
    };

    const auto raw_q = make_blocks(kEmbd, kEmbd);
    const auto raw_k = make_blocks(kKvOut, kEmbd);
    const auto raw_gate = make_blocks(kFf, kEmbd);
    const auto raw_down = make_blocks(kEmbd, kFf);

    RepackedQ2_0CMatrix wq, wk, wv, w_gate, w_up, w_down;
    wq.repackFromBlocks(raw_q.data(), kEmbd, kEmbd);
    wk.repackFromBlocks(raw_k.data(), kKvOut, kEmbd);
    wv.repackFromBlocks(raw_k.data(), kKvOut, kEmbd);
    w_gate.repackFromBlocks(raw_gate.data(), kFf, kEmbd);
    w_up.repackFromBlocks(raw_gate.data(), kFf, kEmbd);
    w_down.repackFromBlocks(raw_down.data(), kEmbd, kFf);

    std::vector<float> hidden(kEmbd, 0.25f);
    std::vector<float> norm_w(kEmbd, 1.0f);
    for (size_t i = 0; i < kEmbd; ++i) {
        hidden[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.05f;
    }

    QuantizedActivation act_embd;
    QuantizedActivation act_ff;
    quantizeActivationQ256(hidden.data(), kEmbd, act_embd);

    std::vector<float> q_out(kEmbd);
    std::vector<float> k_out(kKvOut);
    std::vector<float> v_out(kKvOut);
    std::vector<float> o_out(kEmbd);
    std::vector<float> gate_buf(kFf);
    std::vector<float> ff_out(kFf);
    std::vector<float> down_out(kEmbd);

    // 1. Scalar un-repacked FP32 reference single projection (2048x2048, fewer iters).
    const auto t_ref0 = Clock::now();
    for (int it = 0; it < 4; ++it) {
        gemvQ2_0CFp32Ref(raw_q.data(), hidden.data(), o_out.data(), kEmbd, kEmbd);
    }
    const double ref_q_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_ref0).count() / 4.0;

    // 2. Single-thread AVX-512VNNI repacked 2048x2048.
    const auto t_st0 = Clock::now();
    for (size_t it = 0; it < kIters; ++it) {
        gemvQ2_0CRepacked(wq, act_embd, o_out.data(), nullptr);
    }
    const double st_q_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_st0).count() / kIters;

    // 3. Multi-thread full 1-layer linear projections (QKV + O + Gate/Up + Down).
    WorkerPool pool(threads);
    // Warmup
    fusedRmsNormQkvQ2_0C(hidden.data(), norm_w.data(), 1e-5f, wq, wk, wv, act_embd,
                         q_out.data(), k_out.data(), v_out.data(), &pool);

    const auto t_mt0 = Clock::now();
    for (size_t it = 0; it < kIters; ++it) {
        fusedRmsNormQkvQ2_0C(hidden.data(), norm_w.data(), 1e-5f, wq, wk, wv, act_embd,
                             q_out.data(), k_out.data(), v_out.data(), &pool);
        gemvQ2_0CRepacked(wq, act_embd, o_out.data(), &pool);
        fusedRmsNormSwigluMlpQ2_0C(o_out.data(), norm_w.data(), 1e-5f, w_gate, w_up,
                                   act_embd, gate_buf.data(), ff_out.data(), &pool);
        quantizeActivationQ256(ff_out.data(), kFf, act_ff);
        gemvQ2_0CRepacked(w_down, act_ff, down_out.data(), &pool);
    }
    const double layer_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t_mt0).count() / kIters;

    const double est_32l_ms = layer_ms * 32.0;
    const double layer_bytes =
        static_cast<double>(wq.rowBytes() * kEmbd * 2 + wk.rowBytes() * kKvOut * 2 +
                            w_gate.rowBytes() * kFf * 2 + w_down.rowBytes() * kEmbd);
    const double est_gbps = (layer_bytes / (1024.0 * 1024.0 * 1024.0)) / (layer_ms / 1000.0);

    std::cout << std::fixed << std::setprecision(3)
              << "CPU: " << formatCpuCapabilities(detectCpuCapabilities()) << "\n"
              << "Threads: " << pool.threadCount() << "\n"
              << "2048x2048 FP32 scalar ref: " << ref_q_ms << " ms\n"
              << "2048x2048 AVX-512VNNI 1T : " << st_q_ms << " ms ("
              << (ref_q_ms / st_q_ms) << "x speedup)\n"
              << "1-layer Q2_0C linear ops (QKV+O+GateUp+Down): " << layer_ms
              << " ms (" << est_gbps << " GB/s weight read)\n"
              << "32-layer Q2_0C projection time: " << est_32l_ms
              << " ms/tok (~" << (1000.0 / est_32l_ms)
              << " tok/s projection ceiling)\n";
    return 0;
}

std::vector<uint8_t> readBinaryFile(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return {};
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        return {};
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char *>(buf.data()), sz);
    return buf;
}

uint16_t encodeFp16Approx(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (bits >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

int runNpuQ2Bench(const std::string &pdi_path,
                  const std::string &insts_path,
                  size_t m,
                  size_t k) {
    using namespace shadowbar::hy_engine;
    using Clock = std::chrono::steady_clock;

    constexpr size_t kRTile = 16;
    if ((m % kRTile) != 0 || (k % kQ2_0CBlockSize) != 0) {
        std::cerr << "Invalid dimensions M=" << m << " K=" << k << "\n";
        return 1;
    }

    const auto pdi = readBinaryFile(pdi_path);
    const auto insts = readBinaryFile(insts_path);
    if (pdi.empty() || insts.empty()) {
        std::cerr << "Failed to load PDI/insts from " << pdi_path << " and " << insts_path << "\n";
        return 1;
    }

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_s(0.01f, 0.05f);
    std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
    std::uniform_int_distribution<int> dist_b(0, 255);

    const size_t blocks_per_row = k / kQ2_0CBlockSize;
    std::vector<BlockQ2_0C> blocks(m * blocks_per_row);
    for (size_t r = 0; r < m; ++r) {
        const uint16_t d = encodeFp16Approx(dist_s(rng));
        for (size_t b = 0; b < blocks_per_row; ++b) {
            auto &blk = blocks[r * blocks_per_row + b];
            blk.d_f16 = d;
            for (size_t i = 0; i < sizeof(blk.qs); ++i) {
                blk.qs[i] = static_cast<uint8_t>(dist_b(rng));
            }
        }
    }

    RepackedQ2_0CMatrix mat;
    if (!mat.repackFromBlocks(blocks.data(), m, k)) {
        std::cerr << "RepackedQ2_0CMatrix failed\n";
        return 1;
    }

    std::vector<float> x(k);
    for (float &v : x) v = dist_x(rng);

    QuantizedActivation qact;
    quantizeActivationQ256(x.data(), k, qact);
    std::vector<float> y_cpu(m, 0.0f);
    gemvQ2_0CRepacked(mat, qact, y_cpu.data(), nullptr);

    std::string err;
    auto dev = XdnaDevice::open("/dev/accel/accel0", &err);
    if (!dev) {
        std::cerr << "NPU open error: " << err << "\n";
        return 1;
    }
    XdnaDeviceInfo info;
    if (!dev->queryInfo(info, &err)) {
        std::cerr << "NPU query error: " << err << "\n";
        return 1;
    }
    auto heap = dev->createBuffer(XdnaBufferKind::DevHeap, 64ULL * 1024ULL * 1024ULL, true, &err);
    auto page_align = [](size_t n) -> size_t { return ((n + 4095u) / 4096u) * 4096u; };
    auto pdi_bo = dev->createBuffer(XdnaBufferKind::Dev, page_align(pdi.size()), false, &err);
    auto insts_bo = dev->createBuffer(XdnaBufferKind::Dev, page_align(insts.size()), false, &err);
    if (!heap || !pdi_bo || !insts_bo) {
        std::cerr << "NPU dev BO error: " << err << "\n";
        return 1;
    }
    uint8_t *heap_ptr = static_cast<uint8_t *>(heap->hostPtr());
    std::memcpy(heap_ptr + (pdi_bo->xdnaAddr() - heap->xdnaAddr()), pdi.data(), pdi.size());
    std::memcpy(heap_ptr + (insts_bo->xdnaAddr() - heap->xdnaAddr()), insts.data(), insts.size());

    const size_t row_bytes = k / 4;
    const size_t chunk_bytes = kRTile * 4 + kRTile * row_bytes;
    const size_t total_w_bytes = (m / kRTile) * chunk_bytes;
    const size_t total_x_bytes = k + 64;

    auto w_bo = dev->createBuffer(XdnaBufferKind::Share, page_align(total_w_bytes), true, &err);
    auto x_bo = dev->createBuffer(XdnaBufferKind::Share, page_align(total_x_bytes), true, &err);
    auto y_bo = dev->createBuffer(XdnaBufferKind::Share, page_align(m * sizeof(float)), true, &err);
    auto cmd_bo = dev->createBuffer(XdnaBufferKind::Cmd, 4096, true, &err);
    if (!w_bo || !x_bo || !y_bo || !cmd_bo) {
        std::cerr << "NPU share/cmd BO error: " << err << "\n";
        return 1;
    }

    uint8_t *w_ptr = static_cast<uint8_t *>(w_bo->hostPtr());
    for (size_t c = 0; c < m / kRTile; ++c) {
        uint8_t *dst = w_ptr + c * chunk_bytes;
        std::memcpy(dst, mat.row_scales.data() + c * kRTile, kRTile * sizeof(float));
        std::memcpy(dst + kRTile * 4,
                    mat.packed_qs.data() + c * kRTile * row_bytes,
                    kRTile * row_bytes);
    }
    uint8_t *x_ptr = static_cast<uint8_t *>(x_bo->hostPtr());
    std::memset(x_ptr, 0, total_x_bytes);
    std::memcpy(x_ptr, qact.q.data(), k);
    const size_t n_tiles = k / 256;
    std::memcpy(x_ptr + k, qact.group_scales.data(), n_tiles * sizeof(float));
    std::memcpy(x_ptr + k + n_tiles * sizeof(float), &qact.neg3_weighted_sum, sizeof(float));
    std::memset(y_bo->hostPtr(), 0, m * sizeof(float));

    w_bo->syncToDevice(0, 0, &err);
    x_bo->syncToDevice(0, 0, &err);
    y_bo->syncToDevice(0, 0, &err);

    const uint32_t total_core_tiles =
        std::max<uint32_t>(1u, static_cast<uint32_t>(info.core_rows) * info.cols);
    auto ctx = dev->createHwCtx(total_core_tiles, 0x800, 0, 0x200, &err);
    if (!ctx || !ctx->configCus({{pdi_bo->handle(), 0}}, &err)) {
        std::cerr << "NPU ctx/configCus error: " << err << "\n";
        return 1;
    }

    const auto pkt = buildErtStartCuTxnPacket(
        0x1u,
        insts_bo->xdnaAddr(),
        static_cast<uint32_t>(insts.size()),
        {
            reinterpret_cast<uint64_t>(w_bo->hostPtr()),
            reinterpret_cast<uint64_t>(x_bo->hostPtr()),
            reinterpret_cast<uint64_t>(y_bo->hostPtr()),
        });

    auto exec_once = [&]() -> std::pair<bool, uint32_t> {
        std::memset(cmd_bo->hostPtr(), 0, 4096);
        std::memcpy(cmd_bo->hostPtr(), pkt.data(), pkt.size() * sizeof(uint32_t));
        cmd_bo->syncToDevice();
        const bool ok = ctx->execCmd(
            cmd_bo->handle(),
            {insts_bo->handle(), w_bo->handle(), x_bo->handle(), y_bo->handle()},
            true, 2000, nullptr, &err);
        const uint32_t st = static_cast<const uint32_t *>(cmd_bo->hostPtr())[0] & 0xFu;
        return {ok, st};
    };

    const auto [ok0, st0] = exec_once();
    if (!ok0 || st0 != 4) {
        std::cerr << "NPU exec error: " << err << " state=" << st0 << "\n";
        return 1;
    }
    y_bo->syncFromDevice(0, 0, &err);
    const float *y_npu = static_cast<const float *>(y_bo->hostPtr());

    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < m; ++i) {
        const float abs_e = std::fabs(y_npu[i] - y_cpu[i]);
        const float rel_e = abs_e / std::max(1e-6f, std::fabs(y_cpu[i]));
        max_abs = std::max(max_abs, abs_e);
        max_rel = std::max(max_rel, rel_e);
    }

    constexpr int kIters = 200;
    for (int i = 0; i < 10; ++i) {
        const auto [ok_w, st_w] = exec_once();
        if (!ok_w || st_w != 4) {
            std::cerr << "NPU warmup error: state=" << st_w << "\n";
            return 1;
        }
    }

    const auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        x_bo->syncToDevice(0, 0, &err);
        const auto [ok_i, st_i] = exec_once();
        if (!ok_i || st_i != 4) {
            std::cerr << "NPU bench iter error: state=" << st_i << "\n";
            return 1;
        }
        y_bo->syncFromDevice(0, 0, &err);
    }
    const double npu_e2e_us =
        std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kIters;

    const auto t1 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        gemvQ2_0CRepacked(mat, qact, y_cpu.data(), nullptr);
    }
    const double cpu_1t_us =
        std::chrono::duration<double, std::micro>(Clock::now() - t1).count() / kIters;

    std::cout << formatXdnaDeviceInfo(info) << "\n"
              << "NPU Q2_0C GEMV " << m << "x" << k
              << " state=4 max_abs_diff=" << max_abs
              << " max_rel_diff=" << max_rel << "\n"
              << std::fixed << std::setprecision(2)
              << "NPU sync+exec : " << npu_e2e_us << " us\n"
              << "CPU 1T AVX512 : " << cpu_1t_us << " us\n";
    return 0;
}

int runNpuHeteroBench(const std::string &pdi_path,
                      const std::string &insts_path,
                      size_t batch_tokens,
                      size_t total_slices,
                      size_t npu_slices,
                      size_t cpu_threads) {
    using namespace shadowbar::hy_engine;
    using Clock = std::chrono::steady_clock;

    constexpr size_t kSliceM = NpuQ2GemmEngine::kSliceM;
    constexpr size_t kK = NpuQ2GemmEngine::kSliceK;
    if (total_slices == 0 || npu_slices > total_slices) {
        std::cerr << "Invalid slice counts total=" << total_slices << " npu=" << npu_slices << "\n";
        return 1;
    }

    NpuQ2GemmEngine engine;
    std::string err;
    if (!engine.init(pdi_path, insts_path, batch_tokens, "/dev/accel/accel0", &err)) {
        std::cerr << "NPU GEMM init error: " << err << "\n";
        return 1;
    }

    const size_t total_rows = total_slices * kSliceM;
    const size_t blocks_per_row = kK / kQ2_0CBlockSize;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_s(0.01f, 0.05f);
    std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
    std::uniform_int_distribution<int> dist_b(0, 255);

    std::vector<BlockQ2_0C> blocks(total_rows * blocks_per_row);
    for (size_t r = 0; r < total_rows; ++r) {
        const uint16_t d = encodeFp16Approx(dist_s(rng));
        for (size_t b = 0; b < blocks_per_row; ++b) {
            auto &blk = blocks[r * blocks_per_row + b];
            blk.d_f16 = d;
            for (size_t i = 0; i < sizeof(blk.qs); ++i) {
                blk.qs[i] = static_cast<uint8_t>(dist_b(rng));
            }
        }
    }

    RepackedQ2_0CMatrix mat;
    if (!mat.repackFromBlocks(blocks.data(), total_rows, kK)) {
        std::cerr << "Repack failed\n";
        return 1;
    }

    std::vector<NpuQ2GemmEngine::WeightSlice> slices_storage(total_slices);
    std::vector<const NpuQ2GemmEngine::WeightSlice *> slice_ptrs(total_slices);
    std::vector<size_t> row_offsets(total_slices);
    for (size_t s = 0; s < total_slices; ++s) {
        row_offsets[s] = s * kSliceM;
        if (!engine.packWeightSlice(mat, row_offsets[s], slices_storage[s], &err)) {
            std::cerr << "packWeightSlice error: " << err << "\n";
            return 1;
        }
        slice_ptrs[s] = &slices_storage[s];
    }

    std::vector<QuantizedActivation> acts(batch_tokens);
    std::vector<float> tmp_x(kK);
    for (size_t t = 0; t < batch_tokens; ++t) {
        for (size_t i = 0; i < kK; ++i) tmp_x[i] = dist_x(rng);
        quantizeActivationQ256(tmp_x.data(), kK, acts[t]);
    }

    WorkerPool pool(cpu_threads);
    std::vector<float> y_cpu_ref(batch_tokens * total_rows, 0.0f);
    std::vector<float> y_hetero(batch_tokens * total_rows, 0.0f);
    gemmQ2_0CRepacked(mat, acts.data(), batch_tokens, y_cpu_ref.data(), total_rows, &pool);

    // Correctness check for heterogeneous split
    if (!engine.runHeterogeneousSlices(mat, row_offsets.data(), slice_ptrs.data(),
                                       total_slices, npu_slices, acts.data(), batch_tokens,
                                       y_hetero.data(), total_rows, &pool, &err)) {
        std::cerr << "Hetero exec failed: " << err << "\n";
        return 1;
    }
    float max_abs = 0.0f;
    for (size_t i = 0; i < y_cpu_ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(y_hetero[i] - y_cpu_ref[i]));
    }

    constexpr int kWarm = 5;
    constexpr int kIters = 30;
    for (int i = 0; i < kWarm; ++i) {
        engine.runHeterogeneousSlices(mat, row_offsets.data(), slice_ptrs.data(),
                                      total_slices, npu_slices, acts.data(), batch_tokens,
                                      y_hetero.data(), total_rows, &pool, &err);
    }

    // 1. CPU-only AVX-512VNNI
    const auto tc0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        gemmQ2_0CRepacked(mat, acts.data(), batch_tokens, y_cpu_ref.data(), total_rows, &pool);
    }
    const double cpu_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tc0).count() / kIters;

    // 2. NPU-only (all slices on 32 NPU cores)
    const auto tn0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        if (!engine.runHeterogeneousSlices(mat, row_offsets.data(), slice_ptrs.data(),
                                           total_slices, total_slices, acts.data(), batch_tokens,
                                           y_hetero.data(), total_rows, &pool, &err)) {
            std::cerr << "NPU-only failed: " << err << "\n";
            return 1;
        }
    }
    const double npu_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - tn0).count() / kIters;

    // 3. CPU + NPU concurrent heterogeneous execution
    const auto th0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        if (!engine.runHeterogeneousSlices(mat, row_offsets.data(), slice_ptrs.data(),
                                           total_slices, npu_slices, acts.data(), batch_tokens,
                                           y_hetero.data(), total_rows, &pool, &err)) {
            std::cerr << "Hetero failed: " << err << "\n";
            return 1;
        }
    }
    const double hetero_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - th0).count() / kIters;

    double watts = 0.0;
    engine.device().queryPowerWatts(watts, &err);
    XdnaDeviceInfo info_after;
    engine.device().queryInfo(info_after, &err);

    const double total_ops = 2.0 * static_cast<double>(total_rows) * kK * batch_tokens;
    std::cout << formatXdnaDeviceInfo(info_after) << " power=" << watts << "W\n"
              << "Hetero Q2_0C GEMM (" << total_rows << "x" << kK << " x " << batch_tokens
              << " tok, " << (total_ops / 1e9) << " GOPS, split NPU=" << npu_slices
              << "/" << total_slices << " CPU_threads=" << cpu_threads
              << "): max_abs_diff=" << max_abs << "\n"
              << std::fixed << std::setprecision(3)
              << "  CPU-only (" << cpu_threads << "T AVX512) : " << cpu_ms
              << " ms (" << (total_ops / (cpu_ms * 1e9)) << " TOPS)\n"
              << "  NPU-only (32 cores)  : " << npu_ms
              << " ms (" << (total_ops / (npu_ms * 1e9)) << " TOPS)\n"
              << "  CPU+NPU Concurrent   : " << hetero_ms
              << " ms (" << (total_ops / (hetero_ms * 1e9)) << " TOPS, "
              << (cpu_ms / hetero_ms) << "x vs CPU-only)\n";
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    using namespace shadowbar::hy_engine;

    // ---- help ----
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--h" || a == "--help") {
            std::cout << engineHelp(argv[0]);
            return 0;
        }
    }

    // ---- config: defaults <- config file <- CLI flags ----
    HyEngineConfig cfg;
    initDefaultConfig(cfg);
    {
        std::string cerr;
        loadConfigFile(defaultConfigPath(), false, cfg, &cerr); // ignore if absent
    }
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--config" && i + 1 < argc) {
            std::string cerr;
            if (!loadConfigFile(argv[i + 1], true, cfg, &cerr)) {
                std::cerr << "Error: " << cerr << std::endl;
                return 1;
            }
            break;
        }
    }
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--config") { ++i; continue; }
        applyConfigFlag(argc, argv, i, cfg);
    }
    setIsaLevel(cfg.isa);

    if (argc >= 2 && std::string(argv[1]) == "--version") {
        std::cout << "shadowbar-hy-engine 0.1.0-m1 (Q2_0C repacked AVX-512VNNI ops)\n";
        return 0;
    }

    if (argc >= 2 && std::string(argv[1]) == "--caps") {
        std::cout << formatCpuCapabilities(detectCpuCapabilities()) << "\n";
        return 0;
    }

    if (argc >= 2 && std::string(argv[1]) == "--npu-probe") {
        const std::string dev_path =
            (argc >= 3) ? argv[2] : std::string("/dev/accel/accel0");
        std::string err;
        auto dev = XdnaDevice::open(dev_path, &err);
        if (!dev) {
            std::cerr << "NPU open error: " << err << "\n";
            return 1;
        }
        XdnaDeviceInfo info;
        if (!dev->queryInfo(info, &err)) {
            std::cerr << "NPU query error: " << err << "\n";
            return 1;
        }
        std::cout << formatXdnaDeviceInfo(info) << "\n";

        auto heap = dev->createBuffer(XdnaBufferKind::DevHeap, 64ULL * 1024ULL * 1024ULL, true, &err);
        if (!heap) {
            std::cerr << "NPU DEV_HEAP error: " << err << "\n";
            return 1;
        }
        auto sub = dev->createBuffer(XdnaBufferKind::Dev, 64ULL * 1024ULL, false, &err);
        auto share = dev->createBuffer(XdnaBufferKind::Share, 4096ULL, true, &err);
        auto cmd = dev->createBuffer(XdnaBufferKind::Cmd, 4096ULL, true, &err);
        auto ctx = dev->createHwCtx(
            std::max<uint32_t>(1u, static_cast<uint32_t>(info.core_rows) * info.cols),
            0x800, 0, 0x200, &err);
        if (!sub || !share || !cmd || !ctx) {
            std::cerr << "NPU resource init error: " << err << "\n";
            return 1;
        }
        std::cout << "NPU direct ioctl OK: heap_xdna=0x" << std::hex << heap->xdnaAddr()
                  << " dev_xdna=0x" << sub->xdnaAddr()
                  << std::dec << " hwctx=" << ctx->handle()
                  << " syncobj=" << ctx->syncobjHandle()
                  << " cmd_bo=" << cmd->handle() << "\n";
        return 0;
    }

    if (argc >= 4 && std::string(argv[1]) == "--npu-q2-bench") {
        const size_t m = (argc >= 5) ? static_cast<size_t>(std::atoi(argv[4])) : 2048;
        const size_t k = (argc >= 6) ? static_cast<size_t>(std::atoi(argv[5])) : 2048;
        return runNpuQ2Bench(argv[2], argv[3], m, k);
    }

    if (argc >= 4 && std::string(argv[1]) == "--npu-hetero") {
        const size_t batch = (argc >= 5) ? static_cast<size_t>(std::atoi(argv[4])) : 64;
        const size_t total_slices = (argc >= 6) ? static_cast<size_t>(std::atoi(argv[5])) : 6;
        const size_t npu_slices = (argc >= 7) ? static_cast<size_t>(std::atoi(argv[6])) : 4;
        const size_t threads = (argc >= 8) ? static_cast<size_t>(std::atoi(argv[7])) : 10;
        return runNpuHeteroBench(argv[2], argv[3], batch, total_slices, npu_slices, threads);
    }

    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        const size_t threads = (argc >= 3) ? static_cast<size_t>(std::atoi(argv[2])) : 10;
        return runMatrixBench(threads);
    }

    if (argc >= 4 && std::string(argv[1]) == "--eval") {
        bool prof = false;
        size_t gen_steps = 8;
        size_t threads = cfg.threads;
        NpuPrefillOpts npu_opts;
        int pos_arg = 0;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            HyEngineConfig dummy = cfg;
            if (a == "--profile") {
                prof = true;
            } else if (a == "--config" && i + 1 < argc) {
                ++i;
            } else if (applyConfigFlag(argc, argv, i, dummy)) {
                continue;
            } else if (parsePrefillFlag(argc, argv, i, npu_opts)) {
                continue;
            } else if (a[0] != '-' && pos_arg == 0) {
                gen_steps = static_cast<size_t>(std::atoi(a.c_str()));
                ++pos_arg;
            } else if (a[0] != '-' && pos_arg == 1) {
                threads = static_cast<size_t>(std::atoi(a.c_str()));
                ++pos_arg;
            }
        }
        return runEvalTokens(argv[2], argv[3], gen_steps, threads, prof, cfg, npu_opts, argv[0]);
    }

    if (argc >= 4 && std::string(argv[1]) == "--translate") {
        bool prof = false;
        int max_tokens = 256;
        size_t threads = cfg.threads;
        NpuPrefillOpts npu_opts;
        int pos_arg = 0;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            HyEngineConfig dummy = cfg;
            if (a == "--profile") {
                prof = true;
            } else if (a == "--config" && i + 1 < argc) {
                ++i;
            } else if (applyConfigFlag(argc, argv, i, dummy)) {
                continue;
            } else if (parsePrefillFlag(argc, argv, i, npu_opts)) {
                continue;
            } else if (a[0] != '-' && pos_arg == 0) {
                max_tokens = std::atoi(a.c_str());
                ++pos_arg;
            } else if (a[0] != '-' && pos_arg == 1) {
                threads = static_cast<size_t>(std::atoi(a.c_str()));
                ++pos_arg;
            }
        }
        return runStandaloneTranslate(argv[2], argv[3], max_tokens, threads, prof, cfg, npu_opts, argv[0]);
    }

    if (argc >= 3 && std::string(argv[1]) == "--bench-concurrent") {
        size_t concurrency = (argc >= 4 && argv[3][0] != '-') ? static_cast<size_t>(std::atoi(argv[3])) : 8;
        int max_tokens = (argc >= 5 && argv[4][0] != '-') ? std::atoi(argv[4]) : 48;
        size_t threads = (argc >= 6 && argv[5][0] != '-') ? static_cast<size_t>(std::atoi(argv[5])) : cfg.threads;
        NpuPrefillOpts npu_opts;
        for (int i = 4; i < argc; ++i) {
            HyEngineConfig dummy = cfg;
            if (std::string(argv[i]) == "--config" && i + 1 < argc) {
                ++i;
            } else if (applyConfigFlag(argc, argv, i, dummy)) {
                continue;
            } else {
                parsePrefillFlag(argc, argv, i, npu_opts);
            }
        }
        return runConcurrentBench(argv[2], concurrency, max_tokens, threads, cfg, npu_opts, argv[0]);
    }

    if (argc >= 2 && std::string(argv[1]) == "--serve") {
        std::string model = cfg.model;
        if (argc >= 3 && argv[2][0] != '-') model = argv[2];
        if (model.empty()) model = findDefaultModel();
        if (model.empty()) {
            std::cerr << "Error: 未指定模型且默认目录未找到 .gguf。请用 --model PATH，或把模型放到 ~/.local/share/shadowbar/models/" << std::endl;
            return 1;
        }
        cfg.model = model;
        {
            std::string wp;
            if (writeDefaultConfigIfMissing(cfg, &wp)) {
                std::cerr << "[hy-engine] 已生成默认配置: " << wp << "（下次可直接 --serve）" << std::endl;
            }
        }
        if (cfg.backend == Backend::Vulkan) {
            std::cerr << "Error: --vulkan 未在本引擎实现；Vulkan/GPU 请使用通用引擎 llama-server。" << std::endl;
            return 2;
        }
        NpuPrefillOpts npu_opts;
        for (int i = 2; i < argc; ++i) {
            parsePrefillFlag(argc, argv, i, npu_opts);
        }
        StandaloneTranslatorRuntime rt;
        rt.setCacheConfig(cfg.cache_enabled, cfg.cache_ttl_sec, cfg.cache_max_entries,
                          cfg.cache_persist, cfg.cache_dir);
        rt.setIdleResidentSec(cfg.idle_resident_sec);
        std::string err;
        if (!rt.load(model, cfg.ctx, cfg.threads, &err, cfg.slots)) {
            std::cerr << "Error loading model: " << err << std::endl;
            return 1;
        }
        std::string npu_note;
        if (!maybeEnableNpuForTarget(rt, cfg, npu_opts, argv[0], npu_note, &err)) {
            std::cerr << "Error enabling NPU prefill: " << err << std::endl;
            return 1;
        }
        std::cerr << "[hy-engine] backend=" << npu_note << " isa=" << isaName(cfg.isa)
                  << " cache=" << (cfg.cache_enabled ? "on" : "off")
                  << " ttl=" << cfg.cache_ttl_sec << "s persist=" << (cfg.cache_persist ? "on" : "off")
                  << " idle=" << cfg.idle_resident_sec << "s host=" << cfg.host << ":" << cfg.port << std::endl;
        if (rt.model().isNpuPrefillEnabled() && rt.model().npuEngine()) {
            XdnaDeviceInfo info;
            std::string dummy;
            rt.model().npuEngine()->device().queryInfo(info, &dummy);
            std::cerr << "[hy-engine] npu=" << formatXdnaDeviceInfo(info)
                      << " mlp_slices=" << mergeNpuOpts(cfg, npu_opts).mlp_slices
                      << " down_chunks=" << mergeNpuOpts(cfg, npu_opts).down_chunks
                      << " attn=" << (mergeNpuOpts(cfg, npu_opts).enable_attn_proj ? "on" : "off")
                      << std::endl;
        }
        return runHttpServer(rt, cfg.port, cfg.host);
    }

    if (argc >= 3 && std::string(argv[1]) == "--inspect") {
        GgufFileSummary summary;
        std::string err;
        if (!loadGgufSummary(argv[2], summary, &err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        std::unordered_map<uint32_t, size_t> qtype_counts;
        for (const auto &t : summary.tensors) {
            ++qtype_counts[t.ggml_type];
        }
        const auto &c = summary.config;
        std::cout << "arch=" << c.architecture
                  << " layers=" << c.block_count
                  << " embd=" << c.embedding_length
                  << " ff=" << c.feed_forward_length
                  << " heads=" << c.head_count << "/" << c.head_count_kv
                  << " head_dim=" << c.key_length
                  << " tensors=" << summary.tensors.size()
                  << " q2_0c_tensors=" << qtype_counts[kGgmlTypeQ2_0C]
                  << " data_offset=" << summary.data_section_offset << "\n";
        return 0;
    }

    std::cout << "shadowbar-hy-engine (M1 Q2_0C operator build)\n"
              << "CPU: " << formatCpuCapabilities(detectCpuCapabilities()) << "\n"
              << "Usage: shadowbar-hy-engine [--version | --caps | --bench [threads] | --inspect <model.gguf>]\n";
    return 0;
}
