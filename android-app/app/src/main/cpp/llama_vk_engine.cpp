#include "llama_vk_engine.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>

#ifndef _WIN32
#include <unistd.h>
#endif

#if __has_include(<vulkan/vulkan.h>)
#define SHADOWBAR_HAS_VULKAN_HEADER 1
#include <vulkan/vulkan.h>
#endif

#ifdef SHADOWBAR_HAS_LLAMA_VULKAN
#include "llama.h"
#endif

namespace shadowbar::android_node {

namespace {

size_t utf8CompletePrefixLenVk(const std::string &s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    size_t back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = static_cast<unsigned char>(s[i - 1]);
        if ((c & 0xC0) == 0x80) { --i; ++back; }
        else break;
    }
    if (i == 0) return 0;
    const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t seq_len = 1;
    if ((lead & 0x80) == 0) seq_len = 1;
    else if ((lead & 0xE0) == 0xC0) seq_len = 2;
    else if ((lead & 0xF0) == 0xE0) seq_len = 3;
    else if ((lead & 0xF8) == 0xF0) seq_len = 4;
    else return i - 1;
    return ((n - (i - 1)) >= seq_len) ? n : (i - 1);
}

} // namespace

VulkanProbeResult probeVulkanDevice() {
    VulkanProbeResult out;
#if defined(SHADOWBAR_HAS_VULKAN_HEADER)
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ShadowBarNode";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    VkResult rc = vkCreateInstance(&ci, nullptr, &inst);
    if (rc != VK_SUCCESS || inst == VK_NULL_HANDLE) {
        out.error = "vkCreateInstance failed (" + std::to_string(static_cast<int>(rc)) + ")";
        return out;
    }

    uint32_t dev_cnt = 0;
    rc = vkEnumeratePhysicalDevices(inst, &dev_cnt, nullptr);
    if (rc != VK_SUCCESS || dev_cnt == 0) {
        vkDestroyInstance(inst, nullptr);
        out.error = "no Vulkan physical GPU found";
        return out;
    }

    std::vector<VkPhysicalDevice> devs(dev_cnt);
    vkEnumeratePhysicalDevices(inst, &dev_cnt, devs.data());

    // Prefer discrete or integrated GPU over software rasterizer.
    VkPhysicalDeviceProperties chosen{};
    bool has_chosen = false;
    for (const auto &d : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(d, &props);
        if (!has_chosen ||
            (chosen.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU &&
             props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) ||
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            chosen = props;
            has_chosen = true;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                break;
            }
        }
    }
    vkDestroyInstance(inst, nullptr);

    if (has_chosen) {
        out.available = true;
        out.device_name = chosen.deviceName;
        const uint32_t maj = VK_VERSION_MAJOR(chosen.apiVersion);
        const uint32_t min = VK_VERSION_MINOR(chosen.apiVersion);
        const uint32_t pat = VK_VERSION_PATCH(chosen.apiVersion);
        out.api_version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
    }
#else
    out.error = "built without <vulkan/vulkan.h>";
#endif
    return out;
}

LlamaVulkanBackend::~LlamaVulkanBackend() {
    unload();
}

std::string LlamaVulkanBackend::name() const {
    std::lock_guard<std::mutex> lk(mu_);
    return backend_name_;
}

std::string LlamaVulkanBackend::modelId() const {
    std::lock_guard<std::mutex> lk(mu_);
    return model_name_;
}

bool LlamaVulkanBackend::isLoaded() const {
    std::lock_guard<std::mutex> lk(mu_);
    return model_ != nullptr && ctx_ != nullptr;
}

void LlamaVulkanBackend::unload() {
    std::lock_guard<std::mutex> lk(mu_);
    cached_tokens_.clear();
#ifdef SHADOWBAR_HAS_LLAMA_VULKAN
    if (ctx_) {
        llama_free(static_cast<llama_context *>(ctx_));
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(static_cast<llama_model *>(model_));
        model_ = nullptr;
    }
#endif
#ifndef _WIN32
    if (dup_fd_ >= 0) {
        ::close(dup_fd_);
        dup_fd_ = -1;
    }
#endif
}

bool LlamaVulkanBackend::loadInternal(const std::string &path,
                                      int ctx_len,
                                      int threads,
                                      int gpu_layers,
                                      std::string *error) {
#ifdef SHADOWBAR_HAS_LLAMA_VULKAN
    static std::once_flag backend_once;
    std::call_once(backend_once, []() { llama_backend_init(); });

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = gpu_layers;

    llama_model *m = nullptr;
    try {
        m = llama_model_load_from_file(path.c_str(), mparams);
    } catch (const std::exception &e) {
        if (error) *error = std::string("llama_model_load_from_file exception: ") + e.what();
        return false;
    } catch (...) {
        if (error) *error = "llama_model_load_from_file unknown exception";
        return false;
    }
    if (!m) {
        if (error) *error = "llama_model_load_from_file failed (ngl=" + std::to_string(gpu_layers) + ")";
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(std::max(256, ctx_len));
    cparams.n_batch = static_cast<uint32_t>(std::min(512, std::max(128, ctx_len)));
    cparams.n_threads = std::max(1, threads);
    cparams.n_threads_batch = std::max(1, threads);
#if defined(__ANDROID__)
    // Qualcomm Adreno Vulkan drivers reject flash_attn_f32_f16* pipelines with VK_ERROR_UNKNOWN;
    // force standard unfused attention (MUL_MAT + SOFT_MAX) on Vulkan GPU.
    if (gpu_layers != 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
#endif

    llama_context *c = nullptr;
    try {
        c = llama_init_from_model(m, cparams);
    } catch (const std::exception &e) {
        llama_model_free(m);
        if (error) *error = std::string("llama_init_from_model exception: ") + e.what();
        return false;
    } catch (...) {
        llama_model_free(m);
        if (error) *error = "llama_init_from_model unknown exception";
        return false;
    }
    if (!c) {
        llama_model_free(m);
        if (error) *error = "llama_init_from_model failed (ngl=" + std::to_string(gpu_layers) + ")";
        return false;
    }

    model_ = m;
    ctx_ = c;
    ctx_len_ = ctx_len;
    threads_ = threads;
    gpu_layers_ = gpu_layers;
    cached_tokens_.clear();
    return true;
#else
    (void)path;
    (void)ctx_len;
    (void)threads;
    (void)gpu_layers;
    if (error) *error = "libllama_vk not compiled (run prepare_third_party.sh to stage sjl623/llama.cpp)";
    return false;
#endif
}

bool LlamaVulkanBackend::loadFromPath(const std::string &path,
                                      const std::string &display_name,
                                      int ctx_len,
                                      int threads,
                                      int gpu_layers,
                                      bool auto_fallback_cpu,
                                      std::string *error) {
    unload();
    std::lock_guard<std::mutex> lk(mu_);
    if (path.empty()) {
        if (error) *error = "empty model path";
        return false;
    }
    const VulkanProbeResult vk = probeVulkanDevice();
    const int try_ngl = (gpu_layers != 0 && vk.available) ? gpu_layers : 0;

    std::string lerr;
    if (loadInternal(path, ctx_len, threads, try_ngl, &lerr)) {
        model_name_ = display_name.empty() ? "gguf-model" : display_name;
        backend_name_ = (try_ngl > 0) ? "vulkan" : "cpu";
        return true;
    }

    if (auto_fallback_cpu && try_ngl != 0) {
        std::string ferr;
        if (loadInternal(path, ctx_len, threads, 0, &ferr)) {
            model_name_ = display_name.empty() ? "gguf-model" : display_name;
            backend_name_ = "vulkan-cpu-fallback";
            return true;
        }
        lerr = ferr;
    }
    if (error) *error = lerr;
    return false;
}

bool LlamaVulkanBackend::loadFromFd(int fd,
                                    const std::string &display_name,
                                    int ctx_len,
                                    int threads,
                                    int gpu_layers,
                                    bool auto_fallback_cpu,
                                    std::string *error) {
    unload();
    std::lock_guard<std::mutex> lk(mu_);
#ifdef _WIN32
    (void)fd;
    (void)display_name;
    (void)ctx_len;
    (void)threads;
    (void)gpu_layers;
    (void)auto_fallback_cpu;
    if (error) *error = "loadFromFd is only supported on POSIX/Android";
    return false;
#else
    if (fd < 0) {
        if (error) *error = "invalid file descriptor";
        return false;
    }
    const int dfd = ::dup(fd);
    if (dfd < 0) {
        if (error) *error = "dup(fd) failed";
        return false;
    }
    const std::string proc_path = "/proc/self/fd/" + std::to_string(dfd);
    const VulkanProbeResult vk = probeVulkanDevice();
    const int try_ngl = (gpu_layers != 0 && vk.available) ? gpu_layers : 0;

    std::string lerr;
    if (loadInternal(proc_path, ctx_len, threads, try_ngl, &lerr)) {
        dup_fd_ = dfd;
        model_name_ = display_name.empty() ? "gguf-model" : display_name;
        backend_name_ = (try_ngl > 0) ? "vulkan" : "cpu";
        return true;
    }

    if (auto_fallback_cpu && try_ngl != 0) {
        std::string ferr;
        if (loadInternal(proc_path, ctx_len, threads, 0, &ferr)) {
            dup_fd_ = dfd;
            model_name_ = display_name.empty() ? "gguf-model" : display_name;
            backend_name_ = "vulkan-cpu-fallback";
            return true;
        }
        lerr = ferr;
    }
    ::close(dfd);
    if (error) *error = lerr;
    return false;
#endif
}

bool LlamaVulkanBackend::generateChat(
    const std::vector<std::pair<std::string, std::string>> &messages,
    const ChatSampling &sampling,
    const std::function<void(const std::string &piece)> &on_piece,
    std::string &full_output,
    ChatStats *stats,
    std::string *error) {
    full_output.clear();
#ifdef SHADOWBAR_HAS_LLAMA_VULKAN
    std::lock_guard<std::mutex> lk(mu_);
    if (!model_ || !ctx_) {
        if (error) *error = "Vulkan model not loaded";
        return false;
    }

    auto *model = static_cast<llama_model *>(model_);
    auto *ctx = static_cast<llama_context *>(ctx_);
    const llama_vocab *vocab = llama_model_get_vocab(model);

    // Format prompt via model chat template, falling back to ChatML.
    std::vector<llama_chat_message> cmsgs;
    cmsgs.reserve(messages.size());
    for (const auto &m : messages) {
        cmsgs.push_back({m.first.c_str(), m.second.c_str()});
    }
    const char *tmpl = llama_model_chat_template(model, nullptr);
    std::string prompt;
    if (tmpl && !cmsgs.empty()) {
        std::vector<char> buf(4096);
        int32_t len = llama_chat_apply_template(tmpl, cmsgs.data(), cmsgs.size(), true,
                                                buf.data(), static_cast<int32_t>(buf.size()));
        if (len > static_cast<int32_t>(buf.size())) {
            buf.resize(static_cast<size_t>(len) + 1);
            len = llama_chat_apply_template(tmpl, cmsgs.data(), cmsgs.size(), true,
                                            buf.data(), static_cast<int32_t>(buf.size()));
        }
        if (len > 0) prompt.assign(buf.data(), static_cast<size_t>(len));
    }
    if (prompt.empty()) {
        std::ostringstream oss;
        for (const auto &m : messages) {
            oss << "<|im_start|>" << m.first << "\n" << m.second << "<|im_end|>\n";
        }
        oss << "<|im_start|>assistant\n";
        prompt = oss.str();
    }

    bool add_bos = true;
    const llama_token bos_id = llama_vocab_bos(vocab);
    if (bos_id != LLAMA_TOKEN_NULL) {
        const char *bos_txt = llama_vocab_get_text(vocab, bos_id);
        if (bos_txt && *bos_txt && prompt.rfind(bos_txt, 0) == 0) {
            add_bos = false;
        }
    }

    const int max_prompt = std::max(64, ctx_len_ - 64);
    std::vector<llama_token> tokens(static_cast<size_t>(max_prompt));
    int n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), add_bos, true);
    if (n_tok < 0) {
        tokens.resize(static_cast<size_t>(-n_tok));
        n_tok = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), add_bos, true);
    }
    if (n_tok <= 0) {
        if (error) *error = "llama_tokenize failed";
        return false;
    }
    tokens.resize(static_cast<size_t>(n_tok));

    llama_memory_t mem = llama_get_memory(ctx);
    int lcp = 0;
    const int max_keep = std::max(0, n_tok - 1);
    while (lcp < max_keep && lcp < static_cast<int>(cached_tokens_.size()) &&
           cached_tokens_[static_cast<size_t>(lcp)] == tokens[static_cast<size_t>(lcp)]) {
        ++lcp;
    }
    if (lcp > 0 && mem) {
        if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(lcp), -1) ||
            llama_memory_seq_pos_max(mem, 0) != static_cast<llama_pos>(lcp - 1)) {
            lcp = 0;
        }
    }
    if (lcp == 0) {
        if (mem) llama_memory_clear(mem, true);
        cached_tokens_.clear();
    }

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const int batch_cap = std::max(1, static_cast<int>(llama_n_batch(ctx)));
    int eval_offset = lcp;
    while (eval_offset < n_tok) {
        const int chunk = std::min(batch_cap, n_tok - eval_offset);
        llama_batch batch = llama_batch_get_one(tokens.data() + eval_offset, chunk);
        int prefill_rc = -1;
        try {
            prefill_rc = llama_decode(ctx, batch);
        } catch (const std::exception &e) {
            cached_tokens_.clear();
            if (mem) llama_memory_clear(mem, true);
            if (error) *error = std::string("llama_decode prefill exception: ") + e.what();
            return false;
        } catch (...) {
            cached_tokens_.clear();
            if (mem) llama_memory_clear(mem, true);
            if (error) *error = "llama_decode prefill unknown exception";
            return false;
        }
        if (prefill_rc != 0) {
            cached_tokens_.clear();
            if (mem) llama_memory_clear(mem, true);
            if (error) *error = "llama_decode prefill failed";
            return false;
        }
        eval_offset += chunk;
    }
    cached_tokens_.assign(tokens.begin(), tokens.end());
    const auto t_prefill = Clock::now();

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler *smpl = llama_sampler_chain_init(sparams);
    if (sampling.repeat_penalty != 1.0f) {
        llama_sampler_chain_add(
            smpl,
            llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, sampling.repeat_penalty,
                                         0.0f, 0.0f));
    }
    if (sampling.temperature <= 1e-4f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(std::max(1, sampling.top_k)));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(sampling.top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(sampling.temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(42));
    }

    int gen_count = 0;
    const int limit = std::clamp(sampling.max_tokens, 1, std::max(1, ctx_len_ - n_tok));
    bool hit_eos = false;
    std::string utf8_buf;
    auto flush_utf8 = [&](bool final) {
        const size_t cut = final ? utf8_buf.size() : utf8CompletePrefixLenVk(utf8_buf);
        if (cut == 0) return;
        const std::string chunk = utf8_buf.substr(0, cut);
        full_output += chunk;
        if (on_piece) on_piece(chunk);
        utf8_buf.erase(0, cut);
    };
    while (gen_count < limit) {
        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, tok);
        if (llama_vocab_is_eog(vocab, tok)) {
            hit_eos = true;
            break;
        }
        char piece_buf[256];
        const int plen = llama_token_to_piece(vocab, tok, piece_buf, sizeof(piece_buf), 0, false);
        if (plen > 0) {
            utf8_buf.append(piece_buf, static_cast<size_t>(plen));
            flush_utf8(false);
        }
        ++gen_count;

        llama_token next_tok = tok;
        llama_batch next_batch = llama_batch_get_one(&next_tok, 1);
        int decode_rc = -1;
        try {
            decode_rc = llama_decode(ctx, next_batch);
        } catch (const std::exception &e) {
            llama_sampler_free(smpl);
            cached_tokens_.clear();
            if (mem) llama_memory_clear(mem, true);
            if (error) *error = std::string("llama_decode exception: ") + e.what();
            return false;
        } catch (...) {
            llama_sampler_free(smpl);
            cached_tokens_.clear();
            if (mem) llama_memory_clear(mem, true);
            if (error) *error = "llama_decode unknown exception";
            return false;
        }
        if (decode_rc != 0) {
            cached_tokens_.clear();
            break;
        }
    }
    flush_utf8(true);
    llama_sampler_free(smpl);
    const auto t_end = Clock::now();

    const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    req_count_.fetch_add(1);
    last_prefill_ms_ = prefill_ms;
    last_decode_ms_ = decode_ms;
    last_tok_s_ = decode_ms > 0.0 ? (static_cast<double>(gen_count) * 1000.0 / decode_ms) : 0.0;

    if (stats) {
        stats->prompt_tokens = n_tok;
        stats->cached_prefix_tokens = lcp;
        stats->completion_tokens = gen_count;
        stats->prefill_ms = prefill_ms;
        stats->decode_ms = decode_ms;
        stats->truncated = (!hit_eos && gen_count >= limit);
    }
    return true;
#else
    (void)messages;
    (void)sampling;
    (void)on_piece;
    (void)stats;
    if (error) *error = "libllama_vk not compiled";
    return false;
#endif
}

std::string LlamaVulkanBackend::statusJson() const {
    std::lock_guard<std::mutex> lk(mu_);
    nlohmann::json j = {
        {"name", backend_name_},
        {"model_id", model_name_},
        {"loaded", model_ != nullptr && ctx_ != nullptr},
        {"ctx_max", ctx_len_},
        {"threads", threads_},
        {"gpu_layers", gpu_layers_},
        {"requests_total", req_count_.load()},
        {"speed",
         {{"avg_tok_per_s", last_tok_s_},
          {"last",
           {{"prefill_ms", last_prefill_ms_},
            {"decode_ms", last_decode_ms_},
            {"tok_per_s", last_tok_s_}}}}},
    };
    return j.dump();
}

} // namespace shadowbar::android_node
