#include "llama_vk_engine.hpp"
#include "wake_gateway.hpp"

#include "hy_engine/cpu_caps.hpp"
#include "hy_engine/http_server.hpp"
#include "hy_engine/pal.hpp"
#include "shadowbar/sentence_splitter.hpp"
#include "shadowbar/translator.hpp"
#include "shadowbar/types.hpp"

#include <jni.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace shadowbar::android_node;

/// Adapter exposing `shadowbar::hy_engine::StandaloneTranslatorRuntime` through `IEngineBackend`.
class HyCpuBackend final : public IEngineBackend {
public:
    bool loadFromPath(const std::string &path,
                      const std::string &display_name,
                      int ctx_len,
                      int threads,
                      int slots,
                      std::string *error) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t use_threads =
            (threads > 0) ? static_cast<size_t>(threads)
                          : shadowbar::hy_engine::pal::queryPerfCoreCount();
        if (!runtime_.load(path,
                           static_cast<size_t>(std::max(256, ctx_len)),
                           use_threads, error,
                           static_cast<size_t>(std::max(1, slots)))) {
            loaded_ = false;
            return false;
        }
        model_id_ = display_name.empty() ? "hy-mt2-1.8b-2bit" : display_name;
        loaded_ = true;
        return true;
    }

    bool loadFromFd(int fd,
                    const std::string &display_name,
                    int ctx_len,
                    int threads,
                    int slots,
                    std::string *error) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t use_threads =
            (threads > 0) ? static_cast<size_t>(threads)
                          : shadowbar::hy_engine::pal::queryPerfCoreCount();
        if (!runtime_.loadFromFd(fd, display_name,
                                 static_cast<size_t>(std::max(256, ctx_len)),
                                 use_threads, error,
                                 static_cast<size_t>(std::max(1, slots)))) {
            loaded_ = false;
            return false;
        }
        model_id_ = display_name.empty() ? "hy-mt2-1.8b-2bit" : display_name;
        loaded_ = true;
        return true;
    }

    std::string name() const override { return "arm-cpu"; }

    std::string modelId() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return model_id_;
    }

    bool isLoaded() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return loaded_;
    }

    void unload() override {
        std::lock_guard<std::mutex> lk(mu_);
        runtime_.unload();
        loaded_ = false;
    }

    bool generateChat(
        const std::vector<std::pair<std::string, std::string>> &messages,
        const ChatSampling &sampling,
        const std::function<void(const std::string &piece)> &on_piece,
        std::string &full_output,
        ChatStats *stats,
        std::string *error) override {
        shadowbar::hy_engine::SamplingParams sp;
        sp.temperature = sampling.temperature;
        sp.top_p = sampling.top_p;
        sp.top_k = sampling.top_k;
        sp.repeat_penalty = sampling.repeat_penalty;

        shadowbar::hy_engine::StandaloneTranslatorRuntime::GenerateStats gs;
        const bool ok = runtime_.generateChat(
            messages, sampling.max_tokens, sp, on_piece, full_output, &gs);
        if (!ok) {
            if (error) *error = "ARM CPU generation failed";
            return false;
        }
        if (stats) {
            stats->prompt_tokens = gs.prompt_tokens;
            stats->cached_prefix_tokens = gs.cached_prefix_tokens;
            stats->completion_tokens = gs.completion_tokens;
            stats->prefill_ms = gs.prefill_ms;
            stats->decode_ms = gs.decode_ms;
            stats->truncated = gs.truncated;
        }
        return true;
    }

    std::string statusJson() const override {
        return runtime_.statusJson();
    }

private:
    mutable std::mutex mu_;
    shadowbar::hy_engine::StandaloneTranslatorRuntime runtime_;
    std::string model_id_ = "hy-mt2-1.8b-2bit";
    bool loaded_ = false;
};

struct GlobalNodeState {
    std::mutex mu;
    std::shared_ptr<HyCpuBackend> cpu_backend = std::make_shared<HyCpuBackend>();
    std::shared_ptr<LlamaVulkanBackend> vk_backend = std::make_shared<LlamaVulkanBackend>();
    ArmWakeGateway gateway;
    std::string preferred_mode = "auto"; // "auto" | "cpu" | "vulkan"
    std::string last_error;
    JavaVM *jvm = nullptr;
    jobject wake_listener = nullptr;

    std::shared_ptr<IEngineBackend> resolveActiveBackend() {
        std::lock_guard<std::mutex> lk(mu);
        if (preferred_mode == "cpu") {
            if (cpu_backend && cpu_backend->isLoaded()) {
                return cpu_backend;
            }
            if (vk_backend && vk_backend->isLoaded()) {
                return vk_backend;
            }
            return cpu_backend;
        }
        if (preferred_mode == "vulkan") {
            if (vk_backend && vk_backend->isLoaded()) {
                return vk_backend;
            }
            if (cpu_backend && cpu_backend->isLoaded()) {
                return cpu_backend;
            }
            return vk_backend;
        }
        if (vk_backend && vk_backend->isLoaded()) {
            return vk_backend;
        }
        if (cpu_backend && cpu_backend->isLoaded()) {
            return cpu_backend;
        }
        return vk_backend;
    }
};

GlobalNodeState &state() {
    static GlobalNodeState g;
    return g;
}

std::string jstr(JNIEnv *env, jstring s) {
    if (!s) return "";
    const char *p = env->GetStringUTFChars(s, nullptr);
    std::string out = p ? p : "";
    if (p) env->ReleaseStringUTFChars(s, p);
    return out;
}

jbyteArray toUtf8Bytes(JNIEnv *env, const std::string &s) {
    jbyteArray arr = env->NewByteArray(static_cast<jsize>(s.size()));
    if (arr && !s.empty()) {
        env->SetByteArrayRegion(arr, 0, static_cast<jsize>(s.size()),
                                reinterpret_cast<const jbyte *>(s.data()));
    }
    return arr;
}

std::string fromUtf8Bytes(JNIEnv *env, jbyteArray arr) {
    if (!arr) return "";
    const jsize len = env->GetArrayLength(arr);
    if (len <= 0) return "";
    std::string out(static_cast<size_t>(len), '\0');
    env->GetByteArrayRegion(arr, 0, len, reinterpret_cast<jbyte *>(out.data()));
    return out;
}

size_t utf8CompletePrefixLenJni(const std::string &s) {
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

JNIEnv *getAttachedJniEnv() {
    JavaVM *vm = state().jvm;
    if (!vm) return nullptr;
    struct TlsDetachGuard {
        JavaVM *vm = nullptr;
        bool attached_by_us = false;
        ~TlsDetachGuard() {
            if (attached_by_us && vm) {
                vm->DetachCurrentThread();
            }
        }
    };
    thread_local TlsDetachGuard tls;
    JNIEnv *env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_OK) {
        return env;
    }
#ifdef __ANDROID__
    if (vm->AttachCurrentThread(&env, nullptr) != JNI_OK) return nullptr;
#else
    if (vm->AttachCurrentThread(reinterpret_cast<void **>(&env), nullptr) != JNI_OK) return nullptr;
#endif
    tls.vm = vm;
    tls.attached_by_us = true;
    return env;
}

shadowbar::hy_engine::IsaLevel parseIsaMode(const std::string &mode) {
    using shadowbar::hy_engine::IsaLevel;
    if (mode == "i8mm") return IsaLevel::ArmI8mm;
    if (mode == "dotprod") return IsaLevel::ArmDotProd;
    if (mode == "neon") return IsaLevel::ArmNeon;
    if (mode == "scalar") return IsaLevel::Scalar;
    if (mode == "vnni") return IsaLevel::Vnni;
    if (mode == "bw") return IsaLevel::Bw;
    return IsaLevel::Auto;
}

const char *isaModeName(shadowbar::hy_engine::IsaLevel lvl) {
    using shadowbar::hy_engine::IsaLevel;
    switch (lvl) {
    case IsaLevel::ArmI8mm: return "i8mm";
    case IsaLevel::ArmDotProd: return "dotprod";
    case IsaLevel::ArmNeon: return "neon";
    case IsaLevel::Scalar: return "scalar";
    case IsaLevel::Vnni: return "vnni";
    case IsaLevel::Bw: return "bw";
    case IsaLevel::Auto:
    default: return "auto";
    }
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *) {
    state().jvm = vm;
    const auto vk = probeVulkanDevice();
    state().gateway.setVulkanSummary(vk.device_name, vk.available);
    return JNI_VERSION_1_6;
}

JNIEXPORT jstring JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeProbeHardware(JNIEnv *env, jobject) {
    const auto caps = shadowbar::hy_engine::detectCpuCapabilities();
    const auto vk = probeVulkanDevice();
    const auto sm = shadowbar::hy_engine::pal::querySystemMetrics();
    state().gateway.setVulkanSummary(vk.device_name, vk.available);

    nlohmann::json j = {
        {"cpu",
         {{"neon", caps.neon},
          {"dotprod", caps.arm_dotprod},
          {"i8mm", caps.arm_i8mm},
          {"sve", caps.arm_sve},
          {"avx512vnni", caps.avx512vnni},
          {"perf_cores", shadowbar::hy_engine::pal::queryPerfCoreCount()},
          {"total_cores", sm.cpu_count},
          {"isa_mode", isaModeName(shadowbar::hy_engine::isaLevel())},
          {"caps_str", shadowbar::hy_engine::formatCpuCapabilities(caps)}}},
        {"vulkan",
         {{"available", vk.available},
          {"device_name", vk.device_name},
          {"api_version", vk.api_version},
          {"error", vk.error}}},
        {"system",
         {{"mem_total_mb", sm.mem_total_mb},
          {"mem_available_mb", sm.mem_available_mb},
          {"thermal_celsius", sm.thermal_celsius}}},
    };
    return env->NewStringUTF(j.dump().c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeLoadCpuEnginePath(
    JNIEnv *env, jobject, jstring path, jstring displayName, jint ctxLen, jint threads, jint slots) {
    std::string err;
    const bool ok = state().cpu_backend->loadFromPath(
        jstr(env, path), jstr(env, displayName), ctxLen, threads, slots, &err);
    {
        std::lock_guard<std::mutex> lk(state().mu);
        state().last_error = err;
    }
    if (ok) {
        state().gateway.setBackend(state().resolveActiveBackend());
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeLoadCpuEngineFd(
    JNIEnv *env, jobject, jint fd, jstring displayName, jint ctxLen, jint threads, jint slots) {
    std::string err;
    const bool ok = state().cpu_backend->loadFromFd(
        fd, jstr(env, displayName), ctxLen, threads, slots, &err);
    {
        std::lock_guard<std::mutex> lk(state().mu);
        state().last_error = err;
    }
    if (ok) {
        state().gateway.setBackend(state().resolveActiveBackend());
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeUnloadCpuEngine(JNIEnv *, jobject) {
    state().cpu_backend->unload();
}

JNIEXPORT jboolean JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeLoadVulkanEnginePath(
    JNIEnv *env, jobject, jstring path, jstring displayName, jint ctxLen, jint threads,
    jint gpuLayers, jboolean autoFallbackCpu) {
    std::string err;
    const bool ok = state().vk_backend->loadFromPath(
        jstr(env, path), jstr(env, displayName), ctxLen, threads, gpuLayers,
        autoFallbackCpu == JNI_TRUE, &err);
    {
        std::lock_guard<std::mutex> lk(state().mu);
        state().last_error = err;
    }
    if (ok) {
        state().gateway.setBackend(state().resolveActiveBackend());
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeLoadVulkanEngineFd(
    JNIEnv *env, jobject, jint fd, jstring displayName, jint ctxLen, jint threads, jint gpuLayers,
    jboolean autoFallbackCpu) {
    std::string err;
    const bool ok = state().vk_backend->loadFromFd(
        fd, jstr(env, displayName), ctxLen, threads, gpuLayers, autoFallbackCpu == JNI_TRUE, &err);
    {
        std::lock_guard<std::mutex> lk(state().mu);
        state().last_error = err;
    }
    if (ok) {
        state().gateway.setBackend(state().resolveActiveBackend());
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeUnloadVulkanEngine(JNIEnv *, jobject) {
    state().vk_backend->unload();
}

JNIEXPORT void JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeSetPreferredBackend(
    JNIEnv *env, jobject, jstring mode) {
    {
        std::lock_guard<std::mutex> lk(state().mu);
        state().preferred_mode = jstr(env, mode);
    }
    state().gateway.setBackend(state().resolveActiveBackend());
}

JNIEXPORT void JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeSetCpuIsa(
    JNIEnv *env, jobject, jstring mode) {
    shadowbar::hy_engine::setIsaLevel(parseIsaMode(jstr(env, mode)));
}

JNIEXPORT jstring JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeLastError(JNIEnv *env, jobject) {
    std::lock_guard<std::mutex> lk(state().mu);
    return env->NewStringUTF(state().last_error.c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeStartGateway(
    JNIEnv *env, jobject, jstring host, jint port, jstring bearerToken, jobject wakeListener) {
    {
        std::lock_guard<std::mutex> lk(state().mu);
        if (state().wake_listener) {
            env->DeleteGlobalRef(state().wake_listener);
            state().wake_listener = nullptr;
        }
        if (wakeListener) {
            state().wake_listener = env->NewGlobalRef(wakeListener);
        }
    }
    state().gateway.setBearerToken(jstr(env, bearerToken));
    state().gateway.setBackend(state().resolveActiveBackend());
    state().gateway.setWakeCallback([](std::string *werr) -> bool {
        auto &st = state();
        jobject listener = nullptr;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            listener = st.wake_listener;
        }
        if (!listener) {
            if (werr) *werr = "wake listener unavailable";
            return false;
        }
        JNIEnv *cb_env = getAttachedJniEnv();
        if (!cb_env) {
            if (werr) *werr = "AttachCurrentThread failed";
            return false;
        }
        jclass cls = cb_env->GetObjectClass(listener);
        jmethodID mid = cb_env->GetMethodID(cls, "onWakeRequested", "()Z");
        jboolean res = JNI_FALSE;
        if (mid) {
            res = cb_env->CallBooleanMethod(listener, mid);
            if (cb_env->ExceptionCheck()) {
                cb_env->ExceptionClear();
                res = JNI_FALSE;
            }
        }
        if (cls) cb_env->DeleteLocalRef(cls);
        return res == JNI_TRUE;
    });

    std::string err;
    const bool ok = state().gateway.start(jstr(env, host), port, &err);
    if (!ok) {
        std::lock_guard<std::mutex> lk(state().mu);
        state().last_error = err;
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeStopGateway(JNIEnv *env, jobject) {
    state().gateway.stop();
    std::lock_guard<std::mutex> lk(state().mu);
    if (state().wake_listener) {
        env->DeleteGlobalRef(state().wake_listener);
        state().wake_listener = nullptr;
    }
}

JNIEXPORT jstring JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeGatewayStatusJson(JNIEnv *env, jobject) {
    return env->NewStringUTF(state().gateway.statusJson().c_str());
}

JNIEXPORT jbyteArray JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeGenerateChatStream(
    JNIEnv *env,
    jobject,
    jbyteArray messagesJsonUtf8,
    jstring backendOverride,
    jint maxTokens,
    jfloat temperature,
    jfloat topP,
    jint topK,
    jfloat repeatPenalty,
    jobject streamCallback) {
    std::shared_ptr<IEngineBackend> backend;
    const std::string ov = jstr(env, backendOverride);
    {
        std::lock_guard<std::mutex> lk(state().mu);
        if (ov == "cpu") backend = state().cpu_backend;
        else if (ov == "vulkan") backend = state().vk_backend;
    }
    if (!backend) {
        backend = state().resolveActiveBackend();
    }
    if (!backend || !backend->isLoaded()) {
        nlohmann::json err = {{"ok", false}, {"error", "no model loaded"}};
        return toUtf8Bytes(env, err.dump());
    }

    std::vector<std::pair<std::string, std::string>> msgs;
    try {
        const auto j = nlohmann::json::parse(fromUtf8Bytes(env, messagesJsonUtf8));
        if (j.is_array()) {
            for (const auto &m : j) {
                msgs.emplace_back(m.value("role", "user"), m.value("content", ""));
            }
        }
    } catch (const std::exception &e) {
        nlohmann::json err = {{"ok", false}, {"error", e.what()}};
        return toUtf8Bytes(env, err.dump());
    }

    ChatSampling sp;
    sp.max_tokens = maxTokens;
    sp.temperature = temperature;
    sp.top_p = topP;
    sp.top_k = topK;
    sp.repeat_penalty = repeatPenalty;

    jobject cb_ref = streamCallback ? env->NewGlobalRef(streamCallback) : nullptr;
    jmethodID on_piece_mid = nullptr;
    if (cb_ref) {
        jclass cls = env->GetObjectClass(cb_ref);
        on_piece_mid = env->GetMethodID(cls, "onTokenUtf8", "([B)V");
        env->DeleteLocalRef(cls);
    }

    std::string full_out;
    std::string utf8_stream_buf;
    ChatStats stats;
    std::string gerr;
    auto flush_cb = [&](bool final) {
        if (!cb_ref || !on_piece_mid) {
            utf8_stream_buf.clear();
            return;
        }
        const size_t cut =
            final ? utf8_stream_buf.size() : utf8CompletePrefixLenJni(utf8_stream_buf);
        if (cut == 0) return;
        JNIEnv *cb_env = getAttachedJniEnv();
        if (!cb_env) return;
        jbyteArray bytes = toUtf8Bytes(cb_env, utf8_stream_buf.substr(0, cut));
        if (bytes) {
            cb_env->CallVoidMethod(cb_ref, on_piece_mid, bytes);
            if (cb_env->ExceptionCheck()) {
                cb_env->ExceptionClear();
            }
            cb_env->DeleteLocalRef(bytes);
        }
        utf8_stream_buf.erase(0, cut);
    };

    const bool ok = backend->generateChat(
        msgs, sp,
        [&](const std::string &piece) {
            if (!cb_ref || !on_piece_mid || piece.empty()) return;
            utf8_stream_buf += piece;
            flush_cb(false);
        },
        full_out, &stats, &gerr);
    flush_cb(true);
    if (cb_ref) {
        env->DeleteGlobalRef(cb_ref);
    }

    const double total_ms = stats.prefill_ms + stats.decode_ms;
    const double tok_s = stats.decode_ms > 0.0
                             ? (static_cast<double>(stats.completion_tokens) * 1000.0 / stats.decode_ms)
                             : 0.0;
    nlohmann::json res = {
        {"ok", ok},
        {"backend", backend->name()},
        {"text", full_out},
        {"error", gerr},
        {"prompt_tokens", stats.prompt_tokens},
        {"cached_tokens", stats.cached_prefix_tokens},
        {"completion_tokens", stats.completion_tokens},
        {"prefill_ms", stats.prefill_ms},
        {"decode_ms", stats.decode_ms},
        {"total_ms", total_ms},
        {"tok_per_s", tok_s},
    };
    return toUtf8Bytes(env, res.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
}

JNIEXPORT jstring JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeSupportedLanguagesJson(JNIEnv *env, jobject) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto &lang : shadowbar::supportedLanguages()) {
        arr.push_back({
            {"code", std::string(lang.code)},
            {"short", std::string(lang.short_label)},
            {"zh", std::string(lang.zh_name)},
            {"en", std::string(lang.en_name)},
        });
    }
    return env->NewStringUTF(arr.dump().c_str());
}

JNIEXPORT jbyteArray JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeProtectMarkdown(
    JNIEnv *env, jobject, jbyteArray textUtf8) {
    const auto p = shadowbar::protectMarkdownForTranslation(fromUtf8Bytes(env, textUtf8));
    nlohmann::json j = {
        {"masked", p.masked_text},
        {"placeholders", p.placeholders},
        {"has_markdown", p.has_markdown},
    };
    return toUtf8Bytes(env, j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
}

JNIEXPORT jbyteArray JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeRestoreMarkdown(
    JNIEnv *env, jobject, jbyteArray textUtf8, jbyteArray placeholdersJsonUtf8) {
    std::vector<std::string> ph;
    try {
        ph = nlohmann::json::parse(fromUtf8Bytes(env, placeholdersJsonUtf8))
                 .get<std::vector<std::string>>();
    } catch (...) {
    }
    const std::string restored =
        shadowbar::restoreMarkdownPlaceholders(fromUtf8Bytes(env, textUtf8), ph);
    return toUtf8Bytes(env, restored);
}

JNIEXPORT jbyteArray JNICALL
Java_com_shadowbar_app_bridge_NativeBridge_nativeSplitScrollChunks(
    JNIEnv *env, jobject, jbyteArray textUtf8, jint maxUnits, jint maxTokens) {
    const auto chunks = shadowbar::splitTextIntoScrollChunks(
        fromUtf8Bytes(env, textUtf8),
        static_cast<size_t>(std::max(50, maxUnits)),
        static_cast<size_t>(std::max(0, maxTokens)));
    nlohmann::json j = chunks;
    return toUtf8Bytes(env, j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
}

} // extern "C"
