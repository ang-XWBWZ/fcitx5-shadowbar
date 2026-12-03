#pragma once

#include "wake_gateway.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace shadowbar::android_node {

struct VulkanProbeResult {
    bool available = false;
    std::string device_name = "none";
    std::string api_version;
    std::string error;
};

/// Probes Android/Linux Vulkan physical GPU devices via `<vulkan/vulkan.h>`.
VulkanProbeResult probeVulkanDevice();

/// `llama.cpp` (PR #22836 `Q2_0C` + general GGUF) Vulkan GPU engine with automatic CPU fallback.
class LlamaVulkanBackend final : public IEngineBackend {
public:
    LlamaVulkanBackend() = default;
    ~LlamaVulkanBackend() override;

    bool loadFromPath(const std::string &path,
                      const std::string &display_name,
                      int ctx_len,
                      int threads,
                      int gpu_layers,
                      bool auto_fallback_cpu,
                      std::string *error = nullptr);

    bool loadFromFd(int fd,
                    const std::string &display_name,
                    int ctx_len,
                    int threads,
                    int gpu_layers,
                    bool auto_fallback_cpu,
                    std::string *error = nullptr);

    std::string name() const override;
    std::string modelId() const override;
    bool isLoaded() const override;
    void unload() override;

    bool generateChat(
        const std::vector<std::pair<std::string, std::string>> &messages,
        const ChatSampling &sampling,
        const std::function<void(const std::string &piece)> &on_piece,
        std::string &full_output,
        ChatStats *stats,
        std::string *error) override;

    std::string statusJson() const override;

private:
    bool loadInternal(const std::string &path,
                      int ctx_len,
                      int threads,
                      int gpu_layers,
                      std::string *error);

    mutable std::mutex mu_;
    void *model_ = nullptr; // llama_model*
    void *ctx_ = nullptr;   // llama_context*
    int dup_fd_ = -1;
    std::string model_name_;
    std::string backend_name_ = "vulkan";
    int ctx_len_ = 2048;
    int threads_ = 4;
    int gpu_layers_ = 0;
    std::vector<int32_t> cached_tokens_;

    std::atomic<uint64_t> req_count_{0};
    double last_prefill_ms_ = 0.0;
    double last_decode_ms_ = 0.0;
    double last_tok_s_ = 0.0;
};

} // namespace shadowbar::android_node
