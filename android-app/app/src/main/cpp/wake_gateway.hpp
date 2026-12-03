#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace shadowbar::android_node {

struct ChatSampling {
    float temperature = 0.7f;
    float top_p = 0.8f;
    int top_k = 20;
    float repeat_penalty = 1.05f;
    int max_tokens = 512;
};

struct ChatStats {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    bool truncated = false;
};

/// Unified backend interface implemented by both `HyCpuBackend` and `LlamaVulkanBackend`.
class IEngineBackend {
public:
    virtual ~IEngineBackend() = default;
    virtual std::string name() const = 0;          // "arm-cpu" | "vulkan" | "vulkan-cpu-fallback"
    virtual std::string modelId() const = 0;
    virtual bool isLoaded() const = 0;
    virtual void unload() = 0;
    virtual bool generateChat(
        const std::vector<std::pair<std::string, std::string>> &messages,
        const ChatSampling &sampling,
        const std::function<void(const std::string &piece)> &on_piece,
        std::string &full_output,
        ChatStats *stats,
        std::string *error) = 0;
    virtual std::string statusJson() const = 0;
};

/// Cross-platform OpenAI-compatible HTTP gateway supporting Bearer auth,
/// wake-on-request callbacks, idle auto-unload, and unified `/status` telemetry.
class ArmWakeGateway {
public:
    using WakeCallback = std::function<bool(std::string *error)>;
    using ActivityCallback = std::function<void()>;

    ArmWakeGateway() = default;
    ~ArmWakeGateway();

    ArmWakeGateway(const ArmWakeGateway &) = delete;
    ArmWakeGateway &operator=(const ArmWakeGateway &) = delete;

    void setBackend(std::shared_ptr<IEngineBackend> backend);
    std::shared_ptr<IEngineBackend> backend() const;

    void setWakeCallback(WakeCallback cb);
    void setActivityCallback(ActivityCallback cb);
    void setBearerToken(std::string token);
    void setVulkanSummary(std::string gpu_name, bool available);

    bool start(const std::string &host, int port, std::string *error = nullptr);
    void stop();
    bool isRunning() const { return running_.load(); }
    int port() const { return port_.load(); }
    std::string host() const;
    std::string statusJson() const;

private:
    void acceptLoop();
    void handleClient(intptr_t cli_fd);
    bool checkAuth(const std::string &lower_headers, const std::string &raw_headers) const;

    mutable std::mutex mu_;
    std::shared_ptr<IEngineBackend> backend_;
    WakeCallback on_wake_;
    ActivityCallback on_activity_;
    std::string host_ = "127.0.0.1";
    std::string bearer_token_;
    std::string vulkan_gpu_ = "none";
    bool vulkan_available_ = false;

    std::atomic<bool> running_{false};
    std::atomic<int> port_{0};
    std::atomic<intptr_t> listen_fd_{-1};
    std::atomic<int> active_handlers_{0};
    std::atomic<uint64_t> req_total_{0};
    std::atomic<uint64_t> req_errors_{0};
    std::thread accept_thread_;
};

} // namespace shadowbar::android_node
