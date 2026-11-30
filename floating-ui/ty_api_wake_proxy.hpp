#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>

namespace shadowbar::floating_ui {

struct TyProxyBackendState {
    enum class Status {
        Sleeping,
        Waking,
        Ready,
        Error,
    };
    Status status = Status::Sleeping;
    int backend_port = 0;
    std::string model_id = "hy-mt2-1.8b-2bit";
    std::string error_message;
};

/// Lightweight loopback HTTP wake gateway & streaming reverse proxy on `hymt_port`.
/// Keeps the configured API port open when the local inference process is idle-unloaded
/// ("sleeping"), automatically wakes the backend on API requests, and forwards SSE
/// streams transparently while tracking real API activity across all clients.
class TyApiWakeProxy final {
public:
    using WakeTriggerFn = std::function<void()>;
    using ActivityFn = std::function<void(bool request_started, bool request_finished)>;

    TyApiWakeProxy() = default;
    ~TyApiWakeProxy();

    TyApiWakeProxy(const TyApiWakeProxy &) = delete;
    TyApiWakeProxy &operator=(const TyApiWakeProxy &) = delete;

    /// Binds `127.0.0.1:listen_port` and starts accepting connections.
    /// Returns false if binding fails (e.g. `EADDRINUSE` from an external server).
    bool start(int listen_port, WakeTriggerFn on_wake, ActivityFn on_activity = {});

    /// Stops listening, aborts in-flight connections, and joins worker threads.
    void stop();

    bool isListening() const;
    int listenPort() const;
    int lastErrno() const;

    /// Updates current backend state and wakes waiting API requests.
    void updateBackendState(const TyProxyBackendState &state);

    /// Number of currently active proxied/waking API requests.
    int activeRequestCount() const;

    /// Milliseconds since last proxied API activity (start/end/stream), or -1 if none.
    int64_t lastActivityAgeMs() const;

    /// Picks an unused ephemeral loopback TCP port (`127.0.0.1`). Returns 0 on error.
    static int pickFreeLoopbackPort();

private:
    void acceptLoop();
    void handleClient(int client_fd);
    void registerTrackedFd(int fd);
    void unregisterTrackedFd(int fd);
    bool waitForBackendReady(int client_fd,
                             int timeout_ms,
                             TyProxyBackendState &out_state,
                             bool force_wake);
    void touchActivity();
    void notifyActivity(bool started, bool finished);

    mutable std::mutex state_mu_;
    std::condition_variable state_cv_;
    TyProxyBackendState backend_state_;
    bool wake_requested_ = false;
    std::chrono::steady_clock::time_point wake_requested_at_{};
    WakeTriggerFn on_wake_;
    ActivityFn on_activity_;

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<int> listen_port_{0};
    std::atomic<int> last_errno_{0};
    std::atomic<int> active_requests_{0};
    std::atomic<int64_t> last_activity_ms_{0};

    int listen_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};
    std::thread accept_thread_;

    std::mutex conn_mu_;
    std::condition_variable workers_cv_;
    std::unordered_set<int> tracked_fds_;
    int active_workers_ = 0;
};

} // namespace shadowbar::floating_ui
