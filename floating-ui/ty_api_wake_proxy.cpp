#include "ty_api_wake_proxy.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#ifndef POLLRDHUP
#define POLLRDHUP 0
#endif

namespace shadowbar::floating_ui {

namespace {

constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
constexpr size_t kMaxHttpBodyBytes = 16u * 1024u * 1024u;
constexpr int kWakeWaitTimeoutMs = 35000;
constexpr int kRequestReadTimeoutMs = 10000;

int64_t steadyNowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void setCloExec(int fd) {
    if (fd >= 0) {
        const int flags = ::fcntl(fd, F_GETFD);
        if (flags >= 0) {
            ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
        }
    }
}

void setNonBlocking(int fd) {
    if (fd >= 0) {
        const int flags = ::fcntl(fd, F_GETFL);
        if (flags >= 0) {
            ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
    }
}

bool sendAllFd(int fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && (errno == EINTR)) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{fd, POLLOUT, 0};
            if (::poll(&pfd, 1, 5000) > 0) {
                continue;
            }
        }
        return false;
    }
    return true;
}

void sendHttpResponse(int fd,
                      int status,
                      const char *reason,
                      const char *content_type,
                      const std::string &body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + reason +
                      "\r\nContent-Type: " + content_type +
                      "\r\nContent-Length: " + std::to_string(body.size()) +
                      "\r\nConnection: close\r\n\r\n";
    if (sendAllFd(fd, hdr.data(), hdr.size()) && !body.empty()) {
        sendAllFd(fd, body.data(), body.size());
    }
}

std::string toLowerAscii(std::string s) {
    for (char &ch : s) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return s;
}

std::string trimAscii(std::string_view sv) {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' ||
            sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' ||
            sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

struct ParsedHttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool chunked = false;
};

bool pollReadable(int fd, int timeout_ms) {
    pollfd pfd{fd, POLLIN, 0};
    while (true) {
        const int rc = ::poll(&pfd, 1, timeout_ms);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        return rc > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR));
    }
}

bool readHttpRequest(int fd, ParsedHttpRequest &out) {
    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        if (!pollReadable(fd, kRequestReadTimeoutMs)) {
            return false;
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > kMaxHttpHeaderBytes && hdr_end == std::string::npos) {
            return false;
        }
    }

    const std::string header_block = raw.substr(0, hdr_end);
    const size_t first_crlf = header_block.find("\r\n");
    const std::string req_line =
        (first_crlf == std::string::npos) ? header_block
                                          : header_block.substr(0, first_crlf);

    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos
                                                  : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        return false;
    }
    out.method = req_line.substr(0, sp1);
    out.target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    out.version = trimAscii(req_line.substr(sp2 + 1));
    if (out.version.empty()) {
        out.version = "HTTP/1.1";
    }

    const size_t qpos = out.target.find('?');
    if (qpos == std::string::npos) {
        out.path = out.target;
        out.query.clear();
    } else {
        out.path = out.target.substr(0, qpos);
        out.query = out.target.substr(qpos + 1);
    }

    size_t content_len = 0;
    bool has_expect_100 = false;
    size_t pos = (first_crlf == std::string::npos) ? header_block.size()
                                                   : (first_crlf + 2);
    while (pos < header_block.size()) {
        const size_t next = header_block.find("\r\n", pos);
        const std::string line =
            (next == std::string::npos)
                ? header_block.substr(pos)
                : header_block.substr(pos, next - pos);
        pos = (next == std::string::npos) ? header_block.size() : (next + 2);
        const size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string name = trimAscii(line.substr(0, colon));
        const std::string val = trimAscii(line.substr(colon + 1));
        const std::string lower_name = toLowerAscii(name);
        if (lower_name == "content-length") {
            content_len = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
            if (content_len > kMaxHttpBodyBytes) {
                return false;
            }
        } else if (lower_name == "transfer-encoding" &&
                   toLowerAscii(val).find("chunked") != std::string::npos) {
            out.chunked = true;
        } else if (lower_name == "expect" &&
                   toLowerAscii(val).find("100-continue") != std::string::npos) {
            has_expect_100 = true;
        }
        out.headers.emplace_back(name, val);
    }

    std::string leftover = raw.substr(hdr_end + 4);
    if (has_expect_100) {
        static constexpr char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
        sendAllFd(fd, kContinue, sizeof(kContinue) - 1);
    }

    if (out.chunked) {
        std::string buf_str = std::move(leftover);
        auto ensure_bytes = [&](size_t needed) -> bool {
            while (buf_str.size() < needed) {
                if (!pollReadable(fd, kRequestReadTimeoutMs)) {
                    return false;
                }
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                if (n <= 0) {
                    return false;
                }
                buf_str.append(buf, static_cast<size_t>(n));
                if (buf_str.size() + out.body.size() > kMaxHttpBodyBytes) {
                    return false;
                }
            }
            return true;
        };

        while (true) {
            size_t line_end = buf_str.find("\r\n");
            while (line_end == std::string::npos) {
                if (!ensure_bytes(buf_str.size() + 1)) {
                    return false;
                }
                line_end = buf_str.find("\r\n");
            }
            std::string size_line = buf_str.substr(0, line_end);
            if (const size_t semi = size_line.find(';'); semi != std::string::npos) {
                size_line.resize(semi);
            }
            const size_t chunk_sz =
                static_cast<size_t>(std::strtoull(size_line.c_str(), nullptr, 16));
            buf_str.erase(0, line_end + 2);
            if (chunk_sz == 0) {
                // Consume trailing headers up to \r\n (or empty line).
                while (buf_str.find("\r\n") == std::string::npos) {
                    if (!ensure_bytes(buf_str.size() + 1)) {
                        break;
                    }
                }
                break;
            }
            if (out.body.size() + chunk_sz > kMaxHttpBodyBytes) {
                return false;
            }
            if (!ensure_bytes(chunk_sz + 2)) {
                return false;
            }
            out.body.append(buf_str.data(), chunk_sz);
            buf_str.erase(0, chunk_sz + 2);
        }
    } else if (content_len > 0) {
        out.body = std::move(leftover);
        while (out.body.size() < content_len) {
            if (!pollReadable(fd, kRequestReadTimeoutMs)) {
                return false;
            }
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
            out.body.append(buf, static_cast<size_t>(n));
        }
        if (out.body.size() > content_len) {
            out.body.resize(content_len);
        }
    }

    return true;
}

std::string buildUpstreamRequest(const ParsedHttpRequest &req, int backend_port) {
    std::string out;
    out.reserve(512 + req.body.size());
    out += req.method;
    out += ' ';
    out += req.target;
    out += ' ';
    out += req.version;
    out += "\r\n";

    bool has_content_length = false;
    for (const auto &[k, v] : req.headers) {
        const std::string lk = toLowerAscii(k);
        if (lk == "host" || lk == "connection" || lk == "proxy-connection" ||
            lk == "expect" || lk == "transfer-encoding" || lk == "content-length") {
            continue;
        }
        out += k;
        out += ": ";
        out += v;
        out += "\r\n";
    }
    out += "Host: 127.0.0.1:";
    out += std::to_string(backend_port);
    out += "\r\nConnection: close\r\n";
    if (!req.body.empty() || req.method == "POST" || req.method == "PUT") {
        out += "Content-Length: ";
        out += std::to_string(req.body.size());
        out += "\r\n";
        has_content_length = true;
    }
    (void)has_content_length;
    out += "\r\n";
    out += req.body;
    return out;
}

int connectLoopback(int port, int timeout_ms) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return -1;
    }
    int nodelay = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    setNonBlocking(fd);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));

    int rc = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
    if (rc < 0 && errno == EINPROGRESS) {
        pollfd pfd{fd, POLLOUT, 0};
        const int prc = ::poll(&pfd, 1, timeout_ms);
        if (prc <= 0) {
            ::close(fd);
            return -1;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 ||
            so_err != 0) {
            ::close(fd);
            return -1;
        }
    } else if (rc < 0) {
        ::close(fd);
        return -1;
    }

    // Restore blocking mode for simple send/poll relay.
    const int flags = ::fcntl(fd, F_GETFL);
    if (flags >= 0) {
        ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
    }
    return fd;
}

bool isClientDisconnected(int client_fd) {
    pollfd pfd{client_fd, POLLIN | POLLRDHUP | POLLERR | POLLHUP, 0};
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) {
        return false;
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLRDHUP)) {
        return true;
    }
    if (pfd.revents & POLLIN) {
        char ch = 0;
        const ssize_t n = ::recv(client_fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) {
            return true;
        }
    }
    return false;
}

bool queryHasTruthyFlag(const std::string &query, const char *key) {
    if (query.empty()) {
        return false;
    }
    const std::string needle = std::string(key) + "=";
    size_t pos = 0;
    while (pos < query.size()) {
        const size_t amp = query.find('&', pos);
        const std::string part =
            (amp == std::string::npos) ? query.substr(pos)
                                       : query.substr(pos, amp - pos);
        pos = (amp == std::string::npos) ? query.size() : (amp + 1);
        if (part.rfind(needle, 0) == 0) {
            const std::string val = toLowerAscii(part.substr(needle.size()));
            return val == "1" || val == "true" || val == "yes";
        }
    }
    return false;
}

bool queryHasFalsyFlag(const std::string &query, const char *key) {
    if (query.empty()) {
        return false;
    }
    const std::string needle = std::string(key) + "=";
    size_t pos = 0;
    while (pos < query.size()) {
        const size_t amp = query.find('&', pos);
        const std::string part =
            (amp == std::string::npos) ? query.substr(pos)
                                       : query.substr(pos, amp - pos);
        pos = (amp == std::string::npos) ? query.size() : (amp + 1);
        if (part.rfind(needle, 0) == 0) {
            const std::string val = toLowerAscii(part.substr(needle.size()));
            return val == "0" || val == "false" || val == "no";
        }
    }
    return false;
}

std::string makeModelsJson(const std::string &model_id, bool sleeping) {
    nlohmann::json obj = {
        {"id", model_id.empty() ? "hy-mt2-1.8b-2bit" : model_id},
        {"object", "model"},
    };
    if (sleeping) {
        obj["sleeping"] = true;
    }
    nlohmann::json resp = {
        {"object", "list"},
        {"data", nlohmann::json::array({obj})},
    };
    return resp.dump();
}

} // namespace

TyApiWakeProxy::~TyApiWakeProxy() {
    stop();
}

int TyApiWakeProxy::pickFreeLoopbackPort() {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return 0;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return 0;
    }
    socklen_t len = sizeof(addr);
    int port = 0;
    if (::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0) {
        port = ntohs(addr.sin_port);
    }
    ::close(fd);
    return port;
}

bool TyApiWakeProxy::start(int listen_port,
                           WakeTriggerFn on_wake,
                           ActivityFn on_activity) {
    const int clamped_port = std::clamp(listen_port, 1024, 65535);
    if (running_.load(std::memory_order_acquire) &&
        listen_port_.load(std::memory_order_acquire) == clamped_port) {
        std::lock_guard<std::mutex> lk(state_mu_);
        on_wake_ = std::move(on_wake);
        on_activity_ = std::move(on_activity);
        last_errno_.store(0, std::memory_order_relaxed);
        return true;
    }

    stop();

    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        last_errno_.store(errno, std::memory_order_relaxed);
        return false;
    }
    int yes = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(clamped_port));
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 64) != 0) {
        last_errno_.store(errno, std::memory_order_relaxed);
        ::close(fd);
        return false;
    }

    if (::pipe(wake_pipe_) != 0) {
        last_errno_.store(errno, std::memory_order_relaxed);
        ::close(fd);
        return false;
    }
    setCloExec(wake_pipe_[0]);
    setCloExec(wake_pipe_[1]);
    setNonBlocking(wake_pipe_[0]);
    setNonBlocking(wake_pipe_[1]);

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        on_wake_ = std::move(on_wake);
        on_activity_ = std::move(on_activity);
        wake_requested_ = false;
    }
    listen_fd_ = fd;
    listen_port_.store(clamped_port, std::memory_order_release);
    last_errno_.store(0, std::memory_order_relaxed);
    stop_requested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    accept_thread_ = std::thread([this]() { acceptLoop(); });
    return true;
}

void TyApiWakeProxy::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel) &&
        listen_fd_ < 0 && !accept_thread_.joinable()) {
        return;
    }
    stop_requested_.store(true, std::memory_order_release);
    state_cv_.notify_all();

    if (wake_pipe_[1] >= 0) {
        const char b = 1;
        const ssize_t ignored = ::write(wake_pipe_[1], &b, 1);
        (void)ignored;
    }

    {
        std::lock_guard<std::mutex> lk(conn_mu_);
        for (int fd : tracked_fds_) {
            ::shutdown(fd, SHUT_RDWR);
        }
    }

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }

    {
        std::unique_lock<std::mutex> lk(conn_mu_);
        workers_cv_.wait(lk, [this]() { return active_workers_ == 0; });
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (wake_pipe_[0] >= 0) {
        ::close(wake_pipe_[0]);
        wake_pipe_[0] = -1;
    }
    if (wake_pipe_[1] >= 0) {
        ::close(wake_pipe_[1]);
        wake_pipe_[1] = -1;
    }
    listen_port_.store(0, std::memory_order_release);
}

bool TyApiWakeProxy::isListening() const {
    return running_.load(std::memory_order_acquire);
}

int TyApiWakeProxy::listenPort() const {
    return listen_port_.load(std::memory_order_acquire);
}

int TyApiWakeProxy::lastErrno() const {
    return last_errno_.load(std::memory_order_acquire);
}

int TyApiWakeProxy::activeRequestCount() const {
    return active_requests_.load(std::memory_order_acquire);
}

int64_t TyApiWakeProxy::lastActivityAgeMs() const {
    const int64_t last = last_activity_ms_.load(std::memory_order_acquire);
    if (last <= 0) {
        return -1;
    }
    const int64_t now = steadyNowMs();
    return (now >= last) ? (now - last) : 0;
}

void TyApiWakeProxy::touchActivity() {
    last_activity_ms_.store(steadyNowMs(), std::memory_order_release);
}

void TyApiWakeProxy::notifyActivity(bool started, bool finished) {
    ActivityFn fn;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        fn = on_activity_;
    }
    if (fn) {
        fn(started, finished);
    }
}

void TyApiWakeProxy::updateBackendState(const TyProxyBackendState &state) {
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        backend_state_ = state;
        if (state.status == TyProxyBackendState::Status::Waking ||
            state.status == TyProxyBackendState::Status::Ready ||
            state.status == TyProxyBackendState::Status::Error) {
            wake_requested_ = false;
        }
    }
    state_cv_.notify_all();
}

void TyApiWakeProxy::registerTrackedFd(int fd) {
    if (fd < 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(conn_mu_);
    tracked_fds_.insert(fd);
}

void TyApiWakeProxy::unregisterTrackedFd(int fd) {
    if (fd < 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(conn_mu_);
    tracked_fds_.erase(fd);
}

void TyApiWakeProxy::acceptLoop() {
    while (!stop_requested_.load(std::memory_order_acquire)) {
        pollfd pfds[2] = {
            {listen_fd_, POLLIN, 0},
            {wake_pipe_[0], POLLIN, 0},
        };
        const int rc = ::poll(pfds, 2, -1);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (pfds[1].revents & POLLIN) {
            char drain[32];
            while (::read(wake_pipe_[0], drain, sizeof(drain)) > 0) {
            }
            if (stop_requested_.load(std::memory_order_acquire)) {
                break;
            }
        }
        if (pfds[0].revents & POLLIN) {
            const int cli = ::accept(listen_fd_, nullptr, nullptr);
            if (cli < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                    continue;
                }
                if (stop_requested_.load(std::memory_order_acquire)) {
                    break;
                }
                continue;
            }
            setCloExec(cli);
            int nodelay = 1;
            ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

            {
                std::lock_guard<std::mutex> lk(conn_mu_);
                ++active_workers_;
                tracked_fds_.insert(cli);
            }
            std::thread([this, cli]() {
                handleClient(cli);
                unregisterTrackedFd(cli);
                ::close(cli);
                std::lock_guard<std::mutex> lk(conn_mu_);
                --active_workers_;
                if (active_workers_ == 0) {
                    workers_cv_.notify_all();
                }
            }).detach();
        }
    }
}

bool TyApiWakeProxy::waitForBackendReady(int client_fd,
                                         int timeout_ms,
                                         TyProxyBackendState &out_state,
                                         bool force_wake) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    bool triggered_here = false;

    while (!stop_requested_.load(std::memory_order_acquire)) {
        WakeTriggerFn wake_fn;
        bool should_trigger = false;
        {
            std::unique_lock<std::mutex> lk(state_mu_);
            out_state = backend_state_;
            if (backend_state_.status == TyProxyBackendState::Status::Ready &&
                backend_state_.backend_port > 0 && !force_wake) {
                return true;
            }
            const auto now = std::chrono::steady_clock::now();
            const bool need_wake =
                force_wake ||
                backend_state_.status == TyProxyBackendState::Status::Sleeping ||
                backend_state_.status == TyProxyBackendState::Status::Error;
            if (need_wake) {
                if (backend_state_.status == TyProxyBackendState::Status::Error &&
                    triggered_here && !wake_requested_) {
                    return false;
                }
                const bool cooldown_expired =
                    !wake_requested_ ||
                    (now - wake_requested_at_ >= std::chrono::milliseconds(500));
                if (cooldown_expired) {
                    wake_requested_ = true;
                    wake_requested_at_ = now;
                    wake_fn = on_wake_;
                    should_trigger = true;
                    force_wake = false;
                }
            }
        }

        if (should_trigger && wake_fn) {
            triggered_here = true;
            wake_fn();
        }

        if (std::chrono::steady_clock::now() >= deadline) {
            std::lock_guard<std::mutex> lk(state_mu_);
            out_state = backend_state_;
            if (out_state.error_message.empty()) {
                out_state.error_message = "唤醒本地推理服务超时";
            }
            return false;
        }
        if (isClientDisconnected(client_fd)) {
            return false;
        }

        std::unique_lock<std::mutex> lk(state_mu_);
        state_cv_.wait_for(lk, std::chrono::milliseconds(100), [this]() {
            return stop_requested_.load(std::memory_order_acquire) ||
                   (!wake_requested_ &&
                    (backend_state_.status == TyProxyBackendState::Status::Ready ||
                     backend_state_.status == TyProxyBackendState::Status::Error));
        });
    }
    return false;
}

void TyApiWakeProxy::handleClient(int client_fd) {
    ParsedHttpRequest req;
    if (!readHttpRequest(client_fd, req)) {
        return;
    }

    auto snapshot_state = [this]() {
        std::lock_guard<std::mutex> lk(state_mu_);
        return backend_state_;
    };

    auto forward_once = [&](int backend_port, bool synthesize_models_404,
                            const std::string &model_id) -> bool {
        const int upstream_fd = connectLoopback(backend_port, 3000);
        if (upstream_fd < 0) {
            return false;
        }
        registerTrackedFd(upstream_fd);

        auto close_upstream = [&]() {
            unregisterTrackedFd(upstream_fd);
            ::close(upstream_fd);
        };

        const std::string wire_req = buildUpstreamRequest(req, backend_port);
        if (!sendAllFd(upstream_fd, wire_req.data(), wire_req.size())) {
            close_upstream();
            return false;
        }

        if (synthesize_models_404) {
            std::string resp_buf;
            char buf[4096];
            while (true) {
                pollfd pfds[2] = {
                    {upstream_fd, POLLIN, 0},
                    {client_fd, POLLRDHUP | POLLHUP | POLLERR, 0},
                };
                const int prc = ::poll(pfds, 2, 10000);
                if (prc <= 0) {
                    break;
                }
                if (pfds[1].revents & (POLLRDHUP | POLLHUP | POLLERR)) {
                    close_upstream();
                    return true;
                }
                if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
                    const ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
                    if (n <= 0) {
                        break;
                    }
                    resp_buf.append(buf, static_cast<size_t>(n));
                    if (resp_buf.size() >= 65536) {
                        break;
                    }
                }
            }
            close_upstream();
            if (resp_buf.rfind("HTTP/1.1 404", 0) == 0 ||
                resp_buf.rfind("HTTP/1.0 404", 0) == 0) {
                sendHttpResponse(client_fd, 200, "OK", "application/json",
                                 makeModelsJson(model_id, false));
            } else if (!resp_buf.empty()) {
                sendAllFd(client_fd, resp_buf.data(), resp_buf.size());
            } else {
                sendHttpResponse(client_fd, 200, "OK", "application/json",
                                 makeModelsJson(model_id, false));
            }
            return true;
        }

        char buf[8192];
        while (!stop_requested_.load(std::memory_order_acquire)) {
            pollfd pfds[2] = {
                {upstream_fd, POLLIN, 0},
                {client_fd, POLLIN | POLLRDHUP | POLLHUP | POLLERR, 0},
            };
            const int prc = ::poll(pfds, 2, 60000);
            if (prc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if (prc == 0) {
                break;
            }
            if (pfds[1].revents & (POLLRDHUP | POLLHUP | POLLERR)) {
                break;
            }
            if (pfds[1].revents & POLLIN) {
                char peek_buf = 0;
                if (::recv(client_fd, &peek_buf, 1, MSG_PEEK | MSG_DONTWAIT) == 0) {
                    break;
                }
            }
            if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
                const ssize_t n = ::recv(upstream_fd, buf, sizeof(buf), 0);
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                if (n <= 0) {
                    break;
                }
                touchActivity();
                if (!sendAllFd(client_fd, buf, static_cast<size_t>(n))) {
                    break;
                }
            }
        }
        close_upstream();
        return true;
    };

    // 1. Non-waking health probe
    if ((req.method == "GET" || req.method == "HEAD") && req.path == "/health") {
        const TyProxyBackendState st = snapshot_state();
        if (st.status == TyProxyBackendState::Status::Ready && st.backend_port > 0) {
            if (forward_once(st.backend_port, false, st.model_id)) {
                return;
            }
        }
        if (st.status == TyProxyBackendState::Status::Waking) {
            sendHttpResponse(
                client_fd, 503, "Service Unavailable", "application/json",
                R"({"error":{"code":503,"message":"Loading model","type":"unavailable_error"}})");
            return;
        }
        sendHttpResponse(
            client_fd, 503, "Service Unavailable", "application/json",
            R"({"status":"sleeping","wake_on_request":true})");
        return;
    }

    // 2. Non-waking slot inspection
    if (req.method == "GET" && req.path == "/slots") {
        const TyProxyBackendState st = snapshot_state();
        if (st.status == TyProxyBackendState::Status::Ready && st.backend_port > 0) {
            if (forward_once(st.backend_port, false, st.model_id)) {
                return;
            }
        }
        sendHttpResponse(
            client_fd, 200, "OK", "application/json",
            R"([{"id":0,"is_processing":false,"sleeping":true}])");
        return;
    }

    // 3. OpenAI /v1/models discovery without forcing cold model load when sleeping
    if (req.method == "GET" &&
        (req.path == "/v1/models" || req.path == "/models")) {
        const TyProxyBackendState st = snapshot_state();
        if (st.status == TyProxyBackendState::Status::Ready && st.backend_port > 0) {
            if (forward_once(st.backend_port, true, st.model_id)) {
                return;
            }
        }
        sendHttpResponse(client_fd, 200, "OK", "application/json",
                         makeModelsJson(st.model_id, true));
        return;
    }

    // Track active request & activity for wake + inference routes so idle-unload never interrupts.
    active_requests_.fetch_add(1, std::memory_order_acq_rel);
    touchActivity();
    notifyActivity(true, false);
    struct ActiveGuard {
        TyApiWakeProxy *self;
        ~ActiveGuard() {
            self->touchActivity();
            self->active_requests_.fetch_sub(1, std::memory_order_acq_rel);
            self->notifyActivity(false, true);
        }
    } guard{this};

    // 4. Explicit /wake endpoint
    if ((req.method == "POST" || req.method == "GET") &&
        (req.path == "/wake" || req.path == "/v1/wake")) {
        const bool async_wake =
            queryHasTruthyFlag(req.query, "async") ||
            queryHasFalsyFlag(req.query, "wait");
        if (async_wake) {
            TyProxyBackendState st = snapshot_state();
            if (st.status == TyProxyBackendState::Status::Ready && st.backend_port > 0) {
                nlohmann::json ok = {{"status", "awake"},
                                     {"port", listenPort()},
                                     {"backend_port", st.backend_port}};
                sendHttpResponse(client_fd, 200, "OK", "application/json", ok.dump());
                return;
            }
            WakeTriggerFn wake_fn;
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                wake_requested_ = true;
                wake_requested_at_ = std::chrono::steady_clock::now();
                wake_fn = on_wake_;
            }
            if (wake_fn) {
                wake_fn();
            }
            sendHttpResponse(client_fd, 202, "Accepted", "application/json",
                             R"({"status":"waking"})");
            return;
        }

        TyProxyBackendState st;
        if (!waitForBackendReady(client_fd, kWakeWaitTimeoutMs, st, false)) {
            if (isClientDisconnected(client_fd) ||
                stop_requested_.load(std::memory_order_acquire)) {
                return;
            }
            nlohmann::json err = {
                {"error",
                 {{"message", st.error_message.empty() ? "唤醒本地服务失败"
                                                       : st.error_message},
                  {"type", "wake_failed"}}}};
            sendHttpResponse(client_fd, 503, "Service Unavailable",
                             "application/json", err.dump());
            return;
        }
        nlohmann::json ok = {{"status", "awake"},
                             {"port", listenPort()},
                             {"backend_port", st.backend_port}};
        sendHttpResponse(client_fd, 200, "OK", "application/json", ok.dump());
        return;
    }

    // 5. Inference & general API requests: wake if sleeping, then stream/proxy transparently.
    TyProxyBackendState st;
    if (!waitForBackendReady(client_fd, kWakeWaitTimeoutMs, st, false)) {
        if (isClientDisconnected(client_fd) ||
            stop_requested_.load(std::memory_order_acquire)) {
            return;
        }
        nlohmann::json err = {
            {"error",
             {{"message", st.error_message.empty() ? "本地推理服务未就绪"
                                                   : st.error_message},
              {"type", "wake_failed"}}}};
        sendHttpResponse(client_fd, 503, "Service Unavailable",
                         "application/json", err.dump());
        return;
    }

    if (!forward_once(st.backend_port, false, st.model_id)) {
        // Backend may have just died before Qt processed QProcess::finished; try one re-wake.
        if (waitForBackendReady(client_fd, kWakeWaitTimeoutMs, st, true) &&
            forward_once(st.backend_port, false, st.model_id)) {
            return;
        }
        if (!isClientDisconnected(client_fd) &&
            !stop_requested_.load(std::memory_order_acquire)) {
            sendHttpResponse(
                client_fd, 502, "Bad Gateway", "application/json",
                R"({"error":{"message":"无法连接到本地推理后端","type":"backend_unreachable"}})");
        }
    }
}

} // namespace shadowbar::floating_ui
