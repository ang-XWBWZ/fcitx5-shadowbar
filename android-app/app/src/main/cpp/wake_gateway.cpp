#include "wake_gateway.hpp"
#include "hy_engine/cpu_caps.hpp"
#include "hy_engine/pal.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <sstream>

namespace shadowbar::android_node {

namespace {

std::string toLowerAscii(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trimAscii(const std::string &s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void sendJson(shadowbar::hy_engine::pal::SocketFd fd, int status, const std::string &body) {
    const char *reason = (status == 200) ? "OK"
                         : (status == 401) ? "Unauthorized"
                         : (status == 405) ? "Method Not Allowed"
                         : (status == 503) ? "Service Unavailable"
                                           : "Bad Request";
    const std::string hdr =
        "HTTP/1.1 " + std::to_string(status) + " " + reason +
        "\r\nContent-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: " + std::to_string(body.size()) +
        "\r\nConnection: close\r\n\r\n";
    shadowbar::hy_engine::pal::netSendAll(fd, hdr.data(), hdr.size());
    shadowbar::hy_engine::pal::netSendAll(fd, body.data(), body.size());
}

size_t utf8CompletePrefixLen(const std::string &s) {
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

bool readHttp(shadowbar::hy_engine::pal::SocketFd fd,
              std::string &method,
              std::string &path,
              std::string &raw_headers,
              std::string &body) {
    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const int n = shadowbar::hy_engine::pal::netRecv(fd, buf, sizeof(buf));
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 256u * 1024u) return false;
    }
    raw_headers = raw.substr(0, hdr_end);
    const size_t line_end = raw_headers.find("\r\n");
    const std::string req_line = (line_end == std::string::npos)
                                     ? raw_headers
                                     : raw_headers.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos
                                                  : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = req_line.substr(0, sp1);
    path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);

    size_t content_len = 0;
    const std::string lower = toLowerAscii(raw_headers);
    if (const size_t cl = lower.find("content-length:"); cl != std::string::npos) {
        content_len = static_cast<size_t>(std::strtoull(lower.c_str() + cl + 15, nullptr, 10));
    }
    body = raw.substr(hdr_end + 4);
    while (body.size() < content_len) {
        const int n = shadowbar::hy_engine::pal::netRecv(fd, buf, sizeof(buf));
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    if (content_len > 0 && body.size() > content_len) {
        body.resize(content_len);
    }
    return true;
}

} // namespace

ArmWakeGateway::~ArmWakeGateway() {
    stop();
}

void ArmWakeGateway::setBackend(std::shared_ptr<IEngineBackend> backend) {
    std::lock_guard<std::mutex> lk(mu_);
    backend_ = std::move(backend);
}

std::shared_ptr<IEngineBackend> ArmWakeGateway::backend() const {
    std::lock_guard<std::mutex> lk(mu_);
    return backend_;
}

void ArmWakeGateway::setWakeCallback(WakeCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    on_wake_ = std::move(cb);
}

void ArmWakeGateway::setActivityCallback(ActivityCallback cb) {
    std::lock_guard<std::mutex> lk(mu_);
    on_activity_ = std::move(cb);
}

void ArmWakeGateway::setBearerToken(std::string token) {
    std::lock_guard<std::mutex> lk(mu_);
    bearer_token_ = std::move(token);
}

void ArmWakeGateway::setVulkanSummary(std::string gpu_name, bool available) {
    std::lock_guard<std::mutex> lk(mu_);
    vulkan_gpu_ = std::move(gpu_name);
    vulkan_available_ = available;
}

std::string ArmWakeGateway::host() const {
    std::lock_guard<std::mutex> lk(mu_);
    return host_;
}

bool ArmWakeGateway::start(const std::string &host, int port, std::string *error) {
    stop();
    int err_no = 0;
    const auto srv = shadowbar::hy_engine::pal::netBindAndListen(host, port, 64, &err_no);
    if (srv == shadowbar::hy_engine::pal::kInvalidSocket) {
        if (error) {
            *error = "bind failed on " + host + ":" + std::to_string(port) +
                     " (errno=" + std::to_string(err_no) + ")";
        }
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        host_ = host;
    }
    port_.store(port);
    listen_fd_.store(static_cast<intptr_t>(srv));
    running_.store(true);
    accept_thread_ = std::thread(&ArmWakeGateway::acceptLoop, this);
    return true;
}

void ArmWakeGateway::stop() {
    if (!running_.exchange(false)) {
        return;
    }
    const auto fd = static_cast<shadowbar::hy_engine::pal::SocketFd>(
        listen_fd_.exchange(static_cast<intptr_t>(shadowbar::hy_engine::pal::kInvalidSocket)));
    shadowbar::hy_engine::pal::netClose(fd);
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    while (active_handlers_.load() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void ArmWakeGateway::acceptLoop() {
    while (running_.load()) {
        const auto srv = static_cast<shadowbar::hy_engine::pal::SocketFd>(listen_fd_.load());
        if (srv == shadowbar::hy_engine::pal::kInvalidSocket) break;
        const int pr = shadowbar::hy_engine::pal::netPollReadable(srv, 250);
        if (pr <= 0) continue;
        const auto cli = shadowbar::hy_engine::pal::netAccept(srv);
        if (cli == shadowbar::hy_engine::pal::kInvalidSocket) continue;
        if (active_handlers_.load() >= 64) {
            sendJson(cli, 503, R"({"error":"server busy"})");
            shadowbar::hy_engine::pal::netClose(cli);
            continue;
        }
        active_handlers_.fetch_add(1);
        std::thread(&ArmWakeGateway::handleClient, this, static_cast<intptr_t>(cli)).detach();
    }
}

bool ArmWakeGateway::checkAuth(const std::string &lower_headers,
                               const std::string &raw_headers) const {
    std::string tok;
    {
        std::lock_guard<std::mutex> lk(mu_);
        tok = bearer_token_;
    }
    if (tok.empty()) return true;

    const size_t pos = lower_headers.find("\r\nauthorization:");
    if (pos == std::string::npos) return false;
    const size_t val_start = pos + 16;
    const size_t val_end = raw_headers.find("\r\n", val_start);
    const std::string val = trimAscii(
        raw_headers.substr(val_start, val_end == std::string::npos ? std::string::npos
                                                                   : val_end - val_start));
    if (val.size() < 7 || toLowerAscii(val.substr(0, 7)) != "bearer ") {
        return false;
    }
    return trimAscii(val.substr(7)) == tok;
}

void ArmWakeGateway::handleClient(intptr_t cli_raw) {
    struct Guard {
        shadowbar::hy_engine::pal::SocketFd fd;
        std::atomic<int> &cnt;
        ~Guard() {
            shadowbar::hy_engine::pal::netClose(fd);
            cnt.fetch_sub(1);
        }
    } guard{static_cast<shadowbar::hy_engine::pal::SocketFd>(cli_raw), active_handlers_};

    std::string method, path, raw_headers, body;
    if (!readHttp(guard.fd, method, path, raw_headers, body)) {
        return;
    }
    const std::string lower_headers = toLowerAscii(raw_headers);

    if (method == "OPTIONS") {
        const std::string preflight =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n";
        shadowbar::hy_engine::pal::netSendAll(guard.fd, preflight.data(), preflight.size());
        return;
    }

    if (method == "GET" && path == "/health") {
        auto b = backend();
        nlohmann::json hj = {
            {"status", "ok"},
            {"backend", b ? b->name() : "sleeping"},
            {"model_loaded", b && b->isLoaded()},
            {"port", port_.load()},
        };
        sendJson(guard.fd, 200, hj.dump());
        return;
    }

    if (!checkAuth(lower_headers, raw_headers)) {
        sendJson(guard.fd, 401, R"({"error":{"message":"invalid or missing bearer token"}})");
        return;
    }

    if (path == "/status" || path == "/stats") {
        if (method != "GET") {
            sendJson(guard.fd, 405, R"({"error":"method_not_allowed"})");
            return;
        }
        sendJson(guard.fd, 200, statusJson());
        return;
    }

    if (method == "GET" && (path == "/v1/models" || path == "/models")) {
        auto b = backend();
        const std::string mid = (b && !b->modelId().empty()) ? b->modelId() : "hy-mt2-1.8b-2bit";
        nlohmann::json mj = {
            {"object", "list"},
            {"data", nlohmann::json::array({{{"id", mid}, {"object", "model"}}})},
        };
        sendJson(guard.fd, 200, mj.dump());
        return;
    }

    if (method == "POST" && path == "/v1/chat/completions") {
        req_total_.fetch_add(1);
        ActivityCallback act_cb;
        WakeCallback wake_cb;
        {
            std::lock_guard<std::mutex> lk(mu_);
            act_cb = on_activity_;
            wake_cb = on_wake_;
        }
        if (act_cb) act_cb();

        auto b = backend();
        if ((!b || !b->isLoaded()) && wake_cb) {
            std::string werr;
            if (!wake_cb(&werr)) {
                req_errors_.fetch_add(1);
                nlohmann::json ej = {{"error", {{"message", werr.empty() ? "wake failed" : werr}}}};
                sendJson(guard.fd, 503, ej.dump());
                return;
            }
            b = backend();
        }
        if (!b || !b->isLoaded()) {
            req_errors_.fetch_add(1);
            sendJson(guard.fd, 503, R"({"error":{"message":"no active model loaded"}})");
            return;
        }

        try {
            const auto j = nlohmann::json::parse(body);
            std::vector<std::pair<std::string, std::string>> msgs;
            if (j.contains("messages") && j["messages"].is_array()) {
                for (const auto &m : j["messages"]) {
                    msgs.emplace_back(m.value("role", "user"), m.value("content", ""));
                }
            }
            ChatSampling sp;
            sp.temperature = j.value("temperature", 0.7f);
            sp.top_p = j.value("top_p", 0.8f);
            sp.top_k = j.value("top_k", 20);
            sp.repeat_penalty = j.value("repeat_penalty", j.value("repetition_penalty", 1.05f));
            sp.max_tokens = j.value("max_tokens", 512);
            const bool stream = j.value("stream", false);

            if (stream) {
                const std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                shadowbar::hy_engine::pal::netSendAll(guard.fd, hdr.data(), hdr.size());

                std::string full_out;
                std::string stream_buf;
                ChatStats stats;
                std::string gerr;
                auto flush = [&](bool final) {
                    const size_t cut = final ? stream_buf.size() : utf8CompletePrefixLen(stream_buf);
                    if (cut == 0) return;
                    nlohmann::json ev = {
                        {"choices",
                         nlohmann::json::array(
                             {{{"index", 0},
                               {"delta", {{"content", stream_buf.substr(0, cut)}}}}})}};
                    const std::string frame =
                        "data: " +
                        ev.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                        "\n\n";
                    shadowbar::hy_engine::pal::netSendAll(guard.fd, frame.data(), frame.size());
                    stream_buf.erase(0, cut);
                };

                if (!b->generateChat(
                        msgs, sp,
                        [&](const std::string &piece) {
                            stream_buf += piece;
                            flush(false);
                        },
                        full_out, &stats, &gerr)) {
                    req_errors_.fetch_add(1);
                }
                flush(true);
                if (act_cb) act_cb();

                nlohmann::json final_ev = {
                    {"choices",
                     nlohmann::json::array(
                         {{{"index", 0},
                           {"delta", nlohmann::json::object()},
                           {"finish_reason", stats.truncated ? "length" : "stop"}}})},
                    {"usage",
                     {{"prompt_tokens", stats.prompt_tokens},
                      {"completion_tokens", stats.completion_tokens},
                      {"total_tokens", stats.prompt_tokens + stats.completion_tokens},
                      {"prompt_tokens_details", {{"cached_tokens", stats.cached_prefix_tokens}}}}}};
                const std::string end_frames =
                    "data: " +
                    final_ev.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                    "\n\ndata: [DONE]\n\n";
                shadowbar::hy_engine::pal::netSendAll(guard.fd, end_frames.data(), end_frames.size());
            } else {
                std::string full_out;
                ChatStats stats;
                std::string gerr;
                if (!b->generateChat(msgs, sp, {}, full_out, &stats, &gerr)) {
                    req_errors_.fetch_add(1);
                    nlohmann::json ej = {{"error", {{"message", gerr}}}};
                    sendJson(guard.fd, 500, ej.dump());
                    return;
                }
                if (act_cb) act_cb();
                nlohmann::json resp = {
                    {"choices",
                     nlohmann::json::array(
                         {{{"index", 0},
                           {"message", {{"role", "assistant"}, {"content", full_out}}},
                           {"finish_reason", stats.truncated ? "length" : "stop"}}})},
                    {"usage",
                     {{"prompt_tokens", stats.prompt_tokens},
                      {"completion_tokens", stats.completion_tokens},
                      {"total_tokens", stats.prompt_tokens + stats.completion_tokens},
                      {"prompt_tokens_details", {{"cached_tokens", stats.cached_prefix_tokens}}}}}};
                sendJson(guard.fd, 200,
                         resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
            }
        } catch (const std::exception &e) {
            req_errors_.fetch_add(1);
            nlohmann::json ej = {{"error", {{"message", e.what()}}}};
            sendJson(guard.fd, 400, ej.dump());
        }
        return;
    }

    sendJson(guard.fd, 404, R"({"error":"not found"})");
}

std::string ArmWakeGateway::statusJson() const {
    auto b = backend();
    nlohmann::json j;
    j["gateway_running"] = running_.load();
    j["port"] = port_.load();
    {
        std::lock_guard<std::mutex> lk(mu_);
        j["host"] = host_;
        j["auth_enabled"] = !bearer_token_.empty();
        j["vulkan_available"] = vulkan_available_;
        j["vulkan_gpu"] = vulkan_gpu_;
    }
    j["requests_total"] = req_total_.load();
    j["requests_errors"] = req_errors_.load();
    j["cpu_caps"] = shadowbar::hy_engine::formatCpuCapabilities(
        shadowbar::hy_engine::detectCpuCapabilities());
    const auto sm = shadowbar::hy_engine::pal::querySystemMetrics();
    j["system"] = {
        {"rss_mb", sm.rss_mb},
        {"mem_total_mb", sm.mem_total_mb},
        {"mem_available_mb", sm.mem_available_mb},
        {"cpu_count", sm.cpu_count},
        {"thermal_celsius", sm.thermal_celsius},
    };
    if (b) {
        try {
            j["engine"] = nlohmann::json::parse(b->statusJson());
        } catch (...) {
            j["engine"] = {{"name", b->name()}, {"loaded", b->isLoaded()}};
        }
        j["active_backend"] = b->name();
        j["model_loaded"] = b->isLoaded();
        j["model_id"] = b->modelId();
    } else {
        j["active_backend"] = "sleeping";
        j["model_loaded"] = false;
        j["model_id"] = "";
    }
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

} // namespace shadowbar::android_node
