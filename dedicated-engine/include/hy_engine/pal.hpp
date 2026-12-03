#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace shadowbar::hy_engine::pal {

/// Cross-platform read-only memory-mapped file supporting POSIX paths,
/// Android SAF file descriptors (`openFromFd`), and Windows `MapViewOfFile`.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
    MappedFile(MappedFile &&other) noexcept;
    MappedFile &operator=(MappedFile &&other) noexcept;

    bool openPath(const std::string &path, std::string *error = nullptr);
    /// Maps an already-open POSIX file descriptor (does NOT take ownership of `fd`,
    /// or duplicates it internally so the caller may close/retain `fd` safely).
    bool openFromFd(int fd, std::string *error = nullptr);
    void close();

    const uint8_t *data() const { return static_cast<const uint8_t *>(base_); }
    size_t size() const { return size_; }
    bool isOpen() const { return base_ != nullptr && size_ > 0; }

private:
    void *base_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    void *file_handle_ = nullptr;
    void *mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

using SocketFd = intptr_t;
inline constexpr SocketFd kInvalidSocket = -1;

/// Initializes platform networking (`WSAStartup` on Windows, `SIGPIPE` ignore on POSIX).
bool netInit();

/// Closes a TCP socket descriptor cleanly on Windows and POSIX.
void netClose(SocketFd fd);

/// Sends the entire buffer; returns false on peer disconnect or socket error.
bool netSendAll(SocketFd fd, const char *data, size_t len);

/// Receives up to `len` bytes; returns >0 bytes read, 0 on EOF, <0 on error/timeout.
int netRecv(SocketFd fd, char *buf, size_t len);

/// Sets receive timeout in milliseconds (`0` disables timeout).
bool netSetRecvTimeout(SocketFd fd, int timeout_ms);

/// Creates, binds, and listens on `host:port` (`0.0.0.0` or IPv4 address).
SocketFd netBindAndListen(const std::string &host, int port, int backlog = 64, int *out_errno = nullptr);

/// Accepts a new client connection from `listen_fd`.
SocketFd netAccept(SocketFd listen_fd);

/// Polls a single socket for readability (`timeout_ms < 0` blocks until ready).
/// Returns 1 if readable, 0 on timeout, -1 on error.
int netPollReadable(SocketFd fd, int timeout_ms);

/// Connects to `host:port` (IPv4) with optional timeout; returns `kInvalidSocket` on error.
SocketFd netConnect(const std::string &host, int port, int timeout_ms = 5000);

/// Picks an ephemeral free TCP port on `127.0.0.1` (`0` on failure).
int netPickFreeLoopbackPort();

/// Returns user home directory (`HOME` on POSIX, `USERPROFILE` on Windows).
std::string homeDirectory();

/// Returns user config root (`~/.config/shadowbar` or `%APPDATA%\shadowbar`).
std::string defaultConfigRoot();

/// Returns user cache root (`~/.cache/shadowbar` or `%LOCALAPPDATA%\shadowbar\cache`).
std::string defaultCacheRoot();

/// Returns true if `path` exists and is readable.
bool fileReadable(const std::string &path);

/// Returns count of online logical CPUs.
long onlineCpuCount();

/// Returns count of high-performance CPU cores on ARM big.LITTLE SoCs (or `onlineCpuCount()` fallback).
size_t queryPerfCoreCount();

struct SystemMetrics {
    double rss_mb = -1.0;
    double loadavg_1m = -1.0;
    double loadavg_5m = -1.0;
    double loadavg_15m = -1.0;
    double host_uptime_sec = 0.0;
    long cpu_count = 1;
    double mem_total_mb = -1.0;
    double mem_available_mb = -1.0;
    double thermal_celsius = -1.0;
};

/// Reads process RSS, system memory, load averages, and SoC thermal sensor when available.
SystemMetrics querySystemMetrics();

} // namespace shadowbar::hy_engine::pal
