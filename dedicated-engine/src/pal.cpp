#include "hy_engine/pal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <psapi.h>
#  include <io.h>
#else
#  include <arpa/inet.h>
#  include <cerrno>
#  include <csignal>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <sys/mman.h>
#  include <sys/socket.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace shadowbar::hy_engine::pal {

// ============================================================================
// MappedFile
// ============================================================================

MappedFile::~MappedFile() {
    close();
}

MappedFile::MappedFile(MappedFile &&other) noexcept
    : base_(other.base_),
      size_(other.size_)
#ifdef _WIN32
      ,
      file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_)
#else
      ,
      fd_(other.fd_)
#endif
{
    other.base_ = nullptr;
    other.size_ = 0;
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MappedFile &MappedFile::operator=(MappedFile &&other) noexcept {
    if (this != &other) {
        close();
        base_ = other.base_;
        size_ = other.size_;
        other.base_ = nullptr;
        other.size_ = 0;
#ifdef _WIN32
        file_handle_ = other.file_handle_;
        mapping_handle_ = other.mapping_handle_;
        other.file_handle_ = nullptr;
        other.mapping_handle_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
    }
    return *this;
}

void MappedFile::close() {
#ifdef _WIN32
    if (base_) {
        UnmapViewOfFile(base_);
        base_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (base_ && base_ != MAP_FAILED) {
        munmap(base_, size_);
    }
    base_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
}

bool MappedFile::openPath(const std::string &path, std::string *error) {
    close();
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) {
        if (error) *error = "invalid UTF-8 model path";
        return false;
    }
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);

    HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        if (error) *error = "failed to open model file for mmap";
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(fh);
        if (error) *error = "failed to stat model file";
        return false;
    }
    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        if (error) *error = "CreateFileMappingW failed";
        return false;
    }
    void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        if (error) *error = "MapViewOfFile failed";
        return false;
    }
    file_handle_ = fh;
    mapping_handle_ = mh;
    base_ = view;
    size_ = static_cast<size_t>(fsz.QuadPart);
    return true;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (error) *error = "failed to open model file for mmap";
        return false;
    }
    const bool ok = openFromFd(fd, error);
    ::close(fd);
    return ok;
#endif
}

bool MappedFile::openFromFd(int fd, std::string *error) {
    close();
#ifdef _WIN32
    (void)fd;
    if (error) *error = "openFromFd is only supported on POSIX/Android";
    return false;
#else
    if (fd < 0) {
        if (error) *error = "invalid file descriptor for mmap";
        return false;
    }
    const int dup_fd = ::dup(fd);
    if (dup_fd < 0) {
        if (error) *error = "dup(fd) failed for mmap";
        return false;
    }
    struct stat st {};
    if (::fstat(dup_fd, &st) != 0 || st.st_size <= 0) {
        ::close(dup_fd);
        if (error) *error = "failed to stat model fd";
        return false;
    }
    const size_t fsz = static_cast<size_t>(st.st_size);
    void *mapped = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, dup_fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(dup_fd);
        if (error) *error = "mmap failed on model fd";
        return false;
    }
    fd_ = dup_fd;
    base_ = mapped;
    size_ = fsz;
    return true;
#endif
}

// ============================================================================
// Networking
// ============================================================================

bool netInit() {
#ifdef _WIN32
    static const bool ok = []() {
        WSADATA wsa{};
        return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    return ok;
#else
    std::signal(SIGPIPE, SIG_IGN);
    return true;
#endif
}

void netClose(SocketFd fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    closesocket(static_cast<SOCKET>(fd));
#else
    ::close(static_cast<int>(fd));
#endif
}

bool netSendAll(SocketFd fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        const int chunk = static_cast<int>(std::min<size_t>(len - sent, 1u << 20));
        const int n = ::send(static_cast<SOCKET>(fd), data + sent, chunk, 0);
#else
#  ifdef MSG_NOSIGNAL
        constexpr int flags = MSG_NOSIGNAL;
#  else
        constexpr int flags = 0;
#  endif
        const ssize_t n = ::send(static_cast<int>(fd), data + sent, len - sent, flags);
#endif
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

int netRecv(SocketFd fd, char *buf, size_t len) {
#ifdef _WIN32
    const int chunk = static_cast<int>(std::min<size_t>(len, 1u << 20));
    return ::recv(static_cast<SOCKET>(fd), buf, chunk, 0);
#else
    const ssize_t n = ::recv(static_cast<int>(fd), buf, len, 0);
    return static_cast<int>(n);
#endif
}

bool netSetRecvTimeout(SocketFd fd, int timeout_ms) {
#ifdef _WIN32
    DWORD tv = static_cast<DWORD>(std::max(0, timeout_ms));
    return ::setsockopt(static_cast<SOCKET>(fd), SOL_SOCKET, SO_RCVTIMEO,
                        reinterpret_cast<const char *>(&tv), sizeof(tv)) == 0;
#else
    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    return ::setsockopt(static_cast<int>(fd), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
#endif
}

SocketFd netBindAndListen(const std::string &host, int port, int backlog, int *out_errno) {
    netInit();
#ifdef _WIN32
    SOCKET srv = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) {
        if (out_errno) *out_errno = WSAGetLastError();
        return kInvalidSocket;
    }
    BOOL yes = TRUE;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&yes), sizeof(yes));
#else
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        if (out_errno) *out_errno = errno;
        return kInvalidSocket;
    }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
        ::listen(srv, backlog) != 0) {
#ifdef _WIN32
        if (out_errno) *out_errno = WSAGetLastError();
        ::closesocket(srv);
#else
        if (out_errno) *out_errno = errno;
        ::close(srv);
#endif
        return kInvalidSocket;
    }
    return static_cast<SocketFd>(srv);
}

SocketFd netAccept(SocketFd listen_fd) {
    if (listen_fd == kInvalidSocket) return kInvalidSocket;
#ifdef _WIN32
    SOCKET cli = ::accept(static_cast<SOCKET>(listen_fd), nullptr, nullptr);
    return (cli == INVALID_SOCKET) ? kInvalidSocket : static_cast<SocketFd>(cli);
#else
    const int cli = ::accept(static_cast<int>(listen_fd), nullptr, nullptr);
    return (cli < 0) ? kInvalidSocket : static_cast<SocketFd>(cli);
#endif
}

int netPollReadable(SocketFd fd, int timeout_ms) {
    if (fd == kInvalidSocket) return -1;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = static_cast<SOCKET>(fd);
    pfd.events = POLLRDNORM;
    const int rc = WSAPoll(&pfd, 1, timeout_ms);
    if (rc <= 0) return rc;
    return (pfd.revents & (POLLRDNORM | POLLHUP | POLLERR)) ? 1 : 0;
#else
    struct pollfd pfd{};
    pfd.fd = static_cast<int>(fd);
    pfd.events = POLLIN;
    const int rc = ::poll(&pfd, 1, timeout_ms);
    if (rc <= 0) return rc;
    return (pfd.revents & (POLLIN | POLLHUP | POLLERR)) ? 1 : 0;
#endif
}

SocketFd netConnect(const std::string &host, int port, int timeout_ms) {
    netInit();
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
#ifdef _WIN32
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return kInvalidSocket;
    if (timeout_ms > 0) {
        DWORD tv = static_cast<DWORD>(timeout_ms);
        ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
        ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
    }
    if (::connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::closesocket(s);
        return kInvalidSocket;
    }
    return static_cast<SocketFd>(s);
#else
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return kInvalidSocket;
    if (timeout_ms > 0) {
        struct timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
    if (::connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(s);
        return kInvalidSocket;
    }
    return static_cast<SocketFd>(s);
#endif
}

int netPickFreeLoopbackPort() {
    netInit();
#ifdef _WIN32
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
#else
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    int port = 0;
    if (::bind(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
        socklen_t len = sizeof(addr);
        if (::getsockname(s, reinterpret_cast<sockaddr *>(&addr), &len) == 0) {
            port = ntohs(addr.sin_port);
        }
    }
    netClose(static_cast<SocketFd>(s));
    return port;
}

// ============================================================================
// Environment & Paths
// ============================================================================

std::string homeDirectory() {
#ifdef _WIN32
    if (const char *p = std::getenv("USERPROFILE")) return std::string(p);
    return ".";
#else
    if (const char *p = std::getenv("HOME")) return std::string(p);
    return ".";
#endif
}

std::string defaultConfigRoot() {
#ifdef _WIN32
    if (const char *p = std::getenv("APPDATA")) return std::string(p) + "\\shadowbar";
    return homeDirectory() + "\\shadowbar";
#else
    if (const char *xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) {
        return std::string(xdg) + "/shadowbar";
    }
    return homeDirectory() + "/.config/shadowbar";
#endif
}

std::string defaultCacheRoot() {
#ifdef _WIN32
    if (const char *p = std::getenv("LOCALAPPDATA")) return std::string(p) + "\\shadowbar\\cache";
    return homeDirectory() + "\\shadowbar\\cache";
#else
    if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        return std::string(xdg) + "/shadowbar";
    }
    return homeDirectory() + "/.cache/shadowbar";
#endif
}

bool fileReadable(const std::string &path) {
    if (path.empty()) return false;
#ifdef _WIN32
    std::error_code ec;
    return std::filesystem::is_regular_file(std::filesystem::u8path(path), ec);
#else
    return ::access(path.c_str(), R_OK) == 0;
#endif
}

// ============================================================================
// CPU & System Metrics
// ============================================================================

long onlineCpuCount() {
#ifdef _WIN32
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? static_cast<long>(si.dwNumberOfProcessors) : 1;
#else
    const long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? n : 1;
#endif
}

size_t queryPerfCoreCount() {
    const long total = onlineCpuCount();
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
    // On ARM big.LITTLE / DynamIQ SoCs, prefer mid+big performance cores over
    // efficiency cores so worker barriers do not stall on slow LITTLE cores.
    std::vector<long> freqs;
    freqs.reserve(static_cast<size_t>(total));
    long max_freq = 0;
    for (long cpu = 0; cpu < total; ++cpu) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                        "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(p);
        long khz = 0;
        if (f >> khz && khz > 0) {
            freqs.push_back(khz);
            max_freq = std::max(max_freq, khz);
        }
    }
    if (!freqs.empty() && max_freq > 0) {
        size_t perf = 0;
        // Count cores whose max frequency is >= 70% of the fastest core.
        const long threshold = (max_freq * 7) / 10;
        for (long khz : freqs) {
            if (khz >= threshold) ++perf;
        }
        if (perf > 0) return perf;
    }
#endif
    return static_cast<size_t>(std::max<long>(1, total));
}

SystemMetrics querySystemMetrics() {
    SystemMetrics m;
    m.cpu_count = onlineCpuCount();
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        m.rss_mb = static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        m.mem_total_mb = static_cast<double>(ms.ullTotalPhys) / (1024.0 * 1024.0);
        m.mem_available_mb = static_cast<double>(ms.ullAvailPhys) / (1024.0 * 1024.0);
    }
    m.host_uptime_sec = static_cast<double>(GetTickCount64()) / 1000.0;
#else
    {
        std::ifstream st("/proc/self/status");
        std::string line;
        while (std::getline(st, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                m.rss_mb = std::atof(line.c_str() + 6) / 1024.0;
                break;
            }
        }
    }
    {
        std::ifstream f("/proc/loadavg");
        if (f) f >> m.loadavg_1m >> m.loadavg_5m >> m.loadavg_15m;
    }
    {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("MemTotal:", 0) == 0 || line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream is(line);
                std::string k, u;
                double v = 0.0;
                is >> k >> v >> u;
                if (k == "MemTotal:") m.mem_total_mb = v / 1024.0;
                else m.mem_available_mb = v / 1024.0;
            }
        }
    }
    {
        std::ifstream f("/proc/uptime");
        if (f) f >> m.host_uptime_sec;
    }
    for (int z = 0; z < 12; ++z) {
        std::ifstream ft("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp");
        long milli_c = 0;
        if (ft >> milli_c && milli_c > 0 && milli_c < 150000) {
            const double c = static_cast<double>(milli_c) / 1000.0;
            if (c > m.thermal_celsius) m.thermal_celsius = c;
        }
    }
#endif
    return m;
}

} // namespace shadowbar::hy_engine::pal
