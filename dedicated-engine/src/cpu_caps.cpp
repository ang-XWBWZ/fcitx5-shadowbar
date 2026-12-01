#include "hy_engine/cpu_caps.hpp"

#include <atomic>
#include <sstream>

namespace shadowbar::hy_engine {

namespace { std::atomic<IsaLevel> g_isa{IsaLevel::Auto}; }

void setIsaLevel(IsaLevel level) { g_isa.store(level, std::memory_order_relaxed); }
IsaLevel isaLevel() { return g_isa.load(std::memory_order_relaxed); }

CpuCapabilities detectCpuCapabilities() {
    CpuCapabilities caps;
#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64))
    __builtin_cpu_init();
    caps.avx2 = __builtin_cpu_supports("avx2");
    caps.fma = __builtin_cpu_supports("fma");
    caps.avx512f = __builtin_cpu_supports("avx512f");
    caps.avx512bw = __builtin_cpu_supports("avx512bw");
    caps.avx512vl = __builtin_cpu_supports("avx512vl");
    caps.avx512vnni = __builtin_cpu_supports("avx512vnni");
    caps.avx512vbmi = __builtin_cpu_supports("avx512vbmi");
    caps.gfni = __builtin_cpu_supports("gfni");
#endif
    return caps;
}

std::string formatCpuCapabilities(const CpuCapabilities &caps) {
    std::ostringstream oss;
    oss << "avx2=" << (caps.avx2 ? 1 : 0)
        << " fma=" << (caps.fma ? 1 : 0)
        << " avx512f=" << (caps.avx512f ? 1 : 0)
        << " avx512bw=" << (caps.avx512bw ? 1 : 0)
        << " avx512vl=" << (caps.avx512vl ? 1 : 0)
        << " avx512vnni=" << (caps.avx512vnni ? 1 : 0)
        << " avx512vbmi=" << (caps.avx512vbmi ? 1 : 0)
        << " gfni=" << (caps.gfni ? 1 : 0);
    return oss.str();
}

} // namespace shadowbar::hy_engine
