#include "hy_engine/cpu_caps.hpp"

#include <atomic>
#include <cstdint>
#include <sstream>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(__x86_64__))
#  include <intrin.h>
#endif

#if (defined(__linux__) || defined(__ANDROID__)) && defined(__aarch64__)
#  include <sys/auxv.h>
#  if __has_include(<asm/hwcap.h>)
#    include <asm/hwcap.h>
#  endif
#  ifndef HWCAP_ASIMDDP
#    define HWCAP_ASIMDDP (1UL << 20)
#  endif
#  ifndef HWCAP_SVE
#    define HWCAP_SVE (1UL << 22)
#  endif
#  ifndef HWCAP2_I8MM
#    define HWCAP2_I8MM (1UL << 13)
#  endif
#endif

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
#elif defined(_MSC_VER) && defined(_M_X64)
    int info[4]{};
    __cpuidex(info, 0, 0);
    const int max_leaf = info[0];
    bool osxsave = false;
    uint64_t xcr0 = 0;
    if (max_leaf >= 1) {
        __cpuidex(info, 1, 0);
        caps.fma = (info[2] & (1 << 12)) != 0;
        osxsave = (info[2] & (1 << 27)) != 0;
        if (osxsave) xcr0 = _xgetbv(0);
    }
    const bool avx_os = osxsave && ((xcr0 & 0x6) == 0x6);
    const bool avx512_os = avx_os && ((xcr0 & 0xE0) == 0xE0);
    if (max_leaf >= 7) {
        __cpuidex(info, 7, 0);
        caps.avx2 = avx_os && ((info[1] & (1 << 5)) != 0);
        caps.avx512f = avx512_os && ((info[1] & (1 << 16)) != 0);
        caps.avx512bw = avx512_os && ((info[1] & (1 << 30)) != 0);
        caps.avx512vl = avx512_os && ((info[1] & (1 << 31)) != 0);
        caps.avx512vbmi = avx512_os && ((info[2] & (1 << 1)) != 0);
        caps.gfni = avx_os && ((info[2] & (1 << 8)) != 0);
        caps.avx512vnni = avx512_os && ((info[2] & (1 << 11)) != 0);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    caps.neon = true; // Mandatory on AArch64
#  if defined(__linux__) || defined(__ANDROID__)
    const unsigned long hwcap = getauxval(AT_HWCAP);
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
    caps.arm_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
    caps.arm_sve = (hwcap & HWCAP_SVE) != 0;
    caps.arm_i8mm = (hwcap2 & HWCAP2_I8MM) != 0;
#  endif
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
        << " gfni=" << (caps.gfni ? 1 : 0)
        << " neon=" << (caps.neon ? 1 : 0)
        << " dotprod=" << (caps.arm_dotprod ? 1 : 0)
        << " i8mm=" << (caps.arm_i8mm ? 1 : 0)
        << " sve=" << (caps.arm_sve ? 1 : 0);
    return oss.str();
}

} // namespace shadowbar::hy_engine
