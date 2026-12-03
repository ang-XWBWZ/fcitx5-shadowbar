#pragma once

#include <string>

namespace shadowbar::hy_engine {

/// Detected host CPU SIMD capabilities relevant to specialized low-bit operators.
struct CpuCapabilities {
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512vnni = false;
    bool avx512vbmi = false;
    bool gfni = false;
    bool neon = false;
    bool arm_dotprod = false;
    bool arm_i8mm = false;
    bool arm_sve = false;
};

/// Explicit override of the CPU kernel path (auto = runtime detect).
enum class IsaLevel { Auto, Vnni, Bw, ArmI8mm, ArmDotProd, ArmNeon, Scalar };

void setIsaLevel(IsaLevel level);
IsaLevel isaLevel();

CpuCapabilities detectCpuCapabilities();

/// Formats detected capabilities as a concise single-line summary string.
std::string formatCpuCapabilities(const CpuCapabilities &caps);

} // namespace shadowbar::hy_engine
