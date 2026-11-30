#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace shadowbar::hy_engine {

/// Hardware capabilities and live telemetry queried from Linux `/dev/accel/accel*`.
struct XdnaDeviceInfo {
    std::string device_path;
    uint32_t aie_major = 0;
    uint32_t aie_minor = 0;
    uint16_t cols = 0;
    uint16_t rows = 0;
    uint32_t col_size_bytes = 0;
    uint16_t core_rows = 0;
    uint16_t core_row_start = 0;
    uint16_t mem_rows = 0;
    uint16_t mem_row_start = 0;
    uint16_t shim_rows = 0;
    uint16_t shim_row_start = 0;
    uint32_t fw_major = 0;
    uint32_t fw_minor = 0;
    uint32_t fw_patch = 0;
    uint32_t fw_build = 0;
    std::string mp_npu_clock_name;
    uint32_t mp_npu_clock_mhz = 0;
    std::string h_clock_name;
    uint32_t h_clock_mhz = 0;
    uint64_t npu_clk_max_mhz = 0;
    uint64_t npu_tops_max = 0;
    uint64_t npu_task_max = 0;
    uint64_t npu_tops_curr = 0;
    uint64_t npu_task_curr = 0;
    uint8_t power_mode = 0;
};

/// Buffer allocation kinds mapped to `enum amdxdna_bo_type`.
enum class XdnaBufferKind : uint32_t {
    Share = 1,
    DevHeap = 2,
    Dev = 3,
    Cmd = 4,
};

/// Power/DPM performance modes mapped to `enum amdxdna_power_mode_type`.
enum class XdnaPowerMode : uint8_t {
    Default = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Turbo = 4,
};

/// Single CU descriptor passed to `DRM_AMDXDNA_HWCTX_CONFIG_CU`.
struct XdnaCuDescriptor {
    uint32_t cu_bo_handle = 0;
    uint8_t cu_func = 0;
};

/// Linux `amdxdna` ERT opcodes / states matching `drivers/accel/amdxdna/amdxdna_ctx.h`.
inline constexpr uint32_t kErtCmdOpcodeStartCu = 0u;
inline constexpr uint32_t kErtCmdOpcodeStartDpu = 18u;
inline constexpr uint32_t kErtCmdOpcodeChain = 19u;
inline constexpr uint32_t kErtCmdOpcodeStartNpu = 20u;

inline constexpr uint32_t kErtCmdStateNew = 1u;
inline constexpr uint32_t kErtCmdStateCompleted = 4u;

/// Encodes `struct amdxdna_cmd::header` (bits: state[3:0], extra_cu[11:10], count[22:12], opcode[27:23]).
uint32_t encodeAmdxdnaCmdHeader(uint32_t opcode,
                                uint32_t state,
                                uint32_t payload_words,
                                uint32_t extra_cu_masks = 0);

/// Encodes a portable `ERT_START_NPU` execution packet as 32-bit words suitable for `AMDXDNA_BO_CMD`.
std::vector<uint32_t> buildErtStartNpuPacket(
    const std::vector<uint32_t> &cu_masks,
    uint64_t instr_xdna_addr,
    uint32_t instr_size_bytes,
    const std::vector<uint32_t> &prop_args);

/// Encodes an `ERT_START_CU` (`EXEC_NPU_TYPE_NON_ELF`, opcode=3) transaction packet
/// verified against Linux `amdxdna` NPU4 (`17f0`) firmware (`insts_dev` BO + `SHARE` arg host VAs).
std::vector<uint32_t> buildErtStartCuTxnPacket(
    uint32_t cu_mask,
    uint64_t instr_xdna_addr,
    uint32_t instr_size_bytes,
    const std::vector<uint64_t> &arg_host_addrs);

class XdnaDevice;
class XdnaHwCtx;

/// Move-only RAII wrapper around an `amdxdna` GEM Buffer Object (`BO`).
class XdnaBuffer {
public:
    XdnaBuffer() = default;
    ~XdnaBuffer();

    XdnaBuffer(const XdnaBuffer &) = delete;
    XdnaBuffer &operator=(const XdnaBuffer &) = delete;
    XdnaBuffer(XdnaBuffer &&other) noexcept;
    XdnaBuffer &operator=(XdnaBuffer &&other) noexcept;

    bool valid() const { return fd_ >= 0 && handle_ != 0; }
    uint32_t handle() const { return handle_; }
    XdnaBufferKind kind() const { return kind_; }
    uint64_t size() const { return size_; }
    uint64_t xdnaAddr() const { return xdna_addr_; }
    uint64_t mapOffset() const { return map_offset_; }
    void *hostPtr() const { return host_ptr_; }

    bool syncToDevice(uint64_t offset = 0, uint64_t bytes = 0, std::string *err = nullptr);
    bool syncFromDevice(uint64_t offset = 0, uint64_t bytes = 0, std::string *err = nullptr);
    void reset();

private:
    friend class XdnaDevice;

    int fd_ = -1; // Non-owning; managed by XdnaDevice
    uint32_t handle_ = 0;
    XdnaBufferKind kind_ = XdnaBufferKind::Share;
    uint64_t size_ = 0;
    uint64_t xdna_addr_ = ~0ULL;
    uint64_t map_offset_ = 0;
    void *host_ptr_ = nullptr;
    void *va_window_ = nullptr;
    uint64_t va_window_size_ = 0;
};

/// Move-only RAII wrapper around an `amdxdna` hardware execution context (`hwctx`).
class XdnaHwCtx {
public:
    XdnaHwCtx() = default;
    ~XdnaHwCtx();

    XdnaHwCtx(const XdnaHwCtx &) = delete;
    XdnaHwCtx &operator=(const XdnaHwCtx &) = delete;
    XdnaHwCtx(XdnaHwCtx &&other) noexcept;
    XdnaHwCtx &operator=(XdnaHwCtx &&other) noexcept;

    bool valid() const { return fd_ >= 0 && handle_ != 0; }
    uint32_t handle() const { return handle_; }
    uint32_t syncobjHandle() const { return syncobj_handle_; }
    uint32_t umqDoorbell() const { return umq_doorbell_; }

    /// Binds one or more Compute Unit PDI BOs via `DRM_IOCTL_AMDXDNA_CONFIG_HWCTX`.
    bool configCus(const std::vector<XdnaCuDescriptor> &cus, std::string *err = nullptr);

    /// Submits an `AMDXDNA_BO_CMD` buffer via `DRM_IOCTL_AMDXDNA_EXEC_CMD` and optionally waits via `WAIT_CMD`.
    bool execCmd(uint32_t cmd_bo_handle,
                 const std::vector<uint32_t> &arg_bo_handles,
                 bool wait_completion = true,
                 uint32_t timeout_ms = 5000,
                 uint64_t *seq_out = nullptr,
                 std::string *err = nullptr);

    void reset();

private:
    friend class XdnaDevice;

    int fd_ = -1; // Non-owning; managed by XdnaDevice
    uint32_t handle_ = 0;
    uint32_t syncobj_handle_ = 0;
    uint32_t umq_doorbell_ = ~0u;
};

/// Direct Linux `/dev/accel/accel*` (`amdxdna`) userspace driver without XRT dependencies.
class XdnaDevice {
public:
    XdnaDevice() = default;
    ~XdnaDevice();

    XdnaDevice(const XdnaDevice &) = delete;
    XdnaDevice &operator=(const XdnaDevice &) = delete;
    XdnaDevice(XdnaDevice &&other) noexcept;
    XdnaDevice &operator=(XdnaDevice &&other) noexcept;

    /// Returns true if compiled with `<drm/amdxdna_accel.h>` UAPI support.
    static bool isKernelUapiAvailable();

    /// Opens an `amdxdna` accelerator node (defaults to `/dev/accel/accel0`).
    static std::optional<XdnaDevice> open(const std::string &path = "/dev/accel/accel0",
                                          std::string *err = nullptr);

    bool valid() const { return fd_ >= 0; }
    const std::string &path() const { return path_; }

    bool queryInfo(XdnaDeviceInfo &out, std::string *err = nullptr) const;
    bool setPowerMode(XdnaPowerMode mode, std::string *err = nullptr) const;
    bool queryPowerWatts(double &watts_out, std::string *err = nullptr) const;

    /// Allocates and optionally maps a GEM BO; for `DevHeap`, reserves a 64 MiB-aligned VA window.
    std::optional<XdnaBuffer> createBuffer(XdnaBufferKind kind,
                                           uint64_t size_bytes,
                                           bool map_host = true,
                                           std::string *err = nullptr) const;

    /// Creates a hardware context (caller must keep an initialized `DevHeap` alive on this `XdnaDevice` first).
    std::optional<XdnaHwCtx> createHwCtx(uint32_t num_tiles = 8,
                                         uint32_t max_opc = 0x800,
                                         uint32_t mem_size = 0,
                                         uint32_t priority = 0x200,
                                         std::string *err = nullptr) const;

    void close();

private:
    int fd_ = -1;
    std::string path_;
};

/// Human-readable one-line summary of queried XDNA2 capabilities.
std::string formatXdnaDeviceInfo(const XdnaDeviceInfo &info);

} // namespace shadowbar::hy_engine
