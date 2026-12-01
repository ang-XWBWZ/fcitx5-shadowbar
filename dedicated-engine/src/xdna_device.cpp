#include "hy_engine/xdna_device.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <sstream>

#if defined(__linux__) && __has_include(<drm/amdxdna_accel.h>)
#define SHADOWBAR_HAS_AMDXDNA_UAPI 1
#include <ctime>
#include <drm/amdxdna_accel.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#else
#define SHADOWBAR_HAS_AMDXDNA_UAPI 0
#endif

namespace shadowbar::hy_engine {

namespace {

constexpr uint64_t kDevHeapAlignBytes = 64ULL * 1024ULL * 1024ULL;

#if SHADOWBAR_HAS_AMDXDNA_UAPI
std::string errnoMsg(const std::string &op, int err_num) {
    return op + " failed (errno=" + std::to_string(err_num) +
           ": " + std::strerror(err_num) + ")";
}
#endif

} // namespace

uint32_t encodeAmdxdnaCmdHeader(uint32_t opcode,
                                uint32_t state,
                                uint32_t payload_words,
                                uint32_t extra_cu_masks) {
    return (state & 0xFu) |
           ((extra_cu_masks & 0x3u) << 10) |
           ((payload_words & 0x7FFu) << 12) |
           ((opcode & 0x1Fu) << 23);
}

std::vector<uint32_t> buildErtStartNpuPacket(
    const std::vector<uint32_t> &cu_masks,
    uint64_t instr_xdna_addr,
    uint32_t instr_size_bytes,
    const std::vector<uint32_t> &prop_args) {
    const std::vector<uint32_t> masks =
        cu_masks.empty() ? std::vector<uint32_t>{1u} : cu_masks;
    const uint32_t extra_cu_masks =
        static_cast<uint32_t>(std::min<size_t>(masks.size() - 1, 3u));
    const uint32_t mask_words = 1u + extra_cu_masks;
    const uint32_t start_npu_fixed_words = 4u; // u64 buffer + u32 size + u32 prop_count
    const uint32_t total_data_words =
        mask_words + start_npu_fixed_words + static_cast<uint32_t>(prop_args.size());

    std::vector<uint32_t> words;
    words.reserve(1u + total_data_words);
    words.push_back(encodeAmdxdnaCmdHeader(
        kErtCmdOpcodeStartNpu, kErtCmdStateNew, total_data_words, extra_cu_masks));
    for (uint32_t i = 0; i < mask_words; ++i) {
        words.push_back(masks[i]);
    }
    words.push_back(static_cast<uint32_t>(instr_xdna_addr & 0xFFFFFFFFULL));
    words.push_back(static_cast<uint32_t>((instr_xdna_addr >> 32) & 0xFFFFFFFFULL));
    words.push_back(instr_size_bytes);
    words.push_back(static_cast<uint32_t>(prop_args.size()));
    words.insert(words.end(), prop_args.begin(), prop_args.end());
    return words;
}

std::vector<uint32_t> buildErtStartCuTxnPacket(
    uint32_t cu_mask,
    uint64_t instr_xdna_addr,
    uint32_t instr_size_bytes,
    const std::vector<uint64_t> &arg_host_addrs) {
    // Payload: [cu_mask, opcode=3(u64), inst_addr(u64), inst_words(u32), arg0(u64), arg1(u64), ...]
    const uint32_t payload_words =
        1u + 2u + 2u + 1u + static_cast<uint32_t>(arg_host_addrs.size() * 2u);
    std::vector<uint32_t> words;
    words.reserve(1u + payload_words);
    words.push_back(encodeAmdxdnaCmdHeader(
        kErtCmdOpcodeStartCu, kErtCmdStateNew, payload_words, 0u));
    words.push_back(cu_mask);
    words.push_back(3u); // AIE2_EXEC_BUFFER_KERNEL_OP_TXN
    words.push_back(0u);
    words.push_back(static_cast<uint32_t>(instr_xdna_addr & 0xFFFFFFFFULL));
    words.push_back(static_cast<uint32_t>((instr_xdna_addr >> 32) & 0xFFFFFFFFULL));
    words.push_back(instr_size_bytes / 4u);
    for (uint64_t addr : arg_host_addrs) {
        words.push_back(static_cast<uint32_t>(addr & 0xFFFFFFFFULL));
        words.push_back(static_cast<uint32_t>((addr >> 32) & 0xFFFFFFFFULL));
    }
    return words;
}

#if SHADOWBAR_HAS_AMDXDNA_UAPI

namespace {

int xdnaGetInfo(int fd, uint32_t param, void *buf, uint32_t sz) {
    amdxdna_drm_get_info arg{};
    arg.param = param;
    arg.buffer_size = sz;
    arg.buffer = reinterpret_cast<uintptr_t>(buf);
    return ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &arg);
}

std::string safeFixedName(const uint8_t *raw, size_t max_len) {
    size_t len = 0;
    while (len < max_len && raw[len] != '\0') {
        ++len;
    }
    return std::string(reinterpret_cast<const char *>(raw), len);
}

} // namespace

XdnaBuffer::~XdnaBuffer() {
    reset();
}

XdnaBuffer::XdnaBuffer(XdnaBuffer &&other) noexcept
    : fd_(other.fd_),
      handle_(other.handle_),
      kind_(other.kind_),
      size_(other.size_),
      xdna_addr_(other.xdna_addr_),
      map_offset_(other.map_offset_),
      host_ptr_(other.host_ptr_),
      va_window_(other.va_window_),
      va_window_size_(other.va_window_size_) {
    other.fd_ = -1;
    other.handle_ = 0;
    other.size_ = 0;
    other.xdna_addr_ = ~0ULL;
    other.map_offset_ = 0;
    other.host_ptr_ = nullptr;
    other.va_window_ = nullptr;
    other.va_window_size_ = 0;
}

XdnaBuffer &XdnaBuffer::operator=(XdnaBuffer &&other) noexcept {
    if (this != &other) {
        reset();
        fd_ = other.fd_;
        handle_ = other.handle_;
        kind_ = other.kind_;
        size_ = other.size_;
        xdna_addr_ = other.xdna_addr_;
        map_offset_ = other.map_offset_;
        host_ptr_ = other.host_ptr_;
        va_window_ = other.va_window_;
        va_window_size_ = other.va_window_size_;
        other.fd_ = -1;
        other.handle_ = 0;
        other.size_ = 0;
        other.xdna_addr_ = ~0ULL;
        other.map_offset_ = 0;
        other.host_ptr_ = nullptr;
        other.va_window_ = nullptr;
        other.va_window_size_ = 0;
    }
    return *this;
}

void XdnaBuffer::reset() {
    if (va_window_ != nullptr && va_window_ != MAP_FAILED) {
        munmap(va_window_, va_window_size_);
    } else if (host_ptr_ != nullptr && host_ptr_ != MAP_FAILED) {
        munmap(host_ptr_, size_);
    }
    if (fd_ >= 0 && handle_ != 0) {
        drm_gem_close c{};
        c.handle = handle_;
        ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &c);
    }
    fd_ = -1;
    handle_ = 0;
    size_ = 0;
    xdna_addr_ = ~0ULL;
    map_offset_ = 0;
    host_ptr_ = nullptr;
    va_window_ = nullptr;
    va_window_size_ = 0;
}

bool XdnaBuffer::syncToDevice(uint64_t offset, uint64_t bytes, std::string *err) {
    if (!valid()) {
        if (err) *err = "invalid XdnaBuffer";
        return false;
    }
    amdxdna_drm_sync_bo sync{};
    sync.handle = handle_;
    sync.direction = SYNC_DIRECT_TO_DEVICE;
    sync.offset = offset;
    sync.size = (bytes == 0) ? (size_ - std::min(offset, size_)) : bytes;
    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_SYNC_BO, &sync) != 0) {
        if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_SYNC_BO(to_device)", errno);
        return false;
    }
    return true;
}

bool XdnaBuffer::syncFromDevice(uint64_t offset, uint64_t bytes, std::string *err) {
    if (!valid()) {
        if (err) *err = "invalid XdnaBuffer";
        return false;
    }
    amdxdna_drm_sync_bo sync{};
    sync.handle = handle_;
    sync.direction = SYNC_DIRECT_FROM_DEVICE;
    sync.offset = offset;
    sync.size = (bytes == 0) ? (size_ - std::min(offset, size_)) : bytes;
    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_SYNC_BO, &sync) != 0) {
        if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_SYNC_BO(from_device)", errno);
        return false;
    }
    return true;
}

XdnaHwCtx::~XdnaHwCtx() {
    reset();
}

XdnaHwCtx::XdnaHwCtx(XdnaHwCtx &&other) noexcept
    : fd_(other.fd_),
      handle_(other.handle_),
      syncobj_handle_(other.syncobj_handle_),
      umq_doorbell_(other.umq_doorbell_) {
    other.fd_ = -1;
    other.handle_ = 0;
    other.syncobj_handle_ = 0;
    other.umq_doorbell_ = ~0u;
}

XdnaHwCtx &XdnaHwCtx::operator=(XdnaHwCtx &&other) noexcept {
    if (this != &other) {
        reset();
        fd_ = other.fd_;
        handle_ = other.handle_;
        syncobj_handle_ = other.syncobj_handle_;
        umq_doorbell_ = other.umq_doorbell_;
        other.fd_ = -1;
        other.handle_ = 0;
        other.syncobj_handle_ = 0;
        other.umq_doorbell_ = ~0u;
    }
    return *this;
}

void XdnaHwCtx::reset() {
    if (fd_ >= 0 && handle_ != 0) {
        amdxdna_drm_destroy_hwctx d{};
        d.handle = handle_;
        ioctl(fd_, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &d);
    }
    fd_ = -1;
    handle_ = 0;
    syncobj_handle_ = 0;
    umq_doorbell_ = ~0u;
}

bool XdnaHwCtx::configCus(const std::vector<XdnaCuDescriptor> &cus, std::string *err) {
    if (!valid() || cus.empty()) {
        if (err) *err = "invalid hwctx or empty CU list";
        return false;
    }
    const size_t bytes =
        sizeof(amdxdna_hwctx_param_config_cu) + cus.size() * sizeof(amdxdna_cu_config);
    std::vector<uint8_t> buf(bytes, 0);
    auto *cfg = reinterpret_cast<amdxdna_hwctx_param_config_cu *>(buf.data());
    cfg->num_cus = static_cast<uint16_t>(cus.size());
    for (size_t i = 0; i < cus.size(); ++i) {
        cfg->cu_configs[i].cu_bo = cus[i].cu_bo_handle;
        cfg->cu_configs[i].cu_func = cus[i].cu_func;
    }

    amdxdna_drm_config_hwctx io{};
    io.handle = handle_;
    io.param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU;
    io.param_val = reinterpret_cast<uintptr_t>(buf.data());
    io.param_val_size = static_cast<uint32_t>(bytes);
    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &io) != 0) {
        if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_CONFIG_HWCTX", errno);
        return false;
    }
    return true;
}

bool XdnaHwCtx::execCmd(uint32_t cmd_bo_handle,
                        const std::vector<uint32_t> &arg_bo_handles,
                        bool wait_completion,
                        uint32_t timeout_ms,
                        uint64_t *seq_out,
                        std::string *err) {
    if (!valid() || cmd_bo_handle == 0) {
        if (err) *err = "invalid hwctx or cmd_bo_handle";
        return false;
    }
    amdxdna_drm_exec_cmd cmd{};
    cmd.hwctx = handle_;
    cmd.type = AMDXDNA_CMD_SUBMIT_EXEC_BUF;
    cmd.cmd_handles = cmd_bo_handle;
    cmd.cmd_count = 1;
    cmd.args = arg_bo_handles.empty()
                   ? 0
                   : reinterpret_cast<uintptr_t>(arg_bo_handles.data());
    cmd.arg_count = static_cast<uint32_t>(arg_bo_handles.size());

    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_EXEC_CMD, &cmd) != 0) {
        if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_EXEC_CMD", errno);
        return false;
    }
    if (seq_out) {
        *seq_out = cmd.seq;
    }
    if (wait_completion) {
        if (syncobj_handle_ != 0) {
            timespec ts{};
            clock_gettime(CLOCK_MONOTONIC, &ts);
            const int64_t now_ns =
                static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
            const int64_t timeout_ns =
                now_ns + static_cast<int64_t>(timeout_ms) * 1000000LL;
            uint32_t handles[1] = {syncobj_handle_};
            drm_syncobj_wait wait_arg{};
            wait_arg.handles = reinterpret_cast<uintptr_t>(handles);
            wait_arg.timeout_nsec = timeout_ns;
            wait_arg.count_handles = 1;
            wait_arg.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
            if (ioctl(fd_, DRM_IOCTL_SYNCOBJ_WAIT, &wait_arg) != 0) {
                if (err) *err = errnoMsg("DRM_IOCTL_SYNCOBJ_WAIT", errno);
                return false;
            }
        } else {
            amdxdna_drm_wait_cmd w{};
            w.hwctx = handle_;
            w.timeout = timeout_ms;
            w.seq = cmd.seq;
            if (ioctl(fd_, DRM_IOCTL_AMDXDNA_WAIT_CMD, &w) != 0) {
                if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_WAIT_CMD", errno);
                return false;
            }
        }
    }
    return true;
}

XdnaDevice::~XdnaDevice() {
    close();
}

XdnaDevice::XdnaDevice(XdnaDevice &&other) noexcept
    : fd_(other.fd_), path_(std::move(other.path_)) {
    other.fd_ = -1;
}

XdnaDevice &XdnaDevice::operator=(XdnaDevice &&other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        path_ = std::move(other.path_);
        other.fd_ = -1;
    }
    return *this;
}

bool XdnaDevice::isKernelUapiAvailable() {
    return true;
}

std::optional<XdnaDevice> XdnaDevice::open(const std::string &path, std::string *err) {
    int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        if (err) *err = errnoMsg("open(" + path + ")", errno);
        return std::nullopt;
    }
    XdnaDevice dev;
    dev.fd_ = fd;
    dev.path_ = path;
    return dev;
}

void XdnaDevice::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    path_.clear();
}

bool XdnaDevice::queryInfo(XdnaDeviceInfo &out, std::string *err) const {
    if (!valid()) {
        if (err) *err = "device is not open";
        return false;
    }
    out = XdnaDeviceInfo{};
    out.device_path = path_;

    amdxdna_drm_query_aie_version ver{};
    if (xdnaGetInfo(fd_, DRM_AMDXDNA_QUERY_AIE_VERSION, &ver, sizeof(ver)) != 0) {
        if (err) *err = errnoMsg("QUERY_AIE_VERSION", errno);
        return false;
    }
    out.aie_major = ver.major;
    out.aie_minor = ver.minor;

    amdxdna_drm_query_aie_metadata meta{};
    if (xdnaGetInfo(fd_, DRM_AMDXDNA_QUERY_AIE_METADATA, &meta, sizeof(meta)) == 0) {
        out.cols = meta.cols;
        out.rows = meta.rows;
        out.col_size_bytes = meta.col_size;
        out.core_rows = meta.core.row_count;
        out.core_row_start = meta.core.row_start;
        out.mem_rows = meta.mem.row_count;
        out.mem_row_start = meta.mem.row_start;
        out.shim_rows = meta.shim.row_count;
        out.shim_row_start = meta.shim.row_start;
    }

    amdxdna_drm_query_firmware_version fw{};
    if (xdnaGetInfo(fd_, DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, &fw, sizeof(fw)) == 0) {
        out.fw_major = fw.major;
        out.fw_minor = fw.minor;
        out.fw_patch = fw.patch;
        out.fw_build = fw.build;
    }

    amdxdna_drm_query_clock_metadata clk{};
    if (xdnaGetInfo(fd_, DRM_AMDXDNA_QUERY_CLOCK_METADATA, &clk, sizeof(clk)) == 0) {
        out.mp_npu_clock_name = safeFixedName(clk.mp_npu_clock.name, sizeof(clk.mp_npu_clock.name));
        out.mp_npu_clock_mhz = clk.mp_npu_clock.freq_mhz;
        out.h_clock_name = safeFixedName(clk.h_clock.name, sizeof(clk.h_clock.name));
        out.h_clock_mhz = clk.h_clock.freq_mhz;
    }

    amdxdna_drm_get_resource_info res{};
    if (xdnaGetInfo(fd_, DRM_AMDXDNA_QUERY_RESOURCE_INFO, &res, sizeof(res)) == 0) {
        out.npu_clk_max_mhz = res.npu_clk_max;
        out.npu_tops_max = res.npu_tops_max;
        out.npu_task_max = res.npu_task_max;
        out.npu_tops_curr = res.npu_tops_curr;
        out.npu_task_curr = res.npu_task_curr;
    }

    amdxdna_drm_get_power_mode pm{};
    if (xdnaGetInfo(fd_, DRM_AMDXDNA_GET_POWER_MODE, &pm, sizeof(pm)) == 0) {
        out.power_mode = pm.power_mode;
    }
    return true;
}

bool XdnaDevice::setPowerMode(XdnaPowerMode mode, std::string *err) const {
    if (!valid()) {
        if (err) *err = "device is not open";
        return false;
    }
    amdxdna_drm_set_power_mode pm{};
    pm.power_mode = static_cast<uint8_t>(mode);
    amdxdna_drm_set_state st{};
    st.param = DRM_AMDXDNA_SET_POWER_MODE;
    st.buffer_size = sizeof(pm);
    st.buffer = reinterpret_cast<uintptr_t>(&pm);
    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_SET_STATE, &st) != 0) {
        if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_SET_STATE(POWER_MODE)", errno);
        return false;
    }
    return true;
}

bool XdnaDevice::queryPowerWatts(double &watts_out, std::string *err) const {
    if (!valid()) {
        if (err) *err = "device is not open";
        return false;
    }
    amdxdna_drm_query_sensor sensor{};
    if (xdnaGetInfo(fd_, DRM_AMDXDNA_QUERY_SENSORS, &sensor, sizeof(sensor)) != 0) {
        if (err) *err = errnoMsg("QUERY_SENSORS", errno);
        return false;
    }
    // `input` scaled by 10^unitm (mW -> unitm=-3 => W)
    double scale = 1.0;
    if (sensor.unitm < 0) {
        for (int i = 0; i < -sensor.unitm; ++i) scale *= 0.1;
    } else {
        for (int i = 0; i < sensor.unitm; ++i) scale *= 10.0;
    }
    watts_out = static_cast<double>(sensor.input) * scale;
    return true;
}

std::optional<XdnaBuffer> XdnaDevice::createBuffer(XdnaBufferKind kind,
                                                   uint64_t size_bytes,
                                                   bool map_host,
                                                   std::string *err) const {
    if (!valid() || size_bytes == 0) {
        if (err) *err = "invalid device or zero buffer size";
        return std::nullopt;
    }
    amdxdna_drm_create_bo create_arg{};
    create_arg.type = static_cast<uint32_t>(kind);
    create_arg.size = size_bytes;
    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &create_arg) != 0) {
        if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_CREATE_BO", errno);
        return std::nullopt;
    }

    XdnaBuffer bo;
    bo.fd_ = fd_;
    bo.handle_ = create_arg.handle;
    bo.kind_ = kind;
    bo.size_ = size_bytes;

    amdxdna_drm_get_bo_info info{};
    info.handle = bo.handle_;
    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info) == 0) {
        bo.xdna_addr_ = info.xdna_addr;
        bo.map_offset_ = info.map_offset;
    }

    if (map_host && kind != XdnaBufferKind::Dev) {
        if (kind == XdnaBufferKind::DevHeap) {
            // Kernel 7.x firmware rejects MSG_OP_ADD_HOST_BUFFER (0x4000003) unless
            // the DEV_HEAP virtual address is 64 MiB aligned and pages are faulted in.
            const uint64_t win_sz = size_bytes + kDevHeapAlignBytes;
            void *win = mmap(nullptr, win_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (win == MAP_FAILED) {
                if (err) *err = errnoMsg("mmap(DEV_HEAP window)", errno);
                return std::nullopt;
            }
            const uintptr_t raw = reinterpret_cast<uintptr_t>(win);
            const uintptr_t aligned = (raw + kDevHeapAlignBytes - 1ULL) & ~(kDevHeapAlignBytes - 1ULL);
            void *ptr = mmap(reinterpret_cast<void *>(aligned), size_bytes,
                             PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd_, bo.map_offset_);
            if (ptr == MAP_FAILED) {
                munmap(win, win_sz);
                if (err) *err = errnoMsg("mmap(DEV_HEAP fixed)", errno);
                return std::nullopt;
            }
            bo.va_window_ = win;
            bo.va_window_size_ = win_sz;
            bo.host_ptr_ = ptr;
            std::memset(ptr, 0, size_bytes);
        } else {
            void *ptr = mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                             fd_, bo.map_offset_);
            if (ptr == MAP_FAILED) {
                if (err) *err = errnoMsg("mmap(BO)", errno);
                return std::nullopt;
            }
            bo.host_ptr_ = ptr;
        }
    }
    return bo;
}

std::optional<XdnaHwCtx> XdnaDevice::createHwCtx(uint32_t num_tiles,
                                                 uint32_t max_opc,
                                                 uint32_t mem_size,
                                                 uint32_t priority,
                                                 std::string *err) const {
    if (!valid()) {
        if (err) *err = "device is not open";
        return std::nullopt;
    }
    amdxdna_qos_info qos{};
    qos.priority = priority;
    amdxdna_drm_create_hwctx req{};
    req.qos_p = reinterpret_cast<uintptr_t>(&qos);
    req.max_opc = max_opc;
    req.num_tiles = num_tiles;
    req.mem_size = mem_size;

    if (ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &req) != 0) {
        if (err) *err = errnoMsg("DRM_IOCTL_AMDXDNA_CREATE_HWCTX", errno);
        return std::nullopt;
    }

    XdnaHwCtx ctx;
    ctx.fd_ = fd_;
    ctx.handle_ = req.handle;
    ctx.syncobj_handle_ = req.syncobj_handle;
    ctx.umq_doorbell_ = req.umq_doorbell;
    return ctx;
}

#else // !SHADOWBAR_HAS_AMDXDNA_UAPI

XdnaBuffer::~XdnaBuffer() { reset(); }
XdnaBuffer::XdnaBuffer(XdnaBuffer &&) noexcept = default;
XdnaBuffer &XdnaBuffer::operator=(XdnaBuffer &&) noexcept = default;
void XdnaBuffer::reset() {}
bool XdnaBuffer::syncToDevice(uint64_t, uint64_t, std::string *err) {
    if (err) *err = "amdxdna UAPI unavailable";
    return false;
}
bool XdnaBuffer::syncFromDevice(uint64_t, uint64_t, std::string *err) {
    if (err) *err = "amdxdna UAPI unavailable";
    return false;
}

XdnaHwCtx::~XdnaHwCtx() { reset(); }
XdnaHwCtx::XdnaHwCtx(XdnaHwCtx &&) noexcept = default;
XdnaHwCtx &XdnaHwCtx::operator=(XdnaHwCtx &&) noexcept = default;
void XdnaHwCtx::reset() {}
bool XdnaHwCtx::configCus(const std::vector<XdnaCuDescriptor> &, std::string *err) {
    if (err) *err = "amdxdna UAPI unavailable";
    return false;
}
bool XdnaHwCtx::execCmd(uint32_t, const std::vector<uint32_t> &, bool, uint32_t,
                        uint64_t *, std::string *err) {
    if (err) *err = "amdxdna UAPI unavailable";
    return false;
}

XdnaDevice::~XdnaDevice() { close(); }
XdnaDevice::XdnaDevice(XdnaDevice &&) noexcept = default;
XdnaDevice &XdnaDevice::operator=(XdnaDevice &&) noexcept = default;
bool XdnaDevice::isKernelUapiAvailable() { return false; }
std::optional<XdnaDevice> XdnaDevice::open(const std::string &, std::string *err) {
    if (err) *err = "compiled without <drm/amdxdna_accel.h>";
    return std::nullopt;
}
void XdnaDevice::close() {}
bool XdnaDevice::queryInfo(XdnaDeviceInfo &, std::string *err) const {
    if (err) *err = "amdxdna UAPI unavailable";
    return false;
}
bool XdnaDevice::setPowerMode(XdnaPowerMode, std::string *err) const {
    if (err) *err = "amdxdna UAPI unavailable";
    return false;
}
bool XdnaDevice::queryPowerWatts(double &, std::string *err) const {
    if (err) *err = "amdxdna UAPI unavailable";
    return false;
}
std::optional<XdnaBuffer> XdnaDevice::createBuffer(XdnaBufferKind, uint64_t, bool,
                                                   std::string *err) const {
    if (err) *err = "amdxdna UAPI unavailable";
    return std::nullopt;
}
std::optional<XdnaHwCtx> XdnaDevice::createHwCtx(uint32_t, uint32_t, uint32_t, uint32_t,
                                                 std::string *err) const {
    if (err) *err = "amdxdna UAPI unavailable";
    return std::nullopt;
}

#endif // SHADOWBAR_HAS_AMDXDNA_UAPI

std::string formatXdnaDeviceInfo(const XdnaDeviceInfo &info) {
    std::ostringstream oss;
    oss << "XDNA(aie=" << info.aie_major << "." << info.aie_minor
        << ", cols=" << info.cols << " rows=" << info.rows
        << ", core=" << info.core_rows << "x" << info.cols
        << ", fw=" << info.fw_major << "." << info.fw_minor << "."
        << info.fw_patch << "." << info.fw_build
        << ", npu_clk=" << info.mp_npu_clock_mhz << "/" << info.npu_clk_max_mhz << "MHz"
        << ", max_tops=" << info.npu_tops_max
        << ", max_tasks=" << info.npu_task_max << ")";
    return oss.str();
}

} // namespace shadowbar::hy_engine
