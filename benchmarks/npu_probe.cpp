#include "hy_engine/xdna_device.hpp"
#include <cstdio>
#include <string>

using namespace shadowbar::hy_engine;

int main() {
    printf("isKernelUapiAvailable=%d\n", (int)XdnaDevice::isKernelUapiAvailable());
    std::string err;
    auto dev = XdnaDevice::open("/dev/accel/accel0", &err);
    if (!dev) { printf("open FAILED: %s\n", err.c_str()); return 1; }
    printf("open OK path=%s\n", dev->path().c_str());
    XdnaDeviceInfo info;
    if (!dev->queryInfo(info, &err)) { printf("queryInfo FAILED: %s\n", err.c_str()); return 2; }
    printf("INFO %s\n", formatXdnaDeviceInfo(info).c_str());
    printf("cols=%u rows=%u core_rows=%u core_row_start=%u mem_rows=%u shim_rows=%u npu_clk_max=%llu MHz npu_tops_max=%llu npu_task_max=%llu\n",
           info.cols, info.rows, info.core_rows, info.core_row_start, info.mem_rows, info.shim_rows,
           (unsigned long long)info.npu_clk_max_mhz, (unsigned long long)info.npu_tops_max, (unsigned long long)info.npu_task_max);
    auto heap = dev->createBuffer(XdnaBufferKind::DevHeap, 64ULL*1024*1024, true, &err);
    printf("DevHeap64MiB alloc=%d %s size=%llu\n", heap ? 1 : 0, heap ? "ok" : err.c_str(), heap ? (unsigned long long)heap->size() : 0ULL);
    auto ctx = dev->createHwCtx(info.cols, 0x800, 0, 0x200, &err);
    printf("createHwCtx(cols=%u)=%d %s\n", info.cols, ctx ? 1 : 0, ctx ? "ok" : err.c_str());
    return 0;
}
