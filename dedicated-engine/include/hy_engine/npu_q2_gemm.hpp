#pragma once

#include "hy_engine/q2_0c.hpp"
#include "hy_engine/xdna_device.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shadowbar::hy_engine {

class WorkerPool;

/// Zero-XRT 32-core (8x4) AMD XDNA2 NPU executor for batched `Q2_0C` GEMM (`slice_m x slice_k x B`).
class NpuQ2GemmEngine {
public:
    static constexpr size_t kSliceM = 2048;
    static constexpr size_t kSliceK = 2048;
    static constexpr size_t kCols = 8;
    static constexpr size_t kRows = 4;
    static constexpr size_t kCores = kCols * kRows; // 32
    static constexpr size_t kMCore = kSliceM / kCores; // 64
    static constexpr size_t kNKgrps = kSliceK / 256; // 8

    struct WeightSlice {
        XdnaBuffer bo;
    };

    NpuQ2GemmEngine() = default;

    bool init(const std::string &pdi_path,
              const std::string &insts_path,
              size_t batch_tokens = 64,
              const std::string &dev_path = "/dev/accel/accel0",
              std::string *err = nullptr,
              size_t slice_m = kSliceM,
              size_t slice_k = kSliceK);

    bool valid() const { return ctx_.has_value() && ctx_->valid(); }
    size_t sliceM() const { return slice_m_; }
    size_t sliceK() const { return slice_k_; }
    size_t batchTokens() const { return batch_tokens_; }
    const XdnaDeviceInfo &deviceInfo() const { return info_; }

    /// Packs a `(sliceM() x sliceK())` submatrix at `[row_offset, row_offset + sliceM()) x`
    /// `[col_offset, col_offset + sliceK())` of `mat` into a `32`-core `AMDXDNA_BO_SHARE` buffer.
    bool packWeightSlice(const RepackedQ2_0CMatrix &mat,
                         size_t row_offset,
                         WeightSlice &out,
                         std::string *err = nullptr,
                         WorkerPool *pool = nullptr,
                         size_t col_offset = 0) const;

    /// Packs `acts[0..active_tokens)` columns `[col_offset, col_offset + sliceK())`
    /// (padding unused lanes up to `batch_tokens_` cleanly) into `x_bo_`.
    void packActivations(const QuantizedActivation *acts,
                         size_t active_tokens,
                         WorkerPool *pool = nullptr,
                         size_t col_offset = 0);

    /// Launches `slices[0..count)` asynchronously (`npu_task_max` batched) and unpacks
    /// row-major `[tok * row_stride + row_offset_in_slice]` outputs into `out_bases[s]`.
    bool runSlicesAsync(const WeightSlice *const *slices,
                        size_t count,
                        size_t active_tokens,
                        float *const *out_bases,
                        size_t out_row_stride,
                        std::string *err = nullptr);

    /// Heterogeneous CPU+NPU concurrent execution over `slices[0..total_slices)`:
    /// `npu_slice_count` slices run asynchronously on 32 NPU cores while the remaining
    /// slices run simultaneously on `cpu_pool` (AVX-512VNNI).
    bool runHeterogeneousSlices(const RepackedQ2_0CMatrix &mat,
                                const size_t *slice_row_offsets,
                                const WeightSlice *const *npu_slices,
                                size_t total_slices,
                                size_t npu_slice_count,
                                const QuantizedActivation *acts,
                                size_t active_tokens,
                                float *out,
                                size_t out_row_stride,
                                WorkerPool *cpu_pool,
                                std::string *err = nullptr);

    const XdnaDevice &device() const { return *dev_; }

private:
    bool ensureScratchSlots(size_t needed_slots, std::string *err);

    size_t slice_m_ = kSliceM;
    size_t slice_k_ = kSliceK;
    size_t m_core_ = kMCore;
    size_t n_kgrps_ = kNKgrps;
    size_t batch_tokens_ = 64;
    size_t total_w_bytes_ = 0;
    size_t total_x_bytes_ = 0;
    size_t total_y_bytes_ = 0;

    XdnaDeviceInfo info_;
    std::optional<XdnaDevice> dev_;
    std::optional<XdnaBuffer> heap_;
    std::optional<XdnaBuffer> pdi_bo_;
    std::optional<XdnaBuffer> insts_bo_;
    std::optional<XdnaBuffer> x_bo_;
    std::vector<XdnaBuffer> y_bos_;
    std::vector<XdnaBuffer> cmd_bos_;
    std::optional<XdnaHwCtx> ctx_;
    uint32_t insts_bytes_ = 0;
};

} // namespace shadowbar::hy_engine
