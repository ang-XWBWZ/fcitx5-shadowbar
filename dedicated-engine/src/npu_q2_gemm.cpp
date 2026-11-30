#include "hy_engine/npu_q2_gemm.hpp"

#include "hy_engine/thread_pool.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <future>

namespace shadowbar::hy_engine {

namespace {

size_t pageAlign(size_t bytes) {
    return ((bytes + 4095u) / 4096u) * 4096u;
}

std::vector<uint8_t> readBinaryFile(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return {};
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        return {};
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char *>(buf.data()), sz);
    return buf;
}

} // namespace

bool NpuQ2GemmEngine::init(const std::string &pdi_path,
                           const std::string &insts_path,
                           size_t batch_tokens,
                           const std::string &dev_path,
                           std::string *err,
                           size_t slice_m,
                           size_t slice_k) {
    if (batch_tokens == 0 || (batch_tokens % 8) != 0) {
        if (err) *err = "batch_tokens must be a positive multiple of 8";
        return false;
    }
    if (slice_m == 0 || (slice_m % (kCores * 8)) != 0 || slice_k == 0 || (slice_k % 256) != 0) {
        if (err) *err = "slice_m must be divisible by 256 and slice_k divisible by 256";
        return false;
    }

    const auto pdi = readBinaryFile(pdi_path);
    const auto insts = readBinaryFile(insts_path);
    if (pdi.empty() || insts.empty()) {
        if (err) *err = "failed to load PDI or insts binary";
        return false;
    }

    dev_ = XdnaDevice::open(dev_path, err);
    if (!dev_) {
        return false;
    }
    if (!dev_->queryInfo(info_, err)) {
        return false;
    }

    slice_m_ = slice_m;
    slice_k_ = slice_k;
    m_core_ = slice_m_ / kCores;
    n_kgrps_ = slice_k_ / 256;
    batch_tokens_ = batch_tokens;
    insts_bytes_ = static_cast<uint32_t>(insts.size());

    const size_t m8 = m_core_ / 8;
    const size_t w_slice_bytes = m_core_ * 4 + m8 * 8 * 64;
    const size_t w_col_bytes = kRows * w_slice_bytes;
    total_w_bytes_ = n_kgrps_ * kCols * w_col_bytes;
    const size_t x_slice_bytes = batch_tokens_ * 8 + 256 * batch_tokens_;
    total_x_bytes_ = n_kgrps_ * x_slice_bytes;
    total_y_bytes_ = slice_m_ * batch_tokens_ * sizeof(float);

    heap_ = dev_->createBuffer(XdnaBufferKind::DevHeap, 64ULL * 1024ULL * 1024ULL, true, err);
    pdi_bo_ = dev_->createBuffer(XdnaBufferKind::Dev, pageAlign(pdi.size()), false, err);
    insts_bo_ = dev_->createBuffer(XdnaBufferKind::Dev, pageAlign(insts.size()), false, err);
    x_bo_ = dev_->createBuffer(XdnaBufferKind::Share, pageAlign(total_x_bytes_), true, err);
    if (!heap_ || !pdi_bo_ || !insts_bo_ || !x_bo_) {
        return false;
    }

    uint8_t *heap_base = static_cast<uint8_t *>(heap_->hostPtr());
    std::memcpy(heap_base + (pdi_bo_->xdnaAddr() - heap_->xdnaAddr()), pdi.data(), pdi.size());
    std::memcpy(heap_base + (insts_bo_->xdnaAddr() - heap_->xdnaAddr()), insts.data(), insts.size());

    const uint32_t core_tiles =
        std::max<uint32_t>(1u, static_cast<uint32_t>(info_.core_rows) * info_.cols);
    ctx_ = dev_->createHwCtx(core_tiles, 0x800, 0, 0x200, err);
    if (!ctx_ || !ctx_->configCus({{pdi_bo_->handle(), 0}}, err)) {
        ctx_.reset();
        return false;
    }

    return ensureScratchSlots(8, err);
}

bool NpuQ2GemmEngine::ensureScratchSlots(size_t needed_slots, std::string *err) {
    while (y_bos_.size() < needed_slots) {
        auto yb = dev_->createBuffer(XdnaBufferKind::Share, pageAlign(total_y_bytes_), true, err);
        auto cb = dev_->createBuffer(XdnaBufferKind::Cmd, 4096, true, err);
        if (!yb || !cb) {
            return false;
        }
        y_bos_.push_back(std::move(*yb));
        cmd_bos_.push_back(std::move(*cb));
    }
    return true;
}

bool NpuQ2GemmEngine::packWeightSlice(const RepackedQ2_0CMatrix &mat,
                                      size_t row_offset,
                                      WeightSlice &out,
                                      std::string *err,
                                      WorkerPool *pool,
                                      size_t col_offset) const {
    if (!valid() || (col_offset % 256) != 0 || col_offset + slice_k_ > mat.n_cols ||
        row_offset + slice_m_ > mat.n_rows) {
        if (err) *err = "invalid matrix shape or uninitialized NPU engine";
        return false;
    }
    auto wb = dev_->createBuffer(XdnaBufferKind::Share, pageAlign(total_w_bytes_), true, err);
    if (!wb) {
        return false;
    }

    const size_t col_tile_off = col_offset / 256;
    const size_t m8_cnt = m_core_ / 8;
    const size_t w_slice_bytes = m_core_ * 4 + m8_cnt * 8 * 64;
    const size_t w_col_bytes = kRows * w_slice_bytes;
    const size_t row_bytes = mat.rowBytes();
    const uint8_t *qs_base = mat.packed_qs.data();
    uint8_t *w_ptr = static_cast<uint8_t *>(wb->hostPtr());

    auto pack_col_kg = [&](size_t begin, size_t end) {
        for (size_t idx = begin; idx < end; ++idx) {
            const size_t c = idx / n_kgrps_;
            const size_t kg = idx % n_kgrps_;
            uint8_t *kg_base = w_ptr + c * (n_kgrps_ * w_col_bytes) + kg * w_col_bytes;
            for (size_t cr = 0; cr < kRows; ++cr) {
                const size_t r_off = row_offset + (c * kRows + cr) * m_core_;
                uint8_t *dst = kg_base + cr * w_slice_bytes;
                std::memcpy(dst, mat.row_scales.data() + r_off, m_core_ * sizeof(float));
                uint8_t *qs_dst = dst + m_core_ * 4;
                for (size_t m8 = 0; m8 < m8_cnt; ++m8) {
                    for (size_t k32 = 0; k32 < 8; ++k32) {
                        uint8_t *blk64 = qs_dst + (m8 * 8 + k32) * 64;
                        const size_t slot = k32 >> 1;
                        const unsigned shift = static_cast<unsigned>(slot * 2);
                        const size_t tile_byte_off =
                            (col_tile_off + kg) * 64 + (k32 & 1u) * 32;
                        for (size_t r8 = 0; r8 < 8; ++r8) {
                            const size_t row = r_off + m8 * 8 + r8;
                            const uint8_t *src32 = qs_base + row * row_bytes + tile_byte_off;
                            for (size_t c8 = 0; c8 < 8; ++c8) {
                                const uint8_t q0 = (src32[c8] >> shift) & 0x03u;
                                const uint8_t q1 = (src32[8 + c8] >> shift) & 0x03u;
                                const uint8_t q2 = (src32[16 + c8] >> shift) & 0x03u;
                                const uint8_t q3 = (src32[24 + c8] >> shift) & 0x03u;
                                blk64[r8 * 8 + c8] =
                                    static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
                            }
                        }
                    }
                }
            }
        }
    };

    const size_t total_jobs = kCols * n_kgrps_;
    if (pool && pool->threadCount() > 1) {
        pool->parallelFor(total_jobs, pack_col_kg);
    } else {
        pack_col_kg(0, total_jobs);
    }

    if (!wb->syncToDevice(0, 0, err)) {
        return false;
    }
    out.bo = std::move(*wb);
    return true;
}

void NpuQ2GemmEngine::packActivations(const QuantizedActivation *acts,
                                       size_t active_tokens,
                                       WorkerPool *pool,
                                       size_t col_offset) {
    const size_t n_copy = std::min(active_tokens, batch_tokens_);
    const size_t col_tile_off = col_offset / 256;
    const size_t x_slice_bytes = batch_tokens_ * 8 + 256 * batch_tokens_;
    const size_t b8_cnt = batch_tokens_ / 8;
    uint8_t *x_ptr = static_cast<uint8_t *>(x_bo_->hostPtr());

    std::vector<float> chunk_n3(n_copy);
    for (size_t tok = 0; tok < n_copy; ++tok) {
        if (col_tile_off == 0 && n_kgrps_ == acts[tok].n_cols / 256) {
            chunk_n3[tok] = acts[tok].neg3_weighted_sum;
        } else {
            float s = 0.0f;
            const float *gn3 = acts[tok].group_neg3.data() + col_tile_off;
            for (size_t g = 0; g < n_kgrps_; ++g) {
                s += gn3[g];
            }
            chunk_n3[tok] = s;
        }
    }

    auto pack_kg = [&](size_t begin, size_t end) {
        for (size_t kg = begin; kg < end; ++kg) {
            const size_t src_kg = col_tile_off + kg;
            uint8_t *dst = x_ptr + kg * x_slice_bytes;
            float *gs = reinterpret_cast<float *>(dst);
            float *n3 = gs + batch_tokens_;
            for (size_t tok = 0; tok < n_copy; ++tok) {
                gs[tok] = acts[tok].group_scales.data()[src_kg];
                n3[tok] = chunk_n3[tok];
            }
            if (n_copy < batch_tokens_) {
                std::memset(gs + n_copy, 0, (batch_tokens_ - n_copy) * sizeof(float));
                std::memset(n3 + n_copy, 0, (batch_tokens_ - n_copy) * sizeof(float));
            }
            int8_t *xt = reinterpret_cast<int8_t *>(dst + batch_tokens_ * 8);
            const size_t k_off = src_kg * 256;
            for (size_t k8 = 0; k8 < 32; ++k8) {
                const size_t k_sub = k_off + k8 * 8;
                for (size_t b8 = 0; b8 < b8_cnt; ++b8) {
                    int8_t *blk64 = xt + (k8 * b8_cnt + b8) * 64;
                    const size_t tok0 = b8 * 8;
                    if (tok0 + 8 <= n_copy) {
                        const int8_t *q0 = acts[tok0 + 0].q.data() + k_sub;
                        const int8_t *q1 = acts[tok0 + 1].q.data() + k_sub;
                        const int8_t *q2 = acts[tok0 + 2].q.data() + k_sub;
                        const int8_t *q3 = acts[tok0 + 3].q.data() + k_sub;
                        const int8_t *q4 = acts[tok0 + 4].q.data() + k_sub;
                        const int8_t *q5 = acts[tok0 + 5].q.data() + k_sub;
                        const int8_t *q6 = acts[tok0 + 6].q.data() + k_sub;
                        const int8_t *q7 = acts[tok0 + 7].q.data() + k_sub;
                        for (size_t r8 = 0; r8 < 8; ++r8) {
                            blk64[r8 * 8 + 0] = q0[r8];
                            blk64[r8 * 8 + 1] = q1[r8];
                            blk64[r8 * 8 + 2] = q2[r8];
                            blk64[r8 * 8 + 3] = q3[r8];
                            blk64[r8 * 8 + 4] = q4[r8];
                            blk64[r8 * 8 + 5] = q5[r8];
                            blk64[r8 * 8 + 6] = q6[r8];
                            blk64[r8 * 8 + 7] = q7[r8];
                        }
                    } else if (tok0 >= n_copy) {
                        std::memset(blk64, 0, 64);
                    } else {
                        for (size_t r8 = 0; r8 < 8; ++r8) {
                            for (size_t c8 = 0; c8 < 8; ++c8) {
                                const size_t tok = tok0 + c8;
                                blk64[r8 * 8 + c8] =
                                    (tok < n_copy) ? acts[tok].q.data()[k_sub + r8] : 0;
                            }
                        }
                    }
                }
            }
        }
    };

    if (pool && pool->threadCount() > 1) {
        pool->parallelFor(n_kgrps_, pack_kg);
    } else {
        pack_kg(0, n_kgrps_);
    }
}

bool NpuQ2GemmEngine::runSlicesAsync(const WeightSlice *const *slices,
                                     size_t count,
                                     size_t active_tokens,
                                     float *const *out_bases,
                                     size_t out_row_stride,
                                     std::string *err) {
    if (!valid() || count == 0 || active_tokens > batch_tokens_) {
        if (err) *err = "invalid NPU GEMM dispatch arguments";
        return false;
    }
    const size_t max_batch = std::max<size_t>(
        1u, (info_.npu_task_max > 2) ? static_cast<size_t>(info_.npu_task_max - 2) : 8u);
    if (!ensureScratchSlots(std::min(count, max_batch), err)) {
        return false;
    }
    if (!x_bo_->syncToDevice(0, 0, err)) {
        return false;
    }

    const size_t m8_cnt = m_core_ / 8;
    const size_t b8_cnt = batch_tokens_ / 8;

    for (size_t base = 0; base < count; base += max_batch) {
        const size_t n = std::min(max_batch, count - base);
        for (size_t s = 0; s < n; ++s) {
            const WeightSlice *ws = slices[base + s];
            const auto pkt = buildErtStartCuTxnPacket(
                0x1u,
                insts_bo_->xdnaAddr(),
                insts_bytes_,
                {
                    reinterpret_cast<uint64_t>(ws->bo.hostPtr()),
                    reinterpret_cast<uint64_t>(x_bo_->hostPtr()),
                    reinterpret_cast<uint64_t>(y_bos_[s].hostPtr()),
                });
            std::memset(cmd_bos_[s].hostPtr(), 0, 4096);
            std::memcpy(cmd_bos_[s].hostPtr(), pkt.data(), pkt.size() * sizeof(uint32_t));
            cmd_bos_[s].syncToDevice();

            const bool is_last = (s + 1 == n);
            if (!ctx_->execCmd(
                    cmd_bos_[s].handle(),
                    {insts_bo_->handle(), ws->bo.handle(), x_bo_->handle(), y_bos_[s].handle()},
                    is_last, 5000, nullptr, err)) {
                return false;
            }
        }
        const uint32_t st_last = static_cast<const uint32_t *>(cmd_bos_[n - 1].hostPtr())[0] & 0xFu;
        if (st_last != 4) {
            if (err) *err = "NPU batch completion state=" + std::to_string(st_last);
            return false;
        }

        for (size_t s = 0; s < n; ++s) {
            if (!y_bos_[s].syncFromDevice(0, 0, err)) {
                return false;
            }
            const float *y_npu = static_cast<const float *>(y_bos_[s].hostPtr());
            float *dst_base = out_bases[base + s];
            // Token-outer loop so destination writes stream sequentially per token row.
            for (size_t b8 = 0; b8 < b8_cnt; ++b8) {
                for (size_t c8 = 0; c8 < 8; ++c8) {
                    const size_t tok = b8 * 8 + c8;
                    if (tok >= active_tokens) {
                        continue;
                    }
                    float *tok_row = dst_base + tok * out_row_stride;
                    for (size_t c = 0; c < kCols; ++c) {
                        for (size_t cr = 0; cr < kRows; ++cr) {
                            const float *core_y =
                                y_npu + (c * kRows + cr) * (m_core_ * batch_tokens_);
                            float *dst = tok_row + (c * kRows + cr) * m_core_;
                            for (size_t m8 = 0; m8 < m8_cnt; ++m8) {
                                const float *tile64 = core_y + (m8 * b8_cnt + b8) * 64;
                                float *mdst = dst + m8 * 8;
                                for (size_t r8 = 0; r8 < 8; ++r8) {
                                    mdst[r8] = tile64[r8 * 8 + c8];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool NpuQ2GemmEngine::runHeterogeneousSlices(const RepackedQ2_0CMatrix &mat,
                                             const size_t *slice_row_offsets,
                                             const WeightSlice *const *npu_slices,
                                             size_t total_slices,
                                             size_t npu_slice_count,
                                             const QuantizedActivation *acts,
                                             size_t active_tokens,
                                             float *out,
                                             size_t out_row_stride,
                                             WorkerPool *cpu_pool,
                                             std::string *err) {
    const size_t n_npu = std::min(npu_slice_count, total_slices);
    if (n_npu > 0) {
        packActivations(acts, active_tokens, cpu_pool);
    }

    std::vector<float *> npu_out_ptrs(n_npu);
    for (size_t s = 0; s < n_npu; ++s) {
        npu_out_ptrs[s] = out + slice_row_offsets[s];
    }

    auto run_cpu_tail = [&]() {
        if (n_npu >= total_slices) {
            return;
        }
        const size_t cpu_start_row = slice_row_offsets[n_npu];
        const size_t cpu_rows = mat.n_rows - cpu_start_row;
        gemmQ2_0CRepackedRange(mat, cpu_start_row, cpu_rows, acts, active_tokens,
                               out, out_row_stride, cpu_pool);
    };

    // Launch CPU tail concurrently while NPU executes its async slices
    std::future<void> cpu_fut;
    if (n_npu < total_slices) {
        cpu_fut = std::async(std::launch::async, run_cpu_tail);
    }

    bool npu_ok = true;
    if (n_npu > 0) {
        npu_ok = runSlicesAsync(npu_slices, n_npu, active_tokens,
                                npu_out_ptrs.data(), out_row_stride, err);
    }

    if (cpu_fut.valid()) {
        cpu_fut.get();
    }
    return npu_ok;
}

} // namespace shadowbar::hy_engine
