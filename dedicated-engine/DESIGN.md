# Dedicated Hy-MT2-1.8B Operator Engine — Design & Roadmap

## 1. Isolation Guarantee (Zero Impact on 2bit General Engine)

The existing **2bit general engine** (`~/.local/share/shadowbar/bin/llama-server`, `ty_2bit` preset, `TyModelManager`, `scripts/build_llama_server.sh`, and `ShadowConfig::hymt_*`) remains **100% untouched**:

- All experimental engine code lives under `dedicated-engine/`.
- Root `CMakeLists.txt` gates this subdirectory behind `option(BUILD_DEDICATED_ENGINE "..." OFF)`.
- Default `cmake -S . -B build`, `install_user.sh`, `install_system.sh`, and `.deb` packaging do not build, link, or alter the 2bit general engine.
- When ready in a later milestone, the dedicated engine will expose a compatible loopback HTTP surface (`/health`, `/slots`, `/v1/chat/completions`) and an opt-in sidecar setting, leaving `llama-server` as the default fallback.

---

## 2. Verified Target Hardware & Model Geometry

### Hardware Baseline (Observed Host)
- **CPU**: AMD Ryzen AI 9 H 365 (Zen 5, 10C/20T)
  - ISA: `AVX2`, `FMA`, `AVX-512F/BW/DQ/VL`, `AVX-512VBMI/VBMI2`, `AVX-512VNNI`, `AVX-512BITALG`, `AVX-512BF16`, `GFNI`
- **iGPU**: AMD Radeon 880M (RADV STRIX1), Vulkan 1.4.363 (`glslc` available)

### Target Model (`Hy-MT2-1.8B-2Bit.gguf` — `hunyuan-dense`)
Measured directly from GGUF v3 header (`tensors=354`, `kv=32`):

| Parameter | Observed Value |
|---|---|
| `general.architecture` | `hunyuan-dense` |
| `block_count` (`n_layer`) | `32` |
| `embedding_length` (`n_embd`) | `2048` |
| `feed_forward_length` (`n_ff`) | `6144` (SwiGLU: `gate`, `up`, `down`) |
| `attention.head_count` (`n_head`) | `16` |
| `attention.head_count_kv` (`n_head_kv`) | `4` (4:1 GQA) |
| `attention.key_length` / `value_length` | `128` / `128` |
| `rope.freq_base` | `11158840.0` |
| `attention.layer_norm_rms_epsilon` | `1e-5` (`9.999999747e-6`) |
| Tokenizer (`tokenizer.ggml.model`) | `gpt2`, vocab `120818` (`bos=120000`, `eos=120020`, `pad=120002`) |

### Tensor Quantization Breakdown (`354` tensors total)
- **224 tensors (`32 x 7`) — `qtype = 40` (`Q2_0C`)**:
  - Per layer: `attn_q (2048x2048)`, `attn_k (2048x512)`, `attn_v (2048x512)`, `attn_output (2048x2048)`, `ffn_gate (2048x6144)`, `ffn_up (2048x6144)`, `ffn_down (6144x2048)`.
  - Verified block layout (`QKQ2_0C = 512`, `130` bytes/block = `2.03125 bpw`): `ggml_half d` (2B) + `uint8_t qs[128]` (128B).
  - Observed property: within a row (`2048` or `6144` cols), consecutive 512-element blocks share the **same per-channel `d`** (e.g., offsets `0, 130, 260, 390` in `blk.0.attn_k.weight` all store `d = 0.004638671875`).
- **129 tensors — `qtype = 0` (`F32`)**: `output_norm.weight (2048)`, plus per-layer `attn_norm (2048)`, `ffn_norm (2048)`, `attn_q_norm (128)`, `attn_k_norm (128)`.
- **1 tensor — `qtype = 14` (`Q6_K`)**: `token_embd.weight (2048, 120818)` (~203 MB, tied LM head).

---

## 3. Why Specialized Operators Beat Generic `llama-server`

1. **Per-Channel Scale Hoisting + Repacked LUT/VNNI `Q2_0C` GEMV**:
   - Generic GGML unpacks 512-element `block_q2_0c` chunks and multiplies `d` per block.
   - Because `d` is constant across each output channel row (`K = 2048` or `6144`), load-time repacking can group weights into 64-byte AVX-512 tiles (`vpshufb` / `vpermb` / `vpdpbusd` VNNI / GFNI) and hoist `* d` **once per row** outside the `K`-reduction loop.
2. **Fused Normalization & Projections for Fixed Geometry**:
   - Fuse `RMSNorm` + activation quantization once per attention block (`Q/K/V` share quantized `x`) and once per MLP block (`gate/up` share quantized `x`, fused `SiLU(gate) * up`).
   - Fuse `QK-RMSNorm (head_dim=128)` + `RoPE(11158840.0)` + direct KV-cache write with zero intermediate tensor allocations.
3. **Translation-Workload Prefix KV Snapshot & Single-Slot Static Arena**:
   - Translation prompts share an identical system/role prefix `<｜hy_begin▁of▁sentence｜>...<｜hy_User｜>`. Precomputing and pinning that prefix KV avoids redundant prefix evaluation on every segment.
   - Single-slot (`-np 1`) fixed arena eliminates per-token graph construction and allocator churn.

---

## 4. Development Milestones

- **M0 (Current — Preparation)**: Isolated CMake tree (`BUILD_DEDICATED_ENGINE=OFF` default), GGUF v3 header/tensor validator, CPU ISA probe, `BlockQ2_0C` structural check, and HTTP baseline benchmark tool (`tools/bench_engine.py`).
- **M1 (Q2_0C Parity & Core Ops)**: Lock exact `Q2_0C` nibble sign/zero-point mapping against `sjl623/llama.cpp` reference; implement scalar reference + Zen 5 AVX-512 repacked GEMV microbenchmark.
- **M2 (Full `hunyuan-dense` Forward Pass)**: Fixed-shape 32-layer transformer (`RMSNorm`, fused `QKV`, `QK-Norm + RoPE`, 4:1 GQA KV cache, fused SwiGLU MLP, `Q6_K` tied logit matvec) verified token-for-token against `llama-server`.
- **M3 (Sidecar Server & Translation Prefix Cache)**: GPT-2 BPE tokenizer, sampling (`top_k=20`, `top_p=0.8`, `temp=0.7`), SSE `/v1/chat/completions`, and prefix KV snapshot cache.
- **M4 (Opt-in Integration + Vulkan RDNA3.5 Shaders)**: Add opt-in engine toggle in ShadowBar settings (keeping `llama-server` intact) and optional custom Vulkan `Q2_0C` subgroup/shared-LUT compute shaders for Radeon 880M.

---

## 5. HTTP API, Monitoring & Caching

The engine exposes an OpenAI-compatible HTTP surface plus a read-only `/status` snapshot. See [HTTP_API.md](HTTP_API.md) for the endpoint list, the full `/status` field reference, and the exact semantics of `usage.prompt_tokens_details.cached_tokens`.

In short, caching is **two-tier**: (1) an exact-match translation result cache, and (2) per-slot KV prefix (LCP) reuse. Layer (2) is currently per-slot "last prompt" only; a **multi-prefix pinned KV cache** is the planned upgrade (see HTTP_API.md).

---

## 6. AVX-512 Register-Specialized Kernels

The pure-CPU operator layer (`q2_0c.cpp`, `q6_k.cpp`) is built around a register-level GEMM/GEMV
microkernel shared by both AVX-512 tiers, chosen at runtime from `cpu_caps`:

- **Tier A — AVX-512VNNI** (`_mm512_dpbusd_epi32`): single-instruction u8×i8→i32 dot product (Zen4/5, Cascade Lake+).
- **Tier B — AVX-512BW** (`_mm512_maddubs_epi16` → `_mm512_madd_epi16` → `_mm512_add_epi32`): for Skylake-class CPUs without VNNI (e.g. Xeon Gold 6152); auto-selected when `avx512vnni` is absent.
- **Scalar** fallback for non-AVX-512 hosts.

The batched-prefill kernel (`gemmBatchPanelRange`) uses a **4-row × 4-token ZMM register tile** (16 accumulators `a00..a33`): each 64-byte packed `Q2_0C` weight tile is loaded and de-interleaved once, then reused across 4 tokens, with per-row fp32 scales hoisted out of the K-loop. The `Q6_K` output head mirrors the same VNNI/BW microkernel. The thread pool was tightened to keep work affine to cores with minimal synchronization.

Measured on Ryzen AI 9 H 365 (16×48 concurrent): pure-CPU throughput **+~28%** (≈220 tok/s gen / 447 tok/s total) and c32 latency **−21%** vs the pre-merge baseline. Gains apply to **both** VNNI and AVX-512BW paths, so Intel Skylake / Cascade Lake servers benefit identically. Benchmark helpers: `tools/bench_http_concurrent.py`, `tools/bench_completion_timings.py`.
