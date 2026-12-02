# Changelog

All notable changes to **fcitx5-shadowbar** are documented in this file.

## [Unreleased]

### Monitoring & Cache Observability (`dedicated-engine/`)

- **Read-only `/status` endpoint**: `GET /status` (alias `/stats`) returns a JSON snapshot of basic model/ISA info, runtime occupancy (loaded, slots, waiting queue), workload (requests, prompt/completion tokens, cached-prefix tokens), speed (avg prefill/decode ms, tok/s, last request), cache stats, and system resources (RSS, loadavg, memory). It accepts no parameters, has no side effects, and returns `405` for non-GET methods.
- **OpenAI-standard cache usage**: `/v1/chat/completions` (streaming and non-streaming) now returns `usage.prompt_tokens_details.cached_tokens`, reflecting prompt-prefix tokens served from the slot KV prefix cache, so gateways/logging can account cache hits per request.

### Fixes (`dedicated-engine/`)

- Fixed a crash that terminated the engine while streaming translations: byte-level BPE can split one multibyte character across tokens, and serializing a partial-UTF-8 SSE delta (`nlohmann::json type_error.316: incomplete UTF-8 string`) on the scheduler thread called `std::terminate`. SSE deltas are now buffered to UTF-8 code-point boundaries, all dynamic JSON dumps use `error_handler_t::replace`, and per-request callbacks are exception-guarded.

### Sampling parity (`dedicated-engine/`)

- The HTTP engine now honors `repeat_penalty` (aka `repetition_penalty`), `presence_penalty` and `frequency_penalty` from the request over a 64-token recent window, so gateway/ShadowBar traffic that relied on these (e.g. `repeat_penalty=1.05`) behaves like the `llama-server` path instead of silently ignoring them.

### Performance (`dedicated-engine/`)

- Merged the register-specialized Q2_0C/Q6_K GEMM/GEMV microkernels and thread-pool changes into the main `dedicated-engine/`, improving pure-CPU throughput by ~28% (16×48 concurrent: 220 tok/s gen / 447 tok/s total on Ryzen AI 9 H 365) and cutting c32 latency ~21% vs the previous baseline. VNNI and AVX-512BW paths both benefit.

## [0.1.6] - 2026-12-01

### Out-of-the-Box 2-bit Engine Release, Skylake AVX-512BW & Auto XDNA2 NPU Offload

- **Official 2-bit Dedicated Release Pipeline & Downloader (`ci-deb.yml`, `floating-ui`, `scripts`)**
  - Replaced the broken upstream `llama-server` (`1e411d8` without `Q2_0C` support / failing `llama-ui-assets`) CI job with `build-dedicated-engine` on `debian:bookworm` (`glibc 2.36`), publishing `shadowbar-hy-engine-linux-amd64.tar.gz` (including bundled XDNA2 NPU firmware) directly in GitHub Releases.
  - Switched default 2-bit runtime (`hymt_engine_mode = "dedicated"`), `tyEngineDownloadUrl`, Settings `⬇ 下载引擎`, and `scripts/install_user.sh --with-prebuilt-engine` to install and run `shadowbar-hy-engine` out of the box, while keeping `llama-server` for `custom` GGUF / Vulkan users.
- **Portable x86_64 SIMD & Runtime Ergonomics (`dedicated-engine/`)**
  - Added AVX-512BW (`_mm512_maddubs_epi16` + `_mm512_madd_epi16`) `Q2_0C` and `Q6_K` fast paths plus `--isa auto|vnni|bw|scalar` selector, enabling full SIMD acceleration on Intel Xeon Skylake/Cascade Lake servers without `avx512vnni`.
  - Added automatic XDNA2 NPU firmware discovery (`Backend::Auto` default, `--auto|--npu|--cpu`), prebuilt `2048x2048 B=64` AIE2p `kernel.pdi`/`insts.bin`, idle reload NPU persistence, `/health` backend reporting, translation result cache (`hy-engine.conf`), and zero-arg `--serve` model discovery.

## [0.1.5] - 2026-11-30

### Dedicated `Hy-MT2-1.8B` Engine, XDNA2 NPU Offload, Continuous Batching & UI Enhancements

- **Experimental Dedicated `Hy-MT2-1.8B` Inference Engine (`dedicated-engine/`, Opt-In)**
  - Gated behind `BUILD_DEDICATED_ENGINE=OFF` by default (`--with-dedicated-engine` in `scripts/install_user.sh` and `hymt_engine_mode = "general" | "dedicated"` in config), keeping default `llama-server` packaging and `.deb` builds untouched.
  - Pure C++20 `Q2_0C` + `Q6_K` AVX-512VNNI kernels featuring L1/L2-contiguous `4x4` ZMM panel GEMM and 4-token vectorized batched `lm_head` (`gemmRepackedQ6_KQ256`).
  - Zero-XRT `/dev/accel/accel0` AMD XDNA2 NPU driver (`XdnaDevice`, `NpuQ2GemmEngine`) with 32-core (`8x4`) AIE2p kernels and unified single-PDI K-chunked heterogeneous NPU+CPU offload (`w_gate`/`w_up`/`w_down`/`wq`/`wo`).
  - Multi-slot continuous-batching scheduler (`StandaloneTranslatorRuntime::stepBatch`) and multi-threaded OpenAI-compatible HTTP server (`--serve --slots N`, `/health`, `/slots`, `/v1/chat/completions`) plus `--bench-concurrent` throughput benchmark CLI.

- **Markdown Protection & Token-Aware Segmentation (`core`)**
  - Added `protectMarkdownForTranslation` and `restoreMarkdownPlaceholders` to preserve code blocks, inline code, and link/image URLs verbatim across translation.
  - Added `estimateTextTokens`, `estimateTranslationMaxTokens`, and Markdown structural boundary splitting in `splitTextIntoScrollChunks`.

- **API Standby Wake Gateway & Floating UI Polish (`floating-ui`, `fcitx5-addon`)**
  - Added `TyApiWakeProxy` loopback wake gateway (`allow_api_wake = true`) and `Standby` lifecycle sync so HTTP requests automatically wake an idle-unloaded local backend.
  - Added Markdown rendering toggle (`floating_render_markdown`), per-segment jump combo, selective translation controls, and result-edit protection in `FloatingWindow`.

## [0.1.4] - 2026-11-13

### Multi-Window Translation Isolation & Focus-Loss UI Cleanup

- **Per-Session Translation Queue & Cancellation (`AsyncTranslationEngine`)**
  - Added unique `session_id` tagging for each input context window.
  - Multi-window concurrent translation submissions, debouncing, revisions, and worker job queues are now completely isolated per session, preventing one window's typing from canceling or overwriting an in-flight translation job of another window.
  - Added `cancelSession(session_id)` to cancel pending/in-flight jobs specifically for an input context without affecting other open windows or concurrent requests.

- **Focus-Aware UI Rendering & Overwrite Prevention (`fcitx5-addon`)**
  - Asynchronous translation callbacks now verify `target_ic->hasFocus()` before updating candidate panels or auxiliary text (`updateUserInterface(InputPanel)`), preventing background completions from popping up over or stealing the UI of the currently active window.
  - Fixed a logic bug in `renderPanel` where `force_clear = true` was bypassed if `shouldShowBarForPanel()` returned true; forced panel dismissal now clears candidate/auxiliary lists immediately.

- **Strict Focus-Out & Reset Lifecycle Cleanup**
  - When an input context loses focus (`FocusOut`) or experiences an application caret relocation/cancel event (`Reset`):
    - In-flight background translations for that session are cancelled immediately.
    - Transient `OneShot` translation mode automatically exits to `Off` to prevent lingering zombie states when refocusing.
    - `Sticky` mode input drafts are safely cleared upon application-driven `Reset`.
    - Companion bar and candidate lists are closed immediately from the screen (`force_clear = true, notify_ui = true`).

## [0.1.3] - 2026-11-12

### Highlights: Hunyuan `Hy-MT2-1.8B (2bit)` & Patched `llama-server` Packaging

- **Built-In Local Model Upgrade (`Hy-MT2-1.8B 2bit`)**
  - Replaced legacy `HY-MT1.5` (`1.25bit` / `2bit`) presets with **`Hy-MT2-1.8B (2bit Q2_0C)`** (`tencent/Hy-MT2-1.8B-2Bit-GGUF`, ~573 MB; benchmarked at ~0.40s/sentence on Radeon 880M Vulkan and ~0.52s/sentence on CPU), while preserving **custom local `.gguf`** paths, **all online LLM APIs** (OpenAI / DeepSeek / Ollama), **standard translation APIs** (DeepL / Google Free), and **offline dictionaries**.
  - Existing user configurations with `variant = "1.25bit"` or legacy `hy-mt1.5` local preset names automatically migrate to `Hy-MT2-1.8B (2bit)` without manual re-setup.

- **Non-Standard `llama-server` (`Q2_0C` + `hunyuan-dense`) Tooling & Release Distribution**
  - Added reproducible [`scripts/build_llama_server.sh`](scripts/build_llama_server.sh) pinned to `sjl623/llama.cpp` commit `1e411d8f5a1e23525fa3265dfb4bd76265465397` (PR #22836) with automatic Vulkan GPU detection (`GGML_VULKAN=AUTO|ON|OFF`) and optional `--prebuilt` release archive fetch.
  - Added **one-click `⬇ 下载引擎`** in `shadowbar-float --settings` (`TyModelManager::startEngineDownload`) plus `SHADOWBAR_ENGINE_URL` override and explicit error diagnostics when an older stock `llama-server` lacks `Q2_0C` / `hunyuan-dense`.
  - Updated `scripts/install_user.sh` and `scripts/install_system.sh` with `--with-llama-server` / `--build-llama-server` flags and post-install engine detection guidance.
  - Added CI `build-llama-server` (`debian:bookworm`, Vulkan + CPU) and automated `release` jobs in [`.github/workflows/ci-deb.yml`](.github/workflows/ci-deb.yml) to publish `shadowbar-llama-server-linux-amd64.tar.gz` alongside `.deb` packages on `v*` tags.

## [0.1.2] - 2026-11-12

### Bug Fixes

- **Floating UI Startup Crash (`SIGSEGV`)**: Added a re-entrancy guard (`applying_`) and redundant-write checks to `OpaquePopupEventFilter` in `floating-ui/ui_util.hpp`, fixing an infinite `QEvent::StyleChange` -> `setStyleSheet()` recursion loop when opening `shadowbar-float` on Qt6/Wayland.

## [0.1.1] - 2026-11-12

### Popup Performance, Modernized Card Layout & System Theme Polish

- **Performance & Local Model Lifecycle**
  - Clipboard subscriptions (`wl-paste --watch`, KDE Klipper D-Bus, `QClipboard`) now activate **only while the translation popup card is open**, eliminating background idle overhead while preserving instant clipboard updates.
  - Added configurable idle auto-unload (`idle_unload_sec`, default 5 minutes) for local **混元 HY-MT1.5** (`llama-server`), plus `--wake-ty` on-demand wake and single-slot KV sizing (`-np 1`) to free RAM/VRAM when unused.
  - Optimized async HTTP/SSE streaming and lazy idle-exiting worker lifecycle in `AsyncTranslationEngine`.

- **UI Layout, Naming & Theme Fixes**
  - Separated top draggable title chrome (`✦ ShadowBar`, direction badge, clipboard/view/window actions) from a dedicated language direction & preset control strip (`control_bar_`) for clearer visual hierarchy.
  - Unified user-facing naming to **腾讯混元 HY-MT1.5** (`混元 HY-MT1.5 (1.25bit)` / `(2bit)` / `(自定义)`) across popup presets, settings tabs, status messages, and documentation while keeping existing config IDs backward-compatible.
  - Enhanced `ThemeTokens` and event/palette listeners (`QEvent::ThemeChange`, `colorSchemeChanged` on Qt 6.5+) to follow desktop light/dark mode and system accent colors cleanly.
  - Enforced 100%-opaque popup styling (`popup_bg`, `QPalette`, `OpaquePopupEventFilter`) for all `QComboBox` language/preset dropdowns and context menus over translucent windows.

## [0.1.0] - 2026-11-12

### Initial Public Non-Commercial Open-Source Release

- **Core Translation & Session Engine (`core/`)**
  - Dual-track session state machine supporting **One-Shot (`;;`)**, **Sticky (`Ctrl+Shift+T`)**, and **Virtual IM** modes.
  - Unified 20-language registry (`en`, `zh`, `zh-TW`, `ja`, `ko`, `fr`, `de`, `es`, `pt`, `ru`, `it`, `ar`, `th`, `vi`, `id`, `hi`, `nl`, `pl`, `tr`, `uk`) with automatic source language detection and language cycling (`cycle_languages`).
  - Asynchronous translation pipeline supporting OpenAI-compatible APIs, Ollama, DeepL, Google Free, local HY-MT servers, and offline dictionaries.
  - Multi-format external offline dictionary engine supporting **ECDICT SQLite/CSV**, **StarDict** (`.ifo`/`.idx`/`.dict.dz`), **CC-CEDICT** (`.u8`), **JSON/JSONL**, and delimited TSV/text dictionaries.
  - Word-aware Latin + character-counted CJK sentence splitting (`sentence_splitter`) for batched long-text translation.

- **Fcitx5 Integration & CLI Simulator (`fcitx5-addon/`, `cli-sim/`)**
  - Companion `shadowbar` Fcitx5 addon (`libshadowbar.so`) and `shadowbarim` virtual input method (`libshadowbarim.so`).
  - Interactive sandbox CLI simulator (`shadowbar-sim`) for offline testing without restarting Fcitx5.

- **Qt6 Floating UI & Tooling (`floating-ui/`)**
  - Floating translation window & desktop orb (`shadowbar-float`) with Wayland/X11 background clipboard monitoring (`wl-paste --watch`, KDE Klipper D-Bus, `QClipboard`) and automatic avoidance of passwords, file paths/URIs, URLs, and binary payloads.
  - Tabbed Settings UI: API & Presets, IME/Hotkeys/Floating/Multilingual Dictionary Manager, Hunyuan **HY-MT1.5-1.8B** (`1.25bit` / `2bit` / custom GGUF) local runtime manager with Vulkan-preferred/CPU-fallback launch, and **One-Click Chinese Environment & IME Fixer** (Arch, Debian/Ubuntu, Fedora/RHEL, openSUSE).

- **Licensing & Packaging**
  - Dual non-commercial open-source licensing: `PolyForm-Noncommercial-1.0.0` (code & scripts) + `CC-BY-NC-SA-4.0` (docs & example configs).
  - CMake, CTest suite (`test_core`, `test_fcitx5_integration`, `test_floating_ui_helpers`), Debian packaging metadata, and GitHub Actions CI.
