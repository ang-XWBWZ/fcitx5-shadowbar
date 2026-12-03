# ShadowBar ARM64 Android (Vulkan + ARM CPU)

极简三合一（**译 · 推 · 节**）Android App（`arm64-v8a`），内置双引擎与唤醒网关：

- **Vulkan 通用引擎**（`sjl623/llama.cpp` PR #22836 `1e411d8` + [`patches/llama_q2_0c_vulkan.patch`](patches/llama_q2_0c_vulkan.patch) + Android `libvulkan.so`）：支持任意标准 `.gguf` 模型与内置 `Hy-MT2-1.8B-2Bit.gguf`（`Q2_0C`），支持 Vulkan GPU 卸载（`-ngl 99`）与自动 CPU 回退。
- **ARM CPU 专用引擎**（`dedicated-engine/` `shadowbar_op_core`）：针对 `Hy-MT2-1.8B-2Bit.gguf` 提供 ARM64 `NEON / DotProd / I8MM` 专核、LCP 前缀 KV 缓存、连续批处理（`slots` 1..16）与 `/status` 监控。
- **OpenAI Server 节点**（`ArmWakeGateway` + `NodeForegroundService`）：支持局域网 `0.0.0.0:18080/v1` + Bearer Token 鉴权、空闲自动卸载权重与来请求秒级唤醒、SAF `fd` 零拷贝加载、温控监控以及系统划词弹窗（`ACTION_PROCESS_TEXT`）。

## `Q2_0C + Vulkan` 兼容补丁说明

GitHub 上的 `sjl623/llama.cpp`（commit `1e411d8`）将 GGUF 张量类型 ID `40` 分配给了 `NVFP4`（`QK=64`, `36 B/block`），并将新版 `Q2_0` 放在 `42`（`QK=64`, `18 B/block`, `(q-1)*d`）；而 `Hy-MT2-1.8B-2Bit.gguf` 中 224 个矩阵张量使用的是旧版 **`Q2_0C`**（文件头写为 `type=40`，`QK=512`, `130 B/block`, `(2*q-3)*d`）。

为此仓库在 [`patches/llama_q2_0c_vulkan.patch`](patches/llama_q2_0c_vulkan.patch) 中补全了原生支持（由 `prepare_third_party.sh` 自动应用）：
1. **GGML 类型与无冲突兼容重映射**：注册 `GGML_TYPE_Q2_0C`（`QKQ2_0C=512`, `sizeof(block_q2_0c)=130`）；在 `gguf.cpp` 按相邻张量字节跨度与 `hunyuan` 架构识别旧版 `type=40` 并重映射为 `GGML_TYPE_Q2_0C`（不破坏真实 `NVFP4` 模型）。
2. **CPU 参考与点积核**：在 `ggml-quants.c` / `ggml-cpu/` 实现 `quantize_row_q2_0c_ref`、`dequantize_row_q2_0c` 与 `ggml_vec_dot_q2_0c_q8_K`。
3. **Vulkan Compute Shaders**：在 `ggml-vulkan` 补齐 `block_q2_0c`、`dequant_q2_0c.comp`、`get_rows_q2_0c`、`mul_mat_vec` 与 `mul_mm` (`(2*q-3)*d`) 着色器并编译为 SPIR-V。

## 可调配置项（右上角 `⚙`）

- **后端路由 / Vulkan**：`auto`（内置 2bit 默认走 ARM CPU 5 大核，外部 `.gguf` 走 Vulkan）、`vulkan`（强制走 Adreno/Mali Vulkan GPU）、`cpu`（强制 ARM CPU）。
- **CPU 指令集 (ISA)**：`auto` / `i8mm` / `dotprod` / `neon` / `scalar`。
- **并发槽位 (`slots`)**：`1..16`，以及 `ctxLen`（`512..8192`）、`threads`、`gpuLayers (ngl)`、`idleUnloadSec`。

## 本地编译 APK

需预先安装：JDK 17、Android SDK (`platforms;android-35`、`build-tools;35.0.0`、`ndk;27.x`、`cmake;3.22.1`)、Gradle 8.11+ 以及宿主着色器编译器 `glslc`。

```bash
export ANDROID_HOME=/path/to/Android/Sdk
./android-app/scripts/prepare_third_party.sh
./android-app/scripts/build_apk.sh debug
```

或推送仓库后直接触发 GitHub Actions：`.github/workflows/build-android-vulkan-apk.yml`。
