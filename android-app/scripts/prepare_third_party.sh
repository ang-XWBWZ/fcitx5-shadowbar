#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIRD_PARTY_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/third_party"
mkdir -p "${THIRD_PARTY_DIR}"

LLAMA_REPO_URL="${LLAMA_REPO_URL:-https://github.com/sjl623/llama.cpp.git}"
LLAMA_COMMIT="${LLAMA_COMMIT:-1e411d8f5a1e23525fa3265dfb4bd76265465397}"
LLAMA_TARBALL_URL="https://github.com/sjl623/llama.cpp/archive/${LLAMA_COMMIT}.tar.gz"
JSON_REPO_URL="${JSON_REPO_URL:-https://github.com/nlohmann/json.git}"
JSON_TAG="${JSON_TAG:-v3.11.3}"
JSON_TARBALL_URL="https://github.com/nlohmann/json/archive/refs/tags/${JSON_TAG}.tar.gz"
VK_HDR_TAG="${VK_HDR_TAG:-v1.3.296}"
SPIRV_HDR_TAG="${SPIRV_HDR_TAG:-vulkan-sdk-1.3.296.0}"
VK_PREFIX="${THIRD_PARTY_DIR}/vk-prefix"

clone_or_tarball() {
    local dst="$1"
    local repo="$2"
    local ref="$3"
    local tarball="$4"
    rm -rf "${dst}"
    mkdir -p "${dst}"
    if git -C "${dst}" init -q &&
       git -C "${dst}" remote add origin "${repo}" &&
       git -C "${dst}" fetch --depth 1 origin "${ref}" &&
       git -C "${dst}" checkout -q FETCH_HEAD; then
        return 0
    fi
    rm -rf "${dst}"
    mkdir -p "${dst}"
    curl -fL --retry 3 --connect-timeout 15 --max-time 180 "${tarball}" |
        tar -xz --strip-components=1 -C "${dst}"
}

if [[ ! -f "${THIRD_PARTY_DIR}/llama.cpp/CMakeLists.txt" ]]; then
    echo "[third_party] Fetching sjl623/llama.cpp (${LLAMA_COMMIT})..."
    clone_or_tarball "${THIRD_PARTY_DIR}/llama.cpp" "${LLAMA_REPO_URL}" "${LLAMA_COMMIT}" "${LLAMA_TARBALL_URL}"
fi

Q2_PATCH="$(cd "${SCRIPT_DIR}/.." && pwd)/patches/llama_q2_0c_vulkan.patch"
if [[ -f "${Q2_PATCH}" ]] && ! grep -q "GGML_TYPE_Q2_0C" "${THIRD_PARTY_DIR}/llama.cpp/ggml/include/ggml.h"; then
    echo "[third_party] Applying Q2_0C + Vulkan shader patch (${Q2_PATCH})..."
    if git -C "${THIRD_PARTY_DIR}/llama.cpp" apply --check "${Q2_PATCH}" 2>/dev/null; then
        git -C "${THIRD_PARTY_DIR}/llama.cpp" apply "${Q2_PATCH}"
    else
        patch -d "${THIRD_PARTY_DIR}/llama.cpp" -p1 < "${Q2_PATCH}"
    fi
fi

if [[ ! -f "${THIRD_PARTY_DIR}/nlohmann_json/CMakeLists.txt" ]]; then
    echo "[third_party] Fetching nlohmann/json (${JSON_TAG})..."
    clone_or_tarball "${THIRD_PARTY_DIR}/nlohmann_json" "${JSON_REPO_URL}" "${JSON_TAG}" "${JSON_TARBALL_URL}"
fi

if [[ ! -f "${VK_PREFIX}/include/vulkan/vulkan.hpp" ]]; then
    echo "[third_party] Installing Khronos Vulkan-Headers (${VK_HDR_TAG}) -> ${VK_PREFIX}..."
    clone_or_tarball "${THIRD_PARTY_DIR}/Vulkan-Headers" \
        "https://github.com/KhronosGroup/Vulkan-Headers.git" \
        "${VK_HDR_TAG}" \
        "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/${VK_HDR_TAG}.tar.gz"
    cmake -S "${THIRD_PARTY_DIR}/Vulkan-Headers" -B "${THIRD_PARTY_DIR}/Vulkan-Headers-build" \
        -DCMAKE_INSTALL_PREFIX="${VK_PREFIX}" \
        -DVULKAN_HEADERS_ENABLE_MODULE=OFF \
        -DVULKAN_HEADERS_ENABLE_TESTS=OFF \
        -DCMAKE_CXX_SCAN_FOR_MODULES=OFF
    cmake --install "${THIRD_PARTY_DIR}/Vulkan-Headers-build"
    rm -rf "${THIRD_PARTY_DIR}/Vulkan-Headers-build"
fi

if [[ ! -f "${VK_PREFIX}/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake" ]]; then
    echo "[third_party] Installing Khronos SPIRV-Headers (${SPIRV_HDR_TAG}) -> ${VK_PREFIX}..."
    clone_or_tarball "${THIRD_PARTY_DIR}/SPIRV-Headers" \
        "https://github.com/KhronosGroup/SPIRV-Headers.git" \
        "${SPIRV_HDR_TAG}" \
        "https://github.com/KhronosGroup/SPIRV-Headers/archive/refs/tags/${SPIRV_HDR_TAG}.tar.gz"
    cmake -S "${THIRD_PARTY_DIR}/SPIRV-Headers" -B "${THIRD_PARTY_DIR}/SPIRV-Headers-build" \
        -DCMAKE_INSTALL_PREFIX="${VK_PREFIX}" \
        -DSPIRV_HEADERS_ENABLE_TESTS=OFF
    cmake --install "${THIRD_PARTY_DIR}/SPIRV-Headers-build"
    rm -rf "${THIRD_PARTY_DIR}/SPIRV-Headers-build"
fi

echo "[third_party] Ready in ${THIRD_PARTY_DIR}"

ASSET_MODEL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/app/src/main/assets/models"
ASSET_MODEL="${ASSET_MODEL_DIR}/Hy-MT2-1.8B-2Bit.gguf"
mkdir -p "${ASSET_MODEL_DIR}"
if [[ ! -f "${ASSET_MODEL}" ]]; then
    for cand in \
        "${SHADOWBAR_BUNDLED_MODEL_PATH:-}" \
        "${HOME}/.local/share/shadowbar/models/Hy-MT2-1.8B-2Bit.gguf" \
        "/usr/share/shadowbar/models/Hy-MT2-1.8B-2Bit.gguf"; do
        if [[ -n "${cand}" && -f "${cand}" ]]; then
            echo "[model] Copying bundled 2bit model from ${cand}..."
            cp -f "${cand}" "${ASSET_MODEL}"
            break
        fi
    done
fi
if [[ ! -f "${ASSET_MODEL}" ]]; then
    echo "[model] Downloading Hy-MT2-1.8B-2Bit.gguf (~573 MB)..."
    curl -fL --retry 3 --connect-timeout 15 --max-time 600 -o "${ASSET_MODEL}.part" \
        "https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF/resolve/main/Hy-MT2-1.8B-2Bit.gguf" || \
    curl -fL --retry 3 --connect-timeout 15 --max-time 600 -o "${ASSET_MODEL}.part" \
        "https://hf-mirror.com/tencent/Hy-MT2-1.8B-2Bit-GGUF/resolve/main/Hy-MT2-1.8B-2Bit.gguf"
    mv "${ASSET_MODEL}.part" "${ASSET_MODEL}"
fi
ls -lh "${ASSET_MODEL}"
