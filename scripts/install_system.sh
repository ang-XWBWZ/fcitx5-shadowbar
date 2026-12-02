#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

INSTALL_LLAMA_MODE="none"
WITH_DEDICATED_ENGINE=1
WITH_PREBUILT_ENGINE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-prebuilt-engine)
            WITH_PREBUILT_ENGINE=1
            WITH_DEDICATED_ENGINE=0
            shift
            ;;
        --with-dedicated-engine)
            WITH_DEDICATED_ENGINE=1
            shift
            ;;
        --without-dedicated-engine)
            WITH_DEDICATED_ENGINE=0
            shift
            ;;
        --with-llama-server)
            INSTALL_LLAMA_MODE="prebuilt"
            shift
            ;;
        --build-llama-server)
            INSTALL_LLAMA_MODE="source"
            shift
            ;;
        -h|--help)
            cat <<EOF
Usage: $0 [--with-dedicated-engine | --with-prebuilt-engine | --without-dedicated-engine] [--with-llama-server | --build-llama-server]

Options:
  --with-dedicated-engine    Build and install the official 2bit engine (shadowbar-hy-engine +
                             XDNA2 NPU firmware) to /usr/local/bin/shadowbar-hy-engine (default).
  --with-prebuilt-engine     Download & install prebuilt shadowbar-hy-engine + NPU firmware from
                             GitHub Releases to /usr/local/bin/shadowbar-hy-engine.
  --without-dedicated-engine Skip installing shadowbar-hy-engine.
  --with-llama-server        Also install optional general-purpose llama-server to
                             /usr/local/bin/shadowbar-llama-server.
  --build-llama-server       Compile general-purpose llama-server from source.
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1 (try --help)" >&2
            exit 1
            ;;
    esac
done

CMAKE_ARGS=(-S "${ROOT_DIR}" -B "${BUILD_DIR}")
if [[ "${WITH_DEDICATED_ENGINE}" -eq 1 ]]; then
    CMAKE_ARGS+=(-DCMAKE_BUILD_TYPE=Release -DBUILD_DEDICATED_ENGINE=ON)
else
    CMAKE_ARGS+=(-DBUILD_DEDICATED_ENGINE=OFF)
fi
cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j

echo "[ShadowBar] 安装 Fcitx5 模块到系统目录 (需要 sudo)..."
sudo cmake --install "${BUILD_DIR}"

if [[ -f "${BUILD_DIR}/cli-sim/shadowbar-sim" ]]; then
    sudo install -m 755 "${BUILD_DIR}/cli-sim/shadowbar-sim" /usr/local/bin/shadowbar-sim
fi
if [[ "${WITH_DEDICATED_ENGINE}" -eq 1 ]] && [[ -x /usr/local/bin/shadowbar-hy-engine ]]; then
    echo "[ShadowBar] 已安装 2bit 专用引擎到 /usr/local/bin/shadowbar-hy-engine"
elif [[ "${WITH_PREBUILT_ENGINE}" -eq 1 ]]; then
    HY_ENGINE_URL="${SHADOWBAR_ENGINE_URL:-https://github.com/ang-XWBWZ/fcitx5-shadowbar/releases/latest/download/shadowbar-hy-engine-linux-amd64.tar.gz}"
    echo "[ShadowBar] 正在下载预编译 2bit 引擎 (shadowbar-hy-engine + NPU 固件)..."
    TMP_HY_DIR="$(mktemp -d)"
    if curl -fL --connect-timeout 15 --max-time 180 -o "${TMP_HY_DIR}/engine.tar.gz" "${HY_ENGINE_URL}" &&
       tar -xzf "${TMP_HY_DIR}/engine.tar.gz" -C "${TMP_HY_DIR}"; then
        EXTRACTED_HY="$(find "${TMP_HY_DIR}" -type f -name shadowbar-hy-engine -print -quit || true)"
        if [[ -n "${EXTRACTED_HY}" ]]; then
            sudo install -Dm755 "${EXTRACTED_HY}" /usr/local/bin/shadowbar-hy-engine
            EXTRACTED_DIR="$(dirname "${EXTRACTED_HY}")"
            if [[ -d "${EXTRACTED_DIR}/npu" ]]; then
                sudo mkdir -p /usr/local/share/shadowbar/npu
                sudo cp -r "${EXTRACTED_DIR}/npu/." /usr/local/share/shadowbar/npu/
            fi
            echo "[ShadowBar] 已安装 2bit 专用引擎到 /usr/local/bin/shadowbar-hy-engine"
        fi
    fi
    rm -rf "${TMP_HY_DIR}"
fi

CFG_DEST="${XDG_CONFIG_HOME:-${HOME}/.config}/shadowbar"
mkdir -p "${CFG_DEST}"
if [[ ! -f "${CFG_DEST}/config.toml" ]]; then
    install -m 644 "${ROOT_DIR}/config/config.toml.example" "${CFG_DEST}/config.toml"
    echo "[ShadowBar] 已生成默认配置: ${CFG_DEST}/config.toml"
fi

if [[ "${INSTALL_LLAMA_MODE}" != "none" ]]; then
    TMP_ENGINE="$(mktemp)"
    if [[ "${INSTALL_LLAMA_MODE}" == "prebuilt" ]]; then
        "${ROOT_DIR}/scripts/build_llama_server.sh" --prebuilt "${TMP_ENGINE}"
    else
        "${ROOT_DIR}/scripts/build_llama_server.sh" "${TMP_ENGINE}"
    fi
    sudo install -m 755 "${TMP_ENGINE}" /usr/local/bin/shadowbar-llama-server
    rm -f "${TMP_ENGINE}"
    echo "[ShadowBar] 已安装通用 llama-server 到 /usr/local/bin/shadowbar-llama-server"
fi

if ! command -v shadowbar-hy-engine >/dev/null 2>&1 &&
   [[ ! -x "${XDG_DATA_HOME:-${HOME}/.local/share}/shadowbar/bin/shadowbar-hy-engine" ]]; then
    echo
    echo "[提示] 尚未检测到 2bit 专用引擎 shadowbar-hy-engine（仅使用在线/词典模式可忽略）："
    echo "  · 源码编译安装: $0 --with-dedicated-engine"
    echo "  · 下载预编译版: $0 --with-prebuilt-engine"
    echo "  · 图形界面安装: shadowbar-float --settings -> 「混元 Hy-MT2 (2bit)」 -> 「⬇ 下载引擎」"
else
    HY_BIN="$(command -v shadowbar-hy-engine 2>/dev/null || echo "${XDG_DATA_HOME:-${HOME}/.local/share}/shadowbar/bin/shadowbar-hy-engine")"
    echo "[ShadowBar] 本地 2bit 引擎就绪: ✓ ${HY_BIN}"
fi

echo
echo "=== 系统级安装完成 ==="
echo "请执行以下命令重启 Fcitx5 使模块生效："
echo "  fcitx5 -r -d"
echo "随后可在“系统设置 / fcitx5-configtool -> 附加组件 -> ShadowBar Translator”中可视化配置。"
