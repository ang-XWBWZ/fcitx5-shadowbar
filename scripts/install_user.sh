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
Usage: $0 [--with-prebuilt-engine | --with-dedicated-engine | --without-dedicated-engine] [--with-llama-server | --build-llama-server]

Options:
  --with-prebuilt-engine     Download & install the prebuilt 2bit engine (shadowbar-hy-engine +
                             XDNA2 NPU firmware) from GitHub Releases into ~/.local/share/shadowbar/bin.
  --with-dedicated-engine    Build and install shadowbar-hy-engine (2bit Q2_0C + XDNA2 NPU) from source (default).
  --without-dedicated-engine Skip building/installing shadowbar-hy-engine.
  --with-llama-server        Also install optional general-purpose llama-server into
                             ~/.local/share/shadowbar/bin/llama-server.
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

LIB_DEST="${HOME}/.local/lib/fcitx5"
ADDON_CONF_DEST="${XDG_DATA_HOME:-${HOME}/.local/share}/fcitx5/addon"
IM_CONF_DEST="${XDG_DATA_HOME:-${HOME}/.local/share}/fcitx5/inputmethod"
BIN_DEST="${HOME}/.local/bin"
CFG_DEST="${XDG_CONFIG_HOME:-${HOME}/.config}/shadowbar"
ENVD_DEST="${XDG_CONFIG_HOME:-${HOME}/.config}/environment.d"

mkdir -p "${LIB_DEST}" "${ADDON_CONF_DEST}" "${IM_CONF_DEST}" "${BIN_DEST}" "${CFG_DEST}" "${ENVD_DEST}"

install -m 755 "${BUILD_DIR}/fcitx5-addon/libshadowbar.so" "${LIB_DEST}/libshadowbar.so"
install -m 755 "${BUILD_DIR}/fcitx5-addon/libshadowbarim.so" "${LIB_DEST}/libshadowbarim.so"
install -m 644 "${BUILD_DIR}/fcitx5-addon/shadowbar.conf" "${ADDON_CONF_DEST}/shadowbar.conf"
install -m 644 "${BUILD_DIR}/fcitx5-addon/shadowbarim.conf" "${ADDON_CONF_DEST}/shadowbarim.conf"
install -m 644 "${ROOT_DIR}/fcitx5-addon/inputmethod-shadowbar.conf" "${IM_CONF_DEST}/shadowbar.conf"
install -m 755 "${BUILD_DIR}/cli-sim/shadowbar-sim" "${BIN_DEST}/shadowbar-sim"
if [[ -f "${BUILD_DIR}/floating-ui/shadowbar-float" ]]; then
    APP_DEST="${XDG_DATA_HOME:-${HOME}/.local/share}/applications"
    mkdir -p "${APP_DEST}"
    install -m 755 "${BUILD_DIR}/floating-ui/shadowbar-float" "${BIN_DEST}/shadowbar-float"
    install -m 644 "${ROOT_DIR}/floating-ui/fcitx5-shadowbar-float.desktop" "${APP_DEST}/fcitx5-shadowbar-float.desktop"
    # Stop any stale background shadowbar-float instance so next hotkey/menu opens the updated binary.
    if pgrep -x shadowbar-float >/dev/null 2>&1; then
        "${BIN_DEST}/shadowbar-float" --quit >/dev/null 2>&1 || true
        sleep 0.2
        pkill -x shadowbar-float >/dev/null 2>&1 || true
        echo "[ShadowBar] 已停止旧版悬浮窗后台进程，下次呼出将自动使用新版本"
    fi
fi

if [[ ! -f "${CFG_DEST}/config.toml" ]]; then
    install -m 644 "${ROOT_DIR}/config/config.toml.example" "${CFG_DEST}/config.toml"
    echo "[ShadowBar] 已生成默认配置: ${CFG_DEST}/config.toml"
else
    echo "[ShadowBar] 保留现有配置: ${CFG_DEST}/config.toml"
fi

ENV_FILE="${ENVD_DEST}/fcitx5-shadowbar.conf"
ADDON_DIRS_VAL="${LIB_DEST}:/usr/lib/fcitx5"
cat > "${ENV_FILE}" <<EOF
# Added by fcitx5-shadowbar install_user.sh so Fcitx5 loads user-local addons.
FCITX_ADDON_DIRS=${ADDON_DIRS_VAL}
EOF

echo
echo "=== 用户级安装完成 (无需 root) ==="
echo "插件库:   ${LIB_DEST}/libshadowbar.so , ${LIB_DEST}/libshadowbarim.so"
echo "插件声明: ${ADDON_CONF_DEST}/shadowbar.conf , shadowbarim.conf"
echo "输入法项: ${IM_CONF_DEST}/shadowbar.conf (翻译输入 (ShadowBar))"
echo "沙盒CLI:  ${BIN_DEST}/shadowbar-sim"
echo "配置文件: ${CFG_DEST}/config.toml"
echo "环境文件: ${ENV_FILE}"

ENGINE_DEST="${XDG_DATA_HOME:-${HOME}/.local/share}/shadowbar/bin/llama-server"
DEDICATED_DEST="${XDG_DATA_HOME:-${HOME}/.local/share}/shadowbar/bin/shadowbar-hy-engine"
HY_ENGINE_URL="${SHADOWBAR_ENGINE_URL:-https://github.com/ang-XWBWZ/fcitx5-shadowbar/releases/latest/download/shadowbar-hy-engine-linux-amd64.tar.gz}"
if [[ "${WITH_DEDICATED_ENGINE}" -eq 1 ]] && [[ -x "${BUILD_DIR}/dedicated-engine/shadowbar-hy-engine" ]]; then
    mkdir -p "$(dirname "${DEDICATED_DEST}")"
    install -m 755 "${BUILD_DIR}/dedicated-engine/shadowbar-hy-engine" "${DEDICATED_DEST}"
    if [[ -d "${BUILD_DIR}/dedicated-engine/npu" ]]; then
        mkdir -p "$(dirname "${DEDICATED_DEST}")/npu"
        cp -r "${BUILD_DIR}/dedicated-engine/npu/." "$(dirname "${DEDICATED_DEST}")/npu/"
    fi
elif [[ "${WITH_PREBUILT_ENGINE}" -eq 1 ]]; then
    echo
    echo "[ShadowBar] 正在下载官方 2bit 引擎 (shadowbar-hy-engine + NPU 固件)..."
    TMP_HY_DIR="$(mktemp -d)"
    if curl -fL --connect-timeout 15 --max-time 180 -o "${TMP_HY_DIR}/engine.tar.gz" "${HY_ENGINE_URL}" &&
       tar -xzf "${TMP_HY_DIR}/engine.tar.gz" -C "${TMP_HY_DIR}"; then
        EXTRACTED_HY="$(find "${TMP_HY_DIR}" -type f -name shadowbar-hy-engine -print -quit || true)"
        if [[ -n "${EXTRACTED_HY}" ]]; then
            install -Dm755 "${EXTRACTED_HY}" "${DEDICATED_DEST}"
            EXTRACTED_DIR="$(dirname "${EXTRACTED_HY}")"
            if [[ -d "${EXTRACTED_DIR}/npu" ]]; then
                mkdir -p "$(dirname "${DEDICATED_DEST}")/npu"
                cp -r "${EXTRACTED_DIR}/npu/." "$(dirname "${DEDICATED_DEST}")/npu/"
            fi
        fi
    fi
    rm -rf "${TMP_HY_DIR}"
fi
if [[ "${INSTALL_LLAMA_MODE}" == "prebuilt" ]]; then
    echo
    echo "[ShadowBar] 正在安装通用 llama-server..."
    "${ROOT_DIR}/scripts/build_llama_server.sh" --prebuilt "${ENGINE_DEST}"
elif [[ "${INSTALL_LLAMA_MODE}" == "source" ]]; then
    echo
    echo "[ShadowBar] 正在从源码编译通用 llama-server..."
    "${ROOT_DIR}/scripts/build_llama_server.sh" "${ENGINE_DEST}"
fi

DETECTED_2BIT_ENGINE=""
if [[ -x "${DEDICATED_DEST}" ]]; then
    DETECTED_2BIT_ENGINE="${DEDICATED_DEST}"
elif [[ -x "${BIN_DEST}/shadowbar-hy-engine" ]]; then
    DETECTED_2BIT_ENGINE="${BIN_DEST}/shadowbar-hy-engine"
elif command -v shadowbar-hy-engine >/dev/null 2>&1; then
    DETECTED_2BIT_ENGINE="$(command -v shadowbar-hy-engine)"
fi

DETECTED_ENGINE=""
if [[ -x "${ENGINE_DEST}" ]]; then
    DETECTED_ENGINE="${ENGINE_DEST}"
elif [[ -x "${BIN_DEST}/shadowbar-llama-server" ]]; then
    DETECTED_ENGINE="${BIN_DEST}/shadowbar-llama-server"
elif command -v shadowbar-llama-server >/dev/null 2>&1; then
    DETECTED_ENGINE="$(command -v shadowbar-llama-server)"
elif command -v llama-server >/dev/null 2>&1; then
    DETECTED_ENGINE="$(command -v llama-server)"
fi

echo
if [[ -n "${DETECTED_2BIT_ENGINE}" ]]; then
    echo "本地 2bit 引擎: ✓ ${DETECTED_2BIT_ENGINE} (支持 Hy-MT2-1.8B Q2_0C + AVX-512 + XDNA2 NPU)"
else
    echo "本地 2bit 引擎: ○ 尚未安装 shadowbar-hy-engine (仅使用在线/词典模式可忽略)"
    echo "  如需离线使用腾讯混元 Hy-MT2-1.8B (2bit / Q2_0C)，可通过任一方式安装："
    echo "    · 下载预编译 2bit 引擎: ${ROOT_DIR}/scripts/install_user.sh --with-prebuilt-engine"
    echo "    · 本机源码编译 2bit 引擎: ${ROOT_DIR}/scripts/install_user.sh --with-dedicated-engine"
    echo "    · 图形界面安装: shadowbar-float --settings -> 「混元 Hy-MT2 (2bit)」 -> 「⬇ 下载引擎」"
fi
if [[ -n "${DETECTED_ENGINE}" ]]; then
    echo "通用 llama-server: ✓ ${DETECTED_ENGINE}"
fi

echo
echo "下一步激活方式："
echo "  1. 立即安全重启并保持 Wayland 连接: ${ROOT_DIR}/scripts/restart_fcitx5.sh"
echo "  2. 长期生效: 重新登录 KDE 会话（systemd environment.d 将自动生效）"
echo "     或在 fcitx5-configtool -> 插件 -> ShadowBar Translator 中调整热键与引擎"
