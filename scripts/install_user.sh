#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

INSTALL_LLAMA_MODE="none"
WITH_DEDICATED_ENGINE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-llama-server)
            INSTALL_LLAMA_MODE="prebuilt"
            shift
            ;;
        --build-llama-server)
            INSTALL_LLAMA_MODE="source"
            shift
            ;;
        --with-dedicated-engine)
            WITH_DEDICATED_ENGINE=1
            shift
            ;;
        -h|--help)
            cat <<EOF
Usage: $0 [--with-llama-server | --build-llama-server] [--with-dedicated-engine]

Options:
  --with-llama-server     Also install the patched llama-server (Q2_0C + Vulkan) into
                          ~/.local/share/shadowbar/bin/llama-server (downloads prebuilt
                          release archive first, or builds from source on fallback).
  --build-llama-server    Force compiling the patched llama-server from source.
  --with-dedicated-engine Also build and install the experimental dedicated Hy-MT2
                          operator engine (shadowbar-hy-engine) into
                          ~/.local/share/shadowbar/bin/shadowbar-hy-engine.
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
if [[ "${WITH_DEDICATED_ENGINE}" -eq 1 ]] && [[ -x "${BUILD_DIR}/dedicated-engine/shadowbar-hy-engine" ]]; then
    mkdir -p "$(dirname "${DEDICATED_DEST}")"
    install -m 755 "${BUILD_DIR}/dedicated-engine/shadowbar-hy-engine" "${DEDICATED_DEST}"
fi
if [[ "${INSTALL_LLAMA_MODE}" == "prebuilt" ]]; then
    echo
    echo "[ShadowBar] 正在安装专版 llama-server (Q2_0C + hunyuan-dense + Vulkan)..."
    "${ROOT_DIR}/scripts/build_llama_server.sh" --prebuilt "${ENGINE_DEST}"
elif [[ "${INSTALL_LLAMA_MODE}" == "source" ]]; then
    echo
    echo "[ShadowBar] 正在从源码编译专版 llama-server (Q2_0C + hunyuan-dense + Vulkan)..."
    "${ROOT_DIR}/scripts/build_llama_server.sh" "${ENGINE_DEST}"
fi

DETECTED_ENGINE=""
if [[ -x "${ENGINE_DEST}" ]]; then
    DETECTED_ENGINE="${ENGINE_DEST}"
elif [[ -x "${BIN_DEST}/shadowbar-llama-server" ]]; then
    DETECTED_ENGINE="${BIN_DEST}/shadowbar-llama-server"
elif command -v shadowbar-llama-server >/dev/null 2>&1; then
    DETECTED_ENGINE="$(command -v shadowbar-llama-server)"
elif command -v llama-server >/dev/null 2>&1; then
    DETECTED_ENGINE="$(command -v llama-server) (请确认支持 Q2_0C)"
fi

echo
if [[ -n "${DETECTED_ENGINE}" ]]; then
    echo "本地引擎: ✓ ${DETECTED_ENGINE} (用于 Hy-MT2-1.8B 2bit)"
else
    echo "本地引擎: ○ 尚未安装专版 llama-server (仅使用在线/词典模式可忽略)"
    echo "  如需离线使用腾讯混元 Hy-MT2-1.8B (2bit / Q2_0C)，可通过任一方式安装："
    echo "    · 一键安装 (下载预编译或自动编译): ${ROOT_DIR}/scripts/install_user.sh --with-llama-server"
    echo "    · 仅编译安装引擎: ${ROOT_DIR}/scripts/build_llama_server.sh"
    echo "    · 图形界面安装: shadowbar-float --settings -> 「混元 Hy-MT2 (2bit)」 -> 「⬇ 下载引擎」"
fi

echo
echo "下一步激活方式："
echo "  1. 立即安全重启并保持 Wayland 连接: ${ROOT_DIR}/scripts/restart_fcitx5.sh"
echo "  2. 长期生效: 重新登录 KDE 会话（systemd environment.d 将自动生效）"
echo "     或在 fcitx5-configtool -> 插件 -> ShadowBar Translator 中调整热键与引擎"
