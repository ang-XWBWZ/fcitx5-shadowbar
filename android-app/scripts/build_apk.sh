#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_TYPE="${1:-debug}" # debug | release

SDK_ROOT="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "${SDK_ROOT}" || ! -d "${SDK_ROOT}" ]]; then
    echo "Error: ANDROID_HOME / ANDROID_SDK_ROOT is not set." >&2
    echo "Install Android SDK (platforms;android-35, build-tools;35.0.0, ndk;27.x, cmake;3.22.1) and export ANDROID_HOME." >&2
    exit 1
fi

if ! command -v glslc >/dev/null 2>&1; then
    echo "Error: 'glslc' (shaderc) is required on the build host to compile GGML_VULKAN shaders." >&2
    exit 1
fi

if ! command -v gradle >/dev/null 2>&1 && [[ ! -x "${APP_ROOT}/gradlew" ]]; then
    echo "Error: neither 'gradle' nor '${APP_ROOT}/gradlew' found." >&2
    exit 1
fi

"${SCRIPT_DIR}/prepare_third_party.sh"

GRADLE_CMD="gradle"
if [[ -x "${APP_ROOT}/gradlew" ]]; then
    GRADLE_CMD="${APP_ROOT}/gradlew"
fi

TASK=":app:assembleDebug"
if [[ "${BUILD_TYPE}" == "release" ]]; then
    TASK=":app:assembleRelease"
fi

echo "[build] Building ARM64 Vulkan APK (${TASK})..."
(cd "${APP_ROOT}" && "${GRADLE_CMD}" "${TASK}" --no-daemon)

find "${APP_ROOT}/app/build/outputs/apk" -name "*.apk" -print
