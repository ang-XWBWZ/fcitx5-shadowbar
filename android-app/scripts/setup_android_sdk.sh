#!/usr/bin/env bash
set -euo pipefail

SDK_ROOT="${ANDROID_HOME:-/tmp/android-sdk}"
GRADLE_ROOT="${GRADLE_HOME:-/tmp/gradle}"
CMDLINE_URL="https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip"
GRADLE_URL="https://services.gradle.org/distributions/gradle-8.11.1-bin.zip"

mkdir -p "${SDK_ROOT}/cmdline-tools" "${GRADLE_ROOT}"

if [[ ! -x "${SDK_ROOT}/cmdline-tools/latest/bin/sdkmanager" ]]; then
    echo "[sdk] Downloading Android cmdline-tools..."
    TMP_ZIP="/tmp/cmdline-tools.zip"
    curl -fL --retry 3 --connect-timeout 20 --max-time 300 -o "${TMP_ZIP}" "${CMDLINE_URL}"
    rm -rf "${SDK_ROOT}/cmdline-tools/tmp_extract"
    unzip -q "${TMP_ZIP}" -d "${SDK_ROOT}/cmdline-tools/tmp_extract"
    rm -rf "${SDK_ROOT}/cmdline-tools/latest"
    mv "${SDK_ROOT}/cmdline-tools/tmp_extract/cmdline-tools" "${SDK_ROOT}/cmdline-tools/latest"
    rm -rf "${SDK_ROOT}/cmdline-tools/tmp_extract" "${TMP_ZIP}"
fi

export ANDROID_HOME="${SDK_ROOT}"
export ANDROID_SDK_ROOT="${SDK_ROOT}"
export PATH="${SDK_ROOT}/cmdline-tools/latest/bin:${PATH}"

if [[ ! -d "${SDK_ROOT}/platforms/android-35" || ! -d "${SDK_ROOT}/ndk/27.2.12479018" ]]; then
    echo "[sdk] Accepting licenses and installing Android 35, NDK 27.2.12479018, CMake 3.22.1..."
    yes | sdkmanager --sdk_root="${SDK_ROOT}" --licenses >/dev/null || true
    sdkmanager --sdk_root="${SDK_ROOT}" \
        "platform-tools" \
        "platforms;android-35" \
        "build-tools;35.0.0" \
        "ndk;27.2.12479018" \
        "cmake;3.22.1"
fi

if [[ ! -x "${GRADLE_ROOT}/gradle-8.11.1/bin/gradle" ]]; then
    echo "[sdk] Downloading Gradle 8.11.1..."
    TMP_GZIP="/tmp/gradle-8.11.1-bin.zip"
    curl -fL --retry 3 --connect-timeout 20 --max-time 300 -o "${TMP_GZIP}" "${GRADLE_URL}"
    unzip -q -o "${TMP_GZIP}" -d "${GRADLE_ROOT}"
    rm -f "${TMP_GZIP}"
fi

echo "[sdk] Ready: ANDROID_HOME=${SDK_ROOT}, GRADLE=${GRADLE_ROOT}/gradle-8.11.1/bin/gradle"
