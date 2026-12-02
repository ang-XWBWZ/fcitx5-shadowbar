#include "clipboard_monitor.hpp"
#include "hotkey_util.hpp"
#include "shadowbar/translator.hpp"
#include "theme_util.hpp"
#include "ty_api_wake_proxy.hpp"
#include "ty_model_helpers.hpp"
#include "zh_env_fixer.hpp"

#include <QDir>
#include <QFile>
#include <QGuiApplication>
#include <QKeySequence>
#include <QList>
#include <QTemporaryDir>
#include <QXmlStreamReader>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <chrono>
#include <iostream>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

int main(int argc, char **argv) {
    if (qEnvironmentVariableIsEmpty("QT_QPA_PLATFORM")) {
        qputenv("QT_QPA_PLATFORM", "offscreen");
    }
    QGuiApplication app(argc, argv);

    using shadowbar::floating_ui::fcitxToQtKeySequenceString;
    using shadowbar::floating_ui::fcitxToQtKeySequences;
    using shadowbar::floating_ui::qtKeySequenceToFcitx;

    assert(fcitxToQtKeySequenceString("Alt+Shift+Q") == "Alt+Shift+Q");
    assert(fcitxToQtKeySequenceString("Control+Shift+t Alt+Shift+Q") ==
           "Ctrl+Shift+T");
    assert(fcitxToQtKeySequenceString("Super+BackSpace") == "Meta+Backspace");
    assert(fcitxToQtKeySequenceString("   ").isEmpty());

    const QList<QKeySequence> multi =
        fcitxToQtKeySequences("Alt+Shift+Q Control+Alt+q Alt+Shift+q");
    assert(multi.size() == 2);
    assert(multi[0] == QKeySequence("Alt+Shift+Q"));
    assert(multi[1] == QKeySequence("Ctrl+Alt+Q"));

    const QList<QKeySequence> single = fcitxToQtKeySequences("Control+Shift+T");
    assert(single.size() == 1);
    assert(qtKeySequenceToFcitx(single[0]) == "Control+Shift+T");

    const QList<QKeySequence> esc = fcitxToQtKeySequences("Control+Escape");
    assert(esc.size() == 1);
    assert(esc[0] == QKeySequence("Ctrl+Esc"));

    // TY model helper tests
    using namespace shadowbar::floating_ui;
    assert(normalizeTyVariant("STQ1_0") == "2bit");
    assert(normalizeTyVariant("1.25bit") == "2bit");
    assert(normalizeTyVariant("2bit") == "2bit");
    assert(normalizeTyVariant("custom") == "custom");
    assert(normalizeTyVariant("unknown") == "2bit");

    assert(normalizeTyBackend("auto") == "auto");
    assert(normalizeTyBackend("Vulkan") == "vulkan");
    assert(normalizeTyBackend("cpu") == "cpu");
    assert(normalizeTyBackend("weird") == "auto");
    assert(normalizeTyEngineMode("general") == "general");
    assert(normalizeTyEngineMode("DEDICATED") == "dedicated");
    assert(normalizeTyEngineMode("unknown") == "dedicated");
    assert(normalizeTyRuntimeBackend("dedicated") == "dedicated");
    assert(normalizeTyRuntimeBackend("vulkan") == "vulkan");
    assert(tyBackendGpuLayers("auto") == 99);
    assert(tyBackendGpuLayers("vulkan") == 99);
    assert(tyBackendGpuLayers("cpu") == 0);

    shadowbar::ShadowConfig mode_cfg;
    mode_cfg.hymt_engine_mode = "general";
    mode_cfg.hymt_server_path = "/tmp/gen-llama-server";
    mode_cfg.hymt_dedicated_engine_path = "/tmp/ded-hy-engine";
    assert(!shouldUseDedicatedEngine(mode_cfg, "2bit"));
    assert(resolvedTyRuntimeBinary(mode_cfg, "2bit") == "/tmp/gen-llama-server");
    assert(resolvedTyRuntimeBackend(mode_cfg, "2bit") == "auto");

    mode_cfg.hymt_engine_mode = "dedicated";
    assert(shouldUseDedicatedEngine(mode_cfg, "2bit"));
    assert(!shouldUseDedicatedEngine(mode_cfg, "custom"));
    assert(resolvedTyRuntimeBinary(mode_cfg, "2bit") == "/tmp/ded-hy-engine");
    assert(resolvedTyRuntimeBackend(mode_cfg, "2bit") == "dedicated");
    assert(resolvedTyRuntimeBinary(mode_cfg, "custom") == "/tmp/gen-llama-server");
    assert(resolvedTyRuntimeBackend(mode_cfg, "custom") == "auto");
    assert(defaultDedicatedEngineInstallPath().endsWith("/bin/shadowbar-hy-engine"));

    {
        QTemporaryDir setup_dir;
        assert(setup_dir.isValid());
        const QString fake_ded = setup_dir.filePath("shadowbar-hy-engine");
        const QString fake_model = setup_dir.filePath("Hy-MT2-1.8B-2Bit.gguf");

        shadowbar::ShadowConfig scfg;
        scfg.hymt_engine_mode = "dedicated";
        scfg.hymt_dedicated_engine_path = fake_ded.toStdString();
        scfg.hymt_model_2bit_path = fake_model.toStdString();
        assert(determineTyPopupSetupAction(scfg, "2bit") ==
               TyPopupSetupAction::DownloadDedicatedEngine);

        // Even if engine_mode was "general" with no llama-server, 2bit popup setup
        // points to downloading the dedicated 2bit engine (shadowbar-hy-engine).
        scfg.hymt_engine_mode = "general";
        scfg.hymt_server_path = setup_dir.filePath("missing-llama-server").toStdString();
        assert(determineTyPopupSetupAction(scfg, "2bit") ==
               TyPopupSetupAction::DownloadDedicatedEngine);

        scfg.hymt_engine_mode = "dedicated";
        QFile eng_f(fake_ded);
        assert(eng_f.open(QIODevice::WriteOnly));
        eng_f.write("#!/bin/sh\n");
        eng_f.close();
        assert(eng_f.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner |
                                    QFileDevice::ExeOwner));
        assert(determineTyPopupSetupAction(scfg, "2bit") ==
               TyPopupSetupAction::Download2BitModel);

        QFile mdl_f(fake_model);
        assert(mdl_f.open(QIODevice::WriteOnly));
        assert(mdl_f.resize(11LL * 1024 * 1024));
        mdl_f.close();
        assert(determineTyPopupSetupAction(scfg, "2bit") ==
               TyPopupSetupAction::None);

        assert(determineTyPopupSetupAction(scfg, "custom") ==
               TyPopupSetupAction::ConfigureCustomModel);
        assert(determineTyPopupSetupAction(scfg, "") ==
               TyPopupSetupAction::None);
    }

    const QStringList ded_args =
        buildDedicatedEngineArgs("/tmp/m.gguf", 18081, 8, 4096);
    assert(ded_args == QStringList({"--serve", "/tmp/m.gguf", "--port", "18081",
                                    "--ctx", "4096", "--threads", "8"}));

    const QStringList args_vk = buildTyServerArgs("/tmp/m.gguf", 18081, 0, 2048, 99);
    assert(args_vk.contains("-ngl"));
    assert(args_vk.contains("99"));
    assert(args_vk.contains("-lv"));
    assert(args_vk.contains("4"));

    assert(tyDownloadUrl("2bit", "huggingface") ==
           "https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF/resolve/main/Hy-MT2-1.8B-2Bit.gguf");
    assert(tyDownloadUrl("2bit", "hf-mirror") ==
           "https://hf-mirror.com/tencent/Hy-MT2-1.8B-2Bit-GGUF/resolve/main/Hy-MT2-1.8B-2Bit.gguf");
    assert(tyDownloadUrl("1.25bit", "huggingface") ==
           tyDownloadUrl("2bit", "huggingface"));
    assert(tyDownloadUrl("custom", "huggingface").isEmpty());
    assert(!tyEngineDownloadUrl("huggingface").isEmpty());
    assert(tyEngineDownloadUrl("huggingface").contains("shadowbar-hy-engine-linux-amd64.tar.gz"));
    assert(tyEngineRequirementSummary().contains("Q2_0C"));
    assert(tyEngineRequirementSummary().contains("shadowbar-hy-engine"));
    assert(defaultTyServerInstallPath().endsWith("/bin/llama-server"));

    const QStringList args_auto = buildTyServerArgs("/tmp/m.gguf", 18081, 0);
    assert(args_auto.contains("-m"));
    assert(args_auto.contains("--port"));
    assert(args_auto.contains("18081"));
    assert(args_auto.contains("-np"));
    assert(args_auto.contains("1"));
    assert(!args_auto.contains("-t"));

    const QStringList args_th = buildTyServerArgs("/tmp/m.gguf", 99999, 8);
    assert(args_th.contains("65535"));
    assert(args_th.contains("-t"));
    assert(args_th.contains("8"));
    assert(args_th.contains("-np"));

    // Idle unload & llama-server /slots inspection helpers
    using shadowbar::floating_ui::parseLlamaSlotsBusy;
    using shadowbar::floating_ui::shouldUnloadIdleTyModel;
    using shadowbar::floating_ui::tySlotsEndpoint;
    assert(tySlotsEndpoint(18081) == "http://127.0.0.1:18081/slots");
    assert(parseLlamaSlotsBusy(R"([{"id":0,"is_processing":true}])"));
    assert(parseLlamaSlotsBusy(R"([{"id":0,"state":2}])"));
    assert(!parseLlamaSlotsBusy(R"([{"id":0,"is_processing":false,"state":0}])"));
    assert(!parseLlamaSlotsBusy(R"(invalid json)"));
    assert(!shouldUnloadIdleTyModel(false, 300, 999999, 0));
    assert(!shouldUnloadIdleTyModel(true, 0, 999999, 0));
    assert(!shouldUnloadIdleTyModel(true, 300, 400000, 1));
    assert(!shouldUnloadIdleTyModel(true, 300, 299999, 0));
    assert(shouldUnloadIdleTyModel(true, 300, 300000, 0));

    shadowbar::ShadowConfig cfg;
    cfg.hymt_port = 18085;
    cfg.hymt_model_2bit_path = "/opt/models/custom2.gguf";
    assert(resolvedTyModelPath(cfg, "2bit") == "/opt/models/custom2.gguf");
    assert(resolvedTyModelPath(cfg, "1.25bit") == "/opt/models/custom2.gguf");
    cfg.hymt_model_2bit_path.clear();
    assert(resolvedTyModelPath(cfg, "2bit").endsWith("/Hy-MT2-1.8B-2Bit.gguf"));

    assert(tyModelSpec("2bit").preset_label == "混元 Hy-MT2 (2bit)");
    assert(tyModelSpec("1.25bit").preset_label == "混元 Hy-MT2 (2bit)");
    assert(tyModelSpec("custom").preset_label == "混元 Hy-MT2 (自定义)");

    upsertTyPreset(cfg, "2bit", true, "en");
    assert(cfg.active_preset == "ty_2bit");
    const shadowbar::Preset *p2 = cfg.findPreset("ty_2bit");
    assert(p2 != nullptr);
    assert(p2->endpoint == "http://127.0.0.1:18085/v1/chat/completions");
    assert(p2->model == "hy-mt2-1.8b-2bit");
    assert(p2->system_prompt.empty());
    assert(inferTyVariantForPreset(*p2, 18085) == "2bit");
    assert(inferTyVariantForPreset(*p2, 18081).isEmpty());

    shadowbar::Preset non_ty = *p2;
    non_ty.model = "gpt-4o-mini";
    assert(inferTyVariantForPreset(non_ty, 18085).isEmpty());

    const TyServerLogSignal sig_none = inspectTyServerLogLine(
        "warning: no usable GPU found, --gpu-layers option will be ignored");
    assert(sig_none.no_vulkan_device);
    assert(!sig_none.vulkan_device_found);
    assert(!sig_none.has_layer_offload);

    const TyServerLogSignal sig_zero = inspectTyServerLogLine(
        "ggml_vulkan: Found 0 Vulkan devices:");
    assert(sig_zero.no_vulkan_device);
    assert(!sig_zero.vulkan_device_found);

    const TyServerLogSignal sig_dev = inspectTyServerLogLine(
        "0.00.054 I cmn common_param:   - Vulkan0 : AMD Radeon 880M Graphics (RADV STRIX1)");
    assert(sig_dev.vulkan_device_found);
    assert(!sig_dev.no_vulkan_device);

    const TyServerLogSignal sig_partial = inspectTyServerLogLine(
        "0.00.367 I load_tensors: offloaded 12/33 layers to GPU");
    assert(sig_partial.has_layer_offload);
    assert(sig_partial.offloaded_layers == 12);
    assert(sig_partial.total_layers == 33);

    const TyServerLogSignal sig_full = inspectTyServerLogLine(
        "0.00.367 I load_tensors: offloaded 33/33 layers to GPU");
    assert(sig_full.has_layer_offload);
    assert(sig_full.offloaded_layers == 33);
    assert(sig_full.total_layers == 33);

    const TyServerLogSignal sig_arch = inspectTyServerLogLine(
        "error loading model: unknown model architecture: 'hunyuan-dense'");
    assert(sig_arch.unsupported_model_format);

    const TyServerLogSignal sig_tensor = inspectTyServerLogLine(
        "llama_model_load: error loading model: unknown tensor type 44");
    assert(sig_tensor.unsupported_model_format);

    // Clipboard monitor avoidance tests
    assert(classifyAvoidedMimeTypes({}) == ClipboardAvoidReason::Empty);
    assert(classifyAvoidedMimeTypes({"text/plain", "x-kde-passwordManagerHint"}) ==
           ClipboardAvoidReason::Sensitive);
    assert(classifyAvoidedMimeTypes({"x-kde-lockscreen", "text/plain"}) ==
           ClipboardAvoidReason::Sensitive);
    assert(classifyAvoidedMimeTypes({"text/uri-list", "text/plain"}) ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedMimeTypes({"x-special/gnome-copied-files", "text/plain"}) ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedMimeTypes({"application/x-kde-cutselection", "text/plain"}) ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedMimeTypes({"text/x-moz-url", "text/plain"}) ==
           ClipboardAvoidReason::UrlOrLink);
    assert(classifyAvoidedMimeTypes({"image/png"}) ==
           ClipboardAvoidReason::BinaryOrNonText);
    assert(classifyAvoidedMimeTypes({"text/plain;charset=utf-8", "image/png"}) ==
           ClipboardAvoidReason::None);

    assert(classifyAvoidedClipboardText("   \n  ") ==
           ClipboardAvoidReason::Empty);
    assert(classifyAvoidedClipboardText("file:///home/user/report.pdf") ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedClipboardText("copy\nfile:///tmp/a.txt\nfile:///tmp/b.txt") ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedClipboardText("/home/user/projects/fcitx5-shadowbar/CMakeLists.txt") ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedClipboardText("~/Documents/notes.md") ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedClipboardText("./build/shadowbar-float") ==
           ClipboardAvoidReason::FileOrPath);
    assert(classifyAvoidedClipboardText("C:\\Users\\demo\\file.txt") ==
           ClipboardAvoidReason::FileOrPath);

    assert(classifyAvoidedClipboardText("https://example.com/docs?q=1#top") ==
           ClipboardAvoidReason::UrlOrLink);
    assert(classifyAvoidedClipboardText("[ShadowBar Docs](https://example.com/guide)") ==
           ClipboardAvoidReason::UrlOrLink);
    assert(classifyAvoidedClipboardText("www.example.com/release") ==
           ClipboardAvoidReason::UrlOrLink);
    assert(classifyAvoidedClipboardText("docs.example.org/api") ==
           ClipboardAvoidReason::UrlOrLink);

    // Normal prose sentences mentioning links, versions, or titles must still translate
    assert(classifyAvoidedClipboardText("Read https://example.com for details.") ==
           ClipboardAvoidReason::None);
    assert(classifyAvoidedClipboardText("Hello v1.2 release notes") ==
           ClipboardAvoidReason::None);
    assert(classifyAvoidedClipboardText("Dr. Smith met Prof. Lee.") ==
           ClipboardAvoidReason::None);
    assert(classifyAvoidedClipboardText("请翻译这段普通中文文本。") ==
           ClipboardAvoidReason::None);
    assert(!clipboardAvoidReasonText(ClipboardAvoidReason::FileOrPath).isEmpty());
    assert(!clipboardAvoidReasonText(ClipboardAvoidReason::UrlOrLink).isEmpty());
    assert(clipboardAvoidReasonText(ClipboardAvoidReason::None).isEmpty());

    // Popup-only clipboard monitor subscription lifecycle (no background listeners when disarmed)
    {
        shadowbar::floating_ui::ClipboardMonitor monitor;
        assert(!monitor.isWatchEnabled());
        assert(!monitor.hasActiveBackgroundWatch());
        monitor.setWatchEnabled(true);
        assert(monitor.isWatchEnabled());
        assert(monitor.hasActiveBackgroundWatch());
        monitor.setWatchEnabled(false);
        assert(!monitor.isWatchEnabled());
        assert(!monitor.hasActiveBackgroundWatch());
    }

    // ZhEnvFixer pure planners & checkers tests
    assert(detectDistroFamily("ID=arch\nNAME=\"Arch Linux\"\n") ==
           DistroFamily::Arch);
    assert(detectDistroFamily("ID=ubuntu\nID_LIKE=debian\n") ==
           DistroFamily::DebianUbuntu);
    assert(detectDistroFamily("ID=fedora\n") == DistroFamily::FedoraRhel);
    assert(detectDistroFamily("ID=\"opensuse-tumbleweed\"\n") ==
           DistroFamily::OpenSuse);
    assert(detectDistroFamily("ID=alpine\n") == DistroFamily::Unknown);

    const QStringList arch_pkgs = requiredPackagesForDistro(DistroFamily::Arch);
    assert(arch_pkgs.contains("fcitx5-chinese-addons"));
    assert(arch_pkgs.contains("noto-fonts-cjk"));
    assert(missingPackagesFromOutput(
               DistroFamily::Arch, "fcitx5\nnoto-fonts\n", arch_pkgs)
               .contains("fcitx5-chinese-addons"));
    assert(missingPackagesFromOutput(
               DistroFamily::DebianUbuntu,
               "fcitx5:amd64\nfcitx5-chinese-addons:all\n",
               {"fcitx5", "fcitx5-chinese-addons", "im-config"}) ==
           QStringList({"im-config"}));

    assert(hasZhCnLocale("C\nen_US.utf8\nzh_CN.utf8\n"));
    assert(hasZhCnLocale("C.UTF-8\nzh_CN.UTF-8\n"));
    assert(!hasZhCnLocale("C\nen_US.utf8\nPOSIX\n"));

    assert(!isMonospaceFontChineseFriendly("Noto Sans Mono CJK KR",
                                           "Noto Sans Mono CJK KR"));
    assert(!isMonospaceFontChineseFriendly("Noto Sans Mono",
                                           "Noto Sans Mono CJK JP"));
    assert(isMonospaceFontChineseFriendly("Noto Sans Mono",
                                          "Noto Sans Mono CJK SC"));
    assert(isMonospaceFontChineseFriendly("JetBrains Mono",
                                          "WenQuanYi Micro Hei Mono"));

    const QString fc_xml = generateFontconfigXml();
    assert(fc_xml.contains("Noto Sans Mono CJK SC"));
    assert(fc_xml.contains("<string>monospace</string>"));
    {
        QXmlStreamReader xr(fc_xml);
        while (!xr.atEnd()) {
            xr.readNext();
        }
        assert(!xr.hasError());
    }

    // Empty Fcitx5 profile -> full keyboard-us + pinyin + shadowbar
    const QString prof_empty = mergeFcitx5ProfileIni("");
    assert(prof_empty.contains("DefaultIM=pinyin"));
    assert(prof_empty.contains("Name=keyboard-us"));
    assert(prof_empty.contains("Name=pinyin"));
    assert(prof_empty.contains("Name=shadowbar"));

    // Keyboard-only profile -> switches DefaultIM=pinyin & adds pinyin + shadowbar
    const QString prof_kb_only = mergeFcitx5ProfileIni(
        "[Groups/0]\nName=Default\nDefault Layout=us\nDefaultIM=keyboard-us\n\n"
        "[Groups/0/Items/0]\nName=keyboard-us\n\n[GroupOrder]\n0=Default\n");
    assert(prof_kb_only.contains("DefaultIM=pinyin"));
    assert(prof_kb_only.contains("Name=pinyin"));
    assert(prof_kb_only.contains("Name=shadowbar"));

    // Existing Rime + secondary Group 1 -> preserves DefaultIM=rime & Group 1
    const QString prof_rime = mergeFcitx5ProfileIni(
        "[Groups/0]\nName=默认\nDefault Layout=us\nDefaultIM=rime\n\n"
        "[Groups/0/Items/0]\nName=keyboard-us\n\n"
        "[Groups/0/Items/1]\nName=rime\n\n"
        "[Groups/1]\nName=Work\nDefault Layout=us\nDefaultIM=keyboard-us\n\n"
        "[Groups/1/Items/0]\nName=keyboard-us\n\n"
        "[GroupOrder]\n0=默认\n1=Work\n");
    assert(prof_rime.contains("DefaultIM=rime"));
    assert(prof_rime.contains("Name=rime"));
    assert(prof_rime.contains("Name=shadowbar"));
    assert(prof_rime.contains("[Groups/1]"));
    assert(!prof_rime.contains("[Groups/0/Items/2]\nName=pinyin"));

    // Environment generation & idempotent block upsert
    ImeEnvPlanOptions env_opts;
    env_opts.include_zh_locale = true;
    env_opts.addon_dirs = "/tmp/addon1:/usr/lib/fcitx5";
    const QString envd = generateEnvironmentDContent(env_opts);
    assert(envd.contains("QT_IM_MODULES=wayland;fcitx"));
    assert(envd.contains("QT_IM_MODULE=fcitx"));
    assert(envd.contains("GTK_IM_MODULE=fcitx"));
    assert(envd.contains("XMODIFIERS=@im=fcitx"));
    assert(envd.contains("FCITX_ADDON_DIRS=/tmp/addon1:/usr/lib/fcitx5"));
    assert(envd.contains("LANG=zh_CN.UTF-8"));

    const QString xprof_1 = upsertManagedBlock(
        "export FOO=bar\n",
        "# >>> shadowbar-zh-env >>>",
        "# <<< shadowbar-zh-env <<<",
        generateXprofileExportBlock(env_opts));
    assert(xprof_1.contains("export FOO=bar"));
    assert(xprof_1.contains("export XMODIFIERS=\"@im=fcitx\""));
    const QString xprof_2 = upsertManagedBlock(
        xprof_1,
        "# >>> shadowbar-zh-env >>>",
        "# <<< shadowbar-zh-env <<<",
        "export UPDATED=1\n");
    assert(xprof_2.contains("export FOO=bar"));
    assert(xprof_2.contains("export UPDATED=1"));
    assert(!xprof_2.contains("export XMODIFIERS=\"@im=fcitx\""));

    const QString priv_arch = buildPrivilegedSetupScript(
        DistroFamily::Arch, {"fcitx5", "noto-fonts-cjk"}, true, true);
    assert(priv_arch.contains("pacman -Sy --needed --noconfirm"));
    assert(priv_arch.contains("locale-gen zh_CN.UTF-8"));
    assert(priv_arch.contains("localectl set-locale LANG=zh_CN.UTF-8"));

    const QString priv_deb = buildPrivilegedSetupScript(
        DistroFamily::DebianUbuntu, {"fcitx5"}, false, false);
    assert(priv_deb.contains("apt-get install -y"));
    assert(!priv_deb.contains("locale-gen"));

    // Isolated temp XDG_CONFIG_HOME inspection check
    {
        QTemporaryDir tmp_cfg;
        assert(tmp_cfg.isValid());
        const ZhEnvDiagReport empty_rep =
            ZhEnvFixer::inspectEnvironment(tmp_cfg.path());
        assert(!empty_rep.profile_ok);
        assert(!empty_rep.env_ok);
        assert(empty_rep.items.size() == 4);

        QDir(tmp_cfg.path()).mkpath("fcitx5");
        QFile pf(tmp_cfg.path() + "/fcitx5/profile");
        assert(pf.open(QIODevice::WriteOnly | QIODevice::Text));
        pf.write(prof_empty.toUtf8());
        pf.close();
        const ZhEnvDiagReport prof_rep =
            ZhEnvFixer::inspectEnvironment(tmp_cfg.path());
        assert(prof_rep.profile_ok);
    }

    // System theme following & solid opaque popup color checks
    {
        QPalette dark_pal;
        dark_pal.setColor(QPalette::Window, QColor(24, 28, 36));
        dark_pal.setColor(QPalette::Base, QColor(18, 21, 28));
        dark_pal.setColor(QPalette::WindowText, QColor(235, 240, 248));
        dark_pal.setColor(QPalette::Highlight, QColor(59, 130, 246));
        const ThemeTokens dark_t = resolveThemeTokens(dark_pal, true);
        assert(dark_t.dark);
        assert(dark_t.popup_bg.alpha() == 255);
        assert(dark_t.popup_border.alpha() == 255);
        assert(dark_t.popup_hover.alpha() == 255);
        assert(dark_t.surface.red() < 50);

        QPalette light_pal;
        light_pal.setColor(QPalette::Window, QColor(245, 247, 250));
        light_pal.setColor(QPalette::Base, QColor(255, 255, 255));
        light_pal.setColor(QPalette::WindowText, QColor(20, 24, 31));
        light_pal.setColor(QPalette::Highlight, QColor(250, 204, 21));
        const ThemeTokens light_t = resolveThemeTokens(light_pal, false);
        assert(!light_t.dark);
        assert(light_t.popup_bg.alpha() == 255);
        assert(light_t.popup_border.alpha() == 255);
        assert(light_t.popup_hover.alpha() == 255);
        // Bright yellow accent automatically selects dark readable ink.
        assert(light_t.accent_text.lightness() < 80);
    }

    // API wake gateway tests: non-waking probes, wake-on-API-request, and SSE streaming proxy
    {
        const int proxy_port = TyApiWakeProxy::pickFreeLoopbackPort();
        const int backend_port = TyApiWakeProxy::pickFreeLoopbackPort();
        assert(proxy_port > 0 && backend_port > 0 && proxy_port != backend_port);

        // Start mock backend server thread (accepts up to 2 requests: /v1/chat/completions & /health)
        std::atomic<bool> backend_stop{false};
        int backend_listen = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        assert(backend_listen >= 0);
        int yes = 1;
        ::setsockopt(backend_listen, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        sockaddr_in baddr{};
        baddr.sin_family = AF_INET;
        baddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        baddr.sin_port = htons(static_cast<uint16_t>(backend_port));
        assert(::bind(backend_listen, reinterpret_cast<sockaddr *>(&baddr),
                      sizeof(baddr)) == 0);
        assert(::listen(backend_listen, 16) == 0);

        std::thread backend_thread([&]() {
            while (!backend_stop.load()) {
                int cli = ::accept(backend_listen, nullptr, nullptr);
                if (cli < 0) {
                    break;
                }
                char buf[4096];
                std::string raw;
                while (raw.find("\r\n\r\n") == std::string::npos) {
                    ssize_t n = ::recv(cli, buf, sizeof(buf), 0);
                    if (n <= 0) break;
                    raw.append(buf, static_cast<size_t>(n));
                }
                std::string body_out;
                std::string ctype = "application/json";
                if (raw.rfind("GET /health", 0) == 0) {
                    body_out = R"({"status":"ok"})";
                } else if (raw.rfind("POST /v1/chat/completions", 0) == 0) {
                    ctype = "text/event-stream";
                    body_out =
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Awake \"}}]}\n\n"
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"API\"}}]}\n\n"
                        "data: [DONE]\n\n";
                } else {
                    body_out = R"({"ok":true})";
                }
                std::string resp =
                    "HTTP/1.1 200 OK\r\nContent-Type: " + ctype +
                    "\r\nContent-Length: " + std::to_string(body_out.size()) +
                    "\r\nConnection: close\r\n\r\n" + body_out;
                ::send(cli, resp.data(), resp.size(), MSG_NOSIGNAL);
                ::close(cli);
            }
        });

        TyApiWakeProxy proxy;
        std::atomic<int> wake_calls{0};
        std::atomic<int> activity_events{0};
        assert(proxy.start(
            proxy_port,
            [&]() {
                ++wake_calls;
                std::thread([&]() {
                    proxy.updateBackendState({
                        .status = TyProxyBackendState::Status::Waking,
                        .backend_port = backend_port,
                        .model_id = "hy-mt2-1.8b-2bit",
                    });
                    std::this_thread::sleep_for(std::chrono::milliseconds(40));
                    proxy.updateBackendState({
                        .status = TyProxyBackendState::Status::Ready,
                        .backend_port = backend_port,
                        .model_id = "hy-mt2-1.8b-2bit",
                    });
                }).detach();
            },
            [&](bool, bool) { ++activity_events; }));

        std::atomic<bool> cancel{false};
        // 1) /health while sleeping -> 503 without waking
        {
            shadowbar::HttpRequest req;
            req.method = "GET";
            req.url = "http://127.0.0.1:" + std::to_string(proxy_port) + "/health";
            req.timeout_ms = 2000;
            const auto r = shadowbar::curlHttpTransport(req, cancel, {});
            assert(r.status_code == 503);
            assert(r.body.find("sleeping") != std::string::npos);
            assert(wake_calls.load() == 0);
        }

        // 2) /slots & /v1/models while sleeping -> 200 without waking
        {
            shadowbar::HttpRequest req;
            req.method = "GET";
            req.url = "http://127.0.0.1:" + std::to_string(proxy_port) + "/v1/models";
            req.timeout_ms = 2000;
            const auto r = shadowbar::curlHttpTransport(req, cancel, {});
            assert(r.status_code == 200);
            assert(r.body.find("hy-mt2-1.8b-2bit") != std::string::npos);
            assert(wake_calls.load() == 0);
        }

        // 3) POST /v1/chat/completions while sleeping -> triggers wake and streams SSE response
        {
            shadowbar::HttpRequest req;
            req.method = "POST";
            req.url = "http://127.0.0.1:" + std::to_string(proxy_port) +
                      "/v1/chat/completions";
            req.headers = {{"Content-Type", "application/json"}};
            req.body = R"({"model":"hy-mt2-1.8b-2bit","stream":true,"messages":[{"role":"user","content":"hi"}]})";
            req.timeout_ms = 5000;
            std::string streamed;
            const auto r = shadowbar::curlHttpTransport(
                req, cancel,
                [&](std::string_view chunk) { streamed.append(chunk); });
            assert(r.status_code == 200);
            assert(wake_calls.load() == 1);
            assert(streamed.find("Awake ") != std::string::npos);
            assert(streamed.find("[DONE]") != std::string::npos);
            assert(activity_events.load() >= 2);
            assert(proxy.lastActivityAgeMs() >= 0);
            assert(proxy.activeRequestCount() == 0);
        }

        // 4) Go back to sleep, then wake via explicit POST /wake
        proxy.updateBackendState({
            .status = TyProxyBackendState::Status::Sleeping,
            .backend_port = 0,
            .model_id = "hy-mt2-1.8b-2bit",
        });
        {
            shadowbar::HttpRequest req;
            req.method = "POST";
            req.url = "http://127.0.0.1:" + std::to_string(proxy_port) + "/wake";
            req.timeout_ms = 5000;
            const auto r = shadowbar::curlHttpTransport(req, cancel, {});
            assert(r.status_code == 200);
            assert(r.body.find("awake") != std::string::npos);
            assert(wake_calls.load() == 2);
        }

        // 5) /health when awake relays 200 from backend
        {
            shadowbar::HttpRequest req;
            req.method = "GET";
            req.url = "http://127.0.0.1:" + std::to_string(proxy_port) + "/health";
            req.timeout_ms = 2000;
            const auto r = shadowbar::curlHttpTransport(req, cancel, {});
            assert(r.status_code == 200);
            assert(r.body.find("ok") != std::string::npos);
        }

        proxy.stop();
        backend_stop.store(true);
        ::shutdown(backend_listen, SHUT_RDWR);
        ::close(backend_listen);
        backend_thread.join();
    }

    std::cout << "All floating UI helper tests passed!\n";
    return 0;
}
