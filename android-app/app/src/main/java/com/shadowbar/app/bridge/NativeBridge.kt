package com.shadowbar.app.bridge

import org.json.JSONArray
import org.json.JSONObject

data class HardwareInfo(
    val neon: Boolean = false,
    val dotprod: Boolean = false,
    val i8mm: Boolean = false,
    val perfCores: Int = 4,
    val totalCores: Int = 8,
    val isaMode: String = "auto",
    val vulkanAvailable: Boolean = false,
    val vulkanDevice: String = "none",
    val vulkanApi: String = "",
    val memTotalMb: Double = 0.0,
    val memAvailMb: Double = 0.0,
    val thermalC: Double = -1.0
)

data class LanguageItem(
    val code: String,
    val shortLabel: String,
    val zhName: String,
    val enName: String
)

data class GenerationResult(
    val ok: Boolean,
    val backend: String,
    val text: String,
    val error: String,
    val promptTokens: Int,
    val cachedTokens: Int,
    val completionTokens: Int,
    val prefillMs: Double,
    val decodeMs: Double,
    val tokPerSec: Double
)

object NativeBridge {
    init {
        System.loadLibrary("shadowbar_android")
    }

    fun interface StreamCallback {
        fun onTokenUtf8(bytes: ByteArray)
    }

    fun interface WakeListener {
        fun onWakeRequested(): Boolean
    }

    private external fun nativeProbeHardware(): String
    private external fun nativeLoadCpuEnginePath(
        path: String,
        displayName: String,
        ctxLen: Int,
        threads: Int,
        slots: Int
    ): Boolean

    private external fun nativeLoadCpuEngineFd(
        fd: Int,
        displayName: String,
        ctxLen: Int,
        threads: Int,
        slots: Int
    ): Boolean

    private external fun nativeUnloadCpuEngine()
    private external fun nativeLoadVulkanEnginePath(
        path: String,
        displayName: String,
        ctxLen: Int,
        threads: Int,
        gpuLayers: Int,
        autoFallbackCpu: Boolean
    ): Boolean

    private external fun nativeLoadVulkanEngineFd(
        fd: Int,
        displayName: String,
        ctxLen: Int,
        threads: Int,
        gpuLayers: Int,
        autoFallbackCpu: Boolean
    ): Boolean

    private external fun nativeUnloadVulkanEngine()
    private external fun nativeSetPreferredBackend(mode: String)
    private external fun nativeSetCpuIsa(mode: String)
    private external fun nativeLastError(): String
    private external fun nativeStartGateway(
        host: String,
        port: Int,
        bearerToken: String,
        wakeListener: WakeListener?
    ): Boolean

    private external fun nativeStopGateway()
    private external fun nativeGatewayStatusJson(): String
    private external fun nativeGenerateChatStream(
        messagesJsonUtf8: ByteArray,
        backendOverride: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float,
        streamCallback: StreamCallback?
    ): ByteArray

    private external fun nativeSupportedLanguagesJson(): String
    private external fun nativeProtectMarkdown(textUtf8: ByteArray): ByteArray
    private external fun nativeRestoreMarkdown(
        textUtf8: ByteArray,
        placeholdersJsonUtf8: ByteArray
    ): ByteArray

    private external fun nativeSplitScrollChunks(
        textUtf8: ByteArray,
        maxUnits: Int,
        maxTokens: Int
    ): ByteArray

    fun probeHardware(): HardwareInfo {
        val j = JSONObject(nativeProbeHardware())
        val cpu = j.getJSONObject("cpu")
        val vk = j.getJSONObject("vulkan")
        val sys = j.getJSONObject("system")
        return HardwareInfo(
            neon = cpu.optBoolean("neon", false),
            dotprod = cpu.optBoolean("dotprod", false),
            i8mm = cpu.optBoolean("i8mm", false),
            perfCores = cpu.optInt("perf_cores", 4),
            totalCores = cpu.optInt("total_cores", 8),
            isaMode = cpu.optString("isa_mode", "auto"),
            vulkanAvailable = vk.optBoolean("available", false),
            vulkanDevice = vk.optString("device_name", "none"),
            vulkanApi = vk.optString("api_version", ""),
            memTotalMb = sys.optDouble("mem_total_mb", 0.0),
            memAvailMb = sys.optDouble("mem_available_mb", 0.0),
            thermalC = sys.optDouble("thermal_celsius", -1.0)
        )
    }

    fun loadCpuEnginePath(path: String, name: String, ctx: Int, threads: Int, slots: Int): Boolean =
        nativeLoadCpuEnginePath(path, name, ctx, threads, slots)

    fun loadCpuEngineFd(fd: Int, name: String, ctx: Int, threads: Int, slots: Int): Boolean =
        nativeLoadCpuEngineFd(fd, name, ctx, threads, slots)

    fun unloadCpuEngine() = nativeUnloadCpuEngine()

    fun loadVulkanEnginePath(
        path: String,
        name: String,
        ctx: Int,
        threads: Int,
        gpuLayers: Int,
        autoFallbackCpu: Boolean = true
    ): Boolean = nativeLoadVulkanEnginePath(path, name, ctx, threads, gpuLayers, autoFallbackCpu)

    fun loadVulkanEngineFd(
        fd: Int,
        name: String,
        ctx: Int,
        threads: Int,
        gpuLayers: Int,
        autoFallbackCpu: Boolean = true
    ): Boolean = nativeLoadVulkanEngineFd(fd, name, ctx, threads, gpuLayers, autoFallbackCpu)

    fun unloadVulkanEngine() = nativeUnloadVulkanEngine()

    fun setPreferredBackend(mode: String) = nativeSetPreferredBackend(mode)

    fun setCpuIsa(mode: String) = nativeSetCpuIsa(mode)

    fun lastError(): String = nativeLastError()

    fun startGateway(host: String, port: Int, bearerToken: String, wakeListener: WakeListener?): Boolean =
        nativeStartGateway(host, port, bearerToken, wakeListener)

    fun stopGateway() = nativeStopGateway()

    fun gatewayStatus(): JSONObject = JSONObject(nativeGatewayStatusJson())

    fun generateChatStream(
        messages: List<Pair<String, String>>,
        backendOverride: String = "",
        maxTokens: Int = 512,
        temperature: Float = 0.7f,
        topP: Float = 0.8f,
        topK: Int = 20,
        repeatPenalty: Float = 1.05f,
        onPiece: (String) -> Unit
    ): GenerationResult {
        val arr = JSONArray()
        for ((role, content) in messages) {
            arr.put(JSONObject().put("role", role).put("content", content))
        }
        val raw = nativeGenerateChatStream(
            arr.toString().encodeToByteArray(),
            backendOverride,
            maxTokens,
            temperature,
            topP,
            topK,
            repeatPenalty,
            StreamCallback { bytes -> onPiece(bytes.decodeToString()) }
        )
        val res = JSONObject(raw.decodeToString())
        return GenerationResult(
            ok = res.optBoolean("ok", false),
            backend = res.optString("backend", ""),
            text = res.optString("text", ""),
            error = res.optString("error", ""),
            promptTokens = res.optInt("prompt_tokens", 0),
            cachedTokens = res.optInt("cached_tokens", 0),
            completionTokens = res.optInt("completion_tokens", 0),
            prefillMs = res.optDouble("prefill_ms", 0.0),
            decodeMs = res.optDouble("decode_ms", 0.0),
            tokPerSec = res.optDouble("tok_per_s", 0.0)
        )
    }

    fun supportedLanguages(): List<LanguageItem> {
        val arr = JSONArray(nativeSupportedLanguagesJson())
        val out = ArrayList<LanguageItem>(arr.length() + 1)
        out.add(LanguageItem("auto", "自动", "自动识别", "Auto"))
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            out.add(
                LanguageItem(
                    code = o.getString("code"),
                    shortLabel = o.getString("short"),
                    zhName = o.getString("zh"),
                    enName = o.getString("en")
                )
            )
        }
        return out
    }

    fun protectMarkdown(text: String): Pair<String, String> {
        val j = JSONObject(nativeProtectMarkdown(text.encodeToByteArray()).decodeToString())
        return j.getString("masked") to j.getJSONArray("placeholders").toString()
    }

    fun restoreMarkdown(text: String, placeholdersJson: String): String =
        nativeRestoreMarkdown(text.encodeToByteArray(), placeholdersJson.encodeToByteArray())
            .decodeToString()

    fun splitScrollChunks(text: String, maxUnits: Int = 500, maxTokens: Int = 512): List<String> {
        val arr = JSONArray(
            nativeSplitScrollChunks(text.encodeToByteArray(), maxUnits, maxTokens).decodeToString()
        )
        return List(arr.length()) { idx -> arr.getString(idx) }
    }
}
