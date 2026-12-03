package com.shadowbar.app.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.provider.OpenableColumns
import com.shadowbar.app.MainActivity
import com.shadowbar.app.bridge.GenerationResult
import com.shadowbar.app.bridge.HardwareInfo
import com.shadowbar.app.bridge.LanguageItem
import com.shadowbar.app.bridge.NativeBridge
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.UUID
import java.util.concurrent.atomic.AtomicLong

data class NodeConfig(
    val backendMode: String = "auto", // "auto" | "vulkan" | "cpu"
    val isaMode: String = "auto",     // "auto" | "i8mm" | "dotprod" | "neon" | "scalar"
    val ctxLen: Int = 1024,
    val threads: Int = 0,             // 0 = auto perf cores
    val slots: Int = 2,
    val gpuLayers: Int = 99,
    val idleUnloadSec: Int = 300,
    val lanExpose: Boolean = false,
    val port: Int = 18080,
    val bearerToken: String = ""
)

data class NodeUiState(
    val hardware: HardwareInfo = HardwareInfo(),
    val config: NodeConfig = NodeConfig(),
    val modelUri: String = "",
    val modelName: String = "未选择 GGUF 模型",
    val modelLoaded: Boolean = false,
    val activeBackend: String = "sleeping", // "vulkan" | "arm-cpu" | "vulkan-cpu-fallback" | "sleeping"
    val loadingModel: Boolean = false,
    val gatewayRunning: Boolean = false,
    val lanIp: String = "127.0.0.1",
    val thermalStatus: String = "正常",
    val rssMb: Double = -1.0,
    val lastTokPerSec: Double = 0.0,
    val lastPrefillMs: Double = 0.0,
    val requestsTotal: Long = 0,
    val slotsActive: Int = 0,
    val slotsMax: Int = 4,
    val cacheHitRate: Double = 0.0,
    val statusNote: String = "就绪"
)

object EngineCoordinator {
    private const val PREFS = "shadowbar_node_prefs"
    private lateinit var appContext: Context
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val loadLock = Any()
    private val lastActivityMs = AtomicLong(System.currentTimeMillis())

    private val _state = MutableStateFlow(NodeUiState())
    val state: StateFlow<NodeUiState> = _state.asStateFlow()

    val languages: List<LanguageItem> by lazy { NativeBridge.supportedLanguages() }

    fun init(context: Context) {
        if (::appContext.isInitialized) return
        appContext = context.applicationContext
        val prefs = appContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val savedTok = prefs.getString("bearer_token", "")?.takeIf { it.isNotBlank() }
            ?: ("sk-arm-" + UUID.randomUUID().toString().take(12))
        if (!prefs.contains("bearer_token")) {
            prefs.edit().putString("bearer_token", savedTok).apply()
        }

        val cfg = NodeConfig(
            backendMode = prefs.getString("backend_mode", "auto") ?: "auto",
            isaMode = prefs.getString("isa_mode", "auto") ?: "auto",
            ctxLen = prefs.getInt("ctx_len", 1024),
            threads = prefs.getInt("threads", 0),
            slots = prefs.getInt("slots", 2),
            gpuLayers = prefs.getInt("gpu_layers", 99),
            idleUnloadSec = prefs.getInt("idle_unload_sec", 300),
            lanExpose = prefs.getBoolean("lan_expose", false),
            port = prefs.getInt("port", 18080),
            bearerToken = savedTok
        )
        NativeBridge.setPreferredBackend(cfg.backendMode)
        NativeBridge.setCpuIsa(cfg.isaMode)
        _state.update {
            it.copy(
                config = cfg,
                modelUri = prefs.getString("model_uri", "") ?: "",
                modelName = prefs.getString("model_name", "未选择 GGUF 模型") ?: "未选择 GGUF 模型",
                lanIp = detectLanIpv4()
            )
        }

        scope.launch {
            val hw = NativeBridge.probeHardware()
            _state.update { it.copy(hardware = hw, lanIp = detectLanIpv4()) }
            val bundledPath = extractBundledModelIfPresent()
            if (bundledPath != null && _state.value.modelUri.isBlank()) {
                _state.update {
                    it.copy(
                        modelUri = "file://$bundledPath",
                        modelName = BUNDLED_MODEL_NAME
                    )
                }
            }
            if (_state.value.modelUri.isNotBlank()) {
                loadSelectedModel()
            }
        }
        registerThermalListener()
    }

    private const val BUNDLED_ASSET_PATH = "models/Hy-MT2-1.8B-2Bit.gguf"
    private const val BUNDLED_MODEL_NAME = "Hy-MT2-1.8B-2Bit.gguf"

    private fun extractBundledModelIfPresent(): String? {
        return try {
            val afd = appContext.assets.openFd(BUNDLED_ASSET_PATH)
            val expectedLen = afd.length
            afd.close()

            val outDir = File(appContext.filesDir, "models").apply { mkdirs() }
            val outFile = File(outDir, BUNDLED_MODEL_NAME)
            if (outFile.exists() && expectedLen > 0 && outFile.length() == expectedLen) {
                return outFile.absolutePath
            }
            _state.update { it.copy(loadingModel = true, statusNote = "正在解压内置 2bit 模型…") }
            appContext.assets.open(BUNDLED_ASSET_PATH).use { input ->
                FileOutputStream(outFile).use { output ->
                    val buf = ByteArray(4 * 1024 * 1024)
                    var copied = 0L
                    var lastPct = -1
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                        copied += n
                        if (expectedLen > 0) {
                            val pct = ((copied * 100L) / expectedLen).toInt().coerceIn(0, 100)
                            if (pct != lastPct && pct % 10 == 0) {
                                lastPct = pct
                                _state.update { it.copy(statusNote = "正在解压内置 2bit 模型… $pct%") }
                            }
                        }
                    }
                }
            }
            outFile.absolutePath
        } catch (_: Throwable) {
            null
        }
    }

    fun selectBundledModel() {
        scope.launch {
            val bundledPath = extractBundledModelIfPresent() ?: return@launch
            appContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
                .putString("model_uri", "file://$bundledPath")
                .putString("model_name", BUNDLED_MODEL_NAME)
                .apply()
            _state.update {
                it.copy(
                    modelUri = "file://$bundledPath",
                    modelName = BUNDLED_MODEL_NAME
                )
            }
            loadSelectedModel()
        }
    }

    private fun registerThermalListener() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val pm = appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
        pm.addThermalStatusListener { status ->
            val label = when (status) {
                PowerManager.THERMAL_STATUS_NONE -> "正常"
                PowerManager.THERMAL_STATUS_LIGHT -> "微温"
                PowerManager.THERMAL_STATUS_MODERATE -> "温热"
                PowerManager.THERMAL_STATUS_SEVERE -> "降频保护"
                PowerManager.THERMAL_STATUS_CRITICAL,
                PowerManager.THERMAL_STATUS_EMERGENCY,
                PowerManager.THERMAL_STATUS_SHUTDOWN -> "过热"
                else -> "正常"
            }
            _state.update { it.copy(thermalStatus = label) }
        }
    }

    fun updateConfig(transform: (NodeConfig) -> NodeConfig) {
        val prev = _state.value.config
        val next = transform(prev)
        appContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString("backend_mode", next.backendMode)
            .putString("isa_mode", next.isaMode)
            .putInt("ctx_len", next.ctxLen)
            .putInt("threads", next.threads)
            .putInt("slots", next.slots)
            .putInt("gpu_layers", next.gpuLayers)
            .putInt("idle_unload_sec", next.idleUnloadSec)
            .putBoolean("lan_expose", next.lanExpose)
            .putInt("port", next.port)
            .putString("bearer_token", next.bearerToken)
            .apply()
        NativeBridge.setPreferredBackend(next.backendMode)
        NativeBridge.setCpuIsa(next.isaMode)
        _state.update { it.copy(config = next) }
        if ((prev.lanExpose != next.lanExpose || prev.port != next.port || prev.bearerToken != next.bearerToken) &&
            _state.value.gatewayRunning) {
            startNodeService(appContext)
        }
    }

    fun reloadModelAsync() {
        scope.launch { loadSelectedModel() }
    }

    fun selectModelUri(uri: Uri) {
        try {
            appContext.contentResolver.takePersistableUriPermission(
                uri, Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
        } catch (_: SecurityException) {
        }
        val name = queryDisplayName(uri) ?: "model.gguf"
        appContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString("model_uri", uri.toString())
            .putString("model_name", name)
            .apply()
        _state.update { it.copy(modelUri = uri.toString(), modelName = name) }
        scope.launch { loadSelectedModel() }
    }

    fun loadSelectedModel(): Boolean {
        synchronized(loadLock) {
            val st = _state.value
            val uriStr = st.modelUri
            if (uriStr.isBlank()) {
                _state.update { it.copy(statusNote = "请先选择 GGUF 模型文件") }
                return false
            }
            _state.update { it.copy(loadingModel = true, statusNote = "加载模型中…") }
            val uri = Uri.parse(uriStr)
            val cfg = st.config
            val threads = if (cfg.threads > 0) cfg.threads else st.hardware.perfCores.coerceAtLeast(2)
            NativeBridge.setPreferredBackend(cfg.backendMode)
            NativeBridge.setCpuIsa(cfg.isaMode)
            NativeBridge.unloadCpuEngine()
            NativeBridge.unloadVulkanEngine()

            return try {
                val name = st.modelName
                val isQ20cHunyuan = name.contains("hy-mt2", ignoreCase = true) ||
                    name.contains("2bit", ignoreCase = true)

                if (uriStr.startsWith("file://")) {
                    val filePath = uri.path ?: uriStr.removePrefix("file://")
                    var loaded = false
                    var note: String? = null
                    when (cfg.backendMode) {
                        "cpu" -> {
                            loaded = NativeBridge.loadCpuEnginePath(filePath, name, cfg.ctxLen, threads, cfg.slots)
                        }
                        "vulkan" -> {
                            loaded = NativeBridge.loadVulkanEnginePath(
                                filePath, name, cfg.ctxLen, threads, cfg.gpuLayers, true
                            )
                            if (!loaded && isQ20cHunyuan) {
                                loaded = NativeBridge.loadCpuEnginePath(filePath, name, cfg.ctxLen, threads, cfg.slots)
                                if (loaded) note = "Q2_0C 暂不支持 Vulkan，已自动走 ARM CPU"
                            }
                        }
                        else -> {
                            if (isQ20cHunyuan) {
                                loaded = NativeBridge.loadCpuEnginePath(filePath, name, cfg.ctxLen, threads, cfg.slots)
                            }
                            if (!loaded) {
                                loaded = NativeBridge.loadVulkanEnginePath(
                                    filePath, name, cfg.ctxLen, threads, cfg.gpuLayers, true
                                )
                            }
                        }
                    }
                    lastActivityMs.set(System.currentTimeMillis())
                    refreshStatusLocked(
                        if (loaded) (note ?: "已就绪") else "加载失败: ${NativeBridge.lastError()}"
                    )
                    return loaded
                }

                appContext.contentResolver.openFileDescriptor(uri, "r")?.use { pfd ->
                    val fd = pfd.fd
                    var loaded = false
                    var note: String? = null
                    when (cfg.backendMode) {
                        "cpu" -> {
                            loaded = NativeBridge.loadCpuEngineFd(fd, name, cfg.ctxLen, threads, cfg.slots)
                        }
                        "vulkan" -> {
                            loaded = NativeBridge.loadVulkanEngineFd(
                                fd, name, cfg.ctxLen, threads, cfg.gpuLayers, true
                            )
                            if (!loaded && isQ20cHunyuan) {
                                loaded = NativeBridge.loadCpuEngineFd(fd, name, cfg.ctxLen, threads, cfg.slots)
                                if (loaded) note = "Q2_0C 暂不支持 Vulkan，已自动走 ARM CPU"
                            }
                        }
                        else -> {
                            if (isQ20cHunyuan) {
                                loaded = NativeBridge.loadCpuEngineFd(fd, name, cfg.ctxLen, threads, cfg.slots)
                            }
                            if (!loaded) {
                                loaded = NativeBridge.loadVulkanEngineFd(
                                    fd, name, cfg.ctxLen, threads, cfg.gpuLayers, true
                                )
                            }
                        }
                    }

                    lastActivityMs.set(System.currentTimeMillis())
                    refreshStatusLocked(
                        if (loaded) (note ?: "已就绪") else "加载失败: ${NativeBridge.lastError()}"
                    )
                    loaded
                } ?: run {
                    _state.update { it.copy(loadingModel = false, statusNote = "无法读取模型文件权限") }
                    false
                }
            } catch (t: Throwable) {
                _state.update { it.copy(loadingModel = false, statusNote = t.message ?: "模型加载异常") }
                false
            }
        }
    }

    fun unloadModel(reason: String = "已休眠释放内存") {
        synchronized(loadLock) {
            NativeBridge.unloadCpuEngine()
            NativeBridge.unloadVulkanEngine()
            refreshStatusLocked(reason)
        }
    }

    fun onMemoryPressure() {
        val st = _state.value
        if (st.modelLoaded && !st.loadingModel) {
            scope.launch { unloadModel("系统内存紧张，模型已自动休眠") }
        }
    }

    fun touchActivity() {
        lastActivityMs.set(System.currentTimeMillis())
    }

    fun checkIdleUnload() {
        val st = _state.value
        val sec = st.config.idleUnloadSec
        if (sec <= 0 || !st.modelLoaded || st.loadingModel) return
        val idleMs = System.currentTimeMillis() - lastActivityMs.get()
        if (idleMs >= sec * 1000L && st.slotsActive == 0) {
            unloadModel("空闲 ${sec}s 已自动卸载权重")
        }
    }

    fun ensureModelReady(): Boolean {
        if (_state.value.modelLoaded) {
            touchActivity()
            return true
        }
        return loadSelectedModel()
    }

    fun generateStream(
        messages: List<Pair<String, String>>,
        backendOverride: String = "",
        maxTokens: Int = 512,
        temperature: Float = 0.7f,
        onPiece: (String) -> Unit
    ): GenerationResult {
        if (!ensureModelReady()) {
            return GenerationResult(
                ok = false,
                backend = _state.value.activeBackend,
                text = "",
                error = _state.value.statusNote,
                promptTokens = 0,
                cachedTokens = 0,
                completionTokens = 0,
                prefillMs = 0.0,
                decodeMs = 0.0,
                tokPerSec = 0.0
            )
        }
        val res = NativeBridge.generateChatStream(
            messages = messages,
            backendOverride = backendOverride,
            maxTokens = maxTokens,
            temperature = temperature,
            onPiece = onPiece
        )
        touchActivity()
        _state.update {
            it.copy(
                lastTokPerSec = if (res.tokPerSec > 0.0) res.tokPerSec else it.lastTokPerSec,
                lastPrefillMs = if (res.prefillMs > 0.0) res.prefillMs else it.lastPrefillMs
            )
        }
        refreshStatus()
        return res
    }

    fun startNodeService(context: Context) {
        val intent = Intent(context, NodeForegroundService::class.java).apply {
            action = NodeForegroundService.ACTION_START
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            context.startForegroundService(intent)
        } else {
            context.startService(intent)
        }
    }

    fun stopNodeService(context: Context) {
        val intent = Intent(context, NodeForegroundService::class.java).apply {
            action = NodeForegroundService.ACTION_STOP
        }
        context.startService(intent)
    }

    fun refreshStatus(noteOverride: String? = null) {
        refreshStatusLocked(noteOverride)
    }

    private fun refreshStatusLocked(noteOverride: String? = null) {
        val j = NativeBridge.gatewayStatus()
        val sys = j.optJSONObject("system")
        val eng = j.optJSONObject("engine")
        val speed = eng?.optJSONObject("speed")
        val last = speed?.optJSONObject("last")
        val rt = eng?.optJSONObject("runtime")
        val cache = eng?.optJSONObject("cache")
        val thermal = sys?.optDouble("thermal_celsius", -1.0) ?: -1.0

        _state.update { prev ->
            prev.copy(
                loadingModel = false,
                gatewayRunning = j.optBoolean("gateway_running", false),
                modelLoaded = j.optBoolean("model_loaded", false),
                activeBackend = j.optString("active_backend", "sleeping"),
                lanIp = detectLanIpv4(),
                rssMb = sys?.optDouble("rss_mb", -1.0) ?: -1.0,
                requestsTotal = j.optLong("requests_total", 0),
                lastTokPerSec = last?.optDouble("tok_per_s", prev.lastTokPerSec) ?: prev.lastTokPerSec,
                lastPrefillMs = last?.optDouble("prefill_ms", prev.lastPrefillMs) ?: prev.lastPrefillMs,
                slotsActive = rt?.optInt("slots_active", 0) ?: 0,
                slotsMax = rt?.optInt("slots_max", prev.config.slots) ?: prev.config.slots,
                cacheHitRate = cache?.optDouble("hit_rate", 0.0) ?: 0.0,
                thermalStatus = if (thermal > 0) "${thermal.toInt()}°C" else prev.thermalStatus,
                statusNote = noteOverride ?: prev.statusNote
            )
        }
    }

    private fun queryDisplayName(uri: Uri): String? {
        appContext.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) return cursor.getString(idx)
                }
            }
        return uri.lastPathSegment?.substringAfterLast('/')
    }

    fun detectLanIpv4(): String {
        return try {
            val ifaces = NetworkInterface.getNetworkInterfaces() ?: return "127.0.0.1"
            var lanFallback: String? = null
            var anyFallback: String? = null
            while (ifaces.hasMoreElements()) {
                val iface = ifaces.nextElement()
                if (!iface.isUp || iface.isLoopback) continue
                val name = iface.name.lowercase()
                val preferred = name.startsWith("wlan") || name.startsWith("ap") ||
                    name.startsWith("swlan") || name.startsWith("eth") || name.startsWith("rndis")
                val deprioritized = name.startsWith("rmnet") || name.startsWith("ccmni") ||
                    name.startsWith("pdp") || name.startsWith("tun") || name.startsWith("dummy")
                val addrs = iface.inetAddresses
                while (addrs.hasMoreElements()) {
                    val addr = addrs.nextElement()
                    if (addr is Inet4Address && !addr.isLoopbackAddress) {
                        val ip = addr.hostAddress ?: continue
                        if (preferred) return ip
                        if (!deprioritized && lanFallback == null) lanFallback = ip
                        if (anyFallback == null) anyFallback = ip
                    }
                }
            }
            lanFallback ?: anyFallback ?: "127.0.0.1"
        } catch (_: Throwable) {
            "127.0.0.1"
        }
    }
}

class NodeForegroundService : Service() {
    companion object {
        const val CHANNEL_ID = "shadowbar_node_channel"
        const val NOTIF_ID = 18080
        const val ACTION_START = "com.shadowbar.app.START_NODE"
        const val ACTION_STOP = "com.shadowbar.app.STOP_NODE"
    }

    private val svcScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var monitorJob: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        EngineCoordinator.init(this)
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            NativeBridge.stopGateway()
            EngineCoordinator.refreshStatus("节点已停止")
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }

        val st = EngineCoordinator.state.value
        val host = if (st.config.lanExpose) "0.0.0.0" else "127.0.0.1"
        val token = if (st.config.lanExpose) st.config.bearerToken else ""

        startForeground(NOTIF_ID, buildNotification("端口 :${st.config.port} 启动中…"))

        svcScope.launch {
            val ok = NativeBridge.startGateway(host, st.config.port, token) {
                EngineCoordinator.ensureModelReady()
            }
            if (!ok) {
                EngineCoordinator.refreshStatus("网关启动失败: ${NativeBridge.lastError()}")
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return@launch
            }
            EngineCoordinator.refreshStatus("节点运行中 ($host:${st.config.port})")
        }

        monitorJob?.cancel()
        monitorJob = svcScope.launch {
            while (isActive) {
                delay(2000)
                EngineCoordinator.checkIdleUnload()
                EngineCoordinator.refreshStatus()
                val cur = EngineCoordinator.state.value
                val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                val text = if (cur.modelLoaded) {
                    "${cur.activeBackend} · :${cur.config.port} · ${"%.1f".format(cur.lastTokPerSec)} tok/s"
                } else {
                    "待命唤醒中 · :${cur.config.port} (权重已释放)"
                }
                nm.notify(NOTIF_ID, buildNotification(text))
            }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        monitorJob?.cancel()
        NativeBridge.stopGateway()
        EngineCoordinator.refreshStatus("节点已停止")
        super.onDestroy()
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "ShadowBar Server 节点",
                NotificationManager.IMPORTANCE_LOW
            )
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.createNotificationChannel(ch)
        }
    }

    private fun buildNotification(content: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this, 1,
            Intent(this, NodeForegroundService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE
        )
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        return builder
            .setContentTitle("ShadowBar Node")
            .setContentText(content)
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentIntent(openIntent)
            .addAction(
                Notification.Action.Builder(null, "停止节点", stopIntent).build()
            )
            .setOngoing(true)
            .build()
    }
}
