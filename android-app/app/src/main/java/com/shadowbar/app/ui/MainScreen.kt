package com.shadowbar.app.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.shadowbar.app.bridge.LanguageItem
import com.shadowbar.app.bridge.NativeBridge
import com.shadowbar.app.service.EngineCoordinator
import com.shadowbar.app.service.NodeUiState
import com.shadowbar.app.ui.theme.LocalShadowPalette
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private enum class AppTab(val label: String) {
    Translate("译"),
    Infer("推"),
    Node("节")
}

private data class ChatEntry(
    val role: String,
    val content: String,
    val meta: String = ""
)

private val Presets = listOf(
    "自然" to "Translate into natural, idiomatic target language. Output ONLY the translation.",
    "直译" to "Translate literally and faithfully. Output ONLY the translation.",
    "职场" to "Translate in concise professional tone. Output ONLY the translation.",
    "学术" to "Translate in formal academic style. Output ONLY the translation."
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen() {
    val p = LocalShadowPalette.current
    val ctx = LocalContext.current
    val state by EngineCoordinator.state.collectAsState()
    var activeTab by remember { mutableStateOf(AppTab.Translate) }
    var showSettings by remember { mutableStateOf(false) }

    val modelPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) {
            EngineCoordinator.selectModelUri(uri)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(p.bg)
            .statusBarsPadding()
            .imePadding()
            .padding(horizontal = 16.dp, vertical = 10.dp)
    ) {
        TopMinimalBar(
            activeTab = activeTab,
            onSelectTab = { activeTab = it },
            state = state,
            onOpenSettings = { showSettings = true }
        )
        Spacer(Modifier.height(12.dp))

        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            when (activeTab) {
                AppTab.Translate -> TranslateView(
                    state = state,
                    onPickModel = { modelPicker.launch(arrayOf("*/*")) }
                )
                AppTab.Infer -> InferView(
                    state = state,
                    onPickModel = { modelPicker.launch(arrayOf("*/*")) }
                )
                AppTab.Node -> NodeView(
                    state = state,
                    onPickModel = { modelPicker.launch(arrayOf("*/*")) },
                    onStartNode = { EngineCoordinator.startNodeService(ctx) },
                    onStopNode = { EngineCoordinator.stopNodeService(ctx) },
                    onSleepModel = { EngineCoordinator.unloadModel("手动休眠释放内存") }
                )
            }
        }
    }

    if (showSettings) {
        ModalBottomSheet(
            onDismissRequest = { showSettings = false },
            containerColor = p.surface,
            contentColor = p.textPrimary
        ) {
            SettingsSheetContent(
                state = state,
                onPickModel = { modelPicker.launch(arrayOf("*/*")) },
                onClose = { showSettings = false }
            )
        }
    }
}

@Composable
private fun TopMinimalBar(
    activeTab: AppTab,
    onSelectTab: (AppTab) -> Unit,
    state: NodeUiState,
    onOpenSettings: () -> Unit
) {
    val p = LocalShadowPalette.current
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        // Segmented [ 译 | 推 | 节 ]
        Row(
            modifier = Modifier
                .clip(RoundedCornerShape(999.dp))
                .background(p.surface)
                .border(1.dp, p.border, RoundedCornerShape(999.dp))
                .padding(3.dp),
            horizontalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            AppTab.entries.forEach { tab ->
                val selected = tab == activeTab
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .background(if (selected) p.textPrimary else p.surface)
                        .clickable { onSelectTab(tab) }
                        .padding(horizontal = 16.dp, vertical = 6.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = tab.label,
                        color = if (selected) p.bg else p.textSecondary,
                        fontSize = 13.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal
                    )
                }
            }
        }

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            val dotColor = when {
                state.loadingModel -> p.warn
                state.modelLoaded -> p.ok
                else -> p.textSecondary
            }
            val tag = when {
                state.loadingModel -> "加载"
                state.activeBackend == "vulkan" -> "VK"
                state.activeBackend == "arm-cpu" -> "ARM"
                state.activeBackend == "vulkan-cpu-fallback" -> "CPU"
                else -> "休眠"
            }
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(999.dp))
                    .border(1.dp, p.border, RoundedCornerShape(999.dp))
                    .padding(horizontal = 10.dp, vertical = 5.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(dotColor)
                )
                Text(tag, color = p.textSecondary, fontSize = 12.sp)
            }

            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(999.dp))
                    .border(1.dp, p.border, RoundedCornerShape(999.dp))
                    .clickable { onOpenSettings() }
                    .padding(horizontal = 11.dp, vertical = 5.dp)
            ) {
                Text("⚙", color = p.textPrimary, fontSize = 13.sp)
            }
        }
    }
}

@Composable
private fun TranslateView(state: NodeUiState, onPickModel: () -> Unit) {
    val p = LocalShadowPalette.current
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val langs = remember { EngineCoordinator.languages }

    var srcLang by remember { mutableStateOf("auto") }
    var tgtLang by remember { mutableStateOf("en") }
    var presetIdx by remember { mutableIntStateOf(0) }
    var sourceText by remember { mutableStateOf("") }
    var resultText by remember { mutableStateOf("") }
    var metricsText by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }

    fun runTranslate(input: String = sourceText, src: String = srcLang, tgt: String = tgtLang) {
        val trimmed = input.trim()
        if (trimmed.isEmpty() || busy) return
        if (state.modelUri.isBlank()) {
            onPickModel()
            return
        }
        busy = true
        resultText = ""
        metricsText = "推理中…"
        scope.launch {
            val tgtLangInfo = langs.find { it.code == tgt }
            val tgtEn = tgtLangInfo?.enName ?: tgt
            val tgtZh = tgtLangInfo?.zhName ?: tgt
            val (masked, phJson) = withContext(Dispatchers.Default) {
                NativeBridge.protectMarkdown(trimmed)
            }
            val isHyMt = state.modelName.contains("hy-mt", ignoreCase = true)
            val messages = if (isHyMt) {
                val userPrompt = if (tgt == "zh" || tgt == "zh-TW") {
                    "将以下文本翻译为${tgtZh}，注意只需要输出翻译后的结果，不要额外解释：\n\n$masked"
                } else {
                    "Translate the following segment into $tgtEn, without additional explanation.\n\n$masked"
                }
                listOf("user" to userPrompt)
            } else {
                val sysPrompt = "${Presets[presetIdx].second} Target language: $tgtEn ($tgt)."
                listOf("system" to sysPrompt, "user" to masked)
            }
            val sb = StringBuilder()
            val res = withContext(Dispatchers.IO) {
                EngineCoordinator.generateStream(
                    messages = messages,
                    maxTokens = 512,
                    temperature = 0.2f
                ) { piece ->
                    sb.append(piece)
                    resultText = sb.toString()
                }
            }
            resultText = if (res.ok) {
                withContext(Dispatchers.Default) {
                    NativeBridge.restoreMarkdown(res.text, phJson)
                }
            } else {
                "错误: ${res.error}"
            }
            metricsText = if (res.ok) {
                "${res.backend} · ${"%.1f".format(res.tokPerSec)} tok/s"
            } else {
                ""
            }
            busy = false
        }
    }

    Column(
        modifier = Modifier.fillMaxSize(),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Language + Preset bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                LanguageChip(langs, srcLang) { srcLang = it }
                Text(
                    text = "⇄",
                    color = p.textSecondary,
                    fontSize = 15.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable {
                            if (srcLang != "auto") {
                                val tmp = srcLang
                                srcLang = tgtLang
                                tgtLang = tmp
                            }
                        }
                        .padding(horizontal = 6.dp, vertical = 4.dp)
                )
                LanguageChip(langs.filter { it.code != "auto" }, tgtLang) { tgtLang = it }
            }

            Text(
                text = Presets[presetIdx].first,
                color = p.accent,
                fontSize = 12.sp,
                modifier = Modifier
                    .clip(RoundedCornerShape(999.dp))
                    .border(1.dp, p.border, RoundedCornerShape(999.dp))
                    .clickable { presetIdx = (presetIdx + 1) % Presets.size }
                    .padding(horizontal = 10.dp, vertical = 5.dp)
            )
        }

        // Source Card
        Surface(
            modifier = Modifier.weight(1f).fillMaxWidth(),
            color = p.surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, p.border)
        ) {
            Column(modifier = Modifier.fillMaxSize().padding(14.dp)) {
                Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                    if (sourceText.isEmpty()) {
                        Text("输入或粘贴原文…", color = p.textSecondary, fontSize = 15.sp)
                    }
                    BasicTextField(
                        value = sourceText,
                        onValueChange = { sourceText = it },
                        textStyle = TextStyle(color = p.textPrimary, fontSize = 15.sp, lineHeight = 22.sp),
                        cursorBrush = SolidColor(p.accent),
                        modifier = Modifier.fillMaxSize()
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("${sourceText.length} 字", color = p.textSecondary, fontSize = 11.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text(
                            text = "粘贴",
                            color = p.textSecondary,
                            fontSize = 12.sp,
                            modifier = Modifier.clickable {
                                val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                val clip = cm.primaryClip?.getItemAt(0)?.text?.toString()
                                if (!clip.isNullOrBlank()) {
                                    sourceText = clip
                                }
                            }
                        )
                        Text(
                            text = if (busy) "翻译中" else "翻译 ↵",
                            color = if (busy) p.textSecondary else p.accent,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.clickable { runTranslate() }
                        )
                    }
                }
            }
        }

        // Target Card
        Surface(
            modifier = Modifier.weight(1f).fillMaxWidth(),
            color = p.surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, p.border)
        ) {
            Column(modifier = Modifier.fillMaxSize().padding(14.dp)) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState())
                ) {
                    Text(
                        text = if (resultText.isEmpty()) "✦ 译文将在此实时显示" else resultText,
                        color = if (resultText.isEmpty()) p.textSecondary else p.textPrimary,
                        fontSize = 15.sp,
                        lineHeight = 22.sp
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(metricsText, color = p.textSecondary, fontSize = 11.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                        Text(
                            text = "⇅ 反向重译",
                            color = p.textSecondary,
                            fontSize = 12.sp,
                            modifier = Modifier.clickable {
                                if (resultText.isNotBlank() && !busy) {
                                    val prevTgt = tgtLang
                                    val nextTgt = if (srcLang != "auto") srcLang else "zh"
                                    srcLang = prevTgt
                                    tgtLang = nextTgt
                                    sourceText = resultText
                                    runTranslate(resultText, prevTgt, nextTgt)
                                }
                            }
                        )
                        Text(
                            text = "复制",
                            color = p.accent,
                            fontSize = 12.sp,
                            modifier = Modifier.clickable {
                                if (resultText.isNotBlank()) {
                                    copyToClipboard(ctx, "ShadowBar 译文", resultText)
                                }
                            }
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun InferView(state: NodeUiState, onPickModel: () -> Unit) {
    val p = LocalShadowPalette.current
    val scope = rememberCoroutineScope()
    val messages = remember { mutableStateListOf<ChatEntry>() }
    var promptInput by remember { mutableStateOf("") }
    var streamingReply by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }

    Column(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        // Model & Backend strip
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = state.modelName,
                color = p.textPrimary,
                fontSize = 12.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(8.dp))
                    .border(1.dp, p.border, RoundedCornerShape(8.dp))
                    .clickable { onPickModel() }
                    .padding(horizontal = 10.dp, vertical = 6.dp)
            )
            Spacer(Modifier.width(8.dp))
            val modes = listOf("auto" to "Auto", "vulkan" to "Vulkan", "cpu" to "ARM CPU")
            val curLabel = modes.find { it.first == state.config.backendMode }?.second ?: "Auto"
            Text(
                text = curLabel,
                color = p.accent,
                fontSize = 12.sp,
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .border(1.dp, p.border, RoundedCornerShape(8.dp))
                    .clickable {
                        val idx = modes.indexOfFirst { it.first == state.config.backendMode }
                        val next = modes[(idx + 1) % modes.size].first
                        EngineCoordinator.updateConfig { it.copy(backendMode = next) }
                    }
                    .padding(horizontal = 10.dp, vertical = 6.dp)
            )
            Spacer(Modifier.width(6.dp))
            Text(
                text = "清空",
                color = p.textSecondary,
                fontSize = 12.sp,
                modifier = Modifier
                    .clickable { if (!busy) messages.clear() }
                    .padding(horizontal = 6.dp, vertical = 6.dp)
            )
        }

        // Chat stream
        Surface(
            modifier = Modifier.weight(1f).fillMaxWidth(),
            color = p.surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, p.border)
        ) {
            if (messages.isEmpty() && !busy) {
                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Text(
                        text = if (state.hardware.vulkanAvailable)
                            "Vulkan 已就绪 (${state.hardware.vulkanDevice})\n选择任意 .gguf 开始本地推理"
                        else
                            "ARM CPU 已就绪\n选择 .gguf 开始本地推理",
                        color = p.textSecondary,
                        fontSize = 13.sp
                    )
                }
            } else {
                LazyColumn(
                    modifier = Modifier.fillMaxSize().padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    items(messages) { item ->
                        Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                            Text(
                                text = if (item.role == "user") "User" else "Assistant",
                                color = if (item.role == "user") p.accent else p.textSecondary,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Medium
                            )
                            Text(
                                text = item.content,
                                color = p.textPrimary,
                                fontSize = 14.sp,
                                lineHeight = 20.sp
                            )
                            if (item.meta.isNotBlank()) {
                                Text(item.meta, color = p.textSecondary, fontSize = 11.sp)
                            }
                        }
                    }
                    if (busy) {
                        item {
                            Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                                Text("Assistant", color = p.textSecondary, fontSize = 11.sp)
                                Text(
                                    text = streamingReply.ifEmpty { "…" },
                                    color = p.textPrimary,
                                    fontSize = 14.sp,
                                    lineHeight = 20.sp
                                )
                            }
                        }
                    }
                }
            }
        }

        // Prompt bar
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(p.surface)
                .border(1.dp, p.border, RoundedCornerShape(14.dp))
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(modifier = Modifier.weight(1f)) {
                if (promptInput.isEmpty()) {
                    Text("输入提示词…", color = p.textSecondary, fontSize = 14.sp)
                }
                BasicTextField(
                    value = promptInput,
                    onValueChange = { promptInput = it },
                    textStyle = TextStyle(color = p.textPrimary, fontSize = 14.sp),
                    cursorBrush = SolidColor(p.accent),
                    modifier = Modifier.fillMaxWidth()
                )
            }
            Spacer(Modifier.width(10.dp))
            Text(
                text = if (busy) "…" else "发送",
                color = if (busy) p.textSecondary else p.accent,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier.clickable {
                    val userText = promptInput.trim()
                    if (userText.isEmpty() || busy) return@clickable
                    if (state.modelUri.isBlank()) {
                        onPickModel()
                        return@clickable
                    }
                    promptInput = ""
                    messages.add(ChatEntry("user", userText))
                    busy = true
                    streamingReply = ""
                    scope.launch {
                        val history = messages.map { it.role to it.content }
                        val sb = StringBuilder()
                        val res = withContext(Dispatchers.IO) {
                            EngineCoordinator.generateStream(history, maxTokens = 768) { piece ->
                                sb.append(piece)
                                streamingReply = sb.toString()
                            }
                        }
                        if (res.ok) {
                            messages.add(
                                ChatEntry(
                                    role = "assistant",
                                    content = res.text,
                                    meta = "${res.backend} · TTFT ${"%.0f".format(res.prefillMs)}ms · ${"%.1f".format(res.tokPerSec)} tok/s"
                                )
                            )
                        } else {
                            messages.add(ChatEntry("assistant", "错误: ${res.error}"))
                        }
                        streamingReply = ""
                        busy = false
                    }
                }
            )
        }
    }
}

@Composable
private fun NodeView(
    state: NodeUiState,
    onPickModel: () -> Unit,
    onStartNode: () -> Unit,
    onStopNode: () -> Unit,
    onSleepModel: () -> Unit
) {
    val p = LocalShadowPalette.current
    val ctx = LocalContext.current
    val hostShown = if (state.config.lanExpose) state.lanIp else "127.0.0.1"
    val baseUrl = "http://$hostShown:${state.config.port}/v1"

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Node status card
        Surface(
            color = p.surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, p.border),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column {
                        Text(
                            text = if (state.gatewayRunning) "● 节点在线 (OpenAI API)" else "○ 节点未启动",
                            color = if (state.gatewayRunning) p.ok else p.textSecondary,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Medium
                        )
                        Text(state.statusNote, color = p.textSecondary, fontSize = 11.sp)
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (state.modelLoaded) {
                            Text(
                                text = "休眠",
                                color = p.textSecondary,
                                fontSize = 12.sp,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(8.dp))
                                    .border(1.dp, p.border, RoundedCornerShape(8.dp))
                                    .clickable { onSleepModel() }
                                    .padding(horizontal = 10.dp, vertical = 6.dp)
                            )
                        }
                        Text(
                            text = if (state.gatewayRunning) "停止" else "启动节点",
                            color = if (state.gatewayRunning) p.warn else p.accent,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .border(1.dp, p.border, RoundedCornerShape(8.dp))
                                .clickable {
                                    if (state.gatewayRunning) onStopNode() else onStartNode()
                                }
                                .padding(horizontal = 12.dp, vertical = 6.dp)
                        )
                    }
                }

                HorizontalDivider(color = p.border)

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("局域网暴露 (0.0.0.0)", color = p.textPrimary, fontSize = 13.sp)
                    Switch(
                        checked = state.config.lanExpose,
                        onCheckedChange = { lan ->
                            EngineCoordinator.updateConfig { it.copy(lanExpose = lan) }
                        }
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("Base URL", color = p.textSecondary, fontSize = 11.sp)
                        Text(baseUrl, color = p.textPrimary, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
                    }
                    Text(
                        text = "复制",
                        color = p.accent,
                        fontSize = 12.sp,
                        modifier = Modifier.clickable { copyToClipboard(ctx, "Base URL", baseUrl) }
                    )
                }

                if (state.config.lanExpose) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(Modifier.weight(1f)) {
                            Text("Bearer Token", color = p.textSecondary, fontSize = 11.sp)
                            Text(
                                state.config.bearerToken,
                                color = p.textPrimary,
                                fontSize = 12.sp,
                                fontFamily = FontFamily.Monospace
                            )
                        }
                        Text(
                            text = "复制",
                            color = p.accent,
                            fontSize = 12.sp,
                            modifier = Modifier.clickable {
                                copyToClipboard(ctx, "API Key", state.config.bearerToken)
                            }
                        )
                    }
                }
            }
        }

        // 2x2 Minimal Metrics Grid
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            MetricCard("并发 / 请求", "${state.slotsActive}/${state.slotsMax} · ${state.requestsTotal}", Modifier.weight(1f))
            MetricCard("生成速率", "${"%.1f".format(state.lastTokPerSec)} tok/s", Modifier.weight(1f))
        }
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            val rss = if (state.rssMb > 0) "${"%.0f".format(state.rssMb)} MB" else "—"
            MetricCard("RSS / 温控", "$rss · ${state.thermalStatus}", Modifier.weight(1f))
            MetricCard("缓存命中", "${"%.0f".format(state.cacheHitRate * 100)}%", Modifier.weight(1f))
        }

        // Hardware summary card
        Surface(
            color = p.surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, p.border),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "模型: ${state.modelName}",
                    color = p.textPrimary,
                    fontSize = 12.sp,
                    modifier = Modifier.clickable { onPickModel() }
                )
                val vkText = if (state.hardware.vulkanAvailable)
                    "Vulkan ${state.hardware.vulkanApi}: ${state.hardware.vulkanDevice}"
                else
                    "Vulkan: 不可用 (自动走 ARM CPU)"
                Text(vkText, color = p.textSecondary, fontSize = 11.sp)
                val tDisplay = if (state.config.threads == 0) "${state.hardware.perfCores}大核(自动)" else "${state.config.threads}线程"
                Text(
                    "后端: ${state.config.backendMode} (${state.activeBackend}) · ISA=${state.config.isaMode} · $tDisplay · 并发=${state.config.slots}",
                    color = p.textSecondary,
                    fontSize = 11.sp
                )
                Text(
                    "ARM ISA: NEON=${boolTag(state.hardware.neon)} DotProd=${boolTag(state.hardware.dotprod)} I8MM=${boolTag(state.hardware.i8mm)} (PerfCores=${state.hardware.perfCores})",
                    color = p.textSecondary,
                    fontSize = 11.sp
                )
            }
        }
    }
}

@Composable
private fun MetricCard(title: String, value: String, modifier: Modifier = Modifier) {
    val p = LocalShadowPalette.current
    Surface(
        modifier = modifier,
        color = p.surface,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, p.border)
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, color = p.textSecondary, fontSize = 11.sp)
            Text(value, color = p.textPrimary, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
        }
    }
}

@Composable
private fun LanguageChip(
    items: List<LanguageItem>,
    selectedCode: String,
    onSelect: (String) -> Unit
) {
    val p = LocalShadowPalette.current
    var expanded by remember { mutableStateOf(false) }
    val cur = items.find { it.code == selectedCode }?.zhName ?: selectedCode
    Box {
        Text(
            text = "$cur ▾",
            color = p.textPrimary,
            fontSize = 13.sp,
            modifier = Modifier
                .clip(RoundedCornerShape(8.dp))
                .background(p.surface)
                .border(1.dp, p.border, RoundedCornerShape(8.dp))
                .clickable { expanded = true }
                .padding(horizontal = 10.dp, vertical = 6.dp)
        )
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            items.forEach { lang ->
                DropdownMenuItem(
                    text = { Text("${lang.zhName} (${lang.code})") },
                    onClick = {
                        onSelect(lang.code)
                        expanded = false
                    }
                )
            }
        }
    }
}

@Composable
private fun SettingsSheetContent(
    state: NodeUiState,
    onPickModel: () -> Unit,
    onClose: () -> Unit
) {
    val p = LocalShadowPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("引擎与节点设置", fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
            TextButton(onClick = onClose) { Text("完成") }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(Modifier.weight(1f)) {
                Text("当前模型", fontSize = 12.sp, color = p.textSecondary)
                Text(state.modelName, fontSize = 13.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            Row {
                TextButton(onClick = { EngineCoordinator.selectBundledModel() }) { Text("内置2bit") }
                TextButton(onClick = onPickModel) { Text("外部GGUF") }
            }
        }

        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            val vkStatus = if (state.hardware.vulkanAvailable) state.hardware.vulkanDevice else "不可用"
            Text("后端路由 / Vulkan ($vkStatus)", fontSize = 12.sp, color = p.textSecondary)
            OptionChipRow(
                options = listOf("auto" to "自动", "vulkan" to "Vulkan", "cpu" to "ARM CPU"),
                selected = state.config.backendMode,
                onSelect = { mode ->
                    EngineCoordinator.updateConfig { it.copy(backendMode = mode) }
                }
            )
            Text(
                "注: 自动模式对内置 2bit 默认走 ARM CPU (5大核+LCP并发)，切到 Vulkan 可启用 Adreno GPU (已补齐 Q2_0C Shader)",
                fontSize = 11.sp,
                color = p.textSecondary
            )
        }

        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("CPU 指令集 (ISA, 支持 I8MM=${boolTag(state.hardware.i8mm)} DotProd=${boolTag(state.hardware.dotprod)})", fontSize = 12.sp, color = p.textSecondary)
            OptionChipRow(
                options = listOf(
                    "auto" to "auto",
                    "i8mm" to "i8mm",
                    "dotprod" to "dotprod",
                    "neon" to "neon",
                    "scalar" to "scalar"
                ),
                selected = state.config.isaMode,
                onSelect = { isa ->
                    EngineCoordinator.updateConfig { it.copy(isaMode = isa) }
                }
            )
        }

        Column {
            Text("并发槽位 (slots): ${state.config.slots}", fontSize = 12.sp, color = p.textSecondary)
            Slider(
                value = state.config.slots.toFloat(),
                onValueChange = { v ->
                    EngineCoordinator.updateConfig { it.copy(slots = v.toInt().coerceIn(1, 16)) }
                },
                valueRange = 1f..16f
            )
        }

        Column {
            Text("上下文长度: ${state.config.ctxLen}", fontSize = 12.sp, color = p.textSecondary)
            Slider(
                value = state.config.ctxLen.toFloat(),
                onValueChange = { v ->
                    val snapped = ((v.toInt() + 256) / 512) * 512
                    EngineCoordinator.updateConfig { it.copy(ctxLen = snapped.coerceIn(512, 8192)) }
                },
                valueRange = 512f..8192f
            )
        }

        Column {
            val tLabel = if (state.config.threads == 0) "自动 (${state.hardware.perfCores} 大核)" else "${state.config.threads}"
            Text("CPU 线程数: $tLabel", fontSize = 12.sp, color = p.textSecondary)
            Slider(
                value = state.config.threads.toFloat(),
                onValueChange = { v ->
                    EngineCoordinator.updateConfig { it.copy(threads = v.toInt()) }
                },
                valueRange = 0f..state.hardware.totalCores.coerceAtLeast(4).toFloat()
            )
        }

        Column {
            Text("Vulkan 卸载层数 (ngl): ${state.config.gpuLayers}", fontSize = 12.sp, color = p.textSecondary)
            Slider(
                value = state.config.gpuLayers.toFloat(),
                onValueChange = { v ->
                    EngineCoordinator.updateConfig { it.copy(gpuLayers = v.toInt()) }
                },
                valueRange = 0f..99f
            )
        }

        Column {
            Text("空闲自动休眠: ${state.config.idleUnloadSec} 秒 (0=常驻)", fontSize = 12.sp, color = p.textSecondary)
            Slider(
                value = state.config.idleUnloadSec.toFloat(),
                onValueChange = { v ->
                    val sec = ((v.toInt() + 30) / 60) * 60
                    EngineCoordinator.updateConfig { it.copy(idleUnloadSec = sec) }
                },
                valueRange = 0f..600f
            )
        }

        Surface(
            color = p.accent.copy(alpha = 0.12f),
            shape = RoundedCornerShape(10.dp),
            border = BorderStroke(1.dp, p.accent.copy(alpha = 0.35f)),
            modifier = Modifier
                .fillMaxWidth()
                .clickable(enabled = !state.loadingModel) {
                    EngineCoordinator.reloadModelAsync()
                    onClose()
                }
        ) {
            Box(
                modifier = Modifier.padding(vertical = 12.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = if (state.loadingModel) "正在重载模型…" else "应用配置并重载模型",
                    color = p.accent,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
        }
        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun OptionChipRow(
    options: List<Pair<String, String>>,
    selected: String,
    onSelect: (String) -> Unit
) {
    val p = LocalShadowPalette.current
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        options.forEach { (value, label) ->
            val active = value == selected
            Text(
                text = label,
                color = if (active) p.accent else p.textSecondary,
                fontSize = 11.sp,
                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .background(if (active) p.accent.copy(alpha = 0.12f) else p.surface)
                    .border(
                        1.dp,
                        if (active) p.accent.copy(alpha = 0.5f) else p.border,
                        RoundedCornerShape(8.dp)
                    )
                    .clickable { onSelect(value) }
                    .padding(horizontal = 10.dp, vertical = 6.dp)
            )
        }
    }
}

private fun boolTag(b: Boolean): String = if (b) "1" else "0"

private fun copyToClipboard(ctx: Context, label: String, text: String) {
    val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
    cm.setPrimaryClip(ClipData.newPlainText(label, text))
}
