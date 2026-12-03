package com.shadowbar.app

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.shadowbar.app.bridge.NativeBridge
import com.shadowbar.app.service.EngineCoordinator
import com.shadowbar.app.ui.theme.LocalShadowPalette
import com.shadowbar.app.ui.theme.ShadowBarTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/// Minimalist selection-translate bottom card launched from Android's text selection menu.
class ProcessTextActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val selected = intent?.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)?.toString().orEmpty()
        val readonly = intent?.getBooleanExtra(Intent.EXTRA_PROCESS_TEXT_READONLY, true) ?: true

        setContent {
            ShadowBarTheme {
                val p = LocalShadowPalette.current
                var output by remember { mutableStateOf("✦ 翻译中…") }
                var meta by remember { mutableStateOf("") }

                LaunchedEffect(selected) {
                    if (selected.isBlank()) {
                        output = "未选中文本"
                        return@LaunchedEffect
                    }
                    val (masked, phJson) = withContext(Dispatchers.Default) {
                        NativeBridge.protectMarkdown(selected)
                    }
                    val hasCjk = selected.any { it.code in 0x4E00..0x9FFF }
                    val isHyMt = EngineCoordinator.state.value.modelName.contains("hy-mt", ignoreCase = true)
                    val msgs = if (isHyMt) {
                        val prompt = if (hasCjk) {
                            "Translate the following segment into English, without additional explanation.\n\n$masked"
                        } else {
                            "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n$masked"
                        }
                        listOf("user" to prompt)
                    } else {
                        val target = if (hasCjk) "English (en)" else "Simplified Chinese (zh)"
                        val sys = "Translate naturally into $target. Output ONLY the translation."
                        listOf("system" to sys, "user" to masked)
                    }
                    val sb = StringBuilder()
                    val res = withContext(Dispatchers.IO) {
                        EngineCoordinator.generateStream(
                            messages = msgs,
                            maxTokens = 384,
                            temperature = 0.2f
                        ) { piece ->
                            sb.append(piece)
                            output = sb.toString()
                        }
                    }
                    output = if (res.ok) {
                        withContext(Dispatchers.Default) {
                            NativeBridge.restoreMarkdown(res.text, phJson)
                        }
                    } else {
                        "错误: ${res.error}"
                    }
                    meta = if (res.ok) "${res.backend} · ${"%.1f".format(res.tokPerSec)} tok/s" else ""
                }

                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(Color.Black.copy(alpha = 0.35f))
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null
                        ) { finish() },
                    contentAlignment = Alignment.BottomCenter
                ) {
                    Surface(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(14.dp)
                            .clickable(
                                interactionSource = remember { MutableInteractionSource() },
                                indication = null
                            ) { },
                        color = p.surface,
                        shape = RoundedCornerShape(18.dp),
                        border = BorderStroke(1.dp, p.border)
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text("✦ Shadow 翻译", color = p.textSecondary, fontSize = 12.sp)
                                Text(meta, color = p.textSecondary, fontSize = 11.sp)
                            }
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .verticalScroll(rememberScrollState())
                            ) {
                                Text(output, color = p.textPrimary, fontSize = 15.sp, lineHeight = 22.sp)
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.End
                            ) {
                                if (!readonly) {
                                    Text(
                                        text = "替换原文",
                                        color = p.accent,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Medium,
                                        modifier = Modifier
                                            .clickable {
                                                val resIntent = Intent().putExtra(
                                                    Intent.EXTRA_PROCESS_TEXT,
                                                    output
                                                )
                                                setResult(Activity.RESULT_OK, resIntent)
                                                finish()
                                            }
                                            .padding(horizontal = 12.dp, vertical = 6.dp)
                                    )
                                }
                                Text(
                                    text = "复制",
                                    color = p.accent,
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Medium,
                                    modifier = Modifier
                                        .clickable {
                                            val cm = getSystemService(Context.CLIPBOARD_SERVICE)
                                                as ClipboardManager
                                            cm.setPrimaryClip(
                                                ClipData.newPlainText("ShadowBar", output)
                                            )
                                            finish()
                                        }
                                        .padding(horizontal = 12.dp, vertical = 6.dp)
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
