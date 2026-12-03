package com.shadowbar.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color

@Immutable
data class ShadowPalette(
    val dark: Boolean,
    val bg: Color,
    val surface: Color,
    val surfaceElevated: Color,
    val border: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val accent: Color,
    val ok: Color,
    val warn: Color
)

private val DarkShadow = ShadowPalette(
    dark = true,
    bg = Color(0xFF0B0B0D),
    surface = Color(0xFF131317),
    surfaceElevated = Color(0xFF1B1B21),
    border = Color(0xFF26262E),
    textPrimary = Color(0xFFF4F4F5),
    textSecondary = Color(0xFF8E8E98),
    accent = Color(0xFF4EA1FF),
    ok = Color(0xFF34D399),
    warn = Color(0xFFFBBF24)
)

private val LightShadow = ShadowPalette(
    dark = false,
    bg = Color(0xFFFAFAFA),
    surface = Color(0xFFFFFFFF),
    surfaceElevated = Color(0xFFF1F2F4),
    border = Color(0xFFE4E4E7),
    textPrimary = Color(0xFF111113),
    textSecondary = Color(0xFF71717A),
    accent = Color(0xFF2563EB),
    ok = Color(0xFF10B981),
    warn = Color(0xFFD97706)
)

val LocalShadowPalette = staticCompositionLocalOf { DarkShadow }

@Composable
fun ShadowBarTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit
) {
    val sp = if (darkTheme) DarkShadow else LightShadow
    val scheme = if (darkTheme) {
        darkColorScheme(
            background = sp.bg,
            surface = sp.surface,
            primary = sp.accent,
            onBackground = sp.textPrimary,
            onSurface = sp.textPrimary,
            outline = sp.border
        )
    } else {
        lightColorScheme(
            background = sp.bg,
            surface = sp.surface,
            primary = sp.accent,
            onBackground = sp.textPrimary,
            onSurface = sp.textPrimary,
            outline = sp.border
        )
    }
    androidx.compose.runtime.CompositionLocalProvider(LocalShadowPalette provides sp) {
        MaterialTheme(colorScheme = scheme, content = content)
    }
}
