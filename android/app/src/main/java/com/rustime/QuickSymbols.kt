package com.rustime

import android.text.SpannableString
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan

internal object QuickSymbols {

    private val ROW1_HINT = mapOf(
        'q' to "1", 'w' to "2", 'e' to "3", 'r' to "4", 't' to "5",
        'y' to "6", 'u' to "7", 'i' to "8", 'o' to "9", 'p' to "0",
    )
    private val ROW2_HINT = mapOf(
        'a' to "~", 's' to "!", 'd' to "@", 'f' to "#", 'g' to "%",
        'h' to "\"", 'j' to "'", 'k' to "*", 'l' to "?",
    )
    private val ROW3_HINT = mapOf(
        'z' to "(", 'x' to ")", 'c' to "_", 'v' to "-",
        'b' to ":", 'n' to ";", 'm' to "/",
    )

    fun hintFor(ch: Char): String {
        val c = ch.lowercaseChar()
        return ROW1_HINT[c] ?: ROW2_HINT[c] ?: ROW3_HINT[c] ?: ch.toString()
    }

    fun symbolFor(ch: Char, zhMode: Boolean): String {
        val c = ch.lowercaseChar()
        ROW1_HINT[c]?.let { return it }
        val base = ROW2_HINT[c] ?: ROW3_HINT[c] ?: return ch.toString()
        if (!zhMode) return base
        return when (base) {
            "~" -> "～"
            "!" -> "！"
            "?" -> "？"
            ":" -> "："
            ";" -> "；"
            "(" -> "（"
            ")" -> "）"
            "\"" -> "“"
            "'" -> "‘"
            else -> base
        }
    }

    fun keyCapLabel(mainText: String, hint: String, hintColor: Int, mainColor: Int): SpannableString {
        val text = "$hint\n$mainText"
        val span = SpannableString(text)
        span.setSpan(RelativeSizeSpan(0.56f), 0, hint.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        span.setSpan(ForegroundColorSpan(hintColor), 0, hint.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        span.setSpan(RelativeSizeSpan(0.94f), hint.length + 1, text.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        span.setSpan(ForegroundColorSpan(mainColor), hint.length + 1, text.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        return span
    }

    fun enSymDisplay(sym: String, zhMode: Boolean): String {
        if (!zhMode || sym.length != 1) return sym
        return when (sym) {
            "," -> "，"
            "." -> "。"
            ":" -> "："
            ";" -> "；"
            "?" -> "？"
            "!" -> "！"
            "(" -> "（"
            ")" -> "）"
            "~" -> "～"
            "\"" -> "“"
            "¥" -> "￥"
            else -> sym
        }
    }
}
