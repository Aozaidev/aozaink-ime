package com.rustime

import android.content.Context
import org.json.JSONArray

enum class SymbolCategory(val label: String) {
    RECENT("最近"),
    CHINESE("中文"),
    ENGLISH("英文"),
    MATH("数学"),
    EMAIL("邮箱"),
    JAPANESE("日文"),
    OTHER("其他"),
}

class SymbolCatalog(context: Context) {

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val recentSymbols = mutableListOf<String>()

    init {
        loadRecent()
    }

    fun recordUsage(symbol: String) {
        if (symbol.isEmpty()) return
        recentSymbols.remove(symbol)
        recentSymbols.add(0, symbol)
        while (recentSymbols.size > MAX_RECENT) {
            recentSymbols.removeAt(recentSymbols.lastIndex)
        }
        val arr = JSONArray()
        recentSymbols.forEach { arr.put(it) }
        prefs.edit().putString(KEY_RECENT, arr.toString()).apply()
    }

    fun getSymbols(category: SymbolCategory): List<String> = when (category) {
        SymbolCategory.RECENT -> recentSymbols.toList()
        SymbolCategory.CHINESE -> CHINESE_SYMBOLS
        SymbolCategory.ENGLISH -> ENGLISH_SYMBOLS
        SymbolCategory.MATH -> MATH_SYMBOLS
        SymbolCategory.EMAIL -> EMAIL_SYMBOLS
        SymbolCategory.JAPANESE -> JAPANESE_SYMBOLS
        SymbolCategory.OTHER -> OTHER_SYMBOLS
    }

    private fun loadRecent() {
        recentSymbols.clear()
        val raw = prefs.getString(KEY_RECENT, null)
        if (raw != null) {
            try {
                val arr = JSONArray(raw)
                for (i in 0 until arr.length()) {
                    val s = arr.optString(i, "")
                    if (s.isNotEmpty() && !recentSymbols.contains(s)) {
                        recentSymbols.add(s)
                    }
                }
            } catch (_: Exception) {
                recentSymbols.clear()
            }
        }
        if (recentSymbols.isEmpty()) {
            recentSymbols.addAll(DEFAULT_RECENT)
        }
    }

    companion object {
        private const val PREFS_NAME = "rust_ime_symbols"
        private const val KEY_RECENT = "recent_v1"
        private const val MAX_RECENT = 32

        val T9_IDLE_SYMBOLS = listOf(
            "，", "。", "？", "！", "：", "-", "；", "~", "@", "/", "、", "（", "）", "“", "”",
        )

        val MATH_SIDEBAR_SYMBOLS = listOf(
            "+", "-", "×", "÷", "/", "=", ":", "%", "(", ")", "<", ">", "±", "≠", "≤", "≥", "≈", "^", "√", "π", "°", "∞",
        )

        fun poolSymbols(): List<String> = buildList {
            addAll(MATH_SIDEBAR_SYMBOLS)
            addAll(ENGLISH_SYMBOLS)
            addAll(CHINESE_SYMBOLS)
            addAll(MATH_SYMBOLS)
            addAll(listOf("…", "—", "·", "￥", "€", "£", "°", "℃", "©", "®", "™", "★", "☆", "→", "←", "↑", "↓"))
        }.distinct().filter { it !in listOf("＠", "＃", "％", "＆", "＊") }

        fun t9PoolSymbols(): List<String> = buildList {
            addAll(T9_IDLE_SYMBOLS)
            addAll(CHINESE_SYMBOLS)
            addAll(ENGLISH_SYMBOLS)
            addAll(listOf("+", "-", "×", "÷", "=", ":", "/", "%", "…", "—", "·", "￥", "€", "£", "°", "★", "☆", "→", "←", "↑", "↓"))
        }.distinct().filter { it !in listOf("＠", "＃", "％", "＆", "＊") }

        private val DEFAULT_RECENT = listOf(
            "，", "。", "？", "！", "：", ";", "~", "@", "/", "-", "（", "）", "+", "=", "_", "#",
        )

        private val CHINESE_SYMBOLS = listOf(
            "，", "。", "？", "！", "：", "；", "、", "～",
            "“", "”", "‘", "’", "（", "）", "【", "】",
            "《", "》", "「", "」", "『", "』", "—", "…",
            "·", "￥", "＠", "＃", "％", "＆", "＊", "／",
        )

        private val ENGLISH_SYMBOLS = listOf(
            ",", ".", "?", "!", ":", ";", "'", "\"",
            "(", ")", "[", "]", "{", "}", "-", "_",
            "/", "\\", "|", "~", "`", "@", "#", "$",
            "%", "^", "&", "*", "+", "=", "<", ">",
        )

        private val MATH_SYMBOLS = listOf(
            "+", "-", "×", "÷", "=", "≠", "≈", "±",
            "<", ">", "≤", "≥", "%", "‰", "√", "^",
            "°", "π", "∞", "∑", "∏", "∫", "∂", "∆",
            "∇", "∈", "∉", "⊂", "∪", "∩", "∅", "∴",
            "∵", "∠", "⊥", "∥", "∶", "∝", "≡", "≌",
        )

        private val EMAIL_SYMBOLS = listOf(
            "@", ".com", ".cn", ".net",
            "gmail.com", "qq.com", "163.com", "outlook.com",
            ".org", ".edu", ".io", ".gov",
            "_", "-", ".", "+",
            "mailto:", "https://", "http://", "www.",
        )

        private val JAPANESE_SYMBOLS = listOf(
            "、", "。", "「", "」", "『", "』", "・", "ー",
            "あ", "い", "う", "え", "お", "か", "き", "く",
            "け", "こ", "さ", "し", "す", "せ", "そ", "た",
            "ち", "つ", "て", "と", "な", "に", "ぬ", "ね",
            "の", "は", "ひ", "ふ", "へ", "ほ", "ま", "み",
            "む", "め", "も", "や", "ゆ", "よ", "ら", "り",
            "る", "れ", "ろ", "わ", "を", "ん", "が", "ぎ",
            "ぐ", "げ", "ご", "ざ", "じ", "ず", "ぜ", "ぞ",
            "ア", "イ", "ウ", "エ", "オ", "カ", "キ", "ク",
            "ケ", "コ", "サ", "シ", "ス", "セ", "ソ", "タ",
            "チ", "ツ", "テ", "ト", "ナ", "ニ", "ヌ", "ネ",
            "ノ", "ハ", "ヒ", "フ", "ヘ", "ホ", "マ", "ミ",
            "ム", "メ", "モ", "ヤ", "ユ", "ヨ", "ラ", "リ",
            "ル", "レ", "ロ", "ワ", "ヲ", "ン", "ッ", "ャ",
        )

        private val OTHER_SYMBOLS = listOf(
            "€", "£", "¥", "$", "¢", "§", "©", "®",
            "™", "℃", "℉", "→", "←", "↑", "↓", "↔",
            "↗", "↘", "★", "☆", "●", "○", "■", "□",
            "▲", "▼", "✓", "✕", "α", "β", "γ", "δ",
            "θ", "λ", "μ", "σ", "φ", "ω", "Ω", "№",
        )
    }
}
