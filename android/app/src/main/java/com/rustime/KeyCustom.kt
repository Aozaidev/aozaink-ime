package com.rustime

import android.content.SharedPreferences
import org.json.JSONArray

object KeyCustom {
    const val PREFS_NAME = "rust_ime_settings"
    const val KEY_NUM_SIDEBAR_SYMBOLS = "num_sidebar_symbols"
    const val KEY_T9_SIDEBAR_SYMBOLS = "t9_sidebar_symbols"

    const val MIN_SIDEBAR_SYMBOLS = 8
    const val MAX_SIDEBAR_SYMBOLS = 40
    const val MIN_T9_SYMBOLS = 6
    const val MAX_T9_SYMBOLS = 32

    const val WIDTH_UNIT_DP = 4
    const val T9_BOTTOM_TOTAL = 21
    const val T9_RIGHT_H_TOTAL = 6
    const val TOP_ROW_TOTAL = 8

    data class GridParam(
        val key: String,
        val prefKey: String,
        val label: String,
        val def: Int,
        val min: Int,
        val max: Int,
        val panelIsNum: Boolean,
    )

    val GRID_PARAMS = listOf(
        GridParam("num_sb_w", "grid_num_sb_w", "左侧栏宽", 14, 10, 20, true),
        GridParam("num_rc_w", "grid_num_rc_w", "右列宽度", 15, 11, 21, true),
        GridParam("num_bs_h", "grid_num_bs_h", "删除 / 点", 3, 1, 5, true),
        GridParam("num_top_h", "grid_num_top_h", "主区 / 底排", 6, 4, 7, true),
        GridParam("num_bot_sym_w", "grid_num_bot_sym_w", "底排「符」宽", 14, 8, 20, true),
        GridParam("num_lf_w", "grid_num_lf_w", "「返回」宽", 5, 3, 8, true),
        GridParam("num_rf_w", "grid_num_rf_w", "空格键宽", 5, 3, 8, true),
        GridParam("num_bot_enter_w", "grid_num_bot_enter_w", "「回车」宽", 15, 9, 21, true),

        GridParam("t9_sb_w", "grid_t9_sb_w", "左侧栏宽", 14, 10, 20, false),
        GridParam("t9_rc_w", "grid_t9_rc_w", "右列宽度", 15, 11, 21, false),
        GridParam("t9_bs_h", "grid_t9_bs_h", "删除 / 重输", 2, 1, 5, false),
        GridParam("t9_top_h", "grid_t9_top_h", "主区 / 底排", 6, 4, 7, false),
        GridParam("t9_bot_sym_w", "grid_t9_bot_sym_w", "底排「符」宽", 14, 8, 20, false),
        GridParam("t9_lf_w", "grid_t9_lf_w", "123 宽度", 5, 3, 8, false),
        GridParam("t9_rf_w", "grid_t9_rf_w", "中/En 宽度", 5, 3, 8, false),
        GridParam("t9_bot_enter_w", "grid_t9_bot_enter_w", "「回车」宽", 15, 9, 21, false),
    )

    private val byKey: Map<String, GridParam> = GRID_PARAMS.associateBy { it.key }
    private val byPrefKey: Map<String, GridParam> = GRID_PARAMS.associateBy { it.prefKey }

    fun gridParamsForPanel(isNum: Boolean): List<GridParam> = GRID_PARAMS.filter { it.panelIsNum == isNum }

    fun isGridPrefKey(prefKey: String?): Boolean = prefKey != null && (byPrefKey.containsKey(prefKey) || prefKey == "grid_t9_lf_w" || prefKey == "grid_t9_rf_w")

    fun gridParamsFromPrefKey(prefKey: String): GridParam? = byPrefKey[prefKey]

    fun getGridInt(prefs: SharedPreferences, key: String): Int {
        val p = byKey[key] ?: return 0
        if (key == "t9_lf_w" || key == "num_lf_w" || key == "t9_rf_w" || key == "num_rf_w") {
            val isNum = p.panelIsNum
            val lfP = byKey[if (isNum) "num_lf_w" else "t9_lf_w"]!!
            val rfP = byKey[if (isNum) "num_rf_w" else "t9_rf_w"]!!
            val rawLf = prefs.getInt(lfP.prefKey, lfP.def).coerceIn(3, 8)
            val rawRf = prefs.getInt(rfP.prefKey, rfP.def).coerceIn(3, minOf(8, T9_BOTTOM_TOTAL - 7 - rawLf))
            return if (key.endsWith("lf_w")) rawLf else rawRf
        }
        return prefs.getInt(p.prefKey, p.def).coerceIn(p.min, p.max)
    }

    fun gridSnapshot(prefs: SharedPreferences): Map<String, Int> =
        GRID_PARAMS.associate { it.key to getGridInt(prefs, it.key) }

    fun setGridValue(prefs: SharedPreferences, key: String, value: Int) {
        val p = byKey[key] ?: return
        val clamped = when (key) {
            "t9_lf_w", "num_lf_w" -> {
                val rf = getGridInt(prefs, if (p.panelIsNum) "num_rf_w" else "t9_rf_w")
                value.coerceIn(p.min, minOf(p.max, T9_BOTTOM_TOTAL - 7 - rf))
            }
            "t9_rf_w", "num_rf_w" -> {
                val lf = getGridInt(prefs, if (p.panelIsNum) "num_lf_w" else "t9_lf_w")
                value.coerceIn(p.min, minOf(p.max, T9_BOTTOM_TOTAL - 7 - lf))
            }
            else -> value.coerceIn(p.min, p.max)
        }
        prefs.edit().putInt(p.prefKey, clamped).apply()
    }

    fun stepperValueText(prefs: SharedPreferences, key: String): String {
        val v = getGridInt(prefs, key)
        return when (key) {
            "t9_bs_h", "num_bs_h" -> "$v : ${T9_RIGHT_H_TOTAL - v}"
            "t9_top_h", "num_top_h" -> "$v : ${TOP_ROW_TOTAL - v}"
            else -> "$v 格"
        }
    }

    fun getSidebarSymbols(prefs: SharedPreferences): MutableList<String> =
        readSymbolList(prefs, KEY_NUM_SIDEBAR_SYMBOLS, SymbolCatalog.MATH_SIDEBAR_SYMBOLS, MIN_SIDEBAR_SYMBOLS, MAX_SIDEBAR_SYMBOLS)

    fun saveSidebarSymbols(prefs: SharedPreferences, list: List<String>) {
        writeSymbolList(prefs, KEY_NUM_SIDEBAR_SYMBOLS, list, MAX_SIDEBAR_SYMBOLS)
    }

    fun getT9SidebarSymbols(prefs: SharedPreferences): MutableList<String> =
        readSymbolList(prefs, KEY_T9_SIDEBAR_SYMBOLS, SymbolCatalog.T9_IDLE_SYMBOLS, MIN_T9_SYMBOLS, MAX_T9_SYMBOLS)

    fun saveT9SidebarSymbols(prefs: SharedPreferences, list: List<String>) {
        writeSymbolList(prefs, KEY_T9_SIDEBAR_SYMBOLS, list, MAX_T9_SYMBOLS)
    }

    private fun readSymbolList(
        prefs: SharedPreferences,
        prefKey: String,
        defaultList: List<String>,
        minCount: Int,
        maxCount: Int,
    ): MutableList<String> {
        val raw = prefs.getString(prefKey, null)
        if (raw != null) {
            try {
                val arr = JSONArray(raw)
                val out = mutableListOf<String>()
                for (i in 0 until arr.length()) {
                    val s = arr.optString(i, "").trim()
                    if (s.isNotEmpty() && s.length <= 12 && !s.contains('\n') && !out.contains(s)) {
                        out.add(s)
                    }
                }
                if (out.size >= minCount) return out.take(maxCount).toMutableList()
            } catch (_: Exception) {
            }
        }
        return defaultList.toMutableList()
    }

    private fun writeSymbolList(prefs: SharedPreferences, prefKey: String, list: List<String>, maxCount: Int) {
        val arr = JSONArray()
        list.distinct().take(maxCount).forEach { arr.put(it) }
        prefs.edit().putString(prefKey, arr.toString()).apply()
    }

    fun resetAll(prefs: SharedPreferences) {
        val e = prefs.edit()
            .remove(KEY_NUM_SIDEBAR_SYMBOLS)
            .remove(KEY_T9_SIDEBAR_SYMBOLS)
        GRID_PARAMS.forEach { e.remove(it.prefKey) }
        e.apply()
    }
}
