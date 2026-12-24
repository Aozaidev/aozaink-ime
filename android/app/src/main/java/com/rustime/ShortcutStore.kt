package com.rustime

import android.content.Context
import java.io.File

data class LocalShortcut(
    val code: String,
    val text: String,
)

class ShortcutStore(context: Context) {
    private val file = File(context.filesDir, "user_shortcuts.tsv")

    fun lastModified(): Long = if (file.exists()) file.lastModified() else 0L

    fun loadRawTsv(): String {
        if (!file.exists()) return ""
        return try {
            file.readText(Charsets.UTF_8)
        } catch (_: Throwable) {
            ""
        }
    }

    fun getItems(): List<LocalShortcut> {
        val raw = loadRawTsv()
        if (raw.isEmpty()) return emptyList()
        val out = mutableListOf<LocalShortcut>()
        for (line in raw.lineSequence()) {
            val trimmed = line.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("#")) continue
            val tab = trimmed.indexOf('\t')
            if (tab <= 0) continue
            val code = normalizeCode(trimmed.substring(0, tab))
            val text = trimmed.substring(tab + 1).trim()
            if (code.isNotEmpty() && text.isNotEmpty()) {
                out.add(LocalShortcut(code, text))
            }
        }
        return out
    }

    fun addOrUpdate(rawCode: String, rawText: String): Boolean {
        val code = normalizeCode(rawCode)
        val text = rawText.trim().replace("\t", " ").replace("\n", " ")
        if (code.isEmpty() || text.isEmpty()) return false
        val items = getItems().toMutableList()
        items.removeAll { it.code == code && it.text == text }
        items.add(0, LocalShortcut(code, text))
        saveItems(items)
        return true
    }

    fun deleteAt(index: Int) {
        val items = getItems().toMutableList()
        if (index in items.indices) {
            items.removeAt(index)
            saveItems(items)
        }
    }

    private fun saveItems(items: List<LocalShortcut>) {
        try {
            val sb = StringBuilder()
            for (item in items) {
                sb.append(item.code).append('\t').append(item.text).append('\n')
            }
            file.writeText(sb.toString(), Charsets.UTF_8)
        } catch (_: Throwable) {
        }
    }

    companion object {
        fun normalizeCode(raw: String): String =
            raw.trim().lowercase().filter { it in 'a'..'z' }
    }
}
