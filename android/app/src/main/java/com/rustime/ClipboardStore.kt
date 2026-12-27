package com.rustime

import android.content.ClipboardManager
import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

data class ClipboardItem(
    val text: String,
    val pinned: Boolean,
    val timestampMs: Long,
)

class ClipboardStore(private val context: Context) {

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val clipboardManager =
        context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager

    private val items = mutableListOf<ClipboardItem>()
    private var listener: ClipboardManager.OnPrimaryClipChangedListener? = null
    private var onChangedCallback: (() -> Unit)? = null
    private var latestClipText: String? = null
    private var latestClipCopiedAtMs: Long = 0L
    private var latestClipDismissed: Boolean = true
    private var lastSystemClipTs: Long = -1L
    private val latestClipShownApps = LinkedHashSet<String>()

    init {
        loadFromPrefs()
    }

    fun startListening(onChanged: () -> Unit) {
        onChangedCallback = onChanged
        syncLatestClip()
        if (listener == null) {
            val l = ClipboardManager.OnPrimaryClipChangedListener {
                if (syncLatestClip()) {
                    onChangedCallback?.invoke()
                }
            }
            listener = l
            clipboardManager.addPrimaryClipChangedListener(l)
        }
    }

    fun stopListening() {
        listener?.let { clipboardManager.removePrimaryClipChangedListener(it) }
        listener = null
        onChangedCallback = null
    }

    fun syncLatestClip(): Boolean {
        val clip = clipboardManager.primaryClip ?: return false
        val desc = clip.description
        val isSensitive = desc?.extras?.getBoolean("android.content.extra.IS_SENSITIVE", false) == true
        if (isSensitive || clip.itemCount <= 0) {
            return false
        }
        val text = clip.getItemAt(0).coerceToText(context)?.toString() ?: return false
        if (text.isBlank()) {
            return false
        }
        val clipped = if (text.length > MAX_ITEM_CHARS) text.take(MAX_ITEM_CHARS) else text
        val sysTs = desc?.timestamp ?: 0L
        val now = System.currentTimeMillis()
        val effectiveTs = if (sysTs > 0L && sysTs <= now) sysTs else now
        val isNewEvent = (sysTs > 0L && sysTs != lastSystemClipTs) || clipped != latestClipText
        if (isNewEvent) {
            if (sysTs > 0L) {
                lastSystemClipTs = sysTs
            }
            if (now - effectiveTs <= QUICK_PASTE_WINDOW_MS) {
                latestClipText = clipped
                latestClipCopiedAtMs = effectiveTs
                latestClipDismissed = false
                latestClipShownApps.clear()
            } else {
                latestClipText = clipped
                latestClipDismissed = true
            }
        }
        return addOrPromote(clipped)
    }

    fun onInputSessionStart(hostPackage: String?) {
        val text = latestClipText ?: return
        if (text.isEmpty() || latestClipDismissed) return
        val now = System.currentTimeMillis()
        if (now - latestClipCopiedAtMs > QUICK_PASTE_WINDOW_MS) {
            latestClipDismissed = true
            return
        }
        val pkg = hostPackage?.takeIf { it.isNotBlank() } ?: "_unknown"
        latestClipShownApps.add(pkg)
        if (latestClipShownApps.size > MAX_QUICK_PASTE_APPS) {
            latestClipDismissed = true
        }
    }

    fun getQuickPasteCandidate(): String? {
        val text = latestClipText ?: return null
        if (latestClipDismissed || text.isEmpty()) return null
        if (System.currentTimeMillis() - latestClipCopiedAtMs > QUICK_PASTE_WINDOW_MS) {
            latestClipDismissed = true
            return null
        }
        return text
    }

    fun quickPasteRemainingMs(): Long {
        if (getQuickPasteCandidate() == null) return 0L
        return (QUICK_PASTE_WINDOW_MS - (System.currentTimeMillis() - latestClipCopiedAtMs)).coerceAtLeast(0L)
    }

    fun dismissQuickPaste() {
        latestClipDismissed = true
    }

    fun getItems(): List<ClipboardItem> = items.toList()

    fun togglePin(index: Int) {
        val item = items.getOrNull(index) ?: return
        items[index] = item.copy(pinned = !item.pinned)
        sortAndSave()
    }

    fun deleteAt(index: Int) {
        if (index in items.indices) {
            items.removeAt(index)
            saveToPrefs()
        }
    }

    fun clearUnpinned() {
        items.removeAll { !it.pinned }
        saveToPrefs()
    }

    fun deleteUnpinnedByText(texts: Set<String>) {
        if (texts.isEmpty()) return
        val before = items.size
        items.removeAll { !it.pinned && it.text in texts }
        if (items.size != before) {
            saveToPrefs()
        }
    }

    fun getPhrase(key: String): String = prefs.getString("phrase_$key", "") ?: ""

    fun savePhrase(key: String, value: String) {
        prefs.edit().putString("phrase_$key", value.trim()).apply()
    }

    private fun addOrPromote(text: String): Boolean {
        val clipped = if (text.length > MAX_ITEM_CHARS) text.take(MAX_ITEM_CHARS) else text
        val existingIdx = items.indexOfFirst { it.text == clipped }
        if (existingIdx == 0) {
            return false
        }
        val wasPinned = if (existingIdx >= 0) {
            val old = items.removeAt(existingIdx)
            old.pinned
        } else {
            false
        }
        items.add(
            0,
            ClipboardItem(
                text = clipped,
                pinned = wasPinned,
                timestampMs = System.currentTimeMillis(),
            ),
        )
        sortAndTrim()
        saveToPrefs()
        return true
    }

    private fun sortAndSave() {
        sortAndTrim()
        saveToPrefs()
    }

    private fun sortAndTrim() {
        items.sortWith(
            compareByDescending<ClipboardItem> { it.pinned }
                .thenByDescending { it.timestampMs },
        )
        while (items.size > MAX_ITEMS) {
            val lastUnpinned = items.indexOfLast { !it.pinned }
            if (lastUnpinned >= 0) {
                items.removeAt(lastUnpinned)
            } else {
                items.removeAt(items.lastIndex)
            }
        }
    }

    private fun loadFromPrefs() {
        items.clear()
        val raw = prefs.getString(KEY_ITEMS, null) ?: return
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                val text = obj.optString("text", "")
                if (text.isNotEmpty()) {
                    items.add(
                        ClipboardItem(
                            text = text,
                            pinned = obj.optBoolean("pinned", false),
                            timestampMs = obj.optLong("ts", 0L),
                        ),
                    )
                }
            }
            sortAndTrim()
        } catch (_: Exception) {
            items.clear()
        }
    }

    private fun saveToPrefs() {
        val arr = JSONArray()
        for (item in items) {
            val obj = JSONObject()
            obj.put("text", item.text)
            obj.put("pinned", item.pinned)
            obj.put("ts", item.timestampMs)
            arr.put(obj)
        }
        prefs.edit().putString(KEY_ITEMS, arr.toString()).apply()
    }

    companion object {
        private const val PREFS_NAME = "rust_ime_clipboard"
        private const val KEY_ITEMS = "items_v1"
        private const val MAX_ITEMS = 30
        private const val MAX_ITEM_CHARS = 2000
        private const val QUICK_PASTE_WINDOW_MS = 60_000L
        private const val MAX_QUICK_PASTE_APPS = 2

        val COMMON_PHRASES: List<Pair<String, String>> = listOf(
            "phone" to "手机",
            "email" to "邮箱",
            "home" to "家庭地址",
            "company" to "公司地址",
            "school" to "学校地址",
            "invoice" to "发票",
        )
    }
}
