package com.rustime

import android.content.Context
import org.json.JSONArray

enum class EmojiCategory(val label: String) {
    RECENT("最近"),
    COMMON("常用"),
    SMILEYS("笑脸"),
    GESTURES("手势"),
    ANIMALS("动物"),
    FOOD("食物"),
    FESTIVAL("节日"),
    OBJECTS("物品"),
}

class EmojiCatalog(context: Context) {

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val recentEmojis = mutableListOf<String>()

    init {
        loadRecent()
    }

    fun recordUsage(emoji: String) {
        if (emoji.isEmpty()) return
        recentEmojis.remove(emoji)
        recentEmojis.add(0, emoji)
        while (recentEmojis.size > MAX_RECENT) {
            recentEmojis.removeAt(recentEmojis.lastIndex)
        }
        val arr = JSONArray()
        recentEmojis.forEach { arr.put(it) }
        prefs.edit().putString(KEY_RECENT, arr.toString()).apply()
    }

    fun getEmojis(category: EmojiCategory): List<String> = when (category) {
        EmojiCategory.RECENT -> recentEmojis.toList()
        EmojiCategory.COMMON -> COMMON_EMOJIS
        EmojiCategory.SMILEYS -> SMILEY_EMOJIS
        EmojiCategory.GESTURES -> GESTURE_EMOJIS
        EmojiCategory.ANIMALS -> ANIMAL_EMOJIS
        EmojiCategory.FOOD -> FOOD_EMOJIS
        EmojiCategory.FESTIVAL -> FESTIVAL_EMOJIS
        EmojiCategory.OBJECTS -> OBJECT_EMOJIS
    }

    private fun loadRecent() {
        recentEmojis.clear()
        val raw = prefs.getString(KEY_RECENT, null)
        if (raw != null) {
            try {
                val arr = JSONArray(raw)
                for (i in 0 until arr.length()) {
                    val s = arr.optString(i, "")
                    if (s.isNotEmpty() && !recentEmojis.contains(s)) {
                        recentEmojis.add(s)
                    }
                }
            } catch (_: Exception) {
                recentEmojis.clear()
            }
        }
        if (recentEmojis.isEmpty()) {
            recentEmojis.addAll(DEFAULT_RECENT)
        }
    }

    companion object {
        private const val PREFS_NAME = "rust_ime_emoji"
        private const val KEY_RECENT = "recent_v1"
        private const val MAX_RECENT = 35

        private val DEFAULT_RECENT = listOf(
            "😂", "😊", "👍", "❤️", "🙏", "🌹", "🎉",
            "🐎", "👌", "😭", "😎", "💪", "🎂", "🧧",
            "😄", "🥰", "👏", "👋", "🔥", "✨", "☀️",
        )

        private val COMMON_EMOJIS = listOf(
            "😂", "🤣", "😊", "😄", "😁", "🥰", "😍",
            "😘", "🙂", "😉", "😅", "😭", "😢", "🥺",
            "😳", "🤔", "😎", "😴", "😠", "😱", "😮",
            "👍", "👌", "👏", "🙏", "💪", "🤝", "👋",
            "✌️", "❤️", "💔", "🌹", "💐", "🎉", "🎁",
            "🎂", "🧧", "💰", "🔥", "✨", "💯", "☀️",
            "🌙", "🌈", "🐎", "🐱", "🐶", "🍚", "☕",
        )

        private val SMILEY_EMOJIS = listOf(
            "😀", "😃", "😄", "😁", "😆", "😅", "🤣",
            "😂", "🙂", "🙃", "😉", "😊", "😇", "🥰",
            "😍", "🤩", "😘", "😗", "😚", "😙", "😋",
            "😛", "😜", "🤪", "😝", "🤑", "🤗", "🤭",
            "🤫", "🤔", "🤐", "🤨", "😐", "😑", "😶",
            "😏", "😒", "🙄", "😬", "😌", "😔", "😪",
            "🤤", "😴", "😷", "🤒", "🤕", "🤢", "🤮",
            "🤧", "🥵", "🥶", "😵", "🤯", "🤠", "🥳",
            "😎", "🤓", "🧐", "😕", "😟", "🙁", "😮",
            "😯", "😲", "😳", "🥺", "😦", "😧", "😨",
            "😰", "😥", "😢", "😭", "😱", "😖", "😣",
            "😞", "😓", "😩", "😫", "😤", "😡", "😠",
            "🤬", "😈", "👿", "💀", "💩", "🤡", "👻",
            "👽", "🤖", "❤️", "🧡", "💛", "💚", "💙",
            "💜", "🖤", "💔", "💕", "💖", "💗", "💓",
        )

        private val GESTURE_EMOJIS = listOf(
            "👋", "🤚", "🖐️", "✋", "🖖", "👌", "✌️",
            "🤞", "🤟", "🤘", "🤙", "👈", "👉", "👆",
            "👇", "☝️", "👍", "👎", "✊", "👊", "🤛",
            "🤜", "👏", "🙌", "👐", "🤲", "🤝", "🙏",
            "✍️", "💅", "💪", "👀", "👁️", "👅", "👄",
            "👶", "👧", "👦", "👩", "👨", "👵", "👴",
            "🙋", "🙇", "🤦", "🤷", "💃", "🕺", "🏃",
            "🚶", "🏊", "🚴", "🏋️", "🧘", "🫂", "💋",
        )

        private val ANIMAL_EMOJIS = listOf(
            "🐎", "🐴", "🦄", "🦓", "🐀", "🐭", "🐹",
            "🐿️", "🐮", "🐄", "🐃", "🐂", "🐯", "🦁",
            "🐰", "🐉", "🦕", "🦖", "🐍", "🐑", "🐐",
            "🐒", "🦍", "🐔", "🐓", "🐥", "🐶", "🐕",
            "🐷", "🐗", "🐱", "🐼", "🐻", "🐨", "🦊",
            "🐺", "🐘", "🦒", "🦛", "🦏", "🐫", "🦌",
            "🐟", "🐠", "🦈", "🐳", "🐬", "🐙", "🦑",
            "🦐", "🦞", "🦀", "🐢", "🐸", "🐊", "🦎",
            "🐦", "🕊️", "🦅", "🦉", "🦆", "🦢", "🐧",
            "🦚", "🦜", "🦩", "🦇", "🦔", "🦋", "🐝",
            "🐞", "🐜", "🕷️", "🦂", "🐌", "🐛", "🐾",
        )

        private val FOOD_EMOJIS = listOf(
            "🍚", "🍜", "🍲", "🥟", "🍢", "🍣", "🍛",
            "🍱", "🥗", "🥩", "🥓", "🍗", "🍔", "🍕",
            "🍟", "🌭", "🥪", "🍞", "🥐", "🍳", "🥚",
            "🧀", "🍿", "🍩", "🍪", "🍫", "🍬", "🍭",
            "🍯", "🍦", "🍨", "🎂", "🍰", "🧁", "🥧",
            "🥮", "☕", "🍵", "🥛", "🍺", "🍻", "🍷",
            "🍾", "🍸", "🥤", "🍎", "🍏", "🍐", "🍊",
            "🍋", "🍌", "🍉", "🍇", "🍓", "🍈", "🍒",
            "🍑", "🥭", "🍍", "🥥", "🥝", "🥑", "🍅",
            "🍆", "🥔", "🥕", "🌽", "🌶️", "🥒", "🥦",
            "🍄", "🥜", "🌰", "🍴", "🥢", "🥄", "🍽️",
        )

        private val FESTIVAL_EMOJIS = listOf(
            "🧧", "🧨", "🎆", "🎇", "🏮", "🎉", "🎊",
            "🎈", "🎁", "🎀", "🎂", "🎄", "🎅", "🎃",
            "🎑", "🎏", "🎋", "🎍", "🏆", "🥇", "🥈",
            "🥉", "🏅", "👑", "💎", "💍", "💒", "💐",
            "🌸", "💮", "🌹", "🌺", "🌻", "🌼", "🌷",
            "🍀", "🌿", "🍁", "🍂", "🍃", "☀️", "🌤️",
            "⛅", "☁️", "🌧️", "⛈️", "❄️", "☃️", "🌈",
            "🌙", "⭐", "🌟", "✨", "⚡", "🔥", "💯",
        )

        private val OBJECT_EMOJIS = listOf(
            "📱", "📞", "💻", "⌨️", "🖱️", "🖨️", "📺",
            "📷", "🎬", "🎵", "🎶", "🎤", "🎧", "🎸",
            "🎹", "🥁", "🎮", "📚", "📖", "📝", "✏️",
            "🖊️", "🎨", "✂️", "🎓", "💼", "💬", "📧",
            "✉️", "📦", "📅", "⏰", "⌚", "⏳", "💡",
            "🔋", "🔒", "🔓", "🔑", "🔍", "🗑️", "💉",
            "💊", "🌡️", "☂️", "👜", "🎒", "👛", "👕",
            "🧥", "👗", "👖", "👟", "👠", "🧢", "👓",
            "💄", "🚗", "🚕", "🚌", "🚑", "🚒", "🚓",
            "🚚", "🚲", "🏍️", "🚇", "🚆", "🚄", "✈️",
            "🚀", "🚢", "⛵", "🏠", "🏫", "🏥", "🏦",
            "🏨", "🏢", "🏰", "⚽", "🏀", "🏐", "⚾",
            "🎾", "🏓", "🏸", "🎱", "🎳", "🀄", "🎲",
            "🎯", "💰", "💵", "💳", "✅", "❌", "⚠️",
        )
    }
}
