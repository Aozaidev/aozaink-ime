package com.rustime

import android.graphics.Paint
import android.graphics.Typeface
import android.text.SpannableString
import android.text.Spanned
import android.text.TextUtils
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StyleSpan
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.HorizontalScrollView
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

internal class CandidateRenderer(
    private val service: RustImeService,
) {

    private var hsvCandidates: HorizontalScrollView? = null
    private var candidateContainer: LinearLayout? = null
    private var svCandExpand: ScrollView? = null
    private var candExpandGridContainer: LinearLayout? = null
    private var syllableContainer: LinearLayout? = null
    private var mathSymbolContainer: LinearLayout? = null
    private var svSymGrid: ScrollView? = null
    private var symGridContainer: LinearLayout? = null
    private var symCategoryContainer: LinearLayout? = null
    private var svEmojiGrid: ScrollView? = null
    private var emojiGridContainer: LinearLayout? = null
    private var emojiCategoryContainer: LinearLayout? = null
    private var clipboardListContainer: LinearLayout? = null

    internal fun bindViews(view: View) {
        hsvCandidates = view.findViewById(R.id.hsvCandidates)
        candidateContainer = view.findViewById(R.id.candidateContainer)
        svCandExpand = view.findViewById(R.id.svCandExpand)
        candExpandGridContainer = view.findViewById(R.id.candExpandGridContainer)
        syllableContainer = view.findViewById(R.id.syllableContainer)
        mathSymbolContainer = view.findViewById(R.id.mathSymbolContainer)
        svSymGrid = view.findViewById(R.id.svSymGrid)
        symGridContainer = view.findViewById(R.id.symGridContainer)
        symCategoryContainer = view.findViewById(R.id.symCategoryContainer)
        svEmojiGrid = view.findViewById(R.id.svEmojiGrid)
        emojiGridContainer = view.findViewById(R.id.emojiGridContainer)
        emojiCategoryContainer = view.findViewById(R.id.emojiCategoryContainer)
        clipboardListContainer = view.findViewById(R.id.clipboardListContainer)
    }

    private val resetHsvRunnable = Runnable {
        hsvCandidates?.let { hsv ->
            hsv.scrollTo(0, 0)
            hsv.fling(0)
            hsv.scrollTo(0, 0)
        }
    }

    private fun resetHorizontalScroll(hsv: HorizontalScrollView) {
        hsv.removeCallbacks(resetHsvRunnable)
        hsv.scrollTo(0, 0)
        hsv.fling(0)
        hsv.scrollTo(0, 0)
        hsv.post(resetHsvRunnable)
    }

    private fun resetVerticalScroll(sv: ScrollView) {
        sv.scrollTo(0, 0)
        sv.fling(0)
        sv.scrollTo(0, 0)
        sv.post {
            sv.scrollTo(0, 0)
            sv.fling(0)
            sv.scrollTo(0, 0)
        }
    }

    internal fun clearCandidateStrip() {
        candidateContainer?.removeAllViews()
        hsvCandidates?.let { resetHorizontalScroll(it) }
    }

    internal fun renderEnCandidates() {
        val container = candidateContainer ?: return
        val hsv = hsvCandidates ?: return
        container.removeAllViews()
        service.enCandidates.forEachIndexed { index, word ->
            if (index > 0) {
                container.addView(createVerticalHairline(service.dp(18)))
            }
            val item = TextView(service.themedContext()).apply {
                text = word
                setTextColor(
                    service.themedColor(if (index == 0) R.color.text_primary else R.color.text_secondary),
                )
                if (index == 0) typeface = Typeface.DEFAULT_BOLD
                setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f * service.fontScale())
                setBackgroundResource(R.drawable.candidate_item_bg)
                gravity = Gravity.CENTER
                setPadding(service.dp(9), 0, service.dp(9), 0)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                setOnClickListener {
                    service.triggerKeyHaptic(it)
                    service.selectEnCandidate(index)
                }
            }
            container.addView(item)
        }
        resetHorizontalScroll(hsv)
    }

    internal fun renderExpandedCandidates(imeState: ImeState) {
        val container = candExpandGridContainer ?: return
        val sv = svCandExpand ?: return
        val panels = service.panelController
        val hw = service.handwritingController
        container.removeAllViews()
        val isHw = panels.candExpandReturnPanel == ActivePanel.HANDWRITING ||
            (
                panels.candExpandReturnPanel == ActivePanel.T9_CHINESE &&
                    service.t9SurfaceHwEnabled &&
                    imeState.digits.isEmpty() &&
                    (hw.hwCandidates.isNotEmpty() || hw.hwReplacementCandidates.isNotEmpty())
                )
        val isEn = panels.candExpandReturnPanel == ActivePanel.EN_QWERTY
        val isZhSwype = panels.candExpandReturnPanel == ActivePanel.QWERTY_CHINESE &&
            imeState.digits.isEmpty() &&
            service.zhSwypeCandidates.isNotEmpty()
        val isT9Cand = !isHw && !isEn && !isZhSwype && imeState.digits.isNotEmpty()
        val items = when {
            isHw -> if (hw.hwCandidates.isNotEmpty()) hw.hwCandidates else hw.hwReplacementCandidates
            isEn -> service.enCandidates
            isZhSwype -> service.zhSwypeCandidates
            isT9Cand -> imeState.candidates
            else -> imeState.associations
        }
        val activeIdx = when {
            isHw -> if (hw.hwCandidates.isNotEmpty()) 0 else hw.hwSelectedReplacementIndex
            isEn || isZhSwype || isT9Cand -> 0
            else -> -1
        }
        if (items.isEmpty()) return

        val rowBudget = 5
        val rows = mutableListOf<List<Triple<Int, String, Int>>>()
        var currentRow = mutableListOf<Triple<Int, String, Int>>()
        var usedUnits = 0

        items.forEachIndexed { idx, word ->
            val cpLen = Character.codePointCount(word, 0, word.length)
            val units = if (isEn) {
                when {
                    cpLen <= 4 -> 1
                    cpLen <= 8 -> 2
                    else -> ((cpLen + 2) / 3).coerceIn(3, rowBudget)
                }
            } else {
                when {
                    cpLen <= 2 -> 1
                    cpLen <= 4 -> 2
                    else -> ((cpLen + 1) / 2).coerceIn(3, rowBudget)
                }
            }
            if (usedUnits > 0 && usedUnits + units > rowBudget) {
                rows.add(currentRow)
                currentRow = mutableListOf()
                usedUnits = 0
            }
            currentRow.add(Triple(idx, word, units))
            usedUnits += units
        }
        if (currentRow.isNotEmpty()) {
            rows.add(currentRow)
        }

        rows.forEachIndexed { rowIndex, rowItems ->
            if (rowIndex > 0) {
                container.addView(createHorizontalHairline(0))
            }
            val row = LinearLayout(service.themedContext()).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    service.dp(42),
                )
            }
            var rowUnits = 0
            rowItems.forEachIndexed { colIndex, (itemIndex, word, units) ->
                if (colIndex > 0) {
                    row.addView(createVerticalHairline(ViewGroup.LayoutParams.MATCH_PARENT))
                }
                rowUnits += units
                val selected = (itemIndex == activeIdx)
                val cpLen = Character.codePointCount(word, 0, word.length)
                val cell = TextView(service.themedContext()).apply {
                    text = word
                    setBackgroundResource(R.drawable.candidate_item_bg)
                    setTextColor(
                        service.themedColor(if (selected) R.color.text_primary else R.color.text_secondary),
                    )
                    if (selected) typeface = Typeface.DEFAULT_BOLD
                    setTextSize(
                        TypedValue.COMPLEX_UNIT_DIP,
                        (if (cpLen >= 6) 13.5f else 15.5f) * service.fontScale(),
                    )
                    gravity = Gravity.CENTER
                    maxLines = 1
                    ellipsize = TextUtils.TruncateAt.END
                    setPadding(service.dp(4), 0, service.dp(4), 0)
                    layoutParams = LinearLayout.LayoutParams(
                        0,
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        units.toFloat(),
                    )
                    setOnClickListener {
                        service.triggerKeyHaptic(it)
                        panels.activePanel = panels.candExpandReturnPanel
                        when {
                            isHw -> hw.selectHandwritingCandidate(itemIndex)
                            isEn -> service.selectEnCandidate(itemIndex)
                            isZhSwype -> service.selectZhSwypeCandidate(itemIndex)
                            isT9Cand -> service.applyImeState(service.nativeIme.selectCandidate(itemIndex))
                            else -> service.applyImeState(service.nativeIme.selectAssociation(itemIndex))
                        }
                    }
                    if (!isHw && !isEn && !isZhSwype && !(isT9Cand && imeState.digits.startsWith("1"))) {
                        setOnLongClickListener {
                            service.triggerKeyHaptic(it)
                            service.forgetCandidateWord(word, fromExpand = true)
                            true
                        }
                    }
                }
                row.addView(cell)
            }
            if (rowUnits < rowBudget) {
                row.addView(
                    View(service.themedContext()).apply {
                        layoutParams = LinearLayout.LayoutParams(
                            0,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            (rowBudget - rowUnits).toFloat(),
                        )
                    },
                )
            }
            container.addView(row)
        }
        resetVerticalScroll(sv)
    }

    internal fun renderHandwritingCandidates() {
        val container = candidateContainer ?: return
        val hsv = hsvCandidates ?: return
        val hw = service.handwritingController
        container.removeAllViews()
        val list = if (hw.hwCandidates.isNotEmpty()) hw.hwCandidates else hw.hwReplacementCandidates
        val activeIdx = if (hw.hwCandidates.isNotEmpty()) 0 else hw.hwSelectedReplacementIndex
        list.forEachIndexed { index, word ->
            if (index > 0) {
                container.addView(createVerticalHairline(service.dp(18)))
            }
            val selected = (index == activeIdx)
            val item = TextView(service.themedContext()).apply {
                text = word
                setTextColor(
                    service.themedColor(if (selected) R.color.text_primary else R.color.text_secondary),
                )
                if (selected) typeface = Typeface.DEFAULT_BOLD
                setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f * service.fontScale())
                setBackgroundResource(R.drawable.candidate_item_bg)
                gravity = Gravity.CENTER
                setPadding(service.dp(9), 0, service.dp(9), 0)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                setOnClickListener {
                    service.triggerKeyHaptic(it)
                    hw.selectHandwritingCandidate(index)
                }
            }
            container.addView(item)
        }
        resetHorizontalScroll(hsv)
    }

    internal fun renderT9CandidatesAndSidebar(state: ImeState) {
        val container = candidateContainer ?: return
        val hsv = hsvCandidates ?: return
        val panels = service.panelController
        val hw = service.handwritingController
        val showT9OverlayHw = panels.activePanel != ActivePanel.QWERTY_CHINESE &&
            !(panels.activePanel == ActivePanel.CAND_EXPAND && panels.candExpandReturnPanel == ActivePanel.QWERTY_CHINESE) &&
            service.t9SurfaceHwEnabled &&
            state.digits.isEmpty() &&
            (hw.hwCandidates.isNotEmpty() || hw.hwReplacementCandidates.isNotEmpty())
        val showZhSwype = (panels.activePanel == ActivePanel.QWERTY_CHINESE ||
            (panels.activePanel == ActivePanel.CAND_EXPAND && panels.candExpandReturnPanel == ActivePanel.QWERTY_CHINESE)) &&
            state.digits.isEmpty() &&
            service.zhSwypeCandidates.isNotEmpty()
        if (showT9OverlayHw) {
            renderHandwritingCandidates()
        } else if (showZhSwype) {
            container.removeAllViews()
            service.zhSwypeCandidates.forEachIndexed { index, word ->
                if (index > 0) {
                    container.addView(createVerticalHairline(service.dp(18)))
                }
                val item = TextView(service.themedContext()).apply {
                    text = word
                    setTextColor(
                        service.themedColor(if (index == 0) R.color.text_primary else R.color.text_secondary),
                    )
                    if (index == 0) typeface = Typeface.DEFAULT_BOLD
                    setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f * service.fontScale())
                    setBackgroundResource(R.drawable.candidate_item_bg)
                    gravity = Gravity.CENTER
                    setPadding(service.dp(9), 0, service.dp(9), 0)
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.MATCH_PARENT,
                    )
                    setOnClickListener {
                        service.triggerKeyHaptic(it)
                        service.selectZhSwypeCandidate(index)
                    }
                }
                container.addView(item)
            }
            resetHorizontalScroll(hsv)
        } else {
            container.removeAllViews()
            if (state.digits.isNotEmpty()) {
                val stripLimit = minOf(state.candidates.size, MAX_STRIP_CANDIDATES)
                for (index in 0 until stripLimit) {
                    val word = state.candidates[index]
                    if (index > 0) {
                        container.addView(createVerticalHairline(service.dp(18)))
                    }
                    val item = TextView(service.themedContext()).apply {
                        text = word
                        setTextColor(
                            service.themedColor(if (index == 0) R.color.text_primary else R.color.text_secondary),
                        )
                        if (index == 0) typeface = Typeface.DEFAULT_BOLD
                        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f * service.fontScale())
                        setBackgroundResource(R.drawable.candidate_item_bg)
                        gravity = Gravity.CENTER
                        setPadding(service.dp(9), 0, service.dp(9), 0)
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                        )
                        setOnClickListener {
                            service.triggerKeyHaptic(it)
                            service.applyImeState(service.nativeIme.selectCandidate(index))
                        }
                        if (!state.digits.startsWith("1")) {
                            setOnLongClickListener {
                                service.triggerKeyHaptic(it)
                                service.forgetCandidateWord(word, fromExpand = false)
                                true
                            }
                        }
                    }
                    container.addView(item)
                }
                resetHorizontalScroll(hsv)
            } else if (state.associations.isNotEmpty()) {
                state.associations.forEachIndexed { index, word ->
                    if (index > 0) {
                        container.addView(createVerticalHairline(service.dp(18)))
                    }
                    val item = TextView(service.themedContext()).apply {
                        text = word
                        setTextColor(service.themedColor(R.color.text_secondary))
                        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f * service.fontScale())
                        setBackgroundResource(R.drawable.candidate_item_bg)
                        gravity = Gravity.CENTER
                        setPadding(service.dp(9), 0, service.dp(9), 0)
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                        )
                        setOnClickListener {
                            service.triggerKeyHaptic(it)
                            service.applyImeState(service.nativeIme.selectAssociation(index))
                        }
                        setOnLongClickListener {
                            service.triggerKeyHaptic(it)
                            service.forgetCandidateWord(word, fromExpand = false)
                            true
                        }
                    }
                    container.addView(item)
                }
                resetHorizontalScroll(hsv)
            }
        }

        if (panels.activePanel == ActivePanel.QWERTY_CHINESE ||
            (panels.activePanel == ActivePanel.CAND_EXPAND && panels.candExpandReturnPanel == ActivePanel.QWERTY_CHINESE)
        ) {
            return
        }

        val sylContainer = syllableContainer ?: return
        sylContainer.removeAllViews()
        if (state.digits.isEmpty() || state.syllables.isEmpty()) {
            SymbolCatalog.T9_IDLE_SYMBOLS.forEachIndexed { index, sym ->
                if (index > 0) {
                    sylContainer.addView(createHorizontalHairline(service.dp(10)))
                }
                val btn = createSidebarItem(sym, selected = false) {
                    if (service.nativeIme.getState().digits.isNotEmpty()) {
                        service.applyImeState(service.nativeIme.commitTopOrSpace())
                    }
                    service.commitSmartSymbol(sym, recordUsage = true)
                    service.applyImeState(service.nativeIme.clearAssociations())
                }
                sylContainer.addView(btn)
            }
        } else {
            state.syllables.forEachIndexed { index, syl ->
                if (index > 0) {
                    sylContainer.addView(createHorizontalHairline(service.dp(10)))
                }
                val isLocked = syl == state.lockedSyllable
                val btn = createSidebarItem(syl, selected = isLocked) {
                    service.applyImeState(service.nativeIme.selectSyllable(syl))
                }
                sylContainer.addView(btn)
            }
        }
        (sylContainer.parent as? ScrollView)?.let { resetVerticalScroll(it) }
    }

    internal fun populateMathSidebar() {
        val container = mathSymbolContainer ?: return
        container.removeAllViews()
        SymbolCatalog.MATH_SIDEBAR_SYMBOLS.forEachIndexed { index, sym ->
            if (index > 0) {
                container.addView(createHorizontalHairline(service.dp(10)))
            }
            val btn = createSidebarItem(sym, selected = false) {
                service.currentInputConnection?.commitText(sym, 1)
                service.symbolCatalog.recordUsage(sym)
            }
            container.addView(btn)
        }
    }

    internal fun renderSymCategories() {
        val container = symCategoryContainer ?: return
        val panels = service.panelController
        container.removeAllViews()
        SymbolCategory.entries.forEachIndexed { index, cat ->
            if (index > 0) {
                container.addView(createVerticalHairline(service.dp(16)))
            }
            val active = (cat == panels.activeSymCategory)
            val tab = TextView(service.themedContext()).apply {
                text = cat.label
                setTextColor(
                    service.themedColor(if (active) R.color.text_primary else R.color.text_secondary),
                )
                if (active) typeface = Typeface.DEFAULT_BOLD
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                setBackgroundResource(R.drawable.borderless_item_bg)
                isSelected = active
                gravity = Gravity.CENTER
                setPadding(service.dp(13), 0, service.dp(13), 0)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                setOnClickListener {
                    panels.activeSymCategory = cat
                    renderSymCategories()
                    renderSymGrid()
                }
            }
            container.addView(tab)
        }
    }

    internal fun renderSymGrid() {
        val container = symGridContainer ?: return
        val sv = svSymGrid ?: return
        val panels = service.panelController
        container.removeAllViews()
        val symbols = service.symbolCatalog.getSymbols(panels.activeSymCategory)
        val rows = symbols.chunked(4)
        rows.forEachIndexed { rowIndex, rowItems ->
            if (rowIndex > 0) {
                container.addView(createHorizontalHairline(0))
            }
            val row = LinearLayout(service.themedContext()).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    service.dp(42),
                )
            }
            for (col in 0 until 4) {
                if (col > 0) {
                    row.addView(createVerticalHairline(ViewGroup.LayoutParams.MATCH_PARENT))
                }
                if (col < rowItems.size) {
                    val sym = rowItems[col]
                    val cell = TextView(service.themedContext()).apply {
                        text = sym
                        setBackgroundResource(R.drawable.borderless_item_bg)
                        setTextColor(service.themedColor(R.color.text_primary))
                        setTextSize(
                            TypedValue.COMPLEX_UNIT_SP,
                            if (sym.length >= 4) 12f else 16f,
                        )
                        gravity = Gravity.CENTER
                        maxLines = 1
                        ellipsize = TextUtils.TruncateAt.END
                        setPadding(service.dp(2), 0, service.dp(2), 0)
                        layoutParams = LinearLayout.LayoutParams(
                            0,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            1f,
                        )
                        setOnClickListener {
                            service.commitSmartSymbol(sym, recordUsage = true)
                            if (!panels.symLocked) {
                                panels.activePanel = panels.symReturnPanel
                                panels.syncUi()
                            }
                        }
                    }
                    row.addView(cell)
                } else {
                    val spacer = View(service.themedContext()).apply {
                        layoutParams = LinearLayout.LayoutParams(
                            0,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            1f,
                        )
                    }
                    row.addView(spacer)
                }
            }
            container.addView(row)
        }
        resetVerticalScroll(sv)
    }

    internal fun renderEmojiCategories() {
        val container = emojiCategoryContainer ?: return
        val panels = service.panelController
        container.removeAllViews()
        EmojiCategory.entries.forEachIndexed { index, cat ->
            if (index > 0) {
                container.addView(createVerticalHairline(service.dp(16)))
            }
            val active = (cat == panels.activeEmojiCategory)
            val tab = TextView(service.themedContext()).apply {
                text = cat.label
                setTextColor(
                    service.themedColor(if (active) R.color.text_primary else R.color.text_secondary),
                )
                if (active) typeface = Typeface.DEFAULT_BOLD
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                setBackgroundResource(R.drawable.borderless_item_bg)
                isSelected = active
                gravity = Gravity.CENTER
                setPadding(service.dp(12), 0, service.dp(12), 0)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                setOnClickListener {
                    service.triggerKeyHaptic(it)
                    panels.activeEmojiCategory = cat
                    renderEmojiCategories()
                    renderEmojiGrid()
                }
            }
            container.addView(tab)
        }
    }

    internal fun renderEmojiGrid() {
        val container = emojiGridContainer ?: return
        val sv = svEmojiGrid ?: return
        val panels = service.panelController
        container.removeAllViews()
        val emojis = service.emojiCatalog.getEmojis(panels.activeEmojiCategory)
        val rows = emojis.chunked(7)
        rows.forEach { rowItems ->
            val row = LinearLayout(service.themedContext()).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    service.dp(42),
                )
            }
            for (col in 0 until 7) {
                if (col < rowItems.size) {
                    val emoji = rowItems[col]
                    val cell = TextView(service.themedContext()).apply {
                        text = emoji
                        setBackgroundResource(R.drawable.borderless_item_bg)
                        setTextSize(TypedValue.COMPLEX_UNIT_DIP, 22f)
                        gravity = Gravity.CENTER
                        maxLines = 1
                        layoutParams = LinearLayout.LayoutParams(
                            0,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            1f,
                        )
                        setOnClickListener {
                            service.triggerKeyHaptic(it)
                            service.commitPanelEmoji(emoji)
                        }
                    }
                    row.addView(cell)
                } else {
                    val spacer = View(service.themedContext()).apply {
                        layoutParams = LinearLayout.LayoutParams(
                            0,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            1f,
                        )
                    }
                    row.addView(spacer)
                }
            }
            container.addView(row)
        }
        resetVerticalScroll(sv)
    }

    internal fun renderClipboardItems() {
        val container = clipboardListContainer ?: return
        val panels = service.panelController
        container.removeAllViews()
        val items = service.clipboardStore.getItems()
        if (items.isEmpty()) {
            val empty = TextView(service.themedContext()).apply {
                text = "暂无剪贴板记录\n复制文本后会自动出现在这里（仅本地保存）"
                setTextColor(service.themedColor(R.color.text_muted))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                gravity = Gravity.CENTER
                setPadding(service.dp(12), service.dp(52), service.dp(12), service.dp(12))
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }
            container.addView(empty)
            return
        }

        items.forEachIndexed { index, item ->
            if (index > 0) {
                container.addView(createHorizontalHairline(service.dp(10)))
            }
            val row = LinearLayout(service.themedContext()).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setBackgroundResource(R.drawable.borderless_item_bg)
                isSelected = item.pinned
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
                setPadding(service.dp(10), service.dp(6), service.dp(4), service.dp(6))
            }

            val tvText = TextView(service.themedContext()).apply {
                text = item.text
                setTextColor(
                    service.themedColor(if (item.pinned) R.color.text_primary else R.color.text_secondary),
                )
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(
                    0,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    1f,
                )
                setOnClickListener {
                    service.enWordPrefix.clear()
                    service.currentInputConnection?.commitText(item.text, 1)
                    panels.activePanel = panels.clipReturnPanel
                    panels.syncUi()
                }
            }

            val btnPin = ImageButton(service.themedContext()).apply {
                setImageResource(R.drawable.ic_pin)
                setBackgroundResource(R.drawable.borderless_item_bg)
                scaleType = android.widget.ImageView.ScaleType.CENTER_INSIDE
                setPadding(service.dp(8), service.dp(8), service.dp(8), service.dp(8))
                setColorFilter(
                    service.themedColor(if (item.pinned) R.color.text_primary else R.color.text_muted),
                )
                contentDescription = "置顶"
                layoutParams = LinearLayout.LayoutParams(service.dp(36), service.dp(36))
                setOnClickListener {
                    service.clipboardStore.togglePin(index)
                    renderClipboardItems()
                }
            }

            val btnDel = ImageButton(service.themedContext()).apply {
                setImageResource(R.drawable.ic_close)
                setBackgroundResource(R.drawable.borderless_item_bg)
                scaleType = android.widget.ImageView.ScaleType.CENTER_INSIDE
                setPadding(service.dp(9), service.dp(9), service.dp(9), service.dp(9))
                contentDescription = "删除"
                layoutParams = LinearLayout.LayoutParams(service.dp(36), service.dp(36))
                setOnClickListener {
                    service.clipboardStore.deleteAt(index)
                    renderClipboardItems()
                }
            }

            row.addView(tvText)
            row.addView(btnPin)
            row.addView(btnDel)
            container.addView(row)
        }
    }

    internal fun createSidebarItem(
        label: String,
        selected: Boolean,
        onClick: () -> Unit,
    ): TextView {
        return TextView(service.themedContext()).apply {
            text = label
            setTextColor(
                service.themedColor(if (selected) R.color.text_primary else R.color.text_secondary),
            )
            if (selected) typeface = Typeface.DEFAULT_BOLD
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f * service.fontScale())
            setBackgroundResource(R.drawable.borderless_item_bg)
            isSelected = selected
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                service.panelController.sidebarItemHeightPx(),
            )
            setOnClickListener {
                service.triggerKeyHaptic(it)
                onClick()
            }
        }
    }

    internal fun createVerticalHairline(heightPx: Int): View {
        return View(service.themedContext()).apply {
            setBackgroundColor(service.themedColor(R.color.kb_hairline))
            layoutParams = LinearLayout.LayoutParams(service.dp(1), heightPx)
        }
    }

    internal fun createHorizontalHairline(insetHorizontalPx: Int): View {
        return View(service.themedContext()).apply {
            setBackgroundColor(service.themedColor(R.color.kb_hairline))
            val lp = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, service.dp(1))
            lp.marginStart = insetHorizontalPx
            lp.marginEnd = insetHorizontalPx
            layoutParams = lp
        }
    }

    internal fun formatT9KeyLabel(digit: String, letters: String, btn: Button? = null): SpannableString {
        val text = "$digit\n$letters"
        val span = SpannableString(text)
        // Small subtle digit on top; bold primary pinyin letters below (width-fitted for wide system fonts).
        span.setSpan(RelativeSizeSpan(0.60f), 0, digit.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        span.setSpan(
            ForegroundColorSpan(service.themedColor(R.color.text_muted)),
            0,
            digit.length,
            Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
        )
        val lettersStart = digit.length + 1
        val baseScale = when {
            letters.length >= 4 -> 1.00f
            letters.length <= 2 -> 1.02f
            else -> 1.08f
        }
        var letterScale = baseScale
        if (btn != null && btn.width > 0) {
            val availWidth = (btn.width - btn.paddingLeft - btn.paddingRight - service.dp(6)).toFloat()
            if (availWidth > 0f) {
                val measurePaint = Paint(btn.paint).apply {
                    typeface = Typeface.create(btn.typeface, Typeface.BOLD)
                    textSize = btn.textSize * baseScale
                }
                val measured = measurePaint.measureText(letters)
                if (measured > availWidth) {
                    letterScale = (baseScale * (availWidth / measured)).coerceAtLeast(0.68f)
                }
            }
        }
        span.setSpan(StyleSpan(Typeface.BOLD), lettersStart, text.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        span.setSpan(RelativeSizeSpan(letterScale), lettersStart, text.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        span.setSpan(
            ForegroundColorSpan(service.themedColor(R.color.text_primary)),
            lettersStart,
            text.length,
            Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
        )
        return span
    }

    companion object {
        private const val MAX_STRIP_CANDIDATES = 32
    }
}
