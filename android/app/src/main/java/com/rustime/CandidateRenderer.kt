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
        val stripFrame = view.findViewById<View>(R.id.candidateStripFrame)
        val barBg = service.themedColor(R.color.kb_bg)
        val isNight = android.graphics.Color.luminance(barBg) < 0.2f
        val edgeFade = CandidateEdgeFadeDrawable(
            isNight = isNight,
            bgColor = barBg,
        )
        stripFrame?.foreground = edgeFade
        val updateEdgeFade = {
            val hsv = hsvCandidates
            edgeFade.showLeftFade = hsv != null && hsv.canScrollHorizontally(-1)
            edgeFade.showRightFade = hsv != null && hsv.canScrollHorizontally(1)
        }
        hsvCandidates?.setOnScrollChangeListener { _, _, _, _, _ -> updateEdgeFade() }
        candidateContainer?.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            hsvCandidates?.post { updateEdgeFade() }
        }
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
        val emojiCatFrame = view.findViewById<android.widget.FrameLayout>(R.id.emojiCategoryFrame)
        val hsvEmojiCategories = view.findViewById<HorizontalScrollView>(R.id.hsvEmojiCategories)
        val kbBg = service.themedColor(R.color.kb_bg)
        val emojiEdgeFade = CandidateEdgeFadeDrawable(
            isNight = android.graphics.Color.luminance(kbBg) < 0.2f,
            bgColor = kbBg,
        )
        emojiCatFrame?.foreground = emojiEdgeFade
        val updateEmojiEdgeFade = {
            emojiEdgeFade.showLeftFade = hsvEmojiCategories != null && hsvEmojiCategories.canScrollHorizontally(-1)
            emojiEdgeFade.showRightFade = hsvEmojiCategories != null && hsvEmojiCategories.canScrollHorizontally(1)
        }
        hsvEmojiCategories?.setOnScrollChangeListener { _, _, _, _, _ -> updateEmojiEdgeFade() }
        emojiCategoryContainer?.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            hsvEmojiCategories?.post { updateEmojiEdgeFade() }
        }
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
            val prefs = service.getSharedPreferences(KeyCustom.PREFS_NAME, android.content.Context.MODE_PRIVATE)
            val symbols = KeyCustom.getT9SidebarSymbols(prefs)
            symbols.forEachIndexed { index, sym ->
                if (index > 0) {
                    sylContainer.addView(createHorizontalHairline(service.dp(10)))
                }
                val btn = createSidebarItem(sym, selected = false) {}
                attachSidebarReorderTouch(
                    item = btn,
                    indexInList = index,
                    currentSymbols = symbols,
                    container = sylContainer,
                    onTap = {
                        if (service.nativeIme.getState().digits.isNotEmpty()) {
                            service.applyImeState(service.nativeIme.commitTopOrSpace())
                        }
                        service.commitSmartSymbol(sym, recordUsage = true)
                        service.applyImeState(service.nativeIme.clearAssociations())
                    },
                    onSave = { KeyCustom.saveT9SidebarSymbols(prefs, it) },
                    onRebuild = { refreshT9IdleSidebarIfIdle() },
                )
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

    private var sbDragActive = false
    private var sbDragItem: TextView? = null
    private var sbDragFromIndex = -1
    private var sbDragInsertPos = -1
    private var sbDownRawY = 0f
    private var sbDownScrollY = 0f

    private class SidebarIndicatorDrawable(
        private val lineColor: Int,
        private val lineThickness: Float,
        private val marginPx: Float,
    ) : android.graphics.drawable.Drawable() {
        var lineY = -1f
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = lineColor
            style = Paint.Style.FILL
        }

        override fun draw(canvas: android.graphics.Canvas) {
            if (lineY < 0f) return
            canvas.drawRect(
                bounds.left + marginPx,
                lineY - lineThickness / 2f,
                bounds.right - marginPx,
                lineY + lineThickness / 2f,
                paint,
            )
        }

        override fun setAlpha(alpha: Int) {}
        override fun setColorFilter(colorFilter: android.graphics.ColorFilter?) {}
        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = android.graphics.PixelFormat.TRANSLUCENT
    }

    internal fun populateMathSidebar() {
        val container = mathSymbolContainer ?: return
        sbDragActive = false
        sbDragItem = null
        container.background = null
        container.removeAllViews()
        val prefs = service.getSharedPreferences(KeyCustom.PREFS_NAME, android.content.Context.MODE_PRIVATE)
        val symbols = KeyCustom.getSidebarSymbols(prefs)
        symbols.forEachIndexed { index, sym ->
            if (index > 0) {
                container.addView(createHorizontalHairline(service.dp(10)))
            }
            val btn = createSidebarItem(sym, selected = false) {}
            attachSidebarReorderTouch(
                item = btn,
                indexInList = index,
                currentSymbols = symbols,
                container = container,
                onTap = {
                    service.currentInputConnection?.commitText(sym, 1)
                    service.symbolCatalog.recordUsage(sym)
                },
                onSave = { KeyCustom.saveSidebarSymbols(prefs, it) },
                onRebuild = { populateMathSidebar() },
            )
            container.addView(btn)
        }
    }

    internal fun refreshT9IdleSidebarIfIdle() {
        if (sbDragActive) return
        val st = service.nativeIme.cachedState ?: return
        if (st.digits.isEmpty()) {
            renderT9CandidatesAndSidebar(st)
        }
    }

    @android.annotation.SuppressLint("ClickableViewAccessibility")
    internal fun attachSidebarReorderTouch(
        item: TextView,
        indexInList: Int,
        currentSymbols: List<String>,
        container: LinearLayout,
        onTap: () -> Unit,
        onSave: (List<String>) -> Unit,
        onRebuild: () -> Unit,
    ) {
        val touchSlop = android.view.ViewConfiguration.get(service).scaledTouchSlop
        val scrollView = container.parent as? ScrollView
        var downRawX = 0f
        var downRawY = 0f
        var longPressCancelled = true
        var movedBeforeLongPress = false
        var itemDownScrollY = 0f
        var pendingFromIdx = -1
        var lastFingerRawY = 0f

        val autoScrollRunnable = object : Runnable {
            override fun run() {
                if (!sbDragActive || sbDragItem !== item || !item.isAttachedToWindow) return
                val sv = scrollView ?: return
                val loc = IntArray(2)
                sv.getLocationOnScreen(loc)
                val localY = lastFingerRawY - loc[1]
                val edge = service.dp(26)
                when {
                    localY < edge -> sv.scrollBy(0, -service.dp(6))
                    localY > sv.height - edge -> sv.scrollBy(0, service.dp(6))
                }
                updateDragPosition(item, container, lastFingerRawY)
                item.postDelayed(this, 32L)
            }
        }

        val longPressRunnable = Runnable {
            if (longPressCancelled || movedBeforeLongPress || sbDragActive) return@Runnable
            sbDragActive = true
            sbDragItem = item
            sbDragFromIndex = indexInList
            sbDragInsertPos = indexInList
            sbDownRawY = downRawY
            sbDownScrollY = itemDownScrollY
            item.parent?.requestDisallowInterceptTouchEvent(true)
            item.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            item.translationZ = service.dp(8).toFloat()
            item.elevation = service.dp(8).toFloat()
            item.scaleX = 1.06f
            item.scaleY = 1.06f
            item.background = hostRounded(
                service.themedColor(R.color.key_face),
                service.dp(6).toFloat(),
                service.themedColor(R.color.app_accent),
                maxOf(1, service.dp(1)),
            )
            val indicator = SidebarIndicatorDrawable(
                service.themedColor(R.color.app_accent),
                maxOf(2f, service.dp(2).toFloat()),
                service.dp(6).toFloat(),
            )
            container.background = indicator
            lastFingerRawY = downRawY
            updateDragPosition(item, container, lastFingerRawY)
            item.postDelayed(autoScrollRunnable, 120L)
        }

        fun stopVisualDrag() {
            item.removeCallbacks(longPressRunnable)
            item.removeCallbacks(autoScrollRunnable)
            item.translationY = 0f
            item.translationZ = 0f
            item.scaleX = 1f
            item.scaleY = 1f
            item.elevation = 0f
            item.background = service.themedContext().getDrawable(R.drawable.borderless_item_bg)
        }

        item.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                android.view.MotionEvent.ACTION_DOWN -> {
                    downRawX = event.rawX
                    downRawY = event.rawY
                    lastFingerRawY = downRawY
                    itemDownScrollY = scrollView?.scrollY?.toFloat() ?: 0f
                    longPressCancelled = false
                    movedBeforeLongPress = false
                    pendingFromIdx = indexInList
                    item.setBackgroundResource(R.drawable.borderless_item_bg)
                    item.isPressed = true
                    item.postDelayed(longPressRunnable, 400L)
                    true
                }
                android.view.MotionEvent.ACTION_MOVE -> {
                    lastFingerRawY = event.rawY
                    if (sbDragActive && sbDragItem === item) {
                        item.isPressed = false
                        item.translationY = event.rawY - sbDownRawY
                        updateDragPosition(item, container, event.rawY)
                        return@setOnTouchListener true
                    }
                    val dx = kotlin.math.abs(event.rawX - downRawX)
                    val dy = kotlin.math.abs(event.rawY - downRawY)
                    if (dy > touchSlop || dx > touchSlop) {
                        movedBeforeLongPress = true
                        longPressCancelled = true
                        item.removeCallbacks(longPressRunnable)
                        item.isPressed = false
                        return@setOnTouchListener false
                    }
                    true
                }
                android.view.MotionEvent.ACTION_UP -> {
                    longPressCancelled = true
                    item.isPressed = false
                    item.removeCallbacks(longPressRunnable)
                    item.removeCallbacks(autoScrollRunnable)
                    if (sbDragActive && sbDragItem === item) {
                        val fromIdx = pendingFromIdx
                        val insertPos = sbDragInsertPos.coerceIn(0, currentSymbols.size - 1)
                        stopVisualDrag()
                        sbDragActive = false
                        sbDragItem = null
                        container.background = null
                        val next = currentSymbols.toMutableList()
                        val removed = next.removeAt(fromIdx)
                        next.add(insertPos.coerceIn(0, next.size), removed)
                        if (next != currentSymbols) {
                            onSave(next)
                        }
                        onRebuild()
                    } else if (!movedBeforeLongPress) {
                        item.animate().cancel()
                        item.alpha = 1f
                        service.triggerKeyHaptic(v)
                        onTap()
                    } else {
                        stopVisualDrag()
                    }
                    true
                }
                android.view.MotionEvent.ACTION_CANCEL -> {
                    longPressCancelled = true
                    item.isPressed = false
                    item.removeCallbacks(longPressRunnable)
                    item.removeCallbacks(autoScrollRunnable)
                    if (sbDragActive && sbDragItem === item) {
                        stopVisualDrag()
                        sbDragActive = false
                        sbDragItem = null
                        container.background = null
                        onRebuild()
                    }
                    true
                }
                else -> true
            }
        }
    }

    private fun updateDragPosition(item: TextView, container: LinearLayout, fingerRawY: Float) {
        val loc = IntArray(2)
        container.getLocationOnScreen(loc)
        val pointerInContainer = fingerRawY - loc[1]
        val remainingItems = mutableListOf<View>()
        for (i in 0 until container.childCount) {
            val c = container.getChildAt(i)
            if (c is TextView && c !== item) remainingItems.add(c)
        }
        var insertPos = 0
        for (c in remainingItems) {
            val center = c.top + c.height / 2f
            if (center < pointerInContainer) insertPos++ else break
        }
        sbDragInsertPos = insertPos
        val lineY = when {
            remainingItems.isEmpty() -> 0f
            insertPos <= 0 -> remainingItems.first().top.toFloat() + 0.5f
            insertPos >= remainingItems.size -> remainingItems.last().bottom.toFloat() - 0.5f
            else -> (remainingItems[insertPos - 1].bottom + remainingItems[insertPos].top) / 2f
        }
        val bg = container.background
        if (bg is SidebarIndicatorDrawable) {
            bg.lineY = lineY
            container.invalidate()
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
        panels.syncClipHeaderState()

        if (panels.clipTabPhrases) {
            renderCommonPhrases(container)
            return
        }

        val items = service.clipboardStore.getItems()
        val unpinnedTexts = items.filter { !it.pinned }.mapTo(HashSet()) { it.text }
        panels.selectedClipTexts.retainAll(unpinnedTexts)
        if (panels.clipSelectionMode && panels.selectedClipTexts.isEmpty()) {
            panels.clearClipSelection()
            panels.syncClipHeaderState()
        }

        if (items.isEmpty()) {
            val empty = TextView(service.themedContext()).apply {
                text = "暂无剪贴板记录"
                setTextColor(service.themedColor(R.color.text_muted))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                gravity = Gravity.CENTER
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    service.dp(44),
                )
            }
            container.addView(empty)
            return
        }

        items.forEachIndexed { index, item ->
            if (index > 0 && !panels.clipSelectionMode) {
                container.addView(createHorizontalHairline(service.dp(10)))
            }
            val selected = panels.selectedClipTexts.contains(item.text)
            val isNightBar = android.graphics.Color.luminance(service.themedColor(R.color.kb_bg)) < 0.2f
            val row = LinearLayout(service.themedContext()).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                if (panels.clipSelectionMode && selected) {
                    isSelected = false
                    background = hostRounded(
                        androidx.core.graphics.ColorUtils.setAlphaComponent(
                            service.themedColor(R.color.app_accent),
                            if (isNightBar) 0x30 else 0x24,
                        ),
                        service.dp(6).toFloat(),
                    )
                } else {
                    setBackgroundResource(R.drawable.borderless_item_bg)
                    isSelected = item.pinned && !panels.clipSelectionMode
                }
                isClickable = true
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply {
                    if (panels.clipSelectionMode) {
                        marginStart = service.dp(4)
                        marginEnd = service.dp(4)
                        topMargin = service.dp(2)
                        bottomMargin = service.dp(2)
                    }
                }
                setPadding(service.dp(10), service.dp(6), service.dp(4), service.dp(6))
            }

            val tvText = TextView(service.themedContext()).apply {
                text = item.text
                setTextColor(
                    service.themedColor(
                        when {
                            panels.clipSelectionMode && item.pinned -> R.color.text_muted
                            item.pinned || selected -> R.color.text_primary
                            else -> R.color.text_secondary
                        },
                    ),
                )
                if (selected && panels.clipSelectionMode) typeface = Typeface.DEFAULT_BOLD
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(
                    0,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    1f,
                )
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
                    service.triggerKeyHaptic(it)
                    service.clipboardStore.togglePin(index)
                    renderClipboardItems()
                }
            }

            row.addView(tvText)
            row.addView(btnPin)

            if (!panels.clipSelectionMode) {
                val btnDel = ImageButton(service.themedContext()).apply {
                    setImageResource(R.drawable.ic_close)
                    setBackgroundResource(R.drawable.borderless_item_bg)
                    scaleType = android.widget.ImageView.ScaleType.CENTER_INSIDE
                    setPadding(service.dp(9), service.dp(9), service.dp(9), service.dp(9))
                    contentDescription = "删除"
                    layoutParams = LinearLayout.LayoutParams(service.dp(36), service.dp(36))
                    setOnClickListener {
                        service.triggerKeyHaptic(it)
                        service.clipboardStore.deleteAt(index)
                        renderClipboardItems()
                    }
                }
                row.addView(btnDel)
            }

            row.setOnClickListener {
                if (panels.clipSelectionMode) {
                    if (item.pinned) return@setOnClickListener
                    service.triggerKeyHaptic(it)
                    if (!panels.selectedClipTexts.remove(item.text)) {
                        panels.selectedClipTexts.add(item.text)
                    }
                    if (panels.selectedClipTexts.isEmpty()) {
                        panels.clearClipSelection()
                    }
                    renderClipboardItems()
                } else {
                    service.triggerKeyHaptic(it)
                    commitToolPanelText(item.text)
                }
            }
            container.addView(row)
        }
    }

    private fun renderCommonPhrases(container: LinearLayout) {
        val store = service.clipboardStore
        ClipboardStore.COMMON_PHRASES.forEachIndexed { index, (key, label) ->
            if (index > 0) {
                container.addView(createHorizontalHairline(service.dp(10)))
            }
            val value = store.getPhrase(key)
            val row = LinearLayout(service.themedContext()).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setBackgroundResource(R.drawable.borderless_item_bg)
                isClickable = true
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    service.dp(38),
                )
                setPadding(service.dp(12), 0, service.dp(8), 0)
            }
            val labelTv = TextView(service.themedContext()).apply {
                text = label
                setTextColor(service.themedColor(R.color.text_primary))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                maxLines = 1
            }
            val valueTv = TextView(service.themedContext()).apply {
                text = if (value.isBlank()) label else value
                setTextColor(service.themedColor(if (value.isBlank()) R.color.text_muted else R.color.text_secondary))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = service.dp(6)
                    marginEnd = service.dp(8)
                }
            }
            val btnEdit = TextView(service.themedContext()).apply {
                text = "修改"
                setTextColor(service.themedColor(R.color.text_secondary))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                gravity = Gravity.CENTER
                setBackgroundResource(R.drawable.key_action_bg)
                stateListAnimator = null
                isClickable = true
                layoutParams = LinearLayout.LayoutParams(service.dp(48), service.dp(28))
                setOnClickListener {
                    service.triggerKeyHaptic(it)
                    service.openCommonPhraseEditor(key)
                }
            }
            row.addView(labelTv)
            row.addView(valueTv)
            row.addView(btnEdit)
            row.setOnClickListener {
                service.triggerKeyHaptic(it)
                if (value.isBlank()) {
                    service.openCommonPhraseEditor(key)
                } else {
                    commitToolPanelText(value)
                }
            }
            container.addView(row)
        }
    }

    private fun commitToolPanelText(text: String) {
        val panels = service.panelController
        service.enWordPrefix.clear()
        service.lastCommittedWasSmartAsciiPunct = false
        service.suppressSmartPunctOnce = false
        service.currentInputConnection?.commitText(text, 1)
        panels.clearClipSelection()
        panels.activePanel = panels.clipReturnPanel
        panels.syncUi()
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
