package com.rustime

import android.annotation.SuppressLint
import android.graphics.Typeface
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.hypot

internal enum class T9FlickMode {
    PINYIN_LETTER,
    DIRECT_ENGLISH,
}

internal enum class FlickDir {
    LEFT,
    UP,
    RIGHT,
    DOWN,
}

internal class TouchGestureRouter(
    private val service: RustImeService,
) {

    private var keyboardRoot: FrameLayout? = null
    private var flickOverlay: FrameLayout? = null

    private var enKeysStr = ""
    private var enRects = FloatArray(0)
    private var enNormKeyCenters = FloatArray(0)
    private var t9KeysStr = ""
    private var t9Rects = FloatArray(0)

    internal fun bindOverlays(keyboardRoot: FrameLayout, flickOverlay: FrameLayout) {
        this.keyboardRoot = keyboardRoot
        this.flickOverlay = flickOverlay
    }

    private var quickMenuCleanup: (() -> Unit)? = null

    internal fun dismissQuickMenu() {
        val c = quickMenuCleanup
        quickMenuCleanup = null
        c?.invoke()
    }

    @SuppressLint("ClickableViewAccessibility")
    internal fun attachT9DigitGridTouch(
        t9DigitGrid: LinearLayout,
        t9DigitButtons: List<Button>,
        t9HwOverlay: HandwritingCanvasView,
        t9LabelSpecs: List<Pair<Button, Pair<String, String>>>,
    ) {
        var lastT9BtnWidth = 0
        t9DigitGrid.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            rebuildT9Rects(t9DigitButtons, t9DigitGrid)
            val curW = t9DigitButtons.firstOrNull()?.width ?: 0
            if (curW > 0 && curW != lastT9BtnWidth) {
                lastT9BtnWidth = curW
                for ((btn, pair) in t9LabelSpecs) {
                    btn.text = service.candidateRenderer.formatT9KeyLabel(pair.first, pair.second, btn)
                }
            }
        }

        var activePointerId = MotionEvent.INVALID_POINTER_ID
        var activePressedBtn: Button? = null
        var downX = 0f
        var downY = 0f
        var downTimeMs = 0L
        var lastT9TapUpTimeMs = 0L
        var peakT9Major = 0f
        var peakT9Minor = 0f
        var downBtn: Button? = null
        var downDigit: Char? = null
        var inFlick = false
        var holdFlickArmed = false
        var movedBeyondTap = false
        var inSurfaceHwStroke = false

        val dragStartPx = service.dp(14).toFloat()
        val holdFlickDelayMs = 180L
        val holdFlickActivatePx = service.dp(16).toFloat()
        val instantFlickActivatePx = service.dp(20).toFloat()
        val commitPx = service.dp(20).toFloat()

        val holdFlickRunnable = Runnable {
            val d = downDigit
            val anchor = downBtn
            if (!inSurfaceHwStroke &&
                !movedBeyondTap &&
                activePointerId != MotionEvent.INVALID_POINTER_ID &&
                anchor != null &&
                d != null &&
                d in '1'..'9'
            ) {
                holdFlickArmed = true
                service.triggerKeyHaptic(anchor)
            }
        }

        fun commitT9Pointer(
            upX: Float,
            upY: Float,
            upTimeMs: Long,
            startX: Float,
            startY: Float,
            startTimeMs: Long,
            majorPx: Float,
            minorPx: Float,
            dChar: Char?,
            wasFlick: Boolean,
        ) {
            service.handwritingController.clearReplacementState()
            if (wasFlick && dChar != null && dChar in '1'..'9') {
                val dx = upX - startX
                val dy = upY - startY
                if (hypot(dx, dy) >= commitPx) {
                    val dir = resolveFlickDir(dx, dy)
                    val letter = t9FlickLetter(dChar, dir)
                    if (letter != null) {
                        if (letter in '0'..'9') {
                            if (service.nativeIme.hasComposingDigits()) {
                                service.applyImeState(service.nativeIme.commitTopOrSpace())
                            }
                            service.currentInputConnection?.commitText(letter.toString(), 1)
                            service.applyImeState(service.nativeIme.clearAssociations())
                        } else if (service.t9FlickMode == T9FlickMode.PINYIN_LETTER) {
                            service.applyImeState(service.nativeIme.inputExactLetter(letter))
                        } else {
                            service.currentInputConnection?.finishComposingText()
                            service.nativeIme.clear()
                            service.nativeIme.clearAssociations()
                            service.currentInputConnection?.commitText(letter.toString(), 1)
                            service.panelController.syncUi()
                        }
                    }
                }
            } else {
                if (t9Rects.isEmpty()) rebuildT9Rects(t9DigitButtons, t9DigitGrid)
                val gw = t9DigitGrid.width.toFloat()
                val gh = t9DigitGrid.height.toFloat()
                if (service.t9SpatialModelReady && service.dynamicHitboxEnabled && gw > 1f && gh > 1f && t9Rects.size >= 36) {
                    val rectsNorm = FloatArray(36)
                    for (k in 0 until 9) {
                        val idx = t9KeysStr.indexOf(('1' + k))
                        if (idx >= 0 && idx * 4 + 3 < t9Rects.size) {
                            val cx = t9Rects[idx * 4]
                            val cy = t9Rects[idx * 4 + 1]
                            val bw = t9Rects[idx * 4 + 2]
                            val bh = t9Rects[idx * 4 + 3]
                            rectsNorm[k * 4] = (cx - bw * 0.5f) / gw
                            rectsNorm[k * 4 + 1] = (cy - bh * 0.5f) / gh
                            rectsNorm[k * 4 + 2] = (cx + bw * 0.5f) / gw
                            rectsNorm[k * 4 + 3] = (cy + bh * 0.5f) / gh
                        } else {
                            val col = k % 3
                            val row = k / 3
                            rectsNorm[k * 4] = col / 3f
                            rectsNorm[k * 4 + 1] = row / 3f
                            rectsNorm[k * 4 + 2] = (col + 1) / 3f
                            rectsNorm[k * 4 + 3] = (row + 1) / 3f
                        }
                    }
                    val majNormRaw = majorPx / gw
                    val minNormRaw = minorPx / gh
                    val hasArea = majorPx > 1.5f && minorPx > 1.5f &&
                        majNormRaw in 0.03f..1.20f && minNormRaw in 0.03f..1.50f
                    val ikiMs = if (service.nativeIme.hasComposingDigits() && lastT9TapUpTimeMs > 0L) {
                        (startTimeMs - lastT9TapUpTimeMs).coerceAtLeast(0L).toFloat()
                    } else {
                        0f
                    }
                    lastT9TapUpTimeMs = upTimeMs
                    val durMs = (upTimeMs - startTimeMs).coerceAtLeast(0L).toFloat()
                    service.applyImeState(
                        service.nativeIme.inputT9Tap(
                            downX = startX / gw,
                            downY = startY / gh,
                            upX = upX / gw,
                            upY = upY / gh,
                            majorNorm = if (hasArea) majNormRaw else 0f,
                            minorNorm = if (hasArea) minNormRaw else 0f,
                            hasArea = hasArea,
                            durMs = durMs,
                            ikiMs = ikiMs,
                            aspect = gw / gh,
                            rectsNorm = rectsNorm,
                        ),
                    )
                } else {
                    val resolved = service.nativeIme.resolveT9Key(upX, upY, t9KeysStr, t9Rects)
                    val fallback = findNearestButton(upX, upY, t9DigitButtons, t9DigitGrid)
                        ?.tag?.toString()?.firstOrNull()
                    val digit = resolved ?: fallback
                    if (digit != null) {
                        service.applyImeState(service.nativeIme.inputDigit(digit))
                    }
                }
            }
        }

        t9DigitGrid.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    service.repeatHandler.removeCallbacks(holdFlickRunnable)
                    activePointerId = event.getPointerId(0)
                    downX = event.getX(0)
                    downY = event.getY(0)
                    downTimeMs = event.eventTime
                    peakT9Major = event.getTouchMajor(0)
                    peakT9Minor = event.getTouchMinor(0)
                    inFlick = false
                    holdFlickArmed = false
                    movedBeyondTap = false
                    inSurfaceHwStroke = false

                    if (service.t9SurfaceHwEnabled &&
                        !service.nativeIme.hasComposingDigits() &&
                        t9HwOverlay.hasUncommittedStrokes()
                    ) {
                        inSurfaceHwStroke = true
                        activePressedBtn?.isPressed = false
                        activePressedBtn = null
                        downBtn = null
                        downDigit = null
                        t9HwOverlay.beginExternalStroke(downX, downY, downTimeMs)
                        return@setOnTouchListener true
                    }

                    downBtn = findNearestButton(downX, downY, t9DigitButtons, t9DigitGrid)
                    downDigit = downBtn?.tag?.toString()?.firstOrNull()
                    activePressedBtn?.isPressed = false
                    activePressedBtn = downBtn
                    activePressedBtn?.isPressed = true
                    service.triggerKeyHaptic(downBtn ?: t9DigitGrid)
                    if (service.t9SurfaceHwEnabled && downDigit != null && downDigit in '1'..'9') {
                        service.repeatHandler.postDelayed(holdFlickRunnable, holdFlickDelayMs)
                    }
                    true
                }
                MotionEvent.ACTION_POINTER_DOWN -> {
                    if (inSurfaceHwStroke) return@setOnTouchListener true
                    service.repeatHandler.removeCallbacks(holdFlickRunnable)
                    val prevIdx = if (activePointerId != MotionEvent.INVALID_POINTER_ID) {
                        event.findPointerIndex(activePointerId)
                    } else {
                        -1
                    }
                    if (prevIdx >= 0) {
                        commitT9Pointer(
                            event.getX(prevIdx),
                            event.getY(prevIdx),
                            event.eventTime,
                            downX,
                            downY,
                            downTimeMs,
                            maxOf(peakT9Major, event.getTouchMajor(prevIdx)),
                            maxOf(peakT9Minor, event.getTouchMinor(prevIdx)),
                            downDigit,
                            inFlick,
                        )
                    }
                    activePressedBtn?.isPressed = false
                    hideFlickOverlay()

                    val newIdx = event.actionIndex
                    activePointerId = event.getPointerId(newIdx)
                    downX = event.getX(newIdx)
                    downY = event.getY(newIdx)
                    downTimeMs = event.eventTime
                    peakT9Major = event.getTouchMajor(newIdx)
                    peakT9Minor = event.getTouchMinor(newIdx)
                    inFlick = false
                    holdFlickArmed = false
                    movedBeyondTap = false
                    downBtn = findNearestButton(downX, downY, t9DigitButtons, t9DigitGrid)
                    downDigit = downBtn?.tag?.toString()?.firstOrNull()
                    activePressedBtn = downBtn
                    activePressedBtn?.isPressed = true
                    service.triggerKeyHaptic(downBtn ?: t9DigitGrid)
                    if (service.t9SurfaceHwEnabled && downDigit != null && downDigit in '1'..'9') {
                        service.repeatHandler.postDelayed(holdFlickRunnable, holdFlickDelayMs)
                    }
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val idx = event.findPointerIndex(activePointerId)
                    if (idx < 0) return@setOnTouchListener true
                    val x = event.getX(idx)
                    val y = event.getY(idx)
                    if (inSurfaceHwStroke) {
                        val hCount = event.historySize
                        for (h in 0 until hCount) {
                            t9HwOverlay.appendExternalPoint(
                                event.getHistoricalX(idx, h),
                                event.getHistoricalY(idx, h),
                                event.getHistoricalEventTime(h),
                            )
                        }
                        t9HwOverlay.appendExternalPoint(x, y, event.eventTime)
                        return@setOnTouchListener true
                    }
                    peakT9Major = maxOf(peakT9Major, event.getTouchMajor(idx))
                    peakT9Minor = maxOf(peakT9Minor, event.getTouchMinor(idx))

                    val dx = x - downX
                    val dy = y - downY
                    val dist = hypot(dx, dy)
                    val dChar = downDigit
                    val anchor = downBtn

                    if (service.t9SurfaceHwEnabled) {
                        if (dist >= dragStartPx) {
                            movedBeyondTap = true
                        }
                        if (!holdFlickArmed &&
                            !inFlick &&
                            dist >= dragStartPx &&
                            !service.nativeIme.hasComposingDigits()
                        ) {
                            service.repeatHandler.removeCallbacks(holdFlickRunnable)
                            activePressedBtn?.isPressed = false
                            activePressedBtn = null
                            hideFlickOverlay()
                            downBtn = null
                            downDigit = null
                            inSurfaceHwStroke = true
                            t9HwOverlay.beginExternalStroke(downX, downY, downTimeMs)
                            t9HwOverlay.appendExternalPoint(x, y, event.eventTime)
                        } else if (holdFlickArmed &&
                            anchor != null &&
                            dChar != null &&
                            dChar in '1'..'9' &&
                            dist >= holdFlickActivatePx
                        ) {
                            inFlick = true
                            if (activePressedBtn !== anchor) {
                                activePressedBtn?.isPressed = false
                                activePressedBtn = anchor
                                activePressedBtn?.isPressed = true
                            }
                            showT9FlickOverlay(anchor, dChar, resolveFlickDir(dx, dy))
                        } else if (inFlick) {
                            hideFlickOverlay()
                        } else {
                            val nearest = findNearestButton(x, y, t9DigitButtons, t9DigitGrid)
                            if (activePressedBtn !== nearest) {
                                activePressedBtn?.isPressed = false
                                activePressedBtn = nearest
                                activePressedBtn?.isPressed = true
                            }
                        }
                    } else {
                        if (anchor != null &&
                            dChar != null &&
                            dChar in '1'..'9' &&
                            dist >= instantFlickActivatePx
                        ) {
                            inFlick = true
                            if (activePressedBtn !== anchor) {
                                activePressedBtn?.isPressed = false
                                activePressedBtn = anchor
                                activePressedBtn?.isPressed = true
                            }
                            showT9FlickOverlay(anchor, dChar, resolveFlickDir(dx, dy))
                        } else if (inFlick) {
                            hideFlickOverlay()
                        } else {
                            val nearest = findNearestButton(x, y, t9DigitButtons, t9DigitGrid)
                            if (activePressedBtn !== nearest) {
                                activePressedBtn?.isPressed = false
                                activePressedBtn = nearest
                                activePressedBtn?.isPressed = true
                            }
                        }
                    }
                    true
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    val upIdx = event.actionIndex
                    val upId = event.getPointerId(upIdx)
                    if (upId == activePointerId) {
                        service.repeatHandler.removeCallbacks(holdFlickRunnable)
                        if (inSurfaceHwStroke) {
                            t9HwOverlay.finishExternalStroke(
                                event.getX(upIdx),
                                event.getY(upIdx),
                                event.eventTime,
                            )
                            inSurfaceHwStroke = false
                            activePointerId = MotionEvent.INVALID_POINTER_ID
                        } else {
                            activePressedBtn?.isPressed = false
                            activePressedBtn = null
                            hideFlickOverlay()
                            val dChar = downDigit
                            val wasFlick = inFlick
                            val startX = downX
                            val startY = downY
                            val startT = downTimeMs
                            val maj = maxOf(peakT9Major, event.getTouchMajor(upIdx))
                            val min = maxOf(peakT9Minor, event.getTouchMinor(upIdx))
                            activePointerId = MotionEvent.INVALID_POINTER_ID
                            inFlick = false
                            holdFlickArmed = false
                            downBtn = null
                            downDigit = null
                            commitT9Pointer(
                                event.getX(upIdx),
                                event.getY(upIdx),
                                event.eventTime,
                                startX,
                                startY,
                                startT,
                                maj,
                                min,
                                dChar,
                                wasFlick,
                            )
                        }
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    service.repeatHandler.removeCallbacks(holdFlickRunnable)
                    val idx = if (activePointerId != MotionEvent.INVALID_POINTER_ID) {
                        event.findPointerIndex(activePointerId)
                    } else {
                        -1
                    }
                    if (inSurfaceHwStroke) {
                        val ux = if (idx >= 0) event.getX(idx) else event.x
                        val uy = if (idx >= 0) event.getY(idx) else event.y
                        t9HwOverlay.finishExternalStroke(ux, uy, event.eventTime)
                        inSurfaceHwStroke = false
                        activePointerId = MotionEvent.INVALID_POINTER_ID
                    } else {
                        activePressedBtn?.isPressed = false
                        activePressedBtn = null
                        hideFlickOverlay()
                        if (idx >= 0) {
                            val dChar = downDigit
                            val wasFlick = inFlick
                            val startX = downX
                            val startY = downY
                            val startT = downTimeMs
                            val maj = maxOf(peakT9Major, event.getTouchMajor(idx))
                            val min = maxOf(peakT9Minor, event.getTouchMinor(idx))
                            activePointerId = MotionEvent.INVALID_POINTER_ID
                            inFlick = false
                            holdFlickArmed = false
                            downBtn = null
                            downDigit = null
                            commitT9Pointer(
                                event.getX(idx),
                                event.getY(idx),
                                event.eventTime,
                                startX,
                                startY,
                                startT,
                                maj,
                                min,
                                dChar,
                                wasFlick,
                            )
                        } else {
                            activePointerId = MotionEvent.INVALID_POINTER_ID
                            inFlick = false
                            holdFlickArmed = false
                            downBtn = null
                            downDigit = null
                        }
                    }
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    service.repeatHandler.removeCallbacks(holdFlickRunnable)
                    if (inSurfaceHwStroke) {
                        t9HwOverlay.cancelExternalStroke()
                    }
                    activePointerId = MotionEvent.INVALID_POINTER_ID
                    activePressedBtn?.isPressed = false
                    activePressedBtn = null
                    inFlick = false
                    holdFlickArmed = false
                    movedBeyondTap = false
                    inSurfaceHwStroke = false
                    downBtn = null
                    downDigit = null
                    hideFlickOverlay()
                    true
                }
                else -> false
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    internal fun attachEnLetterAreaTouch(
        enLetterArea: LinearLayout,
        enLetterButtons: List<Button>,
        enSwypeOverlay: SwypeTrailView,
    ) {
        enLetterArea.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            rebuildEnRects(enLetterButtons, enLetterArea)
        }

        var activePointerId = MotionEvent.INVALID_POINTER_ID
        var activePressedBtn: Button? = null
        var downX = 0f
        var downY = 0f
        var downTimeMs = 0L
        var downBtn: Button? = null
        var downChar: Char? = null
        var inSwype = false
        val swypePoints = ArrayList<Float>(128)
        var swypePathLen = 0f
        var lastMoveX = 0f
        var lastMoveY = 0f
        var movedBeyondSlop = false
        var longPressFired = false

        var quickMenuOpen = false
        var quickMenuIdx = 1
        var menuCells: List<TextView> = emptyList()
        var menuAnchorBtn: Button? = null
        var menuAnchorCh: Char? = null
        var menuLeft = 0
        var menuTop = 0
        var menuGroupW = 0
        var menuH = 0

        val swipeUpPreviewThreshold = service.dp(18).toFloat()
        val swipeUpCommitThreshold = service.dp(20).toFloat()
        val swypeHorizOrDownPx = service.dp(22).toFloat()
        val swypeUpDiagHorizPx = service.dp(16).toFloat()
        val swypeLongPathPx = service.dp(48).toFloat()
        val swipeUpMaxPathPx = service.dp(48).toFloat()
        val tapSlopPx = service.dp(10).toFloat()
        val longPressMs = 360L

        fun isZh26Panel(): Boolean = service.panelController.activePanel == ActivePanel.QWERTY_CHINESE

        fun swypeFeatureOnForPanel(): Boolean =
            if (isZh26Panel()) service.zhSwypeEnabled else service.enSwypeEnabled

        fun canSwype(): Boolean {
            val panel = service.panelController.activePanel
            val enabledForPanel = when (panel) {
                ActivePanel.EN_QWERTY -> service.enSwypeEnabled
                ActivePanel.QWERTY_CHINESE -> service.zhSwypeEnabled
                else -> false
            }
            return enabledForPanel &&
                service.swypeModelReady &&
                service.dynamicHitboxEnabled &&
                downChar != null
        }

        fun appendSwypeSample(px: Float, py: Float, tMs: Long) {
            swypePathLen += hypot(px - lastMoveX, py - lastMoveY)
            lastMoveX = px
            lastMoveY = py
            swypePoints.add(px)
            swypePoints.add(py)
            swypePoints.add(tMs.toFloat())
        }

        fun finishSwypeAt(upX: Float, upY: Float, upTimeMs: Long) {
            appendSwypeSample(upX, upY, upTimeMs)
            enSwypeOverlay.finishTrail(upX, upY, upTimeMs)
            if (enRects.isEmpty() || enNormKeyCenters.size != 52) {
                rebuildEnRects(enLetterButtons, enLetterArea)
            }
            val w = enLetterArea.width.toFloat().coerceAtLeast(1f)
            val h = enLetterArea.height.toFloat().coerceAtLeast(1f)
            val normalized = FloatArray(swypePoints.size)
            var i = 0
            while (i + 2 < swypePoints.size) {
                normalized[i] = swypePoints[i] / w
                normalized[i + 1] = swypePoints[i + 1] / h
                normalized[i + 2] = (swypePoints[i + 2] - downTimeMs.toFloat()).coerceAtLeast(0f)
                i += 3
            }
            swypePoints.clear()
            swypePathLen = 0f
            inSwype = false
            if (isZh26Panel()) {
                service.handleZhSwypeTrajectory(normalized, enNormKeyCenters)
            } else {
                service.handleEnSwypeTrajectory(normalized, enNormKeyCenters)
            }
        }

        fun prepareDirectCommit() {
            enSwypeOverlay.cancelTrail()
            service.clearEnSwypeState()
            service.confirmPendingZhSwype()
            if (isZh26Panel()) {
                if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.commitTopOrSpace())
                }
                if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.clear())
                }
            }
        }

        fun commitQuickChoice(idx: Int) {
            val ch = menuAnchorCh ?: return
            val isZh = isZh26Panel()
            val lowerText = ch.lowercaseChar().toString()
            val upperText = ch.uppercaseChar().toString()
            val midSym = QuickSymbols.symbolFor(ch, isZh)
            prepareDirectCommit()
            when (idx) {
                0 -> service.currentInputConnection?.commitText(upperText, 1)
                2 -> service.currentInputConnection?.commitText(lowerText, 1)
                else -> service.commitSmartSymbol(midSym, recordUsage = true)
            }
            service.panelController.syncUi()
        }

        fun commitDirectSymbolSwipe(ch: Char) {
            val sym = QuickSymbols.symbolFor(ch, isZh26Panel())
            prepareDirectCommit()
            service.commitSmartSymbol(sym, recordUsage = true)
            service.panelController.syncUi()
        }

        val autoDismissRunnable = Runnable { dismissQuickMenu() }

        fun closeQuickMenuLocal() {
            service.repeatHandler.removeCallbacks(autoDismissRunnable)
            quickMenuOpen = false
            longPressFired = false
            menuCells = emptyList()
            menuAnchorBtn = null
            menuAnchorCh = null
            hideFlickOverlay()
        }

        quickMenuCleanup = {
            closeQuickMenuLocal()
        }

        fun renderQuickMenu(anchor: Button, ch: Char, selIdx: Int) {
            val overlay = flickOverlay ?: return
            val root = keyboardRoot ?: return
            hideFlickOverlay()
            overlay.visibility = View.VISIBLE

            val isZh = isZh26Panel()
            val labels = listOf(
                ch.uppercaseChar().toString(),
                QuickSymbols.symbolFor(ch, isZh),
                ch.lowercaseChar().toString(),
            )
            val (cx, cy) = centerRelativeTo(anchor, root)
            val cellW = service.dp(50)
            val cellH = service.dp(44)
            val gap = service.dp(4)
            val groupW = cellW * 3 + gap * 2
            val ovW = overlay.width.coerceAtLeast(root.width).coerceAtLeast(service.dp(200))
            val ovH = overlay.height.coerceAtLeast(root.height).coerceAtLeast(service.dp(200))

            val left0 = (cx - groupW / 2f).toInt()
                .coerceIn(service.dp(4), (ovW - groupW - service.dp(4)).coerceAtLeast(service.dp(4)))
            val top = (cy - anchor.height / 2f - cellH - service.dp(4)).toInt()
                .coerceIn(service.dp(4), (ovH - cellH - service.dp(4)).coerceAtLeast(service.dp(4)))

            val cells = ArrayList<TextView>(3)
            for (i in 0 until 3) {
                val tv = TextView(service.themedContext()).apply {
                    text = labels[i]
                    typeface = Typeface.DEFAULT_BOLD
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, if (i == 1) 19f else 20f)
                    gravity = Gravity.CENTER
                    setBackgroundResource(R.drawable.flick_bubble_bg)
                    isSelected = i == selIdx
                    setTextColor(service.themedColor(R.color.text_primary))
                    setOnClickListener {
                        if (quickMenuOpen) {
                            commitQuickChoice(i)
                            closeQuickMenuLocal()
                        }
                    }
                }
                val lp = FrameLayout.LayoutParams(cellW, cellH)
                lp.leftMargin = left0 + i * (cellW + gap)
                lp.topMargin = top
                overlay.addView(tv, lp)
                cells.add(tv)
            }
            menuCells = cells
            menuLeft = left0
            menuTop = top
            menuGroupW = groupW
            menuH = cellH
            quickMenuIdx = selIdx
            service.repeatHandler.removeCallbacks(autoDismissRunnable)
            service.repeatHandler.postDelayed(autoDismissRunnable, 12_000L)
        }

        fun openQuickMenu(anchor: Button, ch: Char, selIdx: Int) {
            quickMenuOpen = true
            menuAnchorBtn = anchor
            menuAnchorCh = ch
            inSwype = false
            swypePoints.clear()
            swypePathLen = 0f
            renderQuickMenu(anchor, ch, selIdx)
        }

        fun updateMenuSelection(fx: Float, fy: Float, xInArea: Float) {
            val anchor = menuAnchorBtn ?: return
            val cellW = service.dp(50)
            val sel = if (fx >= menuLeft - service.dp(16) && fx <= menuLeft + menuGroupW + service.dp(16) &&
                fy >= menuTop - service.dp(36) && fy <= menuTop + menuH + service.dp(24)
            ) {
                (((fx - menuLeft).toFloat() / menuGroupW.coerceAtLeast(1)) * 3f).toInt().coerceIn(0, 2)
            } else {
                val anchorCxInArea = run {
                    var l = 0f
                    var c: View? = anchor
                    while (c != null && c !== enLetterArea) {
                        l += c.left
                        c = c.parent as? View
                    }
                    l + anchor.width / 2f
                }
                val dx = xInArea - anchorCxInArea
                when {
                    dx < -cellW * 0.55f -> 0
                    dx > cellW * 0.55f -> 2
                    else -> 1
                }
            }
            if (sel != quickMenuIdx) {
                quickMenuIdx = sel
                menuCells.forEachIndexed { i, tv ->
                    tv.isSelected = i == sel
                    tv.refreshDrawableState()
                }
            }
        }

        val longPressRunnable = Runnable {
            val anchor = downBtn
            val ch = downChar
            if (activePointerId != MotionEvent.INVALID_POINTER_ID &&
                !inSwype &&
                !movedBeyondSlop &&
                !quickMenuOpen &&
                anchor != null &&
                ch != null &&
                ch.lowercaseChar() in 'a'..'z'
            ) {
                longPressFired = true
                swypePoints.clear()
                swypePathLen = 0f
                service.triggerKeyHaptic(anchor)
                openQuickMenu(anchor, ch, 1)
            }
        }

        fun commitEnPointer(
            upX: Float,
            upY: Float,
            startX: Float,
            startY: Float,
            chSwipe: Char?,
        ) {
            val isZh26 = isZh26Panel()
            val upDist = startY - upY
            val horizDist = abs(upX - startX)
            if (chSwipe != null &&
                upDist >= swipeUpCommitThreshold && upDist > horizDist * 1.15f
            ) {
                if (!swypeFeatureOnForPanel()) {
                    commitDirectSymbolSwipe(chSwipe)
                } else if (isZh26) {
                    service.confirmPendingZhSwype()
                    if (service.nativeIme.getState().digits.isNotEmpty()) {
                        service.applyImeState(service.nativeIme.commitTopOrSpace())
                    }
                    service.currentInputConnection?.commitText(chSwipe.uppercaseChar().toString(), 1)
                    service.panelController.syncUi()
                } else {
                    service.commitForcedUppercaseLetter(chSwipe)
                }
            } else {
                if (enRects.isEmpty()) rebuildEnRects(enLetterButtons, enLetterArea)
                val resolved = if (isZh26) {
                    service.nativeIme.resolveZh26Key(
                        upX,
                        upY,
                        enKeysStr,
                        enRects,
                        service.dynamicHitboxEnabled,
                    )
                } else {
                    service.nativeIme.resolveEnKey(
                        upX,
                        upY,
                        enKeysStr,
                        enRects,
                        service.enWordPrefix.toString(),
                        service.dynamicHitboxEnabled,
                    )
                }
                val fallback = findNearestButton(upX, upY, enLetterButtons, enLetterArea)
                    ?.tag?.toString()?.firstOrNull()
                val ch = resolved ?: fallback
                if (ch != null) {
                    if (isZh26) {
                        service.confirmPendingZhSwype()
                        service.applyImeState(service.nativeIme.inputExactLetter(ch))
                    } else {
                        service.commitEnglishLetter(ch)
                    }
                }
            }
        }

        fun resetPointerTracking() {
            activePointerId = MotionEvent.INVALID_POINTER_ID
            activePressedBtn?.isPressed = false
            activePressedBtn = null
            downBtn = null
            downChar = null
            inSwype = false
            swypePoints.clear()
            swypePathLen = 0f
            movedBeyondSlop = false
            longPressFired = false
        }

        fun handlePointerFinish(upX: Float, upY: Float, upTimeMs: Long) {
            service.repeatHandler.removeCallbacks(longPressRunnable)
            if (quickMenuOpen) {
                val areaLoc = IntArray(2)
                enLetterArea.getLocationOnScreen(areaLoc)
                val ovLoc = IntArray(2)
                flickOverlay?.getLocationOnScreen(ovLoc)
                val fx = areaLoc[0] + upX - ovLoc[0]
                val fy = areaLoc[1] + upY - ovLoc[1]
                updateMenuSelection(fx, fy, upX)
                val nearMenu = fy <= menuTop + menuH + service.dp(8) &&
                    fy >= menuTop - service.dp(40) &&
                    fx >= menuLeft - service.dp(12) &&
                    fx <= menuLeft + menuGroupW + service.dp(12)
                val slidHoriz = abs(upX - downX) >= service.dp(18)
                if (nearMenu || (longPressFired && slidHoriz)) {
                    commitQuickChoice(quickMenuIdx)
                    closeQuickMenuLocal()
                } else {
                    longPressFired = false
                }
                resetPointerTracking()
                return
            }
            activePressedBtn?.isPressed = false
            activePressedBtn = null
            hideFlickOverlay()
            if (inSwype) {
                finishSwypeAt(upX, upY, upTimeMs)
                resetPointerTracking()
            } else {
                val startX = downX
                val startY = downY
                val chSwipe = downChar
                resetPointerTracking()
                commitEnPointer(upX, upY, startX, startY, chSwipe)
            }
        }

        enLetterArea.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    service.repeatHandler.removeCallbacks(longPressRunnable)
                    if (quickMenuOpen) closeQuickMenuLocal() else dismissQuickMenu()
                    activePointerId = event.getPointerId(0)
                    downX = event.getX(0)
                    downY = event.getY(0)
                    downTimeMs = event.eventTime
                    inSwype = false
                    swypePoints.clear()
                    swypePathLen = 0f
                    lastMoveX = downX
                    lastMoveY = downY
                    movedBeyondSlop = false
                    longPressFired = false
                    swypePoints.add(downX)
                    swypePoints.add(downY)
                    swypePoints.add(downTimeMs.toFloat())
                    downBtn = findNearestButton(downX, downY, enLetterButtons, enLetterArea)
                    downChar = downBtn?.tag?.toString()?.firstOrNull()?.lowercaseChar()
                    activePressedBtn?.isPressed = false
                    activePressedBtn = downBtn
                    activePressedBtn?.isPressed = true
                    service.triggerKeyHaptic(downBtn ?: enLetterArea)
                    if (downChar != null && downChar!!.lowercaseChar() in 'a'..'z') {
                        service.repeatHandler.postDelayed(longPressRunnable, longPressMs)
                    }
                    true
                }
                MotionEvent.ACTION_POINTER_DOWN -> {
                    service.repeatHandler.removeCallbacks(longPressRunnable)
                    if (inSwype) {
                        return@setOnTouchListener true
                    }
                    swypePoints.clear()
                    swypePathLen = 0f
                    val prevIdx = if (activePointerId != MotionEvent.INVALID_POINTER_ID) {
                        event.findPointerIndex(activePointerId)
                    } else {
                        -1
                    }
                    if (prevIdx >= 0 && !longPressFired && !quickMenuOpen) {
                        commitEnPointer(
                            event.getX(prevIdx),
                            event.getY(prevIdx),
                            downX,
                            downY,
                            downChar,
                        )
                    }
                    activePressedBtn?.isPressed = false
                    if (!quickMenuOpen) hideFlickOverlay()

                    val newIdx = event.actionIndex
                    activePointerId = event.getPointerId(newIdx)
                    downX = event.getX(newIdx)
                    downY = event.getY(newIdx)
                    downTimeMs = event.eventTime
                    inSwype = false
                    longPressFired = false
                    movedBeyondSlop = false
                    lastMoveX = downX
                    lastMoveY = downY
                    swypePoints.add(downX)
                    swypePoints.add(downY)
                    swypePoints.add(downTimeMs.toFloat())
                    downBtn = findNearestButton(downX, downY, enLetterButtons, enLetterArea)
                    downChar = downBtn?.tag?.toString()?.firstOrNull()?.lowercaseChar()
                    activePressedBtn = downBtn
                    activePressedBtn?.isPressed = true
                    service.triggerKeyHaptic(downBtn ?: enLetterArea)
                    if (downChar != null && downChar!!.lowercaseChar() in 'a'..'z') {
                        service.repeatHandler.postDelayed(longPressRunnable, longPressMs)
                    }
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val idx = event.findPointerIndex(activePointerId)
                    if (idx < 0) return@setOnTouchListener true
                    val x = event.getX(idx)
                    val y = event.getY(idx)

                    if (quickMenuOpen) {
                        val areaLoc = IntArray(2)
                        enLetterArea.getLocationOnScreen(areaLoc)
                        val ovLoc = IntArray(2)
                        flickOverlay?.getLocationOnScreen(ovLoc)
                        updateMenuSelection(areaLoc[0] + x - ovLoc[0], areaLoc[1] + y - ovLoc[1], x)
                        return@setOnTouchListener true
                    }

                    val dx = x - downX
                    val dy = y - downY
                    if (hypot(dx, dy) >= tapSlopPx) {
                        movedBeyondSlop = true
                        service.repeatHandler.removeCallbacks(longPressRunnable)
                    }

                    val swypeAllowed = canSwype()
                    if (swypeAllowed) {
                        val beforeCount = swypePoints.size
                        val hCount = event.historySize
                        for (h in 0 until hCount) {
                            appendSwypeSample(
                                event.getHistoricalX(idx, h),
                                event.getHistoricalY(idx, h),
                                event.getHistoricalEventTime(h),
                            )
                        }
                        appendSwypeSample(x, y, event.eventTime)

                        if (!inSwype) {
                            val horizDist = abs(x - downX)
                            val downDist = y - downY
                            val upDist = downY - y
                            val trigger = horizDist >= swypeHorizOrDownPx ||
                                downDist >= swypeHorizOrDownPx ||
                                swypePathLen >= swypeLongPathPx ||
                                (upDist >= swipeUpPreviewThreshold && horizDist >= swypeUpDiagHorizPx)
                            if (trigger) {
                                inSwype = true
                                hideFlickOverlay()
                                activePressedBtn?.isPressed = false
                                activePressedBtn = null
                                if (swypePoints.size >= 3) {
                                    enSwypeOverlay.beginTrail(
                                        swypePoints[0],
                                        swypePoints[1],
                                        swypePoints[2].toLong(),
                                    )
                                    var k = 3
                                    while (k + 2 < swypePoints.size) {
                                        enSwypeOverlay.appendPoint(
                                            swypePoints[k],
                                            swypePoints[k + 1],
                                            swypePoints[k + 2].toLong(),
                                        )
                                        k += 3
                                    }
                                }
                            }
                        } else {
                            var k = beforeCount
                            while (k + 2 < swypePoints.size) {
                                enSwypeOverlay.appendPoint(
                                    swypePoints[k],
                                    swypePoints[k + 1],
                                    swypePoints[k + 2].toLong(),
                                )
                                k += 3
                            }
                        }
                    }

                    if (!inSwype) {
                        val upDist = downY - y
                        val downDist = y - downY
                        val horizDist = abs(x - downX)
                        val anchor = downBtn
                        val ch = downChar
                        val isZh = isZh26Panel()
                        val quickOffSwipe = !swypeFeatureOnForPanel()
                        val ratio = if (swypeAllowed) 1.35f else 1.15f

                        if (quickOffSwipe && anchor != null && ch != null &&
                            downDist >= swipeUpCommitThreshold && downDist > horizDist * 1.15f
                        ) {
                            openQuickMenu(anchor, ch, 1)
                            return@setOnTouchListener true
                        }

                        if (anchor != null && ch != null &&
                            upDist >= swipeUpPreviewThreshold &&
                            upDist > horizDist * ratio &&
                            (!swypeAllowed || swypePathLen < swipeUpMaxPathPx)
                        ) {
                            if (activePressedBtn !== anchor) {
                                activePressedBtn?.isPressed = false
                                activePressedBtn = anchor
                                activePressedBtn?.isPressed = true
                            }
                            val label = if (quickOffSwipe) {
                                QuickSymbols.symbolFor(ch, isZh)
                            } else {
                                ch.uppercaseChar().toString()
                            }
                            showEnSwipeUpOverlay(anchor, label)
                        } else {
                            hideFlickOverlay()
                            val nearest = findNearestButton(x, y, enLetterButtons, enLetterArea)
                            if (activePressedBtn !== nearest) {
                                activePressedBtn?.isPressed = false
                                activePressedBtn = nearest
                                activePressedBtn?.isPressed = true
                            }
                        }
                    }
                    true
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    val upIdx = event.actionIndex
                    val upId = event.getPointerId(upIdx)
                    if (upId == activePointerId) {
                        handlePointerFinish(event.getX(upIdx), event.getY(upIdx), event.eventTime)
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    handlePointerFinish(event.x, event.y, event.eventTime)
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    service.repeatHandler.removeCallbacks(longPressRunnable)
                    closeQuickMenuLocal()
                    if (inSwype) {
                        enSwypeOverlay.cancelTrail()
                    }
                    resetPointerTracking()
                    hideFlickOverlay()
                    true
                }
                else -> false
            }
        }
    }

    internal fun resolveFlickDir(dx: Float, dy: Float): FlickDir {
        return if (abs(dx) >= abs(dy)) {
            if (dx < 0f) FlickDir.LEFT else FlickDir.RIGHT
        } else {
            if (dy < 0f) FlickDir.UP else FlickDir.DOWN
        }
    }

    internal fun t9FlickLetter(digit: Char, dir: FlickDir): Char? = when (digit) {
        '1' -> when (dir) { FlickDir.DOWN -> '1'; else -> null }
        '2' -> when (dir) { FlickDir.LEFT -> 'a'; FlickDir.UP -> 'b'; FlickDir.RIGHT -> 'c'; FlickDir.DOWN -> '2' }
        '3' -> when (dir) { FlickDir.LEFT -> 'd'; FlickDir.UP -> 'e'; FlickDir.RIGHT -> 'f'; FlickDir.DOWN -> '3' }
        '4' -> when (dir) { FlickDir.LEFT -> 'g'; FlickDir.UP -> 'h'; FlickDir.RIGHT -> 'i'; FlickDir.DOWN -> '4' }
        '5' -> when (dir) { FlickDir.LEFT -> 'j'; FlickDir.UP -> 'k'; FlickDir.RIGHT -> 'l'; FlickDir.DOWN -> '5' }
        '6' -> when (dir) { FlickDir.LEFT -> 'm'; FlickDir.UP -> 'n'; FlickDir.RIGHT -> 'o'; FlickDir.DOWN -> '6' }
        '7' -> when (dir) { FlickDir.LEFT -> 'p'; FlickDir.UP -> 'q'; FlickDir.RIGHT -> 'r'; FlickDir.DOWN -> 's' }
        '8' -> when (dir) { FlickDir.LEFT -> 't'; FlickDir.UP -> 'u'; FlickDir.RIGHT -> 'v'; FlickDir.DOWN -> '8' }
        '9' -> when (dir) { FlickDir.LEFT -> 'w'; FlickDir.UP -> 'x'; FlickDir.RIGHT -> 'y'; FlickDir.DOWN -> 'z' }
        else -> null
    }

    internal fun showT9FlickOverlay(anchor: Button, digit: Char, activeDir: FlickDir?) {
        val overlay = flickOverlay ?: return
        val root = keyboardRoot ?: return
        if (activeDir == null) {
            hideFlickOverlay()
            return
        }
        val ch = t9FlickLetter(digit, activeDir)
        if (ch == null) {
            hideFlickOverlay()
            return
        }

        overlay.removeAllViews()
        overlay.visibility = View.VISIBLE

        val (cx, cy) = centerRelativeTo(anchor, root)
        val bw = anchor.width.coerceAtLeast(service.dp(44))
        val bh = anchor.height.coerceAtLeast(service.dp(44))
        val gap = service.dp(4).toFloat()

        val (bx, by) = when (activeDir) {
            FlickDir.LEFT -> (cx - bw - gap) to cy
            FlickDir.RIGHT -> (cx + bw + gap) to cy
            FlickDir.UP -> cx to (cy - bh - gap)
            FlickDir.DOWN -> cx to (cy + bh + gap)
        }
        val left = (bx - bw / 2f).toInt()
            .coerceIn(service.dp(2), (overlay.width - bw - service.dp(2)).coerceAtLeast(service.dp(2)))
        val top = (by - bh / 2f).toInt()
            .coerceIn(service.dp(2), (overlay.height - bh - service.dp(2)).coerceAtLeast(service.dp(2)))

        val bubble = TextView(service.themedContext()).apply {
            text = ch.toString()
            typeface = Typeface.DEFAULT_BOLD
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 19f)
            gravity = Gravity.CENTER
            setBackgroundResource(R.drawable.flick_bubble_bg)
            isSelected = true
            setTextColor(service.themedColor(R.color.text_primary))
        }
        val lp = FrameLayout.LayoutParams(bw, bh)
        lp.leftMargin = left
        lp.topMargin = top
        overlay.addView(bubble, lp)
    }

    internal fun showEnSwipeUpOverlay(anchor: Button, labelText: CharSequence) {
        val overlay = flickOverlay ?: return
        val root = keyboardRoot ?: return
        overlay.removeAllViews()
        overlay.visibility = View.VISIBLE

        val (cx, cy) = centerRelativeTo(anchor, root)
        val bw = service.dp(40)
        val bh = service.dp(44)
        val left = (cx - bw / 2f).toInt()
            .coerceIn(service.dp(4), (overlay.width - bw - service.dp(4)).coerceAtLeast(service.dp(4)))
        val top = (cy - anchor.height / 2f - bh - service.dp(4)).toInt()
            .coerceIn(service.dp(4), (overlay.height - bh - service.dp(4)).coerceAtLeast(service.dp(4)))

        val bubble = TextView(service.themedContext()).apply {
            text = labelText
            typeface = Typeface.DEFAULT_BOLD
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 21f)
            gravity = Gravity.CENTER
            setBackgroundResource(R.drawable.flick_bubble_bg)
            isSelected = true
            setTextColor(service.themedColor(R.color.text_primary))
        }
        val lp = FrameLayout.LayoutParams(bw, bh)
        lp.leftMargin = left
        lp.topMargin = top
        overlay.addView(bubble, lp)
    }

    internal fun hideFlickOverlay() {
        val overlay = flickOverlay ?: return
        for (i in overlay.childCount - 1 downTo 0) {
            val child = overlay.getChildAt(i)
            if (!service.voiceController.isHudView(child)) {
                overlay.removeViewAt(i)
            }
        }
        if (overlay.childCount == 0 && !service.voiceController.isHudVisible()) {
            overlay.visibility = View.GONE
        }
    }

    private fun rebuildEnRects(enLetterButtons: List<Button>, enLetterArea: LinearLayout) {
        val (keys, rects) = extractRelativeRects(enLetterButtons, enLetterArea)
        enKeysStr = keys
        enRects = rects
        val w = enLetterArea.width.toFloat()
        val h = enLetterArea.height.toFloat()
        if (w > 0f && h > 0f) {
            val centers = FloatArray(52)
            var seen = 0
            for (i in keys.indices) {
                val ch = keys[i].lowercaseChar()
                if (ch in 'a'..'z') {
                    val idx = (ch - 'a') * 2
                    val base = i * 4
                    centers[idx] = rects[base] / w
                    centers[idx + 1] = rects[base + 1] / h
                    seen++
                }
            }
            enNormKeyCenters = if (seen == 26) centers else FloatArray(0)
        } else {
            enNormKeyCenters = FloatArray(0)
        }
    }

    private fun rebuildT9Rects(t9DigitButtons: List<Button>, t9DigitGrid: LinearLayout) {
        val (keys, rects) = extractRelativeRects(t9DigitButtons, t9DigitGrid)
        t9KeysStr = keys
        t9Rects = rects
    }

    private fun extractRelativeRects(
        buttons: List<Button>,
        ancestor: ViewGroup,
    ): Pair<String, FloatArray> {
        val keys = StringBuilder(buttons.size)
        val floats = FloatArray(buttons.size * 4)
        var count = 0
        for (btn in buttons) {
            if (btn.width <= 0 || btn.height <= 0) continue
            val tagChar = btn.tag?.toString()?.firstOrNull() ?: continue
            val (cx, cy) = centerRelativeTo(btn, ancestor)
            keys.append(tagChar)
            val base = count * 4
            floats[base] = cx
            floats[base + 1] = cy
            floats[base + 2] = btn.width.toFloat()
            floats[base + 3] = btn.height.toFloat()
            count++
        }
        return keys.toString() to floats.copyOf(count * 4)
    }

    private fun findNearestButton(
        x: Float,
        y: Float,
        buttons: List<Button>,
        ancestor: ViewGroup,
    ): Button? {
        var best: Button? = null
        var bestDist = Float.MAX_VALUE
        for (btn in buttons) {
            if (btn.width <= 0 || btn.height <= 0) continue
            val (cx, cy) = centerRelativeTo(btn, ancestor)
            val d = hypot(x - cx, y - cy)
            if (d < bestDist) {
                bestDist = d
                best = btn
            }
        }
        return best
    }

    private fun centerRelativeTo(view: View, ancestor: ViewGroup): Pair<Float, Float> {
        var left = 0f
        var top = 0f
        var curr: View? = view
        while (curr != null && curr !== ancestor) {
            left += curr.left
            top += curr.top
            curr = curr.parent as? View
        }
        return (left + view.width / 2f) to (top + view.height / 2f)
    }

    internal fun collectTaggedButtons(group: ViewGroup): List<Button> {
        val result = mutableListOf<Button>()
        for (i in 0 until group.childCount) {
            val child = group.getChildAt(i)
            when {
                child is Button && child.tag is String -> result.add(child)
                child is ViewGroup -> result.addAll(collectTaggedButtons(child))
            }
        }
        return result
    }

    @SuppressLint("ClickableViewAccessibility")
    internal fun attachRepeatableAction(
        view: View,
        chunkAction: (() -> Unit)? = null,
        action: () -> Unit,
    ) {
        var repeatTick = 0
        val repeatRunnable = object : Runnable {
            override fun run() {
                repeatTick++
                service.triggerKeyHaptic(view)
                val nextDelay = when {
                    repeatTick <= 6 -> {
                        action()
                        115L
                    }
                    repeatTick <= 15 -> {
                        action()
                        60L
                    }
                    else -> {
                        (chunkAction ?: action)()
                        75L
                    }
                }
                service.repeatHandler.postDelayed(this, nextDelay)
            }
        }
        view.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.isPressed = true
                    repeatTick = 0
                    service.triggerKeyHaptic(v)
                    action()
                    service.repeatHandler.removeCallbacks(repeatRunnable)
                    service.repeatHandler.postDelayed(repeatRunnable, 420L)
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    v.isPressed = false
                    repeatTick = 0
                    service.repeatHandler.removeCallbacks(repeatRunnable)
                    true
                }
                else -> false
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    internal fun attachIdleBarCursorTrackpad(bar: View, buttons: List<View>) {
        var downRawX = 0f
        var downRawY = 0f
        var lastStepX = 0f
        var cursorMode = false
        var activeView: View? = null
        val stepPx = service.dp(12).toFloat().coerceAtLeast(10f)
        val slopPx = service.dp(12).toFloat()

        val enterCursorRunnable = Runnable {
            cursorMode = true
            activeView?.isPressed = false
            bar.alpha = 0.35f
            service.triggerKeyHaptic(bar)
        }

        val listener = View.OnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    activeView = v
                    downRawX = event.rawX
                    downRawY = event.rawY
                    lastStepX = event.rawX
                    cursorMode = false
                    if (v !== bar) v.isPressed = true
                    service.repeatHandler.removeCallbacks(enterCursorRunnable)
                    service.repeatHandler.postDelayed(enterCursorRunnable, 240L)
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val rx = event.rawX
                    val ry = event.rawY
                    if (!cursorMode) {
                        if (hypot(rx - downRawX, ry - downRawY) > slopPx) {
                            service.repeatHandler.removeCallbacks(enterCursorRunnable)
                            if (v !== bar) v.isPressed = false
                        }
                    } else {
                        while (rx - lastStepX >= stepPx) {
                            lastStepX += stepPx
                            sendDpadCursorStep(KeyEvent.KEYCODE_DPAD_RIGHT, bar)
                        }
                        while (lastStepX - rx >= stepPx) {
                            lastStepX -= stepPx
                            sendDpadCursorStep(KeyEvent.KEYCODE_DPAD_LEFT, bar)
                        }
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    service.repeatHandler.removeCallbacks(enterCursorRunnable)
                    val wasCursor = cursorMode
                    cursorMode = false
                    bar.alpha = 1.0f
                    if (v !== bar) v.isPressed = false
                    if (!wasCursor && v !== bar) {
                        val moved = hypot(event.rawX - downRawX, event.rawY - downRawY)
                        if (moved <= slopPx) {
                            v.performClick()
                        }
                    }
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    service.repeatHandler.removeCallbacks(enterCursorRunnable)
                    cursorMode = false
                    bar.alpha = 1.0f
                    if (v !== bar) v.isPressed = false
                    true
                }
                else -> false
            }
        }
        bar.setOnTouchListener(listener)
        for (b in buttons) {
            b.setOnTouchListener(listener)
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    internal fun attachSpacebarTrackpad(
        view: View,
        voiceEnabled: Boolean = true,
        onTap: () -> Unit,
    ) {
        var downX = 0f
        var downY = 0f
        var lastStepX = 0f
        var dragging = false
        var voiceActive = false
        var voiceCancelled = false
        val stepPx = service.dp(14).toFloat().coerceAtLeast(10f)
        val cancelHintPx = service.dp(18).toFloat()
        val cancelTriggerPx = service.dp(48).toFloat()
        val longPressMs = 360L

        var hostView: View? = null
        val longPressRunnable = Runnable {
            val v = hostView ?: return@Runnable
            if (!dragging && !voiceCancelled && v.isPressed && voiceEnabled && service.voiceInputEnabled) {
                if (!service.hasRecordAudioPermission()) {
                    voiceCancelled = true
                    v.isPressed = false
                    service.requestAudioPermissionFromActivity()
                } else {
                    voiceActive = true
                    v.parent?.requestDisallowInterceptTouchEvent(true)
                    service.voiceController.startRecording()
                }
            }
        }

        view.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.isPressed = true
                    hostView = v
                    downX = event.x
                    downY = event.y
                    lastStepX = event.x
                    dragging = false
                    voiceActive = false
                    voiceCancelled = false
                    service.triggerKeyHaptic(v)
                    service.repeatHandler.removeCallbacks(longPressRunnable)
                    if (voiceEnabled && service.voiceInputEnabled) {
                        service.repeatHandler.postDelayed(longPressRunnable, longPressMs)
                    }
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val x = event.x
                    val y = event.y
                    if (voiceActive) {
                        val dyUp = downY - y
                        if (dyUp >= cancelTriggerPx) {
                            voiceActive = false
                            voiceCancelled = true
                            v.isPressed = false
                            v.parent?.requestDisallowInterceptTouchEvent(false)
                            service.voiceController.cancelRecording()
                        } else {
                            service.voiceController.setCancelHint(dyUp >= cancelHintPx)
                        }
                    } else if (!voiceCancelled) {
                        val dyUp = downY - y
                        if (!dragging && dyUp >= cancelTriggerPx) {
                            service.repeatHandler.removeCallbacks(longPressRunnable)
                            voiceCancelled = true
                        } else if (!dragging && abs(x - downX) >= stepPx) {
                            service.repeatHandler.removeCallbacks(longPressRunnable)
                            dragging = true
                            lastStepX = x
                            val code = if (x > downX) KeyEvent.KEYCODE_DPAD_RIGHT else KeyEvent.KEYCODE_DPAD_LEFT
                            sendDpadCursorStep(code, v)
                        } else if (dragging) {
                            while (x - lastStepX >= stepPx) {
                                lastStepX += stepPx
                                sendDpadCursorStep(KeyEvent.KEYCODE_DPAD_RIGHT, v)
                            }
                            while (lastStepX - x >= stepPx) {
                                lastStepX -= stepPx
                                sendDpadCursorStep(KeyEvent.KEYCODE_DPAD_LEFT, v)
                            }
                        }
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    service.repeatHandler.removeCallbacks(longPressRunnable)
                    v.isPressed = false
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    if (voiceActive) {
                        voiceActive = false
                        service.voiceController.stopAndRecognize()
                    } else if (!dragging && !voiceCancelled) {
                        onTap()
                    }
                    dragging = false
                    voiceCancelled = false
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    service.repeatHandler.removeCallbacks(longPressRunnable)
                    v.isPressed = false
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    if (voiceActive) {
                        voiceActive = false
                        service.voiceController.cancelRecording()
                    }
                    dragging = false
                    voiceCancelled = false
                    true
                }
                else -> false
            }
        }
    }

    private fun sendDpadCursorStep(keyCode: Int, view: View) {
        val ic = service.currentInputConnection ?: return
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, keyCode))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, keyCode))
        service.triggerKeyHaptic(view)
    }
}
