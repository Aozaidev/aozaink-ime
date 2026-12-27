package com.rustime

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.text.InputFilter
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.view.animation.DecelerateInterpolator
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.InputMethodManager
import androidx.appcompat.widget.AppCompatEditText
import androidx.core.graphics.ColorUtils
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

class InkTrialView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : AppCompatEditText(context, attrs) {

    private val density = resources.displayMetrics.density
    private fun sp(v: Float): Float = android.util.TypedValue.applyDimension(android.util.TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)
    private fun dp(v: Float): Float = v * density

    private val minRows = 3
    private val maxRows = 8
    private var visibleRows = minRows
    private var heightOverridePx: Int? = null
    private var heightAnimator: ValueAnimator? = null
    private var newRuleBornMs = 0L

    private val lineStepPx = dp(33f)
    private val firstRuleYPx = dp(40f)
    private val bottomPadPx = dp(24f)
    private val padHPx = dp(20f)

    private val inkPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
        typeface = android.graphics.Typeface.create("serif", android.graphics.Typeface.NORMAL)
        textSize = sp(17f)
        letterSpacing = 0.04f
        style = Paint.Style.FILL
    }
    private val hintPaint = Paint(inkPaint)
    private val rulePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = maxOf(1f, dp(0.8f))
    }
    private val dashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1f)
        pathEffect = DashPathEffect(floatArrayOf(dp(4f), dp(3.5f)), 0f)
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.5f)
        strokeCap = Paint.Cap.SQUARE
    }
    private val cursorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeCap = Paint.Cap.ROUND
        style = Paint.Style.STROKE
        strokeWidth = dp(1.6f)
    }
    private val compPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val chipBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val chipStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = maxOf(1f, dp(0.9f))
    }
    private val chipTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = sp(11f)
        typeface = android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.NORMAL)
    }

    private var pal: HostPalette = HostPalette.light()
    private val baselineRuleGap: Float = inkPaint.fontMetrics.descent + dp(1.2f)

    private var charX = FloatArray(0)
    private var charRow = IntArray(0)
    private var cursorXArr = FloatArray(0)
    private var cursorRowArr = IntArray(0)

    private val birthTimes = HashMap<Int, Long>()
    private var lastInputMs = 0L
    private var lastCursorMoveMs = 0L
    private var rippleX = 0f
    private var rippleBaselineY = 0f
    private var rippleBornMs = 0L

    private var curDrawX: Float? = null
    private var curDrawBaseY: Float? = null
    private var blinkVisible = true
    private val blinkRunnable = object : Runnable {
        override fun run() {
            if (!cursorActive()) {
                invalidate()
                return
            }
            blinkVisible = !blinkVisible
            invalidate()
            postDelayed(this, 530L)
        }
    }

    private val displayRect = Rect()
    private var wasImeVisible = false
    private val globalLayoutListener = android.view.ViewTreeObserver.OnGlobalLayoutListener {
        val nowIme = isImeVisibleOnScreen()
        if (wasImeVisible && !nowIme && hasFocus()) {
            clearFocus()
            blinkVisible = false
            removeCallbacks(blinkRunnable)
            invalidate()
        }
        wasImeVisible = nowIme
    }

    private var shakeStartMs = 0L
    private var hintStartMs = 0L
    private var hintUntilMs = 0L
    private var hintIndex = 0
    private val fullHints = listOf(
        "这页写满啦，点「清空」换张纸",
        "纸就这么大，先写到这儿",
        "格子满咯，墨留三分",
        "写到头啦，清空再来一页",
    )

    var onContentChanged: (() -> Unit)? = null
    private var ready = false

    init {
        setBackgroundColor(Color.TRANSPARENT)
        isVerticalScrollBarEnabled = false
        isHorizontalScrollBarEnabled = false
        overScrollMode = OVER_SCROLL_NEVER
        isFocusableInTouchMode = true
        isFocusable = true
        movementMethod = null
        setPadding(0, 0, 0, 0)
        textCursorDrawable = null

        filters = arrayOf(InputFilter { source, start, end, dest, dstart, dend ->
            if (source.isEmpty()) return@InputFilter null
            val proposed = StringBuilder()
                .append(dest.subSequence(0, dstart))
                .append(source.subSequence(start, end))
                .append(dest.subSequence(dend, dest.length))
                .toString()
            if (fitsPaper(proposed)) return@InputFilter null

            val raw = source.subSequence(start, end).toString()
            var lo = 0
            var hi = raw.length
            while (lo < hi) {
                val mid = (lo + hi + 1) / 2
                val cand = dest.subSequence(0, dstart).toString() + raw.substring(0, mid) + dest.subSequence(dend, dest.length)
                if (fitsPaper(cand)) lo = mid else hi = mid - 1
            }
            post { triggerPaperFull() }
            source.subSequence(start, start + lo)
        })
        ready = true
    }

    private var minTouchSlop = ViewConfiguration.get(context).scaledTouchSlop

    fun setHostPalette(p: HostPalette) {
        pal = p
        inkPaint.color = p.ink
        hintPaint.color = ColorUtils.setAlphaComponent(p.muted, 210)
        rulePaint.color = p.line
        dashPaint.color = p.dash
        cornerPaint.color = p.redCorner
        cursorPaint.color = p.red
        compPaint.color = p.red
        chipBgPaint.color = ColorUtils.setAlphaComponent(p.well, 240)
        chipStrokePaint.color = p.redCorner
        chipTextPaint.color = p.redText
        invalidate()
    }

    private fun fitsPaper(text: String): Boolean {
        if (text.length > 240) return false
        return computeLineCount(text) <= maxRows
    }

    private fun innerTextWidth(): Float =
        (width.coerceAtLeast(dp(200f).toInt()) - padHPx * 2f).coerceAtLeast(dp(80f))

    private fun computeLineCount(text: String): Int {
        val w = innerTextWidth()
        var row = 0
        var x = 0f
        var i = 0
        while (i < text.length) {
            val c = text[i]
            if (c == '\n') {
                row++
                x = 0f
                i++
                continue
            }
            val adv = inkPaint.measureText(text, i, i + 1)
            if (x > 0f && x + adv > w) {
                row++
                x = 0f
            }
            x += adv
            i++
        }
        return row + 1
    }

    private fun ensureLayout() {
        val s = text?.toString().orEmpty()
        charX = FloatArray(s.length)
        charRow = IntArray(s.length)
        cursorXArr = FloatArray(s.length + 1)
        cursorRowArr = IntArray(s.length + 1)
        val w = innerTextWidth()
        var row = 0
        var x = 0f
        cursorXArr[0] = 0f
        cursorRowArr[0] = 0
        var i = 0
        while (i < s.length) {
            val c = s[i]
            if (c == '\n') {
                charX[i] = x
                charRow[i] = row.coerceAtMost(maxRows - 1)
                cursorXArr[i + 1] = 0f
                row++
                x = 0f
                cursorRowArr[i + 1] = row.coerceAtMost(maxRows - 1)
                i++
                continue
            }
            val adv = inkPaint.measureText(s, i, i + 1)
            if (x > 0f && x + adv > w) {
                row++
                x = 0f
            }
            charX[i] = x
            charRow[i] = row.coerceAtMost(maxRows - 1)
            x += adv
            cursorXArr[i + 1] = x
            cursorRowArr[i + 1] = row.coerceAtMost(maxRows - 1)
            i++
        }
    }

    private fun baselineForRow(row: Float): Float = (firstRuleYPx - baselineRuleGap) + row * lineStepPx
    private fun ruleYForRow(row: Int): Float = firstRuleYPx + row * lineStepPx
    private fun heightForRows(rows: Int): Int = (ruleYForRow(rows - 1) + bottomPadPx).toInt()

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val h = heightOverridePx ?: heightForRows(visibleRows)
        setMeasuredDimension(w, h)
    }

    private fun animateToRowCount(targetRows: Int) {
        val target = targetRows.coerceIn(minRows, maxRows)
        if (target == visibleRows && heightOverridePx == null) return
        val now = android.os.SystemClock.uptimeMillis()
        if (target > visibleRows) newRuleBornMs = now
        visibleRows = target
        val startH = height
        val endH = heightForRows(target)
        heightAnimator?.cancel()
        if (startH <= 0 || startH == endH) {
            heightOverridePx = null
            requestLayout()
            invalidate()
            return
        }
        heightOverridePx = startH
        heightAnimator = ValueAnimator.ofInt(startH, endH).apply {
            duration = 210L
            interpolator = DecelerateInterpolator(1.4f)
            addUpdateListener { anim ->
                heightOverridePx = anim.animatedValue as Int
                requestLayout()
                invalidate()
            }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) {
                    heightOverridePx = null
                    requestLayout()
                }
            })
            start()
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        viewTreeObserver.addOnGlobalLayoutListener(globalLayoutListener)
        wasImeVisible = isImeVisibleOnScreen()
    }

    override fun onDetachedFromWindow() {
        viewTreeObserver.removeOnGlobalLayoutListener(globalLayoutListener)
        removeCallbacks(blinkRunnable)
        heightAnimator?.cancel()
        super.onDetachedFromWindow()
    }

    override fun onWindowFocusChanged(hasWindowFocus: Boolean) {
        super.onWindowFocusChanged(hasWindowFocus)
        blinkVisible = true
        if (!hasWindowFocus) removeCallbacks(blinkRunnable) else scheduleBlink()
        invalidate()
    }

    private fun isImeVisibleOnScreen(): Boolean {
        val root = rootView ?: return false
        if (root.height <= 0) return false
        root.getWindowVisibleDisplayFrame(displayRect)
        val visibleH = displayRect.bottom - displayRect.top
        return (root.height - visibleH) > resources.displayMetrics.heightPixels * 0.14f
    }

    private fun cursorActive(): Boolean = hasFocus() && hasWindowFocus() && isImeVisibleOnScreen()

    override fun onTextChanged(text: CharSequence?, start: Int, before: Int, count: Int) {
        super.onTextChanged(text, start, before, count)
        if (!ready) return
        val now = android.os.SystemClock.uptimeMillis()
        lastInputMs = now
        lastCursorMoveMs = now
        blinkVisible = true

        val delta = count - before
        val old = HashMap(birthTimes)
        birthTimes.clear()
        val textLen = text?.length ?: 0
        for ((k, v) in old) {
            when {
                k < start -> birthTimes[k] = v
                k >= start + before -> {
                    val nk = k + delta
                    if (nk in 0 until textLen) birthTimes[nk] = v
                }
            }
        }
        if (count > 0) {
            for (i in start until min(start + count, textLen)) {
                birthTimes[i] = now
            }
        }

        val s = text?.toString().orEmpty()
        val needed = computeLineCount(s)
        if (needed >= visibleRows && visibleRows < maxRows) {
            animateToRowCount(min(maxRows, max(visibleRows + 1, needed + 1)))
        }

        ensureLayout()
        val sel = selectionStart.coerceIn(0, s.length)
        if (sel < cursorXArr.size) {
            rippleX = padHPx + cursorXArr[sel]
            rippleBaselineY = baselineForRow(cursorRowArr[sel].coerceAtMost(maxRows - 1).toFloat())
            rippleBornMs = now
        }
        scheduleBlink()
        onContentChanged?.invoke()
        postInvalidateOnAnimation()
    }

    private fun scheduleBlink() {
        removeCallbacks(blinkRunnable)
        if (cursorActive()) postDelayed(blinkRunnable, 900L)
    }

    override fun onFocusChanged(gainFocus: Boolean, direction: Int, previouslyFocusedRect: Rect?) {
        super.onFocusChanged(gainFocus, direction, previouslyFocusedRect)
        blinkVisible = true
        if (gainFocus) scheduleBlink() else {
            removeCallbacks(blinkRunnable)
            curDrawX = null
            curDrawBaseY = null
        }
        invalidate()
    }

    fun finishEditing() {
        removeCallbacks(blinkRunnable)
        clearFocus()
        val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        val token = windowToken
        if (token != null) imm.hideSoftInputFromWindow(token, 0)
        invalidate()
    }

    override fun setSelection(index: Int) {
        val len = text?.length ?: 0
        super.setSelection(index.coerceIn(0, len))
        lastCursorMoveMs = android.os.SystemClock.uptimeMillis()
        blinkVisible = true
        invalidate()
    }

    override fun setSelection(start: Int, stop: Int) {
        val len = text?.length ?: 0
        super.setSelection(start.coerceIn(0, len), stop.coerceIn(0, len))
        lastCursorMoveMs = android.os.SystemClock.uptimeMillis()
        blinkVisible = true
        invalidate()
    }

    override fun scrollTo(x: Int, y: Int) {}

    override fun requestRectangleOnScreen(rectangle: Rect, immediate: Boolean): Boolean = false

    override fun bringPointIntoView(offset: Int): Boolean = true

    private var downX = 0f
    private var downY = 0f
    private var trackingTouch = false

    @Suppress("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                trackingTouch = true
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!trackingTouch) return false
                val dx = abs(event.x - downX)
                val dy = abs(event.y - downY)
                if (dy > minTouchSlop && dy > dx * 1.2f) {
                    trackingTouch = false
                    parent?.requestDisallowInterceptTouchEvent(false)
                    return false
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                val wasTap = trackingTouch && abs(event.x - downX) <= minTouchSlop && abs(event.y - downY) <= minTouchSlop
                trackingTouch = false
                parent?.requestDisallowInterceptTouchEvent(false)
                if (wasTap) {
                    if (!hasFocus()) requestFocus()
                    val off = offsetForPoint(event.x - padHPx, event.y)
                    setSelection(off)
                    val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
                    imm.showSoftInput(this, InputMethodManager.SHOW_IMPLICIT)
                    lastCursorMoveMs = android.os.SystemClock.uptimeMillis()
                    scheduleBlink()
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                trackingTouch = false
                parent?.requestDisallowInterceptTouchEvent(false)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    private fun offsetForPoint(relX: Float, viewY: Float): Int {
        val s = text?.toString().orEmpty()
        if (s.isEmpty()) return 0
        ensureLayout()
        val rowGuess = ((viewY - baselineForRow(0f) + lineStepPx * 0.5f) / lineStepPx).toInt().coerceIn(0, maxRows - 1)
        var bestOff = 0
        var bestDist = Float.MAX_VALUE
        var foundRow = false
        for (i in 0..s.length) {
            if (cursorRowArr[i] != rowGuess) continue
            foundRow = true
            val dx = abs(cursorXArr[i] - relX)
            if (dx < bestDist) {
                bestDist = dx
                bestOff = i
            }
        }
        if (!foundRow) {
            for (i in 0..s.length) {
                val dx = abs(cursorXArr[i] - relX) + abs(cursorRowArr[i] - rowGuess) * lineStepPx * 2f
                if (dx < bestDist) {
                    bestDist = dx
                    bestOff = i
                }
            }
        }
        return bestOff.coerceIn(0, s.length)
    }

    private fun triggerPaperFull() {
        val now = android.os.SystemClock.uptimeMillis()
        shakeStartMs = now
        hintStartMs = now
        hintUntilMs = now + 2600L
        hintIndex = (hintIndex + 1) % fullHints.size
        performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        postInvalidateOnAnimation()
    }

    fun clearInkWithFade() {
        val s = text?.toString().orEmpty()
        if (s.isEmpty()) {
            animateToRowCount(minRows)
            return
        }
        animate().cancel()
        animate().alpha(0.25f).setDuration(90L).withEndAction {
            text?.clear()
            setSelection(0)
            birthTimes.clear()
            animateToRowCount(minRows)
            animate().alpha(1f).setDuration(130L).start()
        }.start()
        if (!hasFocus()) requestFocus()
        val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        imm.showSoftInput(this, InputMethodManager.SHOW_IMPLICIT)
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        val s = text?.toString().orEmpty()
        ensureLayout()
        val now = android.os.SystemClock.uptimeMillis()

        canvas.drawColor(pal.well)

        val frameInset = dp(3f)
        val frameRect = RectF(frameInset, frameInset, w - frameInset, h - frameInset)
        canvas.drawRect(frameRect, dashPaint)

        val lineLeft = padHPx - dp(3f)
        val lineRight = w - padHPx + dp(3f)
        var lineAnimating = false
        for (r in 0 until visibleRows) {
            val ry = ruleYForRow(r)
            if (r == visibleRows - 1 && newRuleBornMs > 0L && now - newRuleBornMs < 240L) {
                val p = ((now - newRuleBornMs) / 240f).coerceIn(0f, 1f)
                rulePaint.alpha = (p * 255f).toInt()
                canvas.drawLine(lineLeft, ry - (1f - p) * dp(3f), lineRight, ry - (1f - p) * dp(3f), rulePaint)
                rulePaint.alpha = 255
                lineAnimating = true
            } else {
                canvas.drawLine(lineLeft, ry, lineRight, ry, rulePaint)
            }
        }

        val ci = dp(8.5f)
        val arm = dp(11f)
        val l = ci
        val rt = w - ci
        val t = ci
        val b = h - ci
        val p = Path().apply {
            moveTo(l, t + arm); lineTo(l, t); lineTo(l + arm, t)
            moveTo(rt - arm, t); lineTo(rt, t); lineTo(rt, t + arm)
            moveTo(l, b - arm); lineTo(l, b); lineTo(l + arm, b)
            moveTo(rt - arm, b); lineTo(rt, b); lineTo(rt, b - arm)
        }
        canvas.drawPath(p, cornerPaint)

        var animating = lineAnimating

        if (now - shakeStartMs < 260L) {
            val st = ((now - shakeStartMs) / 260f).coerceIn(0f, 1f)
            val amp = (1f - st) * dp(4f)
            translationX = sin(st * Math.PI.toFloat() * 5f) * amp
            animating = true
        } else if (translationX != 0f) {
            translationX = 0f
        }

        if (s.isEmpty()) {
            canvas.drawText("扣个1试试", padHPx, baselineForRow(0f), hintPaint)
        } else {
            val sp = text
            val compStart = if (sp is android.text.Spannable) BaseInputConnection.getComposingSpanStart(sp) else -1
            val compEnd = if (sp is android.text.Spannable) BaseInputConnection.getComposingSpanEnd(sp) else -1

            val selStart = selectionStart
            val selEnd = selectionEnd
            if (hasFocus() && selStart in 0 until selEnd && selEnd <= s.length) {
                val hlPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = ColorUtils.setAlphaComponent(pal.red, 34)
                }
                for (i in selStart until selEnd) {
                    val r = charRow[i]
                    if (r >= visibleRows) continue
                    val x0 = padHPx + charX[i]
                    val adv = inkPaint.measureText(s, i, i + 1)
                    val by = baselineForRow(r.toFloat())
                    canvas.drawRect(x0, by + inkPaint.fontMetrics.ascent - dp(1f), x0 + adv, by + inkPaint.fontMetrics.descent, hlPaint)
                }
            }

            for (i in 0 until s.length) {
                val r = charRow[i]
                if (r >= visibleRows) continue
                val by = baselineForRow(r.toFloat())
                val x = padHPx + charX[i]
                val chStr = s.substring(i, i + 1)
                val adv = inkPaint.measureText(chStr)

                val born = birthTimes[i]
                if (born != null) {
                    val el = now - born
                    if (el in 0..210) {
                        val prog = (el / 210f).coerceIn(0f, 1f)
                        val ease = 1f - (1f - prog) * (1f - prog) * (1f - prog)
                        val alpha = 0.3f + 0.7f * ease
                        val sc = 1f + 0.18f * (1f - ease)
                        val dy = -dp(2.5f) * (1f - ease)
                        inkPaint.alpha = (alpha * 255f).toInt()
                        canvas.save()
                        canvas.translate(x, by + dy)
                        canvas.scale(sc, sc, adv / 2f, inkPaint.fontMetrics.ascent * 0.45f)
                        canvas.drawText(chStr, 0f, 0f, inkPaint)
                        canvas.restore()
                        inkPaint.alpha = 255
                        animating = true
                        continue
                    } else if (el > 2000L) {
                        birthTimes.remove(i)
                    }
                }
                inkPaint.alpha = 255
                canvas.drawText(chStr, x, by, inkPaint)

                if (compStart >= 0 && i >= compStart && i < compEnd) {
                    val uy = by + baselineRuleGap - dp(2.2f)
                    canvas.drawLine(x, uy, x + adv, uy, compPaint.apply {
                        strokeWidth = dp(1.2f)
                        style = Paint.Style.STROKE
                    })
                }
            }
            compPaint.style = Paint.Style.FILL
        }

        if (now - rippleBornMs < 240L && cursorActive()) {
            val rp = ((now - rippleBornMs) / 240f).coerceIn(0f, 1f)
            val rad = dp(3f) + dp(13f) * rp
            val alpha = (1f - rp) * 0.18f
            val rpPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = ColorUtils.setAlphaComponent(pal.red, (alpha * 255f).toInt())
                style = Paint.Style.FILL
            }
            canvas.drawCircle(rippleX, rippleBaselineY - dp(7f), rad, rpPaint)
            animating = true
        }

        if (cursorActive() && selectionStart == selectionEnd && selectionStart >= 0) {
            val idx = selectionStart.coerceAtMost(cursorXArr.size - 1)
            val tx = padHPx + cursorXArr[idx]
            val tby = baselineForRow(cursorRowArr[idx].coerceAtMost(visibleRows - 1).toFloat())
            val cx = curDrawX
            val cby = curDrawBaseY
            if (cx == null || cby == null || abs(cx - tx) < 0.6f && abs(cby - tby) < 0.6f) {
                curDrawX = tx
                curDrawBaseY = tby
            } else {
                curDrawX = cx + (tx - cx) * 0.42f
                curDrawBaseY = cby + (tby - cby) * 0.42f
                animating = true
            }
            val drawX = curDrawX ?: tx
            val drawBase = curDrawBaseY ?: tby
            val showCursor = blinkVisible || (now - lastCursorMoveMs < 650L)
            if (showCursor) {
                val topY = drawBase + inkPaint.fontMetrics.ascent - dp(2f)
                val botY = drawBase + dp(1f)
                canvas.drawLine(drawX, topY, drawX, botY, cursorPaint)
            }
        }

        if (now < hintUntilMs || (hintUntilMs > 0L && now - hintUntilMs < 300L)) {
            val appear = ((now - hintStartMs) / 160f).coerceIn(0f, 1f)
            val fadeOut = if (now > hintUntilMs) (1f - (now - hintUntilMs) / 300f).coerceIn(0f, 1f) else 1f
            val a = min(appear, fadeOut)
            val msg = fullHints[hintIndex]
            val tw = chipTextPaint.measureText(msg)
            val padX = dp(8f)
            val boxW = tw + padX * 2f
            val boxH = dp(21f)
            val boxR = w - padHPx - dp(3f)
            val boxL = boxR - boxW
            val boxB = h - dp(5.5f)
            val boxT = boxB - boxH
            chipBgPaint.alpha = (235f * a).toInt()
            chipStrokePaint.alpha = (210f * a).toInt()
            chipTextPaint.alpha = (255f * a).toInt()
            canvas.drawRoundRect(RectF(boxL, boxT, boxR, boxB), dp(3f), dp(3f), chipBgPaint)
            canvas.drawRoundRect(RectF(boxL, boxT, boxR, boxB), dp(3f), dp(3f), chipStrokePaint)
            canvas.drawText(msg, boxL + padX, boxT + boxH * 0.5f + chipTextPaint.textSize * 0.35f, chipTextPaint)
            chipBgPaint.alpha = 255
            chipStrokePaint.alpha = 255
            chipTextPaint.alpha = 255
            animating = true
        } else {
            hintUntilMs = 0L
        }

        if (animating || (now - lastInputMs) < 260L) {
            postInvalidateOnAnimation()
        }
    }
}
