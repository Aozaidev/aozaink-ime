package com.rustime

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.os.SystemClock
import android.util.AttributeSet
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.min

/**
 * Zero-pause continuous overlap handwriting pad with progressive trajectory trail-vanishing ink.
 *
 * Each stroke stores raw coordinates (for Rust DirectMap recognition) alongside spatially
 * subdivided timed trail points so ink evaporates smoothly point-by-point along the trajectory
 * from head to tail over time, accelerating upon character commit.
 */
class HandwritingCanvasView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    private data class TimedPoint(
        val x: Float,
        val y: Float,
        val timeMs: Long,
    )

    private class InkStroke(
        val startMs: Long,
    ) {
        val rawPoints = mutableListOf<Pair<Float, Float>>()
        val trailPoints = mutableListOf<TimedPoint>()
        val cachedPath = Path()
        var endMs: Long = startMs
        var lastX: Float = 0f
        var lastY: Float = 0f
        var lastTimeMs: Long = startMs
        var committedAtMs: Long = 0L
    }

    var showGuide: Boolean = true
    var acceptDirectTouch: Boolean = true
    var onStrokeStart: (() -> Unit)? = null
    var onStrokeFinished: ((points: List<Pair<Float, Float>>, startMs: Long, endMs: Long) -> Unit)? = null

    private val strokes = mutableListOf<InkStroke>()
    private var currentStroke: InkStroke? = null
    private var hintText: String? = null
    private val baseStrokeWidth = dpF(3.6f)
    private val baseColor = ContextCompat.getColor(context, R.color.text_primary)
    private val maxSubStepPx = dpF(7f)

    private val solidPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = baseColor
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = baseStrokeWidth
    }

    private val trailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = baseColor
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = baseStrokeWidth
    }

    private val guidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x12FFFFFF
        style = Paint.Style.STROKE
        strokeWidth = dpF(1f)
        pathEffect = DashPathEffect(floatArrayOf(dpF(4f), dpF(4f)), 0f)
    }

    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.text_muted)
        textSize = spF(13f)
        textAlign = Paint.Align.CENTER
    }

    fun hasUncommittedStrokes(): Boolean = strokes.any { it.committedAtMs == 0L }

    fun uncommittedStrokesSnapshot(): List<Triple<List<Pair<Float, Float>>, Long, Long>> =
        strokes.filter { it.committedAtMs == 0L }
            .map { Triple(it.rawPoints.toList(), it.startMs, it.endMs) }

    fun setHintText(text: String?) {
        if (hintText != text) {
            hintText = text
            invalidate()
        }
    }

    fun undoLastActiveStroke(): Boolean {
        val idx = strokes.indexOfLast { it.committedAtMs == 0L }
        if (idx < 0) return false
        strokes.removeAt(idx)
        currentStroke = null
        invalidate()
        return true
    }

    fun markPrefixCommitted(count: Int) {
        if (count <= 0) return
        val now = SystemClock.uptimeMillis()
        var marked = 0
        for (st in strokes) {
            if (st.committedAtMs == 0L) {
                st.committedAtMs = now
                marked++
                if (marked >= count) break
            }
        }
        invalidate()
    }

    fun markAllCommitted() {
        val now = SystemClock.uptimeMillis()
        for (st in strokes) {
            if (st.committedAtMs == 0L) {
                st.committedAtMs = now
            }
        }
        currentStroke = null
        invalidate()
    }

    fun clearAll() {
        strokes.clear()
        currentStroke = null
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        if (showGuide) {
            // Minimalist dashed center crosshair guide.
            val inset = dpF(12f)
            canvas.drawLine(w * 0.5f, inset, w * 0.5f, (h - inset).coerceAtLeast(inset), guidePaint)
            canvas.drawLine(inset, h * 0.5f, (w - inset).coerceAtLeast(inset), h * 0.5f, guidePaint)
        }

        val now = SystemClock.uptimeMillis()

        val hint = hintText
        if (hint != null && strokes.isEmpty()) {
            val cy = h * 0.5f - (hintPaint.descent() + hintPaint.ascent()) * 0.5f
            canvas.drawText(hint, w * 0.5f, cy, hintPaint)
        }

        val it = strokes.iterator()
        var keepAnimating = false
        while (it.hasNext()) {
            val st = it.next()
            val pts = st.trailPoints
            val n = pts.size
            if (n == 0) {
                if (st.committedAtMs > 0L) it.remove()
                continue
            }

            val aFirst = pointAlpha(pts[0], 0, n, st.committedAtMs, now)
            val aLast = pointAlpha(pts[n - 1], n - 1, n, st.committedAtMs, now)

            if (aFirst >= 0.99f && aLast >= 0.99f) {
                canvas.drawPath(st.cachedPath, solidPaint)
                keepAnimating = true
                continue
            }

            var anyVisible = false
            for (k in 0 until n - 1) {
                val p0 = pts[k]
                val p1 = pts[k + 1]
                val a0 = pointAlpha(p0, k, n, st.committedAtMs, now)
                val a1 = pointAlpha(p1, k + 1, n, st.committedAtMs, now)
                val avgA = 0.5f * (a0 + a1)
                if (avgA <= 0.015f) continue

                anyVisible = true
                trailPaint.alpha = (avgA * 255f).toInt().coerceIn(0, 255)
                trailPaint.strokeWidth = baseStrokeWidth * (0.45f + 0.55f * avgA)
                canvas.drawLine(p0.x, p0.y, p1.x, p1.y, trailPaint)
            }

            if (anyVisible) {
                keepAnimating = true
            } else if (st.committedAtMs > 0L) {
                // Only prune strokes whose characters have already committed to Rust.
                it.remove()
            }
        }

        if (keepAnimating) {
            postInvalidateOnAnimation()
        }
    }

    private fun pointAlpha(
        pt: TimedPoint,
        idx: Int,
        totalPts: Int,
        committedAtMs: Long,
        now: Long,
    ): Float {
        val age = (now - pt.timeMs).coerceAtLeast(0L)
        val timeAlpha = if (age <= ACTIVE_HOLD_MS) {
            1f
        } else {
            (1f - (age - ACTIVE_HOLD_MS).toFloat() / ACTIVE_VANISH_MS).coerceIn(0f, 1f)
        }
        if (committedAtMs <= 0L) {
            return timeAlpha
        }
        val commitElapsed = (now - committedAtMs).coerceAtLeast(0L)
        val progress = commitElapsed.toFloat() / COMMITTED_VANISH_MS
        val posRatio = if (totalPts <= 1) 0f else idx.toFloat() / (totalPts - 1).toFloat()
        val wave = 0.35f
        val commitAlpha = ((posRatio + wave - progress * (1f + wave)) / wave).coerceIn(0f, 1f)
        return min(timeAlpha, commitAlpha)
    }

    fun beginExternalStroke(x: Float, y: Float, timeMs: Long) {
        onStrokeStart?.invoke()
        val st = InkStroke(timeMs).apply {
            rawPoints.add(x to y)
            trailPoints.add(TimedPoint(x, y, timeMs))
            cachedPath.moveTo(x, y)
            lastX = x
            lastY = y
            lastTimeMs = timeMs
        }
        currentStroke = st
        strokes.add(st)
        invalidate()
    }

    fun appendExternalPoint(x: Float, y: Float, timeMs: Long) {
        val st = currentStroke ?: return
        appendMovePoint(st, x, y, timeMs)
        invalidate()
    }

    fun finishExternalStroke(x: Float, y: Float, timeMs: Long) {
        val st = currentStroke ?: return
        currentStroke = null
        val t = timeMs.coerceAtLeast(st.lastTimeMs)
        if (st.rawPoints.size <= 1 && hypot(x - st.lastX, y - st.lastY) < 1.5f) {
            val dx = x + 0.5f
            val dy = y + 0.5f
            st.rawPoints.add(dx to dy)
            st.trailPoints.add(TimedPoint(dx, dy, t))
            st.cachedPath.lineTo(dx, dy)
        } else {
            if (hypot(x - st.lastX, y - st.lastY) >= 1.0f) {
                st.rawPoints.add(x to y)
                appendTrailSegment(st, x, y, t)
            }
            st.cachedPath.lineTo(x, y)
        }
        st.endMs = t
        invalidate()
        if (st.rawPoints.isNotEmpty()) {
            onStrokeFinished?.invoke(st.rawPoints.toList(), st.startMs, st.endMs)
        }
    }

    fun cancelExternalStroke() {
        val st = currentStroke ?: return
        currentStroke = null
        strokes.remove(st)
        invalidate()
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!acceptDirectTouch) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                beginExternalStroke(event.x, event.y, event.eventTime)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                val st = currentStroke ?: return true
                val historySize = event.historySize
                for (i in 0 until historySize) {
                    appendMovePoint(
                        st,
                        event.getHistoricalX(i),
                        event.getHistoricalY(i),
                        event.getHistoricalEventTime(i),
                    )
                }
                appendExternalPoint(event.x, event.y, event.eventTime)
                return true
            }
            MotionEvent.ACTION_UP -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                finishExternalStroke(event.x, event.y, event.eventTime)
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                cancelExternalStroke()
                return true
            }
            else -> return super.onTouchEvent(event)
        }
    }

    private fun appendMovePoint(st: InkStroke, x: Float, y: Float, timeMs: Long) {
        if (hypot(x - st.lastX, y - st.lastY) < 1.5f) return
        val t = timeMs.coerceAtLeast(st.lastTimeMs)
        val midX = (st.lastX + x) * 0.5f
        val midY = (st.lastY + y) * 0.5f
        st.cachedPath.quadTo(st.lastX, st.lastY, midX, midY)
        st.rawPoints.add(x to y)
        appendTrailSegment(st, x, y, t)
        st.lastX = x
        st.lastY = y
        st.lastTimeMs = t
        st.endMs = t
    }

    private fun appendTrailSegment(st: InkStroke, x: Float, y: Float, timeMs: Long) {
        val dist = hypot(x - st.lastX, y - st.lastY)
        val steps = ceil((dist / maxSubStepPx).toDouble()).toInt().coerceIn(1, 24)
        for (s in 1..steps) {
            val f = s.toFloat() / steps.toFloat()
            val sx = st.lastX + (x - st.lastX) * f
            val sy = st.lastY + (y - st.lastY) * f
            val stMs = st.lastTimeMs + ((timeMs - st.lastTimeMs) * f).toLong()
            st.trailPoints.add(TimedPoint(sx, sy, stMs))
        }
    }

    private fun dpF(value: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value, resources.displayMetrics)

    private fun spF(value: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, value, resources.displayMetrics)

    companion object {
        private const val ACTIVE_HOLD_MS = 750L
        private const val ACTIVE_VANISH_MS = 450L
        private const val COMMITTED_VANISH_MS = 340L
    }
}
