package com.rustime

import android.content.Context
import android.graphics.Paint
import android.graphics.Canvas
import android.os.SystemClock
import android.util.AttributeSet
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.ceil
import kotlin.math.hypot

/**
 * Non-touch-consuming tapered comet-tail overlay for English 26-key Swype glide typing.
 */
class SwypeTrailView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    private data class TrailPoint(
        val x: Float,
        val y: Float,
        val timeMs: Long,
    )

    private val points = mutableListOf<TrailPoint>()
    private var lastX = 0f
    private var lastY = 0f
    private var lastTimeMs = 0L
    private var active = false
    private var finishedAtMs = 0L

    private val baseColor = ContextCompat.getColor(context, R.color.text_primary)
    private val maxSubStepPx = dpF(6f)
    private val tailWidthPx = dpF(1.6f)
    private val headWidthPx = dpF(6.4f)

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = baseColor
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    init {
        isClickable = false
        isFocusable = false
    }

    override fun onTouchEvent(event: MotionEvent?): Boolean = false

    fun beginTrail(x: Float, y: Float, timeMs: Long) {
        val now = SystemClock.uptimeMillis()
        val t = if (timeMs > 0L) timeMs else now
        points.clear()
        points.add(TrailPoint(x, y, t))
        lastX = x
        lastY = y
        lastTimeMs = t
        active = true
        finishedAtMs = 0L
        invalidate()
    }

    fun appendPoint(x: Float, y: Float, timeMs: Long) {
        if (!active) return
        val dist = hypot(x - lastX, y - lastY)
        if (dist < 1.0f) return
        val t = timeMs.coerceAtLeast(lastTimeMs)
        val steps = ceil((dist / maxSubStepPx).toDouble()).toInt().coerceIn(1, 24)
        for (s in 1..steps) {
            val f = s.toFloat() / steps.toFloat()
            val sx = lastX + (x - lastX) * f
            val sy = lastY + (y - lastY) * f
            val st = lastTimeMs + ((t - lastTimeMs) * f).toLong()
            points.add(TrailPoint(sx, sy, st))
        }
        lastX = x
        lastY = y
        lastTimeMs = t
        trimExpired(t)
        invalidate()
    }

    fun finishTrail(x: Float, y: Float, timeMs: Long) {
        if (!active) return
        appendPoint(x, y, timeMs)
        active = false
        finishedAtMs = SystemClock.uptimeMillis()
        invalidate()
    }

    fun cancelTrail() {
        points.clear()
        active = false
        finishedAtMs = 0L
        invalidate()
    }

    private fun trimExpired(nowMs: Long) {
        val cutoff = nowMs - (TAIL_WINDOW_MS + 60L)
        var drop = 0
        while (drop < points.size && points[drop].timeMs < cutoff) {
            drop++
        }
        if (drop > 0) {
            points.subList(0, drop).clear()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val n = points.size
        if (n < 2) {
            if (!active && finishedAtMs > 0L) {
                points.clear()
                finishedAtMs = 0L
            }
            return
        }

        val now = SystemClock.uptimeMillis()
        val refTimeMs = if (active) {
            lastTimeMs.coerceAtLeast(points[n - 1].timeMs)
        } else {
            lastTimeMs + (now - finishedAtMs).coerceAtLeast(0L)
        }

        val fadeFactor = if (active) {
            1f
        } else {
            val elapsed = (now - finishedAtMs).coerceAtLeast(0L)
            (1f - elapsed.toFloat() / FINISH_FADE_MS).coerceIn(0f, 1f)
        }

        if (fadeFactor <= 0.01f) {
            points.clear()
            finishedAtMs = 0L
            return
        }

        var anyDrawn = false
        for (i in 0 until n - 1) {
            val p0 = points[i]
            val p1 = points[i + 1]
            val age0 = (refTimeMs - p0.timeMs).coerceAtLeast(0L)
            val age1 = (refTimeMs - p1.timeMs).coerceAtLeast(0L)
            val life0 = (1f - age0.toFloat() / TAIL_WINDOW_MS).coerceIn(0f, 1f)
            val life1 = (1f - age1.toFloat() / TAIL_WINDOW_MS).coerceIn(0f, 1f)
            val avgLife = 0.5f * (life0 + life1)
            if (avgLife <= 0.015f) continue

            anyDrawn = true
            val alpha = (MAX_ALPHA * avgLife * fadeFactor * 255f).toInt().coerceIn(0, 255)
            val width = tailWidthPx + (headWidthPx - tailWidthPx) * avgLife
            paint.alpha = alpha
            paint.strokeWidth = width
            canvas.drawLine(p0.x, p0.y, p1.x, p1.y, paint)
        }

        if (anyDrawn) {
            postInvalidateOnAnimation()
        } else if (!active) {
            points.clear()
            finishedAtMs = 0L
        }
    }

    private fun dpF(value: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value, resources.displayMetrics)

    companion object {
        private const val TAIL_WINDOW_MS = 240L
        private const val FINISH_FADE_MS = 160L
        private const val MAX_ALPHA = 0.72f
    }
}
