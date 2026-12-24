package com.rustime

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.util.TypedValue
import android.widget.LinearLayout
import androidx.core.content.ContextCompat

/**
 * Keyboard root container with subtle, anisotropic continuous-curvature top corners:
 * wide horizontal glide (`rx = 22dp`) along the top edge and short vertical drop (`ry = 11dp`)
 * along the side edges, flattening smoothly toward the center (non-circular squircle profile).
 */
class TopCurvedKeyboardLayout @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : LinearLayout(context, attrs, defStyleAttr) {

    private val clipPath = Path()
    private val topEdgePath = Path()

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = ContextCompat.getColor(context, R.color.kb_bg)
    }

    private val rimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(0.6f)
        color = ContextCompat.getColor(context, R.color.kb_hairline)
    }

    init {
        setWillNotDraw(false)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildPaths(w.toFloat(), h.toFloat())
    }

    private fun rebuildPaths(w: Float, h: Float) {
        clipPath.reset()
        topEdgePath.reset()
        if (w <= 0f || h <= 0f) return

        val rx = dp(22f).coerceAtMost(w * 0.25f)
        val ry = dp(11f).coerceAtMost(h * 0.25f)

        // Anisotropic cubic Bézier corners: tighter curvature near outer sides, ultra-flat into center.
        clipPath.moveTo(0f, h)
        clipPath.lineTo(0f, ry)
        clipPath.cubicTo(0f, ry * 0.28f, rx * 0.24f, 0f, rx, 0f)
        clipPath.lineTo(w - rx, 0f)
        clipPath.cubicTo(w - rx * 0.24f, 0f, w, ry * 0.28f, w, ry)
        clipPath.lineTo(w, h)
        clipPath.close()

        val halfStroke = rimPaint.strokeWidth * 0.5f
        topEdgePath.moveTo(halfStroke, ry)
        topEdgePath.cubicTo(
            halfStroke,
            ry * 0.28f + halfStroke,
            rx * 0.24f,
            halfStroke,
            rx,
            halfStroke,
        )
        topEdgePath.lineTo(w - rx, halfStroke)
        topEdgePath.cubicTo(
            w - rx * 0.24f,
            halfStroke,
            w - halfStroke,
            ry * 0.28f + halfStroke,
            w - halfStroke,
            ry,
        )
    }

    override fun onDraw(canvas: Canvas) {
        if (!clipPath.isEmpty) {
            canvas.drawPath(clipPath, bgPaint)
        }
        super.onDraw(canvas)
    }

    override fun dispatchDraw(canvas: Canvas) {
        if (clipPath.isEmpty) {
            super.dispatchDraw(canvas)
            return
        }
        val save = canvas.save()
        canvas.clipPath(clipPath)
        super.dispatchDraw(canvas)
        canvas.restoreToCount(save)
        canvas.drawPath(topEdgePath, rimPaint)
    }

    private fun dp(value: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value, resources.displayMetrics)
}
