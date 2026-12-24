package com.rustime

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.DashPathEffect
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.StateListDrawable
import android.util.AttributeSet
import android.widget.ScrollView

data class HostPalette(
    val page: Int,
    val pageTop: Int,
    val barBg: Int,
    val well: Int,
    val ink: Int,
    val ink2: Int,
    val muted: Int,
    val faint: Int,
    val red: Int,
    val redPressed: Int,
    val redText: Int,
    val redCorner: Int,
    val onRed: Int,
    val line: Int,
    val lineSoft: Int,
    val dash: Int,
    val fieldBottom: Int,
    val segBg: Int,
    val segBorder: Int,
    val gridLine: Int,
    val iconRing: Int,
) {
    companion object {
        fun light() = HostPalette(
            page = Color.parseColor("#F6F2EA"),
            pageTop = Color.parseColor("#F8F4EC"),
            barBg = Color.parseColor("#F6F2EA"),
            well = Color.parseColor("#EFE9DD"),
            ink = Color.parseColor("#1C1A17"),
            ink2 = Color.parseColor("#5E584E"),
            muted = Color.parseColor("#8F877A"),
            faint = Color.parseColor("#B2AA9B"),
            red = Color.parseColor("#B3160E"),
            redPressed = Color.parseColor("#99130B"),
            redText = Color.parseColor("#B3291E"),
            redCorner = Color.parseColor("#8FB3160E"),
            onRed = Color.parseColor("#FCFAF5"),
            line = Color.parseColor("#DCD6CA"),
            lineSoft = Color.parseColor("#E1DACD"),
            dash = Color.parseColor("#CCC3B3"),
            fieldBottom = Color.parseColor("#C5BCAC"),
            segBg = Color.parseColor("#ECE6DA"),
            segBorder = Color.parseColor("#CFC7B9"),
            gridLine = Color.parseColor("#0A7A6648"),
            iconRing = Color.parseColor("#0F1C1A17"),
        )

        fun dark() = HostPalette(
            page = Color.parseColor("#141312"),
            pageTop = Color.parseColor("#191512"),
            barBg = Color.parseColor("#111110"),
            well = Color.parseColor("#0E0E0C"),
            ink = Color.parseColor("#ECE8DF"),
            ink2 = Color.parseColor("#A8A094"),
            muted = Color.parseColor("#7E776C"),
            faint = Color.parseColor("#565048"),
            red = Color.parseColor("#C94A38"),
            redPressed = Color.parseColor("#B33F2E"),
            redText = Color.parseColor("#C95743"),
            redCorner = Color.parseColor("#A8C94A38"),
            onRed = Color.parseColor("#F6F2EA"),
            line = Color.parseColor("#2A2724"),
            lineSoft = Color.parseColor("#26231F"),
            dash = Color.parseColor("#3A3631"),
            fieldBottom = Color.parseColor("#3B3731"),
            segBg = Color.parseColor("#191816"),
            segBorder = Color.parseColor("#38342F"),
            gridLine = Color.parseColor("#05ECE8DF"),
            iconRing = Color.parseColor("#24ECE8DF"),
        )
    }
}

internal fun hostRounded(
    fillColor: Int,
    radiusPx: Float,
    strokeColor: Int? = null,
    strokePx: Int = 0,
): GradientDrawable = GradientDrawable().apply {
    setColor(fillColor)
    cornerRadius = radiusPx
    if (strokeColor != null && strokePx > 0) setStroke(strokePx, strokeColor)
}

internal fun hostPrimaryButtonBg(normal: Int, pressed: Int, radiusPx: Float): StateListDrawable =
    StateListDrawable().apply {
        addState(intArrayOf(android.R.attr.state_pressed), hostRounded(pressed, radiusPx))
        addState(intArrayOf(), hostRounded(normal, radiusPx))
    }

class PaperGridBackgroundDrawable(
    private val palette: HostPalette,
    private val density: Float,
) : Drawable() {
    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = (density * 0.75f).coerceAtLeast(1f)
        color = palette.gridLine
    }
    private val fillPaint = Paint()
    private var gradientKey = 0

    override fun onBoundsChange(bounds: android.graphics.Rect) {
        super.onBoundsChange(bounds)
        val radius = (bounds.width().coerceAtLeast(1) * 1.3f).coerceAtLeast(bounds.height() * 0.38f)
        fillPaint.shader = RadialGradient(
            bounds.width() / 2f,
            0f,
            radius,
            intArrayOf(palette.pageTop, palette.page),
            floatArrayOf(0f, 0.78f),
            Shader.TileMode.CLAMP,
        )
        gradientKey = bounds.width() + bounds.height() * 31
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        if (gradientKey == 0) onBoundsChange(b)
        canvas.drawRect(b, fillPaint)
        val step = 42f * density
        var x = b.left - density
        while (x <= b.right) {
            canvas.drawLine(x, b.top.toFloat(), x, b.bottom.toFloat(), gridPaint)
            x += step
        }
        var y = b.top - density
        while (y <= b.bottom) {
            canvas.drawLine(b.left.toFloat(), y, b.right.toFloat(), y, gridPaint)
            y += step
        }
    }

    override fun setAlpha(alpha: Int) { fillPaint.alpha = alpha }
    override fun setColorFilter(colorFilter: ColorFilter?) { fillPaint.colorFilter = colorFilter }
    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.OPAQUE
}

class TrialPaperDrawable(
    private val palette: HostPalette,
    private val density: Float,
    private var lineHeightPx: Float,
    private var firstRuleY: Float,
) : Drawable() {
    private val fillPaint = Paint().apply { color = palette.well; style = Paint.Style.FILL }
    private val rulePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = palette.lineSoft
        strokeWidth = (density * 0.75f).coerceAtLeast(1f)
        style = Paint.Style.STROKE
    }
    private val dashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = palette.dash
        style = Paint.Style.STROKE
        strokeWidth = density
        pathEffect = DashPathEffect(floatArrayOf(4f * density, 3f * density), 0f)
    }
    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = palette.redCorner
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        strokeCap = Paint.Cap.BUTT
        strokeJoin = Paint.Join.MITER
    }
    private val rectF = RectF()
    private val path = Path()

    fun setMetrics(lineHeightPx: Float, firstRuleY: Float) {
        if (this.lineHeightPx != lineHeightPx || this.firstRuleY != firstRuleY) {
            this.lineHeightPx = lineHeightPx
            this.firstRuleY = firstRuleY
            invalidateSelf()
        }
    }

    override fun draw(canvas: Canvas) {
        rectF.set(bounds)
        canvas.drawRect(rectF, fillPaint)

        var ly = rectF.top + firstRuleY
        while (ly < rectF.bottom - 4f * density) {
            canvas.drawLine(rectF.left, ly, rectF.right, ly, rulePaint)
            ly += lineHeightPx
        }

        val insetHalf = density * 0.5f
        rectF.inset(insetHalf, insetHalf)
        canvas.drawRect(rectF, dashPaint)
        rectF.inset(-insetHalf, -insetHalf)

        val cornerInset = 7f * density
        val arm = 11f * density
        val l = rectF.left + cornerInset
        val r = rectF.right - cornerInset
        val t = rectF.top + cornerInset
        val b = rectF.bottom - cornerInset

        path.reset()
        path.moveTo(l, t + arm); path.lineTo(l, t); path.lineTo(l + arm, t)
        path.moveTo(r - arm, t); path.lineTo(r, t); path.lineTo(r, t + arm)
        path.moveTo(l, b - arm); path.lineTo(l, b); path.lineTo(l + arm, b)
        path.moveTo(r - arm, b); path.lineTo(r, b); path.lineTo(r, b - arm)
        canvas.drawPath(path, cornerPaint)
    }

    override fun setAlpha(alpha: Int) {}
    override fun setColorFilter(colorFilter: ColorFilter?) {}
    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.OPAQUE
}

class DashedLineDrawable(color: Int, dashPx: Float, gapPx: Float, strokePx: Float) : Drawable() {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        pathEffect = DashPathEffect(floatArrayOf(dashPx, gapPx), 0f)
    }

    override fun draw(canvas: Canvas) {
        val y = bounds.top + paint.strokeWidth / 2f
        canvas.drawLine(bounds.left.toFloat(), y, bounds.right.toFloat(), y, paint)
    }

    override fun setAlpha(alpha: Int) { paint.alpha = alpha }
    override fun setColorFilter(colorFilter: ColorFilter?) { paint.colorFilter = colorFilter }
    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

class HostScrollView @JvmOverloads constructor(
    context: android.content.Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : ScrollView(context, attrs, defStyleAttr) {
    var scrollLocked: Boolean = false

    override fun scrollTo(x: Int, y: Int) {
        if (!scrollLocked) super.scrollTo(x, y)
    }

    fun forceScrollTo(x: Int, y: Int) {
        super.scrollTo(x, y)
    }

    override fun requestChildRectangleOnScreen(
        child: android.view.View,
        rectangle: android.graphics.Rect,
        immediate: Boolean,
    ): Boolean {
        if (scrollLocked) return true
        return super.requestChildRectangleOnScreen(child, rectangle, immediate)
    }

    override fun onInterceptTouchEvent(ev: android.view.MotionEvent): Boolean {
        if (scrollLocked) return false
        return super.onInterceptTouchEvent(ev)
    }

    override fun onTouchEvent(ev: android.view.MotionEvent): Boolean {
        if (scrollLocked) return false
        return super.onTouchEvent(ev)
    }
}
