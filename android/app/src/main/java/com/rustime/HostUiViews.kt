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
) : ScrollView(context, attrs, defStyleAttr)

class HostFlowLayout @JvmOverloads constructor(
    context: android.content.Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : android.view.ViewGroup(context, attrs, defStyleAttr) {

    private var hSpacePx = 0
    private var vSpacePx = 0

    fun setSpacing(horizontalPx: Int, verticalPx: Int) {
        hSpacePx = horizontalPx
        vSpacePx = verticalPx
        requestLayout()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val availW = (MeasureSpec.getSize(widthMeasureSpec) - paddingLeft - paddingRight).coerceAtLeast(1)
        val wSpec = MeasureSpec.makeMeasureSpec(availW, MeasureSpec.AT_MOST)
        val hSpec = MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED)
        var lineW = 0
        var lineH = 0
        var totalH = 0
        var maxLineW = 0
        for (i in 0 until childCount) {
            val c = getChildAt(i)
            if (c.visibility == GONE) continue
            c.measure(wSpec, hSpec)
            val cw = c.measuredWidth
            val ch = c.measuredHeight
            if (lineW > 0 && lineW + hSpacePx + cw > availW) {
                maxLineW = maxOf(maxLineW, lineW)
                totalH += lineH + vSpacePx
                lineW = 0
                lineH = 0
            }
            if (lineW > 0) lineW += hSpacePx
            lineW += cw
            lineH = maxOf(lineH, ch)
        }
        maxLineW = maxOf(maxLineW, lineW)
        totalH += lineH
        val desiredW = maxLineW + paddingLeft + paddingRight
        val desiredH = totalH + paddingTop + paddingBottom
        val outW = if (MeasureSpec.getMode(widthMeasureSpec) == MeasureSpec.EXACTLY) MeasureSpec.getSize(widthMeasureSpec) else desiredW
        val outH = if (MeasureSpec.getMode(heightMeasureSpec) == MeasureSpec.EXACTLY) MeasureSpec.getSize(heightMeasureSpec) else desiredH
        setMeasuredDimension(outW, outH)
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val availW = (r - l - paddingLeft - paddingRight).coerceAtLeast(1)
        var curX = 0
        var curY = paddingTop
        var lineH = 0
        for (i in 0 until childCount) {
            val c = getChildAt(i)
            if (c.visibility == GONE) continue
            val cw = c.measuredWidth
            val ch = c.measuredHeight
            if (curX > 0 && curX + hSpacePx + cw > availW) {
                curX = 0
                curY += lineH + vSpacePx
                lineH = 0
            }
            if (curX > 0) curX += hSpacePx
            c.layout(paddingLeft + curX, curY, paddingLeft + curX + cw, curY + ch)
            curX += cw
            lineH = maxOf(lineH, ch)
        }
    }
}

class NotchedUnionCardDrawable(
    fillColor: Int,
    private val strokeColor: Int,
    private val radiusPx: Float,
    strokePx: Float,
    private val notchDepthPx: Float,
    private val notchHalfHeightPx: Float,
) : Drawable() {

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = fillColor
    }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        strokeJoin = Paint.Join.ROUND
        strokeCap = Paint.Cap.ROUND
        color = strokeColor
    }
    private val tailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = strokePx
        strokeCap = Paint.Cap.ROUND
    }
    private val path = Path()
    private val rect = RectF()
    private var leftTailShader: LinearGradient? = null
    private var rightTailShader: LinearGradient? = null
    private var cachedL = Float.NaN
    private var cachedR = Float.NaN
    private var cachedNy = Float.NaN

    var notchY: Float = -1f
        set(value) {
            if (kotlin.math.abs(field - value) > 0.5f) {
                field = value
                invalidateSelf()
            }
        }

    override fun draw(canvas: Canvas) {
        val b = bounds
        if (b.isEmpty) return
        val inset = strokePaint.strokeWidth * 0.5f
        val l = b.left + inset
        val t = b.top + inset
        val r = b.right - inset
        val bt = b.bottom - inset
        if (r <= l || bt <= t) return

        val rad = radiusPx.coerceAtMost(minOf(r - l, bt - t) * 0.45f)
        val ny = notchY
        val nh = notchHalfHeightPx
        val nd = notchDepthPx.coerceAtMost((r - l) * 0.12f)
        val hasNotch = ny > t + rad + nh + 2f && ny < bt - rad - nh - 2f

        path.reset()
        if (!hasNotch) {
            rect.set(l, t, r, bt)
            path.addRoundRect(rect, rad, rad, Path.Direction.CW)
        } else {
            path.moveTo(l, t + rad)
            path.quadTo(l, t, l + rad, t)
            path.lineTo(r - rad, t)
            path.quadTo(r, t, r, t + rad)

            // Right edge smooth inward waist-pinch (<)
            path.lineTo(r, ny - nh)
            path.cubicTo(
                r, ny - nh * 0.44f,
                r - nd * 0.55f, ny - nh * 0.15f,
                r - nd, ny,
            )
            path.cubicTo(
                r - nd * 0.55f, ny + nh * 0.15f,
                r, ny + nh * 0.44f,
                r, ny + nh,
            )

            path.lineTo(r, bt - rad)
            path.quadTo(r, bt, r - rad, bt)
            path.lineTo(l + rad, bt)
            path.quadTo(l, bt, l, bt - rad)

            // Left edge smooth inward waist-pinch (>)
            path.lineTo(l, ny + nh)
            path.cubicTo(
                l, ny + nh * 0.44f,
                l + nd * 0.55f, ny + nh * 0.15f,
                l + nd, ny,
            )
            path.cubicTo(
                l + nd * 0.55f, ny - nh * 0.15f,
                l, ny - nh * 0.44f,
                l, ny - nh,
            )
            path.close()
        }

        canvas.drawPath(path, fillPaint)
        canvas.drawPath(path, strokePaint)

        if (hasNotch) {
            val tailLen = nh
            val lx0 = l + nd
            val rx0 = r - nd
            if (leftTailShader == null || rightTailShader == null || cachedL != l || cachedR != r || cachedNy != ny) {
                cachedL = l
                cachedR = r
                cachedNy = ny
                val aFull = Color.alpha(strokeColor)
                val sr = Color.red(strokeColor)
                val sg = Color.green(strokeColor)
                val sb = Color.blue(strokeColor)
                val tailColors = intArrayOf(
                    Color.argb(aFull, sr, sg, sb),
                    Color.argb((aFull * 0.42f).toInt(), sr, sg, sb),
                    Color.argb(0, sr, sg, sb),
                )
                val tailStops = floatArrayOf(0f, 0.45f, 1f)
                leftTailShader = LinearGradient(lx0, ny, lx0 + tailLen, ny, tailColors, tailStops, Shader.TileMode.CLAMP)
                rightTailShader = LinearGradient(rx0, ny, rx0 - tailLen, ny, tailColors, tailStops, Shader.TileMode.CLAMP)
            }
            tailPaint.shader = leftTailShader
            canvas.drawLine(lx0, ny, lx0 + tailLen, ny, tailPaint)
            tailPaint.shader = rightTailShader
            canvas.drawLine(rx0, ny, rx0 - tailLen, ny, tailPaint)
        }
    }

    override fun setAlpha(alpha: Int) {
        fillPaint.alpha = alpha
        strokePaint.alpha = alpha
        tailPaint.alpha = alpha
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        fillPaint.colorFilter = colorFilter
        strokePaint.colorFilter = colorFilter
        tailPaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}
