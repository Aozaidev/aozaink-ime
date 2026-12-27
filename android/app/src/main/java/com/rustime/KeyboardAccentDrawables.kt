package com.rustime

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable
import android.view.View
import androidx.core.graphics.ColorUtils

internal class ToolbarGlowBackgroundDrawable(
    private val density: Float,
    accentColor: Int,
    private val selectedColor: Int,
    private val pressedColor: Int,
    private val isNight: Boolean,
) : Drawable() {

    private val radiusPx = density * 6f
    private val insetX = density * 2.5f
    private val maxInsetY = density * 2.5f
    private val lampBottomOffset = density * 2.2f
    private val lampBarMaxW = if (isNight) density * 14f else density * 13f
    private val lampBarH = if (isNight) density * 2.0f else density * 1.9f
    private val lampClipPad = density * 1.0f
    private val lampShiftY = density * 0.8f
    private val lampSolidColor = if (isNight) Color.rgb(214, 72, 48) else Color.rgb(200, 38, 24)

    private val basePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val outerGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val coreGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val rect = RectF()
    private val barRect = RectF()
    private val shaderMatrix = Matrix()
    private var isSelectedState = false
    private var isPressedState = false
    private var cachedOuterShader: RadialGradient? = null
    private var cachedCoreShader: RadialGradient? = null
    private var cachedLeft = Int.MIN_VALUE
    private var cachedTop = Int.MIN_VALUE
    private var cachedW = -1
    private var cachedH = -1

    override fun isStateful(): Boolean = true

    override fun onStateChange(state: IntArray): Boolean {
        var sel = false
        var press = false
        for (s in state) {
            when (s) {
                android.R.attr.state_selected -> sel = true
                android.R.attr.state_pressed -> press = true
            }
        }
        if (sel != isSelectedState || press != isPressedState) {
            isSelectedState = sel
            isPressedState = press
            invalidateSelf()
            return true
        }
        return false
    }

    override fun onBoundsChange(bounds: android.graphics.Rect) {
        super.onBoundsChange(bounds)
        cachedOuterShader = null
        cachedCoreShader = null
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        if (b.isEmpty) return
        val iy = minOf(maxInsetY, b.height() * 0.07f)
        rect.set(b.left + insetX, b.top + iy, b.right - insetX, b.bottom - iy)
        if (rect.width() <= 1f || rect.height() <= 1f) return

        if (isSelectedState) {
            val lampCx = rect.centerX()
            val lampY = rect.bottom - lampBottomOffset
            if (cachedOuterShader == null ||
                (isNight && cachedCoreShader == null) ||
                cachedLeft != b.left ||
                cachedTop != b.top ||
                cachedW != b.width() ||
                cachedH != b.height()
            ) {
                if (isNight) {
                    // Dark mode: exact 0.5.71 bottom red lamp-bar upward fan projection
                    val outer = RadialGradient(
                        0f,
                        0f,
                        1f,
                        intArrayOf(
                            Color.argb(0x84, 204, 46, 28),
                            Color.argb(0x5E, 214, 60, 34),
                            Color.argb(0x32, 230, 92, 40),
                            Color.argb(0x14, 238, 132, 54),
                            Color.argb(0x00, 242, 154, 64),
                        ),
                        floatArrayOf(0f, 0.20f, 0.46f, 0.74f, 1f),
                        Shader.TileMode.CLAMP,
                    )
                    shaderMatrix.setScale(rect.width() * 0.48f, rect.height() * 0.94f)
                    shaderMatrix.postTranslate(lampCx, lampY - lampShiftY)
                    outer.setLocalMatrix(shaderMatrix)

                    val core = RadialGradient(
                        0f,
                        0f,
                        1f,
                        intArrayOf(
                            Color.argb(0x90, 206, 46, 28),
                            Color.argb(0x42, 214, 58, 34),
                            Color.argb(0x00, 228, 84, 38),
                        ),
                        floatArrayOf(0f, 0.50f, 1f),
                        Shader.TileMode.CLAMP,
                    )
                    shaderMatrix.setScale(rect.width() * 0.25f, rect.height() * 0.34f)
                    shaderMatrix.postTranslate(lampCx, lampY)
                    core.setLocalMatrix(shaderMatrix)

                    cachedOuterShader = outer
                    cachedCoreShader = core
                    outerGlowPaint.shader = outer
                    coreGlowPaint.shader = core
                } else {
                    // Light mode: same borderless lamp-bar fan, using high-luminance zero-black
                    // bright vermilion -> golden orange -> warm apricot (R = 238..255 throughout)
                    // at a clean ~42% root alpha & ~70% vertical reach so it glows visibly warm
                    // without darkening into a brown/crimson bloodstain or turning yogurt-pink.
                    val lightFan = RadialGradient(
                        0f,
                        0f,
                        1f,
                        intArrayOf(
                            Color.argb(0x6B, 238, 60, 26),
                            Color.argb(0x46, 245, 96, 34),
                            Color.argb(0x24, 250, 140, 52),
                            Color.argb(0x0D, 255, 178, 82),
                            Color.argb(0x00, 255, 198, 104),
                        ),
                        floatArrayOf(0f, 0.24f, 0.52f, 0.78f, 1f),
                        Shader.TileMode.CLAMP,
                    )
                    shaderMatrix.setScale(rect.width() * 0.45f, rect.height() * 0.72f)
                    shaderMatrix.postTranslate(lampCx, lampY - density * 0.4f)
                    lightFan.setLocalMatrix(shaderMatrix)

                    cachedOuterShader = lightFan
                    cachedCoreShader = null
                    outerGlowPaint.shader = lightFan
                }

                cachedLeft = b.left
                cachedTop = b.top
                cachedW = b.width()
                cachedH = b.height()
            }

            val saved = canvas.save()
            canvas.clipRect(rect.left, rect.top, rect.right, lampY + lampClipPad)
            canvas.drawRoundRect(rect, radiusPx, radiusPx, outerGlowPaint)
            if (isNight && cachedCoreShader != null) {
                canvas.drawRoundRect(rect, radiusPx, radiusPx, coreGlowPaint)
            }
            canvas.restoreToCount(saved)

            val barW = minOf(rect.width() * (if (isNight) 0.34f else 0.31f), lampBarMaxW)
            barRect.set(
                lampCx - barW * 0.5f,
                lampY - lampBarH * 0.5f,
                lampCx + barW * 0.5f,
                lampY + lampBarH * 0.5f,
            )
            basePaint.color = lampSolidColor
            canvas.drawRoundRect(barRect, lampBarH * 0.5f, lampBarH * 0.5f, basePaint)
        }
        if (isPressedState) {
            basePaint.color = pressedColor
            canvas.drawRoundRect(rect, radiusPx, radiusPx, basePaint)
        }
    }

    override fun setAlpha(alpha: Int) {}

    override fun setColorFilter(colorFilter: ColorFilter?) {}

    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

internal class SettingsSegItemDrawable(
    density: Float,
    private val faceColor: Int,
    private val borderColor: Int,
    private val pressedColor: Int,
    private val barColor: Int,
) : Drawable() {

    private val radiusPx = density * 4.5f
    private val barMaxW = density * 10f
    private val barH = density * 1.6f
    private val barBottomInset = density * 1.8f
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = maxOf(1f, density * 0.8f)
        color = borderColor
    }
    private val rect = RectF()
    private val barRect = RectF()
    private var isSelectedState = false
    private var isPressedState = false

    override fun isStateful(): Boolean = true

    override fun onStateChange(state: IntArray): Boolean {
        var sel = false
        var press = false
        for (s in state) {
            when (s) {
                android.R.attr.state_selected -> sel = true
                android.R.attr.state_pressed -> press = true
            }
        }
        if (sel != isSelectedState || press != isPressedState) {
            isSelectedState = sel
            isPressedState = press
            invalidateSelf()
            return true
        }
        return false
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        if (b.isEmpty) return
        rect.set(b.left.toFloat(), b.top.toFloat(), b.right.toFloat(), b.bottom.toFloat())
        if (isSelectedState) {
            fillPaint.color = faceColor
            canvas.drawRoundRect(rect, radiusPx, radiusPx, fillPaint)
            canvas.drawRoundRect(rect, radiusPx, radiusPx, strokePaint)

            val bw = minOf(rect.width() * 0.30f, barMaxW)
            val cx = rect.centerX()
            val bb = rect.bottom - barBottomInset
            barRect.set(cx - bw * 0.5f, bb - barH, cx + bw * 0.5f, bb)
            fillPaint.color = barColor
            canvas.drawRoundRect(barRect, barH * 0.5f, barH * 0.5f, fillPaint)
        }
        if (isPressedState) {
            fillPaint.color = pressedColor
            canvas.drawRoundRect(rect, radiusPx, radiusPx, fillPaint)
        }
    }

    override fun setAlpha(alpha: Int) {}

    override fun setColorFilter(colorFilter: ColorFilter?) {}

    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

internal class CandidateEdgeFadeDrawable(
    private val isNight: Boolean,
    private val bgColor: Int,
) : Drawable() {

    private val leftPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val rightPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var cachedH = 0f
    private var cachedL = 0f
    private var cachedR = 0f
    private var cachedCy = 0f

    var showLeftFade: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                invalidateSelf()
            }
        }

    var showRightFade: Boolean = true
        set(value) {
            if (field != value) {
                field = value
                invalidateSelf()
            }
        }

    override fun draw(canvas: Canvas) {
        if (!showLeftFade && !showRightFade) return
        val b = bounds
        if (b.isEmpty || b.height() <= 0) return
        val h = b.height().toFloat()
        val l = b.left.toFloat()
        val r = b.right.toFloat()
        val cy = b.exactCenterY()
        // Shallow concave arc bowing gently toward the edge (~5dp sagitta over 38dp height):
        // Large-radius RadialGradient centered inside the strip naturally curves every iso-alpha
        // contour slightly inward at mid-height without ever looking like a semicircle.
        val arcRadius = h * 1.45f
        val midFadeW = h * 0.48f
        val clipW = h * 0.76f
        if (h != cachedH || l != cachedL || r != cachedR || cy != cachedCy) {
            cachedH = h
            cachedL = l
            cachedR = r
            cachedCy = cy
            val startStop = ((arcRadius - midFadeW) / arcRadius).coerceIn(0.40f, 0.85f)
            val midStop = startStop + (1f - startStop) * 0.52f
            val colors = if (isNight) {
                intArrayOf(
                    ColorUtils.setAlphaComponent(bgColor, 0),
                    ColorUtils.setAlphaComponent(bgColor, 0x7A),
                    ColorUtils.setAlphaComponent(bgColor, 0xEE),
                )
            } else {
                intArrayOf(
                    ColorUtils.setAlphaComponent(bgColor, 0),
                    ColorUtils.setAlphaComponent(bgColor, 0x6E),
                    ColorUtils.setAlphaComponent(bgColor, 0xF2),
                )
            }
            val stops = floatArrayOf(startStop, midStop, 1f)
            rightPaint.shader = RadialGradient(
                r - arcRadius,
                cy,
                arcRadius,
                colors,
                stops,
                Shader.TileMode.CLAMP,
            )
            leftPaint.shader = RadialGradient(
                l + arcRadius,
                cy,
                arcRadius,
                colors,
                stops,
                Shader.TileMode.CLAMP,
            )
        }
        if (showLeftFade) {
            val leftEnd = (l + clipW).coerceAtMost(r)
            canvas.save()
            canvas.clipRect(l, b.top.toFloat(), leftEnd, b.bottom.toFloat())
            canvas.drawRect(l, b.top.toFloat(), leftEnd, b.bottom.toFloat(), leftPaint)
            canvas.restore()
        }
        if (showRightFade) {
            val rightStart = (r - clipW).coerceAtLeast(l)
            canvas.save()
            canvas.clipRect(rightStart, b.top.toFloat(), r, b.bottom.toFloat())
            canvas.drawRect(rightStart, b.top.toFloat(), r, b.bottom.toFloat(), rightPaint)
            canvas.restore()
        }
    }

    override fun setAlpha(alpha: Int) {}

    override fun setColorFilter(colorFilter: ColorFilter?) {}

    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

internal class KbSwitchCellDrawable(
    density: Float,
    private val activeFillColor: Int,
    private val barColor: Int,
) : Drawable() {

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val barRect = RectF()
    private val barW = density * 22f
    private val barH = density * 2.4f
    private val barOffsetFromCenterY = density * 16f

    private var isSelectedState = false

    override fun isStateful(): Boolean = true

    override fun onStateChange(state: IntArray): Boolean {
        var sel = false
        for (s in state) {
            if (s == android.R.attr.state_selected) {
                sel = true
                break
            }
        }
        if (sel != isSelectedState) {
            isSelectedState = sel
            invalidateSelf()
            return true
        }
        return false
    }

    override fun draw(canvas: Canvas) {
        if (!isSelectedState) return
        val b = bounds
        if (b.isEmpty) return
        fillPaint.color = activeFillColor
        canvas.drawRect(b, fillPaint)

        val cx = b.exactCenterX()
        val cy = (b.exactCenterY() + barOffsetFromCenterY).coerceAtMost(b.bottom - barH * 2f)
        barRect.set(cx - barW * 0.5f, cy - barH * 0.5f, cx + barW * 0.5f, cy + barH * 0.5f)
        fillPaint.color = barColor
        canvas.drawRoundRect(barRect, barH * 0.5f, barH * 0.5f, fillPaint)
    }

    override fun setAlpha(alpha: Int) {}

    override fun setColorFilter(colorFilter: ColorFilter?) {}

    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

internal class SlidingPillTrackDrawable(
    private val trackColor: Int,
    private val thumbColor: Int,
    private val trackRadiusPx: Float,
    private val thumbRadiusPx: Float,
    private val insetPx: Float,
    private val leftTabProvider: () -> View?,
    private val rightTabProvider: () -> View?,
) : Drawable() {

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val trackRect = RectF()
    private val thumbRect = RectF()

    var progress: Float = 0f
        set(value) {
            val clamped = value.coerceIn(0f, 1f)
            if (field != clamped) {
                field = clamped
                invalidateSelf()
            }
        }

    override fun draw(canvas: Canvas) {
        val b = bounds
        if (b.isEmpty) return
        trackRect.set(b.left.toFloat(), b.top.toFloat(), b.right.toFloat(), b.bottom.toFloat())
        paint.color = trackColor
        canvas.drawRoundRect(trackRect, trackRadiusPx, trackRadiusPx, paint)

        val leftTab = leftTabProvider()
        val rightTab = rightTabProvider()
        val l0: Float
        val r0: Float
        val l1: Float
        val r1: Float
        val top: Float
        val bottom: Float
        if (leftTab != null && rightTab != null && leftTab.width > 0 && rightTab.width > 0) {
            l0 = leftTab.left.toFloat()
            r0 = leftTab.right.toFloat()
            l1 = rightTab.left.toFloat()
            r1 = rightTab.right.toFloat()
            top = leftTab.top.toFloat()
            bottom = leftTab.bottom.toFloat()
        } else {
            val innerL = b.left + insetPx
            val innerR = b.right - insetPx
            val mid = (innerL + innerR) * 0.5f
            l0 = innerL
            r0 = mid
            l1 = mid
            r1 = innerR
            top = b.top + insetPx
            bottom = b.bottom - insetPx
        }
        val t = progress
        thumbRect.set(
            l0 + (l1 - l0) * t,
            top,
            r0 + (r1 - r0) * t,
            bottom,
        )
        paint.color = thumbColor
        canvas.drawRoundRect(thumbRect, thumbRadiusPx, thumbRadiusPx, paint)
    }

    override fun setAlpha(alpha: Int) {}

    override fun setColorFilter(colorFilter: ColorFilter?) {}

    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}
