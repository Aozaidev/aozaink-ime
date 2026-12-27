package com.rustime

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View

class KeyboardTunePreviewView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    enum class PreviewPanel { NUM_SIDEBAR, T9_KEYS }

    var previewPanel: PreviewPanel = PreviewPanel.NUM_SIDEBAR
        set(v) { field = v; activeSeam = null; invalidate() }

    var hostDark: Boolean = false
        set(v) { field = v; invalidate() }

    var panelHeightDp: Int = 194
        set(v) { field = v; requestLayout(); invalidate() }

    var editModeKeys: Boolean = true
        set(v) { field = v; activeSeam = null; invalidate() }

    var sidebarSymbols: List<String> = SymbolCatalog.MATH_SIDEBAR_SYMBOLS
        set(v) { field = v; invalidate() }

    private val vals = HashMap<String, Int>()

    var onGridValueChange: ((key: String, value: Int) -> Unit)? = null

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Float = v * density

    fun setGridValuesFromPrefs(prefs: android.content.SharedPreferences) {
        vals.clear()
        vals.putAll(KeyCustom.gridSnapshot(prefs))
        invalidate()
    }

    private fun v(key: String): Int = vals[key] ?: 0

    private val panelPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val wellPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
    private val subTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
    private val redPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND }

    private data class Geom(
        val topRowH: Float,
        val topBottomY: Float,
        val sbW: Float,
        val rcW: Float,
        val rightOuterL: Float,
        val bsSplitY: Float,
        val botSymW: Float,
        val botEnterW: Float,
        val innerStart: Float,
        val innerEnd: Float,
        val innerW: Float,
        val b1: Float,
        val b2: Float,
        val wellT: Float,
        val wellB: Float,
    )

    private data class SeamGeom(
        val key: String,
        val vertical: Boolean,
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val hit: RectF,
        val label: String,
    )

    private var geom: Geom? = null
    private val wellHighlightRect = RectF()
    private var seams: List<SeamGeom> = emptyList()
    private var activeSeam: String? = null

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val k = w / 360f
        setMeasuredDimension(w, (panelHeightDp * k).toInt())
    }

    private fun col(dark: String, light: String): Int = Color.parseColor(if (hostDark) dark else light)

    private fun computeGeom(k: Float, prefix: String): Geom {
        val hDp = panelHeightDp.toFloat()
        val topRowH = (hDp - 4f) * (v("${prefix}top_h") / KeyCustom.TOP_ROW_TOTAL.toFloat())
        val topBottomY = 4f + topRowH
        val sbW = (v("${prefix}sb_w") * KeyCustom.WIDTH_UNIT_DP).toFloat()
        val rcW = (v("${prefix}rc_w") * KeyCustom.WIDTH_UNIT_DP).toFloat()
        val rightOuterL = 357f - rcW
        val bsSplitY = 4f + topRowH * (v("${prefix}bs_h") / KeyCustom.T9_RIGHT_H_TOTAL.toFloat())
        val botSymW = (v("${prefix}bot_sym_w") * KeyCustom.WIDTH_UNIT_DP).toFloat()
        val botEnterW = (v("${prefix}bot_enter_w") * KeyCustom.WIDTH_UNIT_DP).toFloat()
        val innerStart = 3f + botSymW
        val innerEnd = 357f - botEnterW
        val innerW = (innerEnd - innerStart).coerceAtLeast(1f)
        val lf = v("${prefix}lf_w").toFloat()
        val rf = v("${prefix}rf_w").toFloat()
        val b1 = innerStart + innerW * (lf / KeyCustom.T9_BOTTOM_TOTAL)
        val b2 = innerEnd - innerW * (rf / KeyCustom.T9_BOTTOM_TOTAL)
        return Geom(
            topRowH, topBottomY, sbW, rcW, rightOuterL, bsSplitY,
            botSymW, botEnterW, innerStart, innerEnd, innerW, b1, b2,
            wellT = 6.5f, wellB = topBottomY - 2.5f,
        )
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        val k = w / 360f

        panelPaint.color = col("#1B1B1D", "#E9E9ED")
        wellPaint.color = col("#232325", "#DFDFE4")
        shadowPaint.color = col("#0E0E10", "#B8BAC2")
        textPaint.color = col("#F2F2F7", "#1C1C1E")
        subTextPaint.color = col("#AEAEB2", "#525258")
        val accent = col("#C94A38", "#B3160E")
        redPaint.color = accent

        canvas.drawRoundRect(RectF(0f, 0f, w, h), 10f * k, 10f * k, panelPaint)

        val prefix = if (previewPanel == PreviewPanel.NUM_SIDEBAR) "num_" else "t9_"
        val g = computeGeom(k, prefix)
        geom = g
        val computed = mutableListOf<SeamGeom>()
        drawPanelBody(canvas, k, prefix, g, computed)
        seams = computed

        if (!editModeKeys) {
            strokePaint.color = accent
            strokePaint.alpha = 170
            strokePaint.strokeWidth = maxOf(1.5f, 1.4f * k)
            canvas.drawRoundRect(wellHighlightRect, 5.5f * k, 5.5f * k, strokePaint)
            strokePaint.alpha = 255
            return
        }

        for (s in seams) {
            val isActive = s.key == activeSeam
            redPaint.strokeWidth = (if (isActive) 2.4f else 1.3f) * k
            redPaint.alpha = if (isActive) 255 else 195
            canvas.drawLine(s.x1, s.y1, s.x2, s.y2, redPaint)

            val cx = (s.x1 + s.x2) / 2f
            val cy = (s.y1 + s.y2) / 2f
            val pw = (if (s.vertical) 12f else 26f) * k
            val ph = (if (s.vertical) 26f else 12f) * k
            val pillRect = RectF(cx - pw / 2f, cy - ph / 2f, cx + pw / 2f, cy + ph / 2f)
            strokePaint.color = accent
            strokePaint.strokeWidth = maxOf(1.2f, 1f * k)
            canvas.drawRoundRect(pillRect, 3.5f * k, 3.5f * k, wellPaint)
            canvas.drawRoundRect(pillRect, 3.5f * k, 3.5f * k, strokePaint)

            redPaint.strokeWidth = maxOf(1.4f, 1.2f * k)
            for (i in -1..1) {
                if (s.vertical) {
                    val ty = cy + i * 3.8f * k
                    canvas.drawLine(cx - 3f * k, ty, cx + 3f * k, ty, redPaint)
                } else {
                    val tx = cx + i * 3.8f * k
                    canvas.drawLine(tx, cy - 3f * k, tx, cy + 3f * k, redPaint)
                }
            }

            if (isActive) {
                subTextPaint.color = accent
                subTextPaint.textSize = 11f * k
                val ly = if (s.vertical) maxOf(12f * k, s.y1 - 5f * k) else s.y1 - 5f * k
                canvas.drawText(s.label, cx, ly, subTextPaint)
                subTextPaint.color = col("#AEAEB2", "#525258")
            }
        }
    }

    private fun drawKeyCard(canvas: Canvas, r: RectF, kind: String = "normal", label: String = "", sub: String = "", textSizeDp: Float = 13.5f, k: Float) {
        if (r.width() <= 2f || r.height() <= 2f) return
        val face = when (kind) {
            "action" -> col("#2E2E30", "#D4D5DC")
            "return" -> col("#38383B", "#CACCD5")
            else -> col("#464649", "#FFFFFF")
        }
        keyPaint.color = face
        val radius = 5.5f * k
        canvas.drawRoundRect(RectF(r.left, r.top + 1f * k, r.right, r.bottom), radius, radius, shadowPaint)
        canvas.drawRoundRect(RectF(r.left, r.top, r.right, r.bottom - 1f * k), radius, radius, keyPaint)
        if (label.isNotEmpty()) {
            textPaint.color = if (kind == "action") subTextPaint.color else col("#F2F2F7", "#1C1C1E")
            textPaint.textSize = textSizeDp * k
            if (sub.isNotEmpty()) {
                canvas.drawText(label, r.centerX(), r.centerY() - 2f * k, textPaint)
                subTextPaint.textSize = 7.2f * k
                canvas.drawText(sub, r.centerX(), r.centerY() + 8.5f * k, subTextPaint)
            } else {
                val y = r.centerY() - (textPaint.descent() + textPaint.ascent()) / 2f
                canvas.drawText(label, r.centerX(), y, textPaint)
            }
        }
    }

    private fun inset(left: Float, top: Float, right: Float, bottom: Float, mx: Float, my: Float, k: Float): RectF =
        RectF(left * k + mx * k, top * k + my * k, right * k - mx * k, bottom * k - my * k)

    private fun drawBackspace(canvas: Canvas, r: RectF, k: Float) {
        val cx = r.centerX()
        val cy = r.centerY()
        val s = 11f * k
        strokePaint.color = subTextPaint.color
        strokePaint.strokeWidth = 1.5f * k
        strokePaint.strokeJoin = Paint.Join.ROUND
        val p = Path().apply {
            moveTo(cx - s * 0.55f, cy)
            lineTo(cx - s * 0.05f, cy - s * 0.75f)
            lineTo(cx + s, cy - s * 0.75f)
            lineTo(cx + s, cy + s * 0.75f)
            lineTo(cx - s * 0.05f, cy + s * 0.75f)
            close()
        }
        canvas.drawPath(p, strokePaint)
        canvas.drawLine(cx + 1.5f * k, cy - 3f * k, cx + 6.5f * k, cy + 3f * k, strokePaint)
        canvas.drawLine(cx + 6.5f * k, cy - 3f * k, cx + 1.5f * k, cy + 3f * k, strokePaint)
    }

    private fun drawReturn(canvas: Canvas, r: RectF, k: Float) {
        val cx = r.centerX()
        val cy = r.centerY()
        val s = 8.5f * k
        strokePaint.color = subTextPaint.color
        strokePaint.strokeWidth = 1.6f * k
        strokePaint.strokeCap = Paint.Cap.ROUND
        val p = Path().apply {
            moveTo(cx + s * 0.7f, cy - s * 0.9f)
            lineTo(cx + s * 0.7f, cy + s * 0.4f)
            lineTo(cx - s * 0.6f, cy + s * 0.4f)
            moveTo(cx - s * 0.1f, cy - s * 0.2f)
            lineTo(cx - s * 0.65f, cy + s * 0.4f)
            lineTo(cx - s * 0.1f, cy + s * 1.0f)
        }
        canvas.drawPath(p, strokePaint)
    }

    private fun drawSidebarItems(canvas: Canvas, well: RectF, items: List<String>, k: Float) {
        canvas.save()
        canvas.clipRect(well)
        val hair = col("#1A000000", "#1A000000")
        val lineH = (well.height() - 3f * k) / 4f
        textPaint.textSize = 13f * k
        textPaint.color = subTextPaint.color
        for (i in items.indices) {
            val top = well.top + 1.5f * k + i * (lineH + k)
            if (top > well.bottom) break
            if (i > 0) {
                panelPaint.color = hair
                canvas.drawRect(well.left + 8f * k, top - 0.5f * k, well.right - 8f * k, top + 0.5f * k, panelPaint)
            }
            val y = top + lineH / 2f - (textPaint.descent() + textPaint.ascent()) / 2f
            canvas.drawText(items[i], well.centerX(), y, textPaint)
        }
        canvas.restore()
    }

    private fun makeSeam(key: String, vertical: Boolean, x1: Float, y1: Float, x2: Float, y2: Float, hitHalfDp: Float, k: Float, label: String): SeamGeom {
        val hs = hitHalfDp * k
        val hit = if (vertical) {
            RectF((x1 + x2) / 2f - hs, minOf(y1, y2) - 5f * k, (x1 + x2) / 2f + hs, maxOf(y1, y2) + 5f * k)
        } else {
            RectF(minOf(x1, x2) - 5f * k, (y1 + y2) / 2f - hs, maxOf(x1, x2) + 5f * k, (y1 + y2) / 2f + hs)
        }
        return SeamGeom(key, vertical, x1, y1, x2, y2, hit, label)
    }

    private fun seamLabel(key: String): String = when {
        key.endsWith("_bs_h") || key.endsWith("_top_h") -> {
            val total = if (key.endsWith("_bs_h")) KeyCustom.T9_RIGHT_H_TOTAL else KeyCustom.TOP_ROW_TOTAL
            "${v(key)} : ${total - v(key)}"
        }
        else -> "${v(key)} 格"
    }

    private fun drawPanelBody(canvas: Canvas, k: Float, prefix: String, g: Geom, outSeams: MutableList<SeamGeom>) {
        val hDp = panelHeightDp.toFloat()
        val well = RectF((3f + 2.5f) * k, g.wellT * k, (3f + g.sbW - 2.5f) * k, g.wellB * k)
        wellHighlightRect.set(well)
        canvas.drawRoundRect(well, 5f * k, 5f * k, wellPaint)
        drawSidebarItems(canvas, well, sidebarSymbols, k)

        val midL = 3f + g.sbW
        val midR = g.rightOuterL
        val isT9 = prefix == "t9_"
        val t9Labels = listOf("1" to "分词", "2" to "ABC", "3" to "DEF", "4" to "GHI", "5" to "JKL", "6" to "MNO", "7" to "PQRS", "8" to "TUV", "9" to "WXYZ")
        for (r in 0 until 3) {
            for (c in 0 until 3) {
                val rowL = midL + (midR - midL) * (c / 3f)
                val rowR = midL + (midR - midL) * ((c + 1) / 3f)
                val rowT = 4f + g.topRowH * (r / 3f)
                val rowB = 4f + g.topRowH * ((r + 1) / 3f)
                val rect = inset(rowL, rowT, rowR, rowB, 2.5f, 2.5f, k)
                if (isT9) {
                    val (d, letters) = t9Labels[r * 3 + c]
                    if (d == "1") {
                        drawKeyCard(canvas, rect, "normal", d, "", k = k, textSizeDp = 17f)
                        subTextPaint.textSize = 7.5f * k
                        canvas.drawText(letters, rect.centerX(), rect.bottom - 7f * k, subTextPaint)
                    } else {
                        drawKeyCard(canvas, rect, "normal", d, letters, k = k)
                    }
                } else {
                    drawKeyCard(canvas, rect, "normal", (r * 3 + c + 1).toString(), k = k, textSizeDp = 18f)
                }
            }
        }

        val backRect = inset(g.rightOuterL, 4f, 357f, g.bsSplitY, 2.5f, 2.5f, k)
        drawKeyCard(canvas, backRect, "action", k = k)
        drawBackspace(canvas, backRect, k)
        val secondRect = inset(g.rightOuterL, g.bsSplitY, 357f, g.topBottomY, 2.5f, 2.5f, k)
        drawKeyCard(canvas, secondRect, "action", if (isT9) "重输" else ".", k = k, textSizeDp = if (isT9) 13f else 20f)

        val symRect = inset(3f, g.topBottomY, g.innerStart, hDp, 2.5f, 2.5f, k)
        drawKeyCard(canvas, symRect, "action", "符", k = k)
        val enterRect = inset(g.innerEnd, g.topBottomY, 357f, hDp, 2.5f, 2.5f, k)
        drawKeyCard(canvas, enterRect, "return", k = k)
        drawReturn(canvas, enterRect, k)

        val innerSpecs = if (isT9) {
            listOf(Triple(g.innerStart, g.b1, "123" to true), Triple(g.b1, g.b2, "space" to true), Triple(g.b2, g.innerEnd, "中/En" to false))
        } else {
            listOf(Triple(g.innerStart, g.b1, "返回" to false), Triple(g.b1, g.b2, "0" to true), Triple(g.b2, g.innerEnd, "space" to false))
        }
        for ((l, r, spec) in innerSpecs) {
            val (txt, normalFace) = spec
            val rect = inset(l, g.topBottomY, r, hDp, 2.5f, 2.5f, k)
            if (txt == "space") {
                drawKeyCard(canvas, rect, if (isT9) "normal" else "action", k = k)
                strokePaint.color = subTextPaint.color
                strokePaint.strokeWidth = 1.6f * k
                canvas.drawLine(rect.left + 10f * k, rect.centerY(), rect.right - 10f * k, rect.centerY(), strokePaint)
            } else {
                drawKeyCard(canvas, rect, if (normalFace) "normal" else "action", txt, k = k, textSizeDp = 13f)
            }
        }

        val sbSeamX = (3f + g.sbW) * k
        outSeams.add(makeSeam("${prefix}sb_w", true, sbSeamX, g.wellT * k + 5f * k, sbSeamX, (g.wellT + g.topRowH * 0.45f) * k, 11f, k, seamLabel("${prefix}sb_w")))

        val rcSeamX = g.rightOuterL * k
        outSeams.add(makeSeam("${prefix}rc_w", true, rcSeamX, g.wellT * k + 5f * k, rcSeamX, (g.wellT + g.topRowH * 0.45f) * k, 10f, k, seamLabel("${prefix}rc_w")))

        val bsY = g.bsSplitY * k
        outSeams.add(makeSeam("${prefix}bs_h", false, rcSeamX + 5f * k, bsY, 357f * k - 5f * k, bsY, 12f, k, seamLabel("${prefix}bs_h")))

        val topY = g.topBottomY * k
        val topHandleLeft = (midL + (midR - midL) * 0.18f) * k
        val topHandleRight = (midL + (midR - midL) * 0.62f) * k
        outSeams.add(makeSeam("${prefix}top_h", false, topHandleLeft, topY, topHandleRight, topY, 11f, k, seamLabel("${prefix}top_h")))

        val bSymX = g.innerStart * k
        outSeams.add(makeSeam("${prefix}bot_sym_w", true, bSymX, g.topBottomY * k + 2f * k, bSymX, hDp * k - 2f * k, 11f, k, seamLabel("${prefix}bot_sym_w")))

        val b1X = g.b1 * k
        outSeams.add(makeSeam("${prefix}lf_w", true, b1X, g.topBottomY * k + 2f * k, b1X, hDp * k - 2f * k, 10f, k, seamLabel("${prefix}lf_w")))

        val b2X = g.b2 * k
        outSeams.add(makeSeam("${prefix}rf_w", true, b2X, g.topBottomY * k + 2f * k, b2X, hDp * k - 2f * k, 10f, k, seamLabel("${prefix}rf_w")))

        val bEnX = g.innerEnd * k
        outSeams.add(makeSeam("${prefix}bot_enter_w", true, bEnX, g.topBottomY * k + 2f * k, bEnX, hDp * k - 2f * k, 11f, k, seamLabel("${prefix}bot_enter_w")))
    }

    @Suppress("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (!editModeKeys) return false
                val hit = seams.filter { it.hit.contains(event.x, event.y) }
                    .minByOrNull { val dx = it.hit.centerX() - event.x; val dy = it.hit.centerY() - event.y; dx * dx + dy * dy }
                if (hit != null) {
                    activeSeam = hit.key
                    parent?.requestDisallowInterceptTouchEvent(true)
                    invalidate()
                    return true
                }
                return false
            }
            MotionEvent.ACTION_MOVE -> {
                val key = activeSeam ?: return false
                val g = geom ?: return true
                val k = width.toFloat() / 360f
                val xDp = event.x / k
                val yDp = event.y / k
                val totalBottom = KeyCustom.T9_BOTTOM_TOTAL.toFloat()
                val rawVal: Int? = when {
                    key.endsWith("bot_sym_w") -> Math.round((xDp - 3f) / KeyCustom.WIDTH_UNIT_DP)
                    key.endsWith("bot_enter_w") -> Math.round((357f - xDp) / KeyCustom.WIDTH_UNIT_DP)
                    key.endsWith("sb_w") -> Math.round((xDp - 3f) / KeyCustom.WIDTH_UNIT_DP)
                    key.endsWith("rc_w") -> Math.round((357f - xDp) / KeyCustom.WIDTH_UNIT_DP)
                    key.endsWith("bs_h") -> Math.round(((yDp - 4f) / g.topRowH.coerceAtLeast(1f)) * KeyCustom.T9_RIGHT_H_TOTAL)
                    key.endsWith("top_h") -> Math.round(((yDp - 4f) / (panelHeightDp - 4f)) * KeyCustom.TOP_ROW_TOTAL)
                    key.endsWith("lf_w") -> Math.round(((xDp - g.innerStart) / g.innerW) * totalBottom)
                    key.endsWith("rf_w") -> Math.round(((g.innerEnd - xDp) / g.innerW) * totalBottom)
                    else -> null
                }
                if (rawVal != null) {
                    val param = KeyCustom.GRID_PARAMS.firstOrNull { it.key == key }
                    if (param != null) {
                        val vNew = rawVal.coerceIn(param.min, param.max)
                        if (vals[key] != vNew) {
                            vals[key] = vNew
                            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                            onGridValueChange?.invoke(key, vNew)
                            invalidate()
                        }
                    }
                }
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                activeSeam = null
                parent?.requestDisallowInterceptTouchEvent(false)
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
