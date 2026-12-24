package com.rustime

import android.Manifest
import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.Editable
import android.text.TextUtils
import android.text.TextWatcher
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.graphics.ColorUtils
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat

class MainActivity : AppCompatActivity() {
    private lateinit var hostRoot: LinearLayout
    private lateinit var appTopBar: LinearLayout
    private lateinit var themeSegment: LinearLayout
    private lateinit var themeBtnMo: TextView
    private lateinit var themeBtnXuan: TextView
    private lateinit var mainScrollRoot: HostScrollView
    private lateinit var trialSection: LinearLayout
    private lateinit var setupSection: LinearLayout
    private lateinit var tvSetupTitle: TextView
    private lateinit var btnSetupPrimary: TextView
    private lateinit var trialBoxContainer: FrameLayout
    private lateinit var etTestInput: EditText
    private lateinit var tvShortcutCount: TextView
    private lateinit var etShortcutCode: EditText
    private lateinit var etShortcutText: EditText
    private lateinit var btnAddShortcut: TextView
    private lateinit var shortcutListContainer: LinearLayout
    private lateinit var phraseUnderline: View
    private lateinit var topSectionDivider: View
    private lateinit var appBarDivider: View
    private lateinit var footerDivider: View
    private lateinit var footerBar: LinearLayout
    private lateinit var tvTrialTitle: TextView
    private lateinit var tvPhraseTitle: TextView
    private lateinit var tvWordmark: TextView
    private lateinit var tvPhraseArrow: TextView
    private lateinit var brandIcon: ImageView
    private lateinit var tvAppVersion: TextView

    private lateinit var shortcutStore: ShortcutStore
    private lateinit var palette: HostPalette
    private lateinit var headingTf: Typeface
    private lateinit var handTf: Typeface
    private val mediumTf: Typeface by lazy { Typeface.create("sans-serif-medium", Typeface.NORMAL) }

    private var hostDark = false
    private var trialRows = BASE_TRIAL_ROWS
    private var trialHeightAnimator: ValueAnimator? = null
    private var lockedScrollY = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)

        hostDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES

        bindViews()
        headingTf = Typeface.SERIF
        handTf = Typeface.DEFAULT
        shortcutStore = ShortcutStore(this)

        applyTypefaces()
        setupWindowInsets()
        setupListeners()
        applyHostTheme()
        refreshImeStatus()
        renderShortcuts()

        val versionName = try {
            packageManager.getPackageInfo(packageName, 0).versionName ?: "0.0.0"
        } catch (_: Throwable) {
            "0.0.0"
        }
        tvAppVersion.text = "v$versionName"
        handleAudioPermIntent(intent)
    }

    private fun bindViews() {
        hostRoot = findViewById(R.id.hostRoot)
        appTopBar = findViewById(R.id.appTopBar)
        themeSegment = findViewById(R.id.themeSegment)
        themeBtnMo = findViewById(R.id.themeBtnMo)
        themeBtnXuan = findViewById(R.id.themeBtnXuan)
        mainScrollRoot = findViewById(R.id.mainScrollRoot)
        trialSection = findViewById(R.id.trialSection)
        setupSection = findViewById(R.id.setupSection)
        tvSetupTitle = findViewById(R.id.tvSetupTitle)
        btnSetupPrimary = findViewById(R.id.btnSetupPrimary)
        trialBoxContainer = findViewById(R.id.trialBoxContainer)
        etTestInput = findViewById(R.id.etTestInput)
        tvShortcutCount = findViewById(R.id.tvShortcutCount)
        etShortcutCode = findViewById(R.id.etShortcutCode)
        etShortcutText = findViewById(R.id.etShortcutText)
        btnAddShortcut = findViewById(R.id.btnAddShortcut)
        shortcutListContainer = findViewById(R.id.shortcutListContainer)
        phraseUnderline = findViewById(R.id.phraseUnderline)
        topSectionDivider = findViewById(R.id.topSectionDivider)
        appBarDivider = findViewById(R.id.appBarDivider)
        footerDivider = findViewById(R.id.footerDivider)
        footerBar = findViewById(R.id.footerBar)
        tvTrialTitle = findViewById(R.id.tvTrialTitle)
        tvPhraseTitle = findViewById(R.id.tvPhraseTitle)
        tvWordmark = findViewById(R.id.tvWordmark)
        tvPhraseArrow = findViewById(R.id.tvPhraseArrow)
        brandIcon = findViewById(R.id.brandIcon)
        tvAppVersion = findViewById(R.id.tvAppVersion)
    }

    private fun applyTypefaces() {
        tvWordmark.typeface = headingTf
        tvTrialTitle.typeface = headingTf
        tvSetupTitle.typeface = headingTf
        tvPhraseTitle.typeface = headingTf

        btnSetupPrimary.typeface = mediumTf
        btnAddShortcut.typeface = mediumTf
        etTestInput.typeface = handTf
        etShortcutCode.typeface = Typeface.MONOSPACE

        val targetLinePx = TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_SP,
            32f,
            resources.displayMetrics,
        )
        val fm = etTestInput.paint.fontMetricsInt
        val fontSpan = (fm.descent - fm.ascent).toFloat()
        val extra = targetLinePx - fontSpan
        etTestInput.setLineSpacing(extra, 1.0f)
    }

    private fun setupWindowInsets() {
        ViewCompat.setOnApplyWindowInsetsListener(hostRoot) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(0, sys.top, 0, sys.bottom)
            insets
        }
        ViewCompat.requestApplyInsets(hostRoot)
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun setupListeners() {
        themeBtnMo.setOnClickListener { setHostDark(true) }
        themeBtnXuan.setOnClickListener { setHostDark(false) }

        btnSetupPrimary.setOnClickListener {
            val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
            if (isImeEnabled()) {
                imm.showInputMethodPicker()
            } else {
                startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
            }
        }

        btnAddShortcut.setOnClickListener {
            val code = etShortcutCode.text.toString()
            val text = etShortcutText.text.toString()
            if (shortcutStore.addOrUpdate(code, text)) {
                etShortcutCode.text.clear()
                etShortcutText.text.clear()
                renderShortcuts()
                Toast.makeText(this, "已添加快捷短语", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "请输入英文字母短码与短语内容", Toast.LENGTH_SHORT).show()
            }
        }

        val onPhraseFocus = View.OnFocusChangeListener { _, _ -> updatePhraseUnderline() }
        etShortcutCode.onFocusChangeListener = onPhraseFocus
        etShortcutText.onFocusChangeListener = onPhraseFocus

        etTestInput.onFocusChangeListener = View.OnFocusChangeListener { _, hasFocus ->
            if (hasFocus) {
                lockedScrollY = mainScrollRoot.scrollY
                mainScrollRoot.scrollLocked = true
                etTestInput.post {
                    val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                    imm.showSoftInput(etTestInput, InputMethodManager.SHOW_IMPLICIT)
                }
            } else {
                mainScrollRoot.scrollLocked = false
            }
        }

        etTestInput.setOnTouchListener { v, event ->
            if (event.actionMasked == MotionEvent.ACTION_UP) {
                val edit = v as EditText
                if (!edit.hasFocus()) edit.requestFocus()
                edit.post {
                    val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                    imm.showSoftInput(edit, InputMethodManager.SHOW_IMPLICIT)
                }
            }
            false
        }

        etTestInput.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                etTestInput.post { fitTrialRows(animate = true) }
            }
        })
    }

    private fun setHostDark(dark: Boolean) {
        if (hostDark == dark) return
        hostDark = dark
        applyHostTheme()
    }

    private fun syncThemeWithSystem() {
        val systemDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        if (hostDark != systemDark) {
            hostDark = systemDark
            applyHostTheme()
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        syncThemeWithSystem()
        refreshImeStatus()
    }

    private fun applyHostTheme() {
        palette = if (hostDark) HostPalette.dark() else HostPalette.light()
        val density = resources.displayMetrics.density

        hostRoot.setBackgroundColor(palette.barBg)
        appTopBar.setBackgroundColor(palette.barBg)
        footerBar.setBackgroundColor(palette.page)
        mainScrollRoot.background = PaperGridBackgroundDrawable(palette, density)
        trialSection.setBackgroundColor(Color.TRANSPARENT)
        setupSection.setBackgroundColor(Color.TRANSPARENT)

        appBarDivider.setBackgroundColor(palette.line)
        topSectionDivider.setBackgroundColor(palette.line)
        footerDivider.setBackgroundColor(palette.line)

        tvWordmark.setTextColor(palette.ink)
        tvTrialTitle.setTextColor(palette.ink)
        tvSetupTitle.setTextColor(palette.ink)
        tvPhraseTitle.setTextColor(palette.ink)
        tvShortcutCount.setTextColor(palette.muted)
        tvPhraseArrow.setTextColor(palette.faint)

        etTestInput.setTextColor(palette.ink)
        etTestInput.setHintTextColor(ColorUtils.setAlphaComponent(palette.muted, 224))
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            etTestInput.textCursorDrawable?.mutate()?.setTint(palette.red)
        }

        etShortcutCode.setTextColor(palette.ink)
        etShortcutText.setTextColor(palette.ink)
        etShortcutCode.setHintTextColor(palette.muted)
        etShortcutText.setHintTextColor(palette.muted)

        btnAddShortcut.setTextColor(palette.redText)
        btnSetupPrimary.setTextColor(palette.onRed)
        btnSetupPrimary.background = hostPrimaryButtonBg(palette.red, palette.redPressed, 4f * density)

        brandIcon.background = hostRounded(Color.TRANSPARENT, 7f * density, palette.iconRing, dp(1))

        themeSegment.background = hostRounded(palette.segBg, 5f * density, palette.segBorder, dp(1))
        updateThemeSegmentButtons()
        updatePhraseUnderline()

        val lhInit = etTestInput.lineHeight.coerceAtLeast(dp(32)).toFloat()
        trialBoxContainer.background = TrialPaperDrawable(
            palette,
            density,
            lhInit,
            firstRuleOffsetPx(lhInit),
        )
        applySystemBars()
        fitTrialRows(animate = false)
    }

    private fun updateThemeSegmentButtons() {
        val density = resources.displayMetrics.density
        val radius = 3f * density
        if (hostDark) {
            themeBtnMo.background = hostRounded(palette.red, radius)
            themeBtnMo.setTextColor(Color.parseColor("#FCFAF5"))
            themeBtnMo.typeface = mediumTf
            themeBtnXuan.background = null
            themeBtnXuan.setTextColor(palette.ink2)
            themeBtnXuan.typeface = Typeface.create("sans-serif", Typeface.NORMAL)
        } else {
            themeBtnMo.background = null
            themeBtnMo.setTextColor(palette.ink2)
            themeBtnMo.typeface = Typeface.create("sans-serif", Typeface.NORMAL)
            themeBtnXuan.background = hostRounded(palette.red, radius)
            themeBtnXuan.setTextColor(Color.parseColor("#FCFAF5"))
            themeBtnXuan.typeface = mediumTf
        }
    }

    private fun updatePhraseUnderline() {
        if (!::palette.isInitialized) return
        val focused = etShortcutCode.hasFocus() || etShortcutText.hasFocus()
        phraseUnderline.setBackgroundColor(if (focused) palette.red else palette.fieldBottom)
    }

    private fun applySystemBars() {
        @Suppress("DEPRECATION")
        window.statusBarColor = palette.barBg
        @Suppress("DEPRECATION")
        window.navigationBarColor = palette.barBg
        val ctrl = WindowInsetsControllerCompat(window, window.decorView)
        ctrl.isAppearanceLightStatusBars = !hostDark
        ctrl.isAppearanceLightNavigationBars = !hostDark
    }

    private fun isImeEnabled(): Boolean {
        val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
        return imm.enabledInputMethodList.any { it.packageName == packageName }
    }

    private fun isImeActive(): Boolean {
        val currentId = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD) ?: ""
        return currentId.startsWith("$packageName/")
    }

    private fun refreshImeStatus() {
        if (!isImeActive()) {
            trialSection.visibility = View.GONE
            setupSection.visibility = View.VISIBLE
            if (!isImeEnabled()) {
                tvSetupTitle.text = "尚未启用输入法"
                btnSetupPrimary.text = "去系统设置开启 →"
            } else {
                tvSetupTitle.text = "已启用，尚未切换"
                btnSetupPrimary.text = "切换键盘 →"
            }
            mainScrollRoot.scrollLocked = false
        } else {
            trialSection.visibility = View.VISIBLE
            setupSection.visibility = View.GONE
            etTestInput.post { fitTrialRows(animate = false) }
        }
    }

    private fun currentMaxTrialRows(): Int {
        val insets = ViewCompat.getRootWindowInsets(hostRoot)
        val imeVisible = insets?.isVisible(WindowInsetsCompat.Type.ime()) ?: false
        if (!imeVisible || trialBoxContainer.height == 0) return 10
        val imeBottom = insets?.getInsets(WindowInsetsCompat.Type.ime())?.bottom ?: 0
        val rootLoc = IntArray(2).also { hostRoot.getLocationOnScreen(it) }
        val boxLoc = IntArray(2).also { trialBoxContainer.getLocationOnScreen(it) }
        val kbTopScreenY = rootLoc[1] + hostRoot.height - imeBottom
        val availBoxH = kbTopScreenY - boxLoc[1] - dp(16)
        val lh = etTestInput.lineHeight.coerceAtLeast(1)
        return ((availBoxH - etTestInput.paddingTop - etTestInput.paddingBottom - dp(2)) / lh).coerceIn(5, 12)
    }

    private fun fitTrialRows(animate: Boolean) {
        if (!::trialBoxContainer.isInitialized) return
        val text = etTestInput.text?.toString().orEmpty()
        if (text.isEmpty()) {
            trialRows = BASE_TRIAL_ROWS
        } else {
            val lineCount = (etTestInput.layout?.lineCount ?: 1).coerceAtLeast(1)
            val maxR = currentMaxTrialRows()
            while (lineCount >= trialRows - 1 && trialRows < maxR) {
                trialRows++
            }
        }
        val lh = etTestInput.lineHeight.coerceAtLeast(1)
        val targetH = trialRows * lh + etTestInput.paddingTop + etTestInput.paddingBottom
        applyTrialBoxHeight(targetH, animate)
        (trialBoxContainer.background as? TrialPaperDrawable)?.setMetrics(lh.toFloat(), firstRuleOffsetPx(lh.toFloat()))
    }

    private fun firstRuleOffsetPx(lineHeightPx: Float): Float {
        val layout = etTestInput.layout
        val baseline0 = if (layout != null && layout.lineCount > 0) {
            layout.getLineBaseline(0).toFloat()
        } else {
            val fm = etTestInput.paint.fontMetricsInt
            (fm.descent - fm.ascent).toFloat() * 0.85f
        }
        return etTestInput.top + etTestInput.getExtendedPaddingTop() + baseline0 + dpF(5f)
    }

    private fun applyTrialBoxHeight(targetH: Int, animate: Boolean) {
        val lp = trialBoxContainer.layoutParams
        val currentH = if (trialBoxContainer.height > 0) trialBoxContainer.height else lp.height
        trialHeightAnimator?.cancel()
        if (!animate || currentH == targetH || currentH <= 0) {
            lp.height = targetH
            trialBoxContainer.layoutParams = lp
            etTestInput.scrollY = 0
            if (mainScrollRoot.scrollLocked) mainScrollRoot.forceScrollTo(0, lockedScrollY)
            return
        }
        trialHeightAnimator = ValueAnimator.ofInt(currentH, targetH).apply {
            duration = 240L
            interpolator = DecelerateInterpolator(1.3f)
            addUpdateListener { anim ->
                lp.height = anim.animatedValue as Int
                trialBoxContainer.layoutParams = lp
                etTestInput.scrollY = 0
                if (mainScrollRoot.scrollLocked) mainScrollRoot.forceScrollTo(0, lockedScrollY)
            }
            start()
        }
    }

    private fun renderShortcuts() {
        val items = shortcutStore.getItems()
        tvShortcutCount.text = if (items.isEmpty()) "" else "${items.size} 条"
        shortcutListContainer.removeAllViews()
        val density = resources.displayMetrics.density

        items.forEachIndexed { index, item ->
            if (index > 0) {
                val divider = View(this).apply {
                    background = DashedLineDrawable(
                        palette.line,
                        4f * density,
                        4f * density,
                        density.coerceAtLeast(1f),
                    )
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        dp(1),
                    )
                }
                shortcutListContainer.addView(divider)
            }

            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                minimumHeight = dp(48)
                setPadding(0, dp(4), 0, dp(4))
            }

            val codeTv = TextView(this).apply {
                text = item.code
                typeface = Typeface.MONOSPACE
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                setTextColor(palette.redText)
                letterSpacing = 0.02f
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                layoutParams = LinearLayout.LayoutParams(dp(88), ViewGroup.LayoutParams.WRAP_CONTENT)
            }

            val phraseTv = TextView(this).apply {
                text = item.text
                typeface = Typeface.SANS_SERIF
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                setTextColor(palette.ink)
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }

            val delBtn = ImageButton(this).apply {
                setImageResource(R.drawable.ic_close)
                imageTintList = ColorStateList.valueOf(palette.faint)
                scaleType = ImageView.ScaleType.CENTER_INSIDE
                background = null
                contentDescription = "删除"
                setPadding(dp(6), dp(6), dp(6), dp(6))
                layoutParams = LinearLayout.LayoutParams(dp(30), dp(30)).apply {
                    marginStart = dp(4)
                }
                setOnClickListener {
                    shortcutStore.deleteAt(index)
                    renderShortcuts()
                }
            }

            row.addView(codeTv)
            row.addView(phraseTv)
            row.addView(delBtn)
            shortcutListContainer.addView(row)
        }
    }

    override fun onResume() {
        super.onResume()
        syncThemeWithSystem()
        refreshImeStatus()
        renderShortcuts()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        refreshImeStatus()
        renderShortcuts()
        handleAudioPermIntent(intent)
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            syncThemeWithSystem()
            refreshImeStatus()
        }
    }

    override fun onDestroy() {
        trialHeightAnimator?.cancel()
        super.onDestroy()
    }

    private fun handleAudioPermIntent(target: Intent?) {
        if (target?.getBooleanExtra(EXTRA_REQUEST_AUDIO_PERM, false) != true) return
        target.removeExtra(EXTRA_REQUEST_AUDIO_PERM)
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) {
            Toast.makeText(this, "麦克风权限已开启，长按空格即可说话", Toast.LENGTH_SHORT).show()
            finish()
            return
        }
        finishAfterAudioPerm = true
        ActivityCompat.requestPermissions(
            this,
            arrayOf(Manifest.permission.RECORD_AUDIO),
            REQ_RECORD_AUDIO,
        )
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_RECORD_AUDIO) {
            val ok = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
            Toast.makeText(
                this,
                if (ok) "已授权麦克风，长按空格即可离线语音输入" else "未授予麦克风权限，无法使用语音输入",
                Toast.LENGTH_SHORT,
            ).show()
            if (finishAfterAudioPerm) {
                finishAfterAudioPerm = false
                finish()
            }
        }
    }

    private fun dp(value: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value.toFloat(), resources.displayMetrics).toInt()

    private fun dpF(value: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value, resources.displayMetrics)

    private var finishAfterAudioPerm = false

    companion object {
        const val EXTRA_REQUEST_AUDIO_PERM = "com.rustime.REQUEST_AUDIO_PERM"
        private const val REQ_RECORD_AUDIO = 1001
        private const val BASE_TRIAL_ROWS = 5
    }
}
