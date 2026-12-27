package com.rustime

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.database.ContentObserver
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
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
    private lateinit var statusCard: LinearLayout
    private lateinit var statusDot: View
    private lateinit var tvStatusTitle: TextView
    private lateinit var btnSetupPrimary: TextView
    private lateinit var trialSection: LinearLayout
    private lateinit var btnClearTrial: TextView
    private lateinit var etTestInput: InkTrialView
    private lateinit var keyboardCard: LinearLayout
    private lateinit var tvKbTitle: TextView
    private lateinit var segZhGroup: LinearLayout
    private lateinit var segZhT9: TextView
    private lateinit var segZh26: TextView
    private lateinit var segKbHGroup: LinearLayout
    private lateinit var segKbH0: TextView
    private lateinit var segKbH1: TextView
    private lateinit var segKbH2: TextView
    private lateinit var segFontGroup: LinearLayout
    private lateinit var segFont0: TextView
    private lateinit var segFont1: TextView
    private lateinit var segFont2: TextView
    private lateinit var segHapGroup: LinearLayout
    private lateinit var segHap0: TextView
    private lateinit var segHap1: TextView
    private lateinit var segHap2: TextView
    private lateinit var segHap3: TextView
    private lateinit var toggleGridContainer: LinearLayout
    private lateinit var domainCard: LinearLayout
    private lateinit var tvDomainTitle: TextView
    private lateinit var tvDomainSummary: TextView
    private lateinit var domainGridContainer: ViewGroup
    private lateinit var phraseCard: LinearLayout
    private lateinit var tvPhraseTitle: TextView
    private lateinit var tvShortcutCount: TextView
    private lateinit var etShortcutCode: EditText
    private lateinit var etShortcutText: EditText
    private lateinit var tvPhraseArrow: TextView
    private lateinit var btnAddShortcut: TextView
    private lateinit var shortcutEmptyView: FrameLayout
    private lateinit var tvSampleCode: TextView
    private lateinit var tvSampleArrow: TextView
    private lateinit var tvSampleText: TextView
    private lateinit var btnFillSample: TextView
    private lateinit var shortcutListContainer: LinearLayout
    private lateinit var tvWordmark: TextView
    private lateinit var brandIcon: ImageView
    private lateinit var tvAppVersion: TextView

    private lateinit var tuneEntryCard: LinearLayout
    private lateinit var tvTuneEntryTitle: TextView
    private lateinit var tvTuneEntryPreview: TextView
    private lateinit var customizeRoot: LinearLayout
    private lateinit var btnTuneBack: ImageButton
    private lateinit var tvTunePageTitle: TextView
    private lateinit var btnTuneReset: TextView
    private lateinit var tvTuneEntryArrow: TextView
    private lateinit var tuneUnionCard: LinearLayout
    private lateinit var tuneUnionDivider: View
    private lateinit var tunePoolDivider: View
    private lateinit var segTuneModeTrial: TextView
    private lateinit var segTunePanelGroup: LinearLayout
    private lateinit var segTunePanelNum: TextView
    private lateinit var segTunePanelT9: TextView
    private lateinit var segTuneKindGroup: LinearLayout
    private lateinit var segTuneKindKeys: TextView
    private lateinit var segTuneKindSymbols: TextView
    private lateinit var tuneScroll: HostScrollView
    private lateinit var tunePreviewCard: LinearLayout
    private lateinit var tunePreview: KeyboardTunePreviewView
    private lateinit var tuneTrialContainer: LinearLayout
    private lateinit var btnClearCustomTrial: TextView
    private lateinit var customTrialInput: InkTrialView
    private lateinit var tuneEditContainer: LinearLayout
    private lateinit var tuneSymbolCard: LinearLayout
    private lateinit var tvTuneSymTitle: TextView
    private lateinit var tvTuneSymCount: TextView
    private lateinit var tuneSymbolGrid: LinearLayout
    private lateinit var tunePoolCard: LinearLayout
    private lateinit var tvTunePoolTitle: TextView
    private lateinit var tunePoolGrid: LinearLayout
    private lateinit var tuneStepCard: LinearLayout
    private lateinit var tuneStepContainer: LinearLayout

    private var customizeOpen = false
    private var tuneModeTrial = false
    private var tunePanelIsNum = true
    private var tuneKindIsKeys = true
    private var selectedSymbolIndex = -1
    private val stepperValueViews = HashMap<String, TextView>()

    private lateinit var shortcutStore: ShortcutStore
    private lateinit var settingsPrefs: SharedPreferences
    private lateinit var palette: HostPalette
    private val mediumTf: Typeface by lazy { Typeface.create("sans-serif-medium", Typeface.NORMAL) }
    private var themeToast: Toast? = null
    private var hostDark = false
    private var finishAfterAudioPerm = false

    private data class ToggleSpec(val key: String, val label: String, val defaultVal: Boolean)
    private val toggleSpecs = listOf(
        ToggleSpec("fuzzy_pinyin", "模糊音", false),
        ToggleSpec("zh_swype_enabled", "中文滑行", true),
        ToggleSpec("voice_input_enabled", "离线语音", true),
        ToggleSpec("smart_memory_enabled", "场景记忆", false),
        ToggleSpec("en_spell_correct_enabled", "英文纠错", true),
        ToggleSpec("emoji_candidates_enabled", "Emoji 候选", true),
    )
    private val packSpecs = listOf(
        "idiom" to "扩展成语",
        "medical" to "医学",
        "law" to "法律",
        "finance" to "财经",
        "it" to "IT理工",
        "auto" to "汽车",
        "food" to "饮食",
        "place" to "地名",
    )

    private val imeSettingsObserver = object : ContentObserver(Handler(Looper.getMainLooper())) {
        override fun onChange(selfChange: Boolean) {
            refreshImeStatus()
        }
    }

    private val prefListener = SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
        when {
            key == "theme_mode" -> syncThemeWithSystem()
            key == KeyCustom.KEY_NUM_SIDEBAR_SYMBOLS -> {
                if (::tunePreview.isInitialized) {
                    syncTuneFromPrefs()
                    if (customizeOpen && tunePanelIsNum) renderSymbolGrids()
                }
            }
            key == KeyCustom.KEY_T9_SIDEBAR_SYMBOLS -> {
                if (::tunePreview.isInitialized) {
                    syncTuneFromPrefs()
                    if (customizeOpen && !tunePanelIsNum) renderSymbolGrids()
                }
            }
            KeyCustom.isGridPrefKey(key) -> {
                if (::tunePreview.isInitialized) {
                    tunePreview.setGridValuesFromPrefs(settingsPrefs)
                    syncStepperValues()
                }
            }
            isSettingKey(key) -> syncSettingsWidgets()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)

        settingsPrefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        hostDark = currentThemeModeDark()
        palette = if (hostDark) HostPalette.dark() else HostPalette.light()
        shortcutStore = ShortcutStore(this)

        bindViews()
        etTestInput.setHostPalette(HostPalette.light())
        applyTypefaces()
        setupWindowInsets()
        buildSettingWidgets()
        buildStepperRows(tunePanelIsNum)
        setupListeners()
        applyHostTheme()
        syncSettingsWidgets()
        refreshImeStatus()
        renderShortcuts()
        onBackPressedDispatcher.addCallback(this, object : androidx.activity.OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (customizeOpen) {
                    closeCustomizePage()
                } else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })

        val versionName = try {
            packageManager.getPackageInfo(packageName, 0).versionName ?: "0.0.0"
        } catch (_: Throwable) {
            "0.0.0"
        }
        tvAppVersion.text = "v$versionName"
        settingsPrefs.registerOnSharedPreferenceChangeListener(prefListener)
        runCatching {
            contentResolver.registerContentObserver(
                Settings.Secure.getUriFor(Settings.Secure.DEFAULT_INPUT_METHOD),
                false,
                imeSettingsObserver,
            )
            contentResolver.registerContentObserver(
                Settings.Secure.getUriFor(Settings.Secure.ENABLED_INPUT_METHODS),
                false,
                imeSettingsObserver,
            )
        }
        handleAudioPermIntent(intent)
    }

    private fun bindViews() {
        hostRoot = findViewById(R.id.hostRoot)
        appTopBar = findViewById(R.id.appTopBar)
        themeSegment = findViewById(R.id.themeSegment)
        themeBtnMo = findViewById(R.id.themeBtnMo)
        themeBtnXuan = findViewById(R.id.themeBtnXuan)
        mainScrollRoot = findViewById(R.id.mainScrollRoot)
        statusCard = findViewById(R.id.statusCard)
        statusDot = findViewById(R.id.statusDot)
        tvStatusTitle = findViewById(R.id.tvStatusTitle)
        btnSetupPrimary = findViewById(R.id.btnSetupPrimary)
        trialSection = findViewById(R.id.trialSection)
        btnClearTrial = findViewById(R.id.btnClearTrial)
        etTestInput = findViewById(R.id.etTestInput)
        keyboardCard = findViewById(R.id.keyboardCard)
        tvKbTitle = findViewById(R.id.tvKbTitle)
        segZhGroup = findViewById(R.id.segZhGroup)
        segZhT9 = findViewById(R.id.segZhT9)
        segZh26 = findViewById(R.id.segZh26)
        segKbHGroup = findViewById(R.id.segKbHGroup)
        segKbH0 = findViewById(R.id.segKbH0)
        segKbH1 = findViewById(R.id.segKbH1)
        segKbH2 = findViewById(R.id.segKbH2)
        segFontGroup = findViewById(R.id.segFontGroup)
        segFont0 = findViewById(R.id.segFont0)
        segFont1 = findViewById(R.id.segFont1)
        segFont2 = findViewById(R.id.segFont2)
        segHapGroup = findViewById(R.id.segHapGroup)
        segHap0 = findViewById(R.id.segHap0)
        segHap1 = findViewById(R.id.segHap1)
        segHap2 = findViewById(R.id.segHap2)
        segHap3 = findViewById(R.id.segHap3)
        toggleGridContainer = findViewById(R.id.toggleGridContainer)
        domainCard = findViewById(R.id.domainCard)
        tvDomainTitle = findViewById(R.id.tvDomainTitle)
        tvDomainSummary = findViewById(R.id.tvDomainSummary)
        domainGridContainer = findViewById(R.id.domainGridContainer)
        phraseCard = findViewById(R.id.phraseCard)
        tvPhraseTitle = findViewById(R.id.tvPhraseTitle)
        tvShortcutCount = findViewById(R.id.tvShortcutCount)
        etShortcutCode = findViewById(R.id.etShortcutCode)
        etShortcutText = findViewById(R.id.etShortcutText)
        tvPhraseArrow = findViewById(R.id.tvPhraseArrow)
        btnAddShortcut = findViewById(R.id.btnAddShortcut)
        shortcutEmptyView = findViewById(R.id.shortcutEmptyView)
        tvSampleCode = findViewById(R.id.tvSampleCode)
        tvSampleArrow = findViewById(R.id.tvSampleArrow)
        tvSampleText = findViewById(R.id.tvSampleText)
        btnFillSample = findViewById(R.id.btnFillSample)
        shortcutListContainer = findViewById(R.id.shortcutListContainer)
        tvWordmark = findViewById(R.id.tvWordmark)
        brandIcon = findViewById(R.id.brandIcon)
        tvAppVersion = findViewById(R.id.tvAppVersion)

        tuneEntryCard = findViewById(R.id.tuneEntryCard)
        tvTuneEntryTitle = findViewById(R.id.tvTuneEntryTitle)
        tvTuneEntryPreview = findViewById(R.id.tvTuneEntryPreview)
        customizeRoot = findViewById(R.id.customizeRoot)
        btnTuneBack = findViewById(R.id.btnTuneBack)
        tvTunePageTitle = findViewById(R.id.tvTunePageTitle)
        btnTuneReset = findViewById(R.id.btnTuneReset)
        tvTuneEntryArrow = findViewById(R.id.tvTuneEntryArrow)
        tuneUnionCard = findViewById(R.id.tuneUnionCard)
        tuneUnionDivider = findViewById(R.id.tuneUnionDivider)
        tunePoolDivider = findViewById(R.id.tunePoolDivider)
        segTuneModeTrial = findViewById(R.id.segTuneModeTrial)
        segTunePanelGroup = findViewById(R.id.segTunePanelGroup)
        segTunePanelNum = findViewById(R.id.segTunePanelNum)
        segTunePanelT9 = findViewById(R.id.segTunePanelT9)
        segTuneKindGroup = findViewById(R.id.segTuneKindGroup)
        segTuneKindKeys = findViewById(R.id.segTuneKindKeys)
        segTuneKindSymbols = findViewById(R.id.segTuneKindSymbols)
        tuneScroll = findViewById(R.id.tuneScroll)
        tunePreviewCard = findViewById(R.id.tunePreviewCard)
        tunePreview = findViewById(R.id.tunePreview)
        tuneTrialContainer = findViewById(R.id.tuneTrialContainer)
        btnClearCustomTrial = findViewById(R.id.btnClearCustomTrial)
        customTrialInput = findViewById(R.id.customTrialInput)
        tuneEditContainer = findViewById(R.id.tuneEditContainer)
        tuneSymbolCard = findViewById(R.id.tuneSymbolCard)
        tvTuneSymTitle = findViewById(R.id.tvTuneSymTitle)
        tvTuneSymCount = findViewById(R.id.tvTuneSymCount)
        tuneSymbolGrid = findViewById(R.id.tuneSymbolGrid)
        tunePoolCard = findViewById(R.id.tunePoolCard)
        tvTunePoolTitle = findViewById(R.id.tvTunePoolTitle)
        tunePoolGrid = findViewById(R.id.tunePoolGrid)
        tuneStepCard = findViewById(R.id.tuneStepCard)
        tuneStepContainer = findViewById(R.id.tuneStepContainer)
    }

    private fun applyTypefaces() {
        tvWordmark.typeface = Typeface.SERIF
        tvKbTitle.typeface = Typeface.SERIF
        tvDomainTitle.typeface = Typeface.SERIF
        tvPhraseTitle.typeface = Typeface.SERIF
        tvTuneEntryTitle.typeface = Typeface.SERIF
        tvTunePageTitle.typeface = Typeface.SERIF
        tvTuneSymTitle.typeface = Typeface.SERIF
        tvTunePoolTitle.typeface = Typeface.SERIF
        btnTuneReset.typeface = mediumTf
        btnSetupPrimary.typeface = mediumTf
        btnAddShortcut.typeface = mediumTf
        btnClearTrial.typeface = mediumTf
        btnFillSample.typeface = mediumTf
        etShortcutCode.typeface = Typeface.MONOSPACE
        tvSampleText.text = SAMPLE_TEXT
    }

    private fun setupWindowInsets() {
        ViewCompat.setOnApplyWindowInsetsListener(hostRoot) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(0, sys.top, 0, sys.bottom)
            insets
        }
        ViewCompat.requestApplyInsets(hostRoot)
    }

    private fun makeDotChip(label: String, tagStr: String, textSizeSp: Float): LinearLayout {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            isClickable = true
            isFocusable = true
            tag = tagStr
            setPadding(dp(6), 0, dp(6), 0)
        }
        val dot = View(this).apply { tag = "dot" }
        row.addView(dot, LinearLayout.LayoutParams(dp(6), dp(6)))
        val tv = TextView(this).apply {
            text = label
            tag = "label"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, textSizeSp)
            setSingleLine(true)
            maxLines = 1
        }
        row.addView(tv, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            marginStart = dp(7)
        })
        return row
    }

    private fun buildSettingWidgets() {
        toggleGridContainer.removeAllViews()
        toggleSpecs.chunked(2).forEachIndexed { rowIdx, pair ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { if (rowIdx > 0) topMargin = dp(8) }
            }
            pair.forEachIndexed { colIdx, spec ->
                val chip = makeDotChip(spec.label, "tog_${spec.key}", 12.5f)
                row.addView(chip, LinearLayout.LayoutParams(0, dp(38)).apply {
                    weight = 1f
                    if (colIdx == 0) marginEnd = dp(8)
                })
            }
            toggleGridContainer.addView(row)
        }

        domainGridContainer.removeAllViews()
        (domainGridContainer as? HostFlowLayout)?.setSpacing(dp(8), dp(9))
        packSpecs.forEach { (id, label) ->
            val chip = makeDotChip(label, "pack_$id", 12.5f).apply {
                setPadding(dp(12), 0, dp(13), 0)
            }
            domainGridContainer.addView(chip, ViewGroup.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(34)))
        }
    }

    private fun forEachDotChip(container: ViewGroup, action: (ViewGroup, String) -> Unit) {
        for (i in 0 until container.childCount) {
            val child = container.getChildAt(i) as? ViewGroup ?: continue
            val tagStr = child.tag as? String
            if (tagStr != null && child.findViewWithTag<View>("dot") != null) {
                action(child, tagStr)
            } else {
                for (j in 0 until child.childCount) {
                    val chip = child.getChildAt(j) as? ViewGroup ?: continue
                    val ctag = chip.tag as? String ?: continue
                    action(chip, ctag)
                }
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun setupListeners() {
        themeBtnMo.setOnClickListener { setHostDark(true) }
        themeBtnXuan.setOnClickListener { setHostDark(false) }
        val resetAuto = View.OnLongClickListener {
            settingsPrefs.edit().putInt("theme_mode", 0).apply()
            syncThemeWithSystem()
            showThemeToast("已恢复自动，跟随系统深浅色")
            true
        }
        themeBtnMo.setOnLongClickListener(resetAuto)
        themeBtnXuan.setOnLongClickListener(resetAuto)

        btnSetupPrimary.setOnClickListener {
            val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
            if (!isImeEnabled()) {
                startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
            } else {
                imm.showInputMethodPicker()
            }
        }

        btnAddShortcut.setOnClickListener {
            val code = etShortcutCode.text.toString()
            val text = etShortcutText.text.toString()
            if (shortcutStore.addOrUpdate(code, text)) {
                etShortcutCode.text.clear()
                etShortcutText.text.clear()
                renderShortcuts()
            } else {
                Toast.makeText(this, "请输入英文字母短码与短语内容", Toast.LENGTH_SHORT).show()
            }
        }

        btnFillSample.setOnClickListener {
            etShortcutCode.setText(SAMPLE_CODE)
            etShortcutText.setText(SAMPLE_TEXT)
            etShortcutText.requestFocus()
            etShortcutText.setSelection(SAMPLE_TEXT.length)
            val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
            imm.showSoftInput(etShortcutText, InputMethodManager.SHOW_IMPLICIT)
        }

        val onPhraseFocus = View.OnFocusChangeListener { v, _ -> updateFieldBackground(v as EditText) }
        etShortcutCode.onFocusChangeListener = onPhraseFocus
        etShortcutText.onFocusChangeListener = onPhraseFocus

        btnClearTrial.setOnClickListener {
            etTestInput.clearInkWithFade()
            updateTrialAux()
        }
        etTestInput.onContentChanged = { updateTrialAux() }

        tuneEntryCard.setOnClickListener { openCustomizePage() }
        btnTuneBack.setOnClickListener { closeCustomizePage() }
        btnTuneReset.setOnClickListener {
            KeyCustom.resetAll(settingsPrefs)
            selectedSymbolIndex = -1
            buildStepperRows(tunePanelIsNum)
            syncTuneFromPrefs()
            if (customizeOpen) renderSymbolGrids()
        }
        segTuneModeTrial.setOnClickListener { setTuneMode(!tuneModeTrial) }
        segTunePanelNum.setOnClickListener { setTunePanel(true) }
        segTunePanelT9.setOnClickListener { setTunePanel(false) }
        segTuneKindKeys.setOnClickListener { setTuneKind(true) }
        segTuneKindSymbols.setOnClickListener { setTuneKind(false) }
        btnClearCustomTrial.setOnClickListener {
            customTrialInput.clearInkWithFade()
            updateCustomTrialAux()
        }
        customTrialInput.onContentChanged = { updateCustomTrialAux() }
        tunePreview.onGridValueChange = { key, value ->
            KeyCustom.setGridValue(settingsPrefs, key, value)
            syncStepperValues()
        }

        segZhT9.setOnClickListener { writeStringPref("preferred_zh_panel", "t9") }
        segZh26.setOnClickListener { writeStringPref("preferred_zh_panel", "zh26") }
        segKbH0.setOnClickListener { writeIntPref("kb_height_level", 0) }
        segKbH1.setOnClickListener { writeIntPref("kb_height_level", 1) }
        segKbH2.setOnClickListener { writeIntPref("kb_height_level", 2) }
        segFont0.setOnClickListener { writeIntPref("font_size_level", 0) }
        segFont1.setOnClickListener { writeIntPref("font_size_level", 1) }
        segFont2.setOnClickListener { writeIntPref("font_size_level", 2) }
        segHap0.setOnClickListener { writeIntPref("haptic_level", 0) }
        segHap1.setOnClickListener { writeIntPref("haptic_level", 1) }
        segHap2.setOnClickListener { writeIntPref("haptic_level", 2) }
        segHap3.setOnClickListener { writeIntPref("haptic_level", 3) }

        forEachDotChip(toggleGridContainer) { chip, tagStr ->
            chip.setOnClickListener { v ->
                bounceChip(v)
                val key = tagStr.removePrefix("tog_")
                val spec = toggleSpecs.first { it.key == key }
                val next = !settingsPrefs.getBoolean(spec.key, spec.defaultVal)
                settingsPrefs.edit().putBoolean(spec.key, next).apply()
                syncSettingsWidgets()
            }
        }
        forEachDotChip(domainGridContainer) { chip, tagStr ->
            chip.setOnClickListener { v ->
                bounceChip(v)
                val packId = tagStr.removePrefix("pack_")
                val cur = settingsPrefs.getStringSet("enabled_domain_packs", emptySet()) ?: emptySet()
                val next = HashSet(cur)
                if (!next.add(packId)) next.remove(packId)
                settingsPrefs.edit().putStringSet("enabled_domain_packs", next).apply()
                syncSettingsWidgets()
            }
        }
    }

    private fun writeIntPref(key: String, value: Int) {
        if (value >= 0) settingsPrefs.edit().putInt(key, value).apply()
        syncSettingsWidgets()
    }

    private fun writeStringPref(key: String, value: String) {
        settingsPrefs.edit().putString(key, value).apply()
        syncSettingsWidgets()
        refreshImeStatus()
    }

    private fun bounceChip(v: View) {
        v.animate().cancel()
        v.animate().scaleX(0.96f).scaleY(0.96f).setDuration(65L).withEndAction {
            v.animate().scaleX(1f).scaleY(1f).setDuration(120L).start()
        }.start()
    }

    private fun ovalDot(color: Int): GradientDrawable = GradientDrawable().apply {
        shape = GradientDrawable.OVAL
        setColor(color)
    }

    private fun styleDotChip(chip: ViewGroup, on: Boolean, borderSoft: Boolean) {
        val dot = chip.findViewWithTag<View>("dot") ?: return
        val label = chip.findViewWithTag<TextView>("label") ?: return
        dot.background = ovalDot(if (on) palette.red else palette.faint)
        if (on) {
            chip.background = hostRounded(palette.well, dpF(4f), palette.line, maxOf(1, dp(1)))
            label.setTextColor(palette.ink)
            label.typeface = mediumTf
        } else {
            chip.background = hostRounded(palette.well, dpF(4f), if (borderSoft) palette.lineSoft else palette.line, maxOf(1, dp(1)))
            label.setTextColor(palette.ink2)
            label.typeface = Typeface.DEFAULT
        }
    }

    private fun syncSettingsWidgets() {
        if (!::palette.isInitialized) return

        val zhPref = settingsPrefs.getString("preferred_zh_panel", "t9")
        styleSegButton(segZhT9, zhPref != "zh26")
        styleSegButton(segZh26, zhPref == "zh26")
        segZhGroup.background = hostRounded(palette.segBg, dpF(5f), palette.segBorder, maxOf(1, dp(1)))

        val kh = settingsPrefs.getInt("kb_height_level", 1).coerceIn(0, 2)
        if (::tunePreview.isInitialized) {
            tunePreview.panelHeightDp = PanelController.keyboardPanelUnits360(resources, kh)
        }
        styleSegButton(segKbH0, kh == 0)
        styleSegButton(segKbH1, kh == 1)
        styleSegButton(segKbH2, kh == 2)
        segKbHGroup.background = hostRounded(palette.segBg, dpF(5f), palette.segBorder, maxOf(1, dp(1)))

        val fs = settingsPrefs.getInt("font_size_level", 1).coerceIn(0, 2)
        styleSegButton(segFont0, fs == 0)
        styleSegButton(segFont1, fs == 1)
        styleSegButton(segFont2, fs == 2)
        segFontGroup.background = hostRounded(palette.segBg, dpF(5f), palette.segBorder, maxOf(1, dp(1)))

        val hap = settingsPrefs.getInt("haptic_level", 0).coerceIn(0, 3)
        styleSegButton(segHap0, hap == 0)
        styleSegButton(segHap1, hap == 1)
        styleSegButton(segHap2, hap == 2)
        styleSegButton(segHap3, hap == 3)
        segHapGroup.background = hostRounded(palette.segBg, dpF(5f), palette.segBorder, maxOf(1, dp(1)))

        forEachDotChip(toggleGridContainer) { chip, tagStr ->
            val key = tagStr.removePrefix("tog_")
            val spec = toggleSpecs.first { it.key == key }
            val on = settingsPrefs.getBoolean(spec.key, spec.defaultVal)
            styleDotChip(chip, on, borderSoft = false)
        }

        val enabledPacks = settingsPrefs.getStringSet("enabled_domain_packs", emptySet()) ?: emptySet()
        tvDomainSummary.text = if (enabledPacks.isEmpty()) "" else "${enabledPacks.size}"
        forEachDotChip(domainGridContainer) { chip, tagStr ->
            val packId = tagStr.removePrefix("pack_")
            val on = enabledPacks.contains(packId)
            styleDotChip(chip, on, borderSoft = true)
        }
    }

    private fun styleNeutralTab(tv: TextView, active: Boolean) {
        tv.background = if (active) hostRounded(palette.well, dpF(4f)) else null
        tv.setTextColor(if (active) palette.ink else palette.ink2)
        tv.typeface = if (active) mediumTf else Typeface.DEFAULT
    }

    private fun styleSegButton(tv: TextView, active: Boolean) {
        tv.background = if (active) hostRounded(palette.red, dpF(3.5f)) else null
        tv.setTextColor(if (active) palette.onRed else palette.ink2)
        tv.typeface = if (active) mediumTf else Typeface.DEFAULT
    }

    private fun showThemeToast(msg: String) {
        themeToast?.cancel()
        themeToast = Toast.makeText(this, msg, Toast.LENGTH_SHORT).also { it.show() }
    }

    private fun setHostDark(dark: Boolean) {
        settingsPrefs.edit().putInt("theme_mode", if (dark) 1 else 2).apply()
        if (hostDark != dark) {
            hostDark = dark
            applyHostTheme()
        }
        showThemeToast(if (dark) "已切为手动「墨」色，长按恢复自动" else "已切为手动「宣」色，长按恢复自动")
    }

    private fun currentThemeModeDark(): Boolean {
        val mode = settingsPrefs.getInt("theme_mode", 0)
        val systemDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        return when (mode) {
            1 -> true
            2 -> false
            else -> systemDark
        }
    }

    private fun syncThemeWithSystem() {
        val target = currentThemeModeDark()
        if (target != hostDark) {
            hostDark = target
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
        etTestInput.setHostPalette(palette)
        customTrialInput.setHostPalette(palette)

        hostRoot.setBackgroundColor(palette.page)
        customizeRoot.setBackgroundColor(palette.page)
        appTopBar.setBackgroundColor(palette.barBg)
        mainScrollRoot.background = PaperGridBackgroundDrawable(palette, resources.displayMetrics.density)
        tuneScroll.background = PaperGridBackgroundDrawable(palette, resources.displayMetrics.density)

        for (card in listOf(statusCard, keyboardCard, domainCard, phraseCard, tuneEntryCard)) {
            card.background = hostRounded(palette.pageTop, dpF(6f), palette.line, maxOf(1, dp(1)))
        }
        val unionDrawable = NotchedUnionCardDrawable(
            fillColor = palette.pageTop,
            strokeColor = palette.line,
            radiusPx = dpF(10f),
            strokePx = maxOf(1, dp(1)).toFloat(),
            notchDepthPx = dpF(7.5f),
            notchHalfHeightPx = dpF(12f),
        )
        unionDrawable.notchY = tunePreviewCard.bottom.toFloat()
        tuneUnionCard.background = unionDrawable
        tunePreviewCard.addOnLayoutChangeListener { v, _, _, _, b, _, _, _, _ ->
            (tuneUnionCard.background as? NotchedUnionCardDrawable)?.notchY =
                if (v.visibility == View.VISIBLE) b.toFloat() else -1f
        }
        for (inner in listOf(tunePreviewCard, tuneSymbolCard, tunePoolCard, tuneStepCard)) {
            inner.background = null
        }
        tuneUnionDivider.visibility = View.GONE
        tunePoolDivider.setBackgroundColor(palette.lineSoft)
        tvTuneEntryArrow.setTextColor(palette.faint)

        tvTuneEntryTitle.setTextColor(palette.ink)
        tvTunePageTitle.setTextColor(palette.ink)
        tvTuneSymTitle.setTextColor(palette.ink)
        tvTunePoolTitle.setTextColor(palette.ink)
        tvTuneEntryPreview.setTextColor(palette.muted)
        tvTuneSymCount.setTextColor(palette.muted)
        btnTuneReset.setTextColor(palette.redText)
        btnTuneReset.background = hostRounded(ColorUtils.setAlphaComponent(palette.red, 14), dpF(4f))
        btnTuneBack.imageTintList = ColorStateList.valueOf(palette.ink)
        btnClearCustomTrial.background = hostRounded(ColorUtils.setAlphaComponent(palette.red, 20), dpF(4f))
        btnClearCustomTrial.setTextColor(palette.redText)
        btnClearCustomTrial.typeface = mediumTf

        tvWordmark.setTextColor(palette.ink)
        tvStatusTitle.setTextColor(palette.ink)
        tvKbTitle.setTextColor(palette.ink)
        tvDomainTitle.setTextColor(palette.ink)
        tvDomainSummary.setTextColor(palette.muted)
        tvPhraseTitle.setTextColor(palette.ink)
        tvShortcutCount.setTextColor(palette.muted)
        tvPhraseArrow.setTextColor(palette.faint)
        tvSampleCode.setTextColor(palette.redText)
        tvSampleArrow.setTextColor(palette.faint)
        tvSampleText.setTextColor(palette.ink2)
        tvAppVersion.setTextColor(palette.muted)

        statusDot.background = ovalDot(palette.faint)
        btnClearTrial.background = hostRounded(ColorUtils.setAlphaComponent(palette.red, 20), dpF(4f))
        btnClearTrial.setTextColor(palette.redText)
        btnFillSample.background = hostRounded(ColorUtils.setAlphaComponent(palette.red, 14), dpF(4f))
        btnFillSample.setTextColor(palette.redText)
        shortcutEmptyView.background = hostRounded(palette.well, dpF(5f), palette.dash, maxOf(1, dp(1)))

        btnAddShortcut.setTextColor(palette.onRed)
        btnAddShortcut.background = hostPrimaryButtonBg(palette.red, palette.redPressed, dpF(4f))

        updateFieldBackground(etShortcutCode)
        updateFieldBackground(etShortcutText)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            etShortcutCode.textCursorDrawable?.mutate()?.setTint(palette.red)
            etShortcutText.textCursorDrawable?.mutate()?.setTint(palette.red)
        }

        brandIcon.background = hostRounded(Color.TRANSPARENT, dpF(7f), palette.iconRing, dp(1))
        themeSegment.background = hostRounded(palette.segBg, dpF(5f), palette.segBorder, maxOf(1, dp(1)))
        updateThemeSegmentButtons()
        syncSettingsWidgets()
        syncTuneWidgets()
        renderSymbolGrids()
        syncStepperValues()
        applySystemBars()
        updateTrialAux()
        updateCustomTrialAux()
    }

    private fun updateFieldBackground(edit: EditText) {
        if (!::palette.isInitialized) return
        edit.background = hostRounded(
            palette.well,
            dpF(4f),
            if (edit.hasFocus()) palette.red else palette.line,
            maxOf(2, dp(1)),
        )
    }

    private fun updateThemeSegmentButtons() {
        val radius = dpF(3.5f)
        if (hostDark) {
            themeBtnMo.background = hostRounded(palette.red, radius)
            themeBtnMo.setTextColor(palette.onRed)
            themeBtnMo.typeface = mediumTf
            themeBtnXuan.background = null
            themeBtnXuan.setTextColor(palette.ink2)
            themeBtnXuan.typeface = Typeface.DEFAULT
        } else {
            themeBtnMo.background = null
            themeBtnMo.setTextColor(palette.ink2)
            themeBtnMo.typeface = Typeface.DEFAULT
            themeBtnXuan.background = hostRounded(palette.red, radius)
            themeBtnXuan.setTextColor(palette.onRed)
            themeBtnXuan.typeface = mediumTf
        }
    }

    private fun updateTrialAux() {
        if (!::btnClearTrial.isInitialized) return
        val len = etTestInput.text?.length ?: 0
        btnClearTrial.visibility = if (len > 0) View.VISIBLE else View.INVISIBLE
    }

    private fun applySystemBars() {
        @Suppress("DEPRECATION")
        window.statusBarColor = palette.barBg
        @Suppress("DEPRECATION")
        window.navigationBarColor = palette.page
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
        val enabled = isImeEnabled()
        val active = isImeActive()
        statusDot.background = ovalDot(if (active) palette.red else palette.faint)

        if (active) {
            tvStatusTitle.text = "Aozaink 正在使用"
            btnSetupPrimary.text = "切换键盘"
            btnSetupPrimary.setTextColor(palette.redText)
            btnSetupPrimary.background = hostRounded(palette.segBg, dpF(4f), palette.segBorder, maxOf(1, dp(1)))
        } else if (!enabled) {
            tvStatusTitle.text = "尚未启用输入法"
            btnSetupPrimary.text = "去开启"
            btnSetupPrimary.setTextColor(palette.onRed)
            btnSetupPrimary.background = hostPrimaryButtonBg(palette.red, palette.redPressed, dpF(4f))
        } else {
            tvStatusTitle.text = "未切换为当前键盘"
            btnSetupPrimary.text = "切换键盘"
            btnSetupPrimary.setTextColor(palette.onRed)
            btnSetupPrimary.background = hostPrimaryButtonBg(palette.red, palette.redPressed, dpF(4f))
        }
    }

    private fun renderShortcuts() {
        val items = shortcutStore.getItems()
        tvShortcutCount.text = if (items.isEmpty()) "" else "${items.size}"
        shortcutEmptyView.visibility = if (items.isEmpty()) View.VISIBLE else View.GONE
        shortcutListContainer.visibility = if (items.isEmpty()) View.GONE else View.VISIBLE
        shortcutListContainer.removeAllViews()

        items.forEachIndexed { index, item ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                minimumHeight = dp(44)
                setPadding(dp(10), dp(4), dp(4), dp(4))
                background = hostRounded(palette.well, dpF(4f), palette.lineSoft, maxOf(1, dp(1)))
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { if (index > 0) topMargin = dp(6) }
            }

            val codeTv = TextView(this).apply {
                text = item.code
                typeface = Typeface.MONOSPACE
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                setTextColor(palette.redText)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }
            val phraseTv = TextView(this).apply {
                text = item.text
                typeface = Typeface.SANS_SERIF
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setTextColor(palette.ink)
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
            }

            row.addView(codeTv, LinearLayout.LayoutParams(dp(72), ViewGroup.LayoutParams.WRAP_CONTENT))
            row.addView(phraseTv, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(6)
            })

            val delBtn = ImageButton(this).apply {
                setImageResource(R.drawable.ic_close)
                imageTintList = ColorStateList.valueOf(palette.faint)
                scaleType = ImageView.ScaleType.CENTER_INSIDE
                background = null
                contentDescription = "删除"
                setPadding(dp(6), dp(6), dp(6), dp(6))
            }
            delBtn.setOnClickListener {
                shortcutStore.deleteAt(index)
                renderShortcuts()
            }
            row.addView(delBtn, LinearLayout.LayoutParams(dp(32), dp(32)).apply { marginStart = dp(4) })

            shortcutListContainer.addView(row)
        }
    }

    private fun isSettingKey(key: String?): Boolean {
        if (key == null) return false
        return key == "preferred_zh_panel" || key == "kb_height_level" || key == "font_size_level" ||
            key == "haptic_level" || key == "enabled_domain_packs" || toggleSpecs.any { it.key == key }
    }

    override fun onResume() {
        super.onResume()
        syncThemeWithSystem()
        syncSettingsWidgets()
        refreshImeStatus()
        renderShortcuts()
        updateTrialAux()
        syncTuneFromPrefs()
        if (customizeOpen) renderSymbolGrids()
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
            refreshImeStatus()
        }
    }

    override fun onDestroy() {
        themeToast?.cancel()
        settingsPrefs.unregisterOnSharedPreferenceChangeListener(prefListener)
        runCatching { contentResolver.unregisterContentObserver(imeSettingsObserver) }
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

    private fun openCustomizePage() {
        customizeOpen = true
        selectedSymbolIndex = -1
        mainScrollRoot.visibility = View.GONE
        appTopBar.visibility = View.GONE
        customizeRoot.visibility = View.VISIBLE
        tuneScroll.scrollTo(0, 0)
        buildStepperRows(tunePanelIsNum)
        setTuneMode(false)
        syncTuneFromPrefs()
        renderSymbolGrids()
    }

    private fun closeCustomizePage() {
        customizeOpen = false
        selectedSymbolIndex = -1
        customTrialInput.finishEditing()
        etTestInput.finishEditing()
        customizeRoot.visibility = View.GONE
        mainScrollRoot.visibility = View.VISIBLE
        appTopBar.visibility = View.VISIBLE
        syncTuneFromPrefs()
    }

    private fun setTuneMode(trial: Boolean) {
        tuneModeTrial = trial
        if (trial) {
            tuneUnionCard.visibility = View.GONE
            tuneTrialContainer.visibility = View.VISIBLE
            updateCustomTrialAux()
            customTrialInput.post {
                if (customizeOpen && tuneModeTrial) {
                    customTrialInput.requestFocus()
                    val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                    imm.showSoftInput(customTrialInput, InputMethodManager.SHOW_IMPLICIT)
                }
            }
        } else {
            customTrialInput.finishEditing()
            tuneUnionCard.visibility = View.VISIBLE
            tuneTrialContainer.visibility = View.GONE
            syncTunePanelVisibility()
        }
        syncTuneWidgets()
    }

    private fun setTunePanel(isNum: Boolean) {
        tunePanelIsNum = isNum
        selectedSymbolIndex = -1
        buildStepperRows(isNum)
        syncTunePanelVisibility()
        syncTuneWidgets()
        syncTuneFromPrefs()
        renderSymbolGrids()
    }

    private fun setTuneKind(keys: Boolean) {
        tuneKindIsKeys = keys
        selectedSymbolIndex = -1
        syncTunePanelVisibility()
        syncTuneWidgets()
        if (!keys) renderSymbolGrids()
    }

    private fun syncTunePanelVisibility() {
        tunePreview.previewPanel = if (tunePanelIsNum) {
            KeyboardTunePreviewView.PreviewPanel.NUM_SIDEBAR
        } else {
            KeyboardTunePreviewView.PreviewPanel.T9_KEYS
        }
        val showSymbols = !tuneKindIsKeys
        tuneSymbolCard.visibility = if (showSymbols) View.VISIBLE else View.GONE
        tunePoolCard.visibility = if (showSymbols) View.VISIBLE else View.GONE
        tunePoolDivider.visibility = if (showSymbols) View.VISIBLE else View.GONE
        tuneStepCard.visibility = if (tuneKindIsKeys) View.VISIBLE else View.GONE
        tunePreview.editModeKeys = tuneKindIsKeys
    }

    private fun syncTuneWidgets() {
        if (!::palette.isInitialized || !::segTuneModeTrial.isInitialized) return
        if (tuneModeTrial) {
            segTuneModeTrial.background = hostRounded(palette.red, dpF(4f))
            segTuneModeTrial.setTextColor(palette.onRed)
        } else {
            segTuneModeTrial.background = hostRounded(palette.well, dpF(4f), palette.line, maxOf(1, dp(1)))
            segTuneModeTrial.setTextColor(palette.ink)
        }
        segTuneModeTrial.typeface = mediumTf
        styleSegButton(segTunePanelNum, tunePanelIsNum)
        styleSegButton(segTunePanelT9, !tunePanelIsNum)
        segTunePanelGroup.background = hostRounded(palette.segBg, dpF(5f), palette.segBorder, maxOf(1, dp(1)))
        styleNeutralTab(segTuneKindKeys, tuneKindIsKeys)
        styleNeutralTab(segTuneKindSymbols, !tuneKindIsKeys)
        segTuneKindGroup.background = null
        tunePreview.hostDark = hostDark
        tunePreview.panelHeightDp = PanelController.keyboardPanelUnits360(
            resources,
            settingsPrefs.getInt("kb_height_level", 1).coerceIn(0, 2),
        )
    }

    private fun syncTuneFromPrefs() {
        if (!::tunePreview.isInitialized) return
        val numList = KeyCustom.getSidebarSymbols(settingsPrefs)
        tvTuneEntryPreview.text = numList.take(4).joinToString(" ")
        tunePreview.sidebarSymbols = if (tunePanelIsNum) numList else KeyCustom.getT9SidebarSymbols(settingsPrefs)
        tunePreview.setGridValuesFromPrefs(settingsPrefs)
        syncStepperValues()
    }

    private fun updateCustomTrialAux() {
        if (!::btnClearCustomTrial.isInitialized) return
        btnClearCustomTrial.visibility = if ((customTrialInput.text?.length ?: 0) > 0) View.VISIBLE else View.INVISIBLE
    }

    private fun currentTuneSymbols(): MutableList<String> =
        if (tunePanelIsNum) KeyCustom.getSidebarSymbols(settingsPrefs) else KeyCustom.getT9SidebarSymbols(settingsPrefs)

    private fun saveCurrentTuneSymbols(list: List<String>) {
        if (tunePanelIsNum) KeyCustom.saveSidebarSymbols(settingsPrefs, list) else KeyCustom.saveT9SidebarSymbols(settingsPrefs, list)
    }

    private fun renderSymbolGrids() {
        if (!::tuneSymbolGrid.isInitialized || !::palette.isInitialized) return
        val symbols = currentTuneSymbols()
        val minCount = if (tunePanelIsNum) KeyCustom.MIN_SIDEBAR_SYMBOLS else KeyCustom.MIN_T9_SYMBOLS
        val maxCount = if (tunePanelIsNum) KeyCustom.MAX_SIDEBAR_SYMBOLS else KeyCustom.MAX_T9_SYMBOLS
        tvTuneSymCount.text = "${symbols.size}"

        tuneSymbolGrid.removeAllViews()
        symbols.chunked(6).forEachIndexed { rowIdx, rowItems ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    if (rowIdx > 0) topMargin = dp(6)
                }
            }
            rowItems.forEachIndexed { colIdx, sym ->
                val index = rowIdx * 6 + colIdx
                val selected = index == selectedSymbolIndex
                val cell = FrameLayout(this)
                val tv = TextView(this).apply {
                    text = sym
                    gravity = Gravity.CENTER
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                    setTextColor(if (selected) palette.redText else palette.ink)
                    maxLines = 1
                }
                cell.addView(tv, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
                if (selected) {
                    val del = TextView(this).apply {
                        text = "×"
                        gravity = Gravity.CENTER
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                        setTextColor(palette.redText)
                        setPadding(0, 0, dp(2), dp(2))
                    }
                    cell.addView(del, FrameLayout.LayoutParams(dp(20), dp(20), Gravity.END or Gravity.TOP))
                    del.setOnClickListener {
                        if (symbols.size <= minCount) {
                            showThemeToast("至少留 $minCount 个符号")
                            return@setOnClickListener
                        }
                        val next = symbols.toMutableList().apply { removeAt(index) }
                        selectedSymbolIndex = -1
                        saveCurrentTuneSymbols(next)
                        syncTuneFromPrefs()
                    }
                }
                cell.background = hostRounded(
                    if (selected) ColorUtils.setAlphaComponent(palette.red, 22) else palette.well,
                    dpF(4f),
                    if (selected) palette.red else if (selectedSymbolIndex >= 0) palette.redCorner else palette.lineSoft,
                    maxOf(1, dp(1)),
                )
                cell.setOnClickListener {
                    val curSel = selectedSymbolIndex
                    when {
                        curSel == -1 -> selectedSymbolIndex = index
                        curSel == index -> selectedSymbolIndex = -1
                        else -> {
                            val next = symbols.toMutableList()
                            val moved = next.removeAt(curSel)
                            next.add(index.coerceIn(0, next.size), moved)
                            selectedSymbolIndex = -1
                            saveCurrentTuneSymbols(next)
                            syncTuneFromPrefs()
                            renderSymbolGrids()
                            return@setOnClickListener
                        }
                    }
                    renderSymbolGrids()
                }
                row.addView(cell, LinearLayout.LayoutParams(0, dp(38), 1f).apply {
                    marginStart = dp(3)
                    marginEnd = dp(3)
                })
            }
            for (pad in rowItems.size until 6) {
                row.addView(View(this), LinearLayout.LayoutParams(0, dp(38), 1f).apply {
                    marginStart = dp(3)
                    marginEnd = dp(3)
                })
            }
            tuneSymbolGrid.addView(row)
        }

        val fullPool = if (tunePanelIsNum) SymbolCatalog.poolSymbols() else SymbolCatalog.t9PoolSymbols()
        val pool = fullPool.filter { it !in symbols }
        tunePoolGrid.removeAllViews()
        pool.chunked(6).forEachIndexed { rowIdx, rowItems ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    if (rowIdx > 0) topMargin = dp(6)
                }
            }
            rowItems.forEach { sym ->
                val cell = TextView(this).apply {
                    text = sym
                    gravity = Gravity.CENTER
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                    setTextColor(palette.ink2)
                    maxLines = 1
                    background = hostRounded(palette.segBg, dpF(4f), palette.lineSoft, maxOf(1, dp(1)))
                }
                cell.setOnClickListener {
                    val cur = currentTuneSymbols()
                    if (cur.size >= maxCount) {
                        showThemeToast("最多放 $maxCount 个")
                        return@setOnClickListener
                    }
                    if (!cur.contains(sym)) {
                        saveCurrentTuneSymbols(cur + sym)
                        bounceChip(cell)
                        syncTuneFromPrefs()
                        renderSymbolGrids()
                    }
                }
                row.addView(cell, LinearLayout.LayoutParams(0, dp(34), 1f).apply {
                    marginStart = dp(3)
                    marginEnd = dp(3)
                })
            }
            for (pad in rowItems.size until 6) {
                row.addView(View(this), LinearLayout.LayoutParams(0, dp(34), 1f).apply {
                    marginStart = dp(3)
                    marginEnd = dp(3)
                })
            }
            tunePoolGrid.addView(row)
        }
    }

    private fun buildStepperRows(isNum: Boolean) {
        tuneStepContainer.removeAllViews()
        stepperValueViews.clear()
        val params = KeyCustom.gridParamsForPanel(isNum)
        params.forEachIndexed { idx, p ->
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(40)).apply {
                    if (idx > 0) topMargin = dp(3)
                }
            }
            val labelTv = TextView(this).apply {
                text = p.label
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setTextColor(palette.ink)
            }
            row.addView(labelTv, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            val minus = TextView(this).apply {
                text = "-"
                gravity = Gravity.CENTER
                includeFontPadding = false
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
                typeface = mediumTf
                setTextColor(palette.ink)
                background = hostRounded(palette.well, dpF(4f), palette.lineSoft, maxOf(1, dp(1)))
            }
            val valueTv = TextView(this).apply {
                gravity = Gravity.CENTER
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                typeface = Typeface.MONOSPACE
                setTextColor(palette.redText)
            }
            val plus = TextView(this).apply {
                text = "+"
                gravity = Gravity.CENTER
                includeFontPadding = false
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
                typeface = mediumTf
                setTextColor(palette.ink)
                background = hostRounded(palette.well, dpF(4f), palette.lineSoft, maxOf(1, dp(1)))
            }
            minus.setOnClickListener {
                bounceChip(minus)
                KeyCustom.setGridValue(settingsPrefs, p.key, KeyCustom.getGridInt(settingsPrefs, p.key) - 1)
                tunePreview.setGridValuesFromPrefs(settingsPrefs)
                syncStepperValues()
            }
            plus.setOnClickListener {
                bounceChip(plus)
                KeyCustom.setGridValue(settingsPrefs, p.key, KeyCustom.getGridInt(settingsPrefs, p.key) + 1)
                tunePreview.setGridValuesFromPrefs(settingsPrefs)
                syncStepperValues()
            }
            row.addView(minus, LinearLayout.LayoutParams(dp(38), dp(32)))
            row.addView(valueTv, LinearLayout.LayoutParams(dp(68), ViewGroup.LayoutParams.WRAP_CONTENT))
            row.addView(plus, LinearLayout.LayoutParams(dp(38), dp(32)))
            stepperValueViews[p.key] = valueTv
            tuneStepContainer.addView(row)
        }
        syncStepperValues()
    }

    private fun syncStepperValues() {
        if (!::settingsPrefs.isInitialized || stepperValueViews.isEmpty()) return
        for ((key, tv) in stepperValueViews) {
            tv.text = KeyCustom.stepperValueText(settingsPrefs, key)
        }
    }

    override fun dispatchTouchEvent(ev: android.view.MotionEvent): Boolean {
        if (ev.actionMasked == android.view.MotionEvent.ACTION_DOWN) {
            val rawX = ev.rawX
            val rawY = ev.rawY
            for (trial in listOf(etTestInput, customTrialInput)) {
                if (trial.visibility == View.VISIBLE && trial.isShown && trial.hasFocus() && !pointInView(trial, rawX, rawY)) {
                    val onOtherInput = (etShortcutCode.isShown && pointInView(etShortcutCode, rawX, rawY)) ||
                        (etShortcutText.isShown && pointInView(etShortcutText, rawX, rawY)) ||
                        (btnClearTrial.isShown && btnClearTrial.visibility == View.VISIBLE && pointInView(btnClearTrial, rawX, rawY)) ||
                        (btnClearCustomTrial.isShown && btnClearCustomTrial.visibility == View.VISIBLE && pointInView(btnClearCustomTrial, rawX, rawY))
                    if (!onOtherInput) trial.finishEditing()
                }
            }
        }
        return super.dispatchTouchEvent(ev)
    }

    private fun pointInView(v: View, rawX: Float, rawY: Float): Boolean {
        val loc = IntArray(2)
        v.getLocationOnScreen(loc)
        return rawX >= loc[0] && rawX <= loc[0] + v.width && rawY >= loc[1] && rawY <= loc[1] + v.height
    }

    private fun dp(value: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value.toFloat(), resources.displayMetrics).toInt().coerceAtLeast(if (value > 0) 1 else 0)

    private fun dpF(value: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value, resources.displayMetrics)

    companion object {
        const val EXTRA_REQUEST_AUDIO_PERM = "com.rustime.REQUEST_AUDIO_PERM"
        private const val REQ_RECORD_AUDIO = 1001
        private const val PREFS_NAME = "rust_ime_settings"
        private const val SAMPLE_CODE = "yx"
        private const val SAMPLE_TEXT = "今晚老地方见，到了说一声"
    }
}
