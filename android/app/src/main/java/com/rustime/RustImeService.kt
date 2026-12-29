package com.rustime

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.text.InputType
import android.util.Size
import android.util.TypedValue
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InlineSuggestionsRequest
import android.view.inputmethod.InlineSuggestionsResponse
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.Toast
import android.widget.inline.InlinePresentationSpec
import androidx.annotation.RequiresApi
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import java.io.File
import kotlin.math.abs

class RustImeService : InputMethodService() {

    internal lateinit var nativeIme: NativeIme
    internal lateinit var clipboardStore: ClipboardStore
    internal lateinit var symbolCatalog: SymbolCatalog
    internal lateinit var emojiCatalog: EmojiCatalog
    private lateinit var shortcutStore: ShortcutStore

    internal val panelController = PanelController(this)
    internal val handwritingController = HandwritingController(this)
    internal val touchGestureRouter = TouchGestureRouter(this)
    internal val candidateRenderer = CandidateRenderer(this)
    internal val voiceController = VoiceController(this)

    private var rootView: View? = null
    private lateinit var keyboardRoot: FrameLayout
    private lateinit var keyboardContent: LinearLayout
    private lateinit var keyboardBottomBar: View
    private lateinit var flickOverlay: FrameLayout

    private var lastShortcutsMtime = -1L
    internal var themeMode = 0 // 0=auto, 1=dark, 2=light
    private var appliedNightMode = true
    private var themedCtx: Context? = null
    internal var lastCommittedWasSmartAsciiPunct = false
    internal var suppressSmartPunctOnce = false

    internal var t9FlickMode = T9FlickMode.PINYIN_LETTER
    internal var hwTimeoutMs = 650L
    internal var kbHeightLevel = 1
    internal var fontSizeLevel = 1 // 0=小, 1=中(默认), 2=大
    internal var hapticLevel = 0
    internal var fuzzyPinyinEnabled = false
    internal var emojiCandidatesEnabled = true
    internal var voiceInputEnabled = true
    internal var asrModelTier = ASR_MODEL_SMALL_SPD
    internal var smartMemoryEnabled = false
    internal var t9SurfaceHwEnabled = true
    internal var enAutoCapEnabled = true
    internal var enSpellCorrectEnabled = true
    internal var enDoubleSpacePeriodEnabled = true
    internal var enAutoShifted = false
    internal var lastEnSpaceTapMs = 0L
    internal var enabledDomainPacks: MutableSet<String> = mutableSetOf()
    internal var hasInlineSuggestions = false

    internal var dynamicHitboxEnabled = true
    internal var enSwypeEnabled = true
    internal var zhSwypeEnabled = true
    @Volatile
    internal var swypeModelReady = false
    @Volatile
    internal var t9SpatialModelReady = false
    internal var lastSwypeCommittedWord = ""
    internal var lastSwypeInsertedLeadingSpace = false
    internal var zhSwypeCandidates: List<String> = emptyList()
    internal var lastZhSwypeCommittedWord = ""
    internal val enWordPrefix = StringBuilder()
    internal var enCandidates: List<String> = emptyList()

    internal val repeatHandler = Handler(Looper.getMainLooper())

    override fun onCreate() {
        super.onCreate()
        nativeIme = NativeIme(applicationContext)
        loadUserMemory()
        loadSettings()
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE).registerOnSharedPreferenceChangeListener(themePrefsListener)
        panelController.baseInputPanel = panelController.preferredChinesePanel
        panelController.activePanel = panelController.preferredChinesePanel
        panelController.lastNonHwBasePanel = panelController.preferredChinesePanel
        nativeIme.setFuzzyPinyin(fuzzyPinyinEnabled)
        nativeIme.setEmojiCandidates(emojiCandidatesEnabled)
        nativeIme.setSmartMemory(smartMemoryEnabled)
        loadBinaryDictAsync()
        if (t9SurfaceHwEnabled) {
            handwritingController.ensureHandwritingModelLoaded(showHint = false)
        }
        symbolCatalog = SymbolCatalog(this)
        emojiCatalog = EmojiCatalog(this)
        shortcutStore = ShortcutStore(this)
        syncShortcutsIfChanged()
        clipboardStore = ClipboardStore(this)
        clipboardStore.startListening {
            if (panelController.activePanel == ActivePanel.CLIPBOARD) {
                candidateRenderer.renderClipboardItems()
            } else if (rootView != null) {
                clipboardStore.onInputSessionStart(currentInputEditorInfo?.packageName)
                panelController.syncUi()
            }
        }
    }

    private fun loadBinaryDictAsync() {
        handwritingController.executeSerial {
            val ok = try {
                val enc = readEncryptedAsset(assets, "m3.bin")
                val encOk = if (enc != null) nativeIme.loadBinaryDictEnc(enc) else false
                if (encOk) {
                    true
                } else {
                    val bytes = assets.open("dict/ime_dict.bin").use { it.readBytes() }
                    nativeIme.loadBinaryDict(bytes)
                }
            } catch (_: Exception) {
                false
            }
            val swypeOk = try {
                val encSwype = readEncryptedAsset(assets, "m0.bin")
                if (encSwype != null) {
                    nativeIme.initSwypeEnc(encSwype)
                } else {
                    val cfg = assets.open("swype/config.bin").use { it.readBytes() }
                    val weights = assets.open("swype/model.safetensors").use { it.readBytes() }
                    val lex = assets.open("swype/lexicon.tsv").bufferedReader(Charsets.UTF_8).use {
                        it.readText()
                    }
                    nativeIme.initSwype(cfg, weights, lex)
                }
            } catch (_: Exception) {
                false
            }
            swypeModelReady = swypeOk
            t9SpatialModelReady = try {
                val encT9 = readEncryptedAsset(assets, "m4.bin")
                if (encT9 != null) {
                    nativeIme.initT9SpatialEnc(encT9)
                } else {
                    val t9w = assets.open("t9_spatial/t9_spatial_v3_fp16.safetensors").use { it.readBytes() }
                    nativeIme.initT9Spatial(t9w)
                }
            } catch (_: Exception) {
                false
            }
            for (packId in enabledDomainPacks.toList()) {
                loadDomainPackIntoNative(packId)
            }
            if (ok) {
                repeatHandler.post {
                    if (rootView != null) {
                        panelController.syncUi()
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE).unregisterOnSharedPreferenceChangeListener(themePrefsListener)
        repeatHandler.removeCallbacksAndMessages(null)
        clipboardStore.stopListening()
        saveUserMemory()
        handwritingController.shutdown()
        voiceController.shutdown()
        nativeIme.unloadHandwriting()
        nativeIme.destroy()
        super.onDestroy()
    }

    override fun onEvaluateInputViewShown(): Boolean {
        super.onEvaluateInputViewShown()
        return true
    }

    override fun onEvaluateFullscreenMode(): Boolean {
        // Never use legacy Android fullscreen extract mode in landscape;
        // it conflicts with modern ROMs/apps and causes immediate dismissal.
        return false
    }

    @SuppressLint("InflateParams")
    override fun onCreateInputView(): View {
        val isNight = resolveIsNight(resources.configuration)
        appliedNightMode = isNight
        val cfg = Configuration(resources.configuration).apply {
            uiMode = (uiMode and Configuration.UI_MODE_NIGHT_MASK.inv()) or
                if (isNight) Configuration.UI_MODE_NIGHT_YES else Configuration.UI_MODE_NIGHT_NO
        }
        val ctx = createConfigurationContext(cfg)
        themedCtx = ctx
        val view = LayoutInflater.from(ctx).inflate(R.layout.keyboard_view, null)
        rootView = view
        keyboardRoot = view.findViewById(R.id.keyboardRoot)
        keyboardContent = view.findViewById(R.id.keyboardContent)
        keyboardBottomBar = view.findViewById(R.id.keyboardBottomBar)
        view.findViewById<View>(R.id.btnBottomKbSwitch)?.setOnClickListener {
            view.findViewById<View>(R.id.btnBarKeyboard)?.performClick()
        }
        view.findViewById<View>(R.id.btnBottomHide)?.setOnClickListener {
            view.findViewById<View>(R.id.btnBarHide)?.performClick()
        }
        flickOverlay = view.findViewById(R.id.flickOverlay)

        ViewCompat.setOnApplyWindowInsetsListener(keyboardRoot) { _, insets ->
            applyBottomInset(insets)
            insets
        }
        applyImeWindowColors()

        touchGestureRouter.bindOverlays(keyboardRoot, flickOverlay)
        voiceController.bindOverlay(flickOverlay)
        candidateRenderer.bindViews(view)
        panelController.bindAllPanels(view)

        panelController.applyKeyboardHeight()
        panelController.applyFontScale()
        panelController.applyOneHandLayout()
        panelController.updateEnterActionIcons(currentInputEditorInfo)
        panelController.syncUi()
        ViewCompat.requestApplyInsets(keyboardRoot)
        return view
    }

    override fun onWindowShown() {
        super.onWindowShown()
        applyImeWindowColors()
        if (::keyboardRoot.isInitialized) {
            panelController.applyKeyboardHeight()
            panelController.applyOneHandLayout()
            ViewCompat.requestApplyInsets(keyboardRoot)
        }
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        refreshSettingsFromPrefs()
        updateFullscreenMode()
        handwritingController.cancelIdleUnload()
        voiceController.cancelIdleUnload()
        dynamicHitboxEnabled = !isSensitiveField(info)
        clearEnSwypeState()
        clearZhSwypeState()
        enWordPrefix.clear()
        enCandidates = emptyList()
        lastCommittedWasSmartAsciiPunct = false
        suppressSmartPunctOnce = false
        syncShortcutsIfChanged()
        clearInlineSuggestions()
        clipboardStore.syncLatestClip()
        clipboardStore.onInputSessionStart(info?.packageName)
        if (rootView != null && resolveIsNight(resources.configuration) != appliedNightMode) {
            setInputView(onCreateInputView())
        }
        if (rootView != null) {
            touchGestureRouter.hideFlickOverlay()
            handwritingController.resetHandwritingSession(clearComposing = false)
            nativeIme.clear()
            nativeIme.clearAssociations()
            syncSmartMemorySession(info)
            panelController.onStartInputResetPanel(info)
            panelController.applyKeyboardHeight()
            panelController.applyOneHandLayout()
            ViewCompat.requestApplyInsets(keyboardRoot)
            applyBottomInset(ViewCompat.getRootWindowInsets(window?.window?.decorView ?: keyboardRoot))
            panelController.updateEnterActionIcons(info)
            panelController.syncUi()
        }
    }

    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        super.onUpdateSelection(
            oldSelStart,
            oldSelEnd,
            newSelStart,
            newSelEnd,
            candidatesStart,
            candidatesEnd,
        )
        if (oldSelStart != newSelStart || oldSelEnd != newSelEnd) {
            handwritingController.notifyExternalSelectionChanged()
        }
        if (panelController.activePanel == ActivePanel.EN_QWERTY && abs(newSelStart - oldSelStart) > 1) {
            clearEnSwypeState()
            syncEnglishPrefixFromCursor()
        } else if (smartMemoryEnabled &&
            dynamicHitboxEnabled &&
            abs(newSelStart - oldSelStart) > 1 &&
            ::nativeIme.isInitialized &&
            !nativeIme.hasComposingDigits()
        ) {
            currentInputConnection?.getTextBeforeCursor(24, 0)?.toString()?.let {
                nativeIme.setCursorContext(it)
            }
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        updateFullscreenMode()
        if (rootView != null) {
            if (resolveIsNight(newConfig) != appliedNightMode) {
                setInputView(onCreateInputView())
            } else {
                panelController.applyKeyboardHeight()
                panelController.applyOneHandLayout()
                if (::keyboardRoot.isInitialized) {
                    ViewCompat.requestApplyInsets(keyboardRoot)
                    applyBottomInset(ViewCompat.getRootWindowInsets(window?.window?.decorView ?: keyboardRoot))
                }
            }
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        repeatHandler.removeCallbacksAndMessages(null)
        clearEnSwypeState()
        confirmPendingZhSwype()
        enWordPrefix.clear()
        enCandidates = emptyList()
        clearInlineSuggestions()
        if (rootView != null) {
            voiceController.cancelRecordingSilent()
            touchGestureRouter.hideFlickOverlay()
            handwritingController.resetHandwritingSession(clearComposing = true)
        }
        if (::nativeIme.isInitialized) {
            nativeIme.clear()
            nativeIme.clearAssociations()
            saveUserMemory()
        }
        handwritingController.scheduleIdleUnloadIfNeeded()
        voiceController.scheduleIdleUnload(30_000L)
        super.onFinishInputView(finishingInput)
    }

    @RequiresApi(Build.VERSION_CODES.R)
    override fun onCreateInlineSuggestionsRequest(uiExtras: Bundle): InlineSuggestionsRequest {
        val spec = InlinePresentationSpec.Builder(
            Size(dp(64), dp(34)),
            Size(dp(260), dp(38)),
        )
            .setStyle(Bundle.EMPTY)
            .build()
        return InlineSuggestionsRequest.Builder(listOf(spec))
            .setMaxSuggestionCount(4)
            .build()
    }

    @RequiresApi(Build.VERSION_CODES.R)
    override fun onInlineSuggestionsResponse(response: InlineSuggestionsResponse): Boolean {
        val suggestions = response.inlineSuggestions
        val container = panelController.inlineSuggestionContainer
        if (rootView == null || container == null) {
            return false
        }
        container.removeAllViews()
        hasInlineSuggestions = false
        if (suggestions.isEmpty()) {
            panelController.syncUi()
            return true
        }
        val targetSize = Size(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        )
        for (suggestion in suggestions) {
            suggestion.inflate(this, targetSize, mainExecutor) { contentView ->
                repeatHandler.post {
                    val curContainer = panelController.inlineSuggestionContainer
                    if (contentView != null && curContainer != null) {
                        val lp = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply {
                            marginEnd = dp(6)
                        }
                        contentView.layoutParams = lp
                        curContainer.addView(contentView)
                        hasInlineSuggestions = true
                        panelController.syncUi()
                    }
                }
            }
        }
        return true
    }

    private fun clearInlineSuggestions() {
        hasInlineSuggestions = false
        panelController.inlineSuggestionContainer?.removeAllViews()
    }

    private fun memoryFile(): File = File(filesDir, "user_memory.tsv")

    private fun loadUserMemory() {
        try {
            val file = memoryFile()
            if (file.exists()) {
                nativeIme.importMemory(file.readText(Charsets.UTF_8))
            }
        } catch (_: Exception) {
        }
    }

    private fun saveUserMemory() {
        try {
            val data = nativeIme.exportMemory()
            if (data.isNotEmpty()) {
                memoryFile().writeText(data, Charsets.UTF_8)
            }
        } catch (_: Exception) {
        }
    }

    private fun applyBottomInset(insets: WindowInsetsCompat?) {
        if (!::keyboardContent.isInitialized) return
        val isLandscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        val navAndCutout = insets?.getInsets(
            WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.displayCutout(),
        )
        val navBottom = navAndCutout?.bottom ?: 0
        val gestureBottom = insets?.getInsets(
            WindowInsetsCompat.Type.mandatorySystemGestures(),
        )?.bottom ?: 0
        val sysBottom = maxOf(navBottom, gestureBottom)
        val sysBottomDp = sysBottom / resources.displayMetrics.density
        if (::keyboardBottomBar.isInitialized) {
            val showBottomBar = !isLandscape && sysBottomDp < 34f
            val targetVis = if (showBottomBar) View.VISIBLE else View.GONE
            if (keyboardBottomBar.visibility != targetVis) {
                keyboardBottomBar.visibility = targetVis
                keyboardContent.requestLayout()
            }
        }
        val padBottom = if (isLandscape) {
            maxOf(sysBottom + dp(4), dp(8))
        } else {
            sysBottom
        }
        val padLeft = if (isLandscape) (navAndCutout?.left ?: 0) else 0
        val padRight = if (isLandscape) (navAndCutout?.right ?: 0) else 0
        if (keyboardContent.paddingLeft != padLeft ||
            keyboardContent.paddingRight != padRight ||
            keyboardContent.paddingBottom != padBottom
        ) {
            keyboardContent.setPadding(
                padLeft,
                keyboardContent.paddingTop,
                padRight,
                padBottom,
            )
        }
    }

    private fun resolveIsNight(config: Configuration = resources.configuration): Boolean =
        when (themeMode) {
            1 -> true
            2 -> false
            else -> (config.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        }

    internal fun hasRootView(): Boolean = rootView != null

    internal fun themedContext(): Context = themedCtx ?: this

    internal fun themedColor(resId: Int): Int = ContextCompat.getColor(themedContext(), resId)

    private fun syncShortcutsIfChanged() {
        if (!::shortcutStore.isInitialized || !::nativeIme.isInitialized) return
        val mtime = shortcutStore.lastModified()
        if (mtime != lastShortcutsMtime) {
            lastShortcutsMtime = mtime
            nativeIme.setShortcuts(shortcutStore.loadRawTsv())
        }
    }

    private fun applyImeWindowColors() {
        val win = window?.window ?: return
        win.setBackgroundDrawable(android.graphics.drawable.ColorDrawable(android.graphics.Color.TRANSPARENT))
        @Suppress("DEPRECATION")
        win.navigationBarColor = themedColor(R.color.kb_bg)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            win.isNavigationBarContrastEnforced = false
        }
        WindowInsetsControllerCompat(win, win.decorView).isAppearanceLightNavigationBars = !appliedNightMode
    }

    @Volatile
    private var isSyncingLivePrefs = false

    private val themePrefsListener = android.content.SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
        if (key != null) {
            repeatHandler.post {
                if (!isSyncingLivePrefs) {
                    isSyncingLivePrefs = true
                    try {
                        refreshSettingsFromPrefs()
                        if (rootView != null) {
                            if (key == KeyCustom.KEY_NUM_SIDEBAR_SYMBOLS) {
                                candidateRenderer.populateMathSidebar()
                            } else if (key == KeyCustom.KEY_T9_SIDEBAR_SYMBOLS) {
                                candidateRenderer.refreshT9IdleSidebarIfIdle()
                            }
                            panelController.applyKeyboardHeight()
                            panelController.applyFontScale()
                            if (resolveIsNight(resources.configuration) != appliedNightMode) {
                                setInputView(onCreateInputView())
                            } else {
                                panelController.syncUi()
                            }
                        }
                    } finally {
                        isSyncingLivePrefs = false
                    }
                }
            }
        }
    }

    private fun refreshSettingsFromPrefs() {
        if (!::nativeIme.isInitialized) return
        val oldFuzzy = fuzzyPinyinEnabled
        val oldEmoji = emojiCandidatesEnabled
        val oldSmart = smartMemoryEnabled
        val oldPacks = enabledDomainPacks.toSet()
        val oldPrefPanel = panelController.preferredChinesePanel
        loadSettings()
        if (oldFuzzy != fuzzyPinyinEnabled) nativeIme.setFuzzyPinyin(fuzzyPinyinEnabled)
        if (oldEmoji != emojiCandidatesEnabled) nativeIme.setEmojiCandidates(emojiCandidatesEnabled)
        if (oldSmart != smartMemoryEnabled) nativeIme.setSmartMemory(smartMemoryEnabled)
        if (oldPacks != enabledDomainPacks.toSet()) {
            handwritingController.executeSerial {
                for (id in enabledDomainPacks - oldPacks) loadDomainPackIntoNative(id)
                for (id in oldPacks - enabledDomainPacks) nativeIme.setDomainDict(id, "")
            }
        }
        if (oldPrefPanel != panelController.preferredChinesePanel &&
            panelController.isChinesePinyinPanel(panelController.baseInputPanel)
        ) {
            panelController.switchToPreferredChinese()
        }
    }

    private fun loadSettings() {
        val prefs = getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
        t9FlickMode = when (prefs.getString("t9_flick_mode", "pinyin")) {
            "english" -> T9FlickMode.DIRECT_ENGLISH
            else -> T9FlickMode.PINYIN_LETTER
        }
        hwTimeoutMs = when (prefs.getLong("hw_timeout_ms", 650L)) {
            500L -> 500L
            900L -> 900L
            else -> 650L
        }
        kbHeightLevel = prefs.getInt("kb_height_level", 1).coerceIn(0, 2)
        fontSizeLevel = prefs.getInt("font_size_level", 1).coerceIn(0, 2)
        hapticLevel = prefs.getInt("haptic_level", 0).coerceIn(0, 3)
        fuzzyPinyinEnabled = prefs.getBoolean("fuzzy_pinyin", false)
        emojiCandidatesEnabled = prefs.getBoolean("emoji_candidates_enabled", true)
        voiceInputEnabled = prefs.getBoolean("voice_input_enabled", true)
        val preferredAsrTier = when (prefs.getString("asr_model_tier", ASR_MODEL_SMALL_SPD)) {
            ASR_MODEL_BASE -> ASR_MODEL_BASE
            else -> ASR_MODEL_SMALL_SPD
        }
        asrModelTier = if (isAsrModelBundled(preferredAsrTier)) preferredAsrTier else ASR_MODEL_SMALL_SPD
        if (asrModelTier != preferredAsrTier) {
            prefs.edit().putString("asr_model_tier", asrModelTier).apply()
        }
        smartMemoryEnabled = prefs.getBoolean("smart_memory_enabled", false)
        enSwypeEnabled = prefs.getBoolean("en_swype_enabled", true)
        enAutoCapEnabled = prefs.getBoolean("en_auto_cap_enabled", true)
        enSpellCorrectEnabled = prefs.getBoolean("en_spell_correct_enabled", true)
        enDoubleSpacePeriodEnabled = prefs.getBoolean("en_double_space_period_enabled", true)
        enabledDomainPacks = prefs.getStringSet("enabled_domain_packs", emptySet())
            ?.toMutableSet() ?: mutableSetOf()
        zhSwypeEnabled = prefs.getBoolean("zh_swype_enabled", true)
        t9SurfaceHwEnabled = prefs.getBoolean("t9_surface_hw", true)
        themeMode = prefs.getInt("theme_mode", 0).coerceIn(0, 2)
        panelController.oneHandEnabled = prefs.getBoolean("one_hand_enabled", false)
        panelController.oneHandAlign = prefs.getInt("one_hand_align", 1).coerceIn(0, 2)
        panelController.preferredChinesePanel = if (prefs.getString("preferred_zh_panel", "t9") == "zh26") {
            ActivePanel.QWERTY_CHINESE
        } else {
            ActivePanel.T9_CHINESE
        }
    }

    internal fun saveFlickMode(mode: T9FlickMode) {
        t9FlickMode = mode
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putString(
                "t9_flick_mode",
                if (mode == T9FlickMode.DIRECT_ENGLISH) "english" else "pinyin",
            )
            .apply()
    }

    internal fun saveHwTimeoutMs(ms: Long) {
        hwTimeoutMs = ms
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putLong("hw_timeout_ms", ms)
            .apply()
    }

    internal fun saveKbHeightLevel(level: Int) {
        kbHeightLevel = level.coerceIn(0, 2)
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putInt("kb_height_level", kbHeightLevel)
            .apply()
        panelController.applyKeyboardHeight()
        if (rootView != null) {
            panelController.syncUi()
        }
    }

    internal fun saveHapticLevel(level: Int) {
        hapticLevel = level.coerceIn(0, 3)
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putInt("haptic_level", hapticLevel)
            .apply()
    }

    internal fun savePreferredChinesePanel(panel: ActivePanel) {
        if (panel != ActivePanel.T9_CHINESE && panel != ActivePanel.QWERTY_CHINESE) return
        panelController.preferredChinesePanel = panel
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putString(
                "preferred_zh_panel",
                if (panel == ActivePanel.QWERTY_CHINESE) "zh26" else "t9",
            )
            .apply()
    }

    internal fun saveFuzzyPinyin(enabled: Boolean) {
        fuzzyPinyinEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("fuzzy_pinyin", enabled)
            .apply()
        val state = nativeIme.setFuzzyPinyin(enabled)
        if (rootView != null) {
            applyImeState(state)
        }
    }

    internal fun saveEmojiCandidates(enabled: Boolean) {
        emojiCandidatesEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("emoji_candidates_enabled", enabled)
            .apply()
        val state = nativeIme.setEmojiCandidates(enabled)
        if (rootView != null) {
            applyImeState(state)
        }
    }

    internal fun saveVoiceInput(enabled: Boolean) {
        voiceInputEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("voice_input_enabled", enabled)
            .apply()
        if (!enabled) {
            voiceController.cancelAndUnload()
        }
    }

    internal fun fontScale(): Float = when (fontSizeLevel) {
        0 -> 0.88f
        2 -> 1.16f
        else -> 1.0f
    }

    internal fun saveFontSizeLevel(level: Int) {
        val clamped = level.coerceIn(0, 2)
        fontSizeLevel = clamped
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putInt("font_size_level", clamped)
            .apply()
        if (rootView != null) {
            panelController.applyFontScale()
            panelController.syncUi()
        }
    }

    internal fun saveEnAutoCap(enabled: Boolean) {
        enAutoCapEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("en_auto_cap_enabled", enabled)
            .apply()
        if (!enabled && enAutoShifted && panelController.shiftState == ShiftState.SHIFT_ONCE) {
            enAutoShifted = false
            panelController.shiftState = ShiftState.LOWER
            panelController.updateEnglishKeyLabels()
        } else if (enabled && panelController.activePanel == ActivePanel.EN_QWERTY) {
            updateEnAutoCapIfNeeded()
        }
    }

    internal fun saveEnSpellCorrect(enabled: Boolean) {
        enSpellCorrectEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("en_spell_correct_enabled", enabled)
            .apply()
        refreshEnCandidates()
        if (rootView != null) {
            panelController.syncUi()
        }
    }

    internal fun saveEnDoubleSpacePeriod(enabled: Boolean) {
        enDoubleSpacePeriodEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("en_double_space_period_enabled", enabled)
            .apply()
    }

    internal fun updateEnAutoCapIfNeeded() {
        if (!enAutoCapEnabled ||
            !dynamicHitboxEnabled ||
            panelController.activePanel != ActivePanel.EN_QWERTY ||
            panelController.shiftState == ShiftState.CAPS_LOCK
        ) {
            return
        }
        val before = currentInputConnection?.getTextBeforeCursor(4, 0)?.toString()
        val shouldCap = if (before.isNullOrEmpty()) {
            true
        } else {
            val trimmedEnd = before.trimEnd(' ', '\t')
            before.endsWith('\n') ||
                (trimmedEnd.isNotEmpty() &&
                    trimmedEnd.last() in ".!?" &&
                    (before.length > trimmedEnd.length || before.endsWith('\n')))
        }
        if (shouldCap) {
            if (panelController.shiftState == ShiftState.LOWER) {
                panelController.shiftState = ShiftState.SHIFT_ONCE
                enAutoShifted = true
                panelController.updateEnglishKeyLabels()
            }
        } else if (enAutoShifted && panelController.shiftState == ShiftState.SHIFT_ONCE) {
            panelController.shiftState = ShiftState.LOWER
            enAutoShifted = false
            panelController.updateEnglishKeyLabels()
        }
    }

    internal fun maybeCapitalizeStandaloneI() {
        if (!enAutoCapEnabled || enWordPrefix.toString() != "i") return
        val ic = currentInputConnection ?: return
        val before = ic.getTextBeforeCursor(2, 0)?.toString().orEmpty()
        if (before == "i" || (before.length == 2 && before[1] == 'i' && !before[0].isLetterOrDigit())) {
            ic.deleteSurroundingTextInCodePoints(1, 0)
            ic.commitText("I", 1)
        }
    }

    internal fun toggleDomainPack(packId: String) {
        val enable = if (enabledDomainPacks.contains(packId)) {
            enabledDomainPacks.remove(packId)
            false
        } else {
            enabledDomainPacks.add(packId)
            true
        }
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putStringSet("enabled_domain_packs", enabledDomainPacks.toSet())
            .apply()
        handwritingController.executeSerial {
            val state = if (enable) {
                loadDomainPackIntoNative(packId)
            } else {
                nativeIme.setDomainDict(packId, "")
            }
            if (state != null) {
                repeatHandler.post {
                    if (rootView != null) {
                        applyImeState(state)
                    }
                }
            }
        }
    }

    private fun loadDomainPackIntoNative(packId: String): ImeState? = try {
        val tsv = assets.open("ext_dicts/$packId.tsv").bufferedReader(Charsets.UTF_8).use {
            it.readText()
        }
        nativeIme.setDomainDict(packId, tsv)
    } catch (_: Exception) {
        null
    }

    internal fun isAsrModelBundled(tier: String): Boolean {
        if (tier == ASR_MODEL_SMALL_SPD) {
            val hasEnc = try {
                assets.open("m2.bin").use { true }
            } catch (_: Throwable) {
                false
            }
            if (hasEnc) return true
        }
        val dir = if (tier == ASR_MODEL_BASE) "asr/base" else "asr/small_spd"
        return try {
            assets.open("$dir/model.safetensors").use { true }
        } catch (_: Throwable) {
            false
        }
    }

    internal fun saveAsrModelTier(tier: String) {
        val requested = if (tier == ASR_MODEL_SMALL_SPD) ASR_MODEL_SMALL_SPD else ASR_MODEL_BASE
        val normalized = if (isAsrModelBundled(requested)) requested else ASR_MODEL_SMALL_SPD
        if (asrModelTier == normalized) {
            getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
                .edit()
                .putString("asr_model_tier", normalized)
                .apply()
            return
        }
        asrModelTier = normalized
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putString("asr_model_tier", normalized)
            .apply()
        voiceController.onModelTierChanged()
    }

    companion object {
        internal const val ASR_MODEL_BASE = "base"
        internal const val ASR_MODEL_SMALL_SPD = "small_spd"
    }

    internal fun hasRecordAudioPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    internal fun openHostApp() {
        val intent = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        }
        try {
            requestHideSelf(0)
            startActivity(intent)
        } catch (_: Exception) {
        }
    }

    internal fun openCommonPhraseEditor(key: String) {
        val intent = Intent(this, CommonPhraseEditActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            putExtra(CommonPhraseEditActivity.EXTRA_PHRASE_KEY, key)
            putExtra(CommonPhraseEditActivity.EXTRA_THEME_MODE, themeMode)
        }
        try {
            startActivity(intent)
        } catch (_: Exception) {
        }
    }

    internal fun requestAudioPermissionFromActivity() {
        val intent = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            putExtra(MainActivity.EXTRA_REQUEST_AUDIO_PERM, true)
        }
        try {
            startActivity(intent)
        } catch (_: Exception) {
            Toast.makeText(this, "请在应用权限中开启麦克风权限", Toast.LENGTH_SHORT).show()
        }
    }

    internal fun prepareForVoiceInput() {
        confirmPendingZhSwype()
        clearEnSwypeState()
        enWordPrefix.clear()
        enCandidates = emptyList()
        handwritingController.resetHandwritingSession(clearComposing = false)
        if (::nativeIme.isInitialized && nativeIme.getState().digits.isNotEmpty()) {
            applyImeState(nativeIme.commitTopOrSpace())
        }
    }

    internal fun commitVoiceText(text: String) {
        if (text.isBlank()) return
        lastCommittedWasSmartAsciiPunct = false
        suppressSmartPunctOnce = false
        currentInputConnection?.commitText(text, 1)
        panelController.syncUi()
    }

    internal fun triggerVoiceHaptic(view: View? = null) {
        val vib = getVibrator()
        if (vib == null || !vib.hasVibrator()) {
            val target = view ?: if (::keyboardRoot.isInitialized) keyboardRoot else null
            target?.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            return
        }
        runCatching {
            val effect = if (vib.hasAmplitudeControl()) {
                VibrationEffect.createOneShot(18L, 120)
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK)
            } else {
                VibrationEffect.createOneShot(16L, VibrationEffect.DEFAULT_AMPLITUDE)
            }
            vib.vibrate(effect)
        }
    }

    internal fun saveSmartMemory(enabled: Boolean) {
        smartMemoryEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("smart_memory_enabled", enabled)
            .apply()
        val state = nativeIme.setSmartMemory(enabled)
        if (enabled) {
            syncSmartMemorySession(currentInputEditorInfo)
        }
        if (rootView != null) {
            applyImeState(state)
        }
    }

    private fun syncSmartMemorySession(info: EditorInfo?) {
        val privateMode = isSensitiveField(info)
        val pkg = if (privateMode) "" else info?.packageName.orEmpty()
        nativeIme.setSessionContext(pkg, privateMode)
        if (smartMemoryEnabled && !privateMode) {
            val before = currentInputConnection?.getTextBeforeCursor(24, 0)?.toString().orEmpty()
            nativeIme.setCursorContext(before)
        }
    }

    internal fun commitPanelEmoji(emoji: String) {
        if (emoji.isEmpty()) return
        confirmPendingZhSwype()
        if (nativeIme.getState().digits.isNotEmpty()) {
            applyImeState(nativeIme.commitTopOrSpace())
        }
        enWordPrefix.clear()
        enCandidates = emptyList()
        lastCommittedWasSmartAsciiPunct = false
        suppressSmartPunctOnce = false
        currentInputConnection?.commitText(emoji, 1)
        emojiCatalog.recordUsage(emoji)
    }

    internal fun saveEnSwype(enabled: Boolean) {
        enSwypeEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("en_swype_enabled", enabled)
            .apply()
        if (!enabled) {
            clearEnSwypeState()
        }
    }

    internal fun saveZhSwype(enabled: Boolean) {
        zhSwypeEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("zh_swype_enabled", enabled)
            .apply()
        if (!enabled) {
            confirmPendingZhSwype()
            if (rootView != null) {
                panelController.syncUi()
            }
        }
    }

    internal fun confirmPendingZhSwype() {
        val pending = lastZhSwypeCommittedWord
        if (pending.isNotEmpty()) {
            nativeIme.recordCommittedWord(pending)
            lastZhSwypeCommittedWord = ""
            zhSwypeCandidates = emptyList()
        } else if (zhSwypeCandidates.isNotEmpty()) {
            zhSwypeCandidates = emptyList()
        }
    }

    internal fun clearZhSwypeState() {
        lastZhSwypeCommittedWord = ""
        zhSwypeCandidates = emptyList()
    }

    internal fun handleZhSwypeTrajectory(normalizedCoords: FloatArray, keyCenters: FloatArray) {
        if (!swypeModelReady || normalizedCoords.size < 6) return
        confirmPendingZhSwype()
        if (nativeIme.getState().digits.isNotEmpty()) {
            applyImeState(nativeIme.commitTopOrSpace())
        }
        val cands = nativeIme.decodeZhSwype(normalizedCoords, keyCenters, 12)
        if (cands.isEmpty()) return
        val topWord = cands.first()
        lastCommittedWasSmartAsciiPunct = false
        suppressSmartPunctOnce = false
        currentInputConnection?.commitText(topWord, 1)
        lastZhSwypeCommittedWord = topWord
        zhSwypeCandidates = cands
        panelController.syncUi()
    }

    internal fun selectZhSwypeCandidate(index: Int) {
        val word = zhSwypeCandidates.getOrNull(index) ?: return
        val ic = currentInputConnection
        val prev = lastZhSwypeCommittedWord
        if (prev.isNotEmpty() && ic != null) {
            val cpCount = Character.codePointCount(prev, 0, prev.length)
            ic.deleteSurroundingTextInCodePoints(cpCount, 0)
            ic.commitText(word, 1)
        } else {
            ic?.commitText(word, 1)
        }
        clearZhSwypeState()
        nativeIme.recordCommittedWord(word)
        panelController.syncUi()
    }

    internal fun handleZhSwypeBackspace(): Boolean {
        val swiped = lastZhSwypeCommittedWord
        if (swiped.isEmpty()) return false
        val ic = currentInputConnection
        val before = ic?.getTextBeforeCursor(swiped.length, 0)?.toString().orEmpty()
        if (ic != null && before.endsWith(swiped)) {
            val cpCount = Character.codePointCount(swiped, 0, swiped.length)
            ic.deleteSurroundingTextInCodePoints(cpCount, 0)
            clearZhSwypeState()
            panelController.syncUi()
            return true
        }
        clearZhSwypeState()
        return false
    }

    internal fun saveThemeMode(mode: Int) {
        themeMode = mode.coerceIn(0, 2)
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putInt("theme_mode", themeMode)
            .apply()
        if (rootView != null && resolveIsNight(resources.configuration) != appliedNightMode) {
            setInputView(onCreateInputView())
        } else if (rootView != null) {
            panelController.renderSettingsState()
        }
    }

    internal fun saveT9SurfaceHw(enabled: Boolean) {
        t9SurfaceHwEnabled = enabled
        getSharedPreferences("rust_ime_settings", MODE_PRIVATE)
            .edit()
            .putBoolean("t9_surface_hw", enabled)
            .apply()
        handwritingController.onT9SurfaceHwSettingChanged(enabled)
    }

    private fun getVibrator(): Vibrator? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            getSystemService(VibratorManager::class.java)?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Vibrator::class.java)
        }
    }

    internal fun triggerKeyHaptic(view: View? = null) {
        if (hapticLevel <= 0) return
        val vib = getVibrator()
        if (vib == null || !vib.hasVibrator()) {
            val target = view ?: if (::keyboardRoot.isInitialized) keyboardRoot else null
            target?.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
            return
        }
        runCatching {
            val hasAmp = vib.hasAmplitudeControl()
            val effect = when (hapticLevel) {
                1 -> if (hasAmp) {
                    VibrationEffect.createOneShot(8L, 38)
                } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK)
                } else {
                    VibrationEffect.createOneShot(6L, VibrationEffect.DEFAULT_AMPLITUDE)
                }
                2 -> if (hasAmp) {
                    VibrationEffect.createOneShot(14L, 95)
                } else {
                    VibrationEffect.createOneShot(12L, VibrationEffect.DEFAULT_AMPLITUDE)
                }
                else -> if (hasAmp) {
                    VibrationEffect.createOneShot(22L, 180)
                } else {
                    VibrationEffect.createOneShot(20L, VibrationEffect.DEFAULT_AMPLITUDE)
                }
            }
            vib.vibrate(effect)
        }
    }

    private fun isSensitiveField(info: EditorInfo?): Boolean {
        if (info == null) return false
        if ((info.imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0) {
            return true
        }
        val inputClass = info.inputType and InputType.TYPE_MASK_CLASS
        if (inputClass == InputType.TYPE_CLASS_NUMBER || inputClass == InputType.TYPE_CLASS_PHONE) {
            return true
        }
        val variation = info.inputType and InputType.TYPE_MASK_VARIATION
        return variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
            variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
    }

    private fun syncEnglishPrefixFromCursor() {
        enWordPrefix.clear()
        val before = currentInputConnection?.getTextBeforeCursor(16, 0)?.toString()
        if (before != null) {
            var i = before.length - 1
            while (i >= 0 && (before[i] in 'a'..'z' || before[i] in 'A'..'Z')) {
                i--
            }
            val word = before.substring(i + 1)
            enWordPrefix.append(word)
        }
        refreshEnCandidates()
        panelController.syncUi()
    }

    internal fun refreshEnCandidates() {
        enCandidates = if (panelController.activePanel == ActivePanel.EN_QWERTY &&
            dynamicHitboxEnabled &&
            enWordPrefix.isNotEmpty()
        ) {
            nativeIme.enCandidates(
                enWordPrefix.toString(),
                24,
                spellCorrect = enSpellCorrectEnabled,
            )
        } else {
            emptyList()
        }
    }

    internal fun clearEnSwypeState() {
        lastSwypeCommittedWord = ""
        lastSwypeInsertedLeadingSpace = false
    }

    internal fun handleEnSwypeTrajectory(normalizedCoords: FloatArray, keyCenters: FloatArray) {
        if (!swypeModelReady || normalizedCoords.size < 6) return
        val rawCands = nativeIme.decodeEnSwype(normalizedCoords, keyCenters, 12)
        if (rawCands.isEmpty()) return

        val shift = panelController.shiftState
        val casedCands = when (shift) {
            ShiftState.CAPS_LOCK -> rawCands.map { it.uppercase() }
            ShiftState.SHIFT_ONCE -> rawCands.map { w ->
                w.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
            }
            ShiftState.LOWER -> rawCands
        }
        if (shift == ShiftState.SHIFT_ONCE) {
            panelController.shiftState = ShiftState.LOWER
            panelController.updateEnglishKeyLabels()
        }

        val topWord = casedCands.firstOrNull() ?: return
        val ic = currentInputConnection
        val before = ic?.getTextBeforeCursor(2, 0)?.toString().orEmpty()
        val needLeadingSpace = before.isNotEmpty() &&
            !before.last().isWhitespace() &&
            before.last() !in "([{\"'/-"
        ic?.commitText((if (needLeadingSpace) " " else "") + topWord, 1)

        lastSwypeCommittedWord = topWord
        lastSwypeInsertedLeadingSpace = needLeadingSpace
        enWordPrefix.clear()
        enCandidates = casedCands
        panelController.syncUi()
    }

    internal fun handleEnBackspace(): Boolean {
        val swiped = lastSwypeCommittedWord
        if (swiped.isEmpty()) return false
        val ic = currentInputConnection
        val before = ic?.getTextBeforeCursor(swiped.length + 1, 0)?.toString().orEmpty()
        if (ic != null && before.endsWith(swiped)) {
            val delLeading = lastSwypeInsertedLeadingSpace &&
                before.length > swiped.length &&
                before[before.length - swiped.length - 1] == ' '
            val delCount = swiped.length + if (delLeading) 1 else 0
            ic.deleteSurroundingTextInCodePoints(delCount, 0)
            clearEnSwypeState()
            enWordPrefix.clear()
            enCandidates = emptyList()
            panelController.syncUi()
            return true
        }
        clearEnSwypeState()
        return false
    }

    internal fun selectEnCandidate(index: Int) {
        val word = enCandidates.getOrNull(index) ?: return
        val ic = currentInputConnection
        if (lastSwypeCommittedWord.isNotEmpty()) {
            if (ic != null) {
                ic.deleteSurroundingTextInCodePoints(lastSwypeCommittedWord.length, 0)
                ic.commitText(word, 1)
            }
            clearEnSwypeState()
            enWordPrefix.clear()
            enCandidates = emptyList()
            panelController.syncUi()
            return
        }
        if (ic != null) {
            val len = enWordPrefix.length
            if (len > 0) {
                ic.deleteSurroundingTextInCodePoints(len, 0)
            }
            ic.commitText("$word ", 1)
        }
        enWordPrefix.clear()
        enCandidates = emptyList()
        if (panelController.shiftState == ShiftState.SHIFT_ONCE) {
            panelController.shiftState = ShiftState.LOWER
            panelController.updateEnglishKeyLabels()
        }
        panelController.syncUi()
    }

    internal fun commitForcedUppercaseLetter(baseLetter: Char) {
        clearEnSwypeState()
        val out = baseLetter.uppercaseChar().toString()
        currentInputConnection?.commitText(out, 1)
        enWordPrefix.append(baseLetter.uppercaseChar())
        if (enWordPrefix.length > 16) {
            enWordPrefix.delete(0, enWordPrefix.length - 16)
        }
        refreshEnCandidates()
        panelController.syncUi()
    }

    internal fun commitEnglishLetter(baseLetter: Char) {
        clearEnSwypeState()
        val out = if (panelController.shiftState == ShiftState.LOWER) {
            baseLetter.lowercaseChar()
        } else {
            baseLetter.uppercaseChar()
        }
        currentInputConnection?.commitText(out.toString(), 1)
        enWordPrefix.append(out)
        if (enWordPrefix.length > 16) {
            enWordPrefix.delete(0, enWordPrefix.length - 16)
        }
        if (panelController.shiftState == ShiftState.SHIFT_ONCE) {
            enAutoShifted = false
            panelController.shiftState = ShiftState.LOWER
            panelController.updateEnglishKeyLabels()
        }
        refreshEnCandidates()
        panelController.syncUi()
    }

    internal fun handleChineseEnter() {
        val state = nativeIme.getState()
        if (state.digits.isNotEmpty()) {
            val text = state.composingDisplay.ifEmpty { state.digits }
            nativeIme.clear()
            currentInputConnection?.commitText(text, 1)
            panelController.syncUi()
        } else if (t9SurfaceHwEnabled && handwritingController.hwCandidates.isNotEmpty()) {
            handwritingController.selectHandwritingCandidate(0)
        } else {
            sendEnterOrImeAction()
        }
    }

    internal fun applyImeState(state: ImeState) {
        val ic = currentInputConnection
        if (ic != null) {
            if (!state.committedText.isNullOrEmpty()) {
                lastCommittedWasSmartAsciiPunct = false
                suppressSmartPunctOnce = false
                ic.commitText(state.committedText, 1)
            }
            if (state.deleteBeforeCursor) {
                deleteHostBeforeCursor(notifyEngine = false)
            } else if (state.composingDisplay.isNotEmpty()) {
                ic.setComposingText(state.composingDisplay, 1)
            } else if (state.committedText == null) {
                ic.setComposingText("", 1)
                ic.finishComposingText()
            }
        }
        panelController.syncUi(state)
    }

    internal fun forgetCandidateWord(word: String, fromExpand: Boolean) {
        if (word.isBlank()) return
        val updated = nativeIme.forgetWord(word)
        saveUserMemory()
        if (fromExpand && updated.candidates.isEmpty() && updated.associations.isEmpty()) {
            panelController.activePanel = panelController.candExpandReturnPanel
        }
        applyImeState(updated)
        Toast.makeText(this, "已忘却「$word」", Toast.LENGTH_SHORT).show()
    }

    internal fun commitSmartSymbol(rawSym: String, recordUsage: Boolean) {
        val ic = currentInputConnection ?: return
        if (recordUsage) {
            symbolCatalog.recordUsage(rawSym)
        }
        if (rawSym == "。" || rawSym == "：") {
            val before = ic.getTextBeforeCursor(1, 0)?.toString()
            val prevIsDigit = before?.length == 1 && before[0] in '0'..'9'
            if (prevIsDigit && !suppressSmartPunctOnce) {
                val ascii = if (rawSym == "。") "." else ":"
                ic.commitText(ascii, 1)
                lastCommittedWasSmartAsciiPunct = true
                return
            }
        }
        lastCommittedWasSmartAsciiPunct = false
        suppressSmartPunctOnce = false

        val closingPair = when (rawSym) {
            "“" -> "”"
            "‘" -> "’"
            "（" -> "）"
            "《" -> "》"
            "【" -> "】"
            "「" -> "」"
            "『" -> "』"
            "(" -> ")"
            "[" -> "]"
            "{" -> "}"
            else -> null
        }
        if (closingPair != null) {
            ic.commitText(rawSym + closingPair, 1)
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_DPAD_LEFT))
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_DPAD_LEFT))
        } else {
            ic.commitText(rawSym, 1)
        }
    }

    internal fun deleteHostBeforeCursor(notifyEngine: Boolean = true) {
        val ic = currentInputConnection ?: return
        if (lastCommittedWasSmartAsciiPunct) {
            suppressSmartPunctOnce = true
            lastCommittedWasSmartAsciiPunct = false
        } else {
            suppressSmartPunctOnce = false
        }
        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
        } else {
            ic.deleteSurroundingTextInCodePoints(1, 0)
            if (notifyEngine && smartMemoryEnabled) {
                nativeIme.notifyHostDelete(1)
            }
        }
    }

    internal fun deleteHostChunkBeforeCursor() {
        val ic = currentInputConnection ?: return
        lastCommittedWasSmartAsciiPunct = false
        suppressSmartPunctOnce = false
        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
            return
        }
        val before = ic.getTextBeforeCursor(24, 0)?.toString().orEmpty()
        if (before.isEmpty()) return
        var idx = before.length
        while (idx > 0 && before[idx - 1] == ' ') {
            idx--
        }
        val trailingSpaces = before.length - idx
        if (idx == 0) {
            ic.deleteSurroundingText(trailingSpaces.coerceAtLeast(1), 0)
            return
        }
        val lastCh = before[idx - 1]
        val delCount = if (lastCh.isLetterOrDigit() && lastCh.code < 128) {
            var start = idx
            while (start > 0 && before[start - 1].let { it.isLetterOrDigit() && it.code < 128 || it == '_' }) {
                start--
            }
            (before.length - start).coerceIn(1, 16)
        } else {
            val stopPunct = "，。？！；、：…—（）《》【】“”‘’\n\t "
            var start = idx - 1
            var taken = 1
            while (start > 0 && taken < 4) {
                val c = before[start - 1]
                if (c in stopPunct) break
                start--
                taken++
            }
            if (start > 0 && Character.isHighSurrogate(before[start - 1]) && Character.isLowSurrogate(before[start])) {
                start--
            }
            (before.length - start).coerceAtLeast(1)
        }
        ic.deleteSurroundingText(delCount, 0)
        if (smartMemoryEnabled) {
            nativeIme.notifyHostDelete(delCount)
        }
    }

    internal fun sendEnterOrImeAction() {
        val ic = currentInputConnection ?: return
        val editorInfo = currentInputEditorInfo
        val imeOptions = editorInfo?.imeOptions ?: 0
        val noEnterAction = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        val actionId = if (noEnterAction) {
            EditorInfo.IME_ACTION_NONE
        } else {
            imeOptions and EditorInfo.IME_MASK_ACTION
        }
        if (actionId != EditorInfo.IME_ACTION_NONE &&
            actionId != EditorInfo.IME_ACTION_UNSPECIFIED
        ) {
            if (ic.performEditorAction(actionId)) {
                return
            }
        }
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER))
    }

    internal fun dp(value: Int): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value.toFloat(),
            resources.displayMetrics,
        ).toInt()
}
