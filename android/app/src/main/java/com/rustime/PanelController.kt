package com.rustime

import android.annotation.SuppressLint
import android.content.Context
import android.content.res.Configuration
import android.graphics.Typeface
import android.text.InputType
import android.util.TypedValue
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.HorizontalScrollView
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView

internal enum class ShiftState {
    LOWER,
    SHIFT_ONCE,
    CAPS_LOCK,
}

internal enum class ActivePanel {
    T9_CHINESE,
    QWERTY_CHINESE,
    NUM_PAD,
    EN_QWERTY,
    EN_SYM,
    SYM_4X4,
    CLIPBOARD,
    SETTINGS,
    KB_SWITCH,
    HANDWRITING,
    CAND_EXPAND,
    ONE_HAND,
    EMOJI,
}

internal class PanelController(
    private val service: RustImeService,
) {

    // Top bar views
    private lateinit var idleToolbar: LinearLayout
    private lateinit var btnBarKeyboard: ImageButton
    private lateinit var btnBarClipboard: ImageButton
    private lateinit var btnBarSettings: ImageButton
    private lateinit var btnBarEmoji: ImageButton
    private lateinit var btnBarOneHand: ImageButton
    private lateinit var btnBarHide: ImageButton
    private lateinit var quickPasteRow: LinearLayout
    private lateinit var btnQuickPaste: LinearLayout
    private lateinit var tvQuickPaste: TextView
    private lateinit var btnQuickPasteClose: ImageButton
    private lateinit var inlineSuggestionRow: HorizontalScrollView
    internal var inlineSuggestionContainer: LinearLayout? = null
    private lateinit var candidateRow: LinearLayout
    private lateinit var divStripExpand: View
    private lateinit var btnStripExpand: ImageButton
    private lateinit var clipHeaderBar: LinearLayout
    private lateinit var btnClipHeaderLeft: ImageButton
    private lateinit var clipTabGroup: LinearLayout
    private lateinit var clipTabClip: TextView
    private lateinit var clipTabPhrase: TextView
    private lateinit var btnClipHeaderSelect: ImageButton
    private var clipTabTrackDrawable: SlidingPillTrackDrawable? = null
    private var clipTabThumbAnimator: android.animation.ValueAnimator? = null
    private var clipTabDragging = false

    // Panel containers
    private lateinit var t9Panel: LinearLayout
    private lateinit var numPanel: LinearLayout
    private lateinit var enPanel: LinearLayout
    private lateinit var enSymPanel: LinearLayout
    private lateinit var sym4x4Panel: LinearLayout
    private lateinit var clipboardPanel: LinearLayout
    private lateinit var settingsPanel: LinearLayout
    private lateinit var kbSwitchPanel: LinearLayout
    private lateinit var hwPanel: LinearLayout
    private lateinit var candExpandPanel: LinearLayout
    private lateinit var oneHandPanel: LinearLayout
    private lateinit var emojiPanel: LinearLayout

    // One-hand layout views
    private lateinit var oneHandLeftWing: LinearLayout
    private lateinit var oneHandRightWing: LinearLayout
    private var oneHandBodySlot: LinearLayout? = null
    private var optOhOn: TextView? = null
    private var optOhOff: TextView? = null
    private var optOhLeft: TextView? = null
    private var optOhCenter: TextView? = null
    private var optOhRight: TextView? = null
    private var btnOhBackView: Button? = null
    private var oneHandFromSettings = false

    // Enter buttons
    private var btnT9Enter: ImageButton? = null
    private var btnNumEnter: ImageButton? = null
    private var btnEnEnter: ImageButton? = null
    private var btnEnSymEnter: ImageButton? = null

    // T9, En & Sym controls
    private lateinit var t9DigitGrid: LinearLayout
    private val t9DigitButtons = mutableListOf<Button>()
    private lateinit var enLetterArea: LinearLayout
    private val enLetterButtons = mutableListOf<Button>()
    private lateinit var enSwypeOverlay: SwypeTrailView
    private lateinit var btnEnShift: ImageButton
    private lateinit var btnEnComma: Button
    private var btnT9Space: ImageButton? = null
    private lateinit var btnEnSpace: ImageButton
    private lateinit var btnEnPeriod: Button
    private lateinit var btnSym4x4Lock: ImageButton

    // Settings & KB Switch views
    private lateinit var optFlickPinyin: TextView
    private lateinit var optFlickEnglish: TextView
    private lateinit var optHwSpeedFast: TextView
    private lateinit var optHwSpeedNormal: TextView
    private lateinit var optHwSpeedSlow: TextView
    private lateinit var optHeightLow: TextView
    private lateinit var optHeightMid: TextView
    private lateinit var optHeightHigh: TextView
    private lateinit var optHapticOff: TextView
    private lateinit var optHapticLight: TextView
    private lateinit var optHapticMedium: TextView
    private lateinit var optHapticStrong: TextView
    private class BoolCell(val root: LinearLayout, val label: TextView, val dot: View, val isOn: () -> Boolean)
    private val boolCells = mutableListOf<BoolCell>()
    private var asrModelRowView: LinearLayout? = null
    private lateinit var optThemeAuto: TextView
    private lateinit var optThemeDark: TextView
    private lateinit var optThemeLight: TextView
    private lateinit var optAsrBase: TextView
    private lateinit var optAsrSmallSpd: TextView
    private lateinit var optFontSmall: TextView
    private lateinit var optFontMid: TextView
    private lateinit var optFontLarge: TextView
    private lateinit var settingsGridHome: LinearLayout
    private lateinit var settingsSubScroll: View
    private lateinit var btnSettingsBack: Button
    private lateinit var subAppearance: LinearLayout
    private lateinit var subKeys: LinearLayout
    private lateinit var subPinyin: LinearLayout
    private lateinit var subMemory: LinearLayout
    private var activeSettingsSub: LinearLayout? = null
    private lateinit var optKbT9: LinearLayout
    private lateinit var optKbEn: LinearLayout
    private lateinit var optKbHw: LinearLayout
    private lateinit var optKbZh26: LinearLayout
    private lateinit var tvOptKbT9Title: TextView
    private lateinit var tvOptKbEnTitle: TextView
    private lateinit var tvOptKbHwTitle: TextView
    private lateinit var tvOptKbZh26Title: TextView

    // Persistent panel & mode state
    internal var preferredChinesePanel = ActivePanel.T9_CHINESE
    internal var activePanel = ActivePanel.T9_CHINESE
    internal var baseInputPanel = ActivePanel.T9_CHINESE
    internal var lastNonHwBasePanel = ActivePanel.T9_CHINESE
    internal var numReturnPanel = ActivePanel.T9_CHINESE
    internal var symReturnPanel = ActivePanel.T9_CHINESE
    internal var enSymReturnPanel = ActivePanel.EN_QWERTY
    private var enSymSymbolButtons: List<Button> = emptyList()
    private var enSymRootView: View? = null
    internal var clipReturnPanel = ActivePanel.T9_CHINESE
    internal var settingsReturnPanel = ActivePanel.T9_CHINESE
    internal var kbSwitchReturnPanel = ActivePanel.T9_CHINESE
    internal var candExpandReturnPanel = ActivePanel.T9_CHINESE
    internal var oneHandReturnPanel = ActivePanel.T9_CHINESE
    internal var emojiReturnPanel = ActivePanel.T9_CHINESE
    internal var oneHandEnabled = false
    internal var oneHandAlign = 1 // 0=left, 1=center, 2=right
    internal var clipTabPhrases = false
        private set
    internal var clipSelectionMode = false
        private set
    internal val selectedClipTexts = linkedSetOf<String>()
    private var lastClipLeftDanger: Boolean? = null
    internal var symLocked = false
    internal var activeSymCategory = SymbolCategory.RECENT
    internal var activeEmojiCategory = EmojiCategory.RECENT
    private var lastSpacebarIconRes = 0
    private var lastExpandIconRes = 0

    internal var shiftState = ShiftState.LOWER
    private var lastShiftClickMs = 0L

    private val quickPasteExpireRunnable = Runnable {
        syncUi()
    }

    internal fun bindAllPanels(view: View) {
        bindTopBar(view)
        bindT9Panel(view)
        bindNumPanel(view)
        bindEnPanel(view)
        bindEnSymPanel(view)
        bindSym4x4Panel(view)
        bindClipboardPanel(view)
        bindSettingsPanel(view)
        bindKbSwitchPanel(view)
        service.handwritingController.bindHwPanel(view)
        bindCandExpandPanel(view)
        bindOneHandPanel(view)
        bindEmojiPanel(view)
        applyKeyGridLayout()
    }

    private fun bindTopBar(view: View) {
        idleToolbar = view.findViewById(R.id.idleToolbar)
        btnBarKeyboard = view.findViewById(R.id.btnBarKeyboard)
        btnBarClipboard = view.findViewById(R.id.btnBarClipboard)
        btnBarSettings = view.findViewById(R.id.btnBarSettings)
        btnBarEmoji = view.findViewById(R.id.btnBarEmoji)
        btnBarOneHand = view.findViewById(R.id.btnBarOneHand)
        btnBarHide = view.findViewById(R.id.btnBarHide)
        inlineSuggestionRow = view.findViewById(R.id.inlineSuggestionRow)
        inlineSuggestionContainer = view.findViewById(R.id.inlineSuggestionContainer)
        candidateRow = view.findViewById(R.id.candidateRow)
        divStripExpand = view.findViewById(R.id.divStripExpand)
        btnStripExpand = view.findViewById(R.id.btnStripExpand)

        t9Panel = view.findViewById(R.id.t9Panel)
        numPanel = view.findViewById(R.id.numPanel)
        enPanel = view.findViewById(R.id.enPanel)
        enSymPanel = view.findViewById(R.id.enSymPanel)
        sym4x4Panel = view.findViewById(R.id.sym4x4Panel)
        clipboardPanel = view.findViewById(R.id.clipboardPanel)
        settingsPanel = view.findViewById(R.id.settingsPanel)
        kbSwitchPanel = view.findViewById(R.id.kbSwitchPanel)
        hwPanel = view.findViewById(R.id.hwPanel)
        candExpandPanel = view.findViewById(R.id.candExpandPanel)
        emojiPanel = view.findViewById(R.id.emojiPanel)

        btnBarKeyboard.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.KB_SWITCH) {
                activePanel = kbSwitchReturnPanel
                if (kbSwitchReturnPanel != ActivePanel.HANDWRITING) {
                    service.handwritingController.unloadHandwritingModel()
                }
                syncUi()
            } else {
                kbSwitchReturnPanel = currentBaseOrUtilityReturn()
                service.handwritingController.commitPendingHwBeforeSwitch()
                activePanel = ActivePanel.KB_SWITCH
                renderKbSwitchState()
                service.handwritingController.ensureHandwritingModelLoaded(showHint = false)
                syncUi()
            }
        }
        btnBarClipboard.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.CLIPBOARD) {
                clearClipSelection()
                activePanel = clipReturnPanel
                syncUi()
            } else {
                openClipboardPanel(phrases = false)
            }
        }
        btnBarSettings.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.SETTINGS) {
                activePanel = settingsReturnPanel
                syncUi()
            } else {
                settingsReturnPanel = currentBaseOrUtilityReturn()
                service.handwritingController.commitPendingHwBeforeSwitch()
                activePanel = ActivePanel.SETTINGS
                showSettingsHome()
                renderSettingsState()
                syncUi()
            }
        }
        btnBarEmoji.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.EMOJI) {
                activePanel = emojiReturnPanel
                syncUi()
            } else {
                emojiReturnPanel = currentBaseOrUtilityReturn()
                service.handwritingController.commitPendingHwBeforeSwitch()
                service.confirmPendingZhSwype()
                activePanel = ActivePanel.EMOJI
                service.candidateRenderer.renderEmojiCategories()
                service.candidateRenderer.renderEmojiGrid()
                syncUi()
            }
        }
        btnStripExpand.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.CAND_EXPAND) {
                activePanel = candExpandReturnPanel
                syncUi()
            } else {
                val base = currentBaseOrUtilityReturn()
                if (base == ActivePanel.T9_CHINESE ||
                    base == ActivePanel.QWERTY_CHINESE ||
                    base == ActivePanel.HANDWRITING ||
                    base == ActivePanel.EN_QWERTY
                ) {
                    candExpandReturnPanel = base
                    activePanel = ActivePanel.CAND_EXPAND
                    syncUi()
                }
            }
        }
        clipHeaderBar = view.findViewById(R.id.clipHeaderBar)

        val toolbarAccent = service.themedColor(R.color.app_accent)
        val toolbarSelected = service.themedColor(R.color.wash_selected)
        val toolbarPressed = service.themedColor(R.color.wash_pressed)
        val toolbarNight = android.graphics.Color.luminance(service.themedColor(R.color.kb_bg)) < 0.2f
        for (btn in listOf(btnBarSettings, btnBarEmoji, btnBarClipboard, btnBarKeyboard, btnBarOneHand, btnBarHide)) {
            btn.background = ToolbarGlowBackgroundDrawable(
                service.resources.displayMetrics.density,
                toolbarAccent,
                toolbarSelected,
                toolbarPressed,
                toolbarNight,
            )
        }

        btnBarHide.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.requestHideSelf(0)
        }
        btnBarOneHand.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.ONE_HAND) {
                oneHandFromSettings = false
                activePanel = oneHandReturnPanel
                syncUi()
            } else {
                oneHandFromSettings = false
                oneHandReturnPanel = currentBaseOrUtilityReturn()
                btnOhBackView?.text = "返回"
                service.handwritingController.commitPendingHwBeforeSwitch()
                activePanel = ActivePanel.ONE_HAND
                renderOneHandState()
                syncUi()
            }
        }
        service.touchGestureRouter.attachIdleBarCursorTrackpad(
            idleToolbar,
            listOf(btnBarSettings, btnBarEmoji, btnBarClipboard, btnBarKeyboard, btnBarOneHand, btnBarHide),
        )
        quickPasteRow = view.findViewById(R.id.quickPasteRow)
        btnQuickPaste = view.findViewById(R.id.btnQuickPaste)
        tvQuickPaste = view.findViewById(R.id.tvQuickPaste)
        btnQuickPasteClose = view.findViewById(R.id.btnQuickPasteClose)
        btnQuickPaste.setOnClickListener {
            service.triggerKeyHaptic(it)
            val clipText = service.clipboardStore.getQuickPasteCandidate()
            if (!clipText.isNullOrEmpty()) {
                service.lastCommittedWasSmartAsciiPunct = false
                service.suppressSmartPunctOnce = false
                service.currentInputConnection?.commitText(clipText, 1)
                service.clipboardStore.dismissQuickPaste()
                syncUi()
            }
        }
        btnQuickPasteClose.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.clipboardStore.dismissQuickPaste()
            syncUi()
        }
    }

    private fun currentBaseOrUtilityReturn(): ActivePanel = when (activePanel) {
        ActivePanel.SYM_4X4 -> symReturnPanel
        ActivePanel.EN_SYM -> enSymReturnPanel
        ActivePanel.NUM_PAD -> numReturnPanel
        ActivePanel.CLIPBOARD -> clipReturnPanel
        ActivePanel.SETTINGS -> settingsReturnPanel
        ActivePanel.KB_SWITCH -> kbSwitchReturnPanel
        ActivePanel.CAND_EXPAND -> candExpandReturnPanel
        ActivePanel.ONE_HAND -> oneHandReturnPanel
        ActivePanel.EMOJI -> emojiReturnPanel
        else -> activePanel
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun bindT9Panel(view: View) {
        t9DigitGrid = view.findViewById(R.id.t9DigitGrid)
        val overlay = view.findViewById<HandwritingCanvasView>(R.id.t9HwOverlay)
        service.handwritingController.bindT9Overlay(overlay)

        val t9Labels = listOf(
            R.id.btnT9_1 to ("1" to "分词"),
            R.id.btnT9_2 to ("2" to "ABC"),
            R.id.btnT9_3 to ("3" to "DEF"),
            R.id.btnT9_4 to ("4" to "GHI"),
            R.id.btnT9_5 to ("5" to "JKL"),
            R.id.btnT9_6 to ("6" to "MNO"),
            R.id.btnT9_7 to ("7" to "PQRS"),
            R.id.btnT9_8 to ("8" to "TUV"),
            R.id.btnT9_9 to ("9" to "WXYZ"),
        )
        t9DigitButtons.clear()
        val t9LabelSpecs = ArrayList<Pair<Button, Pair<String, String>>>(9)
        for ((id, pair) in t9Labels) {
            val btn = view.findViewById<Button>(id)
            btn.text = service.candidateRenderer.formatT9KeyLabel(pair.first, pair.second, btn)
            btn.isClickable = false
            btn.isFocusable = false
            t9DigitButtons.add(btn)
            t9LabelSpecs.add(btn to pair)
        }

        service.touchGestureRouter.attachT9DigitGridTouch(
            t9DigitGrid,
            t9DigitButtons,
            overlay,
            t9LabelSpecs,
        )

        service.touchGestureRouter.attachRepeatableAction(
            view.findViewById(R.id.btnT9Backspace),
            action = {
                if (service.handwritingController.isT9SurfaceHwSessionActive(ActivePanel.T9_CHINESE)) {
                    service.handwritingController.performHwBackspace()
                } else {
                    service.applyImeState(service.nativeIme.backspace())
                }
            },
            chunkAction = {
                if (service.handwritingController.isT9SurfaceHwSessionActive(ActivePanel.T9_CHINESE)) {
                    service.handwritingController.resetHandwritingSession(clearComposing = true)
                    syncUi()
                } else if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.clear())
                } else {
                    service.deleteHostChunkBeforeCursor()
                }
            },
        )
        view.findViewById<Button>(R.id.btnT9Clear).setOnClickListener {
            service.triggerKeyHaptic(it)
            if (service.handwritingController.isT9SurfaceHwSessionActive(ActivePanel.T9_CHINESE)) {
                service.handwritingController.resetHandwritingSession(clearComposing = true)
                syncUi()
            } else {
                service.applyImeState(service.nativeIme.clear())
            }
        }
        val enterBtn = view.findViewById<ImageButton>(R.id.btnT9Enter)
        btnT9Enter = enterBtn
        enterBtn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.handleChineseEnter()
        }
        view.findViewById<Button>(R.id.btnT9Sym).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.handwritingController.commitPendingHwBeforeSwitch()
            openSym4x4(ActivePanel.T9_CHINESE)
        }
        view.findViewById<Button>(R.id.btnT9Num).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.handwritingController.commitPendingHwBeforeSwitch()
            service.nativeIme.clear()
            numReturnPanel = ActivePanel.T9_CHINESE
            activePanel = ActivePanel.NUM_PAD
            syncUi()
        }
        btnT9Space = view.findViewById(R.id.btnT9Space)
        service.touchGestureRouter.attachSpacebarTrackpad(btnT9Space!!) {
            if (service.t9SurfaceHwEnabled &&
                service.nativeIme.getState().digits.isEmpty() &&
                service.handwritingController.hwCandidates.isNotEmpty()
            ) {
                service.handwritingController.selectHandwritingCandidate(0)
            } else {
                service.handwritingController.clearReplacementState()
                service.applyImeState(service.nativeIme.commitTopOrSpace())
            }
        }
        view.findViewById<Button>(R.id.btnT9Lang).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.savePreferredChinesePanel(ActivePanel.T9_CHINESE)
            switchToEnglish()
        }
    }

    private fun bindNumPanel(view: View) {
        val numGrid = view.findViewById<LinearLayout>(R.id.numDigitGrid)
        service.candidateRenderer.populateMathSidebar()

        val digitButtons = service.touchGestureRouter.collectTaggedButtons(numGrid)
        for (btn in digitButtons) {
            val digit = btn.tag.toString()
            btn.setOnClickListener {
                service.triggerKeyHaptic(it)
                service.currentInputConnection?.commitText(digit, 1)
            }
        }

        service.touchGestureRouter.attachRepeatableAction(
            view.findViewById(R.id.btnNumBackspace),
            action = { service.deleteHostBeforeCursor() },
            chunkAction = { service.deleteHostChunkBeforeCursor() },
        )
        view.findViewById<Button>(R.id.btnNumDot).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.currentInputConnection?.commitText(".", 1)
        }
        val enterBtn = view.findViewById<ImageButton>(R.id.btnNumEnter)
        btnNumEnter = enterBtn
        enterBtn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.sendEnterOrImeAction()
        }
        view.findViewById<Button>(R.id.btnNumSym).setOnClickListener {
            service.triggerKeyHaptic(it)
            openSym4x4(ActivePanel.NUM_PAD)
        }
        view.findViewById<Button>(R.id.btnNumBack).setOnClickListener {
            service.triggerKeyHaptic(it)
            when (numReturnPanel) {
                ActivePanel.HANDWRITING -> switchToHandwriting()
                ActivePanel.QWERTY_CHINESE -> switchToChinese26()
                ActivePanel.EN_QWERTY -> switchToEnglish()
                else -> switchToChineseT9()
            }
        }
        view.findViewById<Button>(R.id.btnNumZero).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.currentInputConnection?.commitText("0", 1)
        }
        service.touchGestureRouter.attachSpacebarTrackpad(
            view.findViewById(R.id.btnNumSpace),
            voiceEnabled = false,
        ) {
            service.currentInputConnection?.commitText(" ", 1)
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun bindEnPanel(view: View) {
        enLetterArea = view.findViewById(R.id.enLetterArea)
        enSwypeOverlay = view.findViewById(R.id.enSwypeOverlay)
        btnEnShift = view.findViewById(R.id.btnEnShift)

        enLetterButtons.clear()
        enLetterButtons.addAll(service.touchGestureRouter.collectTaggedButtons(enLetterArea))
        for (btn in enLetterButtons) {
            btn.isClickable = false
            btn.isFocusable = false
        }

        service.touchGestureRouter.attachEnLetterAreaTouch(enLetterArea, enLetterButtons, enSwypeOverlay)

        btnEnShift.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.QWERTY_CHINESE) {
                service.confirmPendingZhSwype()
                if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.inputDigit('1'))
                }
                return@setOnClickListener
            }
            val now = System.currentTimeMillis()
            shiftState = when (shiftState) {
                ShiftState.LOWER -> ShiftState.SHIFT_ONCE
                ShiftState.SHIFT_ONCE -> {
                    if (now - lastShiftClickMs < 350L) ShiftState.CAPS_LOCK else ShiftState.LOWER
                }
                ShiftState.CAPS_LOCK -> ShiftState.LOWER
            }
            lastShiftClickMs = now
            service.enAutoShifted = false
            updateEnglishKeyLabels()
        }

        service.touchGestureRouter.attachRepeatableAction(
            view.findViewById(R.id.btnEnBackspace),
            action = {
                if (activePanel == ActivePanel.QWERTY_CHINESE) {
                    if (service.nativeIme.getState().digits.isEmpty() && service.handleZhSwypeBackspace()) {
                        Unit
                    } else {
                        service.applyImeState(service.nativeIme.backspace())
                    }
                } else if (!service.handleEnBackspace()) {
                    service.deleteHostBeforeCursor()
                    if (service.enWordPrefix.isNotEmpty()) {
                        service.enWordPrefix.deleteCharAt(service.enWordPrefix.length - 1)
                    }
                    service.refreshEnCandidates()
                    service.updateEnAutoCapIfNeeded()
                    syncUi()
                }
            },
            chunkAction = {
                if (activePanel == ActivePanel.QWERTY_CHINESE) {
                    service.clearZhSwypeState()
                    if (service.nativeIme.getState().digits.isNotEmpty()) {
                        service.applyImeState(service.nativeIme.clear())
                    } else {
                        service.deleteHostChunkBeforeCursor()
                    }
                } else {
                    service.clearEnSwypeState()
                    service.deleteHostChunkBeforeCursor()
                    service.enWordPrefix.clear()
                    service.enCandidates = emptyList()
                    syncUi()
                }
            },
        )
        view.findViewById<Button>(R.id.btnEnSym).setOnClickListener {
            service.triggerKeyHaptic(it)
            val fromZh26 = activePanel == ActivePanel.QWERTY_CHINESE
            if (fromZh26) {
                service.confirmPendingZhSwype()
                enSwypeOverlay.cancelTrail()
                if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.commitTopOrSpace())
                }
            } else {
                service.clearEnSwypeState()
            }
            enSymReturnPanel = if (fromZh26) ActivePanel.QWERTY_CHINESE else ActivePanel.EN_QWERTY
            activePanel = ActivePanel.EN_SYM
            service.touchGestureRouter.dismissQuickMenu()
            syncUi()
        }
        view.findViewById<Button>(R.id.btnEnNum).setOnClickListener {
            service.triggerKeyHaptic(it)
            val fromZh26 = activePanel == ActivePanel.QWERTY_CHINESE
            if (fromZh26) {
                service.confirmPendingZhSwype()
                if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.commitTopOrSpace())
                }
            } else {
                service.clearEnSwypeState()
            }
            enSwypeOverlay.cancelTrail()
            service.touchGestureRouter.dismissQuickMenu()
            numReturnPanel = if (fromZh26) ActivePanel.QWERTY_CHINESE else ActivePanel.EN_QWERTY
            activePanel = ActivePanel.NUM_PAD
            syncUi()
        }
        btnEnComma = view.findViewById(R.id.btnEnComma)
        btnEnComma.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.QWERTY_CHINESE) {
                service.confirmPendingZhSwype()
                enSwypeOverlay.cancelTrail()
                if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.commitTopOrSpace())
                }
                service.currentInputConnection?.commitText("，", 1)
                service.applyImeState(service.nativeIme.clearAssociations())
            } else {
                service.clearEnSwypeState()
                enSwypeOverlay.cancelTrail()
                service.maybeCapitalizeStandaloneI()
                service.enWordPrefix.clear()
                service.enCandidates = emptyList()
                service.currentInputConnection?.commitText(",", 1)
                service.lastEnSpaceTapMs = 0L
                syncUi()
            }
        }
        btnEnSpace = view.findViewById(R.id.btnEnSpace)
        service.touchGestureRouter.attachSpacebarTrackpad(btnEnSpace) {
            if (activePanel == ActivePanel.QWERTY_CHINESE) {
                service.confirmPendingZhSwype()
                enSwypeOverlay.cancelTrail()
                service.applyImeState(service.nativeIme.commitTopOrSpace())
            } else {
                val now = System.currentTimeMillis()
                val ic = service.currentInputConnection
                service.clearEnSwypeState()
                enSwypeOverlay.cancelTrail()
                service.maybeCapitalizeStandaloneI()
                val prevBefore = ic?.getTextBeforeCursor(2, 0)?.toString().orEmpty()
                val isDoubleSpacePeriod = service.enDoubleSpacePeriodEnabled &&
                    service.enWordPrefix.isEmpty() &&
                    service.lastEnSpaceTapMs > 0L &&
                    (now - service.lastEnSpaceTapMs) in 1L..450L &&
                    prevBefore.length == 2 &&
                    prevBefore[1] == ' ' &&
                    prevBefore[0].isLetterOrDigit()
                service.enWordPrefix.clear()
                service.enCandidates = emptyList()
                if (isDoubleSpacePeriod) {
                    ic?.deleteSurroundingTextInCodePoints(1, 0)
                    ic?.commitText(". ", 1)
                    service.lastEnSpaceTapMs = 0L
                } else {
                    ic?.commitText(" ", 1)
                    service.lastEnSpaceTapMs = now
                }
                service.updateEnAutoCapIfNeeded()
                syncUi()
            }
        }
        btnEnPeriod = view.findViewById(R.id.btnEnPeriod)
        btnEnPeriod.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.QWERTY_CHINESE) {
                service.confirmPendingZhSwype()
                enSwypeOverlay.cancelTrail()
                if (service.nativeIme.getState().digits.isNotEmpty()) {
                    service.applyImeState(service.nativeIme.commitTopOrSpace())
                }
                service.commitSmartSymbol("。", recordUsage = false)
                service.applyImeState(service.nativeIme.clearAssociations())
            } else {
                service.clearEnSwypeState()
                enSwypeOverlay.cancelTrail()
                service.maybeCapitalizeStandaloneI()
                service.enWordPrefix.clear()
                service.enCandidates = emptyList()
                service.lastCommittedWasSmartAsciiPunct = false
                service.suppressSmartPunctOnce = false
                service.lastEnSpaceTapMs = 0L
                service.currentInputConnection?.commitText(".", 1)
                service.updateEnAutoCapIfNeeded()
                syncUi()
            }
        }
        view.findViewById<Button>(R.id.btnEnLang).setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.QWERTY_CHINESE) {
                switchToEnglish()
            } else {
                switchToPreferredChinese()
            }
        }
        val enterBtn = view.findViewById<ImageButton>(R.id.btnEnEnter)
        btnEnEnter = enterBtn
        enterBtn.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.QWERTY_CHINESE) {
                service.confirmPendingZhSwype()
                enSwypeOverlay.cancelTrail()
                service.handleChineseEnter()
            } else {
                service.clearEnSwypeState()
                enSwypeOverlay.cancelTrail()
                service.enWordPrefix.clear()
                service.enCandidates = emptyList()
                syncUi()
                service.sendEnterOrImeAction()
            }
        }
        updateEnglishKeyLabels()
    }

    private fun bindEnSymPanel(view: View) {
        enSymRootView = view
        val row1 = view.findViewById<LinearLayout>(R.id.enSymRow1)
        val row2 = view.findViewById<LinearLayout>(R.id.enSymRow2)
        val row3 = view.findViewById<LinearLayout>(R.id.enSymRow3)
        val symbolKeys = service.touchGestureRouter.collectTaggedButtons(row1) +
            service.touchGestureRouter.collectTaggedButtons(row2) +
            service.touchGestureRouter.collectTaggedButtons(row3)
        enSymSymbolButtons = symbolKeys
        for (btn in symbolKeys) {
            btn.setOnClickListener {
                val raw = btn.tag.toString()
                val zh = enSymReturnPanel == ActivePanel.QWERTY_CHINESE
                val out = if (zh) QuickSymbols.enSymDisplay(raw, true) else raw
                service.commitSmartSymbol(out, recordUsage = true)
            }
        }

        view.findViewById<Button>(R.id.btnEnSymMore).setOnClickListener {
            openSym4x4(ActivePanel.EN_SYM)
        }
        service.touchGestureRouter.attachRepeatableAction(
            view.findViewById(R.id.btnEnSymBackspace),
            action = { service.deleteHostBeforeCursor() },
            chunkAction = { service.deleteHostChunkBeforeCursor() },
        )
        view.findViewById<Button>(R.id.btnEnSymBack).setOnClickListener {
            service.triggerKeyHaptic(it)
            if (enSymReturnPanel == ActivePanel.QWERTY_CHINESE) {
                baseInputPanel = ActivePanel.QWERTY_CHINESE
                activePanel = ActivePanel.QWERTY_CHINESE
                syncUi()
            } else {
                switchToEnglish()
            }
        }
        view.findViewById<Button>(R.id.btnEnSymComma).setOnClickListener {
            service.triggerKeyHaptic(it)
            if (enSymReturnPanel == ActivePanel.QWERTY_CHINESE) {
                service.commitSmartSymbol("，", recordUsage = false)
            } else {
                service.currentInputConnection?.commitText(",", 1)
            }
        }
        service.touchGestureRouter.attachSpacebarTrackpad(
            view.findViewById(R.id.btnEnSymSpace),
            voiceEnabled = false,
        ) {
            service.currentInputConnection?.commitText(" ", 1)
        }
        view.findViewById<Button>(R.id.btnEnSymPeriod).setOnClickListener {
            service.triggerKeyHaptic(it)
            if (enSymReturnPanel == ActivePanel.QWERTY_CHINESE) {
                service.commitSmartSymbol("。", recordUsage = false)
            } else {
                service.currentInputConnection?.commitText(".", 1)
            }
        }
        view.findViewById<Button>(R.id.btnEnSymLang).setOnClickListener {
            service.triggerKeyHaptic(it)
            switchToPreferredChinese()
        }
        val enterBtn = view.findViewById<ImageButton>(R.id.btnEnSymEnter)
        btnEnSymEnter = enterBtn
        enterBtn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.sendEnterOrImeAction()
        }
    }

    private fun bindSym4x4Panel(view: View) {
        btnSym4x4Lock = view.findViewById(R.id.btnSym4x4Lock)

        service.touchGestureRouter.attachRepeatableAction(
            view.findViewById(R.id.btnSym4x4Backspace),
            action = { service.deleteHostBeforeCursor() },
            chunkAction = { service.deleteHostChunkBeforeCursor() },
        )
        btnSym4x4Lock.setOnClickListener {
            symLocked = !symLocked
            updateSymLockButton()
        }
        view.findViewById<Button>(R.id.btnSym4x4Back).setOnClickListener {
            activePanel = symReturnPanel
            syncUi()
        }
        updateSymLockButton()
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun bindClipboardPanel(view: View) {
        btnClipHeaderLeft = view.findViewById(R.id.btnClipHeaderLeft)
        clipTabGroup = view.findViewById(R.id.clipTabGroup)
        clipTabClip = view.findViewById(R.id.clipTabClip)
        clipTabPhrase = view.findViewById(R.id.clipTabPhrase)
        btnClipHeaderSelect = view.findViewById(R.id.btnClipHeaderSelect)

        val trackDrawable = SlidingPillTrackDrawable(
            trackColor = service.themedColor(R.color.kb_well_bg),
            thumbColor = service.themedColor(R.color.key_face),
            trackRadiusPx = service.dp(14).toFloat(),
            thumbRadiusPx = service.dp(11).toFloat(),
            insetPx = service.dp(2).toFloat(),
            leftTabProvider = { clipTabClip },
            rightTabProvider = { clipTabPhrase },
        )
        clipTabTrackDrawable = trackDrawable
        clipTabGroup.background = trackDrawable
        clipTabClip.background = null
        clipTabPhrase.background = null
        clipTabClip.isClickable = false
        clipTabClip.isFocusable = false
        clipTabPhrase.isClickable = false
        clipTabPhrase.isFocusable = false
        clipTabGroup.isClickable = true
        clipTabGroup.isFocusable = true

        btnClipHeaderSelect.background = ToolbarGlowBackgroundDrawable(
            service.resources.displayMetrics.density,
            service.themedColor(R.color.app_accent),
            service.themedColor(R.color.wash_selected),
            service.themedColor(R.color.wash_pressed),
            android.graphics.Color.luminance(service.themedColor(R.color.kb_bg)) < 0.2f,
        )

        btnClipHeaderLeft.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (clipSelectionMode && !clipTabPhrases) {
                service.clipboardStore.deleteUnpinnedByText(selectedClipTexts)
                clearClipSelection()
                service.candidateRenderer.renderClipboardItems()
            } else {
                clearClipSelection()
                activePanel = clipReturnPanel
                syncUi()
            }
        }

        val dragSlop = service.dp(6).toFloat()
        val flickThreshold = service.dp(14).toFloat()
        var downX = 0f
        var startProgress = 0f
        var previewPhrases = false
        var dragged = false
        var crossedMidpoint = false

        clipTabGroup.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                android.view.MotionEvent.ACTION_DOWN -> {
                    clipTabThumbAnimator?.cancel()
                    downX = event.x
                    startProgress = clipTabTrackDrawable?.progress ?: if (clipTabPhrases) 1f else 0f
                    previewPhrases = clipTabPhrases
                    dragged = false
                    crossedMidpoint = false
                    clipTabDragging = false
                    v.parent?.requestDisallowInterceptTouchEvent(true)
                    true
                }
                android.view.MotionEvent.ACTION_MOVE -> {
                    val dx = event.x - downX
                    if (!dragged && kotlin.math.abs(dx) >= dragSlop) {
                        dragged = true
                        clipTabDragging = true
                    }
                    if (dragged) {
                        val span = (clipTabPhrase.left - clipTabClip.left)
                            .toFloat()
                            .takeIf { it > 1f }
                            ?: (v.width * 0.5f).coerceAtLeast(1f)
                        val p = (startProgress + dx / span).coerceIn(0f, 1f)
                        clipTabTrackDrawable?.progress = p
                        val nowPhrases = p >= 0.5f
                        if (nowPhrases != previewPhrases) {
                            previewPhrases = nowPhrases
                            crossedMidpoint = true
                            service.triggerKeyHaptic(v)
                            applyClipTabTextStyle(nowPhrases)
                        }
                    }
                    true
                }
                android.view.MotionEvent.ACTION_UP -> {
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    clipTabDragging = false
                    val splitX = if (clipTabClip.width > 0 && clipTabPhrase.width > 0) {
                        (clipTabClip.right + clipTabPhrase.left) * 0.5f
                    } else {
                        v.width * 0.5f
                    }
                    val targetPhrases = if (dragged) {
                        val dx = event.x - downX
                        when {
                            crossedMidpoint -> (clipTabTrackDrawable?.progress ?: 0f) >= 0.5f
                            kotlin.math.abs(dx) >= flickThreshold -> dx > 0f
                            else -> clipTabPhrases
                        }
                    } else {
                        event.x >= splitX
                    }
                    if (!dragged || targetPhrases != previewPhrases) {
                        service.triggerKeyHaptic(v)
                    }
                    animateClipTabThumb(targetPhrases, animate = true)
                    if (targetPhrases != clipTabPhrases) {
                        switchClipTab(phrases = targetPhrases)
                    } else {
                        applyClipTabTextStyle(clipTabPhrases)
                    }
                    if (!dragged) {
                        v.performClick()
                    }
                    true
                }
                android.view.MotionEvent.ACTION_CANCEL -> {
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    clipTabDragging = false
                    applyClipTabTextStyle(clipTabPhrases)
                    animateClipTabThumb(clipTabPhrases, animate = true)
                    true
                }
                else -> false
            }
        }
        btnClipHeaderSelect.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (clipTabPhrases) return@setOnClickListener
            if (clipSelectionMode) {
                clearClipSelection()
            } else {
                val unpinned = service.clipboardStore.getItems()
                    .filter { !it.pinned }
                    .map { it.text }
                if (unpinned.isEmpty()) return@setOnClickListener
                selectedClipTexts.clear()
                selectedClipTexts.addAll(unpinned)
                clipSelectionMode = true
            }
            service.candidateRenderer.renderClipboardItems()
        }
        syncClipHeaderState()
    }

    internal fun clearClipSelection() {
        clipSelectionMode = false
        selectedClipTexts.clear()
    }

    private fun switchClipTab(phrases: Boolean) {
        if (clipTabPhrases == phrases) return
        clearClipSelection()
        clipTabPhrases = phrases
        service.candidateRenderer.renderClipboardItems()
    }

    internal fun openClipboardPanel(phrases: Boolean) {
        if (activePanel != ActivePanel.CLIPBOARD) {
            clipReturnPanel = currentBaseOrUtilityReturn()
            service.handwritingController.commitPendingHwBeforeSwitch()
        }
        service.clipboardStore.syncLatestClip()
        clipTabPhrases = phrases
        clearClipSelection()
        animateClipTabThumb(phrases, animate = false)
        activePanel = ActivePanel.CLIPBOARD
        service.candidateRenderer.renderClipboardItems()
        syncUi()
        clipboardPanel.animate().cancel()
        clipboardPanel.alpha = 0.88f
        clipboardPanel.translationY = service.dp(14).toFloat()
        clipboardPanel.animate()
            .alpha(1f)
            .translationY(0f)
            .setDuration(140L)
            .start()
    }

    internal fun syncClipHeaderState() {
        if (!::btnClipHeaderLeft.isInitialized) return
        val dangerLeft = clipSelectionMode && !clipTabPhrases
        if (lastClipLeftDanger != dangerLeft) {
            lastClipLeftDanger = dangerLeft
            btnClipHeaderLeft.clearColorFilter()
            if (dangerLeft) {
                btnClipHeaderLeft.setImageResource(R.drawable.ic_delete)
                btnClipHeaderLeft.contentDescription = "删除所选"
                btnClipHeaderLeft.background = android.graphics.drawable.StateListDrawable().apply {
                    addState(
                        intArrayOf(android.R.attr.state_pressed),
                        hostRounded(android.graphics.Color.parseColor("#B8281E"), service.dp(6).toFloat()),
                    )
                    addState(
                        intArrayOf(),
                        hostRounded(android.graphics.Color.parseColor("#D93025"), service.dp(6).toFloat()),
                    )
                }
            } else {
                btnClipHeaderLeft.setImageResource(R.drawable.ic_chevron_left)
                btnClipHeaderLeft.contentDescription = "返回"
                btnClipHeaderLeft.setBackgroundResource(R.drawable.borderless_item_bg)
            }
        }
        applyClipTabTextStyle(clipTabPhrases)
        if (!clipTabDragging && clipTabThumbAnimator?.isRunning != true) {
            clipTabTrackDrawable?.progress = if (clipTabPhrases) 1f else 0f
        }
        btnClipHeaderSelect.visibility = if (clipTabPhrases) View.INVISIBLE else View.VISIBLE
        val selectGlow = clipSelectionMode && !clipTabPhrases
        btnClipHeaderSelect.isSelected = selectGlow
        btnClipHeaderSelect.contentDescription = if (selectGlow) "取消全选" else "全选"
    }

    private fun applyClipTabTextStyle(phrases: Boolean) {
        for ((tv, active) in listOf(clipTabClip to !phrases, clipTabPhrase to phrases)) {
            tv.isSelected = active
            tv.setTextColor(service.themedColor(if (active) R.color.text_primary else R.color.text_secondary))
            tv.typeface = if (active) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        }
    }

    private fun animateClipTabThumb(targetPhrases: Boolean, animate: Boolean) {
        val drawable = clipTabTrackDrawable ?: return
        clipTabThumbAnimator?.cancel()
        val target = if (targetPhrases) 1f else 0f
        if (!animate || kotlin.math.abs(drawable.progress - target) < 0.001f) {
            drawable.progress = target
            return
        }
        clipTabThumbAnimator = android.animation.ValueAnimator.ofFloat(drawable.progress, target).apply {
            duration = 130L
            interpolator = android.view.animation.DecelerateInterpolator()
            addUpdateListener { anim ->
                drawable.progress = anim.animatedValue as Float
            }
            start()
        }
    }

    private fun isKeyboardNight(): Boolean =
        android.graphics.Color.luminance(service.themedColor(R.color.kb_bg)) < 0.2f

    private fun segText(text: String): TextView {
        val isNight = isKeyboardNight()
        val faceColor = if (isNight) android.graphics.Color.rgb(60, 60, 64) else service.themedColor(R.color.key_face)
        val barColor = if (isNight) android.graphics.Color.rgb(214, 72, 48) else android.graphics.Color.rgb(200, 38, 24)
        return TextView(service.themedContext()).apply {
            this.text = text
            gravity = android.view.Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f)
            setTextColor(service.themedColor(R.color.text_secondary))
            background = SettingsSegItemDrawable(
                service.resources.displayMetrics.density,
                faceColor,
                service.themedColor(R.color.kb_hairline),
                service.themedColor(R.color.wash_pressed),
                barColor,
            )
            maxLines = 1
            isClickable = true
        }
    }

    private fun addSegRow(parent: LinearLayout, labelText: String, segs: List<View>): LinearLayout {
        val isNight = isKeyboardNight()
        val row = LinearLayout(service.themedContext()).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
        }
        val label = TextView(service.themedContext()).apply {
            text = labelText
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f)
            setTextColor(service.themedColor(R.color.text_secondary))
            maxLines = 1
        }
        row.addView(label, LinearLayout.LayoutParams(service.dp(58), android.view.ViewGroup.LayoutParams.WRAP_CONTENT))
        val trackFill = if (isNight) android.graphics.Color.argb(0x36, 0, 0, 0) else android.graphics.Color.argb(0x0F, 0, 0, 0)
        val bar = LinearLayout(service.themedContext()).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER
            background = hostRounded(
                trackFill,
                service.dp(6).toFloat(),
                service.themedColor(R.color.kb_hairline),
                maxOf(1, service.dp(1)),
            )
            setPadding(service.dp(2), service.dp(2), service.dp(2), service.dp(2))
        }
        segs.forEachIndexed { idx, seg ->
            val lp = LinearLayout.LayoutParams(0, android.view.ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                if (idx > 0) marginStart = service.dp(2)
            }
            bar.addView(seg, lp)
        }
        row.addView(bar, LinearLayout.LayoutParams(0, service.dp(32), 1f))
        parent.addView(row, LinearLayout.LayoutParams(
            android.view.ViewGroup.LayoutParams.MATCH_PARENT,
            service.dp(36),
        ).apply { if (parent.childCount > 0) topMargin = service.dp(6) })
        return row
    }

    private fun makeBoolCell(labelText: String, isOn: () -> Boolean, toggle: () -> Unit): LinearLayout {
        val label = TextView(service.themedContext()).apply {
            text = labelText
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f)
            setTextColor(service.themedColor(R.color.text_primary))
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
        }
        val dot = View(service.themedContext())
        val root = LinearLayout(service.themedContext()).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
            setPadding(service.dp(8), 0, service.dp(7), 0)
            isClickable = true
        }
        root.addView(dot, LinearLayout.LayoutParams(service.dp(6), service.dp(6)).apply { marginEnd = service.dp(6) })
        root.addView(label, LinearLayout.LayoutParams(0, android.view.ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        boolCells.add(BoolCell(root, label, dot, isOn))
        root.setOnClickListener {
            service.triggerKeyHaptic(it)
            toggle()
            renderSettingsState()
        }
        return root
    }

    private fun addBoolGrid(
        parent: LinearLayout,
        cells: List<LinearLayout>,
        cols: Int = 3,
        clearPadding: Boolean = true,
        rowHeightDp: Int = 35,
        gapDp: Int = 5,
    ) {
        if (clearPadding) parent.setPadding(service.dp(10), service.dp(6), service.dp(10), service.dp(6))
        cells.chunked(cols).forEach { rowItems ->
            val row = LinearLayout(service.themedContext()).apply { orientation = LinearLayout.HORIZONTAL }
            rowItems.forEachIndexed { idx, c ->
                row.addView(c, LinearLayout.LayoutParams(0, android.view.ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                    if (idx > 0) marginStart = service.dp(5)
                })
            }
            if (rowItems.size < cols) {
                repeat(cols - rowItems.size) {
                    row.addView(View(service.themedContext()), LinearLayout.LayoutParams(0, android.view.ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                        marginStart = service.dp(5)
                    })
                }
            }
            parent.addView(row, LinearLayout.LayoutParams(
                android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                service.dp(rowHeightDp),
            ).apply { if (parent.childCount > 0) topMargin = service.dp(gapDp) })
        }
    }

    private fun buildCompactSettingsPages() {
        boolCells.clear()
        for (c in listOf(subAppearance, subKeys, subPinyin, subMemory)) {
            c.removeAllViews()
            c.gravity = android.view.Gravity.CENTER_VERTICAL
        }

        subAppearance.setPadding(service.dp(10), service.dp(6), service.dp(10), service.dp(6))
        optThemeAuto = segText("自动"); optThemeDark = segText("深色"); optThemeLight = segText("浅色")
        addSegRow(subAppearance, "主题", listOf(optThemeAuto, optThemeDark, optThemeLight))
        optHeightLow = segText("紧凑"); optHeightMid = segText("标准"); optHeightHigh = segText("加高")
        addSegRow(subAppearance, "高度", listOf(optHeightLow, optHeightMid, optHeightHigh))
        optFontSmall = segText("小"); optFontMid = segText("中"); optFontLarge = segText("大")
        addSegRow(subAppearance, "字号", listOf(optFontSmall, optFontMid, optFontLarge))

        subKeys.setPadding(service.dp(10), service.dp(6), service.dp(10), service.dp(6))
        optHapticOff = segText("关"); optHapticLight = segText("轻"); optHapticMedium = segText("中"); optHapticStrong = segText("强")
        addSegRow(subKeys, "振动", listOf(optHapticOff, optHapticLight, optHapticMedium, optHapticStrong))
        optFlickPinyin = segText("锁拼音"); optFlickEnglish = segText("输英文")
        addSegRow(subKeys, "上滑", listOf(optFlickPinyin, optFlickEnglish))
        optHwSpeedFast = segText("快"); optHwSpeedNormal = segText("适中"); optHwSpeedSlow = segText("慢")
        addSegRow(subKeys, "手写", listOf(optHwSpeedFast, optHwSpeedNormal, optHwSpeedSlow))

        addBoolGrid(subPinyin, listOf(
            makeBoolCell("模糊音", { service.fuzzyPinyinEnabled }, { service.saveFuzzyPinyin(!service.fuzzyPinyinEnabled) }),
            makeBoolCell("九键手写", { service.t9SurfaceHwEnabled }, { service.saveT9SurfaceHw(!service.t9SurfaceHwEnabled) }),
            makeBoolCell("中文滑行", { service.zhSwypeEnabled }, { service.saveZhSwype(!service.zhSwypeEnabled) }),
            makeBoolCell("自动大写", { service.enAutoCapEnabled }, { service.saveEnAutoCap(!service.enAutoCapEnabled) }),
            makeBoolCell("拼写纠错", { service.enSpellCorrectEnabled }, { service.saveEnSpellCorrect(!service.enSpellCorrectEnabled) }),
            makeBoolCell("英文滑行", { service.enSwypeEnabled }, { service.saveEnSwype(!service.enSwypeEnabled) }),
            makeBoolCell("语音输入", { service.voiceInputEnabled }, { service.saveVoiceInput(!service.voiceInputEnabled) }),
            makeBoolCell("双击句号", { service.enDoubleSpacePeriodEnabled }, { service.saveEnDoubleSpacePeriod(!service.enDoubleSpacePeriodEnabled) }),
            makeBoolCell("表情候选", { service.emojiCandidatesEnabled }, { service.saveEmojiCandidates(!service.emojiCandidatesEnabled) }),
        ), cols = 3, rowHeightDp = 35, gapDp = 5)
        optAsrBase = segText("高精度"); optAsrSmallSpd = segText("轻量")
        asrModelRowView = addSegRow(subPinyin, "模型", listOf(optAsrBase, optAsrSmallSpd))
        if (!service.isAsrModelBundled(RustImeService.ASR_MODEL_BASE)) {
            asrModelRowView?.visibility = android.view.View.GONE
        }

        subMemory.setPadding(service.dp(10), service.dp(6), service.dp(10), service.dp(6))
        val memHeaderRow = LinearLayout(service.themedContext()).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
        }
        val memCell = makeBoolCell("场景记忆", { service.smartMemoryEnabled }, { service.saveSmartMemory(!service.smartMemoryEnabled) })
        val packHint = TextView(service.themedContext()).apply {
            text = "专业词包（低权重补充）"
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11f)
            setTextColor(service.themedColor(R.color.text_muted))
            gravity = android.view.Gravity.END or android.view.Gravity.CENTER_VERTICAL
            maxLines = 1
        }
        memHeaderRow.addView(memCell, LinearLayout.LayoutParams(0, android.view.ViewGroup.LayoutParams.MATCH_PARENT, 1f))
        memHeaderRow.addView(packHint, LinearLayout.LayoutParams(0, android.view.ViewGroup.LayoutParams.WRAP_CONTENT, 1.35f).apply {
            marginStart = service.dp(8)
        })
        subMemory.addView(memHeaderRow, LinearLayout.LayoutParams(
            android.view.ViewGroup.LayoutParams.MATCH_PARENT, service.dp(34),
        ))
        val packSpecs = listOf(
            "it" to "理工", "medical" to "医学", "law" to "法律", "finance" to "财经",
            "auto" to "汽车", "food" to "饮食", "idiom" to "成语", "place" to "地名",
        )
        addBoolGrid(
            subMemory,
            packSpecs.map { (id, label) ->
                makeBoolCell(label, { service.enabledDomainPacks.contains(id) }, { service.toggleDomainPack(id) })
            },
            cols = 4,
            clearPadding = false,
            rowHeightDp = 34,
            gapDp = 5,
        )
    }

    private fun bindSettingsPanel(view: View) {
        settingsGridHome = view.findViewById(R.id.settingsGridHome)
        settingsSubScroll = view.findViewById(R.id.settingsSubScroll)
        btnSettingsBack = view.findViewById(R.id.btnSettingsBack)
        subAppearance = view.findViewById(R.id.subAppearance)
        subKeys = view.findViewById(R.id.subKeys)
        subPinyin = view.findViewById(R.id.subPinyin)
        subMemory = view.findViewById(R.id.subMemory)

        buildCompactSettingsPages()

        view.findViewById<View>(R.id.tileSetAppearance).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subAppearance)
        }
        view.findViewById<View>(R.id.tileSetKeys).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subKeys)
        }
        view.findViewById<View>(R.id.tileSetPinyin).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subPinyin)
        }
        view.findViewById<View>(R.id.tileSetMore).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.openHostApp()
        }
        view.findViewById<View>(R.id.tileSetClipboard).setOnClickListener {
            service.triggerKeyHaptic(it)
            openClipboardPanel(phrases = false)
        }
        view.findViewById<View>(R.id.tileSetCommonPhrase).setOnClickListener {
            service.triggerKeyHaptic(it)
            openClipboardPanel(phrases = true)
        }
        view.findViewById<View>(R.id.tileSetMemory).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subMemory)
        }
        view.findViewById<View>(R.id.tileSetOneHand).setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandFromSettings = true
            oneHandReturnPanel = settingsReturnPanel
            btnOhBackView?.text = "返回设置"
            activePanel = ActivePanel.ONE_HAND
            renderOneHandState()
            syncUi()
        }

        optFlickPinyin.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveFlickMode(T9FlickMode.PINYIN_LETTER)
            renderSettingsState()
        }
        optFlickEnglish.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveFlickMode(T9FlickMode.DIRECT_ENGLISH)
            renderSettingsState()
        }
        optHwSpeedFast.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveHwTimeoutMs(500L)
            renderSettingsState()
        }
        optHwSpeedNormal.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveHwTimeoutMs(650L)
            renderSettingsState()
        }
        optHwSpeedSlow.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveHwTimeoutMs(900L)
            renderSettingsState()
        }
        optHeightLow.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveKbHeightLevel(0)
            renderSettingsState()
        }
        optHeightMid.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveKbHeightLevel(1)
            renderSettingsState()
        }
        optHeightHigh.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveKbHeightLevel(2)
            renderSettingsState()
        }
        optHapticOff.setOnClickListener {
            service.saveHapticLevel(0)
            renderSettingsState()
        }
        optHapticLight.setOnClickListener {
            service.saveHapticLevel(1)
            service.triggerKeyHaptic(it)
            renderSettingsState()
        }
        optHapticMedium.setOnClickListener {
            service.saveHapticLevel(2)
            service.triggerKeyHaptic(it)
            renderSettingsState()
        }
        optHapticStrong.setOnClickListener {
            service.saveHapticLevel(3)
            service.triggerKeyHaptic(it)
            renderSettingsState()
        }
        optThemeAuto.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveThemeMode(0)
        }
        optThemeDark.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveThemeMode(1)
        }
        optThemeLight.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveThemeMode(2)
        }
        optAsrBase.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveAsrModelTier(RustImeService.ASR_MODEL_BASE)
            renderSettingsState()
        }
        optAsrSmallSpd.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveAsrModelTier(RustImeService.ASR_MODEL_SMALL_SPD)
            renderSettingsState()
        }
        optFontSmall.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveFontSizeLevel(0)
            renderSettingsState()
        }
        optFontMid.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveFontSizeLevel(1)
            renderSettingsState()
        }
        optFontLarge.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveFontSizeLevel(2)
            renderSettingsState()
        }
        btnSettingsBack.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activeSettingsSub != null) {
                showSettingsHome()
            } else {
                activePanel = settingsReturnPanel
                syncUi()
            }
        }
        showSettingsHome()
        renderSettingsState()
    }

    private fun showSettingsHome() {
        activeSettingsSub = null
        if (!::settingsGridHome.isInitialized) return
        settingsGridHome.visibility = View.VISIBLE
        settingsSubScroll.visibility = View.GONE
        for (sub in listOf(subAppearance, subKeys, subPinyin, subMemory)) {
            sub.visibility = View.GONE
        }
        btnSettingsBack.visibility = View.INVISIBLE
    }

    private fun showSettingsSub(target: LinearLayout) {
        activeSettingsSub = target
        settingsGridHome.visibility = View.GONE
        settingsSubScroll.visibility = View.VISIBLE
        for (sub in listOf(subAppearance, subKeys, subPinyin, subMemory)) {
            sub.visibility = if (sub === target) View.VISIBLE else View.GONE
        }
        settingsSubScroll.scrollTo(0, 0)
        btnSettingsBack.text = "返回设置"
        btnSettingsBack.visibility = View.VISIBLE
    }

    private fun bindOneHandPanel(view: View) {
        oneHandPanel = view.findViewById(R.id.oneHandPanel)
        oneHandLeftWing = view.findViewById(R.id.oneHandLeftWing)
        oneHandRightWing = view.findViewById(R.id.oneHandRightWing)
        oneHandBodySlot = view.findViewById(R.id.oneHandBodySlot)
        val subOneHand = view.findViewById<LinearLayout>(R.id.subOneHand)
        subOneHand.removeAllViews()
        subOneHand.setPadding(service.dp(10), service.dp(6), service.dp(10), service.dp(6))
        val ohOff = segText("关闭")
        val ohOn = segText("开启")
        addSegRow(subOneHand, "单手", listOf(ohOff, ohOn))
        val ohLeft = segText("靠左")
        val ohCenter = segText("居中")
        val ohRight = segText("靠右")
        addSegRow(subOneHand, "位置", listOf(ohLeft, ohCenter, ohRight))

        optOhOn = ohOn
        optOhOff = ohOff
        optOhLeft = ohLeft
        optOhCenter = ohCenter
        optOhRight = ohRight

        ohOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandEnabled = true
            if (oneHandAlign == 1) {
                oneHandAlign = 2
            }
            saveOneHandPrefs()
            renderOneHandState()
            applyOneHandLayout()
        }
        ohOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandEnabled = false
            saveOneHandPrefs()
            renderOneHandState()
            applyOneHandLayout()
        }
        ohLeft.setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandEnabled = true
            oneHandAlign = 0
            saveOneHandPrefs()
            renderOneHandState()
            applyOneHandLayout()
        }
        ohCenter.setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandEnabled = false
            oneHandAlign = 1
            saveOneHandPrefs()
            renderOneHandState()
            applyOneHandLayout()
        }
        ohRight.setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandEnabled = true
            oneHandAlign = 2
            saveOneHandPrefs()
            renderOneHandState()
            applyOneHandLayout()
        }
        val backBtn = view.findViewById<Button>(R.id.btnOhBack)
        btnOhBackView = backBtn
        backBtn.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (oneHandFromSettings) {
                oneHandFromSettings = false
                activePanel = ActivePanel.SETTINGS
                showSettingsHome()
            } else {
                activePanel = oneHandReturnPanel
            }
            syncUi()
        }
        view.findViewById<ImageButton>(R.id.btnOhSwitchLeft).setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandAlign = 0
            saveOneHandPrefs()
            applyOneHandLayout()
            renderOneHandState()
        }
        view.findViewById<ImageButton>(R.id.btnOhSwitchRight).setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandAlign = 2
            saveOneHandPrefs()
            applyOneHandLayout()
            renderOneHandState()
        }
        val exitOneHand = View.OnClickListener {
            service.triggerKeyHaptic(it)
            oneHandEnabled = false
            saveOneHandPrefs()
            applyOneHandLayout()
            renderOneHandState()
        }
        view.findViewById<ImageButton>(R.id.btnOhExpandFromLeft).setOnClickListener(exitOneHand)
        view.findViewById<ImageButton>(R.id.btnOhExpandFromRight).setOnClickListener(exitOneHand)

        renderOneHandState()
    }

    private fun saveOneHandPrefs() {
        service.getSharedPreferences("rust_ime_settings", Context.MODE_PRIVATE)
            .edit()
            .putBoolean("one_hand_enabled", oneHandEnabled)
            .putInt("one_hand_align", oneHandAlign)
            .apply()
    }

    private fun renderOneHandState() {
        val ohOn = optOhOn ?: return
        val ohOff = optOhOff ?: return
        val ohLeft = optOhLeft ?: return
        val ohCenter = optOhCenter ?: return
        val ohRight = optOhRight ?: return
        val effAlign = if (oneHandEnabled) oneHandAlign else 1
        styleOptionRow(
            listOf(
                ohOn to oneHandEnabled,
                ohOff to !oneHandEnabled,
                ohLeft to (effAlign == 0),
                ohCenter to (effAlign == 1),
                ohRight to (effAlign == 2),
            ),
        )
    }

    internal fun applyOneHandLayout() {
        val bodySlot = oneHandBodySlot ?: return
        val isLandscape = service.resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        val utilityPanel = activePanel == ActivePanel.ONE_HAND ||
            activePanel == ActivePanel.SETTINGS ||
            activePanel == ActivePanel.KB_SWITCH ||
            activePanel == ActivePanel.CLIPBOARD ||
            activePanel == ActivePanel.EMOJI
        val activeAlign = if (oneHandEnabled && !isLandscape && !utilityPanel) oneHandAlign else 1

        val showLeftWing = activeAlign == 2
        val showRightWing = activeAlign == 0
        oneHandLeftWing.visibility = if (showLeftWing) View.VISIBLE else View.GONE
        oneHandRightWing.visibility = if (showRightWing) View.VISIBLE else View.GONE

        val bodyLp = bodySlot.layoutParams as? LinearLayout.LayoutParams
        val targetWeight = if (showLeftWing || showRightWing) 0.78f else 1.0f
        if (bodyLp != null && bodyLp.weight != targetWeight) {
            bodyLp.weight = targetWeight
            bodySlot.layoutParams = bodyLp
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun bindKbSwitchPanel(view: View) {
        val kbSwitchGrid = view.findViewById<LinearLayout>(R.id.kbSwitchGrid)
        optKbT9 = view.findViewById(R.id.optKbT9)
        optKbEn = view.findViewById(R.id.optKbEn)
        optKbHw = view.findViewById(R.id.optKbHw)
        optKbZh26 = view.findViewById(R.id.optKbZh26)
        tvOptKbT9Title = view.findViewById(R.id.tvOptKbT9Title)
        tvOptKbEnTitle = view.findViewById(R.id.tvOptKbEnTitle)
        tvOptKbHwTitle = view.findViewById(R.id.tvOptKbHwTitle)
        tvOptKbZh26Title = view.findViewById(R.id.tvOptKbZh26Title)

        val isNight = isKeyboardNight()
        val activeFill = if (isNight) {
            android.graphics.Color.rgb(58, 58, 62)
        } else {
            android.graphics.Color.rgb(245, 246, 248)
        }
        val barColor = if (isNight) {
            android.graphics.Color.rgb(214, 72, 48)
        } else {
            android.graphics.Color.rgb(200, 38, 24)
        }
        val density = service.resources.displayMetrics.density
        for (cell in listOf(optKbT9, optKbEn, optKbHw, optKbZh26)) {
            cell.background = KbSwitchCellDrawable(density, activeFill, barColor)
            cell.isClickable = false
            cell.isFocusable = false
        }

        val panels = listOf(
            ActivePanel.T9_CHINESE,
            ActivePanel.EN_QWERTY,
            ActivePanel.HANDWRITING,
            ActivePanel.QWERTY_CHINESE,
        )
        fun panelAt(v: View, x: Float, y: Float): ActivePanel? {
            if (x < 0f || x > v.width || y < 0f || y > v.height) return null
            val col = if (x < v.width * 0.5f) 0 else 1
            val row = if (y < v.height * 0.5f) 0 else 1
            return panels[row * 2 + col]
        }

        var previewPanel: ActivePanel? = null
        kbSwitchGrid.clipToOutline = true
        kbSwitchGrid.isClickable = true
        kbSwitchGrid.isFocusable = true
        kbSwitchGrid.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                android.view.MotionEvent.ACTION_DOWN -> {
                    v.parent?.requestDisallowInterceptTouchEvent(true)
                    val target = panelAt(v, event.x, event.y)
                    previewPanel = target
                    if (target != null) {
                        service.triggerKeyHaptic(v)
                        renderKbSwitchState(target)
                    }
                    true
                }
                android.view.MotionEvent.ACTION_MOVE -> {
                    val target = panelAt(v, event.x, event.y)
                    if (target != previewPanel) {
                        previewPanel = target
                        if (target != null) {
                            service.triggerKeyHaptic(v)
                            renderKbSwitchState(target)
                        } else {
                            renderKbSwitchState(baseInputPanel)
                        }
                    }
                    true
                }
                android.view.MotionEvent.ACTION_UP -> {
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    val target = panelAt(v, event.x, event.y) ?: previewPanel
                    previewPanel = null
                    when (target) {
                        ActivePanel.T9_CHINESE -> switchToChineseT9()
                        ActivePanel.EN_QWERTY -> switchToEnglish()
                        ActivePanel.HANDWRITING -> switchToHandwriting()
                        ActivePanel.QWERTY_CHINESE -> switchToChinese26()
                        else -> renderKbSwitchState(baseInputPanel)
                    }
                    v.performClick()
                    true
                }
                android.view.MotionEvent.ACTION_CANCEL -> {
                    v.parent?.requestDisallowInterceptTouchEvent(false)
                    previewPanel = null
                    renderKbSwitchState(baseInputPanel)
                    true
                }
                else -> false
            }
        }
        view.findViewById<Button>(R.id.btnKbSwitchBack).visibility = View.INVISIBLE
        renderKbSwitchState()
    }

    private fun bindEmojiPanel(view: View) {
        view.findViewById<Button>(R.id.btnEmojiBack).setOnClickListener {
            service.triggerKeyHaptic(it)
            activePanel = emojiReturnPanel
            syncUi()
        }
        service.touchGestureRouter.attachRepeatableAction(
            view.findViewById(R.id.btnEmojiBackspace),
            action = { service.deleteHostBeforeCursor() },
            chunkAction = { service.deleteHostChunkBeforeCursor() },
        )
    }

    private fun bindCandExpandPanel(view: View) {
        view.findViewById<Button>(R.id.btnCandExpandBack).setOnClickListener {
            service.triggerKeyHaptic(it)
            activePanel = candExpandReturnPanel
            syncUi()
        }
        service.touchGestureRouter.attachRepeatableAction(view.findViewById(R.id.btnCandExpandBackspace)) {
            when {
                candExpandReturnPanel == ActivePanel.HANDWRITING ||
                    service.handwritingController.isT9SurfaceHwSessionActive(candExpandReturnPanel) ->
                    service.handwritingController.performHwBackspace()
                candExpandReturnPanel == ActivePanel.EN_QWERTY -> {
                    if (!service.handleEnBackspace()) {
                        service.deleteHostBeforeCursor()
                        if (service.enWordPrefix.isNotEmpty()) {
                            service.enWordPrefix.deleteCharAt(service.enWordPrefix.length - 1)
                        }
                        service.refreshEnCandidates()
                        syncUi()
                    }
                }
                candExpandReturnPanel == ActivePanel.QWERTY_CHINESE &&
                    service.nativeIme.getState().digits.isEmpty() &&
                    service.handleZhSwypeBackspace() -> Unit
                else -> service.applyImeState(service.nativeIme.backspace())
            }
        }
    }

    private fun styleOptionRow(views: List<Pair<TextView, Boolean>>) {
        for ((tv, selected) in views) {
            tv.isSelected = selected
            tv.setTextColor(
                service.themedColor(if (selected) R.color.text_primary else R.color.text_secondary),
            )
            tv.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        }
    }

    internal fun renderSettingsState() {
        val isPinyin = service.t9FlickMode == T9FlickMode.PINYIN_LETTER
        styleOptionRow(
            listOf(
                optFlickPinyin to isPinyin,
                optFlickEnglish to !isPinyin,
                optHwSpeedFast to (service.hwTimeoutMs == 500L),
                optHwSpeedNormal to (service.hwTimeoutMs == 650L),
                optHwSpeedSlow to (service.hwTimeoutMs == 900L),
                optHeightLow to (service.kbHeightLevel == 0),
                optHeightMid to (service.kbHeightLevel == 1),
                optHeightHigh to (service.kbHeightLevel == 2),
                optHapticOff to (service.hapticLevel == 0),
                optHapticLight to (service.hapticLevel == 1),
                optHapticMedium to (service.hapticLevel == 2),
                optHapticStrong to (service.hapticLevel == 3),
                optThemeAuto to (service.themeMode == 0),
                optThemeDark to (service.themeMode == 1),
                optThemeLight to (service.themeMode == 2),
                optAsrBase to (service.asrModelTier == RustImeService.ASR_MODEL_BASE),
                optAsrSmallSpd to (service.asrModelTier == RustImeService.ASR_MODEL_SMALL_SPD),
                optFontSmall to (service.fontSizeLevel == 0),
                optFontMid to (service.fontSizeLevel == 1),
                optFontLarge to (service.fontSizeLevel == 2),
            ),
        )
        val isNight = isKeyboardNight()
        val dotOnCol = if (isNight) android.graphics.Color.rgb(214, 72, 48) else android.graphics.Color.rgb(200, 38, 24)
        val dotOffCol = if (isNight) android.graphics.Color.argb(0x40, 255, 255, 255) else android.graphics.Color.argb(0x30, 0, 0, 0)
        val hairlineCol = service.themedColor(R.color.kb_hairline)
        for (cell in boolCells) {
            val on = cell.isOn()
            val dotBg = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.OVAL
                setColor(if (on) dotOnCol else dotOffCol)
            }
            cell.dot.background = dotBg
            cell.label.setTextColor(service.themedColor(if (on) R.color.text_primary else R.color.text_secondary))
            cell.label.typeface = if (on) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            val cellFill = if (isNight) {
                if (on) android.graphics.Color.rgb(58, 58, 62) else android.graphics.Color.argb(0x32, 0, 0, 0)
            } else {
                if (on) android.graphics.Color.rgb(245, 246, 248) else android.graphics.Color.argb(0x6E, 255, 255, 255)
            }
            cell.root.background = hostRounded(
                cellFill,
                service.dp(6).toFloat(),
                hairlineCol,
                maxOf(1, service.dp(1)),
            )
        }
        updateSpacebarIcons()
    }

    internal fun updateSpacebarIcons() {
        val iconRes = if (service.voiceInputEnabled) {
            R.drawable.ic_spacebar_mic
        } else {
            R.drawable.ic_spacebar
        }
        if (iconRes == lastSpacebarIconRes) return
        lastSpacebarIconRes = iconRes
        val desc = if (service.voiceInputEnabled) "空格，长按语音输入" else "空格"
        btnT9Space?.apply {
            setImageResource(iconRes)
            contentDescription = desc
        }
        if (::btnEnSpace.isInitialized) {
            btnEnSpace.setImageResource(iconRes)
            btnEnSpace.contentDescription = desc
        }
        service.handwritingController.btnHwSpace?.apply {
            setImageResource(iconRes)
            contentDescription = desc
        }
    }

    private fun renderKbSwitchState(highlightedPanel: ActivePanel = baseInputPanel) {
        val rows = listOf(
            Triple(optKbT9, tvOptKbT9Title, highlightedPanel == ActivePanel.T9_CHINESE),
            Triple(optKbEn, tvOptKbEnTitle, highlightedPanel == ActivePanel.EN_QWERTY),
            Triple(optKbHw, tvOptKbHwTitle, highlightedPanel == ActivePanel.HANDWRITING),
            Triple(optKbZh26, tvOptKbZh26Title, highlightedPanel == ActivePanel.QWERTY_CHINESE),
        )
        for ((row, title, active) in rows) {
            row.isSelected = active
            title.setTextColor(
                service.themedColor(if (active) R.color.text_primary else R.color.text_secondary),
            )
            title.typeface = if (active) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        }
    }

    internal fun isChinesePinyinPanel(panel: ActivePanel): Boolean =
        panel == ActivePanel.T9_CHINESE || panel == ActivePanel.QWERTY_CHINESE

    internal fun switchToPreferredChinese() {
        if (preferredChinesePanel == ActivePanel.QWERTY_CHINESE) {
            switchToChinese26()
        } else {
            switchToChineseT9()
        }
    }

    internal fun switchToEnglish() {
        service.handwritingController.resetHandwritingSession(clearComposing = true)
        service.handwritingController.unloadHandwritingModel()
        service.clearEnSwypeState()
        service.confirmPendingZhSwype()
        if (::enSwypeOverlay.isInitialized) enSwypeOverlay.cancelTrail()
        shiftState = ShiftState.LOWER
        service.enWordPrefix.clear()
        service.enCandidates = emptyList()
        service.nativeIme.setMode(NativeIme.MODE_ENGLISH_QWERTY)
        baseInputPanel = ActivePanel.EN_QWERTY
        lastNonHwBasePanel = ActivePanel.EN_QWERTY
        activePanel = ActivePanel.EN_QWERTY
        service.lastEnSpaceTapMs = 0L
        service.enAutoShifted = false
        service.updateEnAutoCapIfNeeded()
        updateEnglishKeyLabels()
        syncUi()
    }

    internal fun switchToChineseT9() {
        service.handwritingController.resetHandwritingSession(clearComposing = true)
        service.handwritingController.unloadHandwritingModel()
        service.clearEnSwypeState()
        service.confirmPendingZhSwype()
        if (::enSwypeOverlay.isInitialized) enSwypeOverlay.cancelTrail()
        service.savePreferredChinesePanel(ActivePanel.T9_CHINESE)
        service.enWordPrefix.clear()
        service.enCandidates = emptyList()
        service.nativeIme.setMode(NativeIme.MODE_CHINESE_T9)
        baseInputPanel = ActivePanel.T9_CHINESE
        lastNonHwBasePanel = ActivePanel.T9_CHINESE
        activePanel = ActivePanel.T9_CHINESE
        syncUi()
    }

    internal fun switchToChinese26() {
        service.handwritingController.resetHandwritingSession(clearComposing = true)
        service.handwritingController.unloadHandwritingModel()
        service.clearEnSwypeState()
        service.confirmPendingZhSwype()
        if (::enSwypeOverlay.isInitialized) enSwypeOverlay.cancelTrail()
        service.savePreferredChinesePanel(ActivePanel.QWERTY_CHINESE)
        shiftState = ShiftState.LOWER
        service.enWordPrefix.clear()
        service.enCandidates = emptyList()
        service.nativeIme.setMode(NativeIme.MODE_CHINESE_T9)
        baseInputPanel = ActivePanel.QWERTY_CHINESE
        lastNonHwBasePanel = ActivePanel.QWERTY_CHINESE
        activePanel = ActivePanel.QWERTY_CHINESE
        updateEnglishKeyLabels()
        syncUi()
    }

    internal fun switchToHandwriting() {
        service.clearEnSwypeState()
        service.confirmPendingZhSwype()
        if (::enSwypeOverlay.isInitialized) enSwypeOverlay.cancelTrail()
        service.enWordPrefix.clear()
        service.enCandidates = emptyList()
        service.nativeIme.clear()
        service.nativeIme.clearAssociations()
        service.handwritingController.resetHandwritingSession(clearComposing = true)
        baseInputPanel = ActivePanel.HANDWRITING
        activePanel = ActivePanel.HANDWRITING
        service.handwritingController.ensureHandwritingModelLoaded(showHint = true)
        syncUi()
    }

    internal fun openSym4x4(returnTo: ActivePanel) {
        symReturnPanel = returnTo
        activePanel = ActivePanel.SYM_4X4
        service.candidateRenderer.renderSymCategories()
        service.candidateRenderer.renderSymGrid()
        syncUi()
    }

    private fun updateSymLockButton() {
        btnSym4x4Lock.isSelected = symLocked
        btnSym4x4Lock.setImageResource(
            if (symLocked) R.drawable.ic_lock_closed else R.drawable.ic_lock_open,
        )
    }

    private fun updateEnSymPanelLabels() {
        val zh = enSymReturnPanel == ActivePanel.QWERTY_CHINESE
        for (btn in enSymSymbolButtons) {
            btn.text = QuickSymbols.enSymDisplay(btn.tag.toString(), zh)
        }
        btnEnSymLangTextUpdate(zh)
    }

    private fun btnEnSymLangTextUpdate(zh: Boolean) {
        val v = enSymRootView ?: return
        v.findViewById<Button>(R.id.btnEnSymComma)?.text = if (zh) "，" else ","
        v.findViewById<Button>(R.id.btnEnSymPeriod)?.text = if (zh) "。" else "."
    }

    internal fun updateEnglishKeyLabels() {
        val isZh26 = activePanel == ActivePanel.QWERTY_CHINESE
        val upper = !isZh26 && shiftState != ShiftState.LOWER
        val hintColor = service.themedColor(R.color.text_muted)
        val mainColor = service.themedColor(R.color.text_primary)
        for (btn in enLetterButtons) {
            val base = btn.tag as String
            val main = if (upper) base.uppercase() else base.lowercase()
            btn.maxLines = 2
            btn.setLineSpacing(0f, 0.84f)
            btn.text = QuickSymbols.keyCapLabel(main, QuickSymbols.hintFor(base.first()), hintColor, mainColor)
        }
        btnEnShift.setImageResource(
            when {
                isZh26 -> R.drawable.ic_shift
                shiftState == ShiftState.LOWER -> R.drawable.ic_shift
                shiftState == ShiftState.SHIFT_ONCE -> R.drawable.ic_shift_active
                else -> R.drawable.ic_caps_lock
            },
        )
        btnEnShift.isSelected = !isZh26 && shiftState != ShiftState.LOWER
        btnEnShift.alpha = if (isZh26) 0.45f else 1.0f
    }

    internal fun applyFontScale() {
        val scale = service.fontScale()
        for (btn in t9DigitButtons) {
            btn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f * scale)
        }
        for (btn in enLetterButtons) {
            btn.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 18f * scale)
        }
    }

    internal fun currentKeyboardHeightPx(): Int =
        keyboardPanelHeightPx(service.resources, service.kbHeightLevel)

    /** Height in px so that exactly 4 sidebar items (+3 hairlines) always fit the left well. */
    internal fun sidebarItemHeightPx(): Int {
        val panelPx = currentKeyboardHeightPx()
        // Panel: paddingTop 4dp, top row = 3/4 of the rest, well margin 2.5dp*2 = 5dp.
        val wellPx = (panelPx - service.dp(4)) * 0.75f - service.dp(5)
        return ((wellPx - service.dp(3)) / 4f).toInt().coerceAtLeast(service.dp(20))
    }

    internal fun applyKeyboardHeight() {
        if (!service.hasRootView()) return
        val px = currentKeyboardHeightPx()
        val panels = listOf(
            t9Panel,
            numPanel,
            enPanel,
            enSymPanel,
            sym4x4Panel,
            clipboardPanel,
            settingsPanel,
            kbSwitchPanel,
            hwPanel,
            candExpandPanel,
            oneHandPanel,
            emojiPanel,
        )
        for (panel in panels) {
            val lp = panel.layoutParams ?: continue
            if (lp.height != px) {
                lp.height = px
                panel.layoutParams = lp
            }
        }
        applyKeyGridLayout()
    }

    private var lastNumPanelVisible = false

    internal fun applyKeyGridLayout() {
        if (!::t9Panel.isInitialized || !::numPanel.isInitialized) return
        val prefs = service.getSharedPreferences(KeyCustom.PREFS_NAME, Context.MODE_PRIVATE)

        fun wOf(key: String) = KeyCustom.getGridInt(prefs, key)
        fun setW(v: View?, weight: Int) {
            v ?: return
            val lp = v.layoutParams as? LinearLayout.LayoutParams ?: return
            if (lp.width != 0 || lp.weight != weight.toFloat()) {
                lp.width = 0
                lp.weight = weight.toFloat()
                v.layoutParams = lp
            }
        }
        fun setHWeight(v: View?, weight: Int) {
            v ?: return
            val lp = v.layoutParams as? LinearLayout.LayoutParams ?: return
            if (lp.height != 0 || lp.weight != weight.toFloat()) {
                lp.height = 0
                lp.weight = weight.toFloat()
                v.layoutParams = lp
            }
        }
        fun setDpWidth(v: View?, units: Int) {
            v ?: return
            val target = service.dp(units * KeyCustom.WIDTH_UNIT_DP)
            val lp = v.layoutParams ?: return
            if (lp.width != target) {
                lp.width = target
                v.layoutParams = lp
            }
        }

        val t9Top = wOf("t9_top_h")
        setHWeight(t9Panel.getChildAt(0), t9Top)
        setHWeight(t9Panel.getChildAt(1), KeyCustom.TOP_ROW_TOTAL - t9Top)
        setDpWidth(t9Panel.findViewById<View>(R.id.syllableContainer)?.parent as? View, wOf("t9_sb_w"))
        setDpWidth(t9Panel.findViewById<View>(R.id.btnT9Clear)?.parent as? View, wOf("t9_rc_w"))
        setHWeight(t9Panel.findViewById<View>(R.id.btnT9Backspace), wOf("t9_bs_h"))
        setHWeight(t9Panel.findViewById<View>(R.id.btnT9Clear), KeyCustom.T9_RIGHT_H_TOTAL - wOf("t9_bs_h"))
        setDpWidth(t9Panel.findViewById<View>(R.id.btnT9Sym), wOf("t9_bot_sym_w"))
        val tlf = wOf("t9_lf_w")
        val trf = wOf("t9_rf_w")
        setW(t9Panel.findViewById<View>(R.id.btnT9Num), tlf)
        setW(t9Panel.findViewById<View>(R.id.btnT9Space), KeyCustom.T9_BOTTOM_TOTAL - tlf - trf)
        setW(t9Panel.findViewById<View>(R.id.btnT9Lang), trf)
        setDpWidth(t9Panel.findViewById<View>(R.id.btnT9Enter)?.parent as? View, wOf("t9_bot_enter_w"))

        val nTop = wOf("num_top_h")
        setHWeight(numPanel.getChildAt(0), nTop)
        setHWeight(numPanel.getChildAt(1), KeyCustom.TOP_ROW_TOTAL - nTop)
        setDpWidth(numPanel.findViewById<View>(R.id.mathSymbolContainer)?.parent as? View, wOf("num_sb_w"))
        setDpWidth(numPanel.findViewById<View>(R.id.btnNumBackspace)?.parent as? View, wOf("num_rc_w"))
        setHWeight(numPanel.findViewById<View>(R.id.btnNumBackspace), wOf("num_bs_h"))
        setHWeight(numPanel.findViewById<View>(R.id.btnNumDot), KeyCustom.T9_RIGHT_H_TOTAL - wOf("num_bs_h"))
        setDpWidth(numPanel.findViewById<View>(R.id.btnNumSym), wOf("num_bot_sym_w"))
        val nlf = wOf("num_lf_w")
        val nrf = wOf("num_rf_w")
        setW(numPanel.findViewById<View>(R.id.btnNumBack), nlf)
        setW(numPanel.findViewById<View>(R.id.btnNumZero), KeyCustom.T9_BOTTOM_TOTAL - nlf - nrf)
        setW(numPanel.findViewById<View>(R.id.btnNumSpace), nrf)
        setDpWidth(numPanel.findViewById<View>(R.id.btnNumEnter)?.parent as? View, wOf("num_bot_enter_w"))
    }

    internal fun updateEnterActionIcons(info: EditorInfo?) {
        val imeOptions = info?.imeOptions ?: 0
        val noEnterAction = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        val actionId = if (noEnterAction) {
            EditorInfo.IME_ACTION_NONE
        } else {
            imeOptions and EditorInfo.IME_MASK_ACTION
        }
        val iconRes = when (actionId) {
            EditorInfo.IME_ACTION_SEARCH -> R.drawable.ic_search
            EditorInfo.IME_ACTION_SEND -> R.drawable.ic_send
            EditorInfo.IME_ACTION_NEXT, EditorInfo.IME_ACTION_GO -> R.drawable.ic_next
            EditorInfo.IME_ACTION_DONE -> R.drawable.ic_done
            else -> R.drawable.ic_return
        }
        btnT9Enter?.setImageResource(iconRes)
        btnNumEnter?.setImageResource(iconRes)
        btnEnEnter?.setImageResource(iconRes)
        btnEnSymEnter?.setImageResource(iconRes)
        service.handwritingController.btnHwEnter?.setImageResource(iconRes)
    }

    internal fun onStartInputResetPanel(info: EditorInfo?) {
        if (activePanel == ActivePanel.SYM_4X4 ||
            activePanel == ActivePanel.CLIPBOARD ||
            activePanel == ActivePanel.SETTINGS ||
            activePanel == ActivePanel.KB_SWITCH ||
            activePanel == ActivePanel.EN_SYM ||
            activePanel == ActivePanel.NUM_PAD ||
            activePanel == ActivePanel.CAND_EXPAND ||
            activePanel == ActivePanel.ONE_HAND ||
            activePanel == ActivePanel.EMOJI
        ) {
            if (activePanel == ActivePanel.CLIPBOARD) clearClipSelection()
            activePanel = baseInputPanel
        }
        if (isNumericInputType(info)) {
            numReturnPanel = baseInputPanel
            activePanel = ActivePanel.NUM_PAD
        } else if (activePanel == ActivePanel.HANDWRITING) {
            service.handwritingController.ensureHandwritingModelLoaded(showHint = true)
        }
    }

    private fun isNumericInputType(info: EditorInfo?): Boolean {
        if (info == null) return false
        val inputClass = info.inputType and InputType.TYPE_MASK_CLASS
        return inputClass == InputType.TYPE_CLASS_NUMBER ||
            inputClass == InputType.TYPE_CLASS_PHONE ||
            inputClass == InputType.TYPE_CLASS_DATETIME
    }

    internal fun syncUi(providedState: ImeState? = null) {
        if (!service.hasRootView()) return

        val imeState = providedState ?: service.nativeIme.cachedState ?: service.nativeIme.getState()
        val hw = service.handwritingController
        var effectivePanel =
            if (activePanel == ActivePanel.CAND_EXPAND) candExpandReturnPanel else activePanel
        val hasT9Hw = effectivePanel == ActivePanel.T9_CHINESE &&
            service.t9SurfaceHwEnabled &&
            imeState.digits.isEmpty() &&
            (hw.hwCandidates.isNotEmpty() || hw.hwReplacementCandidates.isNotEmpty())
        val hasZhSwypeCandidates = effectivePanel == ActivePanel.QWERTY_CHINESE &&
            imeState.digits.isEmpty() &&
            service.zhSwypeCandidates.isNotEmpty()
        val hasItemsForPanel = when (effectivePanel) {
            ActivePanel.T9_CHINESE -> imeState.digits.isNotEmpty() || imeState.associations.isNotEmpty() || hasT9Hw
            ActivePanel.QWERTY_CHINESE -> imeState.digits.isNotEmpty() || hasZhSwypeCandidates || imeState.associations.isNotEmpty()
            ActivePanel.HANDWRITING -> hw.hwCandidates.isNotEmpty() || hw.hwReplacementCandidates.isNotEmpty()
            ActivePanel.EN_QWERTY -> service.enCandidates.isNotEmpty()
            else -> false
        }
        if (activePanel == ActivePanel.CAND_EXPAND && !hasItemsForPanel) {
            activePanel = candExpandReturnPanel
            effectivePanel = activePanel
        }

        val isComposingT9 = isChinesePinyinPanel(effectivePanel) && imeState.digits.isNotEmpty()
        val hasHwCandidates = (
            effectivePanel == ActivePanel.HANDWRITING &&
                (hw.hwCandidates.isNotEmpty() || hw.hwReplacementCandidates.isNotEmpty())
            ) || (
            effectivePanel == ActivePanel.T9_CHINESE &&
                service.t9SurfaceHwEnabled &&
                imeState.digits.isEmpty() &&
                (hw.hwCandidates.isNotEmpty() || hw.hwReplacementCandidates.isNotEmpty())
            )
        val hasAssociations = isChinesePinyinPanel(effectivePanel) &&
            imeState.digits.isEmpty() &&
            !hasHwCandidates &&
            !hasZhSwypeCandidates &&
            imeState.associations.isNotEmpty()
        val hasEnCandidates = effectivePanel == ActivePanel.EN_QWERTY && service.enCandidates.isNotEmpty()
        val showCandidateRow = isComposingT9 || hasAssociations || hasHwCandidates || hasZhSwypeCandidates || hasEnCandidates
        val inClipboard = activePanel == ActivePanel.CLIPBOARD
        val showInlineRow = !inClipboard && !showCandidateRow &&
            service.hasInlineSuggestions &&
            activePanel != ActivePanel.SETTINGS &&
            activePanel != ActivePanel.KB_SWITCH &&
            activePanel != ActivePanel.ONE_HAND &&
            activePanel != ActivePanel.EMOJI
        val quickPasteText = if (!showCandidateRow &&
            !showInlineRow &&
            service.dynamicHitboxEnabled &&
            activePanel != ActivePanel.SETTINGS &&
            activePanel != ActivePanel.KB_SWITCH &&
            activePanel != ActivePanel.CLIPBOARD &&
            activePanel != ActivePanel.ONE_HAND &&
            activePanel != ActivePanel.EMOJI
        ) {
            service.clipboardStore.getQuickPasteCandidate()
        } else {
            null
        }
        val showQuickPasteRow = !quickPasteText.isNullOrEmpty()
        service.repeatHandler.removeCallbacks(quickPasteExpireRunnable)
        if (showQuickPasteRow) {
            tvQuickPaste.text = quickPasteText!!.replace('\n', ' ').trim()
            val remMs = service.clipboardStore.quickPasteRemainingMs()
            if (remMs > 0L) {
                service.repeatHandler.postDelayed(quickPasteExpireRunnable, remMs + 50L)
            }
        }

        t9Panel.visibility = if (activePanel == ActivePanel.T9_CHINESE) View.VISIBLE else View.GONE
        numPanel.visibility = if (activePanel == ActivePanel.NUM_PAD) View.VISIBLE else View.GONE
        val numVisibleNow = activePanel == ActivePanel.NUM_PAD
        if (numVisibleNow && !lastNumPanelVisible) {
            service.candidateRenderer.populateMathSidebar()
        }
        lastNumPanelVisible = numVisibleNow
        enPanel.visibility = if (activePanel == ActivePanel.EN_QWERTY || activePanel == ActivePanel.QWERTY_CHINESE) {
            View.VISIBLE
        } else {
            View.GONE
        }
        if (activePanel == ActivePanel.QWERTY_CHINESE || activePanel == ActivePanel.EN_QWERTY) {
            val isZh26 = activePanel == ActivePanel.QWERTY_CHINESE
            btnEnComma.text = if (isZh26) "，" else ","
            btnEnPeriod.text = if (isZh26) "。" else "."
            updateEnglishKeyLabels()
        }
        updateSpacebarIcons()
        enSymPanel.visibility = if (activePanel == ActivePanel.EN_SYM) View.VISIBLE else View.GONE
        if (activePanel == ActivePanel.EN_SYM) updateEnSymPanelLabels()
        if (activePanel != ActivePanel.EN_QWERTY && activePanel != ActivePanel.QWERTY_CHINESE) {
            service.touchGestureRouter.dismissQuickMenu()
        }
        sym4x4Panel.visibility = if (activePanel == ActivePanel.SYM_4X4) View.VISIBLE else View.GONE
        clipboardPanel.visibility = if (inClipboard) View.VISIBLE else View.GONE
        if (!inClipboard && (clipboardPanel.translationY != 0f || clipboardPanel.alpha != 1f)) {
            clipboardPanel.animate().cancel()
            clipboardPanel.translationY = 0f
            clipboardPanel.alpha = 1f
        }
        settingsPanel.visibility = if (activePanel == ActivePanel.SETTINGS) View.VISIBLE else View.GONE
        kbSwitchPanel.visibility = if (activePanel == ActivePanel.KB_SWITCH) View.VISIBLE else View.GONE
        hwPanel.visibility = if (activePanel == ActivePanel.HANDWRITING) View.VISIBLE else View.GONE
        candExpandPanel.visibility = if (activePanel == ActivePanel.CAND_EXPAND) View.VISIBLE else View.GONE
        oneHandPanel.visibility = if (activePanel == ActivePanel.ONE_HAND) View.VISIBLE else View.GONE
        emojiPanel.visibility = if (activePanel == ActivePanel.EMOJI) View.VISIBLE else View.GONE
        applyOneHandLayout()

        idleToolbar.visibility = if (!inClipboard && !showCandidateRow && !showInlineRow && !showQuickPasteRow) View.VISIBLE else View.GONE
        quickPasteRow.visibility = if (!inClipboard && showQuickPasteRow) View.VISIBLE else View.GONE
        inlineSuggestionRow.visibility = if (showInlineRow) View.VISIBLE else View.GONE
        candidateRow.visibility = if (!inClipboard && showCandidateRow) View.VISIBLE else View.GONE
        divStripExpand.visibility = if (!inClipboard && showCandidateRow) View.VISIBLE else View.GONE
        btnStripExpand.visibility = if (!inClipboard && showCandidateRow) View.VISIBLE else View.GONE
        clipHeaderBar.visibility = if (inClipboard) View.VISIBLE else View.GONE
        val expandIconRes = if (activePanel == ActivePanel.CAND_EXPAND) {
            R.drawable.ic_expand_less
        } else {
            R.drawable.ic_chevron_right
        }
        if (expandIconRes != lastExpandIconRes) {
            lastExpandIconRes = expandIconRes
            btnStripExpand.setImageResource(expandIconRes)
        }

        btnBarKeyboard.isSelected = activePanel == ActivePanel.KB_SWITCH
        btnBarClipboard.isSelected = activePanel == ActivePanel.CLIPBOARD
        btnBarSettings.isSelected = activePanel == ActivePanel.SETTINGS
        btnBarEmoji.isSelected = activePanel == ActivePanel.EMOJI
        btnBarOneHand.isSelected = activePanel == ActivePanel.ONE_HAND || oneHandEnabled

        when (activePanel) {
            ActivePanel.T9_CHINESE, ActivePanel.QWERTY_CHINESE ->
                service.candidateRenderer.renderT9CandidatesAndSidebar(imeState)
            ActivePanel.HANDWRITING -> service.candidateRenderer.renderHandwritingCandidates()
            ActivePanel.EN_QWERTY -> if (hasEnCandidates) {
                service.candidateRenderer.renderEnCandidates()
            } else {
                service.candidateRenderer.clearCandidateStrip()
            }
            ActivePanel.CAND_EXPAND -> {
                when (candExpandReturnPanel) {
                    ActivePanel.HANDWRITING -> service.candidateRenderer.renderHandwritingCandidates()
                    ActivePanel.EN_QWERTY -> service.candidateRenderer.renderEnCandidates()
                    else -> service.candidateRenderer.renderT9CandidatesAndSidebar(imeState)
                }
                service.candidateRenderer.renderExpandedCandidates(imeState)
            }
            else -> Unit
        }
    }

    companion object {
        private const val PITCH_MM_COMPACT = 8.58f
        private const val PITCH_MM_STANDARD = 9.48f
        private const val PITCH_MM_HIGH = 11.06f

        internal fun keyboardPanelHeightPx(res: android.content.res.Resources, level: Int): Int {
            val dm = res.displayMetrics
            if (res.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE) {
                return TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, 142f, dm).toInt()
            }
            val ydpi = if (dm.ydpi > 0f) dm.ydpi else dm.density * 160f
            val pitchMm = when (level.coerceIn(0, 2)) {
                0 -> PITCH_MM_COMPACT
                2 -> PITCH_MM_HIGH
                else -> PITCH_MM_STANDARD
            }
            val pitchPx = pitchMm * (ydpi / 25.4f)
            val padTopPx = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, 4f, dm)
            return Math.round(pitchPx * 4f + padTopPx).coerceAtLeast(1)
        }

        internal fun keyboardPanelUnits360(res: android.content.res.Resources, level: Int): Int {
            val px = keyboardPanelHeightPx(res, level)
            val widthPx = res.displayMetrics.widthPixels.toFloat().coerceAtLeast(1f)
            return Math.round(px * 360f / widthPx).coerceAtLeast(1)
        }
    }
}
