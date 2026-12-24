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
    private lateinit var optFlickPinyin: LinearLayout
    private lateinit var optFlickEnglish: LinearLayout
    private lateinit var tvOptFlickPinyinTitle: TextView
    private lateinit var tvOptFlickEnglishTitle: TextView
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
    private lateinit var optFuzzyOn: TextView
    private lateinit var optFuzzyOff: TextView
    private lateinit var optEnSwypeOn: TextView
    private lateinit var optEnSwypeOff: TextView
    private lateinit var optZhSwypeOn: TextView
    private lateinit var optZhSwypeOff: TextView
    private lateinit var optEmojiCandOn: TextView
    private lateinit var optEmojiCandOff: TextView
    private lateinit var optVoiceOn: TextView
    private lateinit var optVoiceOff: TextView
    private lateinit var optT9HwOn: TextView
    private lateinit var optT9HwOff: TextView
    private lateinit var optThemeAuto: TextView
    private lateinit var optThemeDark: TextView
    private lateinit var optThemeLight: TextView
    private lateinit var optSmartMemOn: TextView
    private lateinit var optSmartMemOff: TextView
    private lateinit var optAsrBase: TextView
    private lateinit var optAsrSmallSpd: TextView
    private lateinit var optFontSmall: TextView
    private lateinit var optFontMid: TextView
    private lateinit var optFontLarge: TextView
    private lateinit var optEnAutoCapOn: TextView
    private lateinit var optEnAutoCapOff: TextView
    private lateinit var optEnSpellOn: TextView
    private lateinit var optEnSpellOff: TextView
    private lateinit var optDoubleSpaceOn: TextView
    private lateinit var optDoubleSpaceOff: TextView
    private lateinit var settingsGridHome: LinearLayout
    private lateinit var settingsSubScroll: View
    private lateinit var btnSettingsBack: Button
    private lateinit var subAppearance: LinearLayout
    private lateinit var subKeys: LinearLayout
    private lateinit var subPinyin: LinearLayout
    private lateinit var subEnglish: LinearLayout
    private lateinit var subCand: LinearLayout
    private lateinit var subVoice: LinearLayout
    private lateinit var subMemory: LinearLayout
    private var activeSettingsSub: LinearLayout? = null
    private val domainPackViews = mutableListOf<Pair<String, TextView>>()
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
    internal var clipReturnPanel = ActivePanel.T9_CHINESE
    internal var settingsReturnPanel = ActivePanel.T9_CHINESE
    internal var kbSwitchReturnPanel = ActivePanel.T9_CHINESE
    internal var candExpandReturnPanel = ActivePanel.T9_CHINESE
    internal var oneHandReturnPanel = ActivePanel.T9_CHINESE
    internal var emojiReturnPanel = ActivePanel.T9_CHINESE
    internal var oneHandEnabled = false
    internal var oneHandAlign = 1 // 0=left, 1=center, 2=right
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
    }

    private fun bindTopBar(view: View) {
        idleToolbar = view.findViewById(R.id.idleToolbar)
        btnBarKeyboard = view.findViewById(R.id.btnBarKeyboard)
        btnBarClipboard = view.findViewById(R.id.btnBarClipboard)
        btnBarSettings = view.findViewById(R.id.btnBarSettings)
        btnBarEmoji = view.findViewById(R.id.btnBarEmoji)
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
                activePanel = clipReturnPanel
                syncUi()
            } else {
                clipReturnPanel = currentBaseOrUtilityReturn()
                service.handwritingController.commitPendingHwBeforeSwitch()
                service.clipboardStore.syncLatestClip()
                activePanel = ActivePanel.CLIPBOARD
                service.candidateRenderer.renderClipboardItems()
                syncUi()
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
        btnBarHide = view.findViewById(R.id.btnBarHide)
        btnBarHide.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.requestHideSelf(0)
        }
        btnBarOneHand = view.findViewById(R.id.btnBarOneHand)
        btnBarOneHand.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (activePanel == ActivePanel.ONE_HAND) {
                activePanel = oneHandReturnPanel
                syncUi()
            } else {
                oneHandReturnPanel = currentBaseOrUtilityReturn()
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
            if (activePanel == ActivePanel.QWERTY_CHINESE) {
                openSym4x4(ActivePanel.QWERTY_CHINESE)
            } else {
                activePanel = ActivePanel.EN_SYM
                syncUi()
            }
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
        val row1 = view.findViewById<LinearLayout>(R.id.enSymRow1)
        val row2 = view.findViewById<LinearLayout>(R.id.enSymRow2)
        val row3 = view.findViewById<LinearLayout>(R.id.enSymRow3)
        val symbolKeys = service.touchGestureRouter.collectTaggedButtons(row1) +
            service.touchGestureRouter.collectTaggedButtons(row2) +
            service.touchGestureRouter.collectTaggedButtons(row3)
        for (btn in symbolKeys) {
            val sym = btn.tag.toString()
            btn.setOnClickListener {
                service.commitSmartSymbol(sym, recordUsage = true)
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
            activePanel = ActivePanel.EN_QWERTY
            baseInputPanel = ActivePanel.EN_QWERTY
            syncUi()
        }
        view.findViewById<Button>(R.id.btnEnSymComma).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.currentInputConnection?.commitText(",", 1)
        }
        service.touchGestureRouter.attachSpacebarTrackpad(
            view.findViewById(R.id.btnEnSymSpace),
            voiceEnabled = false,
        ) {
            service.currentInputConnection?.commitText(" ", 1)
        }
        view.findViewById<Button>(R.id.btnEnSymPeriod).setOnClickListener {
            service.triggerKeyHaptic(it)
            service.currentInputConnection?.commitText(".", 1)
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

    private fun bindClipboardPanel(view: View) {
        view.findViewById<Button>(R.id.btnClipBack).setOnClickListener {
            activePanel = clipReturnPanel
            syncUi()
        }
        view.findViewById<Button>(R.id.btnClipClear).setOnClickListener {
            service.clipboardStore.clearUnpinned()
            service.candidateRenderer.renderClipboardItems()
        }
    }

    private fun bindSettingsPanel(view: View) {
        optFlickPinyin = view.findViewById(R.id.optFlickPinyin)
        optFlickEnglish = view.findViewById(R.id.optFlickEnglish)
        tvOptFlickPinyinTitle = view.findViewById(R.id.tvOptFlickPinyinTitle)
        tvOptFlickEnglishTitle = view.findViewById(R.id.tvOptFlickEnglishTitle)
        optHwSpeedFast = view.findViewById(R.id.optHwSpeedFast)
        optHwSpeedNormal = view.findViewById(R.id.optHwSpeedNormal)
        optHwSpeedSlow = view.findViewById(R.id.optHwSpeedSlow)
        optHeightLow = view.findViewById(R.id.optHeightLow)
        optHeightMid = view.findViewById(R.id.optHeightMid)
        optHeightHigh = view.findViewById(R.id.optHeightHigh)
        optHapticOff = view.findViewById(R.id.optHapticOff)
        optHapticLight = view.findViewById(R.id.optHapticLight)
        optHapticMedium = view.findViewById(R.id.optHapticMedium)
        optHapticStrong = view.findViewById(R.id.optHapticStrong)
        optFuzzyOn = view.findViewById(R.id.optFuzzyOn)
        optFuzzyOff = view.findViewById(R.id.optFuzzyOff)
        optEnSwypeOn = view.findViewById(R.id.optEnSwypeOn)
        optEnSwypeOff = view.findViewById(R.id.optEnSwypeOff)
        optZhSwypeOn = view.findViewById(R.id.optZhSwypeOn)
        optZhSwypeOff = view.findViewById(R.id.optZhSwypeOff)
        optEmojiCandOn = view.findViewById(R.id.optEmojiCandOn)
        optEmojiCandOff = view.findViewById(R.id.optEmojiCandOff)
        optVoiceOn = view.findViewById(R.id.optVoiceOn)
        optVoiceOff = view.findViewById(R.id.optVoiceOff)
        optT9HwOn = view.findViewById(R.id.optT9HwOn)
        optT9HwOff = view.findViewById(R.id.optT9HwOff)
        optThemeAuto = view.findViewById(R.id.optThemeAuto)
        optThemeDark = view.findViewById(R.id.optThemeDark)
        optThemeLight = view.findViewById(R.id.optThemeLight)
        optSmartMemOn = view.findViewById(R.id.optSmartMemOn)
        optSmartMemOff = view.findViewById(R.id.optSmartMemOff)
        optAsrBase = view.findViewById(R.id.optAsrBase)
        optAsrSmallSpd = view.findViewById(R.id.optAsrSmallSpd)
        if (!service.isAsrModelBundled(RustImeService.ASR_MODEL_BASE)) {
            val row = optAsrBase.parent as? android.view.ViewGroup
            row?.visibility = android.view.View.GONE
            (row?.parent as? android.view.ViewGroup)?.let { parent ->
                val idx = parent.indexOfChild(row)
                if (idx > 0) parent.getChildAt(idx - 1).visibility = android.view.View.GONE
                if (idx > 1) parent.getChildAt(idx - 2).visibility = android.view.View.GONE
            }
        }
        optFontSmall = view.findViewById(R.id.optFontSmall)
        optFontMid = view.findViewById(R.id.optFontMid)
        optFontLarge = view.findViewById(R.id.optFontLarge)
        optEnAutoCapOn = view.findViewById(R.id.optEnAutoCapOn)
        optEnAutoCapOff = view.findViewById(R.id.optEnAutoCapOff)
        optEnSpellOn = view.findViewById(R.id.optEnSpellOn)
        optEnSpellOff = view.findViewById(R.id.optEnSpellOff)
        optDoubleSpaceOn = view.findViewById(R.id.optDoubleSpaceOn)
        optDoubleSpaceOff = view.findViewById(R.id.optDoubleSpaceOff)
        settingsGridHome = view.findViewById(R.id.settingsGridHome)
        settingsSubScroll = view.findViewById(R.id.settingsSubScroll)
        btnSettingsBack = view.findViewById(R.id.btnSettingsBack)
        subAppearance = view.findViewById(R.id.subAppearance)
        subKeys = view.findViewById(R.id.subKeys)
        subPinyin = view.findViewById(R.id.subPinyin)
        subEnglish = view.findViewById(R.id.subEnglish)
        subCand = view.findViewById(R.id.subCand)
        subVoice = view.findViewById(R.id.subVoice)
        subMemory = view.findViewById(R.id.subMemory)

        domainPackViews.clear()
        val packBindings = listOf(
            "it" to R.id.optPackIt,
            "medical" to R.id.optPackMedical,
            "law" to R.id.optPackLaw,
            "finance" to R.id.optPackFinance,
            "auto" to R.id.optPackAuto,
            "food" to R.id.optPackFood,
            "idiom" to R.id.optPackIdiom,
            "place" to R.id.optPackPlace,
        )
        for ((packId, viewId) in packBindings) {
            val tv = view.findViewById<TextView>(viewId)
            domainPackViews.add(packId to tv)
            tv.setOnClickListener {
                service.triggerKeyHaptic(it)
                service.toggleDomainPack(packId)
                renderSettingsState()
            }
        }

        view.findViewById<View>(R.id.tileSetAppearance).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subAppearance)
        }
        view.findViewById<View>(R.id.tileSetKeys).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subKeys)
        }
        view.findViewById<View>(R.id.tileSetPinyin).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subPinyin)
        }
        view.findViewById<View>(R.id.tileSetEnglish).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subEnglish)
        }
        view.findViewById<View>(R.id.tileSetCand).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subCand)
        }
        view.findViewById<View>(R.id.tileSetVoice).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subVoice)
        }
        view.findViewById<View>(R.id.tileSetMemory).setOnClickListener {
            service.triggerKeyHaptic(it); showSettingsSub(subMemory)
        }
        view.findViewById<View>(R.id.tileSetOneHand).setOnClickListener {
            service.triggerKeyHaptic(it)
            oneHandReturnPanel = settingsReturnPanel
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
        optFuzzyOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveFuzzyPinyin(true)
            renderSettingsState()
        }
        optFuzzyOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveFuzzyPinyin(false)
            renderSettingsState()
        }
        optEnSwypeOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnSwype(true)
            renderSettingsState()
        }
        optEnSwypeOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnSwype(false)
            renderSettingsState()
        }
        optZhSwypeOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveZhSwype(true)
            renderSettingsState()
        }
        optZhSwypeOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveZhSwype(false)
            renderSettingsState()
        }
        optEmojiCandOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEmojiCandidates(true)
            renderSettingsState()
        }
        optEmojiCandOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEmojiCandidates(false)
            renderSettingsState()
        }
        optVoiceOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveVoiceInput(true)
            updateSpacebarIcons()
            renderSettingsState()
        }
        optVoiceOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveVoiceInput(false)
            updateSpacebarIcons()
            renderSettingsState()
        }
        optT9HwOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveT9SurfaceHw(true)
            renderSettingsState()
        }
        optT9HwOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveT9SurfaceHw(false)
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
        optSmartMemOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveSmartMemory(true)
            renderSettingsState()
        }
        optSmartMemOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveSmartMemory(false)
            renderSettingsState()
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
        optEnAutoCapOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnAutoCap(true)
            renderSettingsState()
        }
        optEnAutoCapOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnAutoCap(false)
            renderSettingsState()
        }
        optEnSpellOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnSpellCorrect(true)
            renderSettingsState()
        }
        optEnSpellOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnSpellCorrect(false)
            renderSettingsState()
        }
        optDoubleSpaceOn.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnDoubleSpacePeriod(true)
            renderSettingsState()
        }
        optDoubleSpaceOff.setOnClickListener {
            service.triggerKeyHaptic(it)
            service.saveEnDoubleSpacePeriod(false)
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
        for (sub in listOf(subAppearance, subKeys, subPinyin, subEnglish, subCand, subVoice, subMemory)) {
            sub.visibility = View.GONE
        }
        btnSettingsBack.text = "返回"
    }

    private fun showSettingsSub(target: LinearLayout) {
        activeSettingsSub = target
        settingsGridHome.visibility = View.GONE
        settingsSubScroll.visibility = View.VISIBLE
        for (sub in listOf(subAppearance, subKeys, subPinyin, subEnglish, subCand, subVoice, subMemory)) {
            sub.visibility = if (sub === target) View.VISIBLE else View.GONE
        }
        settingsSubScroll.scrollTo(0, 0)
        btnSettingsBack.text = "返回设置"
    }

    private fun bindOneHandPanel(view: View) {
        oneHandPanel = view.findViewById(R.id.oneHandPanel)
        oneHandLeftWing = view.findViewById(R.id.oneHandLeftWing)
        oneHandRightWing = view.findViewById(R.id.oneHandRightWing)
        oneHandBodySlot = view.findViewById(R.id.oneHandBodySlot)
        val ohOn = view.findViewById<TextView>(R.id.optOhOn)
        val ohOff = view.findViewById<TextView>(R.id.optOhOff)
        val ohLeft = view.findViewById<TextView>(R.id.optOhLeft)
        val ohCenter = view.findViewById<TextView>(R.id.optOhCenter)
        val ohRight = view.findViewById<TextView>(R.id.optOhRight)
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
        view.findViewById<Button>(R.id.btnOhBack).setOnClickListener {
            service.triggerKeyHaptic(it)
            activePanel = oneHandReturnPanel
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

    private fun bindKbSwitchPanel(view: View) {
        optKbT9 = view.findViewById(R.id.optKbT9)
        optKbEn = view.findViewById(R.id.optKbEn)
        optKbHw = view.findViewById(R.id.optKbHw)
        optKbZh26 = view.findViewById(R.id.optKbZh26)
        tvOptKbT9Title = view.findViewById(R.id.tvOptKbT9Title)
        tvOptKbEnTitle = view.findViewById(R.id.tvOptKbEnTitle)
        tvOptKbHwTitle = view.findViewById(R.id.tvOptKbHwTitle)
        tvOptKbZh26Title = view.findViewById(R.id.tvOptKbZh26Title)

        optKbT9.setOnClickListener {
            service.triggerKeyHaptic(it)
            switchToChineseT9()
        }
        optKbEn.setOnClickListener {
            service.triggerKeyHaptic(it)
            switchToEnglish()
        }
        optKbHw.setOnClickListener {
            service.triggerKeyHaptic(it)
            switchToHandwriting()
        }
        optKbZh26.setOnClickListener {
            service.triggerKeyHaptic(it)
            switchToChinese26()
        }
        view.findViewById<Button>(R.id.btnKbSwitchBack).setOnClickListener {
            service.triggerKeyHaptic(it)
            activePanel = kbSwitchReturnPanel
            if (kbSwitchReturnPanel != ActivePanel.HANDWRITING) {
                service.handwritingController.unloadHandwritingModel()
            }
            syncUi()
        }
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
        optFlickPinyin.isSelected = isPinyin
        optFlickEnglish.isSelected = !isPinyin
        styleOptionRow(
            listOf(
                tvOptFlickPinyinTitle to isPinyin,
                tvOptFlickEnglishTitle to !isPinyin,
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
                optFuzzyOn to service.fuzzyPinyinEnabled,
                optFuzzyOff to !service.fuzzyPinyinEnabled,
                optEnSwypeOn to service.enSwypeEnabled,
                optEnSwypeOff to !service.enSwypeEnabled,
                optZhSwypeOn to service.zhSwypeEnabled,
                optZhSwypeOff to !service.zhSwypeEnabled,
                optEmojiCandOn to service.emojiCandidatesEnabled,
                optEmojiCandOff to !service.emojiCandidatesEnabled,
                optVoiceOn to service.voiceInputEnabled,
                optVoiceOff to !service.voiceInputEnabled,
                optT9HwOn to service.t9SurfaceHwEnabled,
                optT9HwOff to !service.t9SurfaceHwEnabled,
                optThemeAuto to (service.themeMode == 0),
                optThemeDark to (service.themeMode == 1),
                optThemeLight to (service.themeMode == 2),
                optSmartMemOn to service.smartMemoryEnabled,
                optSmartMemOff to !service.smartMemoryEnabled,
                optAsrBase to (service.asrModelTier == RustImeService.ASR_MODEL_BASE),
                optAsrSmallSpd to (service.asrModelTier == RustImeService.ASR_MODEL_SMALL_SPD),
                optFontSmall to (service.fontSizeLevel == 0),
                optFontMid to (service.fontSizeLevel == 1),
                optFontLarge to (service.fontSizeLevel == 2),
                optEnAutoCapOn to service.enAutoCapEnabled,
                optEnAutoCapOff to !service.enAutoCapEnabled,
                optEnSpellOn to service.enSpellCorrectEnabled,
                optEnSpellOff to !service.enSpellCorrectEnabled,
                optDoubleSpaceOn to service.enDoubleSpacePeriodEnabled,
                optDoubleSpaceOff to !service.enDoubleSpacePeriodEnabled,
            ) + domainPackViews.map { (id, tv) -> tv to service.enabledDomainPacks.contains(id) },
        )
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

    private fun renderKbSwitchState() {
        val rows = listOf(
            Triple(optKbT9, tvOptKbT9Title, baseInputPanel == ActivePanel.T9_CHINESE),
            Triple(optKbEn, tvOptKbEnTitle, baseInputPanel == ActivePanel.EN_QWERTY),
            Triple(optKbHw, tvOptKbHwTitle, baseInputPanel == ActivePanel.HANDWRITING),
            Triple(optKbZh26, tvOptKbZh26Title, baseInputPanel == ActivePanel.QWERTY_CHINESE),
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

    internal fun updateEnglishKeyLabels() {
        val isZh26 = activePanel == ActivePanel.QWERTY_CHINESE
        val upper = !isZh26 && shiftState != ShiftState.LOWER
        for (btn in enLetterButtons) {
            val base = btn.tag as String
            btn.text = if (upper) base.uppercase() else base.lowercase()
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

    internal fun currentKeyboardHeightDp(): Int {
        val isLandscape = service.resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        return if (isLandscape) {
            142 // Landscape always forces Low height; portrait restores saved kbHeightLevel
        } else {
            when (service.kbHeightLevel) {
                0 -> 176
                2 -> 216
                else -> 194
            }
        }
    }

    /** Height in px so that exactly 4 sidebar items (+3 hairlines) always fit the left well. */
    internal fun sidebarItemHeightPx(): Int {
        val panelDp = currentKeyboardHeightDp().toFloat()
        // Panel: paddingTop 4dp, top row = 3/4 of the rest, well margin 2.5dp*2 = 5dp.
        val wellDp = (panelDp - 4f) * 0.75f - 5f
        val itemDp = ((wellDp - 3f) / 4f).coerceAtLeast(20f)
        return service.dp(1).let { (itemDp * it).toInt() }
    }

    internal fun applyKeyboardHeight() {
        if (!service.hasRootView()) return
        val heightDp = currentKeyboardHeightDp()
        val px = service.dp(heightDp)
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
        val showInlineRow = !showCandidateRow &&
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
        sym4x4Panel.visibility = if (activePanel == ActivePanel.SYM_4X4) View.VISIBLE else View.GONE
        clipboardPanel.visibility = if (activePanel == ActivePanel.CLIPBOARD) View.VISIBLE else View.GONE
        settingsPanel.visibility = if (activePanel == ActivePanel.SETTINGS) View.VISIBLE else View.GONE
        kbSwitchPanel.visibility = if (activePanel == ActivePanel.KB_SWITCH) View.VISIBLE else View.GONE
        hwPanel.visibility = if (activePanel == ActivePanel.HANDWRITING) View.VISIBLE else View.GONE
        candExpandPanel.visibility = if (activePanel == ActivePanel.CAND_EXPAND) View.VISIBLE else View.GONE
        oneHandPanel.visibility = if (activePanel == ActivePanel.ONE_HAND) View.VISIBLE else View.GONE
        emojiPanel.visibility = if (activePanel == ActivePanel.EMOJI) View.VISIBLE else View.GONE
        applyOneHandLayout()

        idleToolbar.visibility = if (showCandidateRow || showInlineRow || showQuickPasteRow) View.GONE else View.VISIBLE
        quickPasteRow.visibility = if (showQuickPasteRow) View.VISIBLE else View.GONE
        inlineSuggestionRow.visibility = if (showInlineRow) View.VISIBLE else View.GONE
        candidateRow.visibility = if (showCandidateRow) View.VISIBLE else View.GONE
        divStripExpand.visibility = if (showCandidateRow) View.VISIBLE else View.GONE
        btnStripExpand.visibility = if (showCandidateRow) View.VISIBLE else View.GONE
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
}
