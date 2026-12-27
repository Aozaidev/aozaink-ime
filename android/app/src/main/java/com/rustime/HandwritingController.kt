package com.rustime

import android.view.View
import android.widget.Button
import android.widget.ImageButton
import android.widget.LinearLayout
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

internal class HandwritingController(
    private val service: RustImeService,
) {

    private val hwExecutor = Executors.newSingleThreadExecutor()
    private val hwReady = AtomicBoolean(false)
    private val hwLoading = AtomicBoolean(false)
    private val hwModelEpoch = AtomicInteger(0)
    private val hwGeneration = AtomicInteger(0)

    internal var hwBestText: String = ""
    internal var hwCandidates: List<String> = emptyList()
    internal var hwReplacementCandidates: List<String> = emptyList()
    internal var hwSelectedReplacementIndex: Int = -1
    internal var hwLastAutoCommittedCodePoints: Int = 0
    internal var hwLastAutoCommittedText: String = ""
    internal var hwInternalCommitInFlight: Boolean = false

    internal var hwSymbolContainer: LinearLayout? = null
    internal var hwCanvas: HandwritingCanvasView? = null
    internal var t9HwOverlay: HandwritingCanvasView? = null
    internal var btnHwSpace: ImageButton? = null
    internal var btnHwEnter: ImageButton? = null

    private val hwAutoCommitRunnable = Runnable {
        commitHwAutoTimeout()
    }
    private val hwIdleUnloadRunnable = Runnable {
        unloadHandwritingModel()
    }

    internal fun executeSerial(task: () -> Unit) {
        if (hwExecutor.isShutdown) return
        hwExecutor.execute(task)
    }

    internal fun cancelIdleUnload() {
        service.repeatHandler.removeCallbacks(hwIdleUnloadRunnable)
    }

    internal fun scheduleIdleUnloadIfNeeded() {
        if (!service.t9SurfaceHwEnabled && (hwReady.get() || hwLoading.get())) {
            service.repeatHandler.postDelayed(hwIdleUnloadRunnable, 30_000L)
        }
    }

    internal fun shutdown() {
        hwModelEpoch.incrementAndGet()
        hwReady.set(false)
        hwExecutor.shutdownNow()
        try {
            hwExecutor.awaitTermination(50L, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
        }
    }

    internal fun onT9SurfaceHwSettingChanged(enabled: Boolean) {
        if (enabled) {
            ensureHandwritingModelLoaded(showHint = false)
        } else {
            val hasOverlayStrokes = t9HwOverlay?.hasUncommittedStrokes() == true
            val hasT9HwState = hasOverlayStrokes || (
                service.panelController.baseInputPanel == ActivePanel.T9_CHINESE &&
                    (hwCandidates.isNotEmpty() || hwReplacementCandidates.isNotEmpty())
                )
            if (hasT9HwState) {
                resetHandwritingSession(clearComposing = true)
            }
            if (service.panelController.baseInputPanel != ActivePanel.HANDWRITING &&
                service.panelController.activePanel != ActivePanel.HANDWRITING
            ) {
                unloadHandwritingModel(force = true)
            }
        }
    }

    internal fun bindT9Overlay(overlay: HandwritingCanvasView) {
        t9HwOverlay = overlay
        overlay.showGuide = false
        overlay.acceptDirectTouch = false
        overlay.onStrokeStart = { handleHwCanvasStrokeStart(fromT9Surface = true) }
        overlay.onStrokeFinished = { points, startMs, endMs ->
            pushHandwritingStroke(points, startMs, endMs)
        }
    }

    internal fun bindHwPanel(view: View) {
        hwSymbolContainer = view.findViewById(R.id.hwSymbolContainer)
        val canvas = view.findViewById<HandwritingCanvasView>(R.id.hwCanvas)
        hwCanvas = canvas
        populateHwSidebar()

        canvas.onStrokeStart = { handleHwCanvasStrokeStart(fromT9Surface = false) }
        canvas.onStrokeFinished = { points, startMs, endMs ->
            pushHandwritingStroke(points, startMs, endMs)
        }

        service.touchGestureRouter.attachRepeatableAction(view.findViewById(R.id.btnHwBackspace)) {
            performHwBackspace()
        }
        view.findViewById<Button>(R.id.btnHwClear).setOnClickListener {
            resetHandwritingSession(clearComposing = true)
            service.panelController.syncUi()
        }
        view.findViewById<Button>(R.id.btnHwSym).setOnClickListener {
            commitHwActiveIfAny()
            service.panelController.openSym4x4(ActivePanel.HANDWRITING)
        }
        view.findViewById<Button>(R.id.btnHwBack).setOnClickListener {
            service.triggerKeyHaptic(it)
            commitHwActiveIfAny()
            when (service.panelController.lastNonHwBasePanel) {
                ActivePanel.EN_QWERTY -> service.panelController.switchToEnglish()
                ActivePanel.QWERTY_CHINESE -> service.panelController.switchToChinese26()
                else -> service.panelController.switchToChineseT9()
            }
        }
        btnHwSpace = view.findViewById(R.id.btnHwSpace)
        service.touchGestureRouter.attachSpacebarTrackpad(btnHwSpace!!) {
            if (hwCandidates.isNotEmpty()) {
                selectHandwritingCandidate(0)
            } else {
                clearReplacementState()
                service.currentInputConnection?.commitText(" ", 1)
                service.panelController.syncUi()
            }
        }
        view.findViewById<Button>(R.id.btnHwNum).setOnClickListener {
            service.triggerKeyHaptic(it)
            commitHwActiveIfAny()
            service.panelController.numReturnPanel = ActivePanel.HANDWRITING
            service.panelController.activePanel = ActivePanel.NUM_PAD
            service.panelController.syncUi()
        }
        val enterBtn = view.findViewById<ImageButton>(R.id.btnHwEnter)
        btnHwEnter = enterBtn
        enterBtn.setOnClickListener {
            service.triggerKeyHaptic(it)
            if (hwCandidates.isNotEmpty()) {
                selectHandwritingCandidate(0)
            } else {
                service.sendEnterOrImeAction()
            }
        }
    }

    internal fun handleHwCanvasStrokeStart(fromT9Surface: Boolean) {
        service.repeatHandler.removeCallbacks(hwAutoCommitRunnable)
        if (fromT9Surface) {
            service.nativeIme.clearAssociations()
        }
        if (hwReplacementCandidates.isNotEmpty()) {
            clearReplacementState()
            service.panelController.syncUi()
        }
    }

    internal fun activeHwCanvas(): HandwritingCanvasView? {
        val panels = service.panelController
        return when {
            panels.activePanel == ActivePanel.HANDWRITING -> hwCanvas
            panels.activePanel == ActivePanel.CAND_EXPAND &&
                panels.candExpandReturnPanel == ActivePanel.HANDWRITING -> hwCanvas
            panels.activePanel == ActivePanel.T9_CHINESE && service.t9SurfaceHwEnabled -> t9HwOverlay
            panels.activePanel == ActivePanel.CAND_EXPAND &&
                panels.candExpandReturnPanel == ActivePanel.T9_CHINESE &&
                service.t9SurfaceHwEnabled -> t9HwOverlay
            else -> null
        }
    }

    internal fun isHwContextActive(): Boolean {
        val panels = service.panelController
        return when (panels.activePanel) {
            ActivePanel.HANDWRITING -> true
            ActivePanel.T9_CHINESE -> service.t9SurfaceHwEnabled && service.nativeIme.getState().digits.isEmpty()
            ActivePanel.CAND_EXPAND -> panels.candExpandReturnPanel == ActivePanel.HANDWRITING ||
                (
                    panels.candExpandReturnPanel == ActivePanel.T9_CHINESE &&
                        service.t9SurfaceHwEnabled &&
                        service.nativeIme.getState().digits.isEmpty()
                    )
            else -> false
        }
    }

    internal fun isT9SurfaceHwSessionActive(panel: ActivePanel): Boolean {
        if (panel != ActivePanel.T9_CHINESE || !service.t9SurfaceHwEnabled) return false
        if (service.nativeIme.getState().digits.isNotEmpty()) return false
        val hasStrokes = t9HwOverlay?.hasUncommittedStrokes() == true
        return hasStrokes || hwCandidates.isNotEmpty() || hwReplacementCandidates.isNotEmpty()
    }

    internal fun hasT9OverlayUncommittedStrokes(): Boolean =
        t9HwOverlay?.hasUncommittedStrokes() == true

    internal fun clearReplacementState() {
        hwReplacementCandidates = emptyList()
        hwSelectedReplacementIndex = -1
        hwLastAutoCommittedCodePoints = 0
        hwLastAutoCommittedText = ""
    }

    internal fun notifyExternalSelectionChanged() {
        if (hwReplacementCandidates.isEmpty() || hwInternalCommitInFlight) return
        val ic = service.currentInputConnection ?: return
        val oldText = hwLastAutoCommittedText
        val matches = oldText.isNotEmpty() && ic.getTextBeforeCursor(oldText.length, 0)?.toString() == oldText
        if (!matches) {
            clearReplacementState()
            service.panelController.syncUi()
        }
    }

    internal fun commitPendingHwBeforeSwitch() {
        val panels = service.panelController
        val hasStrokes = activeHwCanvas()?.hasUncommittedStrokes() == true
        if (panels.activePanel == ActivePanel.HANDWRITING ||
            (panels.activePanel == ActivePanel.CAND_EXPAND && panels.candExpandReturnPanel == ActivePanel.HANDWRITING) ||
            hasStrokes ||
            hwCandidates.isNotEmpty()
        ) {
            commitHwActiveIfAny()
        }
    }

    internal fun performHwBackspace() {
        service.repeatHandler.removeCallbacks(hwAutoCommitRunnable)
        val canvas = activeHwCanvas()
        if (canvas != null && canvas.hasUncommittedStrokes()) {
            val gen = hwGeneration.incrementAndGet()
            canvas.undoLastActiveStroke()
            if (!hwExecutor.isShutdown && hwReady.get()) {
                hwExecutor.execute {
                    val state = service.nativeIme.hwUndoStroke()
                    service.repeatHandler.post {
                        if (gen != hwGeneration.get() || !isHwContextActive()) {
                            return@post
                        }
                        applyHwDecodeState(state, scheduleCommit = state.activeStrokeCount > 0)
                    }
                }
            } else {
                hwBestText = ""
                hwCandidates = emptyList()
                val ic = service.currentInputConnection
                ic?.setComposingText("", 1)
                ic?.finishComposingText()
                service.panelController.syncUi()
            }
        } else {
            clearReplacementState()
            service.deleteHostBeforeCursor()
            if (!hwExecutor.isShutdown) {
                hwExecutor.execute { service.nativeIme.hwReset(clearContext = true) }
            }
            service.panelController.syncUi()
        }
    }

    internal fun unloadHandwritingModel(force: Boolean = false) {
        if (!force && service.t9SurfaceHwEnabled) return
        service.repeatHandler.removeCallbacks(hwIdleUnloadRunnable)
        hwModelEpoch.incrementAndGet()
        hwReady.set(false)
        if (!hwExecutor.isShutdown) {
            hwExecutor.execute { service.nativeIme.unloadHandwriting() }
        }
    }

    internal fun ensureHandwritingModelLoaded(showHint: Boolean = true) {
        service.repeatHandler.removeCallbacks(hwIdleUnloadRunnable)
        if (hwReady.get()) {
            hwCanvas?.setHintText(null)
            return
        }
        if (showHint) {
            hwCanvas?.setHintText("加载中…")
        }
        if (!hwLoading.compareAndSet(false, true)) return
        val loadEpoch = hwModelEpoch.get()
        if (hwExecutor.isShutdown) {
            hwLoading.set(false)
            return
        }

        hwExecutor.execute {
            if (hwModelEpoch.get() != loadEpoch) {
                hwReady.set(false)
                hwLoading.set(false)
                service.repeatHandler.post {
                    val ap = service.panelController.activePanel
                    if (ap == ActivePanel.HANDWRITING ||
                        ap == ActivePanel.KB_SWITCH ||
                        service.t9SurfaceHwEnabled
                    ) {
                        ensureHandwritingModelLoaded(ap == ActivePanel.HANDWRITING)
                    }
                }
                return@execute
            }
            val ok = try {
                val encHw = readEncryptedAsset(service.assets, "m1.bin")
                if (encHw != null) {
                    service.nativeIme.initHandwritingEnc(encHw)
                } else {
                    val cfgBytes = service.assets.open("mixsingle4/config.bin").use { it.readBytes() }
                    val weightsBytes = service.assets.open("mixsingle4/model.safetensors").use { it.readBytes() }
                    val vocabJson = service.assets.open("mixsingle4/vocab.json")
                        .bufferedReader(Charsets.UTF_8)
                        .use { it.readText() }
                    service.nativeIme.initHandwriting(cfgBytes, weightsBytes, vocabJson)
                }
            } catch (_: Exception) {
                false
            }
            if (hwModelEpoch.get() != loadEpoch) {
                service.nativeIme.unloadHandwriting()
                hwReady.set(false)
                hwLoading.set(false)
                service.repeatHandler.post {
                    val ap = service.panelController.activePanel
                    if (ap == ActivePanel.HANDWRITING ||
                        ap == ActivePanel.KB_SWITCH ||
                        service.t9SurfaceHwEnabled
                    ) {
                        ensureHandwritingModelLoaded(ap == ActivePanel.HANDWRITING)
                    }
                }
                return@execute
            }
            if (ok) {
                hwReady.set(true)
            }
            hwLoading.set(false)
            service.repeatHandler.post {
                val canvasView = hwCanvas
                if (canvasView != null) {
                    if (ok) {
                        canvasView.setHintText(null)
                    } else if (showHint || service.panelController.activePanel == ActivePanel.HANDWRITING) {
                        canvasView.setHintText("加载失败")
                    }
                }
                val replayCanvas = activeHwCanvas()
                if (ok && isHwContextActive() && replayCanvas != null) {
                    val pending = replayCanvas.uncommittedStrokesSnapshot()
                    if (pending.isNotEmpty() && !hwExecutor.isShutdown) {
                        val gen = hwGeneration.incrementAndGet()
                        hwExecutor.execute {
                            service.nativeIme.hwReset(clearContext = false)
                            val rolled = StringBuilder()
                            var rolledStrokes = 0
                            var lastState: HwDecodeState? = null
                            for ((pts, sMs, eMs) in pending) {
                                val st = service.nativeIme.hwPushStroke(pts, sMs, eMs)
                                if (!st.rollingCommit.isNullOrEmpty()) {
                                    rolled.append(st.rollingCommit)
                                    rolledStrokes += st.committedStrokeCount
                                }
                                lastState = st
                            }
                            val base = lastState ?: return@execute
                            val merged = HwDecodeState(
                                bestText = base.bestText,
                                candidates = base.candidates,
                                rollingCommit = if (rolled.isNotEmpty()) rolled.toString() else null,
                                committedStrokeCount = rolledStrokes,
                                activeStrokeCount = base.activeStrokeCount,
                            )
                            service.repeatHandler.post {
                                val curCanvas = activeHwCanvas()
                                if (gen == hwGeneration.get() &&
                                    isHwContextActive() &&
                                    curCanvas != null &&
                                    curCanvas.hasUncommittedStrokes()
                                ) {
                                    applyHwDecodeState(merged, scheduleCommit = true)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    internal fun pushHandwritingStroke(
        points: List<Pair<Float, Float>>,
        startMs: Long,
        endMs: Long,
    ) {
        if (points.isEmpty()) return
        if (!hwReady.get()) {
            ensureHandwritingModelLoaded(showHint = service.panelController.activePanel == ActivePanel.HANDWRITING)
            return
        }
        if (hwExecutor.isShutdown) return
        val gen = hwGeneration.incrementAndGet()
        service.repeatHandler.removeCallbacks(hwAutoCommitRunnable)
        hwExecutor.execute {
            val state = service.nativeIme.hwPushStroke(points, startMs, endMs)
            service.repeatHandler.post {
                val canvas = activeHwCanvas()
                if (gen != hwGeneration.get() ||
                    !isHwContextActive() ||
                    canvas == null ||
                    !canvas.hasUncommittedStrokes()
                ) {
                    return@post
                }
                applyHwDecodeState(state, scheduleCommit = true)
            }
        }
    }

    private fun applyHwDecodeState(state: HwDecodeState, scheduleCommit: Boolean) {
        val ic = service.currentInputConnection
        if (!state.rollingCommit.isNullOrEmpty()) {
            ic?.commitText(state.rollingCommit, 1)
            if (state.committedStrokeCount > 0) {
                activeHwCanvas()?.markPrefixCommitted(state.committedStrokeCount)
            }
        }
        hwBestText = state.bestText
        hwCandidates = state.candidates
        clearReplacementState()

        if (state.bestText.isNotEmpty()) {
            ic?.setComposingText(state.bestText, 1)
            if (scheduleCommit) {
                service.repeatHandler.postDelayed(hwAutoCommitRunnable, service.hwTimeoutMs)
            }
        } else if (state.activeStrokeCount == 0) {
            ic?.setComposingText("", 1)
            ic?.finishComposingText()
        }
        service.panelController.syncUi()
    }

    private fun commitHwAutoTimeout() {
        val toCommit = hwBestText.ifEmpty { hwCandidates.firstOrNull().orEmpty() }
        if (!isHwContextActive() || toCommit.isEmpty()) return
        hwGeneration.incrementAndGet()
        val ic = service.currentInputConnection ?: return
        hwInternalCommitInFlight = true
        try {
            ic.commitText(toCommit, 1)
        } finally {
            hwInternalCommitInFlight = false
        }
        hwLastAutoCommittedCodePoints = Character.codePointCount(toCommit, 0, toCommit.length)
        hwLastAutoCommittedText = toCommit
        hwReplacementCandidates = hwCandidates
        hwSelectedReplacementIndex = hwCandidates.indexOf(toCommit).coerceAtLeast(0)
        hwCandidates = emptyList()
        hwBestText = ""
        activeHwCanvas()?.markAllCommitted()
        if (!hwExecutor.isShutdown) {
            hwExecutor.execute { service.nativeIme.hwReset(clearContext = false) }
        }
        service.panelController.syncUi()
    }

    internal fun commitHwActiveIfAny() {
        service.repeatHandler.removeCallbacks(hwAutoCommitRunnable)
        hwGeneration.incrementAndGet()
        val toCommit = hwBestText.ifEmpty { hwCandidates.firstOrNull().orEmpty() }
        if (toCommit.isNotEmpty()) {
            service.currentInputConnection?.commitText(toCommit, 1)
        } else {
            service.currentInputConnection?.finishComposingText()
        }
        hwBestText = ""
        hwCandidates = emptyList()
        clearReplacementState()
        hwCanvas?.clearAll()
        t9HwOverlay?.clearAll()
        if (!hwExecutor.isShutdown) {
            hwExecutor.execute { service.nativeIme.hwReset(clearContext = false) }
        }
    }

    internal fun selectHandwritingCandidate(index: Int) {
        service.repeatHandler.removeCallbacks(hwAutoCommitRunnable)
        if (hwCandidates.isNotEmpty()) {
            val chosen = hwCandidates.getOrNull(index) ?: return
            hwGeneration.incrementAndGet()
            service.currentInputConnection?.commitText(chosen, 1)
            hwBestText = ""
            hwCandidates = emptyList()
            clearReplacementState()
            activeHwCanvas()?.markAllCommitted()
            if (!hwExecutor.isShutdown) {
                hwExecutor.execute { service.nativeIme.hwReset(clearContext = false) }
            }
            service.panelController.syncUi()
        } else if (hwReplacementCandidates.isNotEmpty()) {
            if (index == hwSelectedReplacementIndex) {
                clearReplacementState()
                service.panelController.syncUi()
                return
            }
            val chosen = hwReplacementCandidates.getOrNull(index) ?: return
            val ic = service.currentInputConnection ?: return
            val oldText = hwLastAutoCommittedText
            val oldCp = hwLastAutoCommittedCodePoints
            if (oldCp <= 0 || oldText.isEmpty() || ic.getTextBeforeCursor(oldText.length, 0)?.toString() != oldText) {
                clearReplacementState()
                service.panelController.syncUi()
                return
            }
            hwInternalCommitInFlight = true
            try {
                ic.beginBatchEdit()
                try {
                    ic.deleteSurroundingTextInCodePoints(oldCp, 0)
                    ic.commitText(chosen, 1)
                } finally {
                    ic.endBatchEdit()
                }
            } finally {
                hwInternalCommitInFlight = false
            }
            hwLastAutoCommittedCodePoints = Character.codePointCount(chosen, 0, chosen.length)
            hwLastAutoCommittedText = chosen
            hwSelectedReplacementIndex = index
            service.panelController.syncUi()
        }
    }

    internal fun resetHandwritingSession(clearComposing: Boolean, clearContext: Boolean = true) {
        service.repeatHandler.removeCallbacks(hwAutoCommitRunnable)
        hwGeneration.incrementAndGet()
        hwBestText = ""
        hwCandidates = emptyList()
        clearReplacementState()
        if (clearComposing) {
            val ic = service.currentInputConnection
            ic?.setComposingText("", 1)
            ic?.finishComposingText()
        }
        hwCanvas?.clearAll()
        t9HwOverlay?.clearAll()
        if (!hwExecutor.isShutdown) {
            hwExecutor.execute { service.nativeIme.hwReset(clearContext = clearContext) }
        }
    }

    private fun populateHwSidebar() {
        val container = hwSymbolContainer ?: return
        container.removeAllViews()
        val prefs = service.getSharedPreferences(KeyCustom.PREFS_NAME, android.content.Context.MODE_PRIVATE)
        val symbols = KeyCustom.getT9SidebarSymbols(prefs)
        symbols.forEachIndexed { index, sym ->
            if (index > 0) {
                container.addView(service.candidateRenderer.createHorizontalHairline(service.dp(10)))
            }
            val btn = service.candidateRenderer.createSidebarItem(sym, selected = false) {}
            service.candidateRenderer.attachSidebarReorderTouch(
                item = btn,
                indexInList = index,
                currentSymbols = symbols,
                container = container,
                onTap = {
                    commitHwActiveIfAny()
                    service.commitSmartSymbol(sym, recordUsage = true)
                    service.panelController.syncUi()
                },
                onSave = { KeyCustom.saveT9SidebarSymbols(prefs, it) },
                onRebuild = { populateHwSidebar() },
            )
            container.addView(btn)
        }
    }
}
