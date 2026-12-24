package com.rustime

import android.annotation.SuppressLint
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sqrt

internal class VoiceController(
    private val service: RustImeService,
) {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val asrExecutor = Executors.newSingleThreadExecutor()

    private var overlay: FrameLayout? = null
    private var hudView: LinearLayout? = null
    private var dotView: View? = null
    private var timerView: TextView? = null
    private var promptView: TextView? = null
    private val meterBars = ArrayList<View>(5)

    @Volatile
    private var asrModelReady = false
    @Volatile
    private var asrModelLoading = false
    @Volatile
    private var loadedModelTier: String? = null
    @Volatile
    private var isRecording = false
    @Volatile
    private var isRecognizing = false
    @Volatile
    private var cancelled = false
    @Volatile
    private var hudVisible = false
    @Volatile
    private var stopRequestedAtMs = 0L
    @Volatile
    private var audioRecord: AudioRecord? = null
    private var recordThread: Thread? = null
    private var recordStartMs = 0L
    private var capturedSamples: ShortArray = ShortArray(0)
    private var capturedLen = 0
    private val captureLock = Any()

    private val idleUnloadRunnable = Runnable {
        if (!isRecording && !isRecognizing && asrModelReady) {
            asrExecutor.execute {
                if (!isRecording && !isRecognizing && asrModelReady) {
                    service.nativeIme.unloadAsr()
                    asrModelReady = false
                }
            }
        }
    }

    private val hudDismissRunnable = Runnable {
        hideHud()
    }

    private val timerTickRunnable = object : Runnable {
        override fun run() {
            if (!isRecording) return
            val elapsedSec = ((System.currentTimeMillis() - recordStartMs).coerceAtLeast(0L)) / 1000.0
            timerView?.text = String.format(Locale.US, "%.1fs", elapsedSec)
            dotView?.alpha = if (((System.currentTimeMillis() / 350L) % 2L) == 0L) 1f else 0.4f
            mainHandler.postDelayed(this, 100L)
        }
    }

    internal fun bindOverlay(flickOverlay: FrameLayout) {
        if (overlay !== flickOverlay) {
            hideHud()
            overlay = flickOverlay
        }
    }

    internal fun isHudVisible(): Boolean = hudVisible

    internal fun isHudView(view: View): Boolean = hudView != null && view === hudView

    internal fun isActive(): Boolean = isRecording || isRecognizing

    internal fun ensureModelLoadedAsync() {
        val desiredTier = service.asrModelTier
        if ((asrModelReady && loadedModelTier == desiredTier) || asrModelLoading) return
        asrModelLoading = true
        asrExecutor.execute {
            loadModelSyncInternal()
        }
    }

    internal fun onModelTierChanged() {
        if (!isRecording && !isRecognizing) {
            asrExecutor.execute {
                if (!isRecording && !isRecognizing && (asrModelReady || loadedModelTier != null)) {
                    service.nativeIme.unloadAsr()
                    asrModelReady = false
                    loadedModelTier = null
                }
            }
        }
    }

    private fun loadModelSyncInternal(): Boolean {
        val tier = service.asrModelTier
        if (asrModelReady && loadedModelTier == tier) {
            asrModelLoading = false
            return true
        }
        val modelDir = if (tier == RustImeService.ASR_MODEL_SMALL_SPD) {
            "asr/small_spd"
        } else {
            "asr/base"
        }
        val ok = try {
            val encAsr = if (tier == RustImeService.ASR_MODEL_SMALL_SPD) {
                readEncryptedAsset(service.assets, "m2.bin")
            } else {
                null
            }
            if (encAsr != null) {
                service.nativeIme.initAsrEnc(encAsr)
            } else {
                val cfg = service.assets.open("$modelDir/config.bin").use { it.readBytes() }
                val weights = service.assets.open("$modelDir/model.safetensors").use { it.readBytes() }
                val vocab = service.assets.open("asr/vocab.json").bufferedReader(Charsets.UTF_8).use {
                    it.readText()
                }
                service.nativeIme.initAsr(cfg, weights, vocab)
            }
        } catch (_: Exception) {
            false
        }
        asrModelReady = ok
        loadedModelTier = if (ok) tier else null
        asrModelLoading = false
        return ok
    }

    @SuppressLint("MissingPermission")
    internal fun startRecording() {
        if (isRecording || isRecognizing) return
        cancelIdleUnload()
        mainHandler.removeCallbacks(hudDismissRunnable)

        service.prepareForVoiceInput()
        // Lazy load immediately when voice recording starts so it finishes while user speaks.
        ensureModelLoadedAsync()

        val recorder = createAudioRecord()
        if (recorder == null) {
            showStatusHud("麦克风启动失败", isWarn = true)
            mainHandler.postDelayed(hudDismissRunnable, 900L)
            return
        }

        val maxSamples = MAX_DURATION_SEC * SAMPLE_RATE
        synchronized(captureLock) {
            if (capturedSamples.size < maxSamples) {
                capturedSamples = ShortArray(maxSamples)
            }
            capturedLen = 0
        }

        cancelled = false
        stopRequestedAtMs = 0L
        isRecording = true
        recordStartMs = System.currentTimeMillis()
        audioRecord = recorder

        try {
            recorder.startRecording()
        } catch (_: Exception) {
            isRecording = false
            runCatching { recorder.release() }
            audioRecord = null
            showStatusHud("麦克风启动失败", isWarn = true)
            mainHandler.postDelayed(hudDismissRunnable, 900L)
            return
        }

        showRecordingHud()
        // Fire voice haptic ONLY after AudioRecord is live so user starts speaking at the right instant.
        service.triggerVoiceHaptic()
        mainHandler.post(timerTickRunnable)

        val readChunkSize = 320 // 20ms @ 16kHz
        val t = Thread({
            val chunk = ShortArray(readChunkSize)
            var lastMeterMs = 0L
            var shouldRecognize = false
            try {
                while (!cancelled) {
                    val stopAt = stopRequestedAtMs
                    if (stopAt > 0L && System.currentTimeMillis() - stopAt >= TAIL_GRACE_MS) {
                        shouldRecognize = true
                        break
                    }
                    if (!isRecording && stopAt == 0L) {
                        break
                    }
                    val n = try {
                        recorder.read(chunk, 0, chunk.size)
                    } catch (_: Exception) {
                        break
                    }
                    if (n <= 0) {
                        if (n == AudioRecord.ERROR_INVALID_OPERATION || n == AudioRecord.ERROR_BAD_VALUE) {
                            break
                        }
                        continue
                    }
                    var hitCap = false
                    synchronized(captureLock) {
                        val remain = maxSamples - capturedLen
                        val toCopy = minOf(n, remain)
                        if (toCopy > 0) {
                            System.arraycopy(chunk, 0, capturedSamples, capturedLen, toCopy)
                            capturedLen += toCopy
                        }
                        if (capturedLen >= maxSamples) {
                            hitCap = true
                        }
                    }
                    if (stopRequestedAtMs == 0L) {
                        val now = System.currentTimeMillis()
                        if (now - lastMeterMs >= 50L) {
                            lastMeterMs = now
                            val rms = computeShortRms(chunk, n)
                            mainHandler.post {
                                if (isRecording && !cancelled && stopRequestedAtMs == 0L) {
                                    updateMeterBars(rms)
                                }
                            }
                        }
                    }
                    if (hitCap) {
                        isRecording = false
                        isRecognizing = true
                        shouldRecognize = !cancelled
                        mainHandler.post {
                            mainHandler.removeCallbacks(timerTickRunnable)
                            if (!cancelled) {
                                showStatusHud("正在识别...", isWarn = false)
                            }
                        }
                        break
                    }
                }
                if (!cancelled && stopRequestedAtMs > 0L) {
                    shouldRecognize = true
                }
            } finally {
                // recordThread is the sole owner of AudioRecord.release() to prevent cross-thread races.
                runCatching {
                    if (recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                        recorder.stop()
                    }
                }
                runCatching { recorder.release() }
                if (audioRecord === recorder) {
                    audioRecord = null
                }
                if (recordThread === Thread.currentThread()) {
                    recordThread = null
                }
                if (shouldRecognize && !cancelled) {
                    finishCaptureAndRecognize()
                }
            }
        }, "RustIme-AudioCapture")
        recordThread = t
        t.start()
    }

    @SuppressLint("MissingPermission")
    private fun createAudioRecord(): AudioRecord? {
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val bufBytes = maxOf(minBuf * 2, 6400)
        // Prefer standard primary MIC with hardware pre-amp (matching Voice Recorder / WeChat).
        val sources = intArrayOf(
            MediaRecorder.AudioSource.MIC,
            MediaRecorder.AudioSource.DEFAULT,
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
        )
        for (src in sources) {
            val rec = try {
                AudioRecord(
                    src,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufBytes,
                )
            } catch (_: Exception) {
                null
            }
            if (rec != null && rec.state == AudioRecord.STATE_INITIALIZED) {
                return rec
            }
            runCatching { rec?.release() }
        }
        return null
    }

    internal fun setCancelHint(slidingUp: Boolean) {
        if (!isRecording) return
        val tv = promptView ?: return
        if (slidingUp) {
            tv.text = "继续上滑停止录音"
            tv.setTextColor(Color.parseColor("#E05A47"))
            dotView?.background = makeCircleDrawable(Color.parseColor("#E05A47"))
        } else {
            tv.text = "正在聆听 · 上滑停止录音"
            tv.setTextColor(service.themedColor(R.color.text_secondary))
            dotView?.background = makeCircleDrawable(Color.parseColor("#D94A4A"))
        }
    }

    internal fun cancelRecording() {
        val wasActive = isRecording || isRecognizing
        cancelled = true
        isRecording = false
        isRecognizing = false
        stopRequestedAtMs = 0L
        mainHandler.removeCallbacks(timerTickRunnable)
        // Unblock recorder.read() safely; recordThread's finally owns release().
        runCatching { audioRecord?.stop() }
        synchronized(captureLock) {
            capturedLen = 0
        }
        if (wasActive) {
            service.triggerVoiceHaptic()
            showStatusHud("已取消录音", isWarn = true)
            mainHandler.removeCallbacks(hudDismissRunnable)
            mainHandler.postDelayed(hudDismissRunnable, 420L)
        } else {
            hideHud()
        }
        scheduleIdleUnload()
    }

    internal fun cancelRecordingSilent() {
        cancelled = true
        isRecording = false
        isRecognizing = false
        stopRequestedAtMs = 0L
        mainHandler.removeCallbacks(timerTickRunnable)
        mainHandler.removeCallbacks(hudDismissRunnable)
        runCatching { audioRecord?.stop() }
        synchronized(captureLock) {
            capturedLen = 0
        }
        hideHud()
    }

    internal fun stopAndRecognize() {
        if (!isRecording || stopRequestedAtMs > 0L) return
        isRecording = false
        isRecognizing = true
        stopRequestedAtMs = System.currentTimeMillis()
        mainHandler.removeCallbacks(timerTickRunnable)
        showStatusHud("正在识别...", isWarn = false)
    }

    private fun finishCaptureAndRecognize() {
        val pcm: FloatArray
        val nSamples: Int
        synchronized(captureLock) {
            nSamples = capturedLen
            capturedLen = 0
            pcm = if (nSamples > 0) {
                FloatArray(nSamples) { i -> capturedSamples[i] / 32768f }
            } else {
                FloatArray(0)
            }
        }

        if (nSamples < MIN_SAMPLES) {
            mainHandler.post {
                isRecognizing = false
                if (!cancelled) {
                    showStatusHud("说话时间太短", isWarn = false)
                    mainHandler.postDelayed(hudDismissRunnable, 600L)
                }
                scheduleIdleUnload()
            }
            return
        }

        if (computeCenteredPeak(pcm) < MIN_PEAK) {
            mainHandler.post {
                isRecognizing = false
                if (!cancelled) {
                    showStatusHud("未检测到语音", isWarn = false)
                    mainHandler.postDelayed(hudDismissRunnable, 600L)
                }
                scheduleIdleUnload()
            }
            return
        }

        asrExecutor.execute {
            val loaded = asrModelReady || loadModelSyncInternal()
            val text = if (loaded && !cancelled) {
                try {
                    service.nativeIme.transcribeAsr(pcm)
                } catch (_: Exception) {
                    ""
                }
            } else {
                ""
            }
            mainHandler.post {
                isRecognizing = false
                if (cancelled) {
                    hideHud()
                } else if (!loaded) {
                    showStatusHud("语音模型加载失败", isWarn = true)
                    mainHandler.postDelayed(hudDismissRunnable, 800L)
                } else if (text.isNotBlank()) {
                    hideHud()
                    service.commitVoiceText(text)
                } else {
                    showStatusHud("未识别到内容", isWarn = false)
                    mainHandler.postDelayed(hudDismissRunnable, 550L)
                }
                scheduleIdleUnload()
            }
        }
    }

    internal fun scheduleIdleUnload(delayMs: Long = 60_000L) {
        mainHandler.removeCallbacks(idleUnloadRunnable)
        if (asrModelReady) {
            mainHandler.postDelayed(idleUnloadRunnable, delayMs)
        }
    }

    internal fun cancelIdleUnload() {
        mainHandler.removeCallbacks(idleUnloadRunnable)
    }

    internal fun cancelAndUnload() {
        cancelRecordingSilent()
        mainHandler.removeCallbacks(idleUnloadRunnable)
        asrExecutor.execute {
            if (!isRecording && !isRecognizing && asrModelReady) {
                service.nativeIme.unloadAsr()
                asrModelReady = false
            }
        }
    }

    internal fun shutdown() {
        cancelRecordingSilent()
        mainHandler.removeCallbacksAndMessages(null)
        asrExecutor.execute {
            if (asrModelReady) {
                service.nativeIme.unloadAsr()
                asrModelReady = false
            }
        }
        asrExecutor.shutdown()
    }

    private fun ensureHudView(container: FrameLayout): LinearLayout {
        val existing = hudView
        if (existing != null && existing.parent === container) {
            return existing
        }
        existing?.let { (it.parent as? FrameLayout)?.removeView(it) }
        meterBars.clear()

        val ctx = service.themedContext()
        val card = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(service.dp(18), service.dp(10), service.dp(18), service.dp(10))
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = service.dp(16).toFloat()
                setColor(service.themedColor(R.color.flick_bg))
                setStroke(1, service.themedColor(R.color.kb_hairline))
            }
            elevation = service.dp(4).toFloat()
            isClickable = false
            isFocusable = false
        }

        val topRow = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val dot = View(ctx).apply {
            background = makeCircleDrawable(Color.parseColor("#D94A4A"))
        }
        topRow.addView(
            dot,
            LinearLayout.LayoutParams(service.dp(8), service.dp(8)).apply {
                marginEnd = service.dp(8)
            },
        )
        dotView = dot

        val barsRow = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        for (i in 0 until 5) {
            val bar = View(ctx).apply {
                background = GradientDrawable().apply {
                    shape = GradientDrawable.RECTANGLE
                    cornerRadius = service.dp(2).toFloat()
                    setColor(service.themedColor(R.color.text_primary))
                }
            }
            barsRow.addView(
                bar,
                LinearLayout.LayoutParams(service.dp(3), service.dp(6)).apply {
                    marginEnd = if (i < 4) service.dp(3) else 0
                },
            )
            meterBars.add(bar)
        }
        topRow.addView(
            barsRow,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                service.dp(20),
            ).apply {
                marginEnd = service.dp(10)
            },
        )

        val timer = TextView(ctx).apply {
            text = "0.0s"
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f)
            typeface = Typeface.MONOSPACE
            setTextColor(service.themedColor(R.color.text_primary))
        }
        topRow.addView(timer)
        timerView = timer

        card.addView(topRow)

        val prompt = TextView(ctx).apply {
            text = "正在聆听 · 上滑停止录音"
            setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f)
            setTextColor(service.themedColor(R.color.text_secondary))
        }
        card.addView(
            prompt,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                topMargin = service.dp(4)
            },
        )
        promptView = prompt

        val lp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.CENTER_HORIZONTAL,
        ).apply {
            topMargin = service.dp(46)
        }
        container.addView(card, lp)
        hudView = card
        return card
    }

    private fun showRecordingHud() {
        val container = overlay ?: return
        val card = ensureHudView(container)
        dotView?.visibility = View.VISIBLE
        dotView?.alpha = 1f
        dotView?.background = makeCircleDrawable(Color.parseColor("#D94A4A"))
        timerView?.visibility = View.VISIBLE
        timerView?.text = "0.0s"
        for (bar in meterBars) {
            bar.visibility = View.VISIBLE
            bar.layoutParams = (bar.layoutParams as LinearLayout.LayoutParams).apply {
                height = service.dp(5)
            }
        }
        promptView?.text = "正在聆听 · 上滑停止录音"
        promptView?.setTextColor(service.themedColor(R.color.text_secondary))
        card.visibility = View.VISIBLE
        container.visibility = View.VISIBLE
        hudVisible = true
    }

    private fun showStatusHud(msg: String, isWarn: Boolean) {
        val container = overlay ?: return
        val card = ensureHudView(container)
        dotView?.visibility = View.GONE
        timerView?.visibility = View.GONE
        for (bar in meterBars) {
            bar.visibility = View.GONE
        }
        promptView?.text = msg
        promptView?.setTextColor(
            if (isWarn) {
                Color.parseColor("#E05A47")
            } else {
                service.themedColor(R.color.text_primary)
            },
        )
        card.visibility = View.VISIBLE
        container.visibility = View.VISIBLE
        hudVisible = true
    }

    private fun hideHud() {
        hudVisible = false
        val container = overlay
        val card = hudView
        if (card != null && container != null) {
            container.removeView(card)
        }
        hudView = null
        dotView = null
        timerView = null
        promptView = null
        meterBars.clear()
        if (container != null && container.childCount == 0) {
            container.visibility = View.GONE
        }
    }

    private fun updateMeterBars(rms: Float) {
        val weights = floatArrayOf(0.55f, 0.85f, 1.0f, 0.82f, 0.58f)
        val db = 20.0 * log10(rms.toDouble() + 1e-6)
        val norm = ((db + 58.0) / 44.0).toFloat().coerceIn(0f, 1f)
        val minH = service.dp(4)
        val maxH = service.dp(18)
        for (i in meterBars.indices) {
            val jitter = 0.85f + 0.3f * ((System.currentTimeMillis() / 90L + i * 3) % 3) / 2f
            val h = (minH + (maxH - minH) * (norm * weights[i] * jitter).coerceIn(0f, 1f)).toInt()
            val bar = meterBars[i]
            val lp = bar.layoutParams as LinearLayout.LayoutParams
            if (lp.height != h) {
                lp.height = h
                bar.layoutParams = lp
            }
        }
    }

    private fun makeCircleDrawable(color: Int): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(color)
        }

    private fun computeShortRms(buf: ShortArray, len: Int): Float {
        if (len <= 0) return 0f
        var sum = 0.0
        for (i in 0 until len) {
            val v = buf[i] / 32768.0
            sum += v * v
        }
        return sqrt(sum / len).toFloat()
    }

    private fun computeCenteredPeak(buf: FloatArray): Float {
        if (buf.isEmpty()) return 0f
        var sum = 0.0
        for (v in buf) {
            sum += v.toDouble()
        }
        val mean = (sum / buf.size).toFloat()
        var peak = 0f
        for (v in buf) {
            val a = abs(v - mean)
            if (a > peak) peak = a
        }
        return peak
    }

    companion object {
        private const val SAMPLE_RATE = 16_000
        private const val MAX_DURATION_SEC = 20
        private const val MIN_SAMPLES = 2_400 // 150ms
        private const val MIN_PEAK = 0.0005f // -66 dBFS after DC removal
        private const val TAIL_GRACE_MS = 150L
    }
}
