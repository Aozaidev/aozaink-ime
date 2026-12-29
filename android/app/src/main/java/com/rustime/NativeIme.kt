package com.rustime

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject

internal fun readEncryptedAsset(
    assets: android.content.res.AssetManager,
    fileName: String,
): ByteArray? = try {
    assets.open(fileName).use { it.readBytes() }
} catch (_: Exception) {
    null
}

data class ImeState(
    val mode: String,
    val composingDisplay: String,
    val digits: String,
    val lockedSyllable: String?,
    val lockedSyllables: List<String>,
    val syllables: List<String>,
    val candidates: List<String>,
    val associations: List<String>,
    val committedText: String?,
    val deleteBeforeCursor: Boolean,
)

data class HwDecodeState(
    val bestText: String,
    val candidates: List<String>,
    val rollingCommit: String?,
    val committedStrokeCount: Int,
    val activeStrokeCount: Int,
)

class NativeIme(private val context: Context? = null) {
    private var nativePtr: Long = nativeCreate()

    @Volatile
    var cachedState: ImeState? = null
        private set

    fun hasComposingDigits(): Boolean = cachedState?.digits?.isNotEmpty() == true

    fun setMode(mode: Int): ImeState = parseState(nativeSetMode(nativePtr, mode))

    fun inputDigit(digit: Char): ImeState = parseState(nativeInputDigit(nativePtr, digit))

    fun initT9Spatial(weights: ByteArray): Boolean = nativeInitT9Spatial(weights)

    fun inputT9Tap(
        downX: Float,
        downY: Float,
        upX: Float,
        upY: Float,
        majorNorm: Float,
        minorNorm: Float,
        hasArea: Boolean,
        durMs: Float,
        ikiMs: Float,
        aspect: Float,
        rectsNorm: FloatArray,
    ): ImeState = parseState(
        nativeInputT9Tap(
            nativePtr,
            downX,
            downY,
            upX,
            upY,
            majorNorm,
            minorNorm,
            hasArea,
            durMs,
            ikiMs,
            aspect,
            rectsNorm,
        ),
    )

    fun inputExactLetter(letter: Char): ImeState =
        parseState(nativeInputExactLetter(nativePtr, letter))

    fun selectSyllable(syllable: String): ImeState =
        parseState(nativeSelectSyllable(nativePtr, syllable))

    fun selectCandidate(index: Int): ImeState = parseState(nativeSelectCandidate(nativePtr, index))

    fun selectAssociation(index: Int): ImeState =
        parseState(nativeSelectAssociation(nativePtr, index))

    fun clearAssociations(): ImeState = parseState(nativeClearAssociations(nativePtr))

    fun importMemory(data: String) {
        if (data.isNotEmpty()) {
            nativeImportMemory(nativePtr, data)
        }
    }

    fun exportMemory(): String = nativeExportMemory(nativePtr)

    fun forgetWord(word: String): ImeState = parseState(nativeForgetWord(nativePtr, word))

    fun setShortcuts(tsv: String) {
        nativeSetShortcuts(nativePtr, tsv)
    }

    fun commitTopOrSpace(): ImeState = parseState(nativeCommitTopOrSpace(nativePtr))

    fun backspace(): ImeState = parseState(nativeBackspace(nativePtr))

    fun clear(): ImeState = parseState(nativeClear(nativePtr))

    fun getState(): ImeState = parseState(nativeGetState(nativePtr))

    fun resolveEnKey(
        x: Float,
        y: Float,
        keysStr: String,
        rects: FloatArray,
        prefix: String,
        dynamicEnabled: Boolean,
    ): Char? {
        val ch = nativeResolveEnKey(x, y, keysStr, rects, prefix, dynamicEnabled)
        return if (ch == '\u0000') null else ch
    }

    fun resolveT9Key(
        x: Float,
        y: Float,
        keysStr: String,
        rects: FloatArray,
    ): Char? {
        val ch = nativeResolveT9Key(nativePtr, x, y, keysStr, rects)
        return if (ch == '\u0000') null else ch
    }

    fun resolveZh26Key(
        x: Float,
        y: Float,
        keysStr: String,
        rects: FloatArray,
        dynamicEnabled: Boolean,
    ): Char? {
        val ch = nativeResolveZh26Key(nativePtr, x, y, keysStr, rects, dynamicEnabled)
        return if (ch == '\u0000') null else ch
    }

    fun initHandwriting(
        cfgBytes: ByteArray,
        weightsBytes: ByteArray,
        vocabJson: String,
    ): Boolean = nativeInitHandwriting(cfgBytes, weightsBytes, vocabJson)

    fun recognizeHandwriting(
        strokes: List<List<Pair<Float, Float>>>,
        topK: Int = 12,
    ): List<String> {
        if (strokes.isEmpty()) return emptyList()
        val totalPts = strokes.sumOf { it.size }
        if (totalPts == 0) return emptyList()
        val coords = FloatArray(totalPts * 2)
        val lens = IntArray(strokes.size)
        var cIdx = 0
        strokes.forEachIndexed { sIdx, stroke ->
            lens[sIdx] = stroke.size
            for ((x, y) in stroke) {
                coords[cIdx++] = x
                coords[cIdx++] = y
            }
        }
        val json = nativeRecognizeHandwriting(coords, lens, topK)
        val arr = JSONArray(json)
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val s = arr.optString(i)
                if (s.isNotEmpty()) add(s)
            }
        }
    }

    fun hwPushStroke(
        points: List<Pair<Float, Float>>,
        startMs: Long,
        endMs: Long,
    ): HwDecodeState {
        val coords = FloatArray(points.size * 2)
        var idx = 0
        for ((x, y) in points) {
            coords[idx++] = x
            coords[idx++] = y
        }
        return parseHwDecodeState(nativeHwPushStroke(nativePtr, coords, startMs, endMs))
    }

    fun hwUndoStroke(): HwDecodeState = parseHwDecodeState(nativeHwUndoStroke(nativePtr))

    fun hwReset(clearContext: Boolean = false) {
        nativeHwReset(clearContext)
    }

    fun loadBinaryDict(data: ByteArray): Boolean = nativeLoadBinaryDict(nativePtr, data)

    fun loadBinaryDictEnc(data: ByteArray): Boolean {
        val ctx = context ?: return false
        return nativeLoadBinaryDictEnc(nativePtr, certDerOf(ctx), data)
    }

    fun initSwypeEnc(data: ByteArray): Boolean {
        val ctx = context ?: return false
        return nativeInitSwypeEnc(certDerOf(ctx), data)
    }

    fun initHandwritingEnc(data: ByteArray): Boolean {
        val ctx = context ?: return false
        return nativeInitHandwritingEnc(certDerOf(ctx), data)
    }

    fun initAsrEnc(data: ByteArray): Boolean {
        val ctx = context ?: return false
        return nativeInitAsrEnc(certDerOf(ctx), data)
    }

    fun initT9SpatialEnc(data: ByteArray): Boolean {
        val ctx = context ?: return false
        return nativeInitT9SpatialEnc(certDerOf(ctx), data)
    }

    @Suppress("DEPRECATION")
    private fun certDerOf(ctx: Context): ByteArray {
        val pm = ctx.packageManager
        val pkg = ctx.packageName
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            pm.getPackageInfo(pkg, PackageManager.GET_SIGNING_CERTIFICATES)
                .signingInfo?.apkContentsSigners?.firstOrNull()?.toByteArray() ?: ByteArray(0)
        } else {
            pm.getPackageInfo(pkg, PackageManager.GET_SIGNATURES)
                .signatures?.firstOrNull()?.toByteArray() ?: ByteArray(0)
        }
    }

    fun unloadHandwriting() {
        nativeUnloadHandwriting()
    }

    fun setFuzzyPinyin(enabled: Boolean): ImeState =
        parseState(nativeSetFuzzyPinyin(nativePtr, enabled))

    fun setEmojiCandidates(enabled: Boolean): ImeState =
        parseState(nativeSetEmojiCandidates(nativePtr, enabled))

    fun setSmartMemory(enabled: Boolean): ImeState =
        parseState(nativeSetSmartMemory(nativePtr, enabled))

    fun setSessionContext(appId: String, privateMode: Boolean) {
        nativeSetSessionContext(nativePtr, appId, privateMode)
    }

    fun setCursorContext(beforeText: String) {
        nativeSetCursorContext(nativePtr, beforeText)
    }

    fun notifyHostDelete(deletedCodepoints: Int) {
        if (deletedCodepoints > 0) {
            nativeNotifyHostDelete(nativePtr, deletedCodepoints)
        }
    }

    fun setDomainDict(packId: String, tsv: String): ImeState {
        val state = parseState(nativeSetDomainDict(nativePtr, packId, tsv))
        cachedState = state
        return state
    }

    fun enCandidates(
        prefix: String,
        limit: Int = 24,
        spellCorrect: Boolean = false,
    ): List<String> {
        if (prefix.isEmpty()) return emptyList()
        val json = if (spellCorrect) {
            nativeEnCandidatesWithSpell(prefix, limit, true)
        } else {
            nativeEnCandidates(prefix, limit)
        }
        val arr = JSONArray(json)
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val w = arr.optString(i)
                if (w.isNotEmpty()) add(w)
            }
        }
    }

    fun initSwype(
        cfgBytes: ByteArray,
        weightsBytes: ByteArray,
        lexiconTsv: String,
    ): Boolean = nativeInitSwype(cfgBytes, weightsBytes, lexiconTsv)

    fun decodeEnSwype(
        coords: FloatArray,
        keyCenters: FloatArray,
        topK: Int = 12,
    ): List<String> {
        if (coords.size < 6) return emptyList()
        val json = nativeDecodeEnSwype(coords, keyCenters, topK)
        val arr = JSONArray(json)
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val w = arr.optString(i)
                if (w.isNotEmpty()) add(w)
            }
        }
    }

    fun decodeZhSwype(
        coords: FloatArray,
        keyCenters: FloatArray,
        topK: Int = 12,
    ): List<String> {
        if (coords.size < 6) return emptyList()
        val json = nativeDecodeZhSwype(nativePtr, coords, keyCenters, topK)
        val arr = JSONArray(json)
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                val w = arr.optString(i)
                if (w.isNotEmpty()) add(w)
            }
        }
    }

    fun recordCommittedWord(word: String) {
        if (word.isNotEmpty()) {
            nativeRecordCommittedWord(nativePtr, word)
        }
    }

    fun initAsr(
        cfgBytes: ByteArray,
        weightsBytes: ByteArray,
        vocabJson: String,
    ): Boolean = nativeInitAsr(cfgBytes, weightsBytes, vocabJson)

    fun unloadAsr() {
        nativeUnloadAsr()
    }

    fun transcribeAsr(pcm: FloatArray): String {
        if (pcm.isEmpty()) return ""
        return nativeTranscribeAsr(nativePtr, pcm)
    }

    private fun parseHwDecodeState(jsonStr: String): HwDecodeState {
        val obj = JSONObject(jsonStr)
        val candArr = obj.optJSONArray("candidates")
        val candidates = buildList {
            if (candArr != null) {
                for (i in 0 until candArr.length()) {
                    val s = candArr.optString(i)
                    if (s.isNotEmpty()) add(s)
                }
            }
        }
        val rolling = if (obj.isNull("rolling_commit")) null else obj.optString("rolling_commit")
        return HwDecodeState(
            bestText = obj.optString("best_text", ""),
            candidates = candidates,
            rollingCommit = rolling,
            committedStrokeCount = obj.optInt("committed_stroke_count", 0),
            activeStrokeCount = obj.optInt("active_stroke_count", 0),
        )
    }

    fun destroy() {
        if (nativePtr != 0L) {
            nativeDestroy(nativePtr)
            nativePtr = 0L
        }
    }

    private fun parseState(jsonStr: String): ImeState {
        val obj = JSONObject(jsonStr)
        val syllablesArr = obj.optJSONArray("syllables")
        val syllables = buildList {
            if (syllablesArr != null) {
                for (i in 0 until syllablesArr.length()) {
                    add(syllablesArr.getString(i))
                }
            }
        }
        val candidatesArr = obj.optJSONArray("candidates")
        val candidates = buildList {
            if (candidatesArr != null) {
                for (i in 0 until candidatesArr.length()) {
                    add(candidatesArr.getString(i))
                }
            }
        }
        val assocArr = obj.optJSONArray("associations")
        val associations = buildList {
            if (assocArr != null) {
                for (i in 0 until assocArr.length()) {
                    add(assocArr.getString(i))
                }
            }
        }
        val lockedArr = obj.optJSONArray("locked_syllables")
        val lockedSyllables = buildList {
            if (lockedArr != null) {
                for (i in 0 until lockedArr.length()) {
                    add(lockedArr.getString(i))
                }
            }
        }
        val locked = if (obj.isNull("locked_syllable")) null else obj.optString("locked_syllable")
        val committed = if (obj.isNull("committed_text")) null else obj.optString("committed_text")
        val state = ImeState(
            mode = obj.optString("mode", "chinese_t9"),
            composingDisplay = obj.optString("composing_display", ""),
            digits = obj.optString("digits", ""),
            lockedSyllable = locked,
            lockedSyllables = lockedSyllables,
            syllables = syllables,
            candidates = candidates,
            associations = associations,
            committedText = committed,
            deleteBeforeCursor = obj.optBoolean("delete_before_cursor", false),
        )
        cachedState = state
        return state
    }

    private external fun nativeCreate(): Long
    private external fun nativeDestroy(ptr: Long)
    private external fun nativeSetMode(ptr: Long, mode: Int): String
    private external fun nativeInputDigit(ptr: Long, digit: Char): String
    private external fun nativeInputExactLetter(ptr: Long, letter: Char): String
    private external fun nativeSelectSyllable(ptr: Long, syllable: String): String
    private external fun nativeSelectCandidate(ptr: Long, index: Int): String
    private external fun nativeCommitTopOrSpace(ptr: Long): String
    private external fun nativeBackspace(ptr: Long): String
    private external fun nativeClear(ptr: Long): String
    private external fun nativeGetState(ptr: Long): String
    private external fun nativeSelectAssociation(ptr: Long, index: Int): String
    private external fun nativeClearAssociations(ptr: Long): String
    private external fun nativeImportMemory(ptr: Long, data: String)
    private external fun nativeExportMemory(ptr: Long): String
    private external fun nativeForgetWord(ptr: Long, word: String): String
    private external fun nativeSetShortcuts(ptr: Long, data: String)
    private external fun nativeResolveEnKey(
        x: Float,
        y: Float,
        keysStr: String,
        rects: FloatArray,
        prefix: String,
        dynamicEnabled: Boolean,
    ): Char

    private external fun nativeResolveT9Key(
        ptr: Long,
        x: Float,
        y: Float,
        keysStr: String,
        rects: FloatArray,
    ): Char

    private external fun nativeResolveZh26Key(
        ptr: Long,
        x: Float,
        y: Float,
        keysStr: String,
        rects: FloatArray,
        dynamicEnabled: Boolean,
    ): Char

    private external fun nativeInitHandwriting(
        cfg: ByteArray,
        weights: ByteArray,
        vocab: String,
    ): Boolean

    private external fun nativeRecognizeHandwriting(
        coords: FloatArray,
        strokeLens: IntArray,
        topK: Int,
    ): String

    private external fun nativeHwPushStroke(
        ptr: Long,
        coords: FloatArray,
        startMs: Long,
        endMs: Long,
    ): String

    private external fun nativeHwUndoStroke(ptr: Long): String

    private external fun nativeHwReset(clearContext: Boolean)

    private external fun nativeLoadBinaryDict(ptr: Long, data: ByteArray): Boolean

    private external fun nativeLoadBinaryDictEnc(ptr: Long, certDer: ByteArray, data: ByteArray): Boolean

    private external fun nativeInitSwypeEnc(certDer: ByteArray, data: ByteArray): Boolean

    private external fun nativeInitHandwritingEnc(certDer: ByteArray, data: ByteArray): Boolean

    private external fun nativeInitAsrEnc(certDer: ByteArray, data: ByteArray): Boolean

    private external fun nativeUnloadHandwriting()

    private external fun nativeSetFuzzyPinyin(ptr: Long, enabled: Boolean): String

    private external fun nativeSetEmojiCandidates(ptr: Long, enabled: Boolean): String

    private external fun nativeSetSmartMemory(ptr: Long, enabled: Boolean): String

    private external fun nativeSetSessionContext(ptr: Long, appId: String, privateMode: Boolean)

    private external fun nativeSetCursorContext(ptr: Long, beforeText: String)

    private external fun nativeNotifyHostDelete(ptr: Long, deletedCodepoints: Int)

    private external fun nativeSetDomainDict(ptr: Long, packId: String, tsv: String): String

    private external fun nativeClearDomainDicts(ptr: Long): String

    private external fun nativeEnCandidates(prefix: String, limit: Int): String

    private external fun nativeEnCandidatesWithSpell(
        prefix: String,
        limit: Int,
        spellCorrect: Boolean,
    ): String

    private external fun nativeInitSwype(
        cfg: ByteArray,
        weights: ByteArray,
        lexicon: String,
    ): Boolean

    private external fun nativeDecodeEnSwype(
        coords: FloatArray,
        keyCenters: FloatArray,
        topK: Int,
    ): String

    private external fun nativeDecodeZhSwype(
        ptr: Long,
        coords: FloatArray,
        keyCenters: FloatArray,
        topK: Int,
    ): String

    private external fun nativeRecordCommittedWord(ptr: Long, word: String)

    private external fun nativeInitAsr(
        cfg: ByteArray,
        weights: ByteArray,
        vocab: String,
    ): Boolean

    private external fun nativeUnloadAsr()

    private external fun nativeTranscribeAsr(
        ptr: Long,
        pcm: FloatArray,
    ): String

    private external fun nativeInitT9Spatial(weights: ByteArray): Boolean

    private external fun nativeInitT9SpatialEnc(certDer: ByteArray, data: ByteArray): Boolean

    private external fun nativeInputT9Tap(
        ptr: Long,
        downX: Float,
        downY: Float,
        upX: Float,
        upY: Float,
        majorNorm: Float,
        minorNorm: Float,
        hasArea: Boolean,
        durMs: Float,
        ikiMs: Float,
        aspect: Float,
        rectsNorm: FloatArray,
    ): String

    companion object {
        const val MODE_CHINESE_T9 = 0
        const val MODE_ENGLISH_QWERTY = 1

        init {
            System.loadLibrary("rust_ime_core")
        }
    }
}
