pub mod asr;
pub mod assoc;
pub mod dict;
pub mod emoji;
pub mod en_dict;
pub mod engine;
pub mod handwriting;
pub mod hitbox;
pub mod pack_crypto;
pub(crate) mod pack_key;
pub mod pack_loader;
pub mod swype;
pub mod t9;
pub mod t9_spatial;

pub use engine::{ImeEngine, ImeMode, ImeState};
pub use handwriting::HandwritingBackend;

#[cfg(target_os = "android")]
#[allow(non_snake_case)]
pub(crate) mod android_jni {
    use std::sync::Mutex;

    use jni::objects::{JByteArray, JFloatArray, JIntArray, JObject, JString};
    use jni::sys::{jboolean, jchar, jfloat, jint, jlong, jstring};
    use jni::JNIEnv;

    use crate::engine::{ImeEngine, ImeMode, ImeState};
    use crate::hitbox::{resolve_en_key, resolve_t9_key, resolve_zh26_key, KeyRect};

    fn state_to_jstring<'local>(env: &mut JNIEnv<'local>, state: &ImeState) -> jstring {
        let json = serde_json::to_string(state).unwrap_or_else(|_| "{}".to_string());
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    unsafe fn with_engine<F>(ptr: jlong, f: F) -> ImeState
    where
        F: FnOnce(&mut ImeEngine) -> ImeState,
    {
        if ptr == 0 {
            return ImeEngine::new().get_state();
        }
        let mutex = &*(ptr as *const Mutex<ImeEngine>);
        match mutex.lock() {
            Ok(mut guard) => f(&mut guard),
            Err(poisoned) => f(&mut poisoned.into_inner()),
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeCreate<'local>(
        _env: JNIEnv<'local>,
        _this: JObject<'local>,
    ) -> jlong {
        let boxed = Box::new(Mutex::new(ImeEngine::new()));
        Box::into_raw(boxed) as jlong
    }

    pub(crate) extern "system" fn jni_fn_nativeDestroy<'local>(
        _env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) {
        if ptr != 0 {
            unsafe {
                drop(Box::from_raw(ptr as *mut Mutex<ImeEngine>));
            }
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeSetMode<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        mode: jint,
    ) -> jstring {
        let target = if mode == 1 {
            ImeMode::EnglishQwerty
        } else {
            ImeMode::ChineseT9
        };
        let state = unsafe { with_engine(ptr, |eng| eng.set_mode(target)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeInputDigit<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        digit: jchar,
    ) -> jstring {
        let ch = char::from_u32(digit as u32).unwrap_or('\0');
        let state = unsafe { with_engine(ptr, |eng| eng.input_t9_digit(ch)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeInputExactLetter<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        letter: jchar,
    ) -> jstring {
        let ch = char::from_u32(letter as u32).unwrap_or('\0');
        let state = unsafe { with_engine(ptr, |eng| eng.input_exact_pinyin_letter(ch)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeSelectSyllable<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        syllable: JString<'local>,
    ) -> jstring {
        let syl_str: String = env
            .get_string(&syllable)
            .map(|s| s.into())
            .unwrap_or_default();
        let state = unsafe { with_engine(ptr, |eng| eng.select_syllable(&syl_str)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeSelectCandidate<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        index: jint,
    ) -> jstring {
        let state = if index < 0 {
            unsafe { with_engine(ptr, |eng| eng.get_state()) }
        } else {
            unsafe { with_engine(ptr, |eng| eng.select_candidate(index as usize)) }
        };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeCommitTopOrSpace<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.commit_top_or_space()) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeBackspace<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.backspace()) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeClear<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.clear_composing()) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeGetState<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.get_state()) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeSelectAssociation<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        index: jint,
    ) -> jstring {
        let state = if index < 0 {
            unsafe { with_engine(ptr, |eng| eng.get_state()) }
        } else {
            unsafe { with_engine(ptr, |eng| eng.select_association(index as usize)) }
        };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeClearAssociations<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.clear_associations()) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeImportMemory<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        data: JString<'local>,
    ) {
        if ptr == 0 {
            return;
        }
        let text: String = env.get_string(&data).map(|s| s.into()).unwrap_or_default();
        if text.is_empty() {
            return;
        }
        unsafe {
            let mutex = &*(ptr as *const Mutex<ImeEngine>);
            match mutex.lock() {
                Ok(mut guard) => guard.import_memory_tsv(&text),
                Err(poisoned) => poisoned.into_inner().import_memory_tsv(&text),
            }
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeExportMemory<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) -> jstring {
        if ptr == 0 {
            return env
                .new_string("")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }
        let data = unsafe {
            let mutex = &*(ptr as *const Mutex<ImeEngine>);
            match mutex.lock() {
                Ok(guard) => guard.export_memory_tsv(),
                Err(poisoned) => poisoned.into_inner().export_memory_tsv(),
            }
        };
        env.new_string(data)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    pub(crate) extern "system" fn jni_fn_nativeForgetWord<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        word: JString<'local>,
    ) -> jstring {
        let w: String = env.get_string(&word).map(|s| s.into()).unwrap_or_default();
        let state = unsafe { with_engine(ptr, |eng| eng.forget_word(&w)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeSetShortcuts<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        data: JString<'local>,
    ) {
        if ptr == 0 {
            return;
        }
        let text: String = env.get_string(&data).map(|s| s.into()).unwrap_or_default();
        unsafe {
            let mutex = &*(ptr as *const Mutex<ImeEngine>);
            match mutex.lock() {
                Ok(mut guard) => guard.set_shortcuts_tsv(&text),
                Err(poisoned) => poisoned.into_inner().set_shortcuts_tsv(&text),
            }
        }
    }

    fn parse_key_rects<'local>(
        env: &mut JNIEnv<'local>,
        keys_str: &JString<'local>,
        rects: &JFloatArray<'local>,
    ) -> Vec<KeyRect> {
        let keys: String = env.get_string(keys_str).map(|s| s.into()).unwrap_or_default();
        let len = env.get_array_length(rects).unwrap_or(0).max(0) as usize;
        if len == 0 || keys.is_empty() {
            return Vec::new();
        }
        let mut buf = vec![0.0f32; len];
        if env.get_float_array_region(rects, 0, &mut buf).is_err() {
            return Vec::new();
        }
        keys.chars()
            .zip(buf.chunks_exact(4))
            .map(|(key, c)| KeyRect {
                key,
                cx: c[0],
                cy: c[1],
                w: c[2],
                h: c[3],
            })
            .collect()
    }

    pub(crate) extern "system" fn jni_fn_nativeResolveEnKey<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        x: jfloat,
        y: jfloat,
        keys_str: JString<'local>,
        rects: JFloatArray<'local>,
        prefix: JString<'local>,
        dynamic_enabled: jboolean,
    ) -> jchar {
        let key_rects = parse_key_rects(&mut env, &keys_str, &rects);
        let prefix_str: String = env
            .get_string(&prefix)
            .map(|s| s.into())
            .unwrap_or_default();
        resolve_en_key(x, y, &key_rects, &prefix_str, dynamic_enabled != 0)
            .map(|c| c as jchar)
            .unwrap_or(0)
    }

    pub(crate) extern "system" fn jni_fn_nativeResolveT9Key<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        x: jfloat,
        y: jfloat,
        keys_str: JString<'local>,
        rects: JFloatArray<'local>,
    ) -> jchar {
        let key_rects = parse_key_rects(&mut env, &keys_str, &rects);
        let digits = unsafe { with_engine(ptr, |eng| eng.get_state()) }.digits;
        resolve_t9_key(x, y, &key_rects, &digits)
            .map(|c| c as jchar)
            .unwrap_or(0)
    }

    pub(crate) extern "system" fn jni_fn_nativeResolveZh26Key<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        x: jfloat,
        y: jfloat,
        keys_str: JString<'local>,
        rects: JFloatArray<'local>,
        dynamic_enabled: jboolean,
    ) -> jchar {
        let key_rects = parse_key_rects(&mut env, &keys_str, &rects);
        let prefix = if ptr == 0 {
            String::new()
        } else {
            let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
            match mutex.lock() {
                Ok(guard) => guard.pinned_letter_prefix(),
                Err(poisoned) => poisoned.into_inner().pinned_letter_prefix(),
            }
        };
        resolve_zh26_key(x, y, &key_rects, &prefix, dynamic_enabled != 0)
            .map(|c| c as jchar)
            .unwrap_or(0)
    }

    pub(crate) extern "system" fn jni_fn_nativeInitHandwriting<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        cfg: JByteArray<'local>,
        weights: JByteArray<'local>,
        vocab: JString<'local>,
    ) -> jboolean {
        let Ok(cfg_bytes) = env.convert_byte_array(&cfg) else {
            return 0;
        };
        let Ok(weights_bytes) = env.convert_byte_array(&weights) else {
            return 0;
        };
        let vocab_str: String = env.get_string(&vocab).map(|s| s.into()).unwrap_or_default();
        if crate::handwriting::init_global_handwriting(&cfg_bytes, weights_bytes, &vocab_str).is_ok()
        {
            1
        } else {
            0
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeRecognizeHandwriting<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        coords: JFloatArray<'local>,
        stroke_lens: JIntArray<'local>,
        top_k: jint,
    ) -> jstring {
        let coords_len = env.get_array_length(&coords).unwrap_or(0).max(0) as usize;
        let lens_len = env.get_array_length(&stroke_lens).unwrap_or(0).max(0) as usize;
        if coords_len < 2 || lens_len == 0 {
            return env
                .new_string("[]")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }
        let mut flat_coords = vec![0.0f32; coords_len];
        let mut raw_lens = vec![0i32; lens_len];
        if env.get_float_array_region(&coords, 0, &mut flat_coords).is_err()
            || env.get_int_array_region(&stroke_lens, 0, &mut raw_lens).is_err()
        {
            return env
                .new_string("[]")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }

        let mut strokes: Vec<Vec<(f32, f32)>> = Vec::with_capacity(lens_len);
        let mut cursor = 0usize;
        for &cnt in &raw_lens {
            let pts_count = cnt.max(0) as usize;
            let mut st = Vec::with_capacity(pts_count);
            for _ in 0..pts_count {
                if cursor + 1 < flat_coords.len() {
                    st.push((flat_coords[cursor], flat_coords[cursor + 1]));
                    cursor += 2;
                }
            }
            if !st.is_empty() {
                strokes.push(st);
            }
        }

        let k = top_k.clamp(1, 20) as usize;
        let candidates: Vec<String> = crate::handwriting::recognize_global_strokes(&strokes, k)
            .into_iter()
            .map(|(text, _)| text)
            .collect();
        let json = serde_json::to_string(&candidates).unwrap_or_else(|_| "[]".to_string());
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    fn decode_state_to_jstring<'local>(
        env: &JNIEnv<'local>,
        state: &crate::handwriting::HwDecodeState,
    ) -> jstring {
        let json = serde_json::to_string(state).unwrap_or_else(|_| "{}".to_string());
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    pub(crate) extern "system" fn jni_fn_nativeHwPushStroke<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        _ptr: jlong,
        coords: JFloatArray<'local>,
        start_ms: jlong,
        end_ms: jlong,
    ) -> jstring {
        let coords_len = env.get_array_length(&coords).unwrap_or(0).max(0) as usize;
        let mut points = Vec::with_capacity(coords_len / 2);
        if coords_len >= 2 {
            let mut buf = vec![0.0f32; coords_len];
            if env.get_float_array_region(&coords, 0, &mut buf).is_ok() {
                for pair in buf.chunks_exact(2) {
                    points.push((pair[0], pair[1]));
                }
            }
        }
        let mut state = crate::handwriting::hw_push_stroke(crate::handwriting::TimedStroke {
            points,
            start_ms: start_ms.max(0) as u64,
            end_ms: end_ms.max(0) as u64,
        });
        crate::emoji::inject_emojis_into_words(
            &mut state.candidates,
            crate::emoji::global_emoji_candidates_enabled(),
            14,
        );
        decode_state_to_jstring(&env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeHwUndoStroke<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        _ptr: jlong,
    ) -> jstring {
        let mut state = crate::handwriting::hw_undo_stroke();
        crate::emoji::inject_emojis_into_words(
            &mut state.candidates,
            crate::emoji::global_emoji_candidates_enabled(),
            14,
        );
        decode_state_to_jstring(&env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeHwReset<'local>(
        _env: JNIEnv<'local>,
        _this: JObject<'local>,
        clear_context: jboolean,
    ) {
        crate::handwriting::hw_reset(clear_context != 0);
    }

    fn load_binary_dict_bytes(ptr: jlong, bytes: &[u8]) -> bool {
        let hw_ok = crate::handwriting::set_hw_binary_dict(bytes).is_ok();
        if ptr == 0 {
            return hw_ok;
        }
        let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
        let eng_ok = match mutex.lock() {
            Ok(mut guard) => guard.load_binary_dict(bytes).is_ok(),
            Err(poisoned) => poisoned.into_inner().load_binary_dict(bytes).is_ok(),
        };
        eng_ok && hw_ok
    }

    pub(crate) extern "system" fn jni_fn_nativeLoadBinaryDict<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        data: JByteArray<'local>,
    ) -> jboolean {
        let Ok(bytes) = env.convert_byte_array(&data) else {
            return 0;
        };
        if load_binary_dict_bytes(ptr, &bytes) { 1 } else { 0 }
    }

    pub(crate) extern "system" fn jni_fn_nativeUnloadHandwriting<'local>(
        _env: JNIEnv<'local>,
        _this: JObject<'local>,
    ) {
        crate::handwriting::unload_global_handwriting();
    }

    pub(crate) extern "system" fn jni_fn_nativeSetFuzzyPinyin<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        enabled: jboolean,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.set_fuzzy_pinyin(enabled != 0)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeSetEmojiCandidates<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        enabled: jboolean,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.set_emoji_candidates(enabled != 0)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeEnCandidates<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        prefix: JString<'local>,
        limit: jint,
    ) -> jstring {
        let prefix_str: String = env.get_string(&prefix).map(|s| s.into()).unwrap_or_default();
        let max_k = limit.clamp(1, 60) as usize;
        let words = crate::en_dict::en_completions(&prefix_str, max_k);
        let json = serde_json::to_string(&words).unwrap_or_else(|_| "[]".to_string());
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    pub(crate) extern "system" fn jni_fn_nativeEnCandidatesWithSpell<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        prefix: JString<'local>,
        limit: jint,
        spell_correct: jboolean,
    ) -> jstring {
        let prefix_str: String = env.get_string(&prefix).map(|s| s.into()).unwrap_or_default();
        let max_k = limit.clamp(1, 60) as usize;
        let words =
            crate::en_dict::en_candidates_with_spell(&prefix_str, max_k, spell_correct != 0);
        let json = serde_json::to_string(&words).unwrap_or_else(|_| "[]".to_string());
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    pub(crate) extern "system" fn jni_fn_nativeSetDomainDict<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        pack_id: JString<'local>,
        tsv: JString<'local>,
    ) -> jstring {
        let id_str: String = env.get_string(&pack_id).map(|s| s.into()).unwrap_or_default();
        let tsv_str: String = env.get_string(&tsv).map(|s| s.into()).unwrap_or_default();
        let state = unsafe { with_engine(ptr, |eng| eng.set_domain_dict(&id_str, &tsv_str)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeClearDomainDicts<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.clear_domain_dicts()) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeInitSwype<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        cfg: JByteArray<'local>,
        weights: JByteArray<'local>,
        lexicon: JString<'local>,
    ) -> jboolean {
        let Ok(cfg_bytes) = env.convert_byte_array(&cfg) else {
            return 0;
        };
        let Ok(weights_bytes) = env.convert_byte_array(&weights) else {
            return 0;
        };
        let lexicon_str: String = env
            .get_string(&lexicon)
            .map(|s| s.into())
            .unwrap_or_default();
        if crate::swype::init_global_swype(&cfg_bytes, weights_bytes, &lexicon_str).is_ok() {
            1
        } else {
            0
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeDecodeEnSwype<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        coords: JFloatArray<'local>,
        key_centers: JFloatArray<'local>,
        top_k: jint,
    ) -> jstring {
        let coords_len = env.get_array_length(&coords).unwrap_or(0).max(0) as usize;
        if coords_len < 6 {
            return env
                .new_string("[]")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }
        let mut raw_coords = vec![0.0f32; coords_len];
        if env
            .get_float_array_region(&coords, 0, &mut raw_coords)
            .is_err()
        {
            return env
                .new_string("[]")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }
        let points: Vec<swype_infer::RawPoint> = raw_coords
            .chunks_exact(3)
            .map(|c| swype_infer::RawPoint {
                x: c[0],
                y: c[1],
                t_ms: c[2],
            })
            .collect();

        let kc_len = env.get_array_length(&key_centers).unwrap_or(0).max(0) as usize;
        let centers: Option<[[f32; 2]; 26]> = if kc_len == 52 {
            let mut kc_buf = [0.0f32; 52];
            if env
                .get_float_array_region(&key_centers, 0, &mut kc_buf)
                .is_ok()
            {
                let mut arr = [[0.0f32; 2]; 26];
                for i in 0..26 {
                    arr[i] = [kc_buf[i * 2], kc_buf[i * 2 + 1]];
                }
                Some(arr)
            } else {
                None
            }
        } else {
            None
        };

        let k = top_k.clamp(1, 16) as usize;
        let words = crate::swype::decode_global_swype(&points, centers, k);
        let json = serde_json::to_string(&words).unwrap_or_else(|_| "[]".to_string());
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    pub(crate) extern "system" fn jni_fn_nativeDecodeZhSwype<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        coords: JFloatArray<'local>,
        key_centers: JFloatArray<'local>,
        top_k: jint,
    ) -> jstring {
        let coords_len = env.get_array_length(&coords).unwrap_or(0).max(0) as usize;
        if ptr == 0 || coords_len < 6 {
            return env
                .new_string("[]")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }
        let mut raw_coords = vec![0.0f32; coords_len];
        if env
            .get_float_array_region(&coords, 0, &mut raw_coords)
            .is_err()
        {
            return env
                .new_string("[]")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }
        let points: Vec<swype_infer::RawPoint> = raw_coords
            .chunks_exact(3)
            .map(|c| swype_infer::RawPoint {
                x: c[0],
                y: c[1],
                t_ms: c[2],
            })
            .collect();

        let kc_len = env.get_array_length(&key_centers).unwrap_or(0).max(0) as usize;
        let centers: Option<[[f32; 2]; 26]> = if kc_len == 52 {
            let mut kc_buf = [0.0f32; 52];
            if env
                .get_float_array_region(&key_centers, 0, &mut kc_buf)
                .is_ok()
            {
                let mut arr = [[0.0f32; 2]; 26];
                for i in 0..26 {
                    arr[i] = [kc_buf[i * 2], kc_buf[i * 2 + 1]];
                }
                Some(arr)
            } else {
                None
            }
        } else {
            None
        };

        let hyps = crate::swype::decode_global_zh_swype_pinyins(&points, centers, 8);
        if hyps.is_empty() {
            return env
                .new_string("[]")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut());
        }
        let k = top_k.clamp(1, 16) as usize;
        let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
        let words = match mutex.lock() {
            Ok(guard) => guard.rank_zh_swype_candidates(&hyps, k),
            Err(poisoned) => poisoned.into_inner().rank_zh_swype_candidates(&hyps, k),
        };
        let json = serde_json::to_string(&words).unwrap_or_else(|_| "[]".to_string());
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    pub(crate) extern "system" fn jni_fn_nativeRecordCommittedWord<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        word: JString<'local>,
    ) {
        if ptr == 0 {
            return;
        }
        let text: String = env.get_string(&word).map(|s| s.into()).unwrap_or_default();
        if text.is_empty() {
            return;
        }
        let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
        match mutex.lock() {
            Ok(mut guard) => guard.record_committed_word(&text),
            Err(poisoned) => poisoned.into_inner().record_committed_word(&text),
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeSetSmartMemory<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        enabled: jboolean,
    ) -> jstring {
        let state = unsafe { with_engine(ptr, |eng| eng.set_smart_memory(enabled != 0)) };
        state_to_jstring(&mut env, &state)
    }

    pub(crate) extern "system" fn jni_fn_nativeSetSessionContext<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        app_id: JString<'local>,
        private_mode: jboolean,
    ) {
        if ptr == 0 {
            return;
        }
        let app: String = env.get_string(&app_id).map(|s| s.into()).unwrap_or_default();
        let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
        match mutex.lock() {
            Ok(mut guard) => guard.set_session_context(&app, private_mode != 0),
            Err(poisoned) => poisoned.into_inner().set_session_context(&app, private_mode != 0),
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeSetCursorContext<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        before_text: JString<'local>,
    ) {
        if ptr == 0 {
            return;
        }
        let text: String = env
            .get_string(&before_text)
            .map(|s| s.into())
            .unwrap_or_default();
        let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
        match mutex.lock() {
            Ok(mut guard) => guard.set_cursor_context(&text),
            Err(poisoned) => poisoned.into_inner().set_cursor_context(&text),
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeNotifyHostDelete<'local>(
        _env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        deleted_codepoints: jint,
    ) {
        if ptr == 0 || deleted_codepoints <= 0 {
            return;
        }
        let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
        match mutex.lock() {
            Ok(mut guard) => guard.notify_host_delete(deleted_codepoints as usize),
            Err(poisoned) => poisoned
                .into_inner()
                .notify_host_delete(deleted_codepoints as usize),
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeInitAsr<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        cfg: JByteArray<'local>,
        weights: JByteArray<'local>,
        vocab: JString<'local>,
    ) -> jboolean {
        let Ok(cfg_bytes) = env.convert_byte_array(&cfg) else {
            return 0;
        };
        let Ok(weights_bytes) = env.convert_byte_array(&weights) else {
            return 0;
        };
        let vocab_str: String = env
            .get_string(&vocab)
            .map(|s| s.into())
            .unwrap_or_default();
        if crate::asr::init_global_asr(&cfg_bytes, weights_bytes, &vocab_str).is_ok() {
            1
        } else {
            0
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeUnloadAsr<'local>(
        _env: JNIEnv<'local>,
        _this: JObject<'local>,
    ) {
        crate::asr::unload_global_asr();
    }

    pub(crate) extern "system" fn jni_fn_nativeTranscribeAsr<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        pcm: JFloatArray<'local>,
    ) -> jstring {
        let empty = |env: &JNIEnv<'local>| {
            env.new_string("")
                .map(|s| s.into_raw())
                .unwrap_or(std::ptr::null_mut())
        };
        let len = env.get_array_length(&pcm).unwrap_or(0).max(0) as usize;
        if len == 0 {
            return empty(&env);
        }
        let mut buf = vec![0.0f32; len];
        if env.get_float_array_region(&pcm, 0, &mut buf).is_err() {
            return empty(&env);
        }
        // Stage 1: VAD + Fbank + neural forward pass WITHOUT holding ImeEngine lock.
        let (logits, t_out, vocab_size) = match crate::asr::forward_global_asr_pcm(&buf) {
            Ok(Some(res)) => res,
            _ => return empty(&env),
        };
        // Stage 2: briefly lock ImeEngine only for fast Bigram LM prefix beam decode.
        let text = if ptr != 0 {
            let mutex = unsafe { &*(ptr as *const Mutex<ImeEngine>) };
            match mutex.lock() {
                Ok(guard) => {
                    crate::asr::decode_global_asr_logits(&logits, t_out, vocab_size, Some(guard.dict()))
                }
                Err(poisoned) => crate::asr::decode_global_asr_logits(
                    &logits,
                    t_out,
                    vocab_size,
                    Some(poisoned.into_inner().dict()),
                ),
            }
        } else {
            crate::asr::decode_global_asr_logits(&logits, t_out, vocab_size, None)
        };
        env.new_string(text)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    fn decrypt_items(
        env: &mut JNIEnv,
        kind: u8,
        cert_der: JByteArray,
        data: JByteArray,
    ) -> Option<(Vec<u8>, Vec<(usize, usize)>)> {
        let Ok(mut cert) = env.convert_byte_array(&cert_der) else {
            return None;
        };
        let Ok(mut blob) = env.convert_byte_array(&data) else {
            crate::pack_crypto::zeroize(&mut cert);
            return None;
        };
        let res = crate::pack_loader::decrypt_and_unpack(&cert, kind, &blob);
        crate::pack_crypto::zeroize(&mut cert);
        crate::pack_crypto::zeroize(&mut blob);
        res
    }

    pub(crate) extern "system" fn jni_fn_nativeLoadBinaryDictEnc<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        cert_der: JByteArray<'local>,
        data: JByteArray<'local>,
    ) -> jboolean {
        match decrypt_items(&mut env, 3, cert_der, data) {
            Some((mut inner, ranges)) if ranges.len() == 1 => {
                let ok = load_binary_dict_bytes(ptr, &inner[ranges[0].0..ranges[0].1]);
                crate::pack_crypto::zeroize(&mut inner);
                if ok { 1 } else { 0 }
            }
            Some((mut inner, _)) => {
                crate::pack_crypto::zeroize(&mut inner);
                0
            }
            None => 0,
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeInitSwypeEnc<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        cert_der: JByteArray<'local>,
        data: JByteArray<'local>,
    ) -> jboolean {
        match decrypt_items(&mut env, 0, cert_der, data) {
            Some((mut inner, ranges)) if ranges.len() == 3 => {
                let cfg = &inner[ranges[0].0..ranges[0].1];
                let weights = &inner[ranges[1].0..ranges[1].1];
                let lex = std::str::from_utf8(&inner[ranges[2].0..ranges[2].1]).unwrap_or("");
                let ok = crate::swype::init_global_swype(cfg, weights.to_vec(), lex).is_ok();
                crate::pack_crypto::zeroize(&mut inner);
                if ok { 1 } else { 0 }
            }
            Some((mut inner, _)) => {
                crate::pack_crypto::zeroize(&mut inner);
                0
            }
            None => 0,
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeInitHandwritingEnc<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        cert_der: JByteArray<'local>,
        data: JByteArray<'local>,
    ) -> jboolean {
        match decrypt_items(&mut env, 1, cert_der, data) {
            Some((mut inner, ranges)) if ranges.len() == 3 => {
                let cfg = &inner[ranges[0].0..ranges[0].1];
                let weights = &inner[ranges[1].0..ranges[1].1];
                let vocab = std::str::from_utf8(&inner[ranges[2].0..ranges[2].1]).unwrap_or("");
                let ok = crate::handwriting::init_global_handwriting(cfg, weights.to_vec(), vocab).is_ok();
                crate::pack_crypto::zeroize(&mut inner);
                if ok { 1 } else { 0 }
            }
            Some((mut inner, _)) => {
                crate::pack_crypto::zeroize(&mut inner);
                0
            }
            None => 0,
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeInitAsrEnc<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        cert_der: JByteArray<'local>,
        data: JByteArray<'local>,
    ) -> jboolean {
        match decrypt_items(&mut env, 2, cert_der, data) {
            Some((mut inner, ranges)) if ranges.len() == 3 => {
                let cfg = &inner[ranges[0].0..ranges[0].1];
                let weights = &inner[ranges[1].0..ranges[1].1];
                let vocab = std::str::from_utf8(&inner[ranges[2].0..ranges[2].1]).unwrap_or("");
                let ok = crate::asr::init_global_asr(cfg, weights.to_vec(), vocab).is_ok();
                crate::pack_crypto::zeroize(&mut inner);
                if ok { 1 } else { 0 }
            }
            Some((mut inner, _)) => {
                crate::pack_crypto::zeroize(&mut inner);
                0
            }
            None => 0,
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeInitT9Spatial<'local>(
        env: JNIEnv<'local>,
        _this: JObject<'local>,
        weights: JByteArray<'local>,
    ) -> jboolean {
        let Ok(bytes) = env.convert_byte_array(weights) else {
            return 0;
        };
        if crate::t9_spatial::init_global_t9_spatial(&bytes).is_ok() {
            1
        } else {
            0
        }
    }

    pub(crate) extern "system" fn jni_fn_nativeInitT9SpatialEnc<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        cert_der: JByteArray<'local>,
        data: JByteArray<'local>,
    ) -> jboolean {
        match decrypt_items(&mut env, 4, cert_der, data) {
            Some((mut inner, ranges)) if ranges.len() == 1 => {
                let weights = &inner[ranges[0].0..ranges[0].1];
                let ok = crate::t9_spatial::init_global_t9_spatial(weights).is_ok();
                crate::pack_crypto::zeroize(&mut inner);
                if ok { 1 } else { 0 }
            }
            Some((mut inner, _)) => {
                crate::pack_crypto::zeroize(&mut inner);
                0
            }
            None => 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) extern "system" fn jni_fn_nativeInputT9Tap<'local>(
        mut env: JNIEnv<'local>,
        _this: JObject<'local>,
        ptr: jlong,
        down_x: jfloat,
        down_y: jfloat,
        up_x: jfloat,
        up_y: jfloat,
        major_norm: jfloat,
        minor_norm: jfloat,
        has_area: jboolean,
        dur_ms: jfloat,
        iki_ms: jfloat,
        aspect: jfloat,
        rects_norm: JFloatArray<'local>,
    ) -> jstring {
        let mut rect_buf = [0.0f32; 36];
        let mut key_rects = [[0.0f32; 4]; 9];
        if env.get_float_array_region(rects_norm, 0, &mut rect_buf).is_ok() {
            for k in 0..9 {
                key_rects[k] = [
                    rect_buf[k * 4],
                    rect_buf[k * 4 + 1],
                    rect_buf[k * 4 + 2],
                    rect_buf[k * 4 + 3],
                ];
            }
        } else {
            for k in 0..9 {
                let c = (k % 3) as f32;
                let r = (k / 3) as f32;
                key_rects[k] = [c / 3.0, r / 3.0, (c + 1.0) / 3.0, (r + 1.0) / 3.0];
            }
        }
        let tap = crate::t9_spatial::RawT9Tap {
            down_x,
            down_y,
            up_x,
            up_y,
            major_norm,
            minor_norm,
            has_area: has_area != 0,
            dur_ms,
            iki_ms,
        };
        let state = unsafe {
            with_engine(ptr, |eng| eng.input_t9_tap(tap, &key_rects, aspect))
        };
        state_to_jstring(&mut env, &state)
    }
}

#[cfg(target_os = "android")]
mod jni_table;

#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn JNI_OnLoad(
    vm: *mut jni::sys::JavaVM,
    _reserved: *mut std::ffi::c_void,
) -> jni::sys::jint {
    let vm = match jni::JavaVM::from_raw(vm) {
        Ok(v) => v,
        Err(_) => return -1,
    };
    let mut guard = match vm.attach_current_thread() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    let cls = match guard.find_class("com/rustime/NativeIme") {
        Ok(c) => c,
        Err(_) => return -1,
    };
    let methods = jni_table::native_methods();
    if guard.register_native_methods(cls, &methods).is_err() {
        return -1;
    }
    0x0001_0006
}
