//! Offline Bayesian dynamic touch target (hitbox) resolver.
//!
//! Inspired by iOS usability-guided key-target resizing and AOSP LatinIME's
//! proximity detector: decouples drawn key bounds from touch hitboxes using
//! spatial Gaussian decay + lightweight offline letter n-gram probabilities,
//! with a strict inner-core safety guardrail so deliberate center taps are
//! never overridden.

use crate::en_dict::has_en_prefix;
use crate::t9::{
    is_valid_prefix, is_valid_syllable, pinyin_continuation_weight, pinyin_initial_weight,
};

#[derive(Debug, Clone, Copy)]
pub struct KeyRect {
    pub key: char,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

/// Shared QWERTY spatial + Bayesian language-prior resolver with inner-core guardrail.
fn resolve_qwerty_key<F>(
    x: f32,
    y: f32,
    keys: &[KeyRect],
    clean_prefix: &str,
    lambda_empty: f32,
    lambda_active: f32,
    dynamic_enabled: bool,
    scorer: F,
) -> Option<char>
where
    F: Fn(char, &str) -> f32,
{
    if keys.is_empty() {
        return None;
    }

    // 1. Find geometrically closest key using normalized distance.
    let mut best_idx = 0usize;
    let mut best_norm_dist2 = f32::INFINITY;
    for (idx, k) in keys.iter().enumerate() {
        let w = k.w.max(1.0);
        let h = k.h.max(1.0);
        let dx = (x - k.cx) / w;
        let dy = (y - k.cy) / h;
        let d2 = dx * dx + dy * dy;
        if d2 < best_norm_dist2 {
            best_norm_dist2 = d2;
            best_idx = idx;
        }
    }

    let nearest = keys[best_idx];
    // Reject touches completely outside the keyboard area (> 1.4x key size from nearest).
    if (x - nearest.cx).abs() > nearest.w.max(1.0) * 1.4
        || (y - nearest.cy).abs() > nearest.h.max(1.0) * 1.4
    {
        return None;
    }

    // 2. Guardrail: if disabled (e.g. password box) or touch is in inner 56% core,
    // never override the physical key.
    let ndx = (x - nearest.cx).abs() / nearest.w.max(1.0);
    let ndy = (y - nearest.cy).abs() / nearest.h.max(1.0);
    if !dynamic_enabled || (ndx <= 0.28 && ndy <= 0.28) {
        return Some(nearest.key);
    }

    // 3. Evaluate Bayesian posterior score in the boundary zone:
    //    score(k) = -2.5 * ((dx/w)^2 + (dy/h)^2) + lambda * log_p(k | prefix)
    let lambda = if clean_prefix.is_empty() {
        lambda_empty
    } else {
        lambda_active
    };

    let mut chosen = nearest.key;
    let mut best_score = f32::NEG_INFINITY;
    for k in keys {
        let w = k.w.max(1.0);
        let h = k.h.max(1.0);
        let dx = (x - k.cx) / w;
        let dy = (y - k.cy) / h;
        if dx.abs() > 0.85 || dy.abs() > 0.85 {
            continue;
        }
        let spatial_term = -2.5 * (dx * dx + dy * dy);
        let ling_term = lambda * scorer(k.key, clean_prefix);
        let total = spatial_term + ling_term;
        if total > best_score {
            best_score = total;
            chosen = k.key;
        }
    }

    Some(chosen)
}

/// Resolves an English QWERTY touch `(x, y)` against key rectangles using
/// spatial distance + offline English unigram/bigram/trigram priors.
pub fn resolve_en_key(
    x: f32,
    y: f32,
    keys: &[KeyRect],
    prefix: &str,
    dynamic_enabled: bool,
) -> Option<char> {
    let clean_prefix: String = prefix
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    resolve_qwerty_key(
        x,
        y,
        keys,
        &clean_prefix,
        0.12,
        0.28,
        dynamic_enabled,
        english_next_log_prob,
    )
}

/// Resolves a 26-key Chinese Pinyin touch `(x, y)` against key rectangles using
/// spatial distance + Mandarin Pinyin continuation/initial priors (with mixed English fallback).
pub fn resolve_zh26_key(
    x: f32,
    y: f32,
    keys: &[KeyRect],
    current_pinyin: &str,
    dynamic_enabled: bool,
) -> Option<char> {
    let tail = current_pinyin.rsplit('\'').next().unwrap_or("");
    let clean_prefix: String = tail
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    resolve_qwerty_key(
        x,
        y,
        keys,
        &clean_prefix,
        0.14,
        0.30,
        dynamic_enabled,
        pinyin_next_log_prob,
    )
}

/// Resolves a T9 digit key touch `(x, y)` eliminating dead margin gaps between keys
/// and slightly favoring digits that extend a valid pinyin syllable near key borders.
pub fn resolve_t9_key(x: f32, y: f32, keys: &[KeyRect], current_digits: &str) -> Option<char> {
    if keys.is_empty() {
        return None;
    }

    let mut nearest_idx = 0usize;
    let mut best_d2 = f32::INFINITY;
    for (idx, k) in keys.iter().enumerate() {
        let w = k.w.max(1.0);
        let h = k.h.max(1.0);
        let dx = (x - k.cx) / w;
        let dy = (y - k.cy) / h;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            nearest_idx = idx;
        }
    }

    let nearest = keys[nearest_idx];
    if (x - nearest.cx).abs() > nearest.w.max(1.0) * 1.25
        || (y - nearest.cy).abs() > nearest.h.max(1.0) * 1.25
    {
        return None;
    }

    // Inner core guardrail for T9 keys: center 70% never overridden.
    let ndx = (x - nearest.cx).abs() / nearest.w.max(1.0);
    let ndy = (y - nearest.cy).abs() / nearest.h.max(1.0);
    if ndx <= 0.35 && ndy <= 0.35 {
        return Some(nearest.key);
    }

    // Near boundary: apply tiny prior favoring '2'..='9' if currently composing,
    // and slightly penalizing '1' unless tapped squarely on key '1'.
    let mut chosen = nearest.key;
    let mut best_score = f32::NEG_INFINITY;
    let composing = !current_digits.is_empty();
    for k in keys {
        let w = k.w.max(1.0);
        let h = k.h.max(1.0);
        let dx = (x - k.cx) / w;
        let dy = (y - k.cy) / h;
        if dx.abs() > 0.72 || dy.abs() > 0.72 {
            continue;
        }
        let mut score = -3.0 * (dx * dx + dy * dy);
        if composing && k.key == '1' {
            score -= 0.35;
        } else if ('2'..='9').contains(&k.key) && can_extend_pinyin_digit(current_digits, k.key) {
            score += 0.12;
        }
        if score > best_score {
            best_score = score;
            chosen = k.key;
        }
    }
    Some(chosen)
}

fn can_extend_pinyin_digit(current_digits: &str, next_digit: char) -> bool {
    let tail = current_digits.rsplit('\'').next().unwrap_or("");
    if tail.is_empty() {
        return true;
    }
    // Check if any letter of next_digit keeps at least a 2-char valid prefix with last digit.
    let letters = crate::t9::t9_digit_letters(next_digit);
    let prev_letters = tail
        .chars()
        .last()
        .map(crate::t9::t9_digit_letters)
        .unwrap_or("");
    if prev_letters.is_empty() {
        return true;
    }
    for p in prev_letters.chars() {
        for c in letters.chars() {
            let mut pair = String::with_capacity(2);
            pair.push(p);
            pair.push(c);
            if is_valid_prefix(&pair) {
                return true;
            }
        }
    }
    false
}

fn pinyin_next_log_prob(next: char, chunk: &str) -> f32 {
    let ch = next.to_ascii_lowercase();
    if !ch.is_ascii_lowercase() {
        return -3.2;
    }
    let init = pinyin_initial_weight(ch);
    if chunk.is_empty() {
        return match init {
            Some(w) => -1.25 + (w as f32 / 100.0) * 1.05,
            None => -3.2,
        };
    }

    // Find the longest suffix of `chunk` (up to 5 chars) that forms a valid Pinyin prefix.
    let mut best_tail: Option<&str> = None;
    let max_len = chunk.len().min(5);
    for len in (1..=max_len).rev() {
        let candidate = &chunk[chunk.len() - len..];
        if is_valid_prefix(candidate) {
            best_tail = Some(candidate);
            break;
        }
    }

    let mut ext = String::with_capacity(chunk.len() + 1);
    ext.push_str(chunk);
    ext.push(ch);
    let en_ext = has_en_prefix(&ext);

    let Some(tail) = best_tail else {
        return if crate::en_dict::en_exact_weight(&ext).is_some() {
            0.9
        } else if en_ext {
            -0.35
        } else {
            english_next_log_prob(ch, chunk) - 0.8
        };
    };

    if !is_valid_prefix(chunk) {
        if crate::en_dict::en_exact_weight(&ext).is_some() {
            return 0.9;
        }
        if en_ext {
            return -0.8;
        }
    }

    let cont = pinyin_continuation_weight(tail, ch);
    if !is_valid_syllable(tail) {
        if let Some(w) = cont {
            -1.05 + (w as f32 / 100.0) * 1.00
        } else if en_ext {
            -1.5
        } else if init.is_some() {
            -2.4
        } else {
            -3.8
        }
    } else {
        let mut best = -3.4f32;
        if let Some(w) = cont {
            best = best.max(-0.95 + (w as f32 / 100.0) * 0.90);
        }
        if let Some(w) = init {
            best = best.max(-1.35 + (w as f32 / 100.0) * 0.85);
        }
        if en_ext {
            best = best.max(-1.35);
        }
        best
    }
}

/// Lightweight offline log-probability score (in natural-log-like range ~ [-4.5, 0.0]).
fn english_next_log_prob(next: char, prefix: &str) -> f32 {
    let ch = next.to_ascii_lowercase();
    if !ch.is_ascii_lowercase() {
        return -3.0;
    }
    let unigram = unigram_log_prob(ch);
    let Some(prev1) = prefix.chars().last() else {
        return unigram;
    };

    let trigram_bonus = if prefix.len() >= 2 {
        let prev2 = prefix.chars().nth(prefix.len() - 2).unwrap_or(' ');
        trigram_boost(prev2, prev1, ch)
    } else {
        0.0
    };

    let bigram = bigram_log_prob(prev1, ch);
    bigram + trigram_bonus + 0.15 * unigram
}

fn unigram_log_prob(c: char) -> f32 {
    match c {
        'e' => -0.35,
        't' => -0.55,
        'a' => -0.62,
        'o' => -0.70,
        'i' => -0.72,
        'n' => -0.74,
        's' => -0.82,
        'h' => -0.86,
        'r' => -0.88,
        'd' => -1.12,
        'l' => -1.16,
        'c' => -1.32,
        'u' => -1.35,
        'm' => -1.42,
        'w' => -1.46,
        'f' => -1.52,
        'g' => -1.62,
        'y' => -1.65,
        'p' => -1.70,
        'b' => -1.85,
        'v' => -2.20,
        'k' => -2.35,
        'j' => -3.20,
        'x' => -3.30,
        'q' => -3.50,
        'z' => -3.60,
        _ => -4.0,
    }
}

fn trigram_boost(p2: char, p1: char, c: char) -> f32 {
    match (p2, p1, c) {
        ('t', 'h', 'e') | ('t', 'h', 'a') | ('t', 'h', 'i') | ('t', 'h', 'o') => 1.4,
        ('i', 'n', 'g') | ('a', 'n', 'd') | ('t', 'i', 'o') | ('i', 'o', 'n') => 1.4,
        ('q', 'u', 'e') | ('q', 'u', 'i') | ('q', 'u', 'a') | ('q', 'u', 'o') => 1.5,
        ('w', 'h', 'a') | ('w', 'h', 'e') | ('w', 'h', 'y') | ('w', 'h', 'o') => 1.2,
        ('s', 'h', 'e') | ('c', 'h', 'e') | ('f', 'o', 'r') | ('y', 'o', 'u') => 1.1,
        ('c', 'o', 'm') | ('p', 'r', 'o') | ('c', 'o', 'n') | ('e', 'n', 't') => 1.0,
        _ => 0.0,
    }
}

fn bigram_log_prob(prev: char, next: char) -> f32 {
    // 'q' strongly expects 'u'
    if prev == 'q' {
        return if next == 'u' { 0.0 } else { -4.2 };
    }
    let hot: &[char] = match prev {
        'a' => &['n', 't', 's', 'r', 'l', 'i', 'c', 'd', 'm', 'b', 'y'],
        'b' => &['e', 'u', 'a', 'o', 'y', 'i', 'l', 'r'],
        'c' => &['o', 'a', 'h', 'e', 'i', 'l', 'r', 't', 'u', 'k'],
        'd' => &['e', 'i', 'o', 'a', 's', 'u', 'r', 'y'],
        'e' => &['r', 's', 'n', 'd', 'a', 'l', 't', 'c', 'm', 'x', 'i'],
        'f' => &['o', 'r', 'i', 'a', 'e', 'u', 'l', 't'],
        'g' => &['o', 'e', 'a', 'r', 'i', 'h', 'u', 'l', 'n'],
        'h' => &['e', 'a', 'i', 'o', 'u', 't', 'y'],
        'i' => &['n', 's', 't', 'o', 'c', 'l', 'd', 'r', 'f', 'g', 'm'],
        'j' => &['u', 'o', 'a', 'e', 'i'],
        'k' => &['e', 'i', 'n', 's', 'a', 'o'],
        'l' => &['e', 'i', 'l', 'o', 'a', 'y', 'u', 'd', 'k'],
        'm' => &['e', 'a', 'o', 'i', 'u', 'y', 'p', 'b'],
        'n' => &['d', 'g', 't', 'e', 'o', 'a', 'i', 's', 'c', 'k'],
        'o' => &['n', 'r', 'u', 'f', 't', 'm', 'l', 'w', 'p', 's', 'd'],
        'p' => &['r', 'o', 'e', 'a', 'l', 'i', 'h', 'u', 'p'],
        'r' => &['e', 'i', 'a', 'o', 's', 't', 'y', 'u', 'n', 'd'],
        's' => &['t', 'e', 'i', 'h', 'o', 'a', 'u', 's', 'p', 'c', 'k'],
        't' => &['h', 'o', 'i', 'e', 'a', 'r', 's', 'u', 'y', 't', 'w'],
        'u' => &['r', 's', 'n', 't', 'l', 'p', 'c', 'e', 'i', 'g'],
        'v' => &['e', 'i', 'a', 'o'],
        'w' => &['h', 'a', 'i', 'e', 'o', 'r', 's'],
        'x' => &['t', 'i', 'p', 'e', 'a'],
        'y' => &['o', 'e', 'a', 's', 'i', 'u'],
        'z' => &['e', 'i', 'a', 'o', 'z'],
        _ => &[],
    };

    if let Some(rank) = hot.iter().position(|&c| c == next) {
        // Rank 0 -> -0.35, decaying smoothly down to ~ -1.85.
        -0.35 - (rank as f32) * 0.14
    } else if matches!(next, 'a' | 'e' | 'i' | 'o' | 'u') {
        -2.2
    } else {
        -3.4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwerty_row1() -> Vec<KeyRect> {
        let letters = ['q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p'];
        letters
            .iter()
            .enumerate()
            .map(|(i, &key)| KeyRect {
                key,
                cx: 50.0 + (i as f32) * 100.0,
                cy: 50.0,
                w: 96.0,
                h: 100.0,
            })
            .collect()
    }

    #[test]
    fn inner_core_guardrail_never_overrides_center_tap() {
        let keys = qwerty_row1();
        // 'r' is at cx=350. Even with prefix "th" (where 'e' at 250 is super likely),
        // tapping near the center of 'r' must still return 'r'.
        let hit = resolve_en_key(345.0, 50.0, &keys, "th", true);
        assert_eq!(hit, Some('r'));
    }

    #[test]
    fn boundary_tap_uses_bayesian_language_prior() {
        let keys = qwerty_row1();
        // Boundary between 'e' (cx=250) and 'r' (cx=350) is x=300.
        // At x=306 (6px past midline into 'r' outer edge, outside 'r' inner core 323..377),
        // prefix "th" strongly expects 'e', so dynamic hitbox expands 'e' across the border.
        let hit = resolve_en_key(306.0, 50.0, &keys, "th", true);
        assert_eq!(hit, Some('e'));
    }

    #[test]
    fn disabled_mode_uses_pure_geometry() {
        let keys = qwerty_row1();
        // In password mode (dynamic_enabled = false), x=306 is closer to 'r' (350) than 'e' (250).
        let hit = resolve_en_key(306.0, 50.0, &keys, "th", false);
        assert_eq!(hit, Some('r'));
    }

    #[test]
    fn t9_margin_gap_snaps_to_nearest_digit() {
        let keys = vec![
            KeyRect { key: '1', cx: 100.0, cy: 50.0, w: 90.0, h: 90.0 },
            KeyRect { key: '2', cx: 200.0, cy: 50.0, w: 90.0, h: 90.0 },
            KeyRect { key: '3', cx: 300.0, cy: 50.0, w: 90.0, h: 90.0 },
        ];
        // Touch lands right in the 10px gap at x=196 (inside '2' margin gap)
        let hit = resolve_t9_key(196.0, 50.0, &keys, "");
        assert_eq!(hit, Some('2'));
    }

    fn qwerty_row2() -> Vec<KeyRect> {
        let letters = ['a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l'];
        letters
            .iter()
            .enumerate()
            .map(|(i, &key)| KeyRect {
                key,
                cx: 50.0 + (i as f32) * 100.0,
                cy: 150.0,
                w: 96.0,
                h: 100.0,
            })
            .collect()
    }

    #[test]
    fn zh26_center_core_guardrail_never_overrides_jianpin() {
        let keys = qwerty_row2();
        // 'g' is at cx=450. Even with prefix "z" (where 'h' at 550 forms "zh"),
        // tapping near the center of 'g' must still return 'g' (e.g. Jianpin "zg").
        let hit = resolve_zh26_key(450.0, 150.0, &keys, "z", true);
        assert_eq!(hit, Some('g'));
    }

    #[test]
    fn zh26_boundary_prefers_pinyin_continuation() {
        let row2 = qwerty_row2();
        // Boundary between 'h' (cx=550) and 'j' (cx=650) is x=600.
        // At x=606 (slightly on 'j' outer edge), prefix "z" strongly prefers 'h' ("zh").
        let hit_zh = resolve_zh26_key(606.0, 150.0, &row2, "z", true);
        assert_eq!(hit_zh, Some('h'));

        let row1 = qwerty_row1();
        // After complete syllable "wo", 'i' (cx=750) is invalid initial while 'o' (cx=850) is valid.
        // Boundary is x=800; tapping x=794 (slightly on 'i' edge) prefers 'o'.
        let hit_wo = resolve_zh26_key(794.0, 50.0, &row1, "wo", true);
        assert_eq!(hit_wo, Some('o'));
    }

    #[test]
    fn zh26_boundary_supports_mixed_english_prefix() {
        let row1 = qwerty_row1();
        // After non-pinyin prefix "ap", 'p' is at cx=950 and 'o' is at cx=850 (boundary 900).
        // Tapping x=894 (slightly on 'o' outer edge) prefers 'p' ("app").
        let hit = resolve_zh26_key(894.0, 50.0, &row1, "ap", true);
        assert_eq!(hit, Some('p'));
    }

    #[test]
    fn zh26_disabled_mode_uses_pure_geometry() {
        let row2 = qwerty_row2();
        // With dynamic_enabled = false, x=606 is closer to 'j' (650) than 'h' (550).
        let hit = resolve_zh26_key(606.0, 150.0, &row2, "z", false);
        assert_eq!(hit, Some('j'));
    }
}
