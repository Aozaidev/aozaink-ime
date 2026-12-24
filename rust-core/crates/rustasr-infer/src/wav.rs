//! Zero-dependency PCM WAV loader (16-bit / 32-bit / 8-bit) + linear resampler to 16 kHz.

use std::fs;

pub fn load_wav_16k(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read wav {path}: {e}"))?;
    decode_wav_16k(&bytes)
}

pub fn decode_wav_16k(b: &[u8]) -> Result<Vec<f32>, String> {
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("invalid WAV header".into());
    }
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut sample_rate = 16000u32;
    let mut bits_per_sample = 16u16;
    let mut audio_format = 1u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let size = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > b.len() {
            break;
        }
        if id == b"fmt " && size >= 16 {
            audio_format = u16::from_le_bytes(b[pos..pos + 2].try_into().unwrap());
            channels = u16::from_le_bytes(b[pos + 2..pos + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(b[pos + 14..pos + 16].try_into().unwrap());
        } else if id == b"data" {
            data_slice = Some(&b[pos..pos + size]);
            break;
        }
        pos += size + (size & 1);
    }

    if audio_format != 1 {
        return Err(format!("unsupported WAV format {audio_format} (expected PCM=1)"));
    }
    let data = data_slice.ok_or("WAV missing data chunk")?;
    let ch = channels.max(1) as usize;

    let raw_samples: Vec<f32> = match bits_per_sample {
        16 => data
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
        32 => data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2147483648.0)
            .collect(),
        8 => data.iter().map(|&v| (v as f32 - 128.0) / 128.0).collect(),
        other => return Err(format!("unsupported WAV bit depth {other}")),
    };

    let mono: Vec<f32> = if ch == 1 {
        raw_samples
    } else {
        raw_samples
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() / (ch as f32))
            .collect()
    };

    if sample_rate == 16000 {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, sample_rate, 16000))
    }
}

pub fn resample_linear(pcm: &[f32], orig_sr: u32, target_sr: u32) -> Vec<f32> {
    if orig_sr == target_sr || pcm.len() <= 1 {
        return pcm.to_vec();
    }
    let out_len = (((pcm.len() as f64) * (target_sr as f64) / (orig_sr as f64)).round() as usize).max(1);
    let mut out = Vec::with_capacity(out_len);
    let scale = (pcm.len() - 1) as f64 / (out_len.saturating_sub(1).max(1)) as f64;
    for i in 0..out_len {
        let pos = i as f64 * scale;
        let idx0 = pos.floor() as usize;
        let idx1 = (idx0 + 1).min(pcm.len() - 1);
        let frac = (pos - idx0 as f64) as f32;
        out.push(pcm[idx0] * (1.0 - frac) + pcm[idx1] * frac);
    }
    out
}
