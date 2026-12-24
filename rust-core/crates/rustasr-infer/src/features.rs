//! Bit-aligned 80-dim Log-Mel Fbank frontend, Radix-2 512-pt FFT, and Energy VAD.
//! Matches `rustasr/features.py` to <= 1e-5 max absolute error.

use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct FbankConfig {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_len: usize,
    pub hop_len: usize,
    pub preemph: f32,
    pub f_min: f64,
    pub f_max: f64,
    pub log_floor: f32,
    pub cmvn_eps: f32,
    pub apply_cmvn: bool,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            n_mels: 80,
            n_fft: 512,
            win_len: 400,
            hop_len: 160,
            preemph: 0.97,
            f_min: 20.0,
            f_max: 7600.0,
            log_floor: 1e-10,
            cmvn_eps: 1e-5,
            apply_cmvn: true,
        }
    }
}

pub struct FbankExtractor {
    pub cfg: FbankConfig,
    hann: Vec<f32>,
    mel_fb: Vec<f32>, // [n_mels, n_bins]
    n_bins: usize,
}

impl FbankExtractor {
    pub fn new(cfg: FbankConfig) -> Self {
        let n_bins = cfg.n_fft / 2 + 1;
        let mut hann = Vec::with_capacity(cfg.win_len);
        let two_pi = 2.0 * PI;
        for n in 0..cfg.win_len {
            let v = 0.5 * (1.0 - (two_pi * (n as f64) / (cfg.win_len as f64)).cos());
            hann.push(v as f32);
        }
        let mel_fb = build_mel_filterbank(&cfg);
        Self {
            cfg,
            hann,
            mel_fb,
            n_bins,
        }
    }

    /// Compute [T, n_mels] row-major Log-Mel Fbank features.
    pub fn compute(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        let cfg = &self.cfg;
        if pcm.is_empty() {
            return (vec![0.0f32; cfg.n_mels], 1);
        }

        let x: Vec<f32> = if pcm.len() < cfg.win_len {
            let mut p = vec![0.0f32; cfg.win_len];
            p[..pcm.len()].copy_from_slice(pcm);
            p
        } else {
            pcm.to_vec()
        };

        // Pre-emphasis
        let mut y = vec![0.0f32; x.len()];
        y[0] = x[0];
        for i in 1..x.len() {
            y[i] = x[i] - cfg.preemph * x[i - 1];
        }
        drop(x);

        let num_frames = 1 + (y.len() - cfg.win_len) / cfg.hop_len;
        let mut feats = vec![0.0f32; num_frames * cfg.n_mels];
        let mut re = vec![0.0f64; cfg.n_fft];
        let mut im = vec![0.0f64; cfg.n_fft];
        let mut power = vec![0.0f32; self.n_bins];

        for t in 0..num_frames {
            let s = t * cfg.hop_len;
            for i in 0..cfg.win_len {
                re[i] = (y[s + i] * self.hann[i]) as f64;
                im[i] = 0.0;
            }
            for i in cfg.win_len..cfg.n_fft {
                re[i] = 0.0;
                im[i] = 0.0;
            }

            fft_radix2(&mut re, &mut im);

            for k in 0..self.n_bins {
                let r = re[k] as f32;
                let imv = im[k] as f32;
                power[k] = r * r + imv * imv;
            }

            let out_row = &mut feats[t * cfg.n_mels..(t + 1) * cfg.n_mels];
            for m in 0..cfg.n_mels {
                let fb_row = &self.mel_fb[m * self.n_bins..(m + 1) * self.n_bins];
                let mut acc = 0.0f32;
                for k in 0..self.n_bins {
                    acc += power[k] * fb_row[k];
                }
                out_row[m] = acc.max(cfg.log_floor).ln();
            }
        }

        if cfg.apply_cmvn && num_frames > 1 {
            let inv_t = 1.0 / (num_frames as f64);
            let mut mean = vec![0.0f32; cfg.n_mels];
            for m in 0..cfg.n_mels {
                let mut s = 0.0f64;
                for t in 0..num_frames {
                    s += feats[t * cfg.n_mels + m] as f64;
                }
                mean[m] = (s * inv_t) as f32;
            }
            let mut inv_std = vec![0.0f32; cfg.n_mels];
            for m in 0..cfg.n_mels {
                let mu = mean[m];
                let mut v = 0.0f64;
                for t in 0..num_frames {
                    let d = (feats[t * cfg.n_mels + m] - mu) as f64;
                    v += d * d;
                }
                let var = (v * inv_t) as f32;
                inv_std[m] = 1.0 / (var + cfg.cmvn_eps).sqrt();
            }
            for t in 0..num_frames {
                let row = &mut feats[t * cfg.n_mels..(t + 1) * cfg.n_mels];
                for m in 0..cfg.n_mels {
                    row[m] = (row[m] - mean[m]) * inv_std[m];
                }
            }
        }

        (feats, num_frames)
    }
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(cfg: &FbankConfig) -> Vec<f32> {
    let n_bins = cfg.n_fft / 2 + 1;
    let mel_min = hz_to_mel(cfg.f_min);
    let mel_max = hz_to_mel(cfg.f_max);
    let mut hz_pts = Vec::with_capacity(cfg.n_mels + 2);
    for i in 0..(cfg.n_mels + 2) {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((cfg.n_mels + 1) as f64);
        hz_pts.push(mel_to_hz(m));
    }
    let mut fb = vec![0.0f32; cfg.n_mels * n_bins];
    for m in 0..cfg.n_mels {
        let f_left = hz_pts[m];
        let f_center = hz_pts[m + 1];
        let f_right = hz_pts[m + 2];
        for k in 0..n_bins {
            let f = (k as f64) * (cfg.sample_rate as f64) / (cfg.n_fft as f64);
            if f > f_left && f < f_center {
                fb[m * n_bins + k] = ((f - f_left) / (f_center - f_left)) as f32;
            } else if f >= f_center && f < f_right {
                fb[m * n_bins + k] = ((f_right - f) / (f_right - f_center)) as f32;
            }
        }
    }
    fb
}

/// In-place Radix-2 Cooley-Tukey complex FFT (power-of-two `n`, computed in f64 for accuracy).
pub fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let nw_re = w_re * wlen_re - w_im * wlen_im;
                let nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
                w_im = nw_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Lightweight deterministic energy VAD to trim leading/trailing silence (matches Python).
pub fn trim_silence_vad(
    pcm: &[f32],
    sample_rate: usize,
    frame_ms: usize,
    pad_ms: usize,
    rel_thresh: f32,
    abs_floor: f32,
) -> Vec<f32> {
    let n = pcm.len();
    let frame_len = (sample_rate * frame_ms / 1000).max(1);
    if n <= frame_len * 2 {
        return pcm.to_vec();
    }
    let n_frames = n / frame_len;
    let mut rms = Vec::with_capacity(n_frames);
    let mut peak = 0.0f32;
    for i in 0..n_frames {
        let seg = &pcm[i * frame_len..(i + 1) * frame_len];
        let mut sq = 0.0f64;
        for &v in seg {
            sq += (v as f64) * (v as f64);
        }
        let r = ((sq / (frame_len as f64)) + 1e-12).sqrt() as f32;
        if r > peak {
            peak = r;
        }
        rms.push(r);
    }
    let thresh = abs_floor.max(peak * rel_thresh);
    let first = rms.iter().position(|&r| r >= thresh);
    let last = rms.iter().rposition(|&r| r >= thresh);
    match (first, last) {
        (Some(f0), Some(f1)) => {
            let pad_frames = pad_ms / frame_ms.max(1);
            let start_f = f0.saturating_sub(pad_frames);
            let end_f = (f1 + 1 + pad_frames).min(n_frames);
            let start_s = start_f * frame_len;
            let end_s = (end_f * frame_len).min(n);
            if end_s.saturating_sub(start_s) < frame_len {
                pcm.to_vec()
            } else {
                pcm[start_s..end_s].to_vec()
            }
        }
        _ => pcm.to_vec(),
    }
}
