use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use rustasr_infer::{
    ctc_greedy_decode, ctc_prefix_beam_search, load_wav_16k, trim_silence_vad, RustASRModel,
};

fn usage() {
    eprintln!(
        "Usage: rustasr-infer --model-dir <DIR> --wav <FILE> [--vad] [--beam <N>] [--bench <N>] [--dump-dir <DIR>]"
    );
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let mut model_dir = String::new();
    let mut wav_path = String::new();
    let mut dump_dir = String::new();
    let mut use_vad = false;
    let mut beam_width = 1usize;
    let mut bench_n = 0usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = args.get(i).cloned().unwrap_or_default();
            }
            "--wav" => {
                i += 1;
                wav_path = args.get(i).cloned().unwrap_or_default();
            }
            "--dump-dir" => {
                i += 1;
                dump_dir = args.get(i).cloned().unwrap_or_default();
            }
            "--vad" => {
                use_vad = true;
            }
            "--beam" => {
                i += 1;
                beam_width = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1);
            }
            "--bench" => {
                i += 1;
                bench_n = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(5);
            }
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => {
                return Err(format!("unknown arg: {other}"));
            }
        }
        i += 1;
    }

    if model_dir.is_empty() || wav_path.is_empty() {
        usage();
        return Err("missing --model-dir or --wav".into());
    }

    let t_load0 = Instant::now();
    let model = RustASRModel::load_dir(&model_dir)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let raw_pcm = load_wav_16k(&wav_path)?;
    let dur_sec = raw_pcm.len() as f64 / 16000.0;
    let pcm = if use_vad {
        trim_silence_vad(&raw_pcm, 16000, 20, 120, 0.06, 0.008)
    } else {
        raw_pcm
    };

    let t0 = Instant::now();
    let (feats, t_in) = model.fbank.compute(&pcm);
    let fbank_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let (logits, t_out) = model.forward_features(&feats, t_in)?;
    let fwd_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let greedy_ids = ctc_greedy_decode(&logits, t_out, model.cfg.vocab_size, 0);
    let beam_ids = if beam_width > 1 {
        ctc_prefix_beam_search(&logits, t_out, model.cfg.vocab_size, beam_width, 0, 1, 12, None, 0.0)
            .into_iter()
            .next()
            .map(|(p, _)| p)
            .unwrap_or_default()
    } else {
        greedy_ids.clone()
    };

    let greedy_text = model
        .vocab
        .as_ref()
        .map(|v| v.decode(&greedy_ids))
        .unwrap_or_default();
    let beam_text = model
        .vocab
        .as_ref()
        .map(|v| v.decode(&beam_ids))
        .unwrap_or_default();

    if !dump_dir.is_empty() {
        let dp = Path::new(&dump_dir);
        fs::create_dir_all(dp).map_err(|e| format!("mkdir {}: {e}", dp.display()))?;
        write_f32_bin(&dp.join("feats.f32.bin"), &feats)?;
        write_f32_bin(&dp.join("logits.f32.bin"), &logits)?;
        let g_str: Vec<String> = greedy_ids.iter().map(|x| x.to_string()).collect();
        let b_str: Vec<String> = beam_ids.iter().map(|x| x.to_string()).collect();
        let meta = format!(
            "{{\"t_in\":{},\"n_mels\":{},\"t_out\":{},\"vocab_size\":{},\"load_ms\":{:.3},\"fbank_ms\":{:.3},\"fwd_ms\":{:.3},\"dur_sec\":{:.4},\"greedy_ids\":[{}],\"beam_ids\":[{}]}}",
            t_in,
            model.cfg.in_mels,
            t_out,
            model.cfg.vocab_size,
            load_ms,
            fbank_ms,
            fwd_ms,
            dur_sec,
            g_str.join(","),
            b_str.join(",")
        );
        fs::write(dp.join("meta.json"), meta).map_err(|e| format!("write meta.json: {e}"))?;
    }

    if bench_n > 0 {
        let mut total_ms = 0.0f64;
        for _ in 0..bench_n {
            let tb = Instant::now();
            let (f, ti) = model.fbank.compute(&pcm);
            let (lg, to) = model.forward_features(&f, ti)?;
            let _ = ctc_greedy_decode(&lg, to, model.cfg.vocab_size, 0);
            total_ms += tb.elapsed().as_secs_f64() * 1000.0;
        }
        let avg_ms = total_ms / (bench_n as f64);
        let rtf = (avg_ms / 1000.0) / dur_sec.max(1e-6);
        println!(
            "[bench] runs={} audio={:.2}s load={:.1}ms avg_infer={:.2}ms RTF={:.4}",
            bench_n, dur_sec, load_ms, avg_ms, rtf
        );
    }

    println!("TEXT_GREEDY: {}", greedy_text);
    if beam_width > 1 {
        println!("TEXT_BEAM: {}", beam_text);
    }
    println!(
        "STATS: audio={:.2}s load={:.1}ms fbank={:.2}ms fwd={:.2}ms RTF={:.4}",
        dur_sec,
        load_ms,
        fbank_ms,
        fwd_ms,
        ((fbank_ms + fwd_ms) / 1000.0) / dur_sec.max(1e-6)
    );
    Ok(())
}
