//! 图像模型 CLI：读 raw f32 图像，输出 logits。
//!
//! 输入: 恰好 H*W 个 f32（小端）
//! 输出: u32 n | f32 logits[n]
use std::env;
use std::fs;
use std::time::Instant;

use olsingle_infer::ImageCupModel;

fn main() {
    let a: Vec<String> = env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: image_cli --model <DIR> --input <raw_f32> [--out <file>] [--repeat N]");
        std::process::exit(2);
    }
    let (mut dir, mut inp, mut out, mut rep) =
        (String::new(), String::new(), None::<String>, 1usize);
    let mut i = 1;
    while i < a.len() {
        match a[i].as_str() {
            "--model" => {
                dir = a[i + 1].clone();
                i += 2;
            }
            "--input" => {
                inp = a[i + 1].clone();
                i += 2;
            }
            "--out" => {
                out = Some(a[i + 1].clone());
                i += 2;
            }
            "--repeat" => {
                rep = a[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            _ => {
                eprintln!("unknown {}", a[i]);
                std::process::exit(2);
            }
        }
    }
    let t0 = Instant::now();
    let m = match ImageCupModel::load(&dir) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let buf = fs::read(&inp).unwrap_or_else(|e| {
        eprintln!("read {inp}: {e}");
        std::process::exit(1);
    });
    let img: Vec<f32> = buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let side = m.cfg.image_size;
    if img.len() != side * side * m.cfg.in_chans {
        eprintln!(
            "image len {} != {}x{}x{}",
            img.len(),
            side,
            side,
            m.cfg.in_chans
        );
        std::process::exit(1);
    }

    let mut logits = Vec::new();
    let mut best = f64::MAX;
    for _ in 0..rep {
        let t1 = Instant::now();
        logits = match m.forward(&img, side, side) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("forward failed: {e}");
                std::process::exit(1);
            }
        };
        let ms = t1.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
    }
    if let Some(p) = out {
        let mut o = Vec::with_capacity(4 + logits.len() * 4);
        o.extend_from_slice(&(logits.len() as u32).to_le_bytes());
        for v in &logits {
            o.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&p, o).unwrap_or_else(|e| {
            eprintln!("write {p}: {e}");
            std::process::exit(1);
        });
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|x, y| logits[*y].partial_cmp(&logits[*x]).unwrap());
    println!("load={load_ms:.1}ms forward={best:.2}ms n={}", logits.len());
    print!("top5:");
    for k in 0..5.min(idx.len()) {
        print!(" {}={:.3}", idx[k], logits[idx[k]]);
    }
    println!();
}
