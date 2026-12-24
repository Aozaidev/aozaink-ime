//! 行识别 CLI：读 raw f32 行图，输出 [T,V] char_logits + CTC 解码。
//!
//! 输入: 恰好 H*W 个 f32（小端），灰度，宽度可变
//! 输出: u32 T | u32 V | f32 char_logits[T*V]
use std::env;
use std::fs;
use std::io::Write;
use std::time::Instant;

use olsingle_infer::LineCtcModel;

fn main() {
    let a: Vec<String> = env::args().collect();
    let (mut dir, mut inp, mut out, mut height, mut rep) = (
        String::new(),
        String::new(),
        None::<String>,
        64usize,
        1usize,
    );
    let mut width: Option<usize> = None;
    let mut ctc_out: Option<String> = None;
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
            "--ctc-out" => {
                ctc_out = Some(a[i + 1].clone());
                i += 2;
            }
            "--height" => {
                height = a[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--width" => {
                width = a[i + 1].parse().ok();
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
    if dir.is_empty() || inp.is_empty() {
        eprintln!(
            "usage: line_cli --model <DIR> --input <raw_f32> [--height H] [--width W] [--out F]"
        );
        std::process::exit(2);
    }
    let m = match LineCtcModel::load(&dir) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let buf = match fs::read(&inp) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("read {inp}: {e}");
            std::process::exit(1);
        }
    };
    let img: Vec<f32> = buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let w = width.unwrap_or_else(|| img.len() / height);
    if img.len() != height * w {
        eprintln!("image len {} != {}x{}", img.len(), height, w);
        std::process::exit(1);
    }

    let mut o = None;
    let mut best = f64::MAX;
    for _ in 0..rep {
        let t0 = Instant::now();
        let r = match m.forward(&img, height, w) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("forward failed: {e}");
                std::process::exit(1);
            }
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
        o = Some(r);
    }
    let o = match o {
        Some(v) => v,
        None => std::process::exit(1),
    };

    if let Some(p) = out {
        let mut b = Vec::with_capacity(8 + o.char_logits.len() * 4);
        b.extend_from_slice(&(o.t as u32).to_le_bytes());
        b.extend_from_slice(&(o.v as u32).to_le_bytes());
        for v in &o.char_logits {
            b.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&p)
            .and_then(|mut f| f.write_all(&b))
        {
            eprintln!("write {p}: {e}");
            std::process::exit(1);
        }
    }
    if let Some(p) = &ctc_out {
        let mut b = Vec::with_capacity(4 + o.ctc_path.len() * 4);
        b.extend_from_slice(&(o.ctc_path.len() as u32).to_le_bytes());
        for v in &o.ctc_path {
            b.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = fs::write(p, &b) {
            eprintln!("write {p}: {e}");
            std::process::exit(1);
        }
    }
    println!(
        "forward={best:.2}ms T={} V={} ctc_len={}",
        o.t,
        o.v,
        o.ctc_path.len()
    );
    print!("ctc:");
    for v in o.ctc_path.iter().take(40) {
        print!(" {v}");
    }
    println!();
}
