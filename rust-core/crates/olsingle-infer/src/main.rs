//! CLI：加载模型，读一条轨迹，输出 logits。
//!
//! 输入文件格式（小端）：
//!   u32 t_len | f32 traj[t_len * in_dim] | f32 mask[t_len]
//! 输出文件格式：
//!   u32 num_glyphs | f32 logits[num_glyphs]
use std::env;
use std::fs;
use std::time::Instant;

use olsingle_infer::Model;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: olsingle-infer --model <DIR> --input <FILE> [--out <FILE>] [--repeat N]");
        std::process::exit(2);
    }
    let mut model_dir = String::new();
    let mut input = String::new();
    let mut out: Option<String> = None;
    let mut repeat = 1usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_dir = args[i + 1].clone();
                i += 2;
            }
            "--input" => {
                input = args[i + 1].clone();
                i += 2;
            }
            "--out" => {
                out = Some(args[i + 1].clone());
                i += 2;
            }
            "--repeat" => {
                repeat = args[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            other => {
                eprintln!("unknown arg {other}");
                std::process::exit(2);
            }
        }
    }

    let t0 = Instant::now();
    let model = match Model::load(&model_dir) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let buf = fs::read(&input).unwrap_or_else(|e| {
        eprintln!("read {input}: {e}");
        std::process::exit(1);
    });
    let t_len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let dim = model.cfg.in_dim;
    let ntraj = t_len * dim;
    let traj: Vec<f32> = {
        let s = &buf[4..4 + ntraj * 4];
        let mut v = Vec::with_capacity(ntraj);
        for k in 0..ntraj {
            v.push(f32::from_le_bytes(s[k * 4..k * 4 + 4].try_into().unwrap()));
        }
        v
    };
    let m0 = 4 + ntraj * 4;
    let mask: Vec<f32> = {
        let s = &buf[m0..m0 + t_len * 4];
        let mut v = Vec::with_capacity(t_len);
        for k in 0..t_len {
            v.push(f32::from_le_bytes(s[k * 4..k * 4 + 4].try_into().unwrap()));
        }
        v
    };

    let mut logits = Vec::new();
    let mut best_ms = f64::MAX;
    for _ in 0..repeat {
        let t1 = Instant::now();
        logits = match model.forward(&traj, &mask, t_len) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("forward failed: {e}");
                std::process::exit(1);
            }
        };
        let ms = t1.elapsed().as_secs_f64() * 1000.0;
        if ms < best_ms {
            best_ms = ms;
        }
    }

    if std::env::var("OL25_DUMP_DIR").is_ok() {
        let d = std::env::var("OL25_DUMP_DIR").unwrap();
        let e = model.cfg.embed_dim;
        let t1 = model.temporal(&traj, &mask, t_len).unwrap();
        let s1 = model.spatial(&traj, &mask, t_len).unwrap();
        let mut emb: Vec<f32> = t1.iter().zip(s1.iter()).map(|(a, b)| a + b).collect();
        let n = (emb.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
        for v in emb.iter_mut() {
            *v /= n;
        }
        let grid = model
            .rasterize(&traj, &mask, t_len, model.cfg.grid_size)
            .unwrap();
        let write = |name: &str, data: &[f32]| {
            let mut b = Vec::with_capacity(data.len() * 4);
            for v in data {
                b.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(format!("{d}/{name}"), b);
        };
        write("temporal.bin", &t1);
        write("spatial.bin", &s1);
        write("embedding.bin", &emb);
        write("grid.bin", &grid);
        let (lg, mc, mx, ro, fu) = model.head_dbg(&emb).unwrap();
        write("readout.bin", &ro);
        write("fused.bin", &fu);
        write("head_logits.bin", &lg);
        write("head_scalars.bin", &[mc, mx]);
        println!("head max_conf={mc:.6} mix={mx:.6}");
        let _ = e;
        println!("dumped to {d}");
    }

    if let Some(path) = out {
        let mut o = Vec::with_capacity(4 + logits.len() * 4);
        o.extend_from_slice(&(logits.len() as u32).to_le_bytes());
        for v in &logits {
            o.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&path, o).unwrap_or_else(|e| {
            eprintln!("write {path}: {e}");
            std::process::exit(1);
        });
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
    println!(
        "load={load_ms:.1}ms  forward={best_ms:.2}ms  t_len={t_len}  n={}",
        logits.len()
    );
    print!("top5 idx:");
    for k in 0..5.min(idx.len()) {
        print!(" {}={:.3}", idx[k], logits[idx[k]]);
    }
    println!();
}
