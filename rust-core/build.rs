use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/pack_key.rs");
    if !Path::new("src/pack_key.rs").exists() {
        let status = Command::new("python")
            .args(["../tools/build_enc_assets.py", "--key-only"])
            .status()
            .expect("failed to run tools/build_enc_assets.py");
        assert!(status.success(), "pack_key.rs generation failed");
    }
}
