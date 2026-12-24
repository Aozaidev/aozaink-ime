//! Pure-Rust compact Chinese + English ASR inference engine (`rustasr-infer`).
//! Zero PyTorch, zero ONNX, zero C++ runtime — depends only on `matrixmultiply = "0.3"`.

pub mod config;
pub mod features;
pub mod model;
pub mod ops;
pub mod safetensors;
pub mod seq_ops;
pub mod wav;

pub use config::Config;
pub use features::{trim_silence_vad, FbankConfig, FbankExtractor};
pub use model::RustASRModel;
pub use seq_ops::{ctc_greedy_decode, ctc_prefix_beam_search, LmScorer, Vocab};
pub use wav::{decode_wav_16k, load_wav_16k};
