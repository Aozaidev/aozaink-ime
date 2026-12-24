//! Pure-Rust inference engine for ultra-mini English 26-key Swype CTC (`MiniSwypeLNN`).
//!
//! Zero PyTorch, zero ONNX runtime. Only runtime dependency: `matrixmultiply = "0.3"`.
//!
//! Operators added/upgraded over `CN_online/rust/olsingle-infer`:
//!   * `ops::rms_norm_rows`, `ops::softplus`, `ops::log_softmax_rows`
//!   * `seq_ops::conv1d_depthwise_dilated` (with bias), `seq_ops::conv1d_pointwise_sgemm` (with bias)
//!   * `seq_ops::se1d_biased`, `seq_ops::ctc_prefix_beam_search`
//!   * `lnn::liquid_cfc_direction` / `lnn::liquid_cfc_bidirectional` (continuous-time ODE dt-gated LNN)
//!   * `features::extract_features` (canonical [0, 1]^2 QWERTY + 38-dim physical/key-proximity features)
//!   * `lexicon::LexiconTrie` / `lexicon::ctc_lexicon_beam_search`

pub mod config;
pub mod features;
pub mod lexicon;
pub mod lnn;
pub mod model;
pub mod ops;
pub mod safetensors;
pub mod seq_ops;

pub use config::Config;
pub use features::{extract_features, normalize_bbox, KeyLayout, RawPoint, DEFAULT_RESAMPLE_LEN, IN_DIM};
pub use lexicon::{ctc_lexicon_beam_search, LexiconTrie};
pub use model::{SwypeModel, SwypeOutput};
pub use safetensors::Weights;
pub use seq_ops::{ctc_greedy_decode, ctc_prefix_beam_search};
