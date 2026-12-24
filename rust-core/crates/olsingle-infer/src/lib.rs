//! Minimal Rust inference engine for olsingle25.
//!
//! 设计原则（借鉴 candle/onnxruntime 的思路，但只为 batch=1 推理服务）：
//!   * 无第三方依赖，权重通过 safetensors 直接 mmap/读取
//!   * 张量布局固定：1D 特征图 [C, T]，2D 特征图 [C, H, W]，均行主序
//!   * 只做前向，不做 autograd（训练留在 PyTorch）
pub mod config;
pub mod sequence;
pub mod seq_ops;
pub mod cnn;
pub mod head;
pub mod image_cup;
pub mod line_ctc;
pub mod mix_line2;
pub mod mix_single4;
pub mod model;
pub mod online_line;
pub mod ops;
pub mod safetensors;

pub use config::Config;
pub use image_cup::ImageCupModel;
pub use line_ctc::LineCtcModel;
pub use mix_line2::{CandidateLineOutput, MixLine2Model};
pub use mix_single4::MixSingle4Model;
pub use model::Model;
pub use online_line::OnlineLineModel;
pub use safetensors::Weights;
