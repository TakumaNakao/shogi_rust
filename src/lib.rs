extern crate self as shogi_ai;

pub mod ai;
#[cfg(feature = "benchmark-tools")]
pub mod benchmark_tools;
mod entering_king;
pub mod evaluation;
#[cfg(feature = "training-tools")]
pub mod halfkp_training;
#[cfg(feature = "training-tools")]
pub mod mate_proof;
pub mod move_ordering;
pub mod opening;
pub mod position_hash;
pub mod sennichite;
#[cfg(feature = "training-tools")]
pub mod training_data;
#[cfg(feature = "training-tools")]
pub mod training_tools;
pub mod usi_shogi;
pub mod utils;
