//! Render records (schema 1) to batches for v1.2's training, the same as `data.py` makes for a given seed.
//!
//! [`Clips`] lists the clips and makes one batch; [`Loader`] makes an epoch's batches ahead of time on several cores.

mod clips;
mod files;
mod geometry;
mod loader;
pub mod random;
mod realdepth;
mod ziggurat;

pub use clips::{find_records, Batch, Clips, Depth, Options, Position, Truth};
pub use loader::Loader;

/// Of the network's pictures: height and width. Depth has half of both.
pub const SIZE: (usize, usize) = (544, 960);
pub type Error = Box<dyn std::error::Error + Send + Sync>;

#[cfg(target_arch = "x86_64")]
fn fast() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}
