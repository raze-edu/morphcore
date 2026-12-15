//! MorphCore GPU RHI & analytical SDF / Kawase blur / MSDF / NV12 renderer via `wgpu` v31.0.1.

pub mod alpha_reduce;
pub mod context;
pub mod msdf;
pub mod path_morph;
pub mod pipeline;
pub mod renderer;
pub mod video_nv12;

pub use alpha_reduce::{AlphaReduceOutput, AlphaReducePipeline};
pub use context::{GpuContext, GpuError, GpuSurface, OffscreenTarget};
pub use path_morph::PathMorphPipeline;
pub use pipeline::{KawaseBlurPass, SdfPipeline, ThemeUbo};
pub use renderer::{MorphRenderer, SurfaceFrameOutcome};
