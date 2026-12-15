//! MorphCore core runtime: SoA scene graph, generational arena, OKLab/OKLCH, springs, command buffer.

pub mod arena;
pub mod cmd;
pub mod color;
pub mod gpu_types;
pub mod scene;
pub mod spring;

pub use arena::{FrameArena, GenerationalPool, NodeId};
pub use cmd::{CmdDecoder, CmdEncoder, CmdError, CmdOpcode, Command, SliceCmdEncoder, SpringProperty, decode_commands};
pub use color::{DisplayP3, LinearSrgb, Oklab, Oklch, lerp_hue_deg};
pub use gpu_types::{CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind, node_flags};
pub use scene::{SceneSoA, dirty_flags};
pub use spring::{SpringParams, SpringRegime, SpringState};
