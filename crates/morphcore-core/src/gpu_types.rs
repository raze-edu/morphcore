use bytemuck::{Pod, Zeroable};

/// Analytical and path shape primitives supported by the MorphCore GPU pipeline.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShapeKind {
    #[default]
    Circle = 0,
    RoundedRect = 1,
    Squircle = 2,
    RegularPolygon = 3,
    Star = 4,
    Capsule = 5,
    VectorPath = 6,
}

/// CSG combination modes for analytical SDFs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CsgOp {
    #[default]
    None = 0,
    Union = 1,
    Subtract = 2,
    Intersect = 3,
    SmoothMin = 4,
}

/// Fill rendering modes evaluated in the GPU fragment shader.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FillKind {
    #[default]
    Solid = 0,
    LinearGradient = 1,
    RadialGradient = 2,
    ConicGradient = 3,
    MeshGradient = 4,
    Procedural = 5,
    TextureRgba = 6,
    VideoNv12 = 7,
    MsdfText = 8,
}

/// Node GPU flags bitmask.
pub mod node_flags {
    pub const VISIBLE: u32 = 1 << 0;
    pub const FOCUSED: u32 = 1 << 1;
    pub const USE_TOKEN_A: u32 = 1 << 2;
    pub const USE_TOKEN_B: u32 = 1 << 3;
    pub const REDUCED_MOTION: u32 = 1 << 4;
}

/// Packed GPU instance uploaded directly from SceneSoA via zero-alloc SSBO slice copy.
/// 128 bytes (8 x vec4), naturally 16-byte aligned for WGSL storage buffers.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuNodeInstance {
    /// [center_x, center_y, half_width, half_height] in logical coordinates.
    pub pos_size: [f32; 4],
    /// [param0_a, param1_a, elevation_blur, elevation_spread].
    /// param0_a: corner radius (RoundedRect), exponent/radius (Squircle), sides (Polygon/Star).
    /// param1_a: inner_ratio (Star), stroke_width, or second primitive offset.
    pub params_a: [f32; 4],
    /// [param0_b, morph_t, smooth_k, rotation_rad].
    pub params_b: [f32; 4],
    /// Primary color in OKLab [L, a, b, alpha].
    pub color_a: [f32; 4],
    /// Secondary/target color in OKLab [L, a, b, alpha].
    pub color_b: [f32; 4],
    /// Gradient geometry [start_x, start_y, end_x, end_y] in local normalized [-1, 1] or UV space.
    pub grad_geom: [f32; 4],
    /// Texture / MSDF atlas UV rect [u0, v0, u1, v1] or vector path vertex [offset, count, 0, 0].
    pub uv_rect: [f32; 4],
    /// [packed_kinds, packed_tokens, node_flags, extra_or_path_offset].
    pub flags: [u32; 4],
}

impl Default for GpuNodeInstance {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl GpuNodeInstance {
    #[inline]
    pub const fn pack_kinds(shape_a: ShapeKind, shape_b: ShapeKind, fill: FillKind, csg: CsgOp) -> u32 {
        (shape_a as u32)
            | ((shape_b as u32) << 8)
            | ((fill as u32) << 16)
            | ((csg as u32) << 24)
    }

    #[inline]
    pub const fn pack_tokens(token_a: u16, token_b: u16) -> u32 {
        (token_a as u32) | ((token_b as u32) << 16)
    }
}

/// Global per-frame uniform buffer (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FrameUniforms {
    /// [viewport_width, viewport_height, dpi_scale, time_sec].
    pub viewport: [f32; 4],
    /// [pan_x, pan_y, zoom, theme_mix_t].
    pub camera: [f32; 4],
    /// Focus ring color in OKLab [L, a, b, alpha].
    pub focus_color: [f32; 4],
    /// [node_count, path_ring_vertices, frame_flags, reserved].
    pub counts: [u32; 4],
}

impl Default for FrameUniforms {
    fn default() -> Self {
        Self {
            viewport: [1280.0, 720.0, 1.0, 0.0],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: [0.78, 0.08, -0.14, 1.0],
            counts: [0, 64, 0, 0],
        }
    }
}
