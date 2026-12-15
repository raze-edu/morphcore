//! Compact little-endian binary command buffer encoder and zero-allocation slice decoder.
//!
//! Designed for batched mutations across FFI / Python shared-memory boundaries
//! without per-property calls or heap allocations during decode.

use crate::arena::NodeId;
use crate::color::Oklab;
use crate::gpu_types::{CsgOp, FillKind, ShapeKind};
use core::fmt;

/// Command stream opcodes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmdOpcode {
    CreateNode = 1,
    DestroyNode = 2,
    SetTransform = 3,
    SetShape = 4,
    SetFill = 5,
    StartMorph = 6,
    StartSpring = 7,
    SetTheme = 8,
    SetLayout = 9,
    SetAriaLabel = 10,
    SetVisibility = 11,
    SetParent = 12,
    SetNodeTokens = 13,
}

impl TryFrom<u8> for CmdOpcode {
    type Error = CmdError;

    #[inline]
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            1 => Ok(Self::CreateNode),
            2 => Ok(Self::DestroyNode),
            3 => Ok(Self::SetTransform),
            4 => Ok(Self::SetShape),
            5 => Ok(Self::SetFill),
            6 => Ok(Self::StartMorph),
            7 => Ok(Self::StartSpring),
            8 => Ok(Self::SetTheme),
            9 => Ok(Self::SetLayout),
            10 => Ok(Self::SetAriaLabel),
            11 => Ok(Self::SetVisibility),
            12 => Ok(Self::SetParent),
            13 => Ok(Self::SetNodeTokens),
            _ => Err(CmdError::UnknownOpcode(v)),
        }
    }
}

/// Scalar node property targetable by [`Command::StartSpring`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpringProperty {
    PosX = 0,
    PosY = 1,
    HalfWidth = 2,
    HalfHeight = 3,
    RotationRad = 4,
    Opacity = 5,
    MorphT = 6,
}

impl TryFrom<u8> for SpringProperty {
    type Error = CmdError;

    #[inline]
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::PosX),
            1 => Ok(Self::PosY),
            2 => Ok(Self::HalfWidth),
            3 => Ok(Self::HalfHeight),
            4 => Ok(Self::RotationRad),
            5 => Ok(Self::Opacity),
            6 => Ok(Self::MorphT),
            _ => Err(CmdError::InvalidEnumTag),
        }
    }
}

/// Errors encountered while encoding or decoding a binary command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmdError {
    UnknownOpcode(u8),
    InvalidEnumTag,
    UnexpectedEof,
    InvalidUtf8,
    BufferTooSmall,
}

impl fmt::Display for CmdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOpcode(op) => write!(f, "unknown command opcode: {op}"),
            Self::InvalidEnumTag => write!(f, "invalid enum tag in command payload"),
            Self::UnexpectedEof => write!(f, "unexpected end of command buffer"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 string in SetAriaLabel"),
            Self::BufferTooSmall => write!(f, "output slice too small for encoded command"),
        }
    }
}

impl std::error::Error for CmdError {}

/// Decoded command borrowing any variable-length string data directly from the input slice.
#[derive(Debug, Clone, PartialEq)]
pub enum Command<'a> {
    CreateNode {
        node: NodeId,
        parent: NodeId,
        z_index: i32,
        flags: u32,
    },
    DestroyNode {
        node: NodeId,
    },
    SetTransform {
        node: NodeId,
        center_x: f32,
        center_y: f32,
        half_width: f32,
        half_height: f32,
        rotation_rad: f32,
        z_index: i32,
    },
    SetShape {
        node: NodeId,
        shape: ShapeKind,
        param0: f32,
        param1: f32,
        csg_op: CsgOp,
        smooth_k: f32,
        elevation_blur: f32,
        elevation_spread: f32,
    },
    SetFill {
        node: NodeId,
        fill_kind: FillKind,
        color_a: Oklab,
        color_b: Oklab,
        grad_geom: [f32; 4],
        uv_rect: [f32; 4],
        opacity: f32,
    },
    StartMorph {
        node: NodeId,
        target_shape: ShapeKind,
        target_param0: f32,
        target_color: Oklab,
        stiffness: f32,
        damping: f32,
        mass: f32,
    },
    StartSpring {
        node: NodeId,
        property: SpringProperty,
        target: f32,
        stiffness: f32,
        damping: f32,
        mass: f32,
    },
    SetTheme {
        theme_id: u32,
        transition_ms: f32,
    },
    SetLayout {
        node: NodeId,
        pos_x: f32,
        pos_y: f32,
        half_width: f32,
        half_height: f32,
        unit_flags: u32,
    },
    SetAriaLabel {
        node: NodeId,
        label: &'a str,
    },
    SetVisibility {
        node: NodeId,
        visible: bool,
    },
    SetParent {
        node: NodeId,
        parent: NodeId,
    },
    SetNodeTokens {
        node: NodeId,
        token_a: u16,
        token_b: u16,
        use_token_a: bool,
        use_token_b: bool,
    },
}

#[inline]
pub(crate) fn shape_from_u8(v: u8) -> Result<ShapeKind, CmdError> {
    match v {
        0 => Ok(ShapeKind::Circle),
        1 => Ok(ShapeKind::RoundedRect),
        2 => Ok(ShapeKind::Squircle),
        3 => Ok(ShapeKind::RegularPolygon),
        4 => Ok(ShapeKind::Star),
        5 => Ok(ShapeKind::Capsule),
        6 => Ok(ShapeKind::VectorPath),
        _ => Err(CmdError::InvalidEnumTag),
    }
}

#[inline]
pub(crate) fn csg_from_u8(v: u8) -> Result<CsgOp, CmdError> {
    match v {
        0 => Ok(CsgOp::None),
        1 => Ok(CsgOp::Union),
        2 => Ok(CsgOp::Subtract),
        3 => Ok(CsgOp::Intersect),
        4 => Ok(CsgOp::SmoothMin),
        _ => Err(CmdError::InvalidEnumTag),
    }
}

#[inline]
pub(crate) fn fill_from_u8(v: u8) -> Result<FillKind, CmdError> {
    match v {
        0 => Ok(FillKind::Solid),
        1 => Ok(FillKind::LinearGradient),
        2 => Ok(FillKind::RadialGradient),
        3 => Ok(FillKind::ConicGradient),
        4 => Ok(FillKind::MeshGradient),
        5 => Ok(FillKind::Procedural),
        6 => Ok(FillKind::TextureRgba),
        7 => Ok(FillKind::VideoNv12),
        8 => Ok(FillKind::MsdfText),
        _ => Err(CmdError::InvalidEnumTag),
    }
}

/// Zero-allocation slice-backed encoder for compact binary commands.
pub struct SliceCmdEncoder<'a> {
    buf: &'a mut [u8],
    offset: usize,
}

impl<'a> SliceCmdEncoder<'a> {
    #[inline]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, offset: 0 }
    }

    #[inline]
    pub fn written(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.offset]
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), CmdError> {
        let end = self.offset.checked_add(bytes.len()).ok_or(CmdError::BufferTooSmall)?;
        if end > self.buf.len() {
            return Err(CmdError::BufferTooSmall);
        }
        self.buf[self.offset..end].copy_from_slice(bytes);
        self.offset = end;
        Ok(())
    }

    #[inline]
    pub fn encode(&mut self, cmd: &Command<'_>) -> Result<(), CmdError> {
        let start = self.offset;
        let res = encode_with_sink(cmd, &mut |bytes| self.write_bytes(bytes));
        if res.is_err() {
            self.offset = start;
        }
        res
    }
}

/// `Vec<u8>`-backed command buffer encoder.
#[derive(Debug, Default)]
pub struct CmdEncoder {
    buf: Vec<u8>,
}

impl CmdEncoder {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    pub fn encode(&mut self, cmd: &Command<'_>) {
        let _ = encode_with_sink(cmd, &mut |bytes| {
            self.buf.extend_from_slice(bytes);
            Ok(())
        });
    }
}

fn encode_with_sink(
    cmd: &Command<'_>,
    sink: &mut dyn FnMut(&[u8]) -> Result<(), CmdError>,
) -> Result<(), CmdError> {
    let mut put_u8 = |v: u8| sink(&[v]);
    let put_u16 = |v: u16, sink: &mut dyn FnMut(&[u8]) -> Result<(), CmdError>| sink(&v.to_le_bytes());
    let put_u32 = |v: u32, sink: &mut dyn FnMut(&[u8]) -> Result<(), CmdError>| sink(&v.to_le_bytes());
    let put_i32 = |v: i32, sink: &mut dyn FnMut(&[u8]) -> Result<(), CmdError>| sink(&v.to_le_bytes());
    let put_u64 = |v: u64, sink: &mut dyn FnMut(&[u8]) -> Result<(), CmdError>| sink(&v.to_le_bytes());
    let put_f32 = |v: f32, sink: &mut dyn FnMut(&[u8]) -> Result<(), CmdError>| sink(&v.to_le_bytes());

    match cmd {
        Command::CreateNode {
            node,
            parent,
            z_index,
            flags,
        } => {
            put_u8(CmdOpcode::CreateNode as u8)?;
            put_u64(node.to_raw(), sink)?;
            put_u64(parent.to_raw(), sink)?;
            put_i32(*z_index, sink)?;
            put_u32(*flags, sink)?;
        }
        Command::DestroyNode { node } => {
            put_u8(CmdOpcode::DestroyNode as u8)?;
            put_u64(node.to_raw(), sink)?;
        }
        Command::SetTransform {
            node,
            center_x,
            center_y,
            half_width,
            half_height,
            rotation_rad,
            z_index,
        } => {
            put_u8(CmdOpcode::SetTransform as u8)?;
            put_u64(node.to_raw(), sink)?;
            put_f32(*center_x, sink)?;
            put_f32(*center_y, sink)?;
            put_f32(*half_width, sink)?;
            put_f32(*half_height, sink)?;
            put_f32(*rotation_rad, sink)?;
            put_i32(*z_index, sink)?;
        }
        Command::SetShape {
            node,
            shape,
            param0,
            param1,
            csg_op,
            smooth_k,
            elevation_blur,
            elevation_spread,
        } => {
            put_u8(CmdOpcode::SetShape as u8)?;
            put_u64(node.to_raw(), sink)?;
            sink(&[*shape as u8, *csg_op as u8])?;
            put_f32(*param0, sink)?;
            put_f32(*param1, sink)?;
            put_f32(*smooth_k, sink)?;
            put_f32(*elevation_blur, sink)?;
            put_f32(*elevation_spread, sink)?;
        }
        Command::SetFill {
            node,
            fill_kind,
            color_a,
            color_b,
            grad_geom,
            uv_rect,
            opacity,
        } => {
            put_u8(CmdOpcode::SetFill as u8)?;
            put_u64(node.to_raw(), sink)?;
            sink(&[*fill_kind as u8])?;
            for &v in color_a.to_array().iter().chain(color_b.to_array().iter()) {
                put_f32(v, sink)?;
            }
            for &v in grad_geom.iter().chain(uv_rect.iter()) {
                put_f32(v, sink)?;
            }
            put_f32(*opacity, sink)?;
        }
        Command::StartMorph {
            node,
            target_shape,
            target_param0,
            target_color,
            stiffness,
            damping,
            mass,
        } => {
            put_u8(CmdOpcode::StartMorph as u8)?;
            put_u64(node.to_raw(), sink)?;
            sink(&[*target_shape as u8])?;
            put_f32(*target_param0, sink)?;
            for v in target_color.to_array() {
                put_f32(v, sink)?;
            }
            put_f32(*stiffness, sink)?;
            put_f32(*damping, sink)?;
            put_f32(*mass, sink)?;
        }
        Command::StartSpring {
            node,
            property,
            target,
            stiffness,
            damping,
            mass,
        } => {
            put_u8(CmdOpcode::StartSpring as u8)?;
            put_u64(node.to_raw(), sink)?;
            sink(&[*property as u8])?;
            put_f32(*target, sink)?;
            put_f32(*stiffness, sink)?;
            put_f32(*damping, sink)?;
            put_f32(*mass, sink)?;
        }
        Command::SetTheme {
            theme_id,
            transition_ms,
        } => {
            put_u8(CmdOpcode::SetTheme as u8)?;
            put_u32(*theme_id, sink)?;
            put_f32(*transition_ms, sink)?;
        }
        Command::SetLayout {
            node,
            pos_x,
            pos_y,
            half_width,
            half_height,
            unit_flags,
        } => {
            put_u8(CmdOpcode::SetLayout as u8)?;
            put_u64(node.to_raw(), sink)?;
            put_f32(*pos_x, sink)?;
            put_f32(*pos_y, sink)?;
            put_f32(*half_width, sink)?;
            put_f32(*half_height, sink)?;
            put_u32(*unit_flags, sink)?;
        }
        Command::SetAriaLabel { node, label } => {
            put_u8(CmdOpcode::SetAriaLabel as u8)?;
            put_u64(node.to_raw(), sink)?;
            let bytes = label.as_bytes();
            let len = u32::try_from(bytes.len()).map_err(|_| CmdError::BufferTooSmall)?;
            put_u32(len, sink)?;
            sink(bytes)?;
        }
        Command::SetVisibility { node, visible } => {
            put_u8(CmdOpcode::SetVisibility as u8)?;
            put_u64(node.to_raw(), sink)?;
            sink(&[u8::from(*visible)])?;
        }
        Command::SetParent { node, parent } => {
            put_u8(CmdOpcode::SetParent as u8)?;
            put_u64(node.to_raw(), sink)?;
            put_u64(parent.to_raw(), sink)?;
        }
        Command::SetNodeTokens {
            node,
            token_a,
            token_b,
            use_token_a,
            use_token_b,
        } => {
            put_u8(CmdOpcode::SetNodeTokens as u8)?;
            put_u64(node.to_raw(), sink)?;
            put_u16(*token_a, sink)?;
            put_u16(*token_b, sink)?;
            let flags = u8::from(*use_token_a) | (u8::from(*use_token_b) << 1);
            sink(&[flags])?;
        }
    }
    Ok(())
}

/// Zero-allocation iterator decoding [`Command`] items directly from a byte slice.
pub struct CmdDecoder<'a> {
    bytes: &'a [u8],
    offset: usize,
    failed: bool,
}

impl<'a> CmdDecoder<'a> {
    #[inline]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            offset: 0,
            failed: false,
        }
    }

    #[inline]
    pub const fn bytes_read(&self) -> usize {
        self.offset
    }

    #[inline]
    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], CmdError> {
        let end = self.offset.checked_add(len).ok_or(CmdError::UnexpectedEof)?;
        if end > self.bytes.len() {
            return Err(CmdError::UnexpectedEof);
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, CmdError> {
        Ok(self.read_slice(1)?[0])
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, CmdError> {
        let s = self.read_slice(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, CmdError> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, CmdError> {
        let s = self.read_slice(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, CmdError> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32, CmdError> {
        let s = self.read_slice(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline]
    fn read_oklab(&mut self) -> Result<Oklab, CmdError> {
        Ok(Oklab::new(
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ))
    }

    #[inline]
    fn read_f32x4(&mut self) -> Result<[f32; 4], CmdError> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }

    fn decode_next(&mut self) -> Result<Command<'a>, CmdError> {
        let opcode = CmdOpcode::try_from(self.read_u8()?)?;
        match opcode {
            CmdOpcode::CreateNode => Ok(Command::CreateNode {
                node: NodeId::from_raw(self.read_u64()?),
                parent: NodeId::from_raw(self.read_u64()?),
                z_index: self.read_i32()?,
                flags: self.read_u32()?,
            }),
            CmdOpcode::DestroyNode => Ok(Command::DestroyNode {
                node: NodeId::from_raw(self.read_u64()?),
            }),
            CmdOpcode::SetTransform => Ok(Command::SetTransform {
                node: NodeId::from_raw(self.read_u64()?),
                center_x: self.read_f32()?,
                center_y: self.read_f32()?,
                half_width: self.read_f32()?,
                half_height: self.read_f32()?,
                rotation_rad: self.read_f32()?,
                z_index: self.read_i32()?,
            }),
            CmdOpcode::SetShape => Ok(Command::SetShape {
                node: NodeId::from_raw(self.read_u64()?),
                shape: shape_from_u8(self.read_u8()?)?,
                csg_op: csg_from_u8(self.read_u8()?)?,
                param0: self.read_f32()?,
                param1: self.read_f32()?,
                smooth_k: self.read_f32()?,
                elevation_blur: self.read_f32()?,
                elevation_spread: self.read_f32()?,
            }),
            CmdOpcode::SetFill => Ok(Command::SetFill {
                node: NodeId::from_raw(self.read_u64()?),
                fill_kind: fill_from_u8(self.read_u8()?)?,
                color_a: self.read_oklab()?,
                color_b: self.read_oklab()?,
                grad_geom: self.read_f32x4()?,
                uv_rect: self.read_f32x4()?,
                opacity: self.read_f32()?,
            }),
            CmdOpcode::StartMorph => Ok(Command::StartMorph {
                node: NodeId::from_raw(self.read_u64()?),
                target_shape: shape_from_u8(self.read_u8()?)?,
                target_param0: self.read_f32()?,
                target_color: self.read_oklab()?,
                stiffness: self.read_f32()?,
                damping: self.read_f32()?,
                mass: self.read_f32()?,
            }),
            CmdOpcode::StartSpring => Ok(Command::StartSpring {
                node: NodeId::from_raw(self.read_u64()?),
                property: SpringProperty::try_from(self.read_u8()?)?,
                target: self.read_f32()?,
                stiffness: self.read_f32()?,
                damping: self.read_f32()?,
                mass: self.read_f32()?,
            }),
            CmdOpcode::SetTheme => Ok(Command::SetTheme {
                theme_id: self.read_u32()?,
                transition_ms: self.read_f32()?,
            }),
            CmdOpcode::SetLayout => Ok(Command::SetLayout {
                node: NodeId::from_raw(self.read_u64()?),
                pos_x: self.read_f32()?,
                pos_y: self.read_f32()?,
                half_width: self.read_f32()?,
                half_height: self.read_f32()?,
                unit_flags: self.read_u32()?,
            }),
            CmdOpcode::SetAriaLabel => {
                let node = NodeId::from_raw(self.read_u64()?);
                let len = self.read_u32()? as usize;
                let bytes = self.read_slice(len)?;
                let label = core::str::from_utf8(bytes).map_err(|_| CmdError::InvalidUtf8)?;
                Ok(Command::SetAriaLabel { node, label })
            }
            CmdOpcode::SetVisibility => Ok(Command::SetVisibility {
                node: NodeId::from_raw(self.read_u64()?),
                visible: self.read_u8()? != 0,
            }),
            CmdOpcode::SetParent => Ok(Command::SetParent {
                node: NodeId::from_raw(self.read_u64()?),
                parent: NodeId::from_raw(self.read_u64()?),
            }),
            CmdOpcode::SetNodeTokens => {
                let node = NodeId::from_raw(self.read_u64()?);
                let token_a = self.read_u16()?;
                let token_b = self.read_u16()?;
                let flags = self.read_u8()?;
                Ok(Command::SetNodeTokens {
                    node,
                    token_a,
                    token_b,
                    use_token_a: (flags & 1) != 0,
                    use_token_b: (flags & 2) != 0,
                })
            }
        }
    }
}

impl<'a> Iterator for CmdDecoder<'a> {
    type Item = Result<Command<'a>, CmdError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.failed || self.offset >= self.bytes.len() {
            return None;
        }
        match self.decode_next() {
            Ok(cmd) => Some(Ok(cmd)),
            Err(e) => {
                self.failed = true;
                Some(Err(e))
            }
        }
    }
}

/// Decodes a compact binary command buffer into an iterator of [`Command`]s
/// with zero heap allocations.
#[inline]
pub const fn decode_commands(bytes: &[u8]) -> CmdDecoder<'_> {
    CmdDecoder::new(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_buffer_roundtrip_all_variants() {
        let n1 = NodeId::from_parts(10, 2);
        let n2 = NodeId::from_parts(11, 3);
        let commands = [
            Command::CreateNode {
                node: n1,
                parent: NodeId::INVALID,
                z_index: 5,
                flags: 1,
            },
            Command::SetTransform {
                node: n1,
                center_x: 120.5,
                center_y: 240.25,
                half_width: 64.0,
                half_height: 32.0,
                rotation_rad: 0.75,
                z_index: 12,
            },
            Command::SetShape {
                node: n1,
                shape: ShapeKind::Squircle,
                param0: 16.0,
                param1: 4.0,
                csg_op: CsgOp::SmoothMin,
                smooth_k: 0.15,
                elevation_blur: 12.0,
                elevation_spread: 2.0,
            },
            Command::SetFill {
                node: n1,
                fill_kind: FillKind::LinearGradient,
                color_a: Oklab::new(0.7, 0.1, -0.1, 1.0),
                color_b: Oklab::new(0.4, -0.05, 0.12, 0.8),
                grad_geom: [-1.0, 0.0, 1.0, 0.0],
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                opacity: 0.9,
            },
            Command::StartMorph {
                node: n1,
                target_shape: ShapeKind::Star,
                target_param0: 5.0,
                target_color: Oklab::new(0.8, 0.15, 0.05, 1.0),
                stiffness: 280.0,
                damping: 24.0,
                mass: 1.0,
            },
            Command::StartSpring {
                node: n1,
                property: SpringProperty::PosX,
                target: 512.0,
                stiffness: 300.0,
                damping: 20.0,
                mass: 1.5,
            },
            Command::SetTheme {
                theme_id: 2,
                transition_ms: 200.0,
            },
            Command::SetLayout {
                node: n1,
                pos_x: 10.0,
                pos_y: 20.0,
                half_width: 50.0,
                half_height: 25.0,
                unit_flags: 0x0F,
            },
            Command::SetAriaLabel {
                node: n1,
                label: "Play Video ▶",
            },
            Command::SetVisibility {
                node: n1,
                visible: false,
            },
            Command::SetParent {
                node: n2,
                parent: n1,
            },
            Command::SetNodeTokens {
                node: n1,
                token_a: 3,
                token_b: 7,
                use_token_a: true,
                use_token_b: false,
            },
            Command::DestroyNode { node: n2 },
        ];

        let mut enc = CmdEncoder::new();
        for c in &commands {
            enc.encode(c);
        }

        // Also test zero-alloc SliceCmdEncoder on the same commands.
        let mut raw_slice = [0u8; 1024];
        let mut slice_enc = SliceCmdEncoder::new(&mut raw_slice);
        for c in &commands {
            slice_enc.encode(c).unwrap();
        }
        assert_eq!(slice_enc.as_bytes(), enc.as_bytes());

        let decoded: Vec<_> = decode_commands(enc.as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(decoded, commands);
    }

    #[test]
    fn truncated_and_invalid_commands_return_errors() {
        let mut enc = CmdEncoder::new();
        enc.encode(&Command::DestroyNode {
            node: NodeId::from_parts(1, 1),
        });
        let truncated = &enc.as_bytes()[..enc.as_bytes().len() - 2];
        let mut dec = decode_commands(truncated);
        assert_eq!(dec.next(), Some(Err(CmdError::UnexpectedEof)));
        assert_eq!(dec.next(), None);

        let bad_op = [250u8, 0, 0];
        let mut dec2 = decode_commands(&bad_op);
        assert_eq!(dec2.next(), Some(Err(CmdError::UnknownOpcode(250))));
    }
}
