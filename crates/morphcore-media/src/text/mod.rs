//! HarfBuzz (`rustybuzz`) + `unicode-bidi` shaping + pure-Rust MSDF glyph atlas generator.

pub mod atlas;
pub mod font;
pub mod msdf;
pub mod paragraph;
pub mod shaper;

pub use atlas::{AtlasGlyph, FLAG_VISIBLE, GlyphCacheKey, MsdfAtlas, MsdfGlyphQuad, ShelfPacker, TextAlign};
pub use font::{
    FontDescriptor, FontFace, FontMetrics, FontRegistry, SYSTEM_FONT_CANDIDATES,
    load_system_font, load_system_font_from_candidates,
};
pub use msdf::{
    Contour, EdgeColor, EdgeSegment, MsdfConfig, MsdfGlyphBitmap, MsdfOutline, generate_glyph_msdf,
};
pub use paragraph::{
    ParagraphLayout, ParagraphLine, ParagraphOptions, TextFieldState, layout_paragraph,
    prepare_paragraph_quads_into,
};
pub use shaper::{ShapedGlyph, ShapedRun, ShapedText, ShapingOptions, TextDirection, TextShaper};

#[cfg(test)]
mod tests;

use std::fmt;
use std::path::PathBuf;

/// Errors returned by text loading, shaping, MSDF generation, and atlas packing.
#[derive(Debug)]
pub enum TextError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    FontParse(ttf_parser::FaceParsingError),
    InvalidRustybuzzFace,
    NoSystemFontFound {
        tried: Vec<PathBuf>,
    },
    InvalidGlyphId(u16),
    AtlasFull {
        glyph_width: u32,
        glyph_height: u32,
    },
}

impl fmt::Display for TextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "failed to read font '{}': {source}", path.display())
            }
            Self::FontParse(err) => write!(f, "failed to parse font face: {err}"),
            Self::InvalidRustybuzzFace => write!(f, "failed to initialize rustybuzz shaping face"),
            Self::NoSystemFontFound { tried } => {
                write!(f, "no system font found; tried: {tried:?}")
            }
            Self::InvalidGlyphId(id) => write!(f, "invalid glyph id {id}"),
            Self::AtlasFull {
                glyph_width,
                glyph_height,
            } => write!(
                f,
                "MSDF atlas is full and cannot fit {glyph_width}x{glyph_height} glyph"
            ),
        }
    }
}

impl std::error::Error for TextError {}
