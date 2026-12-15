use std::ops::Range;

use unicode_bidi::{BidiInfo, Level};

use super::font::{FontFace, FontMetrics};
use super::TextError;

/// Paragraph/run text direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextDirection {
    /// Left-to-right.
    #[default]
    Ltr,
    /// Right-to-left (Arabic, Hebrew, etc.).
    Rtl,
}

impl TextDirection {
    #[inline]
    pub fn is_rtl(self) -> bool {
        matches!(self, Self::Rtl)
    }

    #[inline]
    fn to_bidi_level(self) -> Level {
        match self {
            Self::Ltr => Level::ltr(),
            Self::Rtl => Level::rtl(),
        }
    }
}

/// Options controlling `rustybuzz` shaping and `unicode-bidi` reordering.
#[derive(Debug, Clone)]
pub struct ShapingOptions {
    /// Desired font size in logical pixels.
    pub font_size_px: f32,
    /// Optional forced base paragraph direction (`None` = auto-detect via Unicode BiDi).
    pub base_direction: Option<TextDirection>,
    /// Enable standard ligatures (`liga`, `clig`, `rlig`). Default `true`.
    pub enable_ligatures: bool,
    /// Enable horizontal/vertical kerning (`kern`). Default `true`.
    pub enable_kerning: bool,
    /// Additional OpenType features applied during shaping.
    pub extra_features: Vec<rustybuzz::Feature>,
}

impl Default for ShapingOptions {
    fn default() -> Self {
        Self {
            font_size_px: 16.0,
            base_direction: None,
            enable_ligatures: true,
            enable_kerning: true,
            extra_features: Vec::new(),
        }
    }
}

/// A single positioned glyph produced by [`TextShaper`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapedGlyph {
    /// Font glyph index.
    pub glyph_id: u16,
    /// Byte offset into the original input string.
    pub cluster: u32,
    /// Horizontal advance in logical pixels.
    pub x_advance: f32,
    /// Vertical advance in logical pixels.
    pub y_advance: f32,
    /// Horizontal placement offset in logical pixels.
    pub x_offset: f32,
    /// Vertical placement offset in logical pixels (Y-up).
    pub y_offset: f32,
    /// Visual run direction of this glyph.
    pub direction: TextDirection,
}

/// Contiguous visual run of shaped glyphs with uniform direction.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedRun {
    /// Byte range in the original input string.
    pub byte_range: Range<usize>,
    /// Visual direction of the run.
    pub direction: TextDirection,
    /// Unicode BiDi embedding level.
    pub bidi_level: u8,
    /// Range into [`ShapedText::glyphs`].
    pub glyph_range: Range<usize>,
    /// Total horizontal advance of this run in logical pixels.
    pub advance_x: f32,
}

/// Full visual-order shaped result for a line/paragraph of text.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedText {
    /// Font ID used to shape this text.
    pub font_id: u32,
    /// Requested font size in logical pixels.
    pub font_size_px: f32,
    /// Resolved base paragraph direction.
    pub base_direction: TextDirection,
    /// Font metrics at the requested size.
    pub metrics: FontMetrics,
    /// Glyphs ordered visually left-to-right for rendering.
    pub glyphs: Vec<ShapedGlyph>,
    /// Visual runs ordered left-to-right.
    pub runs: Vec<ShapedRun>,
    /// Total horizontal advance across all runs in logical pixels.
    pub total_advance_x: f32,
}

impl ShapedText {
    /// Scaled line ascent in pixels.
    #[inline]
    pub fn ascent_px(&self) -> f32 {
        self.metrics.ascent_px(self.font_size_px)
    }

    /// Scaled line descent in pixels (typically negative).
    #[inline]
    pub fn descent_px(&self) -> f32 {
        self.metrics.descent_px(self.font_size_px)
    }

    /// Scaled line height in pixels.
    #[inline]
    pub fn line_height_px(&self) -> f32 {
        self.metrics.line_height_px(self.font_size_px)
    }
}

/// HarfBuzz (`rustybuzz`) + `unicode-bidi` text shaper.
///
/// Reuses internal scratch buffers across shaping calls to minimize heap allocations.
pub struct TextShaper {
    unicode_buffer: Option<rustybuzz::UnicodeBuffer>,
    features_scratch: Vec<rustybuzz::Feature>,
}

impl Default for TextShaper {
    fn default() -> Self {
        Self::new()
    }
}

impl TextShaper {
    /// Create a new reusable text shaper.
    pub fn new() -> Self {
        Self {
            unicode_buffer: Some(rustybuzz::UnicodeBuffer::new()),
            features_scratch: Vec::with_capacity(8),
        }
    }

    /// Shape `text` with `font` using the provided [`ShapingOptions`].
    ///
    /// Performs Unicode BiDi analysis (`unicode-bidi`) to reorder mixed LTR/RTL runs into
    /// visual left-to-right order, then shapes each run with `rustybuzz` (supporting
    /// kerning, OpenType ligatures, and RTL contextual shaping).
    pub fn shape(
        &mut self,
        font: &FontFace<'_>,
        text: &str,
        options: &ShapingOptions,
    ) -> Result<ShapedText, TextError> {
        let rb_face = font.rustybuzz_face()?;
        let metrics = font.metrics();
        let font_size_px = options.font_size_px.max(0.01);
        let scale = metrics.scale_for_px(font_size_px);

        if text.is_empty() {
            return Ok(ShapedText {
                font_id: font.id(),
                font_size_px,
                base_direction: options.base_direction.unwrap_or(TextDirection::Ltr),
                metrics,
                glyphs: Vec::new(),
                runs: Vec::new(),
                total_advance_x: 0.0,
            });
        }

        self.build_features(options);

        let bidi_info = BidiInfo::new(text, options.base_direction.map(TextDirection::to_bidi_level));
        let base_direction = bidi_info
            .paragraphs
            .first()
            .map(|p| {
                if p.level.is_rtl() {
                    TextDirection::Rtl
                } else {
                    TextDirection::Ltr
                }
            })
            .unwrap_or_else(|| options.base_direction.unwrap_or(TextDirection::Ltr));

        let mut glyphs = Vec::with_capacity(text.chars().count());
        let mut runs = Vec::with_capacity(bidi_info.paragraphs.len().max(1));
        let mut total_advance_x = 0.0f32;

        for para in &bidi_info.paragraphs {
            let (levels, visual_ranges) = bidi_info.visual_runs(para, para.range.clone());
            for byte_range in visual_ranges {
                if byte_range.is_empty() {
                    continue;
                }
                let level = levels[byte_range.start];
                let run_dir = if level.is_rtl() {
                    TextDirection::Rtl
                } else {
                    TextDirection::Ltr
                };

                let mut buf = self.unicode_buffer.take().unwrap_or_default();
                buf.push_str(&text[byte_range.clone()]);
                buf.set_direction(match run_dir {
                    TextDirection::Ltr => rustybuzz::Direction::LeftToRight,
                    TextDirection::Rtl => rustybuzz::Direction::RightToLeft,
                });
                buf.guess_segment_properties();

                let glyph_buf = rustybuzz::shape(&rb_face, &self.features_scratch, buf);
                let infos = glyph_buf.glyph_infos();
                let positions = glyph_buf.glyph_positions();

                let start_glyph = glyphs.len();
                let mut run_advance_x = 0.0f32;
                let base_cluster = byte_range.start as u32;

                for (info, pos) in infos.iter().zip(positions.iter()) {
                    let x_advance = pos.x_advance as f32 * scale;
                    let y_advance = pos.y_advance as f32 * scale;
                    let x_offset = pos.x_offset as f32 * scale;
                    let y_offset = pos.y_offset as f32 * scale;
                    run_advance_x += x_advance;
                    glyphs.push(ShapedGlyph {
                        glyph_id: info.glyph_id as u16,
                        cluster: base_cluster.saturating_add(info.cluster),
                        x_advance,
                        y_advance,
                        x_offset,
                        y_offset,
                        direction: run_dir,
                    });
                }

                let end_glyph = glyphs.len();
                total_advance_x += run_advance_x;
                runs.push(ShapedRun {
                    byte_range,
                    direction: run_dir,
                    bidi_level: level.number(),
                    glyph_range: start_glyph..end_glyph,
                    advance_x: run_advance_x,
                });

                self.unicode_buffer = Some(glyph_buf.clear());
            }
        }

        Ok(ShapedText {
            font_id: font.id(),
            font_size_px,
            base_direction,
            metrics,
            glyphs,
            runs,
            total_advance_x,
        })
    }

    fn build_features(&mut self, options: &ShapingOptions) {
        self.features_scratch.clear();
        let liga_val = u32::from(options.enable_ligatures);
        let kern_val = u32::from(options.enable_kerning);
        self.features_scratch.push(rustybuzz::Feature::new(
            ttf_parser::Tag::from_bytes(b"liga"),
            liga_val,
            ..,
        ));
        self.features_scratch.push(rustybuzz::Feature::new(
            ttf_parser::Tag::from_bytes(b"clig"),
            liga_val,
            ..,
        ));
        self.features_scratch.push(rustybuzz::Feature::new(
            ttf_parser::Tag::from_bytes(b"rlig"),
            liga_val,
            ..,
        ));
        self.features_scratch.push(rustybuzz::Feature::new(
            ttf_parser::Tag::from_bytes(b"kern"),
            kern_val,
            ..,
        ));
        self.features_scratch
            .extend_from_slice(&options.extra_features);
    }
}
