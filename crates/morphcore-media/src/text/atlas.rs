use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use super::font::FontFace;
use super::msdf::{generate_glyph_msdf, MsdfConfig};
use super::shaper::ShapedText;
use super::TextError;

/// Visibility flag bit matching `shaders/msdf_text.wgsl`.
pub const FLAG_VISIBLE: u32 = 1 << 0;

/// Horizontal text alignment relative to `origin_px[0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

/// Cache key identifying a rasterized glyph in [`MsdfAtlas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlyphCacheKey {
    pub font_id: u32,
    pub glyph_id: u16,
}

/// Cached glyph metadata stored in [`MsdfAtlas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtlasGlyph {
    /// Normalized texture coordinates `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Bearing from pen origin to top-left of padded bitmap at `atlas_glyph_size_px` (`[bx, by_up]`).
    pub bearing: [f32; 2],
    /// Horizontal advance at `atlas_glyph_size_px`.
    pub advance: f32,
    /// Padded bitmap dimensions in atlas pixels `[width, height]`.
    pub size_px: [f32; 2],
    /// Reference font size used when generating this atlas glyph.
    pub atlas_glyph_size_px: f32,
    /// Signed distance field range in atlas pixels.
    pub px_range: f32,
    /// True if the glyph has no outline geometry (e.g. space).
    pub is_empty: bool,
}

/// GPU-ready MSDF glyph quad (`#[repr(C)]`, 64 bytes, 16-byte aligned).
///
/// Binary-compatible with `morphcore_gpu::msdf::MsdfGlyphInstance`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MsdfGlyphQuad {
    /// `[center_x, center_y, half_width, half_height]` in logical coordinates.
    pub pos_size: [f32; 4],
    /// Normalized atlas UV rect `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Perceptual OKLab fill color `[L, a, b, alpha]`.
    pub color_oklab: [f32; 4],
    /// `[glyph_flags, px_range_bits, rotation_rad_bits, reserved]`.
    pub flags: [u32; 4],
}

impl Default for MsdfGlyphQuad {
    fn default() -> Self {
        Self::zeroed()
    }
}

#[derive(Debug, Clone, Copy)]
struct Shelf {
    y: u32,
    height: u32,
    x_cursor: u32,
}

/// Simple shelf rectangle packer with 1px gutter padding between packed slots.
#[derive(Debug, Clone)]
pub struct ShelfPacker {
    width: u32,
    height: u32,
    gutter_px: u32,
    shelves: Vec<Shelf>,
    next_y: u32,
}

impl ShelfPacker {
    pub fn new(width: u32, height: u32, gutter_px: u32) -> Self {
        let gutter = gutter_px.max(1);
        Self {
            width: width.max(gutter * 2 + 1),
            height: height.max(gutter * 2 + 1),
            gutter_px: gutter,
            shelves: Vec::with_capacity(32),
            next_y: gutter,
        }
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Grow the packer's vertical capacity without invalidating previously allocated coordinates.
    pub fn grow_height(&mut self, new_height: u32) {
        if new_height > self.height {
            self.height = new_height;
        }
    }

    /// Check whether a `(w, h)` rectangle can fit in the current packer capacity without mutating state.
    pub fn can_fit(&self, w: u32, h: u32) -> bool {
        if w == 0 || h == 0 {
            return true;
        }
        if w + self.gutter_px * 2 > self.width || h + self.gutter_px * 2 > self.height {
            return false;
        }
        if self
            .shelves
            .iter()
            .any(|s| h <= s.height && s.x_cursor + w + self.gutter_px <= self.width)
        {
            return true;
        }
        self.next_y + h + self.gutter_px <= self.height
    }

    /// Allocate a `(w, h)` rectangle returning its top-left `(x, y)` inside the atlas.
    pub fn allocate(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        if w == 0 || h == 0 {
            return Some((0, 0));
        }
        if w + self.gutter_px * 2 > self.width || h + self.gutter_px * 2 > self.height {
            return None;
        }

        // First fit among existing shelves.
        for shelf in &mut self.shelves {
            if h <= shelf.height && shelf.x_cursor + w + self.gutter_px <= self.width {
                let x = shelf.x_cursor;
                shelf.x_cursor += w + self.gutter_px;
                return Some((x, shelf.y));
            }
        }

        // Open a new shelf if vertical room remains.
        if self.next_y + h + self.gutter_px <= self.height {
            let y = self.next_y;
            self.shelves.push(Shelf {
                y,
                height: h,
                x_cursor: self.gutter_px + w + self.gutter_px,
            });
            self.next_y = y + h + self.gutter_px;
            return Some((self.gutter_px, y));
        }

        None
    }
}

/// RGBA8 MSDF glyph atlas with shelf rectangle packing and `(font_id, glyph_id)` cache.
pub struct MsdfAtlas {
    width: u32,
    height: u32,
    max_height: u32,
    config: MsdfConfig,
    packer: ShelfPacker,
    pixels: Vec<u8>,
    cache: HashMap<GlyphCacheKey, AtlasGlyph>,
    generation: u64,
}

impl MsdfAtlas {
    /// Default initial atlas width and height in pixels.
    pub const DEFAULT_SIZE: u32 = 512;
    /// Default maximum atlas height when auto-growing.
    pub const DEFAULT_MAX_HEIGHT: u32 = 4096;

    /// Create a new RGBA8 MSDF glyph atlas.
    pub fn new(width: u32, height: u32, config: MsdfConfig) -> Self {
        let width = width.max(64);
        let height = height.max(64);
        let max_height = Self::DEFAULT_MAX_HEIGHT.max(height);
        Self {
            width,
            height,
            max_height,
            config,
            packer: ShelfPacker::new(width, height, config.padding_px.max(1)),
            pixels: vec![0u8; (width * height * 4) as usize],
            cache: HashMap::with_capacity(256),
            generation: 1,
        }
    }

    /// Create an atlas with default 512x512 dimensions and the given [`MsdfConfig`].
    pub fn with_config(config: MsdfConfig) -> Self {
        Self::new(Self::DEFAULT_SIZE, Self::DEFAULT_SIZE, config)
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn config(&self) -> &MsdfConfig {
        &self.config
    }

    /// Raw RGBA8 atlas pixels (`width * height * 4` bytes).
    #[inline]
    pub fn rgba8_pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Monotonically incremented whenever the atlas pixels change.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of cached glyph entries.
    #[inline]
    pub fn cached_glyph_count(&self) -> usize {
        self.cache.len()
    }

    /// Look up an already-cached glyph without generating it.
    #[inline]
    pub fn get_cached(&self, font_id: u32, glyph_id: u16) -> Option<&AtlasGlyph> {
        self.cache.get(&GlyphCacheKey { font_id, glyph_id })
    }

    /// Ensure `(font.id(), glyph_id)` is rasterized and packed into the atlas, returning its metadata.
    pub fn get_or_insert_glyph(
        &mut self,
        font: &FontFace<'_>,
        glyph_id: u16,
    ) -> Result<AtlasGlyph, TextError> {
        let key = GlyphCacheKey {
            font_id: font.id(),
            glyph_id,
        };
        if let Some(&cached) = self.cache.get(&key) {
            return Ok(cached);
        }

        let bmp = generate_glyph_msdf(font, glyph_id, &self.config)?;
        if bmp.is_empty {
            let entry = AtlasGlyph {
                uv_rect: [0.0; 4],
                bearing: [0.0, 0.0],
                advance: bmp.advance_px,
                size_px: [0.0, 0.0],
                atlas_glyph_size_px: bmp.glyph_size_px,
                px_range: bmp.px_range,
                is_empty: true,
            };
            self.cache.insert(key, entry);
            return Ok(entry);
        }

        let (slot_x, slot_y) = match self.packer.allocate(bmp.width, bmp.height) {
            Some(pos) => pos,
            None => {
                self.grow_to_fit(bmp.width, bmp.height)?;
                self.packer
                    .allocate(bmp.width, bmp.height)
                    .ok_or(TextError::AtlasFull {
                        glyph_width: bmp.width,
                        glyph_height: bmp.height,
                    })?
            }
        };

        // Blit glyph bitmap rows into the RGBA8 atlas buffer.
        let stride = (self.width * 4) as usize;
        let row_bytes = (bmp.width * 4) as usize;
        for row in 0..bmp.height as usize {
            let src_start = row * row_bytes;
            let dst_start = (slot_y as usize + row) * stride + (slot_x as usize) * 4;
            self.pixels[dst_start..dst_start + row_bytes]
                .copy_from_slice(&bmp.rgba8[src_start..src_start + row_bytes]);
        }

        let inv_w = 1.0 / (self.width as f32);
        let inv_h = 1.0 / (self.height as f32);
        let u0 = slot_x as f32 * inv_w;
        let v0 = slot_y as f32 * inv_h;
        let u1 = (slot_x + bmp.width) as f32 * inv_w;
        let v1 = (slot_y + bmp.height) as f32 * inv_h;

        let entry = AtlasGlyph {
            uv_rect: [u0, v0, u1, v1],
            bearing: bmp.bearing_px,
            advance: bmp.advance_px,
            size_px: [bmp.width as f32, bmp.height as f32],
            atlas_glyph_size_px: bmp.glyph_size_px,
            px_range: bmp.px_range,
            is_empty: false,
        };
        self.cache.insert(key, entry);
        self.generation = self.generation.wrapping_add(1);
        Ok(entry)
    }

    fn grow_to_fit(&mut self, w: u32, h: u32) -> Result<(), TextError> {
        let mut new_height = self.height;
        while new_height < self.max_height {
            new_height = (new_height * 2).min(self.max_height);
            let old_height = self.height;
            self.height = new_height;
            self.pixels.resize((self.width * new_height * 4) as usize, 0);
            self.packer.grow_height(new_height);

            // Re-normalize cached V coordinates to the taller atlas height.
            let v_scale = (old_height as f32) / (new_height as f32);
            for glyph in self.cache.values_mut() {
                glyph.uv_rect[1] *= v_scale;
                glyph.uv_rect[3] *= v_scale;
            }
            self.generation = self.generation.wrapping_add(1);

            if self.packer.can_fit(w, h) {
                return Ok(());
            }
        }
        Err(TextError::AtlasFull {
            glyph_width: w,
            glyph_height: h,
        })
    }

    /// Generate GPU glyph quads for `shaped` text, allocating and returning a `Vec<MsdfGlyphQuad>`.
    pub fn prepare_text_quads(
        &mut self,
        font: &FontFace<'_>,
        shaped: &ShapedText,
        origin_px: [f32; 2],
        color_oklab: [f32; 4],
        align: TextAlign,
        rotation_rad: f32,
    ) -> Result<Vec<MsdfGlyphQuad>, TextError> {
        let mut out = Vec::with_capacity(shaped.glyphs.len());
        self.prepare_text_quads_into(
            font,
            shaped,
            origin_px,
            color_oklab,
            align,
            rotation_rad,
            &mut out,
        )?;
        Ok(out)
    }

    /// Append GPU glyph quads for `shaped` text into `out` (zero-alloc when `out` has capacity and glyphs are cached).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_text_quads_into(
        &mut self,
        font: &FontFace<'_>,
        shaped: &ShapedText,
        origin_px: [f32; 2],
        color_oklab: [f32; 4],
        align: TextAlign,
        rotation_rad: f32,
        out: &mut Vec<MsdfGlyphQuad>,
    ) -> Result<(), TextError> {
        let align_offset = match align {
            TextAlign::Left => 0.0,
            TextAlign::Center => -0.5 * shaped.total_advance_x,
            TextAlign::Right => -shaped.total_advance_x,
        };

        let cos_r = rotation_rad.cos();
        let sin_r = rotation_rad.sin();
        let has_rot = rotation_rad.abs() > 1e-6;
        let rot_bits = rotation_rad.to_bits();

        let mut pen_x = align_offset;
        let mut pen_y = 0.0f32;

        for glyph in &shaped.glyphs {
            let entry = self.get_or_insert_glyph(font, glyph.glyph_id)?;
            if !entry.is_empty {
                let scale = shaped.font_size_px / entry.atlas_glyph_size_px.max(1.0);
                let quad_w = entry.size_px[0] * scale;
                let quad_h = entry.size_px[1] * scale;
                let left = pen_x + glyph.x_offset + entry.bearing[0] * scale;
                let top = pen_y - glyph.y_offset - entry.bearing[1] * scale;
                let local_cx = left + 0.5 * quad_w;
                let local_cy = top + 0.5 * quad_h;

                let (cx, cy) = if has_rot {
                    (
                        origin_px[0] + local_cx * cos_r - local_cy * sin_r,
                        origin_px[1] + local_cx * sin_r + local_cy * cos_r,
                    )
                } else {
                    (origin_px[0] + local_cx, origin_px[1] + local_cy)
                };

                out.push(MsdfGlyphQuad {
                    pos_size: [cx, cy, 0.5 * quad_w, 0.5 * quad_h],
                    uv_rect: entry.uv_rect,
                    color_oklab,
                    flags: [FLAG_VISIBLE, entry.px_range.to_bits(), rot_bits, 0],
                });
            }

            pen_x += glyph.x_advance;
            pen_y -= glyph.y_advance;
        }

        Ok(())
    }
}
