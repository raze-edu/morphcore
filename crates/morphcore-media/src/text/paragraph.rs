//! Multiline paragraph wrapping, caret/point hit-testing, and TextField editing state.

use std::ops::Range;

use super::atlas::{MsdfAtlas, MsdfGlyphQuad, TextAlign};
use super::font::FontFace;
use super::shaper::{ShapedText, ShapingOptions, TextShaper};
use super::TextError;

/// Options controlling multiline paragraph layout and word wrapping.
#[derive(Debug, Clone)]
pub struct ParagraphOptions {
    pub font_size_px: f32,
    pub max_width_px: Option<f32>,
    pub line_height_mul: f32,
    pub align: TextAlign,
    pub wrap: bool,
}

impl Default for ParagraphOptions {
    fn default() -> Self {
        Self {
            font_size_px: 16.0,
            max_width_px: None,
            line_height_mul: 1.35,
            align: TextAlign::Left,
            wrap: true,
        }
    }
}

/// A single wrapped and shaped line inside a [`ParagraphLayout`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParagraphLine {
    pub byte_range: Range<usize>,
    pub text: String,
    pub shaped: ShapedText,
    pub baseline_y: f32,
    pub width_px: f32,
}

/// Complete multiline paragraph layout result.
#[derive(Debug, Clone, PartialEq)]
pub struct ParagraphLayout {
    pub lines: Vec<ParagraphLine>,
    pub width_px: f32,
    pub height_px: f32,
    pub line_height_px: f32,
}

impl ParagraphLayout {
    /// Returns `[x, baseline_y]` relative to paragraph top-left origin for `byte_index`.
    pub fn caret_position(&self, byte_index: usize) -> [f32; 2] {
        if self.lines.is_empty() {
            return [0.0, self.line_height_px * 0.8];
        }
        for line in &self.lines {
            if byte_index <= line.byte_range.end {
                let rel_bytes = byte_index.saturating_sub(line.byte_range.start);
                let mut x = 0.0f32;
                for g in &line.shaped.glyphs {
                    if (g.cluster as usize) < rel_bytes {
                        x += g.x_advance;
                    } else {
                        break;
                    }
                }
                return [x, line.baseline_y];
            }
        }
        let last = self.lines.last().unwrap();
        [last.width_px, last.baseline_y]
    }

    /// Maps local `(x, y)` coordinates (relative to paragraph top-left) to the nearest UTF-8 byte index.
    pub fn byte_index_from_point(&self, x: f32, y: f32) -> usize {
        if self.lines.is_empty() {
            return 0;
        }
        let line_idx = if self.line_height_px > 0.0 {
            ((y.max(0.0)) / self.line_height_px)
                .floor()
                .clamp(0.0, (self.lines.len() - 1) as f32) as usize
        } else {
            0
        };
        let line = &self.lines[line_idx];
        let mut pen_x = 0.0f32;
        let mut best_rel = 0usize;
        let mut best_dist = (x - 0.0).abs();

        for g in &line.shaped.glyphs {
            pen_x += g.x_advance;
            let d = (x - pen_x).abs();
            if d < best_dist {
                best_dist = d;
                // Advance past the cluster containing this glyph
                let after = line.text[g.cluster as usize..]
                    .char_indices()
                    .nth(1)
                    .map(|(off, _)| g.cluster as usize + off)
                    .unwrap_or(line.text.len());
                best_rel = after;
            }
        }
        (line.byte_range.start + best_rel).min(line.byte_range.end)
    }
}

/// Shapes and wraps `text` across `\n` hard breaks and `max_width_px` soft boundaries.
pub fn layout_paragraph(
    shaper: &mut TextShaper,
    face: &FontFace<'_>,
    text: &str,
    opts: &ParagraphOptions,
) -> Result<ParagraphLayout, TextError> {
    let font_size = opts.font_size_px.max(1.0);
    let metrics = face.metrics();
    let ascent = metrics.ascent_px(font_size).max(font_size * 0.8);
    let base_lh = metrics.line_height_px(font_size).max(font_size);
    let line_height_px = (base_lh * opts.line_height_mul.max(0.8)).max(font_size);

    let shape_opts = ShapingOptions {
        font_size_px: font_size,
        ..Default::default()
    };

    let mut lines = Vec::new();
    let max_w = if opts.wrap {
        opts.max_width_px.filter(|&w| w > 1.0)
    } else {
        None
    };

    // Split by explicit newlines while tracking byte offsets into `text`.
    let mut para_start = 0usize;
    let total_len = text.len();
    loop {
        let rel_nl = text[para_start..].find('\n');
        let para_end = match rel_nl {
            Some(off) => para_start + off,
            None => total_len,
        };
        let segment = &text[para_start..para_end];

        if segment.is_empty() || max_w.is_none() {
            let shaped = shaper.shape(face, segment, &shape_opts)?;
            let w = shaped.total_advance_x;
            let baseline_y = ascent + lines.len() as f32 * line_height_px;
            lines.push(ParagraphLine {
                byte_range: para_start..para_end,
                text: segment.to_string(),
                shaped,
                baseline_y,
                width_px: w,
            });
        } else {
            let limit = max_w.unwrap();
            wrap_segment(
                shaper,
                face,
                segment,
                para_start,
                limit,
                ascent,
                line_height_px,
                &shape_opts,
                &mut lines,
            )?;
        }

        if let Some(off) = rel_nl {
            para_start = para_start + off + 1;
            if para_start == total_len {
                let shaped = shaper.shape(face, "", &shape_opts)?;
                let baseline_y = ascent + lines.len() as f32 * line_height_px;
                lines.push(ParagraphLine {
                    byte_range: total_len..total_len,
                    text: String::new(),
                    shaped,
                    baseline_y,
                    width_px: 0.0,
                });
                break;
            }
        } else {
            break;
        }
    }

    let width_px = lines
        .iter()
        .map(|l| l.width_px)
        .fold(0.0f32, f32::max);
    let height_px = (lines.len().max(1) as f32) * line_height_px;

    Ok(ParagraphLayout {
        lines,
        width_px,
        height_px,
        line_height_px,
    })
}

#[allow(clippy::too_many_arguments)]
fn wrap_segment(
    shaper: &mut TextShaper,
    face: &FontFace<'_>,
    segment: &str,
    base_offset: usize,
    max_w: f32,
    ascent: f32,
    line_height_px: f32,
    shape_opts: &ShapingOptions,
    out: &mut Vec<ParagraphLine>,
) -> Result<(), TextError> {
    let mut line_start = 0usize;

    // Collect word boundary end byte positions (after each non-space token or space)
    let mut boundaries = Vec::new();
    let mut in_space = false;
    for (idx, ch) in segment.char_indices() {
        let is_sp = ch.is_whitespace();
        if idx > 0 && is_sp != in_space {
            boundaries.push(idx);
        }
        in_space = is_sp;
    }
    boundaries.push(segment.len());

    let mut bi = 0usize;
    while line_start < segment.len() {
        // Advance word boundaries while shaped width <= max_w
        let mut last_fit_end = line_start;
        while bi < boundaries.len() {
            let cand_end = boundaries[bi];
            if cand_end <= line_start {
                bi += 1;
                continue;
            }
            let cand_slice = segment[line_start..cand_end].trim_end();
            if cand_slice.is_empty() {
                last_fit_end = cand_end;
                bi += 1;
                continue;
            }
            let shaped = shaper.shape(face, cand_slice, shape_opts)?;
            if shaped.total_advance_x <= max_w {
                last_fit_end = cand_end;
                bi += 1;
            } else {
                break;
            }
        }

        if last_fit_end == line_start {
            // Single word exceeds `max_w`: fall back to character wrapping
            let mut char_fit_end = line_start;
            for (rel_idx, ch) in segment[line_start..].char_indices() {
                let cand_end = line_start + rel_idx + ch.len_utf8();
                let shaped = shaper.shape(face, &segment[line_start..cand_end], shape_opts)?;
                if shaped.total_advance_x <= max_w || char_fit_end == line_start {
                    char_fit_end = cand_end;
                } else {
                    break;
                }
            }
            last_fit_end = char_fit_end;
            while bi < boundaries.len() && boundaries[bi] <= last_fit_end {
                bi += 1;
            }
        }

        let raw_line = &segment[line_start..last_fit_end];
        let trimmed = raw_line.trim_end();
        let shaped = shaper.shape(face, trimmed, shape_opts)?;
        let w = shaped.total_advance_x;
        let baseline_y = ascent + out.len() as f32 * line_height_px;
        out.push(ParagraphLine {
            byte_range: (base_offset + line_start)..(base_offset + line_start + trimmed.len()),
            text: trimmed.to_string(),
            shaped,
            baseline_y,
            width_px: w,
        });

        // Skip leading spaces on wrapped next line
        line_start = last_fit_end;
        while line_start < segment.len() {
            let ch = segment[line_start..].chars().next().unwrap();
            if ch == ' ' || ch == '\t' {
                line_start += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    Ok(())
}

/// Appends MSDF glyph quads for every line in `layout` into `out`.
pub fn prepare_paragraph_quads_into(
    atlas: &mut MsdfAtlas,
    face: &FontFace<'_>,
    layout: &ParagraphLayout,
    origin_top_left: [f32; 2],
    align: TextAlign,
    color_oklab: [f32; 4],
    out: &mut Vec<MsdfGlyphQuad>,
) -> Result<(), TextError> {
    let origin_x = match align {
        TextAlign::Left => origin_top_left[0],
        TextAlign::Center => origin_top_left[0] + layout.width_px * 0.5,
        TextAlign::Right => origin_top_left[0] + layout.width_px,
    };
    for line in &layout.lines {
        if line.shaped.glyphs.is_empty() {
            continue;
        }
        atlas.prepare_text_quads_into(
            face,
            &line.shaped,
            [origin_x, origin_top_left[1] + line.baseline_y],
            color_oklab,
            align,
            0.0,
            out,
        )?;
    }
    Ok(())
}

/// Interactive single-line or multiline text input buffer with caret, selection, and masking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextFieldState {
    pub text: String,
    /// Caret position as a Unicode scalar (char) index in `0..=text.chars().count()`.
    pub cursor: usize,
    /// Optional selection anchor (char index).
    pub selection_anchor: Option<usize>,
    pub multiline: bool,
    pub password: bool,
    pub max_len: Option<usize>,
    pub placeholder: String,
}

impl Default for TextFieldState {
    fn default() -> Self {
        Self::new("")
    }
}

impl TextFieldState {
    pub fn new(initial: impl Into<String>) -> Self {
        let text = initial.into();
        let cursor = text.chars().count();
        Self {
            text,
            cursor,
            selection_anchor: None,
            multiline: false,
            password: false,
            max_len: None,
            placeholder: String::new(),
        }
    }

    #[inline]
    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    #[inline]
    fn char_to_byte(&self, char_idx: usize) -> usize {
        self.text
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.text.len())
    }

    /// Returns sorted `(start_char, end_char)` when a non-empty selection exists.
    pub fn selected_range(&self) -> Option<(usize, usize)> {
        let anchor = self.selection_anchor?;
        if anchor == self.cursor {
            None
        } else if anchor < self.cursor {
            Some((anchor, self.cursor))
        } else {
            Some((self.cursor, anchor))
        }
    }

    pub fn delete_selection(&mut self) -> bool {
        let Some((s, e)) = self.selected_range() else {
            return false;
        };
        let bs = self.char_to_byte(s);
        let be = self.char_to_byte(e);
        self.text.replace_range(bs..be, "");
        self.cursor = s;
        self.selection_anchor = None;
        true
    }

    pub fn insert_char(&mut self, ch: char) -> bool {
        if ch == '\n' && !self.multiline {
            return false;
        }
        if ch.is_control() && ch != '\n' {
            return false;
        }
        self.delete_selection();
        if let Some(limit) = self.max_len
            && self.char_len() >= limit
        {
            return false;
        }
        let b = self.char_to_byte(self.cursor);
        self.text.insert(b, ch);
        self.cursor += 1;
        true
    }

    pub fn insert_str(&mut self, s: &str) -> usize {
        let mut count = 0;
        for ch in s.chars() {
            if self.insert_char(ch) {
                count += 1;
            }
        }
        count
    }

    pub fn backspace(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        if self.cursor == 0 {
            return false;
        }
        let prev = self.cursor - 1;
        let bs = self.char_to_byte(prev);
        let be = self.char_to_byte(self.cursor);
        self.text.replace_range(bs..be, "");
        self.cursor = prev;
        true
    }

    pub fn delete(&mut self) -> bool {
        if self.delete_selection() {
            return true;
        }
        let len = self.char_len();
        if self.cursor >= len {
            return false;
        }
        let bs = self.char_to_byte(self.cursor);
        let be = self.char_to_byte(self.cursor + 1);
        self.text.replace_range(bs..be, "");
        true
    }

    pub fn move_left(&mut self, select: bool) {
        self.update_selection_anchor(select);
        if select {
            self.cursor = self.cursor.saturating_sub(1);
        } else if let Some((s, _)) = self.selected_range() {
            self.cursor = s;
            self.selection_anchor = None;
        } else {
            self.cursor = self.cursor.saturating_sub(1);
        }
    }

    pub fn move_right(&mut self, select: bool) {
        self.update_selection_anchor(select);
        let len = self.char_len();
        if select {
            self.cursor = (self.cursor + 1).min(len);
        } else if let Some((_, e)) = self.selected_range() {
            self.cursor = e;
            self.selection_anchor = None;
        } else {
            self.cursor = (self.cursor + 1).min(len);
        }
    }

    pub fn move_home(&mut self, select: bool) {
        self.update_selection_anchor(select);
        self.cursor = 0;
        if !select {
            self.selection_anchor = None;
        }
    }

    pub fn move_end(&mut self, select: bool) {
        self.update_selection_anchor(select);
        self.cursor = self.char_len();
        if !select {
            self.selection_anchor = None;
        }
    }

    pub fn select_all(&mut self) {
        self.selection_anchor = Some(0);
        self.cursor = self.char_len();
    }

    pub fn display_text(&self) -> String {
        if self.password {
            "*".repeat(self.char_len())
        } else {
            self.text.clone()
        }
    }

    fn update_selection_anchor(&mut self, select: bool) {
        if select {
            if self.selection_anchor.is_none() {
                self.selection_anchor = Some(self.cursor);
            }
        } else if self.selected_range().is_none() {
            self.selection_anchor = None;
        }
    }
}
