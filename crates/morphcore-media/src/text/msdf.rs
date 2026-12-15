use std::f64::consts::PI;

use glam::DVec2;
use ttf_parser::{GlyphId, OutlineBuilder};

use super::font::FontFace;
use super::TextError;

/// Configuration for pure-Rust Multi-Channel Signed Distance Field (MSDF) generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsdfConfig {
    /// Nominal em-size in pixels for rasterizing glyphs into the atlas.
    pub glyph_size_px: f32,
    /// Total signed distance field width in atlas pixels (e.g. `4.0` or `6.0`).
    pub px_range: f32,
    /// Extra border padding in pixels around the distance-field halo.
    pub padding_px: u32,
    /// Corner detection angle threshold in radians (default ~14.3 deg).
    pub angle_threshold_rad: f32,
}

impl Default for MsdfConfig {
    fn default() -> Self {
        Self {
            glyph_size_px: 48.0,
            px_range: 4.0,
            padding_px: 1,
            angle_threshold_rad: 0.25,
        }
    }
}

impl MsdfConfig {
    /// Total margin in pixels around the tight glyph bounding box.
    #[inline]
    pub fn total_margin_px(&self) -> u32 {
        let halo = (self.px_range.max(1.0) * 0.5).ceil() as u32;
        halo + self.padding_px.max(1)
    }
}

/// Bitmask assigning an edge segment to R, G, and/or B distance channels.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeColor {
    Black = 0,
    Red = 1,
    Green = 2,
    Yellow = 3,
    Blue = 4,
    Magenta = 5,
    Cyan = 6,
    White = 7,
}

impl EdgeColor {
    #[inline]
    pub const fn has_red(self) -> bool {
        (self as u8 & 1) != 0
    }

    #[inline]
    pub const fn has_green(self) -> bool {
        (self as u8 & 2) != 0
    }

    #[inline]
    pub const fn has_blue(self) -> bool {
        (self as u8 & 4) != 0
    }
}

/// Oriented Bezier edge segment extracted from a font glyph outline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeSegment {
    Linear {
        p0: DVec2,
        p1: DVec2,
        color: EdgeColor,
    },
    Quadratic {
        p0: DVec2,
        p1: DVec2,
        p2: DVec2,
        color: EdgeColor,
    },
    Cubic {
        p0: DVec2,
        p1: DVec2,
        p2: DVec2,
        p3: DVec2,
        color: EdgeColor,
    },
}

impl EdgeSegment {
    #[inline]
    pub fn color(&self) -> EdgeColor {
        match *self {
            Self::Linear { color, .. }
            | Self::Quadratic { color, .. }
            | Self::Cubic { color, .. } => color,
        }
    }

    #[inline]
    pub fn set_color(&mut self, new_color: EdgeColor) {
        match self {
            Self::Linear { color, .. }
            | Self::Quadratic { color, .. }
            | Self::Cubic { color, .. } => *color = new_color,
        }
    }

    #[inline]
    pub fn start(&self) -> DVec2 {
        match *self {
            Self::Linear { p0, .. }
            | Self::Quadratic { p0, .. }
            | Self::Cubic { p0, .. } => p0,
        }
    }

    #[inline]
    pub fn end(&self) -> DVec2 {
        match *self {
            Self::Linear { p1, .. } => p1,
            Self::Quadratic { p2, .. } => p2,
            Self::Cubic { p3, .. } => p3,
        }
    }

    #[inline]
    pub fn eval(&self, t: f64) -> DVec2 {
        let u = 1.0 - t;
        match *self {
            Self::Linear { p0, p1, .. } => p0 * u + p1 * t,
            Self::Quadratic { p0, p1, p2, .. } => {
                p0 * (u * u) + p1 * (2.0 * u * t) + p2 * (t * t)
            }
            Self::Cubic { p0, p1, p2, p3, .. } => {
                let u2 = u * u;
                let t2 = t * t;
                p0 * (u2 * u) + p1 * (3.0 * u2 * t) + p2 * (3.0 * u * t2) + p3 * (t2 * t)
            }
        }
    }

    /// Tangent vector (not necessarily unit length) at `t` in `[0, 1]`, with fallback for coincident control points.
    pub fn direction(&self, t: f64) -> DVec2 {
        match *self {
            Self::Linear { p0, p1, .. } => p1 - p0,
            Self::Quadratic { p0, p1, p2, .. } => {
                let tangent = (p1 - p0) * (1.0 - t) + (p2 - p1) * t;
                if tangent.length_squared() > 1e-18 {
                    tangent * 2.0
                } else {
                    p2 - p0
                }
            }
            Self::Cubic { p0, p1, p2, p3, .. } => {
                let u = 1.0 - t;
                let tangent =
                    (p1 - p0) * (u * u) + (p2 - p1) * (2.0 * u * t) + (p3 - p2) * (t * t);
                if tangent.length_squared() > 1e-18 {
                    tangent * 3.0
                } else if t <= 0.5 {
                    let alt = p2 - p0;
                    if alt.length_squared() > 1e-18 {
                        alt
                    } else {
                        p3 - p0
                    }
                } else {
                    let alt = p3 - p1;
                    if alt.length_squared() > 1e-18 {
                        alt
                    } else {
                        p3 - p0
                    }
                }
            }
        }
    }

    /// Split the edge segment at `t in (0, 1)` into two segments using de Casteljau subdivision.
    pub fn split(&self, t: f64) -> (Self, Self) {
        match *self {
            Self::Linear { p0, p1, color } => {
                let mid = p0.lerp(p1, t);
                (
                    Self::Linear { p0, p1: mid, color },
                    Self::Linear { p0: mid, p1, color },
                )
            }
            Self::Quadratic { p0, p1, p2, color } => {
                let q0 = p0.lerp(p1, t);
                let q1 = p1.lerp(p2, t);
                let mid = q0.lerp(q1, t);
                (
                    Self::Quadratic {
                        p0,
                        p1: q0,
                        p2: mid,
                        color,
                    },
                    Self::Quadratic {
                        p0: mid,
                        p1: q1,
                        p2,
                        color,
                    },
                )
            }
            Self::Cubic {
                p0,
                p1,
                p2,
                p3,
                color,
            } => {
                let q0 = p0.lerp(p1, t);
                let q1 = p1.lerp(p2, t);
                let q2 = p2.lerp(p3, t);
                let r0 = q0.lerp(q1, t);
                let r1 = q1.lerp(q2, t);
                let mid = r0.lerp(r1, t);
                (
                    Self::Cubic {
                        p0,
                        p1: q0,
                        p2: r0,
                        p3: mid,
                        color,
                    },
                    Self::Cubic {
                        p0: mid,
                        p1: r1,
                        p2: q2,
                        p3,
                        color,
                    },
                )
            }
        }
    }

    /// Approximate signed area contribution (`0.5 * sum (x0*y1 - x1*y0)`) for winding polarity detection.
    fn signed_area_contrib(&self) -> f64 {
        let steps = match self {
            Self::Linear { .. } => 1,
            Self::Quadratic { .. } => 4,
            Self::Cubic { .. } => 6,
        };
        let mut area = 0.0;
        let mut prev = self.start();
        for i in 1..=steps {
            let curr = if i == steps {
                self.end()
            } else {
                self.eval(i as f64 / steps as f64)
            };
            area += prev.x * curr.y - curr.x * prev.y;
            prev = curr;
        }
        0.5 * area
    }

    fn flatten_into(&self, out: &mut Vec<(DVec2, DVec2)>) {
        let steps = match self {
            Self::Linear { .. } => 1,
            Self::Quadratic { .. } => 8,
            Self::Cubic { .. } => 12,
        };
        let mut prev = self.start();
        for i in 1..=steps {
            let curr = if i == steps {
                self.end()
            } else {
                self.eval(i as f64 / steps as f64)
            };
            if (curr - prev).length_squared() > 1e-14 {
                out.push((prev, curr));
                prev = curr;
            }
        }
    }
}

/// Closed outline contour composed of colored [`EdgeSegment`]s.
#[derive(Debug, Clone, Default)]
pub struct Contour {
    pub segments: Vec<EdgeSegment>,
}

/// Decomposed glyph outline ready for edge coloring and MSDF rasterization.
#[derive(Debug, Clone, Default)]
pub struct MsdfOutline {
    pub contours: Vec<Contour>,
    pub bounds_min: DVec2,
    pub bounds_max: DVec2,
}

struct OutlineCollector {
    contours: Vec<Contour>,
    current_segments: Vec<EdgeSegment>,
    start_point: DVec2,
    current_point: DVec2,
    in_contour: bool,
    bounds_min: DVec2,
    bounds_max: DVec2,
    has_points: bool,
}

impl OutlineCollector {
    fn new() -> Self {
        Self {
            contours: Vec::new(),
            current_segments: Vec::new(),
            start_point: DVec2::ZERO,
            current_point: DVec2::ZERO,
            in_contour: false,
            bounds_min: DVec2::splat(f64::INFINITY),
            bounds_max: DVec2::splat(f64::NEG_INFINITY),
            has_points: false,
        }
    }

    #[inline]
    fn expand_bounds(&mut self, p: DVec2) {
        self.bounds_min = self.bounds_min.min(p);
        self.bounds_max = self.bounds_max.max(p);
        self.has_points = true;
    }

    fn finish_contour(&mut self) {
        if !self.in_contour {
            return;
        }
        if (self.start_point - self.current_point).length_squared() > 1e-10 {
            self.current_segments.push(EdgeSegment::Linear {
                p0: self.current_point,
                p1: self.start_point,
                color: EdgeColor::White,
            });
        }
        if !self.current_segments.is_empty() {
            self.contours.push(Contour {
                segments: std::mem::take(&mut self.current_segments),
            });
        } else {
            self.current_segments.clear();
        }
        self.in_contour = false;
    }

    fn build(mut self) -> MsdfOutline {
        self.finish_contour();
        if !self.has_points {
            self.bounds_min = DVec2::ZERO;
            self.bounds_max = DVec2::ZERO;
        }
        MsdfOutline {
            contours: self.contours,
            bounds_min: self.bounds_min,
            bounds_max: self.bounds_max,
        }
    }
}

impl OutlineBuilder for OutlineCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.finish_contour();
        let p = DVec2::new(x as f64, y as f64);
        self.start_point = p;
        self.current_point = p;
        self.in_contour = true;
        self.expand_bounds(p);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = DVec2::new(x as f64, y as f64);
        if (p - self.current_point).length_squared() <= 1e-10 {
            return;
        }
        self.expand_bounds(p);
        self.current_segments.push(EdgeSegment::Linear {
            p0: self.current_point,
            p1: p,
            color: EdgeColor::White,
        });
        self.current_point = p;
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.current_point;
        let p1 = DVec2::new(x1 as f64, y1 as f64);
        let p2 = DVec2::new(x as f64, y as f64);
        if (p1 - p0).length_squared() <= 1e-10 && (p2 - p0).length_squared() <= 1e-10 {
            return;
        }
        self.expand_bounds(p1);
        self.expand_bounds(p2);
        self.current_segments.push(EdgeSegment::Quadratic {
            p0,
            p1,
            p2,
            color: EdgeColor::White,
        });
        self.current_point = p2;
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.current_point;
        let p1 = DVec2::new(x1 as f64, y1 as f64);
        let p2 = DVec2::new(x2 as f64, y2 as f64);
        let p3 = DVec2::new(x as f64, y as f64);
        if (p1 - p0).length_squared() <= 1e-10
            && (p2 - p0).length_squared() <= 1e-10
            && (p3 - p0).length_squared() <= 1e-10
        {
            return;
        }
        self.expand_bounds(p1);
        self.expand_bounds(p2);
        self.expand_bounds(p3);
        self.current_segments.push(EdgeSegment::Cubic {
            p0,
            p1,
            p2,
            p3,
            color: EdgeColor::White,
        });
        self.current_point = p3;
    }

    fn close(&mut self) {
        self.finish_contour();
    }
}

impl MsdfOutline {
    /// Decompose a font glyph outline using `ttf_parser::OutlineBuilder`.
    pub fn from_glyph(face: &ttf_parser::Face<'_>, glyph_id: u16) -> Option<Self> {
        let mut collector = OutlineCollector::new();
        let _bbox = face.outline_glyph(GlyphId(glyph_id), &mut collector)?;
        let outline = collector.build();
        if outline.contours.is_empty() {
            return None;
        }
        Some(outline)
    }

    /// Assign R, G, and B edge channel colors based on sharp corner angles.
    pub fn color_edges(&mut self, angle_threshold_rad: f64) {
        let sin_thresh = angle_threshold_rad.clamp(0.01, PI * 0.99).sin();
        for contour in &mut self.contours {
            color_contour(&mut contour.segments, sin_thresh);
        }
    }

    /// Compute total signed area over all contours (`> 0` => CCW outer, `< 0` => CW outer).
    fn total_signed_area(&self) -> f64 {
        self.contours
            .iter()
            .flat_map(|c| c.segments.iter())
            .map(EdgeSegment::signed_area_contrib)
            .sum()
    }
}

fn is_corner(prev_dir: DVec2, next_dir: DVec2, sin_thresh: f64) -> bool {
    let a = prev_dir.normalize_or_zero();
    let b = next_dir.normalize_or_zero();
    if a == DVec2::ZERO || b == DVec2::ZERO {
        return false;
    }
    let dot = a.dot(b);
    let cross = (a.x * b.y - a.y * b.x).abs();
    dot <= 0.0 || cross > sin_thresh
}

fn color_contour(segments: &mut Vec<EdgeSegment>, sin_thresh: f64) {
    let n = segments.len();
    if n == 0 {
        return;
    }

    let mut corners = Vec::new();
    for i in 0..n {
        let prev = &segments[(i + n - 1) % n];
        let curr = &segments[i];
        if is_corner(prev.direction(1.0), curr.direction(0.0), sin_thresh) {
            corners.push(i);
        }
    }

    if corners.is_empty() {
        for seg in segments.iter_mut() {
            seg.set_color(EdgeColor::White);
        }
        return;
    }

    if corners.len() == 1 {
        let c = corners[0];
        segments.rotate_left(c);
        if segments.len() == 1 {
            let s0 = segments.remove(0);
            let (left, rest) = s0.split(1.0 / 3.0);
            let (mid, right) = rest.split(0.5);
            segments.push(left);
            segments.push(mid);
            segments.push(right);
        } else if segments.len() == 2 {
            let s1 = segments.pop().expect("len == 2");
            let (mid, right) = s1.split(0.5);
            segments.push(mid);
            segments.push(right);
        }
        let len = segments.len();
        segments[0].set_color(EdgeColor::Cyan);
        for seg in &mut segments[1..len - 1] {
            seg.set_color(EdgeColor::White);
        }
        segments[len - 1].set_color(EdgeColor::Yellow);
        return;
    }

    // Rotate so the first corner starts at index 0.
    segments.rotate_left(corners[0]);
    let base = corners[0];
    for c in &mut corners {
        *c = (*c + n - base) % n;
    }

    let palette = [EdgeColor::Magenta, EdgeColor::Yellow, EdgeColor::Cyan];
    let chain_count = corners.len();
    let mut chain_colors = Vec::with_capacity(chain_count);
    for idx in 0..chain_count {
        let mut color = palette[idx % palette.len()];
        if idx == chain_count - 1 {
            let first = chain_colors[0];
            let prev = chain_colors[idx - 1];
            if color == first || color == prev {
                color = palette
                    .iter()
                    .copied()
                    .find(|&cand| cand != first && cand != prev)
                    .unwrap_or(EdgeColor::Cyan);
            }
        }
        chain_colors.push(color);
    }

    for (chain_idx, &start_idx) in corners.iter().enumerate() {
        let end_idx = if chain_idx + 1 < chain_count {
            corners[chain_idx + 1]
        } else {
            n
        };
        let color = chain_colors[chain_idx];
        for seg in &mut segments[start_idx..end_idx] {
            seg.set_color(color);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SegmentDistance {
    abs_dist: f64,
    signed_dist: f64,
    orthogonality: f64,
    t: f64,
}

impl SegmentDistance {
    fn empty() -> Self {
        Self {
            abs_dist: f64::INFINITY,
            signed_dist: -f64::INFINITY,
            orthogonality: 0.0,
            t: 0.5,
        }
    }

    #[inline]
    fn is_closer_than(&self, other: &Self) -> bool {
        self.abs_dist < other.abs_dist - 1e-6
            || ((self.abs_dist - other.abs_dist).abs() <= 1e-6
                && self.orthogonality > other.orthogonality)
    }
}

fn solve_quadratic_roots(a: f64, b: f64, c: f64, out: &mut [f64; 3]) -> usize {
    if a.abs() < 1e-12 {
        if b.abs() < 1e-12 {
            return 0;
        }
        out[0] = -c / b;
        return 1;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        0
    } else if disc == 0.0 {
        out[0] = -b / (2.0 * a);
        1
    } else {
        let s = disc.sqrt();
        out[0] = (-b - s) / (2.0 * a);
        out[1] = (-b + s) / (2.0 * a);
        2
    }
}

/// Solve `a*t^3 + b*t^2 + c*t + d = 0` for real roots.
fn solve_cubic_roots(a: f64, b: f64, c: f64, d: f64, out: &mut [f64; 3]) -> usize {
    if a.abs() < 1e-12 {
        return solve_quadratic_roots(b, c, d, out);
    }
    let bn = b / a;
    let cn = c / a;
    let dn = d / a;

    let bn3 = bn / 3.0;
    let p = cn - bn * bn3;
    let q = (2.0 * bn * bn * bn - 9.0 * bn * cn + 27.0 * dn) / 27.0;
    let q2 = q * 0.5;
    let p3 = p / 3.0;
    let disc = q2 * q2 + p3 * p3 * p3;

    if disc > 1e-14 {
        let s = disc.sqrt();
        let u = (-q2 + s).cbrt();
        let v = (-q2 - s).cbrt();
        out[0] = u + v - bn3;
        1
    } else if disc.abs() <= 1e-14 {
        if q2.abs() < 1e-14 {
            out[0] = -bn3;
            1
        } else {
            let u = (-q2).cbrt();
            out[0] = 2.0 * u - bn3;
            out[1] = -u - bn3;
            2
        }
    } else {
        let r = (-p3).sqrt();
        let phi = (-q2 / (r * r * r)).clamp(-1.0, 1.0).acos();
        let two_r = 2.0 * r;
        out[0] = two_r * (phi / 3.0).cos() - bn3;
        out[1] = two_r * ((phi + 2.0 * PI) / 3.0).cos() - bn3;
        out[2] = two_r * ((phi + 4.0 * PI) / 3.0).cos() - bn3;
        3
    }
}

fn closest_t_on_segment(seg: &EdgeSegment, p: DVec2) -> f64 {
    match *seg {
        EdgeSegment::Linear { p0, p1, .. } => {
            let ab = p1 - p0;
            let len2 = ab.length_squared();
            if len2 <= 1e-18 {
                0.0
            } else {
                ((p - p0).dot(ab) / len2).clamp(0.0, 1.0)
            }
        }
        EdgeSegment::Quadratic { p0, p1, p2, .. } => {
            let a = p0 - p;
            let b = p1 - p0;
            let c = p2 - p1 * 2.0 + p0;
            let c3 = c.length_squared();
            let c2 = 3.0 * b.dot(c);
            let c1 = 2.0 * b.length_squared() + a.dot(c);
            let c0 = a.dot(b);

            let mut roots = [0.0; 3];
            let count = solve_cubic_roots(c3, c2, c1, c0, &mut roots);

            let mut best_t = 0.0;
            let mut best_d2 = (p0 - p).length_squared();
            let d2_end = (p2 - p).length_squared();
            if d2_end < best_d2 {
                best_d2 = d2_end;
                best_t = 1.0;
            }
            for &r in &roots[..count] {
                if r > 0.0 && r < 1.0 {
                    let pt = seg.eval(r);
                    let d2 = (pt - p).length_squared();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_t = r;
                    }
                }
            }
            best_t
        }
        EdgeSegment::Cubic { p0, p1, p2, p3, .. } => {
            const SAMPLES: usize = 12;
            let mut best_t = 0.0;
            let mut best_d2 = f64::INFINITY;
            for i in 0..=SAMPLES {
                let t = i as f64 / SAMPLES as f64;
                let d2 = (seg.eval(t) - p).length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_t = t;
                }
            }

            // Refine with damped Newton-Raphson on d/dt (0.5 * |B(t) - p|^2) = 0.
            let mut t = best_t;
            for _ in 0..5 {
                let u = 1.0 - t;
                let pt = seg.eval(t);
                let d1 = ((p1 - p0) * (u * u) + (p2 - p1) * (2.0 * u * t) + (p3 - p2) * (t * t))
                    * 3.0;
                let d2_vec = ((p2 - p1 * 2.0 + p0) * u + (p3 - p2 * 2.0 + p1) * t) * 6.0;
                let diff = pt - p;
                let f = diff.dot(d1);
                let df = d1.dot(d1) + diff.dot(d2_vec);
                if df.abs() < 1e-14 {
                    break;
                }
                let next_t = (t - f / df).clamp(0.0, 1.0);
                if (next_t - t).abs() < 1e-9 {
                    t = next_t;
                    break;
                }
                t = next_t;
            }
            let refined_d2 = (seg.eval(t) - p).length_squared();
            if refined_d2 < best_d2 {
                t
            } else {
                best_t
            }
        }
    }
}

fn eval_segment_distance(seg: &EdgeSegment, p: DVec2, global_orient: f64) -> SegmentDistance {
    let t = closest_t_on_segment(seg, p);
    let pt = seg.eval(t);
    let diff = pt - p;
    let abs_dist = diff.length();
    let dir = seg.direction(t).normalize_or_zero();

    let (signed_dist, orthogonality) = if abs_dist < 1e-12 || dir == DVec2::ZERO {
        (0.0, 1.0)
    } else {
        let diff_n = diff / abs_dist;
        let cross = diff_n.x * dir.y - diff_n.y * dir.x;
        let sign = if cross * global_orient >= 0.0 { 1.0 } else { -1.0 };
        (abs_dist * sign, cross.abs())
    };

    SegmentDistance {
        abs_dist,
        signed_dist,
        orthogonality,
        t,
    }
}

fn to_pseudo_distance(seg: &EdgeSegment, dist: SegmentDistance, p: DVec2, global_orient: f64) -> f64 {
    if dist.t <= 1e-6 {
        let dir0 = seg.direction(0.0).normalize_or_zero();
        if dir0 != DVec2::ZERO {
            let aq = p - seg.start();
            if aq.dot(dir0) < 0.0 {
                let perp = -global_orient * (aq.x * dir0.y - aq.y * dir0.x);
                if perp.abs() < dist.abs_dist {
                    return perp;
                }
            }
        }
    } else if dist.t >= 1.0 - 1e-6 {
        let dir1 = seg.direction(1.0).normalize_or_zero();
        if dir1 != DVec2::ZERO {
            let bq = p - seg.end();
            if bq.dot(dir1) > 0.0 {
                let perp = -global_orient * (bq.x * dir1.y - bq.y * dir1.x);
                if perp.abs() < dist.abs_dist {
                    return perp;
                }
            }
        }
    }
    dist.signed_dist
}

/// Non-zero winding rule check using a horizontal `+X` ray from `p`.
fn is_point_inside(flat_edges: &[(DVec2, DVec2)], p: DVec2) -> bool {
    let mut winding: i32 = 0;
    for &(a, b) in flat_edges {
        if a.y <= p.y {
            if b.y > p.y {
                let cross = (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y);
                if cross > 0.0 {
                    winding += 1;
                }
            }
        } else if b.y <= p.y {
            let cross = (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y);
            if cross < 0.0 {
                winding -= 1;
            }
        }
    }
    winding != 0
}

#[inline]
fn encode_distance_u8(dist_px: f64, px_range: f64) -> u8 {
    let norm = (dist_px / px_range + 0.5).clamp(0.0, 1.0);
    (norm * 255.0).round() as u8
}

/// Generated pure-Rust RGBA8 MSDF glyph bitmap and placement metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct MsdfGlyphBitmap {
    /// Width in atlas pixels (including margin/padding).
    pub width: u32,
    /// Height in atlas pixels (including margin/padding).
    pub height: u32,
    /// RGBA8 pixels in row-major top-to-bottom order (`R,G,B = MSDF`, `A = true SDF`).
    pub rgba8: Vec<u8>,
    /// Bearing from pen origin `(0, 0)` to quad top-left in pixels at `glyph_size_px` (`[bx, by_up]`).
    pub bearing_px: [f32; 2],
    /// Horizontal advance in pixels at `glyph_size_px`.
    pub advance_px: f32,
    /// Rasterized reference em-size in pixels.
    pub glyph_size_px: f32,
    /// Distance field pixel range used when encoding this bitmap.
    pub px_range: f32,
    /// True if the glyph has no outline geometry (e.g. whitespace).
    pub is_empty: bool,
}

/// Generate a pure-Rust RGBA8 Multi-Channel Signed Distance Field for `glyph_id` in `font`.
///
/// The resulting bitmap encodes R, G, B multi-channel pseudo-distances (`> 128` inside,
/// `< 128` outside) and stores the true single-channel signed distance in Alpha.
pub fn generate_glyph_msdf(
    font: &FontFace<'_>,
    glyph_id: u16,
    config: &MsdfConfig,
) -> Result<MsdfGlyphBitmap, TextError> {
    let ttf = font.ttf_face()?;
    let gid = GlyphId(glyph_id);
    if glyph_id >= ttf.number_of_glyphs() {
        return Err(TextError::InvalidGlyphId(glyph_id));
    }

    let glyph_size_px = config.glyph_size_px.max(4.0);
    let px_range = config.px_range.max(1.0);
    let scale = font.metrics().scale_for_px(glyph_size_px) as f64;
    let advance_px = ttf
        .glyph_hor_advance(gid)
        .map(|a| a as f32 * (scale as f32))
        .unwrap_or(0.0);

    let Some(mut outline) = MsdfOutline::from_glyph(&ttf, glyph_id) else {
        return Ok(MsdfGlyphBitmap {
            width: 0,
            height: 0,
            rgba8: Vec::new(),
            bearing_px: [0.0, 0.0],
            advance_px,
            glyph_size_px,
            px_range,
            is_empty: true,
        });
    };

    outline.color_edges(config.angle_threshold_rad as f64);

    let margin_px = config.total_margin_px() as f64;
    let min_px = outline.bounds_min * scale;
    let max_px = outline.bounds_max * scale;

    let box_x0 = min_px.x - margin_px;
    let box_y1 = max_px.y + margin_px;
    let width = ((max_px.x - min_px.x) + 2.0 * margin_px).ceil().max(1.0) as u32;
    let height = ((max_px.y - min_px.y) + 2.0 * margin_px).ceil().max(1.0) as u32;

    let global_orient = if outline.total_signed_area() >= 0.0 {
        1.0
    } else {
        -1.0
    };

    let all_segments: Vec<EdgeSegment> = outline
        .contours
        .iter()
        .flat_map(|c| c.segments.iter().copied())
        .collect();

    let mut flat_edges = Vec::with_capacity(all_segments.len() * 6);
    for seg in &all_segments {
        seg.flatten_into(&mut flat_edges);
    }

    let mut rgba8 = vec![0u8; (width * height * 4) as usize];
    let inv_scale = 1.0 / scale;
    let px_range_f64 = px_range as f64;

    for iy in 0..height {
        let py_px = box_y1 - (iy as f64 + 0.5);
        let fy = py_px * inv_scale;
        for ix in 0..width {
            let px_px = box_x0 + (ix as f64 + 0.5);
            let fx = px_px * inv_scale;
            let p = DVec2::new(fx, fy);

            let mut best_r = SegmentDistance::empty();
            let mut seg_r: Option<&EdgeSegment> = None;
            let mut best_g = SegmentDistance::empty();
            let mut seg_g: Option<&EdgeSegment> = None;
            let mut best_b = SegmentDistance::empty();
            let mut seg_b: Option<&EdgeSegment> = None;
            let mut best_all = f64::INFINITY;

            for seg in &all_segments {
                let d = eval_segment_distance(seg, p, global_orient);
                if d.abs_dist < best_all {
                    best_all = d.abs_dist;
                }
                let color = seg.color();
                if color.has_red() && d.is_closer_than(&best_r) {
                    best_r = d;
                    seg_r = Some(seg);
                }
                if color.has_green() && d.is_closer_than(&best_g) {
                    best_g = d;
                    seg_g = Some(seg);
                }
                if color.has_blue() && d.is_closer_than(&best_b) {
                    best_b = d;
                    seg_b = Some(seg);
                }
            }

            let pd_r = seg_r
                .map(|s| to_pseudo_distance(s, best_r, p, global_orient) * scale)
                .unwrap_or(-px_range_f64);
            let pd_g = seg_g
                .map(|s| to_pseudo_distance(s, best_g, p, global_orient) * scale)
                .unwrap_or(-px_range_f64);
            let pd_b = seg_b
                .map(|s| to_pseudo_distance(s, best_b, p, global_orient) * scale)
                .unwrap_or(-px_range_f64);

            let inside = is_point_inside(&flat_edges, p);
            let true_sd = if inside { best_all * scale } else { -best_all * scale };

            let idx = ((iy * width + ix) * 4) as usize;
            rgba8[idx] = encode_distance_u8(pd_r, px_range_f64);
            rgba8[idx + 1] = encode_distance_u8(pd_g, px_range_f64);
            rgba8[idx + 2] = encode_distance_u8(pd_b, px_range_f64);
            rgba8[idx + 3] = encode_distance_u8(true_sd, px_range_f64);
        }
    }

    Ok(MsdfGlyphBitmap {
        width,
        height,
        rgba8,
        bearing_px: [box_x0 as f32, box_y1 as f32],
        advance_px,
        glyph_size_px,
        px_range,
        is_empty: false,
    })
}
