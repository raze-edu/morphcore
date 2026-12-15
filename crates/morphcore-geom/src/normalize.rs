//! Arc-length parameterization of arbitrary cubic Bézier paths and analytical SDF shapes
//! into canonical `N`-point rings, plus twist-free optimal rotational alignment.

use core::f32::consts::{PI, TAU};
use morphcore_core::ShapeKind;

use crate::bvh::Aabb2;
use crate::svg::{CubicBezier, Subpath, SvgPath};

/// Default canonical ring vertex count matching `FrameUniforms::counts[1]`.
pub const DEFAULT_RING_N: usize = 64;

/// High-resolution canonical ring vertex count.
pub const HIGH_RES_RING_N: usize = 128;

/// Subdivisions per cubic Bézier when building cumulative arc-length tables.
const ARC_SUBDIVS_PER_CUBIC: usize = 24;

/// Result of optimal cyclic + winding alignment between two equal-length rings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignmentResult {
    /// Cyclic index shift minimizing squared point-to-point distance.
    pub shift: usize,
    /// Whether the aligned ring's vertex order was reversed to match winding.
    pub reversed: bool,
    /// Minimum total squared Euclidean distance $\sum_{i=0}^{N-1} \|P_i - Q'_i\|^2$.
    pub squared_distance: f32,
}

/// Fixed-size canonical normalized point ring in local `[-1.0, 1.0]` coordinates.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedRing<const N: usize> {
    pub points: [[f32; 2]; N],
    pub closed: bool,
}

impl<const N: usize> Default for NormalizedRing<N> {
    fn default() -> Self {
        Self {
            points: [[0.0, 0.0]; N],
            closed: true,
        }
    }
}

impl<const N: usize> NormalizedRing<N> {
    /// Creates a ring from precomputed vertices.
    #[inline]
    pub const fn new(points: [[f32; 2]; N], closed: bool) -> Self {
        Self { points, closed }
    }

    /// Borrows vertices as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[[f32; 2]] {
        &self.points
    }

    /// Converts to a dynamic [`PointRing`].
    pub fn to_point_ring(&self) -> PointRing {
        PointRing {
            points: self.points.to_vec(),
            closed: self.closed,
        }
    }

    /// Normalizes a slice of cubic Bézier segments into an `N`-point ring by uniform arc length.
    ///
    /// When `normalize_bounds` is `true`, translates the bounding-box center to `[0.0, 0.0]`
    /// and uniformly scales so the shape fits inside `[-1.0, 1.0]^2` preserving aspect ratio.
    pub fn from_cubics(cubics: &[CubicBezier], closed: bool, normalize_bounds: bool) -> Self {
        let mut points = [[0.0f32, 0.0f32]; N];
        sample_cubics_arc_length(cubics, closed, normalize_bounds, &mut points);
        Self { points, closed }
    }

    /// Normalizes an SVG [`Subpath`] into local `[-1.0, 1.0]` coordinates.
    pub fn from_svg_subpath(subpath: &Subpath) -> Self {
        if subpath.segments.is_empty() {
            return Self {
                points: [[0.0, 0.0]; N],
                closed: subpath.closed,
            };
        }
        Self::from_cubics(&subpath.segments, subpath.closed, true)
    }

    /// Normalizes the first non-empty subpath of an [`SvgPath`] (or empty if none).
    pub fn from_svg_path(path: &SvgPath) -> Self {
        for sp in &path.subpaths {
            if !sp.segments.is_empty() {
                return Self::from_svg_subpath(sp);
            }
        }
        Self::default()
    }

    /// Samples an analytical [`ShapeKind`] primitive into a uniform arc-length `N`-point ring
    /// in local normalized `[-1.0, 1.0]` coordinates.
    pub fn from_shape(
        shape: ShapeKind,
        half_size: [f32; 2],
        param0: f32,
        param1: f32,
    ) -> Self {
        let mut points = [[0.0f32, 0.0f32]; N];
        sample_analytical_shape(shape, half_size, param0, param1, &mut points);
        Self {
            points,
            closed: true,
        }
    }

    /// Signed shoelace area of the ring (`> 0` is CCW in +Y-up coordinates).
    #[inline]
    pub fn signed_area(&self) -> f32 {
        ring_signed_area(&self.points)
    }

    /// Returns `true` if `signed_area() > 0.0`.
    #[inline]
    pub fn is_ccw(&self) -> bool {
        self.signed_area() > 0.0
    }

    /// Reverses vertex order in-place.
    #[inline]
    pub fn reverse(&mut self) {
        self.points.reverse();
    }

    /// Returns a copy with reversed vertex order.
    #[inline]
    pub fn reversed(&self) -> Self {
        let mut copy = *self;
        copy.reverse();
        copy
    }

    /// Rotates vertex indices cyclically by `shift`.
    pub fn rotated(&self, shift: usize) -> Self {
        if N == 0 {
            return *self;
        }
        let s = shift % N;
        let mut out = [[0.0f32, 0.0f32]; N];
        for i in 0..N {
            out[i] = self.points[(i + s) % N];
        }
        Self {
            points: out,
            closed: self.closed,
        }
    }

    /// Returns a version of `self` cyclically shifted and optionally reversed to minimize
    /// $\sum_{i=0}^{N-1} \|P'_i - Q_i\|^2$ against `reference`.
    pub fn aligned_to(&self, reference: &Self) -> (Self, AlignmentResult) {
        let align = optimal_ring_alignment(&self.points, &reference.points, self.closed && reference.closed);
        let mut out = [[0.0f32, 0.0f32]; N];
        apply_alignment(&self.points, align, &mut out);
        (
            Self {
                points: out,
                closed: self.closed,
            },
            align,
        )
    }

    /// Aligns `self` in-place to minimize squared distance against `reference`.
    pub fn align_in_place(&mut self, reference: &Self) -> AlignmentResult {
        let (aligned, res) = self.aligned_to(reference);
        self.points = aligned.points;
        res
    }
}

/// Dynamic-length normalized point ring (`DEFAULT_RING_N = 64` or `128`).
#[derive(Debug, Clone, PartialEq)]
pub struct PointRing {
    pub points: Vec<[f32; 2]>,
    pub closed: bool,
}

impl Default for PointRing {
    fn default() -> Self {
        Self {
            points: vec![[0.0, 0.0]; DEFAULT_RING_N],
            closed: true,
        }
    }
}

impl PointRing {
    /// Creates a ring from existing vertices.
    pub fn new(points: Vec<[f32; 2]>, closed: bool) -> Self {
        Self { points, closed }
    }

    /// Normalizes a slice of cubic Béziers into `count` uniform arc-length points.
    pub fn from_cubics(
        cubics: &[CubicBezier],
        count: usize,
        closed: bool,
        normalize_bounds: bool,
    ) -> Self {
        let n = count.max(1);
        let mut points = vec![[0.0f32, 0.0f32]; n];
        sample_cubics_arc_length(cubics, closed, normalize_bounds, &mut points);
        Self { points, closed }
    }

    /// Normalizes an SVG [`Subpath`] into `count` points in local `[-1.0, 1.0]` space.
    pub fn from_svg_subpath(subpath: &Subpath, count: usize) -> Self {
        let n = count.max(1);
        if subpath.segments.is_empty() {
            return Self {
                points: vec![[0.0, 0.0]; n],
                closed: subpath.closed,
            };
        }
        Self::from_cubics(&subpath.segments, n, subpath.closed, true)
    }

    /// Normalizes the first non-empty subpath of an [`SvgPath`] into `count` points.
    pub fn from_svg_path(path: &SvgPath, count: usize) -> Self {
        for sp in &path.subpaths {
            if !sp.segments.is_empty() {
                return Self::from_svg_subpath(sp, count);
            }
        }
        Self {
            points: vec![[0.0, 0.0]; count.max(1)],
            closed: true,
        }
    }

    /// Samples an analytical [`ShapeKind`] primitive into `count` uniform arc-length points
    /// in local normalized `[-1.0, 1.0]` coordinates.
    pub fn from_shape(
        shape: ShapeKind,
        count: usize,
        half_size: [f32; 2],
        param0: f32,
        param1: f32,
    ) -> Self {
        let n = count.max(1);
        let mut points = vec![[0.0f32, 0.0f32]; n];
        sample_analytical_shape(shape, half_size, param0, param1, &mut points);
        Self {
            points,
            closed: true,
        }
    }

    /// Number of vertices in the ring.
    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if the ring has zero vertices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Signed shoelace area of the ring.
    #[inline]
    pub fn signed_area(&self) -> f32 {
        ring_signed_area(&self.points)
    }

    /// Returns `true` if `signed_area() > 0.0`.
    #[inline]
    pub fn is_ccw(&self) -> bool {
        self.signed_area() > 0.0
    }

    /// Reverses vertex order in-place.
    #[inline]
    pub fn reverse(&mut self) {
        self.points.reverse();
    }

    /// Resamples this polyline ring to `new_count` uniform arc-length points.
    pub fn resampled(&self, new_count: usize) -> Self {
        let n = new_count.max(1);
        let mut out = vec![[0.0f32, 0.0f32]; n];
        resample_polyline(&self.points, self.closed, &mut out);
        Self {
            points: out,
            closed: self.closed,
        }
    }

    /// Returns an optimally aligned copy of `self` minimizing squared distance to `reference`.
    ///
    /// If `self.len() != reference.len()`, `self` is first resampled to `reference.len()`.
    pub fn aligned_to(&self, reference: &Self) -> (Self, AlignmentResult) {
        let n = reference.points.len();
        if n == 0 || self.points.is_empty() {
            return (
                self.clone(),
                AlignmentResult {
                    shift: 0,
                    reversed: false,
                    squared_distance: 0.0,
                },
            );
        }
        let resampled;
        let src = if self.points.len() == n {
            &self.points
        } else {
            resampled = self.resampled(n);
            &resampled.points
        };
        let align = optimal_ring_alignment(src, &reference.points, self.closed && reference.closed);
        let mut out = vec![[0.0f32, 0.0f32]; n];
        apply_alignment(src, align, &mut out);
        (
            Self {
                points: out,
                closed: self.closed,
            },
            align,
        )
    }

    /// Aligns `self` in-place to minimize squared distance against `reference`.
    pub fn align_in_place(&mut self, reference: &Self) -> AlignmentResult {
        let (aligned, res) = self.aligned_to(reference);
        self.points = aligned.points;
        res
    }
}

/// Computes the signed shoelace area of a polygon ring.
#[inline]
pub fn ring_signed_area(points: &[[f32; 2]]) -> f32 {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let mut area2 = 0.0f32;
    for i in 0..n {
        let p0 = points[i];
        let p1 = points[(i + 1) % n];
        area2 += p0[0] * p1[1] - p1[0] * p0[1];
    }
    0.5 * area2
}

/// Finds the optimal cyclic shift and optional winding reversal of `points` that minimizes
/// $\sum_{i=0}^{N-1} \|P'_i - Q_i\|^2$ against `reference`.
///
/// For closed rings, tests all `N` cyclic shifts in both forward and reversed winding (`2N`
/// candidates) so topological morph twisting is eliminated.
/// For open paths, tests forward (`shift = 0`) vs reversed (`shift = 0`).
pub fn optimal_ring_alignment(
    points: &[[f32; 2]],
    reference: &[[f32; 2]],
    closed: bool,
) -> AlignmentResult {
    let n = points.len().min(reference.len());
    if n == 0 {
        return AlignmentResult {
            shift: 0,
            reversed: false,
            squared_distance: 0.0,
        };
    }

    let max_shifts = if closed { n } else { 1 };
    let mut best_shift = 0usize;
    let mut best_reversed = false;
    let mut best_cost = f32::INFINITY;

    for reversed in [false, true] {
        for shift in 0..max_shifts {
            let mut cost = 0.0f32;
            for (i, ref_pt) in reference.iter().enumerate().take(n) {
                let src_idx = if !reversed {
                    (i + shift) % n
                } else {
                    (n - 1 - ((i + shift) % n)) % n
                };
                let dx = points[src_idx][0] - ref_pt[0];
                let dy = points[src_idx][1] - ref_pt[1];
                cost += dx * dx + dy * dy;
            }
            if cost < best_cost {
                best_cost = cost;
                best_shift = shift;
                best_reversed = reversed;
            }
        }
    }

    AlignmentResult {
        shift: best_shift,
        reversed: best_reversed,
        squared_distance: best_cost,
    }
}

/// Applies an [`AlignmentResult`] to `points`, writing the reordered ring into `out` (zero-alloc).
#[inline]
pub fn apply_alignment(points: &[[f32; 2]], alignment: AlignmentResult, out: &mut [[f32; 2]]) {
    let n = points.len().min(out.len());
    if n == 0 {
        return;
    }
    let shift = alignment.shift % n;
    for (i, slot) in out.iter_mut().enumerate().take(n) {
        let src_idx = if !alignment.reversed {
            (i + shift) % n
        } else {
            (n - 1 - ((i + shift) % n)) % n
        };
        *slot = points[src_idx];
    }
}

#[derive(Debug, Clone, Copy)]
struct ArcSample {
    seg_idx: usize,
    t0: f32,
    t1: f32,
    cum_start: f32,
    cum_end: f32,
}

/// Uniformly samples `cubics` by arc length into `out`.
pub fn sample_cubics_arc_length(
    cubics: &[CubicBezier],
    closed: bool,
    normalize_bounds: bool,
    out: &mut [[f32; 2]],
) {
    let out_len = out.len();
    if out_len == 0 {
        return;
    }
    if cubics.is_empty() {
        out.fill([0.0, 0.0]);
        return;
    }

    let mut table = Vec::with_capacity(cubics.len() * ARC_SUBDIVS_PER_CUBIC);
    let mut total_len = 0.0f32;
    let inv_sub = 1.0 / ARC_SUBDIVS_PER_CUBIC as f32;

    for (seg_idx, seg) in cubics.iter().enumerate() {
        for j in 0..ARC_SUBDIVS_PER_CUBIC {
            let t0 = j as f32 * inv_sub;
            let t1 = (j + 1) as f32 * inv_sub;
            let len = seg.arc_length_interval(t0, t1);
            let next_total = total_len + len;
            table.push(ArcSample {
                seg_idx,
                t0,
                t1,
                cum_start: total_len,
                cum_end: next_total,
            });
            total_len = next_total;
        }
    }

    if total_len <= 1e-8 {
        let pt = if normalize_bounds { [0.0, 0.0] } else { cubics[0].p0 };
        out.fill(pt);
        return;
    }

    let denom = if closed {
        out_len as f32
    } else {
        (out_len.saturating_sub(1)).max(1) as f32
    };

    for (i, slot) in out.iter_mut().enumerate() {
        if !closed && i == 0 {
            *slot = cubics[0].p0;
            continue;
        }
        if !closed && i + 1 == out_len {
            *slot = cubics[cubics.len() - 1].p3;
            continue;
        }
        let target_s = ((i as f32 / denom) * total_len).clamp(0.0, total_len);
        // Binary search in `table` for the interval containing `target_s`.
        let idx = table
            .partition_point(|s| s.cum_end < target_s)
            .min(table.len() - 1);
        let entry = table[idx];
        let seg = &cubics[entry.seg_idx];
        let seg_len = entry.cum_end - entry.cum_start;

        let t = if seg_len <= 1e-10 || target_s <= entry.cum_start {
            entry.t0
        } else if target_s >= entry.cum_end {
            entry.t1
        } else {
            // Bisection on Gauss-Legendre arc length within [t0, t1] for sub-micrometer precision.
            let local_target = target_s - entry.cum_start;
            let mut lo = entry.t0;
            let mut hi = entry.t1;
            let mut mid = lo + (hi - lo) * (local_target / seg_len);
            for _ in 0..10 {
                let s_mid = seg.arc_length_interval(entry.t0, mid);
                if s_mid < local_target {
                    lo = mid;
                } else {
                    hi = mid;
                }
                mid = 0.5 * (lo + hi);
            }
            mid
        };

        *slot = seg.eval(t);
    }

    if normalize_bounds {
        normalize_points_in_place(out);
    }
}

/// Translates and uniformly scales `points` so their tight bounds fit inside `[-1.0, 1.0]^2`
/// centered at `[0.0, 0.0]` while preserving aspect ratio.
pub fn normalize_points_in_place(points: &mut [[f32; 2]]) {
    if points.is_empty() {
        return;
    }
    let mut aabb = Aabb2::EMPTY;
    for &p in points.iter() {
        aabb.expand_point(p);
    }
    let center = aabb.center();
    let size = aabb.size();
    let max_half = 0.5 * size[0].max(size[1]);
    let scale = if max_half > 1e-7 { 1.0 / max_half } else { 1.0 };
    for p in points.iter_mut() {
        p[0] = (p[0] - center[0]) * scale;
        p[1] = (p[1] - center[1]) * scale;
    }
}

/// Resamples an arbitrary polyline (open or closed) to `out.len()` uniform arc-length vertices.
pub fn resample_polyline(src: &[[f32; 2]], closed: bool, out: &mut [[f32; 2]]) {
    let n_out = out.len();
    if n_out == 0 {
        return;
    }
    if src.is_empty() {
        out.fill([0.0, 0.0]);
        return;
    }
    if src.len() == 1 {
        out.fill(src[0]);
        return;
    }

    let edge_count = if closed { src.len() } else { src.len() - 1 };
    let mut cum = Vec::with_capacity(edge_count + 1);
    cum.push(0.0f32);
    let mut total = 0.0f32;

    for i in 0..edge_count {
        let a = src[i];
        let b = src[(i + 1) % src.len()];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        total += (dx * dx + dy * dy).sqrt();
        cum.push(total);
    }

    if total <= 1e-8 {
        out.fill(src[0]);
        return;
    }

    let denom = if closed {
        n_out as f32
    } else {
        (n_out.saturating_sub(1)).max(1) as f32
    };

    for (i, slot) in out.iter_mut().enumerate() {
        let s = ((i as f32 / denom) * total).clamp(0.0, total);
        let edge_idx = cum
            .partition_point(|&c| c < s)
            .saturating_sub(1)
            .min(edge_count - 1);
        let s0 = cum[edge_idx];
        let s1 = cum[edge_idx + 1];
        let t = if s1 - s0 > 1e-9 {
            ((s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = src[edge_idx];
        let b = src[(edge_idx + 1) % src.len()];
        *slot = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    }
}

/// Samples an analytical [`ShapeKind`] into `out` in local normalized `[-1.0, 1.0]` coordinates.
pub fn sample_analytical_shape(
    shape: ShapeKind,
    half_size: [f32; 2],
    param0: f32,
    param1: f32,
    out: &mut [[f32; 2]],
) {
    let n = out.len();
    if n == 0 {
        return;
    }

    let raw_hx = half_size[0].abs().max(1e-4);
    let raw_hy = half_size[1].abs().max(1e-4);
    let inv_max = 1.0 / raw_hx.max(raw_hy);
    let hx = raw_hx * inv_max;
    let hy = raw_hy * inv_max;

    match shape {
        ShapeKind::Circle => {
            let r = if param0 > 0.0 {
                (param0 * inv_max).min(1.0)
            } else {
                hx.min(hy)
            };
            for (i, slot) in out.iter_mut().enumerate() {
                // Start at top (-Y) and go clockwise in screen coords (or standard angle).
                let theta = -PI * 0.5 + (i as f32 / n as f32) * TAU;
                *slot = [r * theta.cos(), r * theta.sin()];
            }
        }
        ShapeKind::RoundedRect | ShapeKind::VectorPath => {
            let r = (param0 * inv_max).clamp(0.0, hx.min(hy));
            let cubics = build_rounded_rect_cubics(hx, hy, r);
            sample_cubics_arc_length(&cubics, true, false, out);
        }
        ShapeKind::Squircle => {
            let exp = (if param0 < 1.5 { 4.0 } else { param0 }).clamp(2.0, 16.0);
            let p_exp = 2.0 / exp;
            const DENSE_N: usize = 512;
            let mut dense = [[0.0f32, 0.0f32]; DENSE_N];
            for (i, slot) in dense.iter_mut().enumerate() {
                let theta = -PI * 0.5 + (i as f32 / DENSE_N as f32) * TAU;
                let (s, c) = theta.sin_cos();
                *slot = [
                    hx * c.signum() * c.abs().powf(p_exp),
                    hy * s.signum() * s.abs().powf(p_exp),
                ];
            }
            resample_polyline(&dense, true, out);
        }
        ShapeKind::RegularPolygon => {
            let sides = (if param0 < 3.0 { 6.0 } else { param0 })
                .round()
                .clamp(3.0, 32.0) as usize;
            let r = hx.min(hy);
            let mut verts = Vec::with_capacity(sides);
            for k in 0..sides {
                let theta = (k as f32 + 0.5) * TAU / sides as f32;
                verts.push([r * theta.sin(), -r * theta.cos()]);
            }
            resample_polyline(&verts, true, out);
        }
        ShapeKind::Star => {
            let points_n = (if param0 < 3.0 { 5.0 } else { param0 })
                .round()
                .clamp(3.0, 32.0) as usize;
            let rf = (if param1 <= 0.0 || param1 >= 1.0 {
                0.45
            } else {
                param1
            })
            .clamp(0.1, 0.95);
            let r = hx.min(hy);
            let total_verts = points_n * 2;
            let mut verts = Vec::with_capacity(total_verts);
            let step = PI / points_n as f32;
            for k in 0..total_verts {
                let rad = if k % 2 == 0 { r } else { r * rf };
                let theta = k as f32 * step;
                verts.push([rad * theta.sin(), -rad * theta.cos()]);
            }
            resample_polyline(&verts, true, out);
        }
        ShapeKind::Capsule => {
            let r = hx.min(hy);
            let cubics = build_rounded_rect_cubics(hx, hy, r);
            sample_cubics_arc_length(&cubics, true, false, out);
        }
    }
}

/// Builds exact cubic Bézier loop for a rounded rectangle (including capsule when `r == min(hx, hy)`).
fn build_rounded_rect_cubics(hx: f32, hy: f32, r: f32) -> Vec<CubicBezier> {
    if r <= 1e-5 {
        let tl = [-hx, -hy];
        let tr = [hx, -hy];
        let br = [hx, hy];
        let bl = [-hx, hy];
        return vec![
            CubicBezier::from_line(tl, tr),
            CubicBezier::from_line(tr, br),
            CubicBezier::from_line(br, bl),
            CubicBezier::from_line(bl, tl),
        ];
    }

    // Quarter-circle cubic Bézier constant: 4/3 * (sqrt(2) - 1)
    const KAPPA: f32 = 0.5522848;
    let k = r * KAPPA;
    let ix = (hx - r).max(0.0);
    let iy = (hy - r).max(0.0);

    let mut cubics = Vec::with_capacity(8);

    // Top edge: (-ix, -hy) -> (ix, -hy)
    if ix > 1e-5 {
        cubics.push(CubicBezier::from_line([-ix, -hy], [ix, -hy]));
    }
    // Top-right corner
    cubics.push(CubicBezier::new(
        [ix, -hy],
        [ix + k, -hy],
        [hx, -iy - k],
        [hx, -iy],
    ));
    // Right edge
    if iy > 1e-5 {
        cubics.push(CubicBezier::from_line([hx, -iy], [hx, iy]));
    }
    // Bottom-right corner
    cubics.push(CubicBezier::new(
        [hx, iy],
        [hx, iy + k],
        [ix + k, hy],
        [ix, hy],
    ));
    // Bottom edge
    if ix > 1e-5 {
        cubics.push(CubicBezier::from_line([ix, hy], [-ix, hy]));
    }
    // Bottom-left corner
    cubics.push(CubicBezier::new(
        [-ix, hy],
        [-ix - k, hy],
        [-hx, iy + k],
        [-hx, iy],
    ));
    // Left edge
    if iy > 1e-5 {
        cubics.push(CubicBezier::from_line([-hx, iy], [-hx, -iy]));
    }
    // Top-left corner
    cubics.push(CubicBezier::new(
        [-hx, -iy],
        [-hx, -iy - k],
        [-ix - k, -hy],
        [-ix, -hy],
    ));

    cubics
}
