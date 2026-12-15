//! Exact narrow-phase hit-testing (analytical SDFs, vector winding-number, 64x64 alpha bitmask)
//! and tight non-transparent region aggregation for OS click-through syncing.

use core::f32::consts::PI;
use bytemuck::{Pod, Zeroable};
use morphcore_core::{CsgOp, ShapeKind};

use crate::bvh::{Aabb2, BvhEntry, DynamicBvh};

/// Default minimum alpha considered non-transparent for hit-testing and click-through.
pub const DEFAULT_ALPHA_EPS: f32 = 1.0 / 255.0;

/// Compact $64 \times 64$ 1-bit alpha bitmask (128 `u32` words = 512 bytes).
///
/// Row-major bit layout: `bit_idx = y * 64 + x`, `word = bit_idx >> 5`, `bit = bit_idx & 31`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct AlphaBitmask64 {
    pub words: [u32; 128],
}

const _: () = assert!(core::mem::size_of::<AlphaBitmask64>() == 512);

impl Default for AlphaBitmask64 {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl AlphaBitmask64 {
    /// Grid resolution per axis (`64 x 64`).
    pub const GRID_SIZE: u32 = 64;

    /// Empty all-transparent bitmask.
    pub const ZERO: Self = Self { words: [0u32; 128] };

    /// All-opaque bitmask.
    pub const FULL: Self = Self {
        words: [u32::MAX; 128],
    };

    /// Constructs a bitmask from 128 `u32` words (512 bytes).
    #[inline]
    pub const fn from_words(words: [u32; 128]) -> Self {
        Self { words }
    }

    /// Constructs a bitmask from a 512-byte little-endian slice (e.g. GPU staging readback).
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 512 {
            return None;
        }
        let mut words = [0u32; 128];
        for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
            words[i] = u32::from_le_bytes(*chunk);
        }
        Some(Self { words })
    }

    /// Views the 512-byte bitmask as raw bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(&self.words)
    }

    /// Builds a $64 \times 64$ alpha bitmask from an `RGBA8` pixel buffer.
    ///
    /// A grid cell `(gx, gy)` is marked opaque if any pixel mapped to it has `alpha > alpha_threshold`.
    pub fn from_rgba8(rgba: &[u8], width: u32, height: u32, alpha_threshold: u8) -> Self {
        let mut mask = Self::ZERO;
        if width == 0 || height == 0 || rgba.len() < (width as usize) * (height as usize) * 4 {
            return mask;
        }
        for y in 0..height {
            let gy = ((y as u64 * 64) / height as u64).min(63) as u32;
            let row_off = (y as usize) * (width as usize) * 4;
            for x in 0..width {
                let a = rgba[row_off + (x as usize) * 4 + 3];
                if a > alpha_threshold {
                    let gx = ((x as u64 * 64) / width as u64).min(63) as u32;
                    mask.set_bit(gx, gy, true);
                }
            }
        }
        mask
    }

    /// Sets or clears bit `(x, y)` in `[0..64, 0..64]`. Out-of-range coordinates are ignored.
    #[inline]
    pub fn set_bit(&mut self, x: u32, y: u32, opaque: bool) {
        if x >= 64 || y >= 64 {
            return;
        }
        let bit_idx = (y * 64 + x) as usize;
        let word_idx = bit_idx >> 5;
        let bit = 1u32 << (bit_idx & 31);
        if opaque {
            self.words[word_idx] |= bit;
        } else {
            self.words[word_idx] &= !bit;
        }
    }

    /// Reads bit `(x, y)` in `[0..64, 0..64]` in $O(1)$ time.
    #[inline]
    pub fn get_bit(&self, x: u32, y: u32) -> bool {
        if x >= 64 || y >= 64 {
            return false;
        }
        let bit_idx = (y * 64 + x) as usize;
        let word_idx = bit_idx >> 5;
        let bit = bit_idx & 31;
        ((self.words[word_idx] >> bit) & 1) != 0
    }

    /// $O(1)$ normalized UV lookup `u, v in [0.0, 1.0]`. Returns `false` outside `[0, 1]^2`.
    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> bool {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return false;
        }
        let gx = ((u * 64.0).floor() as i32).clamp(0, 63) as u32;
        let gy = ((v * 64.0).floor() as i32).clamp(0, 63) as u32;
        self.get_bit(gx, gy)
    }

    /// Returns `true` if all 4096 bits are zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    /// Computes tight normalized `[u_min, v_min, u_max, v_max]` covering all opaque cells,
    /// or `None` if all bits are zero.
    pub fn tight_uv_bounds(&self) -> Option<[f32; 4]> {
        let mut min_x = 64u32;
        let mut min_y = 64u32;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut any = false;

        for y in 0..64u32 {
            let w0 = self.words[(y * 2) as usize];
            let w1 = self.words[(y * 2 + 1) as usize];
            if w0 == 0 && w1 == 0 {
                continue;
            }
            any = true;
            min_y = min_y.min(y);
            max_y = max_y.max(y);

            if w0 != 0 {
                let first = w0.trailing_zeros();
                let last = 31 - w0.leading_zeros();
                min_x = min_x.min(first);
                max_x = max_x.max(last);
            }
            if w1 != 0 {
                let first = 32 + w1.trailing_zeros();
                let last = 32 + (31 - w1.leading_zeros());
                min_x = min_x.min(first);
                max_x = max_x.max(last);
            }
        }

        if !any {
            return None;
        }

        const INV64: f32 = 1.0 / 64.0;
        Some([
            min_x as f32 * INV64,
            min_y as f32 * INV64,
            (max_x + 1) as f32 * INV64,
            (max_y + 1) as f32 * INV64,
        ])
    }
}

/// Fill rule for vector path point-in-polygon winding evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

/// Coordinate space of borrowed vector path vertices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PathSpace {
    /// Normalized `[-1.0, 1.0]` coordinates scaled by `half_size`.
    #[default]
    Normalized,
    /// Local element coordinates already scaled in `[-half_size, +half_size]`.
    Local,
}

/// Geometry descriptor for exact narrow-phase hit-testing.
#[derive(Debug, Clone, Copy)]
pub enum HitGeometry<'a> {
    /// Analytical SDF primitive (optionally morphed or combined via CSG).
    Sdf {
        shape_a: ShapeKind,
        shape_b: ShapeKind,
        param0_a: f32,
        param1_a: f32,
        param0_b: f32,
        morph_t: f32,
        csg_op: CsgOp,
        smooth_k: f32,
    },
    /// Closed polygon/path contour rings tested via exact winding-number.
    VectorPath {
        rings: &'a [&'a [[f32; 2]]],
        fill_rule: FillRule,
        space: PathSpace,
    },
    /// Raster or live media element tested via its $64 \times 64$ 1-bit alpha bitmask.
    RasterMask { bitmask: &'a AlphaBitmask64 },
}

/// Scene element descriptor used for BVH broad-phase + exact narrow-phase hit-testing
/// and tight opaque region computation.
#[derive(Debug, Clone, Copy)]
pub struct HitElement<'a> {
    pub id: u32,
    pub center: [f32; 2],
    pub half_size: [f32; 2],
    pub rotation_rad: f32,
    pub z_index: i32,
    pub alpha: f32,
    pub visible: bool,
    pub geometry: HitGeometry<'a>,
}

impl<'a> HitElement<'a> {
    /// Creates a simple non-morphing analytical SDF hit-test element.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn sdf(
        id: u32,
        center: [f32; 2],
        half_size: [f32; 2],
        rotation_rad: f32,
        z_index: i32,
        alpha: f32,
        shape: ShapeKind,
        param0: f32,
        param1: f32,
    ) -> Self {
        Self {
            id,
            center,
            half_size,
            rotation_rad,
            z_index,
            alpha,
            visible: true,
            geometry: HitGeometry::Sdf {
                shape_a: shape,
                shape_b: shape,
                param0_a: param0,
                param1_a: param1,
                param0_b: param0,
                morph_t: 0.0,
                csg_op: CsgOp::None,
                smooth_k: 0.0,
            },
        }
    }

    /// Transforms a world point into local unrotated coordinates centered at `(0, 0)`.
    #[inline]
    pub fn world_to_local(&self, world_p: [f32; 2]) -> [f32; 2] {
        let dx = world_p[0] - self.center[0];
        let dy = world_p[1] - self.center[1];
        if self.rotation_rad == 0.0 {
            [dx, dy]
        } else {
            rotate_2d([dx, dy], -self.rotation_rad)
        }
    }

    /// Computes the tight non-transparent world-space AABB for this element.
    pub fn tight_aabb(&self, alpha_eps: f32) -> Aabb2 {
        if !self.visible || self.alpha <= alpha_eps {
            return Aabb2::EMPTY;
        }
        let hx = self.half_size[0].abs();
        let hy = self.half_size[1].abs();

        match self.geometry {
            HitGeometry::Sdf {
                shape_a,
                shape_b,
                param0_a,
                param0_b,
                param1_a,
                morph_t,
                csg_op,
                smooth_k,
            } => {
                let box_a = sdf_local_bounds(shape_a, [hx, hy], param0_a);
                let local_box = match csg_op {
                    CsgOp::None => {
                        if morph_t <= 0.0001 {
                            box_a
                        } else {
                            let box_b = sdf_local_bounds(shape_b, [hx, hy], param0_b);
                            box_a.union(box_b)
                        }
                    }
                    CsgOp::Subtract => box_a,
                    CsgOp::Intersect => {
                        let offset = if shape_a != ShapeKind::Star
                            && shape_b != ShapeKind::Star
                            && param1_a.abs() > 1e-5
                        {
                            param1_a
                        } else {
                            0.0
                        };
                        let box_b = shift_aabb(sdf_local_bounds(shape_b, [hx, hy], param0_b), offset);
                        intersect_aabb(box_a, box_b)
                    }
                    CsgOp::Union | CsgOp::SmoothMin => {
                        let offset = if shape_a != ShapeKind::Star
                            && shape_b != ShapeKind::Star
                            && param1_a.abs() > 1e-5
                        {
                            param1_a
                        } else {
                            0.0
                        };
                        let box_b = shift_aabb(sdf_local_bounds(shape_b, [hx, hy], param0_b), offset);
                        let u = box_a.union(box_b);
                        if csg_op == CsgOp::SmoothMin && smooth_k > 0.0 {
                            u.pad(smooth_k * 0.25)
                        } else {
                            u
                        }
                    }
                };
                if local_box.is_empty() {
                    return Aabb2::EMPTY;
                }
                if csg_op == CsgOp::None
                    && morph_t <= 0.0001
                    && shape_a == ShapeKind::Circle
                {
                    let r = 0.5 * local_box.size()[0];
                    return Aabb2::from_center_half_size(self.center, [r, r]);
                }
                rotate_local_aabb(self.center, local_box, self.rotation_rad)
            }
            HitGeometry::VectorPath { rings, space, .. } => {
                let mut local = Aabb2::EMPTY;
                let (sx, sy) = match space {
                    PathSpace::Normalized => (hx, hy),
                    PathSpace::Local => (1.0, 1.0),
                };
                for ring in rings {
                    for &pt in *ring {
                        local.expand_point([pt[0] * sx, pt[1] * sy]);
                    }
                }
                if local.is_empty() {
                    Aabb2::EMPTY
                } else {
                    rotate_local_aabb(self.center, local, self.rotation_rad)
                }
            }
            HitGeometry::RasterMask { bitmask } => {
                let Some([u0, v0, u1, v1]) = bitmask.tight_uv_bounds() else {
                    return Aabb2::EMPTY;
                };
                let local = Aabb2::new(
                    [(u0 - 0.5) * 2.0 * hx, (v0 - 0.5) * 2.0 * hy],
                    [(u1 - 0.5) * 2.0 * hx, (v1 - 0.5) * 2.0 * hy],
                );
                rotate_local_aabb(self.center, local, self.rotation_rad)
            }
        }
    }

    /// Evaluates exact narrow-phase hit-testing in world coordinates.
    #[inline]
    pub fn hit_test_world(&self, world_p: [f32; 2], alpha_eps: f32) -> bool {
        if !self.visible || self.alpha <= alpha_eps {
            return false;
        }
        let local_p = self.world_to_local(world_p);
        self.hit_test_local(local_p, alpha_eps)
    }

    /// Evaluates exact narrow-phase hit-testing in unrotated local coordinates.
    pub fn hit_test_local(&self, local_p: [f32; 2], alpha_eps: f32) -> bool {
        if !self.visible || self.alpha <= alpha_eps {
            return false;
        }
        match self.geometry {
            HitGeometry::Sdf {
                shape_a,
                shape_b,
                param0_a,
                param1_a,
                param0_b,
                morph_t,
                csg_op,
                smooth_k,
            } => {
                let d = eval_combined_sdf(
                    local_p,
                    self.half_size,
                    shape_a,
                    shape_b,
                    param0_a,
                    param1_a,
                    param0_b,
                    morph_t,
                    csg_op,
                    smooth_k,
                );
                d <= 0.0
            }
            HitGeometry::VectorPath {
                rings,
                fill_rule,
                space,
            } => {
                let query = match space {
                    PathSpace::Normalized => {
                        let hx = self.half_size[0].abs();
                        let hy = self.half_size[1].abs();
                        if hx <= 1e-6 || hy <= 1e-6 {
                            return false;
                        }
                        [local_p[0] / hx, local_p[1] / hy]
                    }
                    PathSpace::Local => local_p,
                };
                match fill_rule {
                    FillRule::NonZero => point_in_rings_nonzero(query, rings),
                    FillRule::EvenOdd => point_in_rings_evenodd(query, rings),
                }
            }
            HitGeometry::RasterMask { bitmask } => {
                let w = 2.0 * self.half_size[0].abs();
                let h = 2.0 * self.half_size[1].abs();
                if w <= 1e-6 || h <= 1e-6 {
                    return false;
                }
                let u = local_p[0] / w + 0.5;
                let v = local_p[1] / h + 0.5;
                bitmask.sample(u, v)
            }
        }
    }

    /// Converts this element to a [`BvhEntry`] with tight non-transparent AABB.
    #[inline]
    pub fn to_bvh_entry(&self, alpha_eps: f32) -> BvhEntry {
        BvhEntry {
            id: self.id,
            aabb: self.tight_aabb(alpha_eps),
            z_index: self.z_index,
        }
    }
}

/// Builds a [`DynamicBvh`] over `elements` using tight non-transparent AABBs.
///
/// Each BVH entry's `id` is set to the slice index `0..elements.len()` so
/// [`hit_test_elements`] can index `elements` in $O(1)$ during narrow-phase checks.
pub fn build_element_bvh<'a>(
    bvh: &mut DynamicBvh,
    elements: &[HitElement<'a>],
    entries_scratch: &mut Vec<BvhEntry>,
    alpha_eps: f32,
) {
    entries_scratch.clear();
    entries_scratch.reserve(elements.len().saturating_sub(entries_scratch.capacity()));
    for (idx, elem) in elements.iter().enumerate() {
        entries_scratch.push(BvhEntry {
            id: idx as u32,
            aabb: elem.tight_aabb(alpha_eps),
            z_index: elem.z_index,
        });
    }
    bvh.build_sah(entries_scratch);
}

/// Zero-allocation hit-test pipeline: broad-phase BVH traversal front-to-back by `z_index`
/// followed by exact narrow-phase SDF / winding-number / `AlphaBitmask64` evaluation.
///
/// Returns the winning element's `id` (`elements[idx].id`).
#[inline]
pub fn hit_test_elements<'a>(
    bvh: &DynamicBvh,
    elements: &[HitElement<'a>],
    world_p: [f32; 2],
    alpha_eps: f32,
) -> Option<u32> {
    let idx = bvh.query_point_best(world_p, |idx| {
        elements
            .get(idx as usize)
            .is_some_and(|e| e.hit_test_world(world_p, alpha_eps))
    })?;
    elements.get(idx as usize).map(|e| e.id)
}

/// Aggregates tight non-transparent `[min_x, min_y, max_x, max_y]` region rectangles
/// for OS click-through window syncing (e.g., `SetWindowRgn` / `wl_surface_set_input_region`).
///
/// Skips invisible/zero-alpha/empty elements and removes rects strictly contained inside
/// an existing opaque rect without inflating transparent space.
/// Zero heap allocations when `out` has sufficient pre-reserved capacity.
pub fn compute_opaque_regions<'a>(
    elements: &[HitElement<'a>],
    alpha_eps: f32,
    out: &mut Vec<[f32; 4]>,
) {
    out.clear();
    for elem in elements {
        let aabb = elem.tight_aabb(alpha_eps);
        if aabb.is_empty() {
            continue;
        }
        push_tight_region(out, aabb);
    }
}

/// Convenience wrapper allocating and returning the aggregated opaque regions vector.
pub fn collect_opaque_regions<'a>(elements: &[HitElement<'a>], alpha_eps: f32) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(elements.len());
    compute_opaque_regions(elements, alpha_eps, &mut out);
    out
}

/// Aggregates tight non-transparent `[min_x, min_y, max_x, max_y]` regions from precomputed AABBs.
pub fn compute_opaque_regions_from_aabbs(aabbs: &[Aabb2], out: &mut Vec<[f32; 4]>) {
    out.clear();
    for &aabb in aabbs {
        if !aabb.is_empty() {
            push_tight_region(out, aabb);
        }
    }
}

fn push_tight_region(out: &mut Vec<[f32; 4]>, candidate: Aabb2) {
    let mut cand = candidate;
    let mut i = 0usize;
    while i < out.len() {
        let existing = Aabb2::from_rect(out[i]);
        if existing.contains_aabb(cand) {
            return;
        }
        if cand.contains_aabb(existing) {
            out.swap_remove(i);
            continue;
        }
        // Merge exact flush-aligned adjacent rectangles (zero transparent bloat).
        let same_y = (existing.min[1] - cand.min[1]).abs() <= 1e-5
            && (existing.max[1] - cand.max[1]).abs() <= 1e-5
            && existing.max[0] >= cand.min[0] - 1e-5
            && cand.max[0] >= existing.min[0] - 1e-5;
        let same_x = (existing.min[0] - cand.min[0]).abs() <= 1e-5
            && (existing.max[0] - cand.max[0]).abs() <= 1e-5
            && existing.max[1] >= cand.min[1] - 1e-5
            && cand.max[1] >= existing.min[1] - 1e-5;
        if same_y || same_x {
            cand = existing.union(cand);
            out.swap_remove(i);
            continue;
        }
        i += 1;
    }
    out.push(cand.to_rect());
}

#[inline]
fn rotate_2d(v: [f32; 2], angle: f32) -> [f32; 2] {
    let (s, c) = angle.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

#[inline]
fn rotate_local_aabb(center: [f32; 2], local: Aabb2, rotation_rad: f32) -> Aabb2 {
    if rotation_rad == 0.0 {
        return Aabb2::new(
            [center[0] + local.min[0], center[1] + local.min[1]],
            [center[0] + local.max[0], center[1] + local.max[1]],
        );
    }
    let lc = local.center();
    let half = [0.5 * (local.max[0] - local.min[0]), 0.5 * (local.max[1] - local.min[1])];
    let rc = rotate_2d(lc, rotation_rad);
    Aabb2::from_rotated_box([center[0] + rc[0], center[1] + rc[1]], half, rotation_rad)
}

#[inline]
fn shift_aabb(a: Aabb2, dx: f32) -> Aabb2 {
    Aabb2::new([a.min[0] + dx, a.min[1]], [a.max[0] + dx, a.max[1]])
}

#[inline]
fn intersect_aabb(a: Aabb2, b: Aabb2) -> Aabb2 {
    Aabb2::new(
        [a.min[0].max(b.min[0]), a.min[1].max(b.min[1])],
        [a.max[0].min(b.max[0]), a.max[1].min(b.max[1])],
    )
}

#[inline]
fn sdf_local_bounds(shape: ShapeKind, half_size: [f32; 2], param0: f32) -> Aabb2 {
    let hx = half_size[0].abs();
    let hy = half_size[1].abs();
    match shape {
        ShapeKind::Circle => {
            let r = if param0 > 0.0 { param0 } else { hx.min(hy) };
            Aabb2::new([-r, -r], [r, r])
        }
        ShapeKind::RegularPolygon | ShapeKind::Star => {
            let r = hx.min(hy);
            Aabb2::new([-r, -r], [r, r])
        }
        ShapeKind::RoundedRect
        | ShapeKind::Squircle
        | ShapeKind::Capsule
        | ShapeKind::VectorPath => Aabb2::new([-hx, -hy], [hx, hy]),
    }
}

// --- Analytical SDFs (matching `crates/morphcore-gpu/shaders/sdf_render.wgsl`) ---

#[inline]
fn hypot(x: f32, y: f32) -> f32 {
    (x * x + y * y).sqrt()
}

/// Evaluates analytical SDF for a single [`ShapeKind`] in unrotated local coordinates.
#[inline]
pub fn eval_shape_sdf(
    kind: ShapeKind,
    p: [f32; 2],
    half_size: [f32; 2],
    param0: f32,
    param1: f32,
) -> f32 {
    let hx = half_size[0].abs().max(0.5);
    let hy = half_size[1].abs().max(0.5);
    match kind {
        ShapeKind::Circle => {
            let default_r = hx.min(hy);
            let r = if param0 > 0.0 { param0 } else { default_r };
            hypot(p[0], p[1]) - r
        }
        ShapeKind::RoundedRect | ShapeKind::VectorPath => {
            let max_r = hx.min(hy);
            let r = param0.clamp(0.0, max_r);
            let qx = p[0].abs() - (hx - r);
            let qy = p[1].abs() - (hy - r);
            hypot(qx.max(0.0), qy.max(0.0)) + qx.max(qy).min(0.0) - r
        }
        ShapeKind::Squircle => {
            let bx = hx.max(1e-4);
            let by = hy.max(1e-4);
            let n = (if param0 < 1.5 { 4.0 } else { param0 }).clamp(2.0, 16.0);
            let ux_full = p[0].abs() / bx;
            let uy_full = p[1].abs() / by;
            let m = ux_full.max(uy_full);
            if m < 1e-6 {
                return -bx.min(by);
            }
            let ux = ux_full / m;
            let uy = uy_full / m;
            let sum = ux.powf(n) + uy.powf(n);
            let g = m * sum.powf(1.0 / n);
            let f = g - 1.0;

            let gx = (ux_full / g).clamp(0.0, 1.0).powf(n - 1.0) / bx;
            let gy = (uy_full / g).clamp(0.0, 1.0).powf(n - 1.0) / by;
            let grad_len = hypot(gx, gy).max(1e-6);
            f / grad_len
        }
        ShapeKind::RegularPolygon => {
            let r = hx.min(hy);
            let n = (if param0 < 3.0 { 6.0 } else { param0 })
                .round()
                .clamp(3.0, 32.0);
            let an = PI / n;
            let acs = [an.cos(), an.sin()];
            let len_in = hypot(p[0], p[1]);
            if len_in < 1e-6 {
                return -r * acs[0];
            }
            let px = p[0].abs();
            let py = -p[1];
            let a = px.atan2(py);
            let sector = 2.0 * an;
            let bn = a - sector * (a / sector).floor() - an;
            let len = hypot(px, py);
            let qx = len * bn.cos() - r * acs[0];
            let mut qy = len * bn.sin().abs() - r * acs[1];
            qy += (-qy).clamp(0.0, r * acs[1]);
            let sgn = if qx > 0.0 {
                1.0
            } else if qx < 0.0 {
                -1.0
            } else {
                0.0
            };
            hypot(qx, qy) * sgn
        }
        ShapeKind::Star => {
            let r = hx.min(hy);
            let n = (if param0 < 3.0 { 5.0 } else { param0 })
                .round()
                .clamp(3.0, 32.0);
            let rf = (if param1 <= 0.0 || param1 >= 1.0 {
                0.45
            } else {
                param1
            })
            .clamp(0.1, 0.95);
            let an = PI / n;
            if hypot(p[0], p[1]) < 1e-6 {
                return -r * rf;
            }
            let px = p[0].abs();
            let py = -p[1];
            let a = px.atan2(py);
            let sector = 2.0 * an;
            let m = a - sector * (a / sector).floor();
            let folded = if m <= an { m } else { sector - m };
            let len = hypot(px, py);
            let qx = len * folded.sin();
            let qy = len * folded.cos();
            let v0 = [0.0, r];
            let v1 = [r * rf * an.sin(), r * rf * an.cos()];
            let ex = v1[0] - v0[0];
            let ey = v1[1] - v0[1];
            let wx = qx - v0[0];
            let wy = qy - v0[1];
            let h = ((wx * ex + wy * ey) / (ex * ex + ey * ey).max(1e-6)).clamp(0.0, 1.0);
            let d_seg = hypot(wx - ex * h, wy - ey * h);
            let cross_val = ex * wy - ey * wx;
            let sgn = if cross_val > 0.0 { 1.0 } else { -1.0 };
            d_seg * sgn
        }
        ShapeKind::Capsule => {
            let r = hx.min(hy);
            let inner_x = (hx - r).max(0.0);
            let inner_y = (hy - r).max(0.0);
            let qx = (p[0].abs() - inner_x).max(0.0);
            let qy = (p[1].abs() - inner_y).max(0.0);
            hypot(qx, qy) - r
        }
    }
}

/// Evaluates combined analytical SDF with linear morphing (`d_morph = (1-t)*d_A + t*d_B`)
/// and CSG boolean operations.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_combined_sdf(
    p: [f32; 2],
    half_size: [f32; 2],
    shape_a: ShapeKind,
    shape_b: ShapeKind,
    param0_a: f32,
    param1_a: f32,
    param0_b: f32,
    morph_t: f32,
    csg_op: CsgOp,
    smooth_k: f32,
) -> f32 {
    let t = morph_t.clamp(0.0, 1.0);
    let d_a = eval_shape_sdf(shape_a, p, half_size, param0_a, param1_a);

    if csg_op == CsgOp::None {
        if t <= 0.0001 {
            return d_a;
        }
        let d_b = eval_shape_sdf(shape_b, p, half_size, param0_b, param1_a);
        return (1.0 - t) * d_a + t * d_b;
    }

    let use_offset =
        shape_a != ShapeKind::Star && shape_b != ShapeKind::Star && param1_a.abs() > 1e-5;
    let p_b = if use_offset {
        [p[0] - param1_a, p[1]]
    } else {
        p
    };
    let d_b = eval_shape_sdf(shape_b, p_b, half_size, param0_b, param1_a);

    match csg_op {
        CsgOp::None => d_a,
        CsgOp::Union => d_a.min(d_b),
        CsgOp::Subtract => d_a.max(-d_b),
        CsgOp::Intersect => d_a.max(d_b),
        CsgOp::SmoothMin => {
            let k = smooth_k.max(1e-4);
            let h = (k - (d_a - d_b).abs()).max(0.0) / k;
            d_a.min(d_b) - h * h * k * 0.25
        }
    }
}

// --- Exact Vector Winding-Number Point-in-Polygon ---

#[inline]
fn is_left(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])
}

/// Computes the exact integer winding number of `p` with respect to closed polygon `ring`.
///
/// Zero heap allocations. Supports arbitrary concave polygons and self-intersections.
#[inline]
pub fn winding_number_ring(p: [f32; 2], ring: &[[f32; 2]]) -> i32 {
    let n = ring.len();
    if n < 3 {
        return 0;
    }
    let mut wn = 0i32;
    for i in 0..n {
        let v0 = ring[i];
        let v1 = ring[(i + 1) % n];
        if v0[1] <= p[1] {
            if v1[1] > p[1] && is_left(v0, v1, p) > 0.0 {
                wn += 1;
            }
        } else if v1[1] <= p[1] && is_left(v0, v1, p) < 0.0 {
            wn -= 1;
        }
    }
    wn
}

/// Returns `true` if `p` is inside `ring` under the non-zero winding rule.
#[inline]
pub fn point_in_ring_nonzero(p: [f32; 2], ring: &[[f32; 2]]) -> bool {
    winding_number_ring(p, ring) != 0
}

/// Returns `true` if `p` is inside multi-contour `rings` under the non-zero winding rule
/// (e.g., outer CCW ring + inner CW hole for a donut).
#[inline]
pub fn point_in_rings_nonzero(p: [f32; 2], rings: &[&[[f32; 2]]]) -> bool {
    let mut wn = 0i32;
    for ring in rings {
        wn += winding_number_ring(p, ring);
    }
    wn != 0
}

/// Returns `true` if `p` is inside multi-contour `rings` under the even-odd rule
/// (handles holes regardless of inner ring winding direction).
#[inline]
pub fn point_in_rings_evenodd(p: [f32; 2], rings: &[&[[f32; 2]]]) -> bool {
    let mut total_wn = 0i32;
    for ring in rings {
        total_wn += winding_number_ring(p, ring);
    }
    (total_wn & 1) != 0
}

// --- Zero-Alloc World-Space SDF Iso-Contour Sampling (for Shaped OS Window Regions) ---

/// Samples `out.len()` world-space points along the exact zero-level iso-contour (`sdf == 0`)
/// of an analytical MorphCore SDF shape (including morph interpolation, CSG, and rotation).
///
/// Performs **zero heap allocations** and matches the GPU WGSL `eval_combined_sdf` boundary
/// to sub-pixel precision, making it directly usable for Win32 `SetWindowRgn` polygon regions.
#[allow(clippy::too_many_arguments)]
pub fn sample_sdf_world_contour(
    center: [f32; 2],
    half_size: [f32; 2],
    rotation_rad: f32,
    shape_a: ShapeKind,
    shape_b: ShapeKind,
    param0_a: f32,
    param1_a: f32,
    param0_b: f32,
    morph_t: f32,
    csg_op: CsgOp,
    smooth_k: f32,
    out: &mut [[f32; 2]],
) -> usize {
    let n = out.len();
    if n < 3 {
        return 0;
    }
    let hx = half_size[0].abs();
    let hy = half_size[1].abs();
    if hx <= 1e-4 || hy <= 1e-4 {
        out.fill(center);
        return 0;
    }

    let max_r = (hx * hx + hy * hy).sqrt() * 1.15 + param1_a.abs() + smooth_k.abs() + 2.0;
    let step = (2.0 * PI) / n as f32;
    let cos_rot = rotation_rad.cos();
    let sin_rot = rotation_rad.sin();

    for (i, slot) in out.iter_mut().enumerate() {
        let theta = i as f32 * step;
        let dx = theta.cos();
        let dy = theta.sin();

        // Bracket the outermost zero-crossing along the ray `r * (dx, dy)`
        let mut lo = 0.0f32;
        let mut hi = max_r;

        // 14 bisection steps -> accuracy < max_r / 16384 (~0.06px at 1000px radius)
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            let d = eval_combined_sdf(
                [dx * mid, dy * mid],
                [hx, hy],
                shape_a,
                shape_b,
                param0_a,
                param1_a,
                param0_b,
                morph_t,
                csg_op,
                smooth_k,
            );
            if d <= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let r = 0.5 * (lo + hi);
        let lx = dx * r;
        let ly = dy * r;
        let wx = if rotation_rad == 0.0 {
            lx
        } else {
            lx * cos_rot - ly * sin_rot
        };
        let wy = if rotation_rad == 0.0 {
            ly
        } else {
            lx * sin_rot + ly * cos_rot
        };
        *slot = [center[0] + wx, center[1] + wy];
    }

    n
}

/// Samples a world-space contour polygon for a [`HitElement`] into `out` (zero heap allocations).
///
/// Returns the number of vertices written into `out`.
pub fn sample_hit_element_contour(elem: &HitElement<'_>, out: &mut [[f32; 2]]) -> usize {
    if !elem.visible || out.len() < 3 {
        return 0;
    }
    match elem.geometry {
        HitGeometry::Sdf {
            shape_a,
            shape_b,
            param0_a,
            param1_a,
            param0_b,
            morph_t,
            csg_op,
            smooth_k,
        } => sample_sdf_world_contour(
            elem.center,
            elem.half_size,
            elem.rotation_rad,
            shape_a,
            shape_b,
            param0_a,
            param1_a,
            param0_b,
            morph_t,
            csg_op,
            smooth_k,
            out,
        ),
        HitGeometry::VectorPath { rings, space, .. } => {
            let Some(ring) = rings.first() else {
                return 0;
            };
            if ring.len() < 3 {
                return 0;
            }
            let count = ring.len().min(out.len());
            let cos_r = elem.rotation_rad.cos();
            let sin_r = elem.rotation_rad.sin();
            for (i, slot) in out.iter_mut().enumerate().take(count) {
                let src = ring[(i * ring.len()) / count];
                let local = match space {
                    PathSpace::Normalized => {
                        [src[0] * elem.half_size[0], src[1] * elem.half_size[1]]
                    }
                    PathSpace::Local => src,
                };
                let rx = local[0] * cos_r - local[1] * sin_r;
                let ry = local[0] * sin_r + local[1] * cos_r;
                *slot = [elem.center[0] + rx, elem.center[1] + ry];
            }
            count
        }
        HitGeometry::RasterMask { .. } => {
            // Fallback to rotated bounding quad
            if out.len() < 4 {
                return 0;
            }
            let [hx, hy] = elem.half_size;
            let corners = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
            let cos_r = elem.rotation_rad.cos();
            let sin_r = elem.rotation_rad.sin();
            for (i, &[lx, ly]) in corners.iter().enumerate() {
                out[i] = [
                    elem.center[0] + lx * cos_r - ly * sin_r,
                    elem.center[1] + lx * sin_r + ly * cos_r,
                ];
            }
            4
        }
    }
}

#[cfg(test)]
mod contour_tests {
    use super::*;

    #[test]
    fn sdf_world_contour_lies_on_zero_isosurface_for_all_shapes_and_morphs() {
        let mut pts = [[0.0f32; 2]; 96];
        let cases = [
            (ShapeKind::Circle, ShapeKind::Circle, 0.0, 0.0, 0.0, 0.0, 0.0),
            (ShapeKind::RoundedRect, ShapeKind::RoundedRect, 24.0, 0.0, 24.0, 0.0, 0.0),
            (ShapeKind::Squircle, ShapeKind::Squircle, 4.2, 0.0, 4.2, 0.0, 0.15),
            (ShapeKind::RegularPolygon, ShapeKind::RegularPolygon, 6.0, 0.0, 6.0, 0.0, 0.0),
            (ShapeKind::Star, ShapeKind::Star, 5.0, 0.45, 5.0, 0.0, 0.3),
            (ShapeKind::Capsule, ShapeKind::Capsule, 0.0, 0.0, 0.0, 0.0, 0.0),
            (ShapeKind::Squircle, ShapeKind::Star, 4.0, 0.45, 5.0, 0.5, 0.25),
        ];

        for &(sa, sb, p0a, p1a, p0b, mt, rot) in &cases {
            let center = [320.0, 240.0];
            let half = [180.0, 120.0];
            let n = sample_sdf_world_contour(
                center,
                half,
                rot,
                sa,
                sb,
                p0a,
                p1a,
                p0b,
                mt,
                CsgOp::None,
                0.0,
                &mut pts,
            );
            assert_eq!(n, 96);
            for &wp in &pts {
                let dx = wp[0] - center[0];
                let dy = wp[1] - center[1];
                let lp = rotate_2d([dx, dy], -rot);
                let d = eval_combined_sdf(lp, half, sa, sb, p0a, p1a, p0b, mt, CsgOp::None, 0.0);
                assert!(
                    d.abs() < 0.15,
                    "shape {:?}->{:?} mt={mt} contour point {:?} had sdf={d}",
                    sa,
                    sb,
                    wp
                );
            }
        }
    }
}
