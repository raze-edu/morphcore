//! Win32 transparent click-through region & `WM_NCHITTEST` synchronization helpers.
//!
//! Supports both axis-aligned opaque rectangle lists and arbitrary flexible non-rectangular
//! shapes (`Rect`, `RoundRect`, `Ellipse`, and arbitrary `Polygon` contours sampled from
//! MorphCore SDFs / Bezier rings) combined via boolean `Union` or `Subtract` (for true
//! click-through holes and detached floating UI islands).

use windows::Win32::Foundation::{HWND, LRESULT, POINT};
use windows::Win32::Graphics::Gdi::{
    CombineRgn, CreateEllipticRgn, CreatePolygonRgn, CreateRectRgn, CreateRoundRectRgn,
    DeleteObject, GDI_REGION_TYPE, HRGN, RGN_DIFF, RGN_OR, SetWindowRgn, WINDING,
};
use windows::Win32::UI::WindowsAndMessaging::{HTCLIENT, HTTRANSPARENT};

use crate::error::PlatformError;

const REGION_ERROR: GDI_REGION_TYPE = GDI_REGION_TYPE(0);

/// Boolean combination mode for building composite non-rectangular OS window shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RegionCombineOp {
    /// Adds this shape to the interactive/visible window region (`RGN_OR`).
    #[default]
    Union,
    /// Punches a transparent click-through cutout hole out of the window region (`RGN_DIFF`).
    Subtract,
}

/// Arbitrary geometric primitive defining part of a shaped OS window silhouette.
#[derive(Debug, Clone, Copy)]
pub enum WindowRegionShape<'a> {
    /// Axis-aligned rectangle `[min_x, min_y, max_x, max_y]`.
    Rect([f32; 4]),
    /// Rounded rectangle `[min_x, min_y, max_x, max_y]` with corner radius in pixels.
    RoundRect { rect: [f32; 4], radius: f32 },
    /// Axis-aligned ellipse/circle inscribed in `[min_x, min_y, max_x, max_y]`.
    Ellipse([f32; 4]),
    /// Arbitrary closed polygon contour (e.g. sampled from a MorphCore SDF, Star, Squircle, or SVG).
    Polygon(&'a [[f32; 2]]),
}

/// One geometric contribution to a shaped OS window region.
#[derive(Debug, Clone, Copy)]
pub struct WindowShapeEntry<'a> {
    pub op: RegionCombineOp,
    pub shape: WindowRegionShape<'a>,
}

impl<'a> WindowShapeEntry<'a> {
    #[inline]
    pub const fn union(shape: WindowRegionShape<'a>) -> Self {
        Self {
            op: RegionCombineOp::Union,
            shape,
        }
    }

    #[inline]
    pub const fn subtract(shape: WindowRegionShape<'a>) -> Self {
        Self {
            op: RegionCombineOp::Subtract,
            shape,
        }
    }

    #[inline]
    pub const fn union_rect(rect: [f32; 4]) -> Self {
        Self::union(WindowRegionShape::Rect(rect))
    }

    #[inline]
    pub const fn union_round_rect(rect: [f32; 4], radius: f32) -> Self {
        Self::union(WindowRegionShape::RoundRect { rect, radius })
    }

    #[inline]
    pub const fn union_ellipse(rect: [f32; 4]) -> Self {
        Self::union(WindowRegionShape::Ellipse(rect))
    }

    #[inline]
    pub const fn union_polygon(points: &'a [[f32; 2]]) -> Self {
        Self::union(WindowRegionShape::Polygon(points))
    }

    #[inline]
    pub const fn subtract_ellipse(rect: [f32; 4]) -> Self {
        Self::subtract(WindowRegionShape::Ellipse(rect))
    }

    #[inline]
    pub const fn subtract_polygon(points: &'a [[f32; 2]]) -> Self {
        Self::subtract(WindowRegionShape::Polygon(points))
    }
}

/// Maps an exact opaque hit-test result to the Win32 `WM_NCHITTEST` return value.
#[inline]
pub fn wm_nchittest_from_hit(is_opaque: bool) -> LRESULT {
    if is_opaque {
        LRESULT(HTCLIENT as isize)
    } else {
        LRESULT(HTTRANSPARENT as isize)
    }
}

/// Evaluates whether `(x, y)` lies inside any `[min_x, min_y, max_x, max_y]` opaque rect.
#[inline]
pub fn point_in_opaque_rects(x: f32, y: f32, rects: &[[f32; 4]]) -> bool {
    rects
        .iter()
        .any(|&[min_x, min_y, max_x, max_y]| x >= min_x && x < max_x && y >= min_y && y < max_y)
}

fn rect_to_i32_bounds(rect: [f32; 4]) -> Option<(i32, i32, i32, i32)> {
    let [min_x, min_y, max_x, max_y] = rect;
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    let left = min_x.floor() as i32;
    let top = min_y.floor() as i32;
    let right = max_x.ceil() as i32;
    let bottom = max_y.ceil() as i32;
    if right <= left || bottom <= top {
        return None;
    }
    Some((left, top, right, bottom))
}

fn build_single_hrgn(
    shape: WindowRegionShape<'_>,
    pts_scratch: &mut Vec<POINT>,
) -> Result<Option<HRGN>, PlatformError> {
    match shape {
        WindowRegionShape::Rect(rect) => {
            let Some((l, t, r, b)) = rect_to_i32_bounds(rect) else {
                return Ok(None);
            };
            let rgn = unsafe { CreateRectRgn(l, t, r, b) };
            if rgn.is_invalid() {
                return Err(PlatformError::Win32(String::from("CreateRectRgn failed")));
            }
            Ok(Some(rgn))
        }
        WindowRegionShape::RoundRect { rect, radius } => {
            let Some((l, t, r, b)) = rect_to_i32_bounds(rect) else {
                return Ok(None);
            };
            let dia = (radius.max(0.0) * 2.0).round() as i32;
            // Win32 CreateRoundRectRgn uses inclusive bottom-right (+1 matches CreateRectRgn extent).
            let rgn = unsafe { CreateRoundRectRgn(l, t, r + 1, b + 1, dia, dia) };
            if rgn.is_invalid() {
                return Err(PlatformError::Win32(String::from(
                    "CreateRoundRectRgn failed",
                )));
            }
            Ok(Some(rgn))
        }
        WindowRegionShape::Ellipse(rect) => {
            let Some((l, t, r, b)) = rect_to_i32_bounds(rect) else {
                return Ok(None);
            };
            let rgn = unsafe { CreateEllipticRgn(l, t, r + 1, b + 1) };
            if rgn.is_invalid() {
                return Err(PlatformError::Win32(String::from(
                    "CreateEllipticRgn failed",
                )));
            }
            Ok(Some(rgn))
        }
        WindowRegionShape::Polygon(points) => {
            if points.len() < 3 {
                return Ok(None);
            }
            pts_scratch.clear();
            pts_scratch.reserve(points.len());
            for &[x, y] in points {
                if !x.is_finite() || !y.is_finite() {
                    continue;
                }
                pts_scratch.push(POINT {
                    x: x.round() as i32,
                    y: y.round() as i32,
                });
            }
            if pts_scratch.len() < 3 {
                return Ok(None);
            }
            let rgn = unsafe { CreatePolygonRgn(pts_scratch, WINDING) };
            if rgn.is_invalid() {
                return Err(PlatformError::Win32(String::from(
                    "CreatePolygonRgn failed",
                )));
            }
            Ok(Some(rgn))
        }
    }
}

/// Builds a combined non-rectangular Win32 `HRGN` from arbitrary geometric shapes (including
/// multi-island unions and click-through cutout holes) and applies it to `hwnd` via `SetWindowRgn`.
///
/// Any pixel outside the resulting region (or inside a subtracted cutout) is completely excluded
/// by the OS window manager: underlying windows and desktop items remain visible and receive all
/// mouse hover, clicks, scroll, and focus events natively as usual.
pub fn apply_shaped_window_region(
    hwnd: HWND,
    entries: &[WindowShapeEntry<'_>],
) -> Result<(), PlatformError> {
    if hwnd.0.is_null() {
        return Err(PlatformError::Win32(String::from(
            "apply_shaped_window_region called with null HWND",
        )));
    }

    let mut accum: Option<HRGN> = None;
    let mut pts_scratch: Vec<POINT> = Vec::with_capacity(128);

    for entry in entries {
        let Some(rgn) = build_single_hrgn(entry.shape, &mut pts_scratch)? else {
            continue;
        };

        match (accum, entry.op) {
            (None, RegionCombineOp::Union) => {
                accum = Some(rgn);
            }
            (None, RegionCombineOp::Subtract) => {
                // Subtracting from empty region is a no-op; free temporary handle.
                unsafe {
                    let _ = DeleteObject(rgn.into());
                }
            }
            (Some(dst), op) => {
                let mode = match op {
                    RegionCombineOp::Union => RGN_OR,
                    RegionCombineOp::Subtract => RGN_DIFF,
                };
                let res = unsafe { CombineRgn(Some(dst), Some(dst), Some(rgn), mode) };
                unsafe {
                    let _ = DeleteObject(rgn.into());
                }
                if res == REGION_ERROR {
                    unsafe {
                        let _ = DeleteObject(dst.into());
                    }
                    return Err(PlatformError::Win32(String::from("CombineRgn failed")));
                }
            }
        }
    }

    let final_rgn = match accum {
        Some(rgn) => rgn,
        None => {
            let empty = unsafe { CreateRectRgn(0, 0, 0, 0) };
            if empty.is_invalid() {
                return Err(PlatformError::Win32(String::from(
                    "CreateRectRgn(0, 0, 0, 0) failed",
                )));
            }
            empty
        }
    };

    // On success, Windows owns `final_rgn`; on failure (0), we must delete it.
    let applied = unsafe { SetWindowRgn(hwnd, Some(final_rgn), true) };
    if applied == 0 {
        unsafe {
            let _ = DeleteObject(final_rgn.into());
        }
        return Err(PlatformError::Win32(String::from("SetWindowRgn failed")));
    }
    Ok(())
}

/// Builds a combined Win32 `HRGN` from non-transparent `[min_x, min_y, max_x, max_y]`
/// rectangles and applies it to `hwnd` via `SetWindowRgn`.
pub fn apply_opaque_window_region(hwnd: HWND, rects: &[[f32; 4]]) -> Result<(), PlatformError> {
    let entries: Vec<WindowShapeEntry<'_>> = rects
        .iter()
        .map(|&r| WindowShapeEntry::union_rect(r))
        .collect();
    apply_shaped_window_region(hwnd, &entries)
}

/// Removes any custom `HRGN` from `hwnd` via `SetWindowRgn(hwnd, None, true)`,
/// restoring normal full-window hit-testing.
pub fn reset_window_region(hwnd: HWND) -> Result<(), PlatformError> {
    if hwnd.0.is_null() {
        return Err(PlatformError::Win32(String::from(
            "reset_window_region called with null HWND",
        )));
    }
    let res = unsafe { SetWindowRgn(hwnd, None, true) };
    if res == 0 {
        return Err(PlatformError::Win32(String::from(
            "SetWindowRgn(None) failed",
        )));
    }
    Ok(())
}

/// Change-tracking cache avoiding redundant `SetWindowRgn` GDI calls on static frames.
#[derive(Debug, Default, Clone)]
pub struct WindowRegionCache {
    last_hash: Option<u64>,
}

impl WindowRegionCache {
    #[inline]
    pub const fn new() -> Self {
        Self { last_hash: None }
    }

    /// Forces the next [`apply_if_changed`] call to re-apply the OS region.
    #[inline]
    pub fn invalidate(&mut self) {
        self.last_hash = None;
    }

    /// Applies `entries` via [`apply_shaped_window_region`] only when the quantized shape hash changed.
    ///
    /// Returns `Ok(true)` if the OS region was updated, `Ok(false)` if unchanged.
    pub fn apply_if_changed(
        &mut self,
        hwnd: HWND,
        entries: &[WindowShapeEntry<'_>],
    ) -> Result<bool, PlatformError> {
        let h = hash_shape_entries(entries);
        if self.last_hash == Some(h) {
            return Ok(false);
        }
        apply_shaped_window_region(hwnd, entries)?;
        self.last_hash = Some(h);
        Ok(true)
    }

    /// Resets the window region only if a custom region was previously applied.
    pub fn reset_if_active(&mut self, hwnd: HWND) -> Result<bool, PlatformError> {
        if self.last_hash.is_none() {
            return Ok(false);
        }
        reset_window_region(hwnd)?;
        self.last_hash = None;
        Ok(true)
    }
}

fn fnv1a_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

fn hash_shape_entries(entries: &[WindowShapeEntry<'_>]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv1a_mix(h, entries.len() as u64);
    for e in entries {
        h = fnv1a_mix(h, e.op as u64 + 1);
        match e.shape {
            WindowRegionShape::Rect(r) => {
                h = fnv1a_mix(h, 1);
                for v in r {
                    h = fnv1a_mix(h, (v.round() as i32) as u32 as u64);
                }
            }
            WindowRegionShape::RoundRect { rect, radius } => {
                h = fnv1a_mix(h, 2);
                for v in rect {
                    h = fnv1a_mix(h, (v.round() as i32) as u32 as u64);
                }
                h = fnv1a_mix(h, (radius.round() as i32) as u32 as u64);
            }
            WindowRegionShape::Ellipse(r) => {
                h = fnv1a_mix(h, 3);
                for v in r {
                    h = fnv1a_mix(h, (v.round() as i32) as u32 as u64);
                }
            }
            WindowRegionShape::Polygon(pts) => {
                h = fnv1a_mix(h, 4);
                h = fnv1a_mix(h, pts.len() as u64);
                for &[x, y] in pts {
                    h = fnv1a_mix(h, (x.round() as i32) as u32 as u64);
                    h = fnv1a_mix(h, (y.round() as i32) as u32 as u64);
                }
            }
        }
    }
    h
}
