//! APCA (Accessible Perceptual Contrast Algorithm) and WCAG 2.2 contrast validation
//! & automated OKLCH lightness enforcement.

use morphcore_core::color::{linear_to_srgb_channel, LinearSrgb, Oklab, Oklch};

/// Standard APCA minimum `|Lc|` for fluent body text (`>= 60`).
pub const APCA_MIN_BODY_LC: f32 = 60.0;
/// Standard APCA minimum `|Lc|` for preferred / primary text (`>= 75`).
pub const APCA_MIN_PREFERRED_LC: f32 = 75.0;
/// Standard APCA minimum `|Lc|` for large text / bold headings (`>= 45`).
pub const APCA_MIN_LARGE_LC: f32 = 45.0;

/// Standard WCAG 2.2 AA minimum contrast ratio for normal text (`4.5:1`).
pub const WCAG_AA_NORMAL: f32 = 4.5;
/// Standard WCAG 2.2 AA minimum contrast ratio for large text / UI graphics (`3.0:1`).
pub const WCAG_AA_LARGE: f32 = 3.0;
/// Standard WCAG 2.2 AAA minimum contrast ratio for normal text (`7.0:1`).
pub const WCAG_AAA_NORMAL: f32 = 7.0;

// --- APCA-W3 (SA98G / 0.0.98G-4g) constants ---
const APCA_MAIN_TRC: f32 = 2.4;
const APCA_SR_CO: f32 = 0.2126729;
const APCA_SG_CO: f32 = 0.7151522;
const APCA_SB_CO: f32 = 0.0721750;

const APCA_NORM_BG: f32 = 0.56;
const APCA_NORM_TXT: f32 = 0.57;
const APCA_REV_TXT: f32 = 0.62;
const APCA_REV_BG: f32 = 0.65;

const APCA_BLK_THRS: f32 = 0.022;
const APCA_BLK_CLMP: f32 = 1.414;
const APCA_SCALE_BOW: f32 = 1.14;
const APCA_SCALE_WOB: f32 = 1.14;
const APCA_LO_BOW_OFFSET: f32 = 0.027;
const APCA_LO_WOB_OFFSET: f32 = 0.027;
const APCA_LO_CLIP: f32 = 0.1;
const APCA_DELTA_Y_MIN: f32 = 0.0005;

/// Summary of both APCA and WCAG 2.2 contrast metrics for a foreground/background pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContrastReport {
    /// Signed APCA `Lc` value (`> 0` dark-on-light, `< 0` light-on-dark, range ~ `-108..=+106`).
    pub apca_lc: f32,
    /// WCAG 2.2 contrast ratio in `[1.0, 21.0]`.
    pub wcag_ratio: f32,
}

impl ContrastReport {
    #[inline]
    pub fn meets_apca(&self, min_abs_lc: f32) -> bool {
        self.apca_lc.abs() >= min_abs_lc
    }

    #[inline]
    pub fn meets_wcag_aa(&self) -> bool {
        self.wcag_ratio >= WCAG_AA_NORMAL
    }

    #[inline]
    pub fn meets_wcag_aaa(&self) -> bool {
        self.wcag_ratio >= WCAG_AAA_NORMAL
    }
}

/// Composite a possibly semi-transparent foreground over an opaque background in linear sRGB.
#[inline]
fn composite_over_opaque(fg: LinearSrgb, bg: LinearSrgb) -> LinearSrgb {
    let a = fg.alpha.clamp(0.0, 1.0);
    let bg_r = bg.r.clamp(0.0, 1.0);
    let bg_g = bg.g.clamp(0.0, 1.0);
    let bg_b = bg.b.clamp(0.0, 1.0);
    if a >= 1.0 - 1e-6 {
        LinearSrgb::new(
            fg.r.clamp(0.0, 1.0),
            fg.g.clamp(0.0, 1.0),
            fg.b.clamp(0.0, 1.0),
            1.0,
        )
    } else {
        let fg_r = fg.r.clamp(0.0, 1.0);
        let fg_g = fg.g.clamp(0.0, 1.0);
        let fg_b = fg.b.clamp(0.0, 1.0);
        LinearSrgb::new(
            bg_r + (fg_r - bg_r) * a,
            bg_g + (fg_g - bg_g) * a,
            bg_b + (fg_b - bg_b) * a,
            1.0,
        )
    }
}

/// WCAG 2.2 relative luminance `Y` in `[0.0, 1.0]` from linear-light sRGB.
#[inline]
pub fn wcag_relative_luminance(c: LinearSrgb) -> f32 {
    let r = c.r.clamp(0.0, 1.0);
    let g = c.g.clamp(0.0, 1.0);
    let b = c.b.clamp(0.0, 1.0);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// WCAG 2.2 contrast ratio (`1.0..=21.0`) between two `LinearSrgb` colors.
///
/// Semi-transparent foregrounds (`fg.alpha < 1.0`) are composited over `bg` in linear sRGB.
#[inline]
pub fn wcag_contrast_ratio_linear(fg: LinearSrgb, bg: LinearSrgb) -> f32 {
    let fg_comp = composite_over_opaque(fg, bg);
    let y1 = wcag_relative_luminance(fg_comp);
    let y2 = wcag_relative_luminance(bg);
    let (lighter, darker) = if y1 >= y2 { (y1, y2) } else { (y2, y1) };
    (lighter + 0.05) / (darker + 0.05)
}

/// WCAG 2.2 contrast ratio (`1.0..=21.0`) between two `Oklab` colors.
#[inline]
pub fn wcag_contrast_ratio(fg: Oklab, bg: Oklab) -> f32 {
    wcag_contrast_ratio_linear(fg.to_linear_srgb(), bg.to_linear_srgb())
}

/// APCA luminance `Y` from gamma-encoded sRGB channels in `[0.0, 1.0]`.
#[inline]
fn apca_y_from_gamma_srgb(r: f32, g: f32, b: f32) -> f32 {
    let r_lin = r.clamp(0.0, 1.0).powf(APCA_MAIN_TRC);
    let g_lin = g.clamp(0.0, 1.0).powf(APCA_MAIN_TRC);
    let b_lin = b.clamp(0.0, 1.0).powf(APCA_MAIN_TRC);
    APCA_SR_CO * r_lin + APCA_SG_CO * g_lin + APCA_SB_CO * b_lin
}

/// APCA-W3 (SA98G) soft black clamp.
#[inline]
fn apca_soft_clamp(y: f32) -> f32 {
    let y = y.max(0.0);
    if y > APCA_BLK_THRS {
        y
    } else {
        y + (APCA_BLK_THRS - y).powf(APCA_BLK_CLMP)
    }
}

/// Compute exact APCA-W3 (SA98G) `Lc` contrast from scalar APCA luminances `y_txt`, `y_bg`.
///
/// Positive values indicate dark text on a light background (`BoW`);
/// negative values indicate light text on a dark background (`WoB`).
#[inline]
pub fn apca_lc_from_y(y_txt: f32, y_bg: f32) -> f32 {
    let txt_y = apca_soft_clamp(y_txt);
    let bg_y = apca_soft_clamp(y_bg);

    if (bg_y - txt_y).abs() < APCA_DELTA_Y_MIN {
        return 0.0;
    }

    if bg_y > txt_y {
        // Dark text on light background (BoW)
        let sapc = (bg_y.powf(APCA_NORM_BG) - txt_y.powf(APCA_NORM_TXT)) * APCA_SCALE_BOW;
        if sapc < APCA_LO_CLIP {
            0.0
        } else {
            (sapc - APCA_LO_BOW_OFFSET) * 100.0
        }
    } else {
        // Light text on dark background (WoB)
        let sapc = (bg_y.powf(APCA_REV_BG) - txt_y.powf(APCA_REV_TXT)) * APCA_SCALE_WOB;
        if sapc > -APCA_LO_CLIP {
            0.0
        } else {
            (sapc + APCA_LO_WOB_OFFSET) * 100.0
        }
    }
}

/// Exact APCA-W3 (`Lc`) contrast between two `LinearSrgb` colors.
///
/// Semi-transparent foregrounds (`fg.alpha < 1.0`) are composited over `bg` before evaluation.
#[inline]
pub fn apca_lc_linear_srgb(fg: LinearSrgb, bg: LinearSrgb) -> f32 {
    let fg_comp = composite_over_opaque(fg, bg);
    let fg_y = apca_y_from_gamma_srgb(
        linear_to_srgb_channel(fg_comp.r),
        linear_to_srgb_channel(fg_comp.g),
        linear_to_srgb_channel(fg_comp.b),
    );
    let bg_y = apca_y_from_gamma_srgb(
        linear_to_srgb_channel(bg.r),
        linear_to_srgb_channel(bg.g),
        linear_to_srgb_channel(bg.b),
    );
    apca_lc_from_y(fg_y, bg_y)
}

/// Exact APCA-W3 (`Lc`) contrast between two `Oklab` colors.
#[inline]
pub fn apca_lc(fg: Oklab, bg: Oklab) -> f32 {
    apca_lc_linear_srgb(fg.to_linear_srgb(), bg.to_linear_srgb())
}

/// Exact APCA-W3 (`Lc`) contrast between an `Oklch` foreground and an `Oklab` background.
#[inline]
pub fn apca_lc_oklch(fg: Oklch, bg: Oklab) -> f32 {
    apca_lc(fg.to_oklab(), bg)
}

/// Compute both APCA `Lc` and WCAG 2.2 contrast ratio for an `Oklab` pair.
#[inline]
pub fn evaluate_contrast(fg: Oklab, bg: Oklab) -> ContrastReport {
    let fg_lin = fg.to_linear_srgb();
    let bg_lin = bg.to_linear_srgb();
    ContrastReport {
        apca_lc: apca_lc_linear_srgb(fg_lin, bg_lin),
        wcag_ratio: wcag_contrast_ratio_linear(fg_lin, bg_lin),
    }
}

#[inline]
fn meets_thresholds(candidate: Oklch, bg: Oklab, min_abs_lc: f32, min_wcag: f32) -> bool {
    let lab = candidate.to_oklab();
    if min_abs_lc > 0.0 && apca_lc(lab, bg).abs() < min_abs_lc {
        return false;
    }
    if min_wcag > 1.0 && wcag_contrast_ratio(lab, bg) < min_wcag {
        return false;
    }
    true
}

/// Binary-search lightness `L` in `[lo, hi]` moving away from `fg.l` to find the minimal
/// adjustment satisfying both `min_abs_lc` and `min_wcag`.
fn search_lightness_branch(
    fg: Oklch,
    bg: Oklab,
    min_abs_lc: f32,
    min_wcag: f32,
    darker: bool,
) -> Option<Oklch> {
    let extreme_l = if darker { 0.0_f32 } else { 1.0_f32 };
    let extreme = Oklch::new(extreme_l, fg.c, fg.h, fg.alpha);

    if meets_thresholds(extreme, bg, min_abs_lc, min_wcag) {
        let mut good = extreme_l;
        let mut bad = fg.l.clamp(0.0, 1.0);
        for _ in 0..28 {
            let mid = 0.5 * (good + bad);
            let probe = Oklch::new(mid, fg.c, fg.h, fg.alpha);
            if meets_thresholds(probe, bg, min_abs_lc, min_wcag) {
                good = mid;
            } else {
                bad = mid;
            }
        }
        return Some(Oklch::new(good, fg.c, fg.h, fg.alpha));
    }

    // Near L=0 or L=1, high chroma can keep clamped linear sRGB out of pure black/white.
    // If keeping chroma fails at the extreme, relax chroma toward 0 at the extreme lightness.
    let achromatic_extreme = Oklch::new(extreme_l, 0.0, fg.h, fg.alpha);
    if meets_thresholds(achromatic_extreme, bg, min_abs_lc, min_wcag) {
        let mut good_c = 0.0_f32;
        let mut bad_c = fg.c;
        for _ in 0..24 {
            let mid_c = 0.5 * (good_c + bad_c);
            let probe = Oklch::new(extreme_l, mid_c, fg.h, fg.alpha);
            if meets_thresholds(probe, bg, min_abs_lc, min_wcag) {
                good_c = mid_c;
            } else {
                bad_c = mid_c;
            }
        }
        return Some(Oklch::new(extreme_l, good_c, fg.h, fg.alpha));
    }

    None
}

/// Adjust OKLCH lightness `L` (and, only if needed at gamut extremes, chroma `C`) so that
/// `fg` satisfies both `|APCA Lc| >= min_abs_lc` and `WCAG >= min_wcag` against `bg`.
///
/// Preserves the original color untouched when thresholds are already met, and chooses
/// whichever lightness polarity requires the smallest perceptual shift `|L_out - fg.l|`.
pub fn auto_contrast_combined_oklch(
    fg: Oklch,
    bg: Oklab,
    min_abs_lc: f32,
    min_wcag: f32,
) -> Oklch {
    let clamped = Oklch::new(fg.l.clamp(0.0, 1.0), fg.c.max(0.0), fg.h, fg.alpha);
    if (min_abs_lc <= 0.0 && min_wcag <= 1.0)
        || meets_thresholds(clamped, bg, min_abs_lc, min_wcag)
    {
        return clamped;
    }

    let dark_candidate = search_lightness_branch(clamped, bg, min_abs_lc, min_wcag, true);
    let light_candidate = search_lightness_branch(clamped, bg, min_abs_lc, min_wcag, false);

    match (dark_candidate, light_candidate) {
        (Some(d), Some(l)) => {
            if (d.l - clamped.l).abs() <= (l.l - clamped.l).abs() {
                d
            } else {
                l
            }
        }
        (Some(d), None) => d,
        (None, Some(l)) => l,
        (None, None) => {
            // Unreachable threshold (e.g., mid-gray background): return higher-contrast pole.
            let black = Oklch::new(0.0, 0.0, clamped.h, clamped.alpha);
            let white = Oklch::new(1.0, 0.0, clamped.h, clamped.alpha);
            let lc_black = apca_lc_oklch(black, bg).abs();
            let lc_white = apca_lc_oklch(white, bg).abs();
            if lc_black >= lc_white {
                black
            } else {
                white
            }
        }
    }
}

/// Adjust OKLCH lightness `L` so that `|apca_lc(out, bg)| >= min_abs_lc` while preserving
/// hue and chroma wherever sRGB gamut allows.
#[inline]
pub fn auto_contrast_oklch(fg: Oklch, bg: Oklab, min_abs_lc: f32) -> Oklch {
    auto_contrast_combined_oklch(fg, bg, min_abs_lc, 1.0)
}

/// Adjust OKLCH lightness `L` so that `wcag_contrast_ratio(out, bg) >= min_wcag_ratio`.
#[inline]
pub fn auto_contrast_wcag_oklch(fg: Oklch, bg: Oklab, min_wcag_ratio: f32) -> Oklch {
    auto_contrast_combined_oklch(fg, bg, 0.0, min_wcag_ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn srgb_u8(r: u8, g: u8, b: u8) -> Oklab {
        LinearSrgb::from_srgb_u8(r, g, b, 255).to_oklab()
    }

    #[test]
    fn wcag_reference_pairs() {
        let black = srgb_u8(0, 0, 0);
        let white = srgb_u8(255, 255, 255);

        let bw = wcag_contrast_ratio(black, white);
        assert!((bw - 21.0).abs() < 1e-4, "black/white WCAG={bw}");
        let wb = wcag_contrast_ratio(white, black);
        assert!((wb - 21.0).abs() < 1e-4, "white/black WCAG={wb}");
        assert!((wcag_contrast_ratio(white, white) - 1.0).abs() < 1e-5);

        // #767676 on #FFFFFF is the canonical WCAG AA ~4.54:1 boundary gray.
        let aa_gray = srgb_u8(0x76, 0x76, 0x76);
        let cr = wcag_contrast_ratio(aa_gray, white);
        assert!((cr - 4.54).abs() < 0.05, "expected ~4.54:1, got {cr}");
    }

    #[test]
    fn apca_reference_pairs() {
        let black = srgb_u8(0, 0, 0);
        let white = srgb_u8(255, 255, 255);

        // SA98G canonical extremes: +106.04 (BoW) and -107.88 (WoB).
        let bow = apca_lc(black, white);
        assert!((bow - 106.04).abs() < 0.2, "BoW Lc={bow}");

        let wob = apca_lc(white, black);
        assert!((wob + 107.88).abs() < 0.2, "WoB Lc={wob}");

        // Identical colors must yield 0.0.
        assert_eq!(apca_lc(white, white), 0.0);

        // #888888 on #FFFFFF -> ~ +63.1 Lc.
        let mid_gray = srgb_u8(0x88, 0x88, 0x88);
        let lc_mid = apca_lc(mid_gray, white);
        assert!((lc_mid - 63.1).abs() < 0.5, "#888 on #FFF Lc={lc_mid}");

        // #767676 on #FFFFFF -> ~ +72.0 Lc.
        let aa_gray = srgb_u8(0x76, 0x76, 0x76);
        let lc_aa = apca_lc(aa_gray, white);
        assert!((lc_aa - 72.0).abs() < 0.6, "#767676 on #FFF Lc={lc_aa}");
    }

    #[test]
    fn auto_contrast_solver_preserves_hue_and_hits_targets() {
        let dark_bg = Oklch::new(0.18, 0.012, 260.0, 1.0).to_oklab();
        let low_contrast_blue = Oklch::new(0.35, 0.14, 250.0, 1.0);

        let fixed = auto_contrast_oklch(low_contrast_blue, dark_bg, 60.0);
        assert!(
            apca_lc_oklch(fixed, dark_bg).abs() >= 60.0 - 1e-3,
            "fixed Lc={}",
            apca_lc_oklch(fixed, dark_bg)
        );
        assert!((fixed.h - 250.0).abs() < 1e-3);
        assert!((fixed.c - 0.14).abs() < 1e-3);
        assert!(fixed.l > low_contrast_blue.l);

        // Combined APCA + WCAG AA solver
        let fixed_both = auto_contrast_combined_oklch(low_contrast_blue, dark_bg, 60.0, 4.5);
        let report = evaluate_contrast(fixed_both.to_oklab(), dark_bg);
        assert!(report.apca_lc.abs() >= 60.0 - 1e-3);
        assert!(report.wcag_ratio >= 4.5 - 1e-3);

        // Already compliant color stays unchanged
        let bright_text = Oklch::new(0.95, 0.01, 260.0, 1.0);
        let unchanged = auto_contrast_oklch(bright_text, dark_bg, 75.0);
        assert!((unchanged.l - bright_text.l).abs() < 1e-6);

        // Light background shifts dark
        let light_bg = Oklch::new(0.97, 0.004, 260.0, 1.0).to_oklab();
        let pale_teal = Oklch::new(0.80, 0.10, 180.0, 1.0);
        let fixed_light = auto_contrast_combined_oklch(pale_teal, light_bg, 60.0, 4.5);
        let report_light = evaluate_contrast(fixed_light.to_oklab(), light_bg);
        assert!(report_light.apca_lc.abs() >= 60.0 - 1e-3);
        assert!(report_light.wcag_ratio >= 4.5 - 1e-3);
        assert!(fixed_light.l < pale_teal.l);
    }
}
