//! Perceptual color spaces (OKLab / OKLCH) and linear RGB conversions (sRGB / Display P3).
//!
//! All internal MorphCore color storage and interpolation runs in OKLab / OKLCH,
//! converting to linear sRGB or Display P3 only at final output.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec3};

const ACHROMATIC_CHROMA_EPS: f32 = 1e-6;

/// Linear sRGB -> Display P3 conversion matrix (D65, CSS Color 4).
const LIN_SRGB_TO_P3: Mat3 = Mat3::from_cols_array(&[
    0.822_461_97, 0.033_194_20, 0.017_082_63, // col 0
    0.177_538_03, 0.966_805_80, 0.072_397_44, // col 1
    0.0,          0.0,          0.910_519_93, // col 2
]);

/// Display P3 -> Linear sRGB conversion matrix (D65, CSS Color 4).
const LIN_P3_TO_SRGB: Mat3 = Mat3::from_cols_array(&[
     1.224_940_18, -0.042_056_95, -0.019_637_55, // col 0
    -0.224_940_18,  1.042_056_95, -0.078_636_05, // col 1
     0.0,           0.0,           1.098_273_60, // col 2
]);

/// Perceptually uniform OKLab color (`[L, a, b, alpha]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Oklab {
    /// Perceived lightness in `[0.0, 1.0]` (black = 0, white = 1).
    pub l: f32,
    /// Green-red opponent axis.
    pub a: f32,
    /// Blue-yellow opponent axis.
    pub b: f32,
    /// Opacity in `[0.0, 1.0]`.
    pub alpha: f32,
}

impl Default for Oklab {
    #[inline]
    fn default() -> Self {
        Self {
            l: 0.0,
            a: 0.0,
            b: 0.0,
            alpha: 1.0,
        }
    }
}

/// Cylindrical perceptual OKLCH color (`[L, C, h_deg, alpha]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Oklch {
    /// Perceived lightness in `[0.0, 1.0]`.
    pub l: f32,
    /// Chroma (saturation), `>= 0.0`.
    pub c: f32,
    /// Hue angle in degrees `[0.0, 360.0)`.
    pub h: f32,
    /// Opacity in `[0.0, 1.0]`.
    pub alpha: f32,
}

impl Default for Oklch {
    #[inline]
    fn default() -> Self {
        Self {
            l: 0.0,
            c: 0.0,
            h: 0.0,
            alpha: 1.0,
        }
    }
}

/// Linear-light sRGB color (`[r, g, b, alpha]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct LinearSrgb {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub alpha: f32,
}

impl Default for LinearSrgb {
    #[inline]
    fn default() -> Self {
        Self {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            alpha: 1.0,
        }
    }
}

/// Linear-light Display P3 color (`[r, g, b, alpha]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DisplayP3 {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub alpha: f32,
}

impl Default for DisplayP3 {
    #[inline]
    fn default() -> Self {
        Self {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            alpha: 1.0,
        }
    }
}

/// Converts a single gamma-encoded sRGB channel `[0, 1]` to linear light.
#[inline]
pub fn srgb_to_linear_channel(u: f32) -> f32 {
    if u <= 0.04045 {
        u / 12.92
    } else {
        ((u + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a single linear-light sRGB channel to gamma-encoded sRGB `[0, 1]`.
#[inline]
pub fn linear_to_srgb_channel(l: f32) -> f32 {
    let c = l.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Shortest-arc angular interpolation between two hues in degrees `[0, 360)`.
#[inline]
pub fn lerp_hue_deg(h0: f32, h1: f32, t: f32) -> f32 {
    let a = h0.rem_euclid(360.0);
    let b = h1.rem_euclid(360.0);
    let mut diff = (b - a).rem_euclid(360.0);
    if diff > 180.0 {
        diff -= 360.0;
    }
    (a + diff * t).rem_euclid(360.0)
}

impl Oklab {
    pub const TRANSPARENT: Self = Self::new(0.0, 0.0, 0.0, 0.0);
    pub const BLACK: Self = Self::new(0.0, 0.0, 0.0, 1.0);
    pub const WHITE: Self = Self::new(1.0, 0.0, 0.0, 1.0);

    #[inline]
    pub const fn new(l: f32, a: f32, b: f32, alpha: f32) -> Self {
        Self { l, a, b, alpha }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.l, self.a, self.b, self.alpha]
    }

    #[inline]
    pub const fn from_array(v: [f32; 4]) -> Self {
        Self {
            l: v[0],
            a: v[1],
            b: v[2],
            alpha: v[3],
        }
    }

    /// Linearly interpolates two colors in OKLab space.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            l: self.l + (other.l - self.l) * t,
            a: self.a + (other.a - self.a) * t,
            b: self.b + (other.b - self.b) * t,
            alpha: self.alpha + (other.alpha - self.alpha) * t,
        }
    }

    #[inline]
    pub fn to_oklch(self) -> Oklch {
        let c = self.a.hypot(self.b);
        let h = if c < ACHROMATIC_CHROMA_EPS {
            0.0
        } else {
            self.b.atan2(self.a).to_degrees().rem_euclid(360.0)
        };
        Oklch {
            l: self.l,
            c,
            h,
            alpha: self.alpha,
        }
    }

    /// Exact Björn Ottosson OKLab -> Linear sRGB transformation.
    #[inline]
    pub fn to_linear_srgb(self) -> LinearSrgb {
        let l_ = self.l + 0.396_337_78 * self.a + 0.215_803_76 * self.b;
        let m_ = self.l - 0.105_561_35 * self.a - 0.063_854_17 * self.b;
        let s_ = self.l - 0.089_484_18 * self.a - 1.291_485_55 * self.b;

        let l = l_ * l_ * l_;
        let m = m_ * m_ * m_;
        let s = s_ * s_ * s_;

        LinearSrgb {
            r:  4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_93 * s,
            g: -1.268_438_0 * l + 2.609_757_4 * m - 0.341_319_40 * s,
            b: -0.004_196_09 * l - 0.703_418_6 * m + 1.707_614_70 * s,
            alpha: self.alpha,
        }
    }

    #[inline]
    pub fn to_display_p3(self) -> DisplayP3 {
        self.to_linear_srgb().to_display_p3()
    }
}

impl Oklch {
    #[inline]
    pub const fn new(l: f32, c: f32, h: f32, alpha: f32) -> Self {
        Self { l, c, h, alpha }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.l, self.c, self.h, self.alpha]
    }

    #[inline]
    pub fn to_oklab(self) -> Oklab {
        let rad = self.h.to_radians();
        Oklab {
            l: self.l,
            a: self.c * rad.cos(),
            b: self.c * rad.sin(),
            alpha: self.alpha,
        }
    }

    #[inline]
    pub fn to_linear_srgb(self) -> LinearSrgb {
        self.to_oklab().to_linear_srgb()
    }

    #[inline]
    pub fn to_display_p3(self) -> DisplayP3 {
        self.to_oklab().to_display_p3()
    }

    /// Perceptual interpolation in OKLCH using shortest-arc hue blending.
    ///
    /// Preserves the chromatic endpoint's hue when the other endpoint is achromatic
    /// (`c < 1e-6`), eliminating hue swings when fading to or from grayscale.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let l = self.l + (other.l - self.l) * t;
        let c = self.c + (other.c - self.c) * t;
        let alpha = self.alpha + (other.alpha - self.alpha) * t;

        let h = match (self.c < ACHROMATIC_CHROMA_EPS, other.c < ACHROMATIC_CHROMA_EPS) {
            (true, true) => 0.0,
            (true, false) => other.h.rem_euclid(360.0),
            (false, true) => self.h.rem_euclid(360.0),
            (false, false) => lerp_hue_deg(self.h, other.h, t),
        };

        Self { l, c, h, alpha }
    }
}

impl LinearSrgb {
    #[inline]
    pub const fn new(r: f32, g: f32, b: f32, alpha: f32) -> Self {
        Self { r, g, b, alpha }
    }

    /// Creates a `LinearSrgb` from 8-bit gamma-encoded sRGB channels `[0..=255]`.
    #[inline]
    pub fn from_srgb_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: srgb_to_linear_channel(r as f32 / 255.0),
            g: srgb_to_linear_channel(g as f32 / 255.0),
            b: srgb_to_linear_channel(b as f32 / 255.0),
            alpha: a as f32 / 255.0,
        }
    }

    /// Converts back to 8-bit gamma-encoded sRGB channels `[0..=255]`.
    #[inline]
    pub fn to_srgb_u8(self) -> [u8; 4] {
        let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [
            to_u8(linear_to_srgb_channel(self.r)),
            to_u8(linear_to_srgb_channel(self.g)),
            to_u8(linear_to_srgb_channel(self.b)),
            to_u8(self.alpha),
        ]
    }

    /// Exact Björn Ottosson Linear sRGB -> OKLab transformation.
    #[inline]
    pub fn to_oklab(self) -> Oklab {
        let l = 0.412_221_47 * self.r + 0.536_332_54 * self.g + 0.051_445_99 * self.b;
        let m = 0.211_903_50 * self.r + 0.680_699_55 * self.g + 0.107_396_96 * self.b;
        let s = 0.088_302_46 * self.r + 0.281_718_84 * self.g + 0.629_978_70 * self.b;

        let l_ = l.cbrt();
        let m_ = m.cbrt();
        let s_ = s.cbrt();

        Oklab {
            l: 0.210_454_26 * l_ + 0.793_617_79 * m_ - 0.004_072_05 * s_,
            a: 1.977_998_50 * l_ - 2.428_592_21 * m_ + 0.450_593_71 * s_,
            b: 0.025_904_04 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
            alpha: self.alpha,
        }
    }

    #[inline]
    pub fn to_oklch(self) -> Oklch {
        self.to_oklab().to_oklch()
    }

    #[inline]
    pub fn to_display_p3(self) -> DisplayP3 {
        let v = LIN_SRGB_TO_P3 * Vec3::new(self.r, self.g, self.b);
        DisplayP3 {
            r: v.x,
            g: v.y,
            b: v.z,
            alpha: self.alpha,
        }
    }
}

impl DisplayP3 {
    #[inline]
    pub const fn new(r: f32, g: f32, b: f32, alpha: f32) -> Self {
        Self { r, g, b, alpha }
    }

    #[inline]
    pub fn to_linear_srgb(self) -> LinearSrgb {
        let v = LIN_P3_TO_SRGB * Vec3::new(self.r, self.g, self.b);
        LinearSrgb {
            r: v.x,
            g: v.y,
            b: v.z,
            alpha: self.alpha,
        }
    }

    #[inline]
    pub fn to_oklab(self) -> Oklab {
        self.to_linear_srgb().to_oklab()
    }

    #[inline]
    pub fn to_oklch(self) -> Oklch {
        self.to_linear_srgb().to_oklch()
    }
}

impl From<Oklab> for Oklch {
    #[inline]
    fn from(c: Oklab) -> Self {
        c.to_oklch()
    }
}

impl From<Oklch> for Oklab {
    #[inline]
    fn from(c: Oklch) -> Self {
        c.to_oklab()
    }
}

impl From<LinearSrgb> for Oklab {
    #[inline]
    fn from(c: LinearSrgb) -> Self {
        c.to_oklab()
    }
}

impl From<Oklab> for LinearSrgb {
    #[inline]
    fn from(c: Oklab) -> Self {
        c.to_linear_srgb()
    }
}

impl From<LinearSrgb> for Oklch {
    #[inline]
    fn from(c: LinearSrgb) -> Self {
        c.to_oklch()
    }
}

impl From<Oklch> for LinearSrgb {
    #[inline]
    fn from(c: Oklch) -> Self {
        c.to_linear_srgb()
    }
}

impl From<LinearSrgb> for DisplayP3 {
    #[inline]
    fn from(c: LinearSrgb) -> Self {
        c.to_display_p3()
    }
}

impl From<DisplayP3> for LinearSrgb {
    #[inline]
    fn from(c: DisplayP3) -> Self {
        c.to_linear_srgb()
    }
}

impl From<DisplayP3> for Oklab {
    #[inline]
    fn from(c: DisplayP3) -> Self {
        c.to_oklab()
    }
}

impl From<Oklab> for DisplayP3 {
    #[inline]
    fn from(c: Oklab) -> Self {
        c.to_display_p3()
    }
}

impl From<DisplayP3> for Oklch {
    #[inline]
    fn from(c: DisplayP3) -> Self {
        c.to_oklch()
    }
}

impl From<Oklch> for DisplayP3 {
    #[inline]
    fn from(c: Oklch) -> Self {
        c.to_display_p3()
    }
}

impl From<[f32; 4]> for Oklab {
    #[inline]
    fn from(v: [f32; 4]) -> Self {
        Self::from_array(v)
    }
}

impl From<Oklab> for [f32; 4] {
    #[inline]
    fn from(c: Oklab) -> Self {
        c.to_array()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f32, b: f32, eps: f32) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ~= {b} (diff = {}, eps = {eps})",
            (a - b).abs()
        );
    }

    #[test]
    fn oklab_linear_srgb_roundtrip() {
        let samples = [
            LinearSrgb::new(0.0, 0.0, 0.0, 1.0),
            LinearSrgb::new(1.0, 1.0, 1.0, 1.0),
            LinearSrgb::new(1.0, 0.0, 0.0, 0.75),
            LinearSrgb::new(0.0, 1.0, 0.0, 0.5),
            LinearSrgb::new(0.0, 0.0, 1.0, 0.25),
            LinearSrgb::new(0.21, 0.54, 0.87, 0.9),
        ];

        for s in samples {
            let lab = s.to_oklab();
            let back = lab.to_linear_srgb();
            assert_close(back.r, s.r, 1e-5);
            assert_close(back.g, s.g, 1e-5);
            assert_close(back.b, s.b, 1e-5);
            assert_close(back.alpha, s.alpha, 1e-6);

            let lch = lab.to_oklch();
            let lab2 = lch.to_oklab();
            assert_close(lab2.l, lab.l, 1e-5);
            assert_close(lab2.a, lab.a, 1e-5);
            assert_close(lab2.b, lab.b, 1e-5);
        }

        // Known reference values: white = (1, 0, 0), black = (0, 0, 0).
        let white_lab = LinearSrgb::new(1.0, 1.0, 1.0, 1.0).to_oklab();
        assert_close(white_lab.l, 1.0, 1e-5);
        assert_close(white_lab.a, 0.0, 1e-5);
        assert_close(white_lab.b, 0.0, 1e-5);
    }

    #[test]
    fn display_p3_roundtrip_and_oklab() {
        let p3_red = DisplayP3::new(1.0, 0.0, 0.0, 1.0);
        let srgb = p3_red.to_linear_srgb();
        // P3 red is outside sRGB gamut (r > 1, g < 0).
        assert!(srgb.r > 1.0);
        assert!(srgb.g < 0.0);

        let back = srgb.to_display_p3();
        assert_close(back.r, p3_red.r, 1e-5);
        assert_close(back.g, p3_red.g, 1e-5);
        assert_close(back.b, p3_red.b, 1e-5);

        let via_oklab = p3_red.to_oklab().to_display_p3();
        assert_close(via_oklab.r, p3_red.r, 1e-5);
        assert_close(via_oklab.g, p3_red.g, 1e-5);
        assert_close(via_oklab.b, p3_red.b, 1e-5);
    }

    #[test]
    fn oklch_shortest_arc_hue_wrap() {
        let a = Oklch::new(0.7, 0.15, 350.0, 1.0);
        let b = Oklch::new(0.7, 0.15, 10.0, 1.0);

        let mid = a.lerp(b, 0.5);
        assert_close(mid.h, 0.0, 1e-4);
        assert_close(mid.c, 0.15, 1e-6);

        let quarter = a.lerp(b, 0.25);
        assert_close(quarter.h, 355.0, 1e-4);

        // Reverse direction: 10 -> 350 should pass through 0, not 180.
        let rev_mid = b.lerp(a, 0.5);
        assert_close(rev_mid.h, 0.0, 1e-4);

        // Achromatic endpoint preserves chromatic hue.
        let gray = Oklch::new(0.2, 0.0, 0.0, 1.0);
        let blue = Oklch::new(0.6, 0.18, 250.0, 1.0);
        let fade = gray.lerp(blue, 0.5);
        assert_close(fade.h, 250.0, 1e-5);
    }
}
