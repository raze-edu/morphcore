//! Semantic color tokens (`TokenId`), 256-slot `ThemePalette`, and calibrated OKLCH themes.

use bytemuck::{Pod, Zeroable};
use morphcore_core::color::{Oklab, Oklch};

use crate::contrast::{
    auto_contrast_combined_oklch, evaluate_contrast, ContrastReport, APCA_MIN_BODY_LC,
    APCA_MIN_PREFERRED_LC, WCAG_AA_NORMAL,
};
use crate::ubo::ThemeUbo;

/// Total number of semantic color token slots in a [`ThemePalette`] and [`ThemeUbo`].
pub const THEME_TOKEN_COUNT: usize = 256;

/// Semantic color token identifier (`u16` index into the 256-slot [`ThemeUbo`]).
///
/// Indices `0..=7` match the GPU fallback layout (`SurfacePrimary`, `SurfaceSecondary`,
/// `AccentPrimary`, `AccentHover`, `TextPrimary`, `TextSecondary`, `Danger`, `Success`),
/// `8..=22` cover extended UI semantics, and `23..=255` are available via [`TokenId::custom`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
pub struct TokenId(pub u16);

/// Alias matching specification examples (`Token::SurfacePrimary`, etc.).
pub type Token = TokenId;

impl Default for TokenId {
    #[inline]
    fn default() -> Self {
        Self::SurfacePrimary
    }
}

#[allow(non_upper_case_globals)]
impl TokenId {
    pub const MAX_SLOTS: usize = THEME_TOKEN_COUNT;

    // --- Core slots (0..=7 aligned with GPU shader defaults) ---
    pub const SurfacePrimary: Self = Self(0);
    pub const SurfaceSecondary: Self = Self(1);
    pub const AccentPrimary: Self = Self(2);
    pub const AccentHover: Self = Self(3);
    pub const TextPrimary: Self = Self(4);
    pub const TextSecondary: Self = Self(5);
    pub const Danger: Self = Self(6);
    pub const Success: Self = Self(7);

    // --- Extended semantic slots (8..=22) ---
    pub const SurfaceElevated: Self = Self(8);
    pub const AccentPressed: Self = Self(9);
    pub const TextOnAccent: Self = Self(10);
    pub const BorderSubtle: Self = Self(11);
    pub const BorderStrong: Self = Self(12);
    pub const FocusRing: Self = Self(13);
    pub const Warning: Self = Self(14);
    pub const Info: Self = Self(15);
    pub const Shadow: Self = Self(16);
    pub const OverlayScrim: Self = Self(17);
    pub const SurfaceSunken: Self = Self(18);
    pub const AccentSubtle: Self = Self(19);
    pub const TextMuted: Self = Self(20);
    pub const SelectionBg: Self = Self(21);
    pub const SelectionText: Self = Self(22);

    /// Construct a [`TokenId`] if `raw < 256`.
    #[inline]
    pub const fn new(raw: u16) -> Option<Self> {
        if (raw as usize) < THEME_TOKEN_COUNT {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Construct a custom token slot in `0..=255`.
    #[inline]
    pub const fn custom(slot: u8) -> Self {
        Self(slot as u16)
    }

    /// Raw `u16` token index (`0..256`).
    #[inline]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    /// Array index clamped to `0..256`.
    #[inline]
    pub const fn index(self) -> usize {
        let idx = self.0 as usize;
        if idx < THEME_TOKEN_COUNT {
            idx
        } else {
            THEME_TOKEN_COUNT - 1
        }
    }
}

impl From<TokenId> for u16 {
    #[inline]
    fn from(id: TokenId) -> Self {
        id.0
    }
}

/// Per-token contrast metadata controlling automated legibility enforcement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenMeta {
    /// When `true`, [`ThemePalette::enforce_auto_contrast`] adjusts OKLCH lightness `L`
    /// against `background_pair` to meet `min_apca_lc` (and WCAG AA when `min_apca_lc >= 60`).
    pub auto_contrast: bool,
    /// Optional semantic background token against which contrast is validated/enforced.
    pub background_pair: Option<TokenId>,
    /// Minimum required APCA `|Lc|` contrast against `background_pair`.
    pub min_apca_lc: f32,
}

impl TokenMeta {
    pub const NONE: Self = Self {
        auto_contrast: false,
        background_pair: None,
        min_apca_lc: 0.0,
    };

    #[inline]
    pub const fn new(auto_contrast: bool, background_pair: Option<TokenId>, min_apca_lc: f32) -> Self {
        Self {
            auto_contrast,
            background_pair,
            min_apca_lc,
        }
    }
}

impl Default for TokenMeta {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

/// 256-slot semantic OKLab color palette with per-token contrast metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThemePalette {
    /// OKLab `[L, a, b, alpha]` token slots uploaded directly into [`ThemeUbo`].
    pub slots: [[f32; 4]; THEME_TOKEN_COUNT],
    /// Per-token contrast enforcement rules.
    pub meta: [TokenMeta; THEME_TOKEN_COUNT],
}

impl Default for ThemePalette {
    #[inline]
    fn default() -> Self {
        DARK_OKLCH
    }
}

impl ThemePalette {
    /// Create a zeroed transparent palette with no contrast constraints.
    pub const fn new_empty() -> Self {
        Self {
            slots: [[0.0, 0.0, 0.0, 1.0]; THEME_TOKEN_COUNT],
            meta: [TokenMeta::NONE; THEME_TOKEN_COUNT],
        }
    }

    /// Return the built-in calibrated dark theme (`DARK_OKLCH`).
    #[inline]
    pub const fn dark_oklch() -> Self {
        DARK_OKLCH
    }

    /// Return the built-in calibrated light theme (`LIGHT_OKLCH`).
    #[inline]
    pub const fn light_oklch() -> Self {
        LIGHT_OKLCH
    }

    /// Return the built-in high-contrast accessibility theme (`HIGH_CONTRAST`).
    #[inline]
    pub const fn high_contrast() -> Self {
        HIGH_CONTRAST
    }

    /// Read a token as [`Oklab`].
    #[inline]
    pub const fn get(&self, id: TokenId) -> Oklab {
        Oklab::from_array(self.slots[id.index()])
    }

    /// Read a token converted to cylindrical [`Oklch`].
    #[inline]
    pub fn get_oklch(&self, id: TokenId) -> Oklch {
        self.get(id).to_oklch()
    }

    /// Set a token from any color convertible to [`Oklab`].
    #[inline]
    pub fn set(&mut self, id: TokenId, color: impl Into<Oklab>) {
        self.slots[id.index()] = color.into().to_array();
    }

    /// Set a token from [`Oklch`].
    #[inline]
    pub fn set_oklch(&mut self, id: TokenId, color: Oklch) {
        self.slots[id.index()] = color.to_oklab().to_array();
    }

    /// Read per-token contrast metadata.
    #[inline]
    pub const fn token_meta(&self, id: TokenId) -> TokenMeta {
        self.meta[id.index()]
    }

    /// Set per-token contrast metadata.
    #[inline]
    pub fn set_meta(&mut self, id: TokenId, meta: TokenMeta) {
        self.meta[id.index()] = meta;
    }

    /// Copy the 256 OKLab slots into a new 4KB [`ThemeUbo`].
    #[inline]
    pub const fn to_ubo(&self) -> ThemeUbo {
        ThemeUbo { tokens: self.slots }
    }

    /// Copy the 256 OKLab slots into an existing [`ThemeUbo`] in-place (zero allocations).
    #[inline]
    pub fn write_ubo(&self, out: &mut ThemeUbo) {
        out.tokens = self.slots;
    }

    /// Evaluate APCA `Lc` and WCAG 2.2 contrast ratio for `(fg_id, bg_id)`.
    #[inline]
    pub fn contrast_report(&self, fg_id: TokenId, bg_id: TokenId) -> ContrastReport {
        evaluate_contrast(self.get(fg_id), self.get(bg_id))
    }

    /// Enforce contrast on every slot with `auto_contrast == true` and `background_pair.is_some()`.
    ///
    /// Adjusts OKLCH lightness `L` to guarantee `|APCA Lc| >= min_apca_lc` (and WCAG AA
    /// `>= 4.5:1` whenever `min_apca_lc >= 60.0`) against the resolved background token.
    pub fn enforce_auto_contrast(&mut self) {
        // Two passes handle chained pairs (e.g. SurfacePrimary -> AccentPrimary -> TextOnAccent).
        for _ in 0..2 {
            for i in 0..THEME_TOKEN_COUNT {
                let meta = self.meta[i];
                if !meta.auto_contrast {
                    continue;
                }
                let Some(bg_id) = meta.background_pair else {
                    continue;
                };
                if bg_id.index() == i {
                    continue;
                }
                let bg = self.get(bg_id);
                let fg_lch = Oklab::from_array(self.slots[i]).to_oklch();
                let target_lc = if meta.min_apca_lc > 0.0 {
                    meta.min_apca_lc
                } else {
                    APCA_MIN_BODY_LC
                };
                let min_wcag = if target_lc >= APCA_MIN_BODY_LC {
                    WCAG_AA_NORMAL
                } else {
                    1.0
                };
                let fixed = auto_contrast_combined_oklch(fg_lch, bg, target_lc, min_wcag);
                self.slots[i] = fixed.to_oklab().to_array();
            }
        }
    }
}

// --- Const-time OKLCH -> OKLab conversion for zero-overhead static palettes ---

#[inline]
const fn sin_cos_deg_f64(deg: f64) -> (f64, f64) {
    const PI: f64 = std::f64::consts::PI;
    const TWO_PI: f64 = 2.0 * PI;
    const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;
    const FRAC_PI_4: f64 = std::f64::consts::FRAC_PI_4;

    let mut rad = (deg * PI / 180.0) % TWO_PI;
    if rad < 0.0 {
        rad += TWO_PI;
    }

    // Reduce to [0, PI/2] quadrant
    let quadrant = (rad / FRAC_PI_2) as u32;
    let q_rad = rad - (quadrant as f64) * FRAC_PI_2;

    // Evaluate sin/cos on [0, PI/4] via Taylor series (x^13 error < 1e-13)
    const fn poly_sin(x: f64) -> f64 {
        let x2 = x * x;
        x * (1.0
            - x2 / 6.0
                * (1.0
                    - x2 / 20.0
                        * (1.0 - x2 / 42.0 * (1.0 - x2 / 72.0 * (1.0 - x2 / 110.0 * (1.0 - x2 / 156.0))))))
    }
    const fn poly_cos(x: f64) -> f64 {
        let x2 = x * x;
        1.0 - x2 / 2.0
            * (1.0
                - x2 / 12.0
                    * (1.0 - x2 / 30.0 * (1.0 - x2 / 56.0 * (1.0 - x2 / 90.0 * (1.0 - x2 / 132.0)))))
    }

    let (s_q, c_q) = if q_rad <= FRAC_PI_4 {
        (poly_sin(q_rad), poly_cos(q_rad))
    } else {
        let comp = FRAC_PI_2 - q_rad;
        (poly_cos(comp), poly_sin(comp))
    };

    match quadrant {
        0 => (s_q, c_q),
        1 => (c_q, -s_q),
        2 => (-s_q, -c_q),
        _ => (-c_q, s_q),
    }
}

#[inline]
const fn oklch_const(l: f32, c: f32, h_deg: f32, alpha: f32) -> [f32; 4] {
    let (s, co) = sin_cos_deg_f64(h_deg as f64);
    let c64 = c as f64;
    [l, (c64 * co) as f32, (c64 * s) as f32, alpha]
}

const fn build_palette(entries: &[(TokenId, [f32; 4], TokenMeta)], fallback: [f32; 4]) -> ThemePalette {
    let mut slots = [fallback; THEME_TOKEN_COUNT];
    let mut meta = [TokenMeta::NONE; THEME_TOKEN_COUNT];
    let mut i = 0;
    while i < entries.len() {
        let (id, color, m) = entries[i];
        let idx = id.index();
        slots[idx] = color;
        meta[idx] = m;
        i += 1;
    }
    ThemePalette { slots, meta }
}

/// Calibrated dark-mode OKLCH palette (APCA & WCAG 2.2 AA compliant).
pub const DARK_OKLCH: ThemePalette = build_palette(
    &[
        (TokenId::SurfacePrimary,   oklch_const(0.18, 0.012, 260.0, 1.0), TokenMeta::NONE),
        (TokenId::SurfaceSecondary, oklch_const(0.24, 0.014, 260.0, 1.0), TokenMeta::NONE),
        (TokenId::SurfaceElevated,  oklch_const(0.29, 0.015, 260.0, 1.0), TokenMeta::NONE),
        (TokenId::SurfaceSunken,    oklch_const(0.14, 0.010, 260.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentPrimary,    oklch_const(0.52, 0.185, 255.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentHover,      oklch_const(0.58, 0.175, 255.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentPressed,    oklch_const(0.46, 0.190, 255.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentSubtle,     oklch_const(0.28, 0.065, 255.0, 1.0), TokenMeta::NONE),
        (
            TokenId::TextPrimary,
            oklch_const(0.96, 0.005, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_PREFERRED_LC),
        ),
        (
            TokenId::TextSecondary,
            oklch_const(0.78, 0.012, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::TextMuted,
            oklch_const(0.66, 0.012, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 45.0),
        ),
        (
            TokenId::TextOnAccent,
            oklch_const(0.99, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::AccentPrimary), APCA_MIN_PREFERRED_LC),
        ),
        (
            TokenId::Danger,
            oklch_const(0.80, 0.135, 25.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::Success,
            oklch_const(0.78, 0.160, 150.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::Warning,
            oklch_const(0.84, 0.155, 80.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::Info,
            oklch_const(0.76, 0.140, 235.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (TokenId::BorderSubtle,     oklch_const(0.32, 0.012, 260.0, 1.0), TokenMeta::NONE),
        (
            TokenId::BorderStrong,
            oklch_const(0.56, 0.015, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 30.0),
        ),
        (
            TokenId::FocusRing,
            oklch_const(0.80, 0.150, 240.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (TokenId::Shadow,           oklch_const(0.05, 0.005, 260.0, 0.60), TokenMeta::NONE),
        (TokenId::OverlayScrim,     oklch_const(0.08, 0.008, 260.0, 0.72), TokenMeta::NONE),
        (TokenId::SelectionBg,      oklch_const(0.42, 0.140, 255.0, 1.0), TokenMeta::NONE),
        (
            TokenId::SelectionText,
            oklch_const(0.98, 0.004, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SelectionBg), APCA_MIN_PREFERRED_LC),
        ),
    ],
    oklch_const(0.55, 0.0, 0.0, 1.0),
);

/// Calibrated light-mode OKLCH palette (APCA & WCAG 2.2 AA compliant).
pub const LIGHT_OKLCH: ThemePalette = build_palette(
    &[
        (TokenId::SurfacePrimary,   oklch_const(0.98, 0.004, 260.0, 1.0), TokenMeta::NONE),
        (TokenId::SurfaceSecondary, oklch_const(0.94, 0.006, 260.0, 1.0), TokenMeta::NONE),
        (TokenId::SurfaceElevated,  oklch_const(1.00, 0.000, 0.0, 1.0),   TokenMeta::NONE),
        (TokenId::SurfaceSunken,    oklch_const(0.91, 0.008, 260.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentPrimary,    oklch_const(0.50, 0.190, 255.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentHover,      oklch_const(0.44, 0.200, 255.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentPressed,    oklch_const(0.38, 0.190, 255.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentSubtle,     oklch_const(0.92, 0.035, 255.0, 1.0), TokenMeta::NONE),
        (
            TokenId::TextPrimary,
            oklch_const(0.20, 0.012, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_PREFERRED_LC),
        ),
        (
            TokenId::TextSecondary,
            oklch_const(0.46, 0.015, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::TextMuted,
            oklch_const(0.56, 0.012, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 45.0),
        ),
        (
            TokenId::TextOnAccent,
            oklch_const(0.99, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::AccentPrimary), APCA_MIN_PREFERRED_LC),
        ),
        (
            TokenId::Danger,
            oklch_const(0.50, 0.200, 25.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::Success,
            oklch_const(0.47, 0.155, 150.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::Warning,
            oklch_const(0.52, 0.150, 70.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (
            TokenId::Info,
            oklch_const(0.49, 0.165, 245.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (TokenId::BorderSubtle,     oklch_const(0.87, 0.008, 260.0, 1.0), TokenMeta::NONE),
        (
            TokenId::BorderStrong,
            oklch_const(0.64, 0.014, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 30.0),
        ),
        (
            TokenId::FocusRing,
            oklch_const(0.48, 0.200, 255.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), APCA_MIN_BODY_LC),
        ),
        (TokenId::Shadow,           oklch_const(0.20, 0.010, 260.0, 0.18), TokenMeta::NONE),
        (TokenId::OverlayScrim,     oklch_const(0.15, 0.010, 260.0, 0.45), TokenMeta::NONE),
        (TokenId::SelectionBg,      oklch_const(0.84, 0.080, 255.0, 1.0), TokenMeta::NONE),
        (
            TokenId::SelectionText,
            oklch_const(0.18, 0.015, 260.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SelectionBg), APCA_MIN_PREFERRED_LC),
        ),
    ],
    oklch_const(0.55, 0.0, 0.0, 1.0),
);

/// Calibrated accessibility high-contrast OKLCH palette (WCAG AAA & APCA `|Lc| >= 90` on text).
pub const HIGH_CONTRAST: ThemePalette = build_palette(
    &[
        (TokenId::SurfacePrimary,   oklch_const(0.04, 0.000, 0.0, 1.0),   TokenMeta::NONE),
        (TokenId::SurfaceSecondary, oklch_const(0.10, 0.000, 0.0, 1.0),   TokenMeta::NONE),
        (TokenId::SurfaceElevated,  oklch_const(0.14, 0.000, 0.0, 1.0),   TokenMeta::NONE),
        (TokenId::SurfaceSunken,    oklch_const(0.00, 0.000, 0.0, 1.0),   TokenMeta::NONE),
        (TokenId::AccentPrimary,    oklch_const(0.91, 0.155, 195.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentHover,      oklch_const(0.95, 0.120, 195.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentPressed,    oklch_const(0.85, 0.160, 195.0, 1.0), TokenMeta::NONE),
        (TokenId::AccentSubtle,     oklch_const(0.22, 0.060, 195.0, 1.0), TokenMeta::NONE),
        (
            TokenId::TextPrimary,
            oklch_const(1.00, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 95.0),
        ),
        (
            TokenId::TextSecondary,
            oklch_const(0.94, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 90.0),
        ),
        (
            TokenId::TextMuted,
            oklch_const(0.86, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 75.0),
        ),
        (
            TokenId::TextOnAccent,
            oklch_const(0.00, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::AccentPrimary), 90.0),
        ),
        (
            TokenId::Danger,
            oklch_const(0.82, 0.175, 25.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 75.0),
        ),
        (
            TokenId::Success,
            oklch_const(0.90, 0.175, 145.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 90.0),
        ),
        (
            TokenId::Warning,
            oklch_const(0.95, 0.165, 95.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 90.0),
        ),
        (
            TokenId::Info,
            oklch_const(0.90, 0.145, 210.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 85.0),
        ),
        (TokenId::BorderSubtle,     oklch_const(0.75, 0.000, 0.0, 1.0),   TokenMeta::NONE),
        (
            TokenId::BorderStrong,
            oklch_const(1.00, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 90.0),
        ),
        (
            TokenId::FocusRing,
            oklch_const(0.96, 0.165, 95.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SurfacePrimary), 90.0),
        ),
        (TokenId::Shadow,           oklch_const(0.00, 0.000, 0.0, 0.90),  TokenMeta::NONE),
        (TokenId::OverlayScrim,     oklch_const(0.00, 0.000, 0.0, 0.88),  TokenMeta::NONE),
        (TokenId::SelectionBg,      oklch_const(0.95, 0.175, 95.0, 1.0),  TokenMeta::NONE),
        (
            TokenId::SelectionText,
            oklch_const(0.00, 0.000, 0.0, 1.0),
            TokenMeta::new(true, Some(TokenId::SelectionBg), 90.0),
        ),
    ],
    oklch_const(0.90, 0.0, 0.0, 1.0),
);
