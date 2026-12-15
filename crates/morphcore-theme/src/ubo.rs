//! 4KB GPU [`ThemeUbo`] and zero-allocation 120Hz OKLCH [`ThemeTransition`] engine.

use bytemuck::{Pod, Zeroable};
use morphcore_core::color::{Oklab, Oklch};

use crate::tokens::{ThemePalette, TokenId, DARK_OKLCH, THEME_TOKEN_COUNT};

/// 4KB Semantic Theme Uniform Buffer (`array<vec4<f32>, 256>`) storing OKLab `[L, a, b, alpha]` tokens.
///
/// Uploaded directly to the GPU Uniform Buffer (`ThemeUBO`) without CPU scene-graph traversal.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ThemeUbo {
    pub tokens: [[f32; 4]; THEME_TOKEN_COUNT],
}

const _: () = assert!(std::mem::size_of::<ThemeUbo>() == 4096);
const _: () = assert!(std::mem::align_of::<ThemeUbo>() == 4);

impl Default for ThemeUbo {
    #[inline]
    fn default() -> Self {
        DARK_OKLCH.to_ubo()
    }
}

impl ThemeUbo {
    /// Build a 4KB [`ThemeUbo`] directly from a [`ThemePalette`].
    #[inline]
    pub const fn from_palette(palette: &ThemePalette) -> Self {
        palette.to_ubo()
    }

    /// Read a semantic slot as [`Oklab`].
    #[inline]
    pub const fn get(&self, id: TokenId) -> Oklab {
        Oklab::from_array(self.tokens[id.index()])
    }

    /// Overwrite a single semantic slot in-place.
    #[inline]
    pub fn set(&mut self, id: TokenId, color: impl Into<Oklab>) {
        self.tokens[id.index()] = color.into().to_array();
    }

    /// View the entire 4KB buffer as a byte slice for GPU upload.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

/// Easing curve applied to [`ThemeTransition`] normalized time `t in [0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransitionEasing {
    Linear,
    #[default]
    SmoothStep,
    EaseOutCubic,
}

impl TransitionEasing {
    #[inline]
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => t,
            Self::SmoothStep => t * t * (3.0 - 2.0 * t),
            Self::EaseOutCubic => {
                let inv = 1.0 - t;
                1.0 - inv * inv * inv
            }
        }
    }
}

/// Zero-allocation 120Hz OKLCH theme crossfade interpolator updating a [`ThemeUbo`] in-place.
///
/// Pre-converts endpoints to cylindrical OKLCH once at initialization or retargeting so every
/// frame's `advance` performs pure stack/in-place shortest-arc hue interpolation across all
/// 256 slots with zero heap allocations and zero CPU scene-graph traversal.
#[derive(Debug, Clone)]
pub struct ThemeTransition {
    from_lab: [[f32; 4]; THEME_TOKEN_COUNT],
    to_lab: [[f32; 4]; THEME_TOKEN_COUNT],
    from_lch: [Oklch; THEME_TOKEN_COUNT],
    to_lch: [Oklch; THEME_TOKEN_COUNT],
    elapsed_sec: f32,
    duration_sec: f32,
    easing: TransitionEasing,
    complete: bool,
}

impl Default for ThemeTransition {
    fn default() -> Self {
        Self::idle(&DARK_OKLCH)
    }
}

impl ThemeTransition {
    /// Default theme crossfade duration (`200 ms`).
    pub const DEFAULT_DURATION_SEC: f32 = 0.200;

    /// Start a transition from `from` to `to` over `duration_sec` seconds.
    pub fn new(from: &ThemePalette, to: &ThemePalette, duration_sec: f32) -> Self {
        let duration_sec = duration_sec.max(0.0);
        let mut from_lch = [Oklch::default(); THEME_TOKEN_COUNT];
        let mut to_lch = [Oklch::default(); THEME_TOKEN_COUNT];
        for i in 0..THEME_TOKEN_COUNT {
            from_lch[i] = Oklab::from_array(from.slots[i]).to_oklch();
            to_lch[i] = Oklab::from_array(to.slots[i]).to_oklch();
        }
        Self {
            from_lab: from.slots,
            to_lab: to.slots,
            from_lch,
            to_lch,
            elapsed_sec: 0.0,
            duration_sec,
            easing: TransitionEasing::default(),
            complete: duration_sec <= 0.0,
        }
    }

    /// Create an already-completed transition sitting at `palette`.
    pub fn idle(palette: &ThemePalette) -> Self {
        let mut lch = [Oklch::default(); THEME_TOKEN_COUNT];
        for i in 0..THEME_TOKEN_COUNT {
            lch[i] = Oklab::from_array(palette.slots[i]).to_oklch();
        }
        Self {
            from_lab: palette.slots,
            to_lab: palette.slots,
            from_lch: lch,
            to_lch: lch,
            elapsed_sec: 0.0,
            duration_sec: 0.0,
            easing: TransitionEasing::default(),
            complete: true,
        }
    }

    /// Builder-style easing override.
    #[inline]
    pub const fn with_easing(mut self, easing: TransitionEasing) -> Self {
        self.easing = easing;
        self
    }

    /// Update the easing curve.
    #[inline]
    pub fn set_easing(&mut self, easing: TransitionEasing) {
        self.easing = easing;
    }

    /// Retarget seamlessly from the current interpolated state toward `target` over `duration_sec`.
    ///
    /// Preserves mid-transition visual continuity without snapping or heap allocation.
    pub fn set_target(&mut self, target: &ThemePalette, duration_sec: f32) {
        let eased = self.eased_progress();
        if self.complete || eased >= 1.0 {
            self.from_lab = self.to_lab;
            self.from_lch = self.to_lch;
        } else if eased > 0.0 {
            for i in 0..THEME_TOKEN_COUNT {
                if self.from_lab[i] != self.to_lab[i] {
                    let cur = self.from_lch[i].lerp(self.to_lch[i], eased);
                    self.from_lch[i] = cur;
                    self.from_lab[i] = cur.to_oklab().to_array();
                }
            }
        }

        self.to_lab = target.slots;
        for i in 0..THEME_TOKEN_COUNT {
            self.to_lch[i] = Oklab::from_array(target.slots[i]).to_oklch();
        }
        self.elapsed_sec = 0.0;
        self.duration_sec = duration_sec.max(0.0);
        self.complete = self.duration_sec <= 0.0;
    }

    /// Immediately snap to `palette` (useful for `prefers-reduced-motion` or initialization).
    pub fn snap_to(&mut self, palette: &ThemePalette) {
        self.from_lab = palette.slots;
        self.to_lab = palette.slots;
        for i in 0..THEME_TOKEN_COUNT {
            let lch = Oklab::from_array(palette.slots[i]).to_oklch();
            self.from_lch[i] = lch;
            self.to_lch[i] = lch;
        }
        self.elapsed_sec = 0.0;
        self.duration_sec = 0.0;
        self.complete = true;
    }

    /// Normalized linear progress in `[0.0, 1.0]`.
    #[inline]
    pub fn progress(&self) -> f32 {
        if self.complete || self.duration_sec <= 0.0 {
            1.0
        } else {
            (self.elapsed_sec / self.duration_sec).clamp(0.0, 1.0)
        }
    }

    /// Normalized eased progress in `[0.0, 1.0]`.
    #[inline]
    pub fn eased_progress(&self) -> f32 {
        self.easing.apply(self.progress())
    }

    /// Returns `true` once the transition has reached the target palette.
    #[inline]
    pub const fn is_complete(&self) -> bool {
        self.complete
    }

    /// Evaluate the OKLCH crossfade at raw parameter `t in [0.0, 1.0]` directly into `out_ubo`.
    ///
    /// Performs zero heap allocations.
    pub fn sample_into(&self, t: f32, out_ubo: &mut ThemeUbo) {
        let t = t.clamp(0.0, 1.0);
        if t <= 0.0 {
            out_ubo.tokens = self.from_lab;
            return;
        }
        if t >= 1.0 {
            out_ubo.tokens = self.to_lab;
            return;
        }

        for i in 0..THEME_TOKEN_COUNT {
            if self.from_lab[i] == self.to_lab[i] {
                out_ubo.tokens[i] = self.to_lab[i];
            } else {
                out_ubo.tokens[i] = self.from_lch[i].lerp(self.to_lch[i], t).to_oklab().to_array();
            }
        }
    }

    /// Advance the transition by `dt_sec` and write the updated 4KB OKLab token table into
    /// `out_ubo` in-place (zero heap allocations).
    ///
    /// Returns `true` while the transition remains active; returns `false` once finished
    /// (writing the exact final target palette on the completing frame).
    pub fn advance(&mut self, dt_sec: f32, out_ubo: &mut ThemeUbo) -> bool {
        if self.complete {
            out_ubo.tokens = self.to_lab;
            return false;
        }

        if dt_sec > 0.0 {
            self.elapsed_sec += dt_sec;
        }

        if self.duration_sec <= 0.0 || self.elapsed_sec >= self.duration_sec {
            self.elapsed_sec = self.duration_sec;
            self.complete = true;
            out_ubo.tokens = self.to_lab;
            return false;
        }

        let eased = self.eased_progress();
        self.sample_into(eased, out_ubo);
        true
    }
}
