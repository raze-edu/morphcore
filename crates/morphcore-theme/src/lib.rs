//! MorphCore semantic theming engine: OKLCH palettes, 4KB ThemeUBO, APCA & WCAG 2.2 contrast.

pub mod contrast;
pub mod tokens;
pub mod ubo;

pub use contrast::{
    apca_lc, apca_lc_from_y, apca_lc_linear_srgb, apca_lc_oklch, auto_contrast_combined_oklch,
    auto_contrast_oklch, auto_contrast_wcag_oklch, evaluate_contrast, wcag_contrast_ratio,
    wcag_contrast_ratio_linear, wcag_relative_luminance, ContrastReport, APCA_MIN_BODY_LC,
    APCA_MIN_LARGE_LC, APCA_MIN_PREFERRED_LC, WCAG_AAA_NORMAL, WCAG_AA_LARGE, WCAG_AA_NORMAL,
};
pub use tokens::{
    ThemePalette, Token, TokenId, TokenMeta, DARK_OKLCH, HIGH_CONTRAST, LIGHT_OKLCH,
    THEME_TOKEN_COUNT,
};
pub use ubo::{ThemeTransition, ThemeUbo, TransitionEasing};

#[cfg(test)]
mod tests {
    use morphcore_core::color::{Oklab, Oklch};

    use super::*;

    #[test]
    fn theme_ubo_is_exact_4kb() {
        assert_eq!(std::mem::size_of::<ThemeUbo>(), 4096);
        let ubo = ThemeUbo::default();
        assert_eq!(ubo.as_bytes().len(), 4096);
    }

    #[test]
    fn builtin_palettes_meet_apca_and_wcag_compliance() {
        // Dark & Light palettes: primary text >= 75 Lc & >= 4.5 WCAG, secondary/semantic >= 60 Lc & >= 4.5 WCAG
        for (name, palette) in [
            ("DARK_OKLCH", &DARK_OKLCH),
            ("LIGHT_OKLCH", &LIGHT_OKLCH),
        ] {
            let primary = palette.contrast_report(TokenId::TextPrimary, TokenId::SurfacePrimary);
            assert!(
                primary.apca_lc.abs() >= 75.0 && primary.wcag_ratio >= 4.5,
                "{name} TextPrimary failed: {primary:?}"
            );

            for fg in [
                TokenId::TextSecondary,
                TokenId::Danger,
                TokenId::Success,
                TokenId::Warning,
                TokenId::Info,
                TokenId::FocusRing,
            ] {
                let r = palette.contrast_report(fg, TokenId::SurfacePrimary);
                assert!(
                    r.apca_lc.abs() >= 60.0 && r.wcag_ratio >= 4.5,
                    "{name} {fg:?} on SurfacePrimary failed: {r:?}"
                );
            }

            let on_accent = palette.contrast_report(TokenId::TextOnAccent, TokenId::AccentPrimary);
            assert!(
                on_accent.apca_lc.abs() >= 75.0 && on_accent.wcag_ratio >= 4.5,
                "{name} TextOnAccent on AccentPrimary failed: {on_accent:?}"
            );

            let on_sel = palette.contrast_report(TokenId::SelectionText, TokenId::SelectionBg);
            assert!(
                on_sel.apca_lc.abs() >= 75.0 && on_sel.wcag_ratio >= 4.5,
                "{name} SelectionText on SelectionBg failed: {on_sel:?}"
            );
        }

        // High-Contrast palette: WCAG AAA (>= 7.0) and |Lc| >= 90 on primary/secondary text
        let hc_primary = HIGH_CONTRAST.contrast_report(TokenId::TextPrimary, TokenId::SurfacePrimary);
        assert!(
            hc_primary.apca_lc.abs() >= 95.0 && hc_primary.wcag_ratio >= 15.0,
            "HIGH_CONTRAST TextPrimary: {hc_primary:?}"
        );
        let hc_sec = HIGH_CONTRAST.contrast_report(TokenId::TextSecondary, TokenId::SurfacePrimary);
        assert!(
            hc_sec.apca_lc.abs() >= 90.0 && hc_sec.wcag_ratio >= 10.0,
            "HIGH_CONTRAST TextSecondary: {hc_sec:?}"
        );
        let hc_accent = HIGH_CONTRAST.contrast_report(TokenId::TextOnAccent, TokenId::AccentPrimary);
        assert!(
            hc_accent.apca_lc.abs() >= 90.0 && hc_accent.wcag_ratio >= 10.0,
            "HIGH_CONTRAST TextOnAccent: {hc_accent:?}"
        );
    }

    #[test]
    fn palette_enforce_auto_contrast_fixes_custom_low_contrast_tokens() {
        let mut custom = DARK_OKLCH;
        // Inject an illegible dark-gray text over dark SurfacePrimary
        custom.set_oklch(TokenId::TextPrimary, Oklch::new(0.24, 0.02, 260.0, 1.0));
        custom.set_oklch(TokenId::TextSecondary, Oklch::new(0.22, 0.05, 200.0, 1.0));
        custom.set_oklch(TokenId::TextOnAccent, Oklch::new(0.55, 0.04, 255.0, 1.0));

        assert!(custom.contrast_report(TokenId::TextPrimary, TokenId::SurfacePrimary).apca_lc.abs() < 20.0);

        custom.enforce_auto_contrast();

        let r1 = custom.contrast_report(TokenId::TextPrimary, TokenId::SurfacePrimary);
        assert!(r1.apca_lc.abs() >= APCA_MIN_PREFERRED_LC - 1e-3 && r1.wcag_ratio >= WCAG_AA_NORMAL - 1e-3, "r1={r1:?}");

        let r2 = custom.contrast_report(TokenId::TextSecondary, TokenId::SurfacePrimary);
        assert!(r2.apca_lc.abs() >= APCA_MIN_BODY_LC - 1e-3 && r2.wcag_ratio >= WCAG_AA_NORMAL - 1e-3, "r2={r2:?}");

        let r3 = custom.contrast_report(TokenId::TextOnAccent, TokenId::AccentPrimary);
        assert!(r3.apca_lc.abs() >= APCA_MIN_PREFERRED_LC - 1e-3 && r3.wcag_ratio >= WCAG_AA_NORMAL - 1e-3, "r3={r3:?}");
    }

    #[test]
    fn oklch_120hz_transition_crossfades_smoothly_and_interrupts() {
        let mut ubo = DARK_OKLCH.to_ubo();
        let mut tr = ThemeTransition::new(&DARK_OKLCH, &LIGHT_OKLCH, 0.200)
            .with_easing(TransitionEasing::Linear);

        let dt = 1.0 / 120.0; // 8.333 ms per 120Hz frame
        let mut prev_l = DARK_OKLCH.get(TokenId::SurfacePrimary).l;
        let mut active_frames = 0;

        for _ in 0..30 {
            let active = tr.advance(dt, &mut ubo);
            let cur_l = ubo.get(TokenId::SurfacePrimary).l;
            assert!(cur_l >= prev_l - 1e-6, "monotone transition expected: {cur_l} < {prev_l}");
            prev_l = cur_l;
            if active {
                active_frames += 1;
            } else {
                break;
            }
        }

        // 0.200 s * 120 Hz = 24 frames (23 active + 1 completing)
        assert!(active_frames >= 23 && active_frames <= 24, "active_frames={active_frames}");
        assert!(tr.is_complete());
        assert_eq!(ubo, LIGHT_OKLCH.to_ubo());

        // Interrupt mid-transition from LIGHT -> HIGH_CONTRAST back to DARK
        let mut tr2 = ThemeTransition::new(&LIGHT_OKLCH, &HIGH_CONTRAST, 0.200)
            .with_easing(TransitionEasing::SmoothStep);
        assert!(tr2.advance(0.100, &mut ubo));
        let mid_surface = ubo.get(TokenId::SurfacePrimary);
        assert!(mid_surface.l > 0.1 && mid_surface.l < 0.9);

        tr2.set_target(&DARK_OKLCH, 0.200);
        assert!(!tr2.is_complete());
        // First tiny advance starts cleanly near mid_surface without snapping back to LIGHT
        assert!(tr2.advance(0.0, &mut ubo));
        let after_retarget = ubo.get(TokenId::SurfacePrimary);
        assert!((after_retarget.l - mid_surface.l).abs() < 1e-4);

        while tr2.advance(dt, &mut ubo) {}
        assert_eq!(ubo, DARK_OKLCH.to_ubo());
    }

    #[test]
    fn oklch_interpolation_avoids_muddy_midpoint() {
        // Blue -> Yellow in OKLCH maintains high chroma at midpoint rather than graying out.
        let mut a = ThemePalette::new_empty();
        let mut b = ThemePalette::new_empty();
        a.set_oklch(TokenId::AccentPrimary, Oklch::new(0.70, 0.18, 250.0, 1.0));
        b.set_oklch(TokenId::AccentPrimary, Oklch::new(0.85, 0.18, 95.0, 1.0));

        let tr = ThemeTransition::new(&a, &b, 0.2);
        let mut ubo = ThemeUbo::default();
        tr.sample_into(0.5, &mut ubo);

        let mid_lch = Oklab::from_array(ubo.tokens[TokenId::AccentPrimary.index()]).to_oklch();
        assert!((mid_lch.l - 0.775).abs() < 1e-4);
        assert!(mid_lch.c >= 0.175, "OKLCH midpoint must retain chroma, got {}", mid_lch.c);
    }
}
