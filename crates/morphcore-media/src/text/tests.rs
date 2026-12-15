use std::mem::size_of;

use super::atlas::{FLAG_VISIBLE, MsdfAtlas, MsdfGlyphQuad, TextAlign};
use super::font::{FontFace, FontRegistry, load_system_font};
use super::msdf::{MsdfConfig, generate_glyph_msdf};
use super::paragraph::{
    ParagraphOptions, TextFieldState, layout_paragraph, prepare_paragraph_quads_into,
};
use super::shaper::{ShapingOptions, TextDirection, TextShaper};
use super::TextError;

#[inline]
fn median3(r: u8, g: u8, b: u8) -> u8 {
    r.min(g).max(r.max(g).min(b))
}

#[test]
fn load_system_font_and_from_bytes() {
    let font = load_system_font().expect("system font should load on Windows");
    assert!(font.metrics().units_per_em > 0);
    assert!(font.source_path().is_some());

    let borrowed = FontFace::from_bytes(font.as_bytes()).expect("from_bytes should parse");
    assert_eq!(borrowed.metrics(), font.metrics());
    assert_ne!(borrowed.id(), font.id());

    let bad = FontFace::from_bytes(b"not a font file");
    assert!(matches!(bad, Err(TextError::FontParse(_))));
}

#[test]
fn rustybuzz_kerning_and_ligatures() {
    let font = load_system_font().expect("system font");
    let mut shaper = TextShaper::new();

    // Verify kerning reduces total advance on classic kern pair "AV" or "To".
    let kern_on = shaper
        .shape(
            &font,
            "AVAVTo",
            &ShapingOptions {
                font_size_px: 48.0,
                enable_kerning: true,
                enable_ligatures: true,
                ..Default::default()
            },
        )
        .expect("shape with kerning");

    let kern_off = shaper
        .shape(
            &font,
            "AVAVTo",
            &ShapingOptions {
                font_size_px: 48.0,
                enable_kerning: false,
                enable_ligatures: true,
                ..Default::default()
            },
        )
        .expect("shape without kerning");

    assert_eq!(kern_on.glyphs.len(), 6);
    assert!(
        kern_on.total_advance_x < kern_off.total_advance_x,
        "expected kerning to tighten 'AVAVTo' advance: on={} off={}",
        kern_on.total_advance_x,
        kern_off.total_advance_x
    );

    // Verify OpenType ligatures ("fi", "fl") collapse when supported by the font.
    let liga_on = shaper
        .shape(
            &font,
            "fi fl ->",
            &ShapingOptions {
                font_size_px: 32.0,
                enable_ligatures: true,
                ..Default::default()
            },
        )
        .expect("shape ligatures");
    let liga_off = shaper
        .shape(
            &font,
            "fi fl ->",
            &ShapingOptions {
                font_size_px: 32.0,
                enable_ligatures: false,
                ..Default::default()
            },
        )
        .expect("shape without ligatures");

    assert!(
        liga_on.glyphs.len() <= liga_off.glyphs.len(),
        "ligatures enabled ({}) must not produce more glyphs than disabled ({})",
        liga_on.glyphs.len(),
        liga_off.glyphs.len()
    );

    // Specifically check "fi" on fonts that carry standard 'liga' (Segoe UI / Arial).
    let fi_on = shaper
        .shape(
            &font,
            "fi",
            &ShapingOptions {
                font_size_px: 32.0,
                enable_ligatures: true,
                ..Default::default()
            },
        )
        .expect("shape fi");
    let fi_off = shaper
        .shape(
            &font,
            "fi",
            &ShapingOptions {
                font_size_px: 32.0,
                enable_ligatures: false,
                ..Default::default()
            },
        )
        .expect("shape fi no-liga");
    assert_eq!(fi_off.glyphs.len(), 2);
    assert!(
        fi_on.glyphs.len() <= 2 && !fi_on.glyphs.is_empty(),
        "fi shaped glyphs: {}",
        fi_on.glyphs.len()
    );
}

#[test]
fn unicode_bidi_mixed_ltr_rtl_reordering() {
    let font = load_system_font().expect("system font");
    let mut shaper = TextShaper::new();

    // Pure RTL Hebrew word: visual LTR order puts the last logical character cluster first.
    let hebrew = "שלום";
    let rtl_shaped = shaper
        .shape(
            &font,
            hebrew,
            &ShapingOptions {
                font_size_px: 24.0,
                ..Default::default()
            },
        )
        .expect("shape Hebrew");
    assert_eq!(rtl_shaped.base_direction, TextDirection::Rtl);
    assert_eq!(rtl_shaped.runs.len(), 1);
    assert_eq!(rtl_shaped.runs[0].direction, TextDirection::Rtl);
    assert!(
        rtl_shaped.glyphs.first().unwrap().cluster > rtl_shaped.glyphs.last().unwrap().cluster,
        "RTL visual order should place later logical clusters on the left: {:?}",
        rtl_shaped.glyphs
    );

    // Mixed LTR + Arabic + LTR sentence.
    let mixed = "Hello مرحبا world";
    let mixed_shaped = shaper
        .shape(
            &font,
            mixed,
            &ShapingOptions {
                font_size_px: 24.0,
                ..Default::default()
            },
        )
        .expect("shape mixed BiDi");

    assert_eq!(mixed_shaped.base_direction, TextDirection::Ltr);
    assert!(
        mixed_shaped.runs.len() >= 3,
        "expected >=3 visual runs for mixed LTR/RTL/LTR, got {}",
        mixed_shaped.runs.len()
    );
    assert!(
        mixed_shaped
            .runs
            .iter()
            .any(|r| r.direction == TextDirection::Rtl),
        "expected an RTL run in mixed BiDi text"
    );
    assert!(
        mixed_shaped
            .runs
            .iter()
            .any(|r| r.direction == TextDirection::Ltr),
        "expected an LTR run in mixed BiDi text"
    );
}

#[test]
fn pure_rust_msdf_distinct_channels_and_clean_inside_outside() {
    let font = load_system_font().expect("system font");
    for &px_range in &[4.0f32, 6.0f32] {
        let config = MsdfConfig {
            glyph_size_px: 48.0,
            px_range,
            padding_px: 1,
            angle_threshold_rad: 0.25,
        };

        // 'A' has sharp corners AND an enclosed counter hole.
        let gid_a = font.glyph_index('A').expect("'A' glyph");
        let bmp = generate_glyph_msdf(&font, gid_a, &config).expect("MSDF for 'A'");
        assert!(!bmp.is_empty);
        assert!(bmp.width > 8 && bmp.height > 8);
        assert_eq!(bmp.rgba8.len(), (bmp.width * bmp.height * 4) as usize);

        let mut max_med = 0u8;
        let mut min_med = 255u8;
        let mut distinct_rgb_pixels = 0usize;

        for px in bmp.rgba8.as_chunks::<4>().0 {
            let m = median3(px[0], px[1], px[2]);
            max_med = max_med.max(m);
            min_med = min_med.min(m);
            if px[0] != px[1] || px[1] != px[2] || px[0] != px[2] {
                distinct_rgb_pixels += 1;
            }
        }

        assert!(
            max_med > 200,
            "px_range={px_range}: expected strong interior median > 200, got {max_med}"
        );
        assert!(
            min_med < 55,
            "px_range={px_range}: expected clean exterior median < 55, got {min_med}"
        );
        assert!(
            distinct_rgb_pixels > 10,
            "px_range={px_range}: expected distinct RGB edge channels near corners, got {distinct_rgb_pixels}"
        );

        // Outer border pixels must be outside (< 128).
        for x in 0..bmp.width {
            let top = ((x) * 4) as usize;
            let bot = (((bmp.height - 1) * bmp.width + x) * 4) as usize;
            assert!(
                median3(bmp.rgba8[top], bmp.rgba8[top + 1], bmp.rgba8[top + 2]) < 128,
                "top border pixel x={x} should be outside"
            );
            assert!(
                median3(bmp.rgba8[bot], bmp.rgba8[bot + 1], bmp.rgba8[bot + 2]) < 128,
                "bottom border pixel x={x} should be outside"
            );
        }
    }

    // Check 'O' counter hole is outside (< 128) at bitmap center.
    let gid_o = font.glyph_index('O').expect("'O' glyph");
    let bmp_o = generate_glyph_msdf(
        &font,
        gid_o,
        &MsdfConfig {
            glyph_size_px: 48.0,
            px_range: 4.0,
            padding_px: 1,
            angle_threshold_rad: 0.25,
        },
    )
    .expect("MSDF for 'O'");
    let cx = bmp_o.width / 2;
    let cy = bmp_o.height / 2;
    let c_idx = ((cy * bmp_o.width + cx) * 4) as usize;
    let center_med = median3(
        bmp_o.rgba8[c_idx],
        bmp_o.rgba8[c_idx + 1],
        bmp_o.rgba8[c_idx + 2],
    );
    assert!(
        center_med < 64,
        "center of 'O' hole must be outside (< 64), got {center_med}"
    );
}

#[test]
fn msdf_atlas_caching_growth_and_quad_preparation() {
    assert_eq!(size_of::<MsdfGlyphQuad>(), 64);

    let font = load_system_font().expect("system font");
    let mut shaper = TextShaper::new();
    let shaped = shaper
        .shape(
            &font,
            "MorphCore 120Hz",
            &ShapingOptions {
                font_size_px: 32.0,
                ..Default::default()
            },
        )
        .expect("shape text");

    // Deliberately start with a small 128x128 atlas to exercise dynamic height growth too.
    let mut atlas = MsdfAtlas::new(
        128,
        128,
        MsdfConfig {
            glyph_size_px: 40.0,
            px_range: 4.0,
            padding_px: 1,
            angle_threshold_rad: 0.25,
        },
    );

    let color = [0.92, -0.02, -0.05, 1.0];
    let quads = atlas
        .prepare_text_quads(&font, &shaped, [100.0, 120.0], color, TextAlign::Left, 0.0)
        .expect("prepare quads");

    assert!(!quads.is_empty());
    assert!(quads.len() < shaped.glyphs.len(), "space glyph emits no quad");
    for q in &quads {
        assert_eq!(q.flags[0] & FLAG_VISIBLE, FLAG_VISIBLE);
        assert_eq!(q.color_oklab, color);
        assert!(q.pos_size[2] > 0.0 && q.pos_size[3] > 0.0);
        assert!(q.uv_rect[0] >= 0.0 && q.uv_rect[2] <= 1.0 && q.uv_rect[0] < q.uv_rect[2]);
        assert!(q.uv_rect[1] >= 0.0 && q.uv_rect[3] <= 1.0 && q.uv_rect[1] < q.uv_rect[3]);
    }

    // Second call with same glyphs hits cache without mutating atlas generation.
    let gen_before = atlas.generation();
    let cached_before = atlas.cached_glyph_count();
    let mut reused = Vec::with_capacity(quads.len());
    atlas
        .prepare_text_quads_into(&font, &shaped, [100.0, 120.0], color, TextAlign::Left, 0.0, &mut reused)
        .expect("cached prepare quads");
    assert_eq!(atlas.generation(), gen_before);
    assert_eq!(atlas.cached_glyph_count(), cached_before);
    assert_eq!(reused, quads);
}

#[test]
fn font_registry_discovers_system_fonts_and_loads_families() {
    let mut reg = FontRegistry::discover_system();
    let families = reg.list_families();
    assert!(
        families.len() >= 3,
        "expected >= 3 system font families, got {}: {:?}",
        families.len(),
        families
    );
    let f1 = reg.load("Segoe UI", false, false).expect("load primary UI font");
    assert!(f1.glyph_index('A').is_some());
    let f2 = reg.load("Consolas", false, false).expect("load monospace or fallback font");
    assert!(f2.glyph_index('0').is_some());
}

#[test]
fn paragraph_layout_wraps_lines_honors_newlines_and_maps_caret() {
    let font = load_system_font().expect("system font");
    let mut shaper = TextShaper::new();
    let text = "MorphCore renders sharp GPU MSDF paragraphs.\nSecond explicit line.";
    let opts = ParagraphOptions {
        font_size_px: 18.0,
        max_width_px: Some(160.0),
        line_height_mul: 1.3,
        align: TextAlign::Left,
        wrap: true,
    };
    let layout = layout_paragraph(&mut shaper, &font, text, &opts).expect("layout paragraph");
    assert!(
        layout.lines.len() >= 3,
        "expected wrapped + newline lines >= 3, got {}",
        layout.lines.len()
    );
    for line in &layout.lines {
        assert!(
            line.width_px <= 165.0,
            "line '{}' exceeded max_width: {}",
            line.text,
            line.width_px
        );
    }

    let c0 = layout.caret_position(0);
    let c_end = layout.caret_position(text.len());
    assert_eq!(c0[0], 0.0);
    assert!(c_end[1] > c0[1]);

    let mut atlas = MsdfAtlas::new(256, 256, MsdfConfig::default());
    let mut quads = Vec::new();
    prepare_paragraph_quads_into(
        &mut atlas,
        &font,
        &layout,
        [20.0, 40.0],
        TextAlign::Left,
        [0.95, 0.0, 0.0, 1.0],
        &mut quads,
    )
    .expect("prepare paragraph quads");
    assert!(!quads.is_empty());
}

#[test]
fn textfield_state_editing_selection_and_password_masking() {
    let mut tf = TextFieldState::new("hello");
    assert_eq!(tf.cursor, 5);
    tf.insert_str(" world");
    assert_eq!(tf.text, "hello world");

    tf.move_left(true);
    tf.move_left(true);
    tf.move_left(true);
    tf.move_left(true);
    tf.move_left(true);
    assert_eq!(tf.selected_range(), Some((6, 11)));
    tf.insert_str("MorphCore");
    assert_eq!(tf.text, "hello MorphCore");

    tf.move_home(false);
    tf.move_right(false);
    tf.backspace();
    assert_eq!(tf.text, "ello MorphCore");

    tf.password = true;
    assert_eq!(tf.display_text(), "**************");
}
