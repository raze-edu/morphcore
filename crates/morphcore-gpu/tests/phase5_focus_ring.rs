use std::f32::consts::TAU;

use morphcore_core::color::{Oklab, linear_to_srgb_channel};
use morphcore_core::gpu_types::{
    CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind, node_flags,
};
use morphcore_gpu::{GpuContext, MorphRenderer, OffscreenTarget, PathMorphPipeline};
use morphcore_theme::{DARK_OKLCH, LIGHT_OKLCH, ThemePalette, TokenId};

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn oklab_to_srgb_u8(lab: Oklab) -> [u8; 4] {
    let lin = lab.to_linear_srgb();
    let r = (linear_to_srgb_channel(lin.r) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8;
    let g = (linear_to_srgb_channel(lin.g) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8;
    let b = (linear_to_srgb_channel(lin.b) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8;
    let a = (lab.alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    [r, g, b, a]
}

fn wgpu_color_from_oklab(lab: Oklab) -> wgpu::Color {
    let lin = lab.to_linear_srgb();
    wgpu::Color {
        r: lin.r.clamp(0.0, 1.0) as f64,
        g: lin.g.clamp(0.0, 1.0) as f64,
        b: lin.b.clamp(0.0, 1.0) as f64,
        a: lab.alpha.clamp(0.0, 1.0) as f64,
    }
}

fn max_channel_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn assert_color_close(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    let diff = max_channel_diff(actual, expected);
    assert!(
        diff <= tol,
        "{label}: expected {expected:?} (within {tol}), got {actual:?} (max diff {diff})"
    );
}

fn make_focused_instance(
    pos_size: [f32; 4],
    shape: ShapeKind,
    param0: f32,
    param1: f32,
) -> GpuNodeInstance {
    GpuNodeInstance {
        pos_size,
        params_a: [param0, param1, 0.0, 0.0],
        params_b: [param0, 0.0, 0.0, 0.0],
        color_a: [0.0; 4],
        color_b: [0.0; 4],
        grad_geom: [-1.0, 0.0, 1.0, 0.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(shape, shape, FillKind::Solid, CsgOp::None),
            GpuNodeInstance::pack_tokens(
                TokenId::SurfaceSecondary.as_u16(),
                TokenId::SurfaceSecondary.as_u16(),
            ),
            node_flags::VISIBLE
                | node_flags::FOCUSED
                | node_flags::USE_TOKEN_A
                | node_flags::USE_TOKEN_B,
            0,
        ],
    }
}

fn make_star_ring(n: usize, points: usize, inner_ratio: f32) -> Vec<[f32; 2]> {
    let total_edges = points * 2;
    let mut ring = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f32) / (n as f32) * (total_edges as f32);
        let seg = (u.floor() as usize) % total_edges;
        let frac = u - u.floor();

        let a0 = (seg as f32) / (total_edges as f32) * TAU - std::f32::consts::FRAC_PI_2;
        let a1 = ((seg + 1) as f32) / (total_edges as f32) * TAU - std::f32::consts::FRAC_PI_2;
        let r0 = if seg.is_multiple_of(2) {
            1.0
        } else {
            inner_ratio
        };
        let r1 = if (seg + 1).is_multiple_of(2) {
            1.0
        } else {
            inner_ratio
        };

        let p0 = [r0 * a0.cos(), r0 * a0.sin()];
        let p1 = [r1 * a1.cos(), r1 * a1.sin()];
        ring.push([p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac]);
    }
    ring
}

fn make_circle_ring(n: usize) -> Vec<[f32; 2]> {
    let mut ring = Vec::with_capacity(n);
    for i in 0..n {
        let a = (i as f32) / (n as f32) * TAU - std::f32::consts::FRAC_PI_2;
        ring.push([a.cos(), a.sin()]);
    }
    ring
}

fn verify_theme_focus_contrast(name: &str, palette: &ThemePalette) {
    let report = palette.contrast_report(TokenId::FocusRing, TokenId::SurfacePrimary);
    assert!(
        report.apca_lc.abs() >= 60.0,
        "{name} FocusRing on SurfacePrimary must satisfy APCA |Lc| >= 60, got {report:?}"
    );
}

#[test]
fn sdf_shapes_focus_ring_conforms_to_circle_squircle_and_star_with_apca_tokens() {
    let width = 768u32;
    let height = 256u32;
    let mut renderer = MorphRenderer::new_headless(width, height).expect("headless GPU init");

    for (theme_name, palette) in [("DARK_OKLCH", &DARK_OKLCH), ("LIGHT_OKLCH", &LIGHT_OKLCH)] {
        verify_theme_focus_contrast(theme_name, palette);

        let bg_lab = palette.get(TokenId::SurfacePrimary);
        let fill_lab = palette.get(TokenId::SurfaceSecondary);
        let ring_lab = palette.get(TokenId::FocusRing);

        let bg_srgb = oklab_to_srgb_u8(bg_lab);
        let fill_srgb = oklab_to_srgb_u8(fill_lab);
        let ring_srgb = oklab_to_srgb_u8(ring_lab);

        assert!(
            max_channel_diff(ring_srgb, fill_srgb) > 20,
            "{theme_name}: focus ring and fill must be visually distinct"
        );
        assert!(
            max_channel_diff(ring_srgb, bg_srgb) > 40,
            "{theme_name}: focus ring and background must be visually distinct"
        );

        renderer.set_clear_color(wgpu_color_from_oklab(bg_lab));
        renderer.update_theme(&palette.to_ubo());

        // Use `.5` centers so integer pixel coordinates `(x, y)` sample exact offsets from shape center.
        let circle = make_focused_instance([128.5, 128.5, 50.0, 50.0], ShapeKind::Circle, 0.0, 0.0);
        let squircle =
            make_focused_instance([384.5, 128.5, 50.0, 50.0], ShapeKind::Squircle, 4.0, 0.0);
        let star = make_focused_instance([640.5, 128.5, 55.0, 55.0], ShapeKind::Star, 5.0, 0.45);

        let instances = [circle, squircle, star];
        let uniforms = FrameUniforms {
            viewport: [width as f32, height as f32, 1.0, 0.0],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: ring_lab.to_array(),
            counts: [instances.len() as u32, 64, 0, 0],
        };

        renderer
            .render_offscreen(&uniforms, &instances)
            .expect("render focused SDF shapes");
        let rgba = renderer.readback_rgba().expect("readback offscreen");

        // --- 1. Circle (center 128.5, 128.5, radius 50.0) ---
        assert_color_close(
            pixel_at(&rgba, width, 128, 128),
            fill_srgb,
            4,
            &format!("{theme_name} circle interior center"),
        );
        assert_color_close(
            pixel_at(&rgba, width, 168, 128),
            fill_srgb,
            4,
            &format!("{theme_name} circle interior r-10"),
        );
        // Strictly outside base radius (radius + 3.0 = 53.0) on all 4 cardinal axes
        for (px, py, axis) in [
            (181, 128, "+X"),
            (75, 128, "-X"),
            (128, 75, "-Y"),
            (128, 181, "+Y"),
        ] {
            assert_color_close(
                pixel_at(&rgba, width, px, py),
                ring_srgb,
                5,
                &format!("{theme_name} circle focus ring at r+3 ({axis})"),
            );
        }
        assert_color_close(
            pixel_at(&rgba, width, 195, 128),
            bg_srgb,
            4,
            &format!("{theme_name} circle far exterior"),
        );

        // --- 2. Squircle (center 384.5, 128.5, half_size 50.0, n=4) ---
        assert_color_close(
            pixel_at(&rgba, width, 384, 128),
            fill_srgb,
            4,
            &format!("{theme_name} squircle interior"),
        );
        // Cardinal r+3.0
        assert_color_close(
            pixel_at(&rgba, width, 437, 128),
            ring_srgb,
            5,
            &format!("{theme_name} squircle focus ring +X"),
        );
        // Diagonal conformity: squircle diagonal boundary is at 50 / 2^(1/4) ~= 42.045,
        // so +3.0 normal offset lands near (44, 44) from center -> (428, 172).
        assert_color_close(
            pixel_at(&rgba, width, 428, 172),
            ring_srgb,
            12,
            &format!("{theme_name} squircle diagonal focus ring"),
        );
        // Circle diagonal r+3 (37, 37) is still inside the squircle!
        assert_color_close(
            pixel_at(&rgba, width, 421, 165),
            fill_srgb,
            4,
            &format!("{theme_name} squircle diagonal inside circle ring"),
        );
        // Bounding-box corner (53, 53) must remain background (proves ring is NOT rectangular!)
        assert_color_close(
            pixel_at(&rgba, width, 437, 181),
            bg_srgb,
            4,
            &format!("{theme_name} squircle outer bbox corner stays background"),
        );

        // --- 3. Star (center 640.5, 128.5, outer_r 55.0, inner_ratio 0.45) ---
        assert_color_close(
            pixel_at(&rgba, width, 640, 128),
            fill_srgb,
            4,
            &format!("{theme_name} star interior"),
        );
        // Top tip at (640.5, 73.5) -> r+3.0 at (640, 70)
        assert_color_close(
            pixel_at(&rgba, width, 640, 70),
            ring_srgb,
            8,
            &format!("{theme_name} star top tip focus ring"),
        );
        // Concave valley at angle -54 deg, radius 47.2 < 55.0 -> (668, 90) is outside star and ring
        assert_color_close(
            pixel_at(&rgba, width, 668, 90),
            bg_srgb,
            4,
            &format!("{theme_name} star concave valley exterior stays background"),
        );
        assert_color_close(
            pixel_at(&rgba, width, 710, 128),
            bg_srgb,
            4,
            &format!("{theme_name} star far exterior"),
        );
    }
}

#[test]
fn path_morph_pipeline_focus_ring_conforms_to_morphed_vector_path() {
    let width = 256u32;
    let height = 256u32;
    let ring_n = 64usize;

    let mut ctx = GpuContext::new_headless(width, height).expect("headless GPU init");
    let mut path_pipeline = PathMorphPipeline::new(
        &ctx.device,
        &ctx.queue,
        ring_n as u32,
        16,
        OffscreenTarget::FORMAT,
    );

    let star_ring = make_star_ring(ring_n, 5, 0.42);
    let circle_ring = make_circle_ring(ring_n);

    for (theme_name, palette) in [("DARK_OKLCH", &DARK_OKLCH), ("LIGHT_OKLCH", &LIGHT_OKLCH)] {
        verify_theme_focus_contrast(theme_name, palette);

        let bg_lab = palette.get(TokenId::SurfacePrimary);
        let fill_lab = palette.get(TokenId::SurfaceSecondary);
        let ring_lab = palette.get(TokenId::FocusRing);

        let bg_srgb = oklab_to_srgb_u8(bg_lab);
        let fill_srgb = oklab_to_srgb_u8(fill_lab);
        let ring_srgb = oklab_to_srgb_u8(ring_lab);

        path_pipeline.upload_theme(&ctx.queue, &palette.to_ubo());

        let mut node = GpuNodeInstance {
            pos_size: [128.5, 128.5, 80.0, 80.0],
            params_a: [0.0; 4],
            params_b: [0.0; 4],
            color_a: [0.0; 4],
            color_b: [0.0; 4],
            grad_geom: [-1.0, 0.0, 1.0, 0.0],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            flags: [
                GpuNodeInstance::pack_kinds(
                    ShapeKind::VectorPath,
                    ShapeKind::VectorPath,
                    FillKind::Solid,
                    CsgOp::None,
                ),
                GpuNodeInstance::pack_tokens(
                    TokenId::SurfaceSecondary.as_u16(),
                    TokenId::SurfaceSecondary.as_u16(),
                ),
                node_flags::VISIBLE
                    | node_flags::FOCUSED
                    | node_flags::USE_TOKEN_A
                    | node_flags::USE_TOKEN_B,
                0,
            ],
        };

        let uniforms = FrameUniforms {
            viewport: [width as f32, height as f32, 1.0, 0.0],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: ring_lab.to_array(),
            counts: [1, ring_n as u32, ring_n as u32, 0],
        };

        // 1. t = 0.0 (Star VectorPath)
        node.params_b[1] = 0.0;
        path_pipeline
            .render_paths_offscreen(
                &ctx,
                &uniforms,
                &[node],
                &star_ring,
                &circle_ring,
                Some(wgpu_color_from_oklab(bg_lab)),
            )
            .expect("render t=0.0 VectorPath");
        let rgba_t0 = ctx
            .offscreen
            .as_mut()
            .unwrap()
            .readback_rgba(&ctx.device, &ctx.queue)
            .expect("readback t=0.0");

        assert_color_close(
            pixel_at(&rgba_t0, width, 128, 128),
            fill_srgb,
            4,
            &format!("{theme_name} VectorPath t=0.0 center"),
        );
        // Top tip at (128.5, 48.5) -> r+3.0 at (128, 45)
        assert_color_close(
            pixel_at(&rgba_t0, width, 128, 45),
            ring_srgb,
            10,
            &format!("{theme_name} VectorPath t=0.0 top tip focus ring"),
        );
        // Star valley exterior at angle -54 deg, radius ~68 (168, 73) must stay background
        assert_color_close(
            pixel_at(&rgba_t0, width, 168, 73),
            bg_srgb,
            4,
            &format!("{theme_name} VectorPath t=0.0 star valley stays background"),
        );

        // 2. t = 0.5 (Mid-morph Star -> Circle)
        node.params_b[1] = 0.5;
        path_pipeline
            .render_paths_offscreen(
                &ctx,
                &uniforms,
                &[node],
                &star_ring,
                &circle_ring,
                Some(wgpu_color_from_oklab(bg_lab)),
            )
            .expect("render t=0.5 VectorPath");
        let rgba_t05 = ctx
            .offscreen
            .as_mut()
            .unwrap()
            .readback_rgba(&ctx.device, &ctx.queue)
            .expect("readback t=0.5");

        assert_color_close(
            pixel_at(&rgba_t05, width, 128, 128),
            fill_srgb,
            4,
            &format!("{theme_name} VectorPath t=0.5 center"),
        );
        // Scan along the -54 deg notch bisector (r in 50..=68, strictly inside the r=80 circle):
        // at t=0.5 the morphed notch focus ring must light up at some (rx, ry), which was
        // background outside the star at t=0.0 and becomes interior fill inside the circle at t=1.0.
        let angle = -54.0f32.to_radians();
        let mut morphed_ring_coord = None;
        let mut best_ring_diff = u8::MAX;
        for r in 50..=68 {
            let px = (128.5 + (r as f32) * angle.cos()).floor() as u32;
            let py = (128.5 + (r as f32) * angle.sin()).floor() as u32;
            let color = pixel_at(&rgba_t05, width, px, py);
            let diff = max_channel_diff(color, ring_srgb);
            if diff < best_ring_diff {
                best_ring_diff = diff;
            }
            if diff <= 10 {
                morphed_ring_coord = Some((px, py));
                break;
            }
        }
        let (rx, ry) = morphed_ring_coord.unwrap_or_else(|| {
            panic!(
                "{theme_name} VectorPath t=0.5 morphed notch focus ring not found along -54 deg ray (best diff={best_ring_diff})"
            )
        });
        assert_color_close(
            pixel_at(&rgba_t0, width, rx, ry),
            bg_srgb,
            4,
            &format!("{theme_name} VectorPath t=0.0 point ({rx},{ry}) outside star"),
        );
        assert_color_close(
            pixel_at(&rgba_t05, width, 240, 128),
            bg_srgb,
            4,
            &format!("{theme_name} VectorPath t=0.5 far exterior"),
        );

        // 3. t = 1.0 (Circle VectorPath)
        node.params_b[1] = 1.0;
        path_pipeline
            .render_paths_offscreen(
                &ctx,
                &uniforms,
                &[node],
                &star_ring,
                &circle_ring,
                Some(wgpu_color_from_oklab(bg_lab)),
            )
            .expect("render t=1.0 VectorPath");
        let rgba_t1 = ctx
            .offscreen
            .as_mut()
            .unwrap()
            .readback_rgba(&ctx.device, &ctx.queue)
            .expect("readback t=1.0");

        // Point (rx, ry) that had the focus ring at t=0.5 is now strictly inside the circle at t=1.0!
        assert_color_close(
            pixel_at(&rgba_t1, width, rx, ry),
            fill_srgb,
            4,
            &format!("{theme_name} VectorPath t=1.0 former ring point ({rx},{ry}) now interior"),
        );
        // Circle perimeter +3.0 at (211, 128) and (128, 45)
        assert_color_close(
            pixel_at(&rgba_t1, width, 211, 128),
            ring_srgb,
            8,
            &format!("{theme_name} VectorPath t=1.0 circle focus ring +X"),
        );
        assert_color_close(
            pixel_at(&rgba_t1, width, 128, 45),
            ring_srgb,
            8,
            &format!("{theme_name} VectorPath t=1.0 circle focus ring -Y"),
        );
        assert_color_close(
            pixel_at(&rgba_t1, width, 240, 128),
            bg_srgb,
            4,
            &format!("{theme_name} VectorPath t=1.0 far exterior"),
        );
    }
}
