use std::f32::consts::{PI, TAU};

use morphcore_core::gpu_types::{
    node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind,
};
use morphcore_gpu::video_nv12::VideoNv12Pipeline;
use morphcore_gpu::{GpuContext, OffscreenTarget};

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn srgb_to_bt709_nv12(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;
    let y = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
    let cb = (bf - y) / 1.8556;
    let cr = (rf - y) / 1.5748;
    let y8 = (16.0 + 219.0 * y).round().clamp(16.0, 235.0) as u8;
    let u8_ = (128.0 + 224.0 * cb).round().clamp(16.0, 240.0) as u8;
    let v8 = (128.0 + 224.0 * cr).round().clamp(16.0, 240.0) as u8;
    (y8, u8_, v8)
}

/// Build a 4K (3840x2160) NV12 test frame with 4 distinct BT.709 color quadrants:
/// - Top-left: Red (235, 16, 16)
/// - Top-right: Green (16, 235, 16)
/// - Bottom-left: Blue (16, 16, 235)
/// - Bottom-right: Yellow (235, 235, 16)
fn build_4k_bt709_quadrants_nv12() -> (Vec<u8>, Vec<u8>) {
    let w = 3840usize;
    let h = 2160usize;
    let mut y_plane = vec![16u8; w * h];
    let mut uv_plane = vec![128u8; w * (h / 2)];

    let tl = srgb_to_bt709_nv12(235, 16, 16);
    let tr = srgb_to_bt709_nv12(16, 235, 16);
    let bl = srgb_to_bt709_nv12(16, 16, 235);
    let br = srgb_to_bt709_nv12(235, 235, 16);

    let half_w = w / 2;
    let half_h = h / 2;

    for y in 0..h {
        let row = &mut y_plane[y * w..(y + 1) * w];
        let (left_y, right_y) = if y < half_h {
            (tl.0, tr.0)
        } else {
            (bl.0, br.0)
        };
        row[..half_w].fill(left_y);
        row[half_w..].fill(right_y);
    }

    let uv_w = w / 2;
    let uv_h = h / 2;
    let uv_half_w = uv_w / 2;
    let uv_half_h = uv_h / 2;

    for uy in 0..uv_h {
        let row = &mut uv_plane[uy * w..(uy + 1) * w];
        let (left_uv, right_uv) = if uy < uv_half_h {
            ([tl.1, tl.2], [tr.1, tr.2])
        } else {
            ([bl.1, bl.2], [br.1, br.2])
        };
        for ux in 0..uv_half_w {
            let p = ux * 2;
            row[p] = left_uv[0];
            row[p + 1] = left_uv[1];
        }
        for ux in uv_half_w..uv_w {
            let p = ux * 2;
            row[p] = right_uv[0];
            row[p + 1] = right_uv[1];
        }
    }

    (y_plane, uv_plane)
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
        ring.push([
            p0[0] + (p1[0] - p0[0]) * frac,
            p0[1] + (p1[1] - p0[1]) * frac,
        ]);
    }
    ring
}

fn make_squircle_ring(n: usize, exp: f32) -> Vec<[f32; 2]> {
    let p_exp = 2.0 / exp;
    let mut ring = Vec::with_capacity(n);
    for i in 0..n {
        let theta = -PI * 0.5 + (i as f32 / n as f32) * TAU;
        let (s, c) = theta.sin_cos();
        ring.push([
            c.signum() * c.abs().powf(p_exp),
            s.signum() * s.abs().powf(p_exp),
        ]);
    }
    ring
}

#[test]
fn gpu_4k_nv12_live_morphing_bezier_star_to_squircle_mask() {
    let width = 512u32;
    let height = 512u32;
    let ring_n = 64usize;

    let mut ctx = GpuContext::new_headless(width, height).expect("headless GPU init");
    let mut pipeline = VideoNv12Pipeline::with_capacities(
        &ctx.device,
        &ctx.queue,
        3840,
        2160,
        ring_n as u32,
        16,
        OffscreenTarget::FORMAT,
    );

    let (y_plane, uv_plane) = build_4k_bt709_quadrants_nv12();
    pipeline.upload_nv12(&ctx.queue, 3840, 2160, &y_plane, &uv_plane);
    assert_eq!(pipeline.video_dimensions(), (3840, 2160));

    let star_ring = make_star_ring(ring_n, 5, 0.42);
    let squircle_ring = make_squircle_ring(ring_n, 4.0);

    let mut node = GpuNodeInstance {
        pos_size: [256.0, 256.0, 200.0, 200.0],
        params_a: [0.0; 4],
        params_b: [0.0, 0.0, 0.0, 0.0],
        color_a: [1.0, 0.0, 0.0, 1.0], // OKLab neutral white, opacity 1.0
        color_b: [1.0, 0.0, 0.0, 1.0],
        grad_geom: [0.0; 4],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(
                ShapeKind::VectorPath,
                ShapeKind::VectorPath,
                FillKind::VideoNv12,
                CsgOp::None,
            ),
            0,
            node_flags::VISIBLE,
            0,
        ],
    };

    let uniforms = FrameUniforms {
        viewport: [width as f32, height as f32, 1.0, 0.0],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: [0.85, 0.0, 0.0, 1.0],
        counts: [1, ring_n as u32, ring_n as u32, 0],
    };

    let mut notch_alphas = Vec::new();

    for &t in &[0.0f32, 0.5, 1.0] {
        node.params_b[1] = t;
        pipeline
            .render_offscreen(
                &ctx,
                &uniforms,
                &[node],
                Some((&star_ring, &squircle_ring)),
                Some(wgpu::Color::TRANSPARENT),
            )
            .expect("render 4K NV12 video inside morphed Bézier mask");

        let rgba = ctx
            .offscreen
            .as_mut()
            .unwrap()
            .readback_rgba(&ctx.device, &ctx.queue)
            .expect("readback offscreen");

        // All 4 outer corners must remain transparent
        for (cx, cy) in [(4, 4), (507, 4), (4, 507), (507, 507)] {
            assert_eq!(
                pixel_at(&rgba, width, cx, cy),
                [0, 0, 0, 0],
                "t={t}: corner ({cx},{cy}) outside mask must be transparent"
            );
        }

        // Verify BT.709 decoded quadrant colors inside the inner star/squircle core (radius <= 0.42 * 200 = 84px)
        // Top-left (226, 226): Red
        let tl_px = pixel_at(&rgba, width, 226, 226);
        assert_eq!(tl_px[3], 255);
        assert!(
            tl_px[0] > 200 && tl_px[1] < 45 && tl_px[2] < 45,
            "t={t}: top-left quadrant expected BT.709 red, got {tl_px:?}"
        );

        // Top-right (286, 226): Green
        let tr_px = pixel_at(&rgba, width, 286, 226);
        assert_eq!(tr_px[3], 255);
        assert!(
            tr_px[1] > 200 && tr_px[0] < 45 && tr_px[2] < 45,
            "t={t}: top-right quadrant expected BT.709 green, got {tr_px:?}"
        );

        // Bottom-left (226, 286): Blue
        let bl_px = pixel_at(&rgba, width, 226, 286);
        assert_eq!(bl_px[3], 255);
        assert!(
            bl_px[2] > 200 && bl_px[0] < 45 && bl_px[1] < 45,
            "t={t}: bottom-left quadrant expected BT.709 blue, got {bl_px:?}"
        );

        // Bottom-right (286, 286): Yellow
        let br_px = pixel_at(&rgba, width, 286, 286);
        assert_eq!(br_px[3], 255);
        assert!(
            br_px[0] > 200 && br_px[1] > 200 && br_px[2] < 45,
            "t={t}: bottom-right quadrant expected BT.709 yellow, got {br_px:?}"
        );

        // Analytical fwidth AA edge pixels must exist
        let aa_count = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0 && px[3] < 255)
            .count();
        assert!(
            aa_count > 30,
            "t={t}: expected analytical fwidth AA edge pixels, found {aa_count}"
        );

        // Upper-right star notch along -54 deg at radius 0.7 * 200 = 140px:
        // dx = 140 * cos(-54 deg) ~= +82, dy = 140 * sin(-54 deg) ~= -113 -> (338, 143)
        let notch_px = pixel_at(&rgba, width, 338, 143);
        notch_alphas.push(notch_px[3]);
    }

    // Star notch (338, 143) is outside the star at t=0.0, and inside the squircle at t=1.0
    assert_eq!(notch_alphas[0], 0, "t=0.0 star notch must be outside mask");
    assert_eq!(
        notch_alphas[2], 255,
        "t=1.0 squircle must cover notch point"
    );
}

#[test]
fn gpu_nv12_analytical_sdf_morph_and_resolution_resize() {
    let width = 256u32;
    let height = 256u32;
    let mut ctx = GpuContext::new_headless(width, height).expect("headless GPU init");
    let mut pipeline = VideoNv12Pipeline::new(
        &ctx.device,
        &ctx.queue,
        640,
        360,
        OffscreenTarget::FORMAT,
    );
    assert_eq!(pipeline.video_dimensions(), (640, 360));

    // Resize dynamically to 4K 3840x2160 and upload
    let (y_plane, uv_plane) = build_4k_bt709_quadrants_nv12();
    pipeline.upload_nv12_resized(&ctx.device, &ctx.queue, 3840, 2160, &y_plane, &uv_plane);
    assert_eq!(pipeline.video_dimensions(), (3840, 2160));

    // Analytical SDF morph: Circle -> Squircle at t = 0.5 with default zeroed color_a
    let node = GpuNodeInstance {
        pos_size: [128.0, 128.0, 96.0, 96.0],
        params_a: [0.0; 4],
        params_b: [4.0, 0.5, 0.0, 0.0],
        color_a: [0.0; 4], // defaults to untinted opaque
        color_b: [0.0; 4],
        grad_geom: [0.0; 4],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(
                ShapeKind::Circle,
                ShapeKind::Squircle,
                FillKind::VideoNv12,
                CsgOp::None,
            ),
            0,
            node_flags::VISIBLE,
            0,
        ],
    };

    let uniforms = FrameUniforms {
        viewport: [width as f32, height as f32, 1.0, 0.0],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: [0.85, 0.0, 0.0, 1.0],
        counts: [1, 64, 0, 0],
    };

    pipeline
        .render_offscreen(&ctx, &uniforms, &[node], None, Some(wgpu::Color::TRANSPARENT))
        .expect("render analytical SDF morphed NV12 video");

    let rgba = ctx
        .offscreen
        .as_mut()
        .unwrap()
        .readback_rgba(&ctx.device, &ctx.queue)
        .expect("readback");

    assert_eq!(pixel_at(&rgba, width, 4, 4), [0, 0, 0, 0]);
    let tl = pixel_at(&rgba, width, 100, 100);
    let br = pixel_at(&rgba, width, 156, 156);
    assert_eq!(tl[3], 255);
    assert!(tl[0] > 200 && tl[1] < 45 && tl[2] < 45, "expected red TL, got {tl:?}");
    assert_eq!(br[3], 255);
    assert!(br[0] > 200 && br[1] > 200 && br[2] < 45, "expected yellow BR, got {br:?}");
}
