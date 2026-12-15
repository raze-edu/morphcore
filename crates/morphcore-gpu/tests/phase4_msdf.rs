use std::mem::size_of;

use morphcore_core::gpu_types::FrameUniforms;
use morphcore_gpu::msdf::{MsdfGlyphInstance, MsdfPipeline};
use morphcore_gpu::{GpuContext, OffscreenTarget};

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn encode_sd(dist_px: f32, px_range: f32) -> u8 {
    let norm = (dist_px / px_range + 0.5).clamp(0.0, 1.0);
    (norm * 255.0).round() as u8
}

/// Build a 128x64 RGBA8 MSDF atlas with two sharp-cornered glyphs:
/// - Left tile [0..64, 0..64]: sharp square [12..52, 12..52] with distinct R/G/B edge channels.
/// - Right tile [64..128, 0..64]: sharp 45-degree diamond centered at (96, 32), half-diag 20px.
fn build_synthetic_msdf_atlas(px_range: f32) -> (u32, u32, Vec<u8>) {
    let width = 128u32;
    let height = 64u32;
    let mut data = vec![0u8; (width * height * 4) as usize];

    for y in 0..height {
        for x in 0..width {
            let idx = ((y * width + x) * 4) as usize;
            if x < 64 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let d_vert = (px - 12.0).min(52.0 - px);
                let d_horiz = (py - 12.0).min(52.0 - py);
                let d_corner = if d_vert < 0.0 && d_horiz < 0.0 {
                    -((d_vert * d_vert + d_horiz * d_horiz).sqrt())
                } else {
                    d_vert.min(d_horiz)
                };

                // Vertical edges -> Yellow (R|G), Horizontal edges -> Cyan (G|B)
                data[idx] = encode_sd(d_vert, px_range);
                data[idx + 1] = encode_sd(d_corner, px_range);
                data[idx + 2] = encode_sd(d_horiz, px_range);
                data[idx + 3] = encode_sd(d_corner, px_range);
            } else {
                let px = (x - 64) as f32 + 0.5 - 32.0;
                let py = y as f32 + 0.5 - 32.0;
                // Rotated square (diamond) with +/-45 deg edges:
                let s = std::f32::consts::FRAC_1_SQRT_2;
                let u = (px + py) * s;
                let v = (px - py) * s;
                let half = 16.0;
                let d_u = half - u.abs();
                let d_v = half - v.abs();
                let d_both = if d_u < 0.0 && d_v < 0.0 {
                    -((d_u * d_u + d_v * d_v).sqrt())
                } else {
                    d_u.min(d_v)
                };

                data[idx] = encode_sd(d_u, px_range);
                data[idx + 1] = encode_sd(d_both, px_range);
                data[idx + 2] = encode_sd(d_v, px_range);
                data[idx + 3] = encode_sd(d_both, px_range);
            }
        }
    }

    (width, height, data)
}

#[test]
fn gpu_msdf_renders_small_and_huge_140px_glyphs_crisply() {
    assert_eq!(size_of::<MsdfGlyphInstance>(), 64);

    let width = 384u32;
    let height = 256u32;
    let px_range = 4.0f32;

    let ctx = GpuContext::new_headless(width, height).expect("headless GPU init");
    let mut pipeline = MsdfPipeline::new(
        &ctx.device,
        &ctx.queue,
        MsdfPipeline::DEFAULT_INITIAL_CAPACITY,
        OffscreenTarget::FORMAT,
    );

    let (atlas_w, atlas_h, atlas_rgba) = build_synthetic_msdf_atlas(px_range);
    pipeline.upload_atlas(&ctx.device, &ctx.queue, atlas_w, atlas_h, &atlas_rgba);
    assert_eq!(pipeline.atlas_dimensions(), (atlas_w, atlas_h));

    // UV rects for the two 64x64 tiles in the 128x64 atlas.
    let uv_square = [0.0, 0.0, 0.5, 1.0];
    let uv_diamond = [0.5, 0.0, 1.0, 1.0];

    let instances = [
        // Small 16px glyph on the left (colored OKLab cyan-blue).
        MsdfGlyphInstance::from_top_left(
            24.0,
            40.0,
            16.0,
            16.0,
            uv_square,
            [0.75, -0.10, -0.14, 1.0],
            px_range,
            0.0,
        ),
        // Small rotated 20px diamond glyph.
        MsdfGlyphInstance::from_top_left(
            60.0,
            40.0,
            20.0,
            20.0,
            uv_diamond,
            [0.88, -0.02, 0.16, 1.0],
            px_range,
            0.25,
        ),
        // Huge 140px scaled square glyph in the center-right (bright warm white in OKLab).
        MsdfGlyphInstance::from_top_left(
            120.0,
            40.0,
            140.0,
            140.0,
            uv_square,
            [0.95, 0.01, 0.03, 1.0],
            px_range,
            0.0,
        ),
        // Huge 140px scaled diamond glyph on the far right (vibrant coral in OKLab).
        MsdfGlyphInstance::from_top_left(
            240.0,
            60.0,
            140.0,
            140.0,
            uv_diamond,
            [0.72, 0.17, 0.08, 1.0],
            px_range,
            0.0,
        ),
    ];

    let uniforms = FrameUniforms {
        viewport: [width as f32, height as f32, 1.0, 0.0],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: [0.85, 0.0, 0.0, 1.0],
        counts: [instances.len() as u32, 0, 0, 0],
    };

    let initial_cap = pipeline.instance_capacity();
    let mut ctx = ctx;
    pipeline
        .render_offscreen(&ctx, &uniforms, &instances, Some(wgpu::Color::TRANSPARENT))
        .expect("render MSDF offscreen");

    // Second render reuses pre-allocated SSBO capacity.
    pipeline
        .render_offscreen(&ctx, &uniforms, &instances, Some(wgpu::Color::TRANSPARENT))
        .expect("second render MSDF offscreen");
    assert_eq!(pipeline.instance_capacity(), initial_cap);

    let rgba = ctx
        .offscreen
        .as_mut()
        .unwrap()
        .readback_rgba(&ctx.device, &ctx.queue)
        .expect("readback offscreen");
    assert_eq!(rgba.len(), (width * height * 4) as usize);

    // Background corner must stay completely transparent.
    assert_eq!(pixel_at(&rgba, width, 2, 2), [0, 0, 0, 0]);

    // Small 16px glyph center (24 + 8 = 32, 40 + 8 = 48) must be filled & opaque.
    let small_center = pixel_at(&rgba, width, 32, 48);
    assert!(
        small_center[3] >= 245 && small_center[2] > small_center[0],
        "small cyan glyph center must be opaque cyan-blue, got {small_center:?}"
    );

    // Huge 140px square glyph:
    // Quad is [120..260, 40..180]; inner square [12..52]/64 spans [146.25..233.75, 66.25..153.75].
    let huge_center = pixel_at(&rgba, width, 190, 110);
    assert_eq!(
        huge_center[3], 255,
        "140px MSDF glyph interior must be fully opaque, got {huge_center:?}"
    );
    assert!(
        huge_center[0] > 200 && huge_center[1] > 200 && huge_center[2] > 200,
        "140px warm-white glyph should be bright sRGB, got {huge_center:?}"
    );

    // Outside the inner square margin but inside quad (x=130, y=110) must be transparent.
    let huge_margin = pixel_at(&rgba, width, 130, 110);
    assert_eq!(
        huge_margin[3], 0,
        "140px glyph outer MSDF margin must be transparent, got {huge_margin:?}"
    );

    // Verify razor-sharp edge transition at 140px: 2px inside edge vs 2px outside edge.
    let inside_edge = pixel_at(&rgba, width, 149, 110);
    let outside_edge = pixel_at(&rgba, width, 144, 110);
    assert!(
        inside_edge[3] >= 245 && outside_edge[3] <= 10,
        "expected crisp edge transition within 5px at 140px scale: inside={inside_edge:?}, outside={outside_edge:?}"
    );

    // Verify sharp corner preservation at 140px: pixel just inside top-left corner (149, 69) is opaque!
    let corner_inside = pixel_at(&rgba, width, 149, 69);
    assert!(
        corner_inside[3] >= 230,
        "140px MSDF corner should stay sharp (not rounded), got {corner_inside:?}"
    );

    // Huge 140px diamond center (240 + 70 = 310, 60 + 70 = 130) must be opaque coral.
    let diamond_center = pixel_at(&rgba, width, 310, 130);
    assert_eq!(
        diamond_center[3], 255,
        "140px diamond center must be opaque, got {diamond_center:?}"
    );
    assert!(
        diamond_center[0] > diamond_center[2],
        "coral diamond should have higher R than B, got {diamond_center:?}"
    );
}

#[test]
fn gpu_msdf_scales_8px_to_200px_with_px_range_6_and_overlay_blend() {
    let width = 320u32;
    let height = 256u32;
    let px_range = 6.0f32;

    let mut ctx = GpuContext::new_headless(width, height).expect("headless GPU init");
    let mut pipeline = MsdfPipeline::new(&ctx.device, &ctx.queue, 64, OffscreenTarget::FORMAT);

    let (atlas_w, atlas_h, atlas_rgba) = build_synthetic_msdf_atlas(px_range);
    pipeline.upload_atlas(&ctx.device, &ctx.queue, atlas_w, atlas_h, &atlas_rgba);

    let uv_square = [0.0, 0.0, 0.5, 1.0];
    let instances = [
        // 8px tiny glyph
        MsdfGlyphInstance::from_top_left(
            16.0,
            16.0,
            8.0,
            8.0,
            uv_square,
            [0.95, 0.0, 0.0, 1.0],
            px_range,
            0.0,
        ),
        // 200px huge rotated glyph
        MsdfGlyphInstance::from_top_left(
            80.0,
            24.0,
            200.0,
            200.0,
            uv_square,
            [0.85, -0.12, 0.12, 1.0],
            px_range,
            0.15,
        ),
    ];

    let uniforms = FrameUniforms {
        viewport: [width as f32, height as f32, 1.0, 0.0],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: [0.85, 0.0, 0.0, 1.0],
        counts: [instances.len() as u32, 0, 0, 0],
    };

    // First clear to a dark navy background, then composite text with clear_color = None (LoadOp::Load).
    pipeline
        .render_offscreen(
            &ctx,
            &uniforms,
            &[],
            Some(wgpu::Color {
                r: 0.02,
                g: 0.04,
                b: 0.10,
                a: 1.0,
            }),
        )
        .expect("clear background pass");
    pipeline
        .render_offscreen(&ctx, &uniforms, &instances, None)
        .expect("overlay MSDF text pass");

    let rgba = ctx
        .offscreen
        .as_mut()
        .unwrap()
        .readback_rgba(&ctx.device, &ctx.queue)
        .expect("readback");

    // Background pixel preserves dark navy clear color (LoadOp::Load worked).
    let bg = pixel_at(&rgba, width, 4, 4);
    assert!(bg[3] == 255 && bg[2] > bg[0], "expected dark navy background, got {bg:?}");

    // 200px rotated green-tinted glyph center (180, 124) must be bright green.
    let center = pixel_at(&rgba, width, 180, 124);
    assert!(
        center[3] == 255 && center[1] > center[0] && center[1] > center[2],
        "200px glyph center must be bright green over navy background, got {center:?}"
    );
}
