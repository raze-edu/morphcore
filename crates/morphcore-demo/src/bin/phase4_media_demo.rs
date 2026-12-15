//! Phase 4 Acceptance Demo:
//! - Streams live 4K (3840x2160) 60fps NV12 video masked inside a live-morphing
//!   non-rectangular Bezier shape (star <-> squircle) on the GPU.
//! - Runs lock-free audio engine + AvClock synchronization asserting |drift_ms| < 5.0 ms.
//! - Overlays crisp scaled MSDF text (English + ligatures + RTL BiDi sample) using
//!   Windows system font + rustybuzz + unicode-bidi + pure-Rust MSDF atlas.
//! - Measures sustained >= 60 FPS on RTX 5070 and saves 1280x720 PNG screenshot.

use std::time::Instant;

use morphcore_core::color::Oklch;
use morphcore_core::gpu_types::{node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind};
use morphcore_geom::{NormalizedRing, parse_svg_path};
use morphcore_gpu::msdf::{MsdfGlyphInstance, MsdfPipeline};
use morphcore_gpu::video_nv12::VideoNv12Pipeline;
use morphcore_gpu::{GpuContext, OffscreenTarget};
use morphcore_media::audio::{AudioEngine, SfxPlayOptions};
use morphcore_media::text::{MsdfAtlas, MsdfConfig, ShapingOptions, TextAlign, TextShaper, load_system_font};
use morphcore_media::video::Synthetic4kNv12Stream;

const RING_N: usize = 64;

fn main() {
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    const FRAMES: usize = 60;

    // 1. Initialize 4K (3840x2160) 60fps NV12 stream + headless audio engine with AvClock
    let mut video_stream = Synthetic4kNv12Stream::new_4k_60fps();
    let audio = AudioEngine::new_headless(48_000, 2);
    let _ = audio.play_sfx_tone(440.0, 250.0, SfxPlayOptions::default());

    // 2. Load system font, shape English + ligature + RTL text, build MSDF atlas
    let font = load_system_font().expect("Windows system font");
    println!("Loaded system font id={}", font.id());

    let mut shaper = TextShaper::new();
    let mut atlas = MsdfAtlas::new(512, 512, MsdfConfig::default());

    let title_shaped = shaper
        .shape(
            &font,
            "MorphCore 4K60 Live Bezier Video + MSDF",
            &ShapingOptions {
                font_size_px: 44.0,
                ..Default::default()
            },
        )
        .expect("shape title");

    let subtitle_shaped = shaper
        .shape(
            &font,
            "fi fl ligatures • RTL: مرحبا بك في MorphCore",
            &ShapingOptions {
                font_size_px: 26.0,
                ..Default::default()
            },
        )
        .expect("shape subtitle");

    let text_color = Oklch::new(0.95, 0.02, 240.0, 1.0).to_oklab().to_array();
    let sub_color = Oklch::new(0.84, 0.14, 195.0, 1.0).to_oklab().to_array();

    let mut quads = atlas
        .prepare_text_quads(&font, &title_shaped, [640.0, 74.0], text_color, TextAlign::Center, 0.0)
        .expect("prepare title quads");
    let sub_quads = atlas
        .prepare_text_quads(&font, &subtitle_shaped, [640.0, 672.0], sub_color, TextAlign::Center, 0.0)
        .expect("prepare subtitle quads");
    quads.extend_from_slice(&sub_quads);

    let msdf_instances: &[MsdfGlyphInstance] = bytemuck::cast_slice(&quads);

    // 3. Prepare live-morphing non-rectangular Bezier mask (SVG Star <-> Squircle)
    let star_svg = parse_svg_path(
        "M 0 -1 L 0.23 -0.32 L 0.95 -0.32 L 0.37 0.12 L 0.59 0.82 L 0 0.39 L -0.59 0.82 L -0.37 0.12 L -0.95 -0.32 L -0.23 -0.32 Z",
    )
    .unwrap();
    let src_star = NormalizedRing::<RING_N>::from_svg_path(&star_svg);
    let dst_squircle_raw =
        NormalizedRing::<RING_N>::from_shape(ShapeKind::Squircle, [1.0, 1.0], 3.8, 0.0);
    let (dst_squircle, _) = dst_squircle_raw.aligned_to(&src_star);

    // 4. Initialize GPU pipelines (VideoNv12Pipeline + MsdfPipeline)
    let mut ctx = GpuContext::new_headless(WIDTH, HEIGHT).expect("GPU init");
    let mut video_pipe =
        VideoNv12Pipeline::new(&ctx.device, &ctx.queue, 3840, 2160, OffscreenTarget::FORMAT);
    let mut msdf_pipe = MsdfPipeline::new(
        &ctx.device,
        &ctx.queue,
        msdf_instances.len().max(64),
        OffscreenTarget::FORMAT,
    );
    msdf_pipe.upload_atlas(
        &ctx.device,
        &ctx.queue,
        atlas.width(),
        atlas.height(),
        atlas.rgba8_pixels(),
    );

    let mut video_node = GpuNodeInstance {
        pos_size: [640.0, 368.0, 360.0, 240.0],
        params_a: [0.0; 4],
        params_b: [0.0, 0.35, 0.0, 0.0],
        color_a: [1.0, 0.0, 0.0, 1.0],
        color_b: [1.0, 0.0, 0.0, 1.0],
        grad_geom: [0.0, 0.0, 1.0, 1.0],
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

    let mut uniforms = FrameUniforms {
        viewport: [WIDTH as f32, HEIGHT as f32, 1.0, 0.0],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: [0.85, 0.0, 0.0, 1.0],
        counts: [1, RING_N as u32, 0, 0],
    };

    // Warmup 1 frame
    let warmup_frame = video_stream.next_frame();
    video_pipe.upload_nv12(
        &ctx.queue,
        warmup_frame.width,
        warmup_frame.height,
        &warmup_frame.y_plane,
        &warmup_frame.uv_plane,
    );
    video_pipe
        .render_offscreen(
            &ctx,
            &uniforms,
            &[video_node],
            Some((src_star.as_slice(), dst_squircle.as_slice())),
            Some(wgpu::Color {
                r: 0.015,
                g: 0.018,
                b: 0.032,
                a: 1.0,
            }),
        )
        .expect("warmup video pass");
    msdf_pipe
        .render_offscreen(&ctx, &uniforms, msdf_instances, None)
        .expect("warmup msdf overlay");
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // 5. Stream 60 frames of 4K NV12 + live Bezier morph + audio AvClock sync + MSDF overlay
    let mut max_abs_drift_ms = 0.0f64;
    let start = Instant::now();
    let frame_duration_us = 16_667i64; // 60 fps
    let audio_samples_per_frame = 48_000usize / 60; // 800 stereo frames

    for f in 0..FRAMES {
        let frame = video_stream.next_frame();
        audio.render_frames(audio_samples_per_frame, None);
        let decision = audio.sync_with_video_pts(frame.pts_us as i64, frame_duration_us);
        let drift_ms = (decision.drift_us as f64 / 1000.0).abs();
        max_abs_drift_ms = max_abs_drift_ms.max(drift_ms);

        // Animate morph t smoothly across 0.2..0.7
        let t = 0.25 + 0.45 * ((f as f32 / FRAMES as f32) * std::f32::consts::PI).sin();
        video_node.params_b[1] = t;
        video_node.params_b[3] = (f as f32) * 0.006;
        uniforms.viewport[3] = f as f32 / 60.0;

        video_pipe.upload_nv12(
            &ctx.queue,
            frame.width,
            frame.height,
            &frame.y_plane,
            &frame.uv_plane,
        );
        video_pipe
            .render_offscreen(
                &ctx,
                &uniforms,
                &[video_node],
                Some((src_star.as_slice(), dst_squircle.as_slice())),
                Some(wgpu::Color {
                    r: 0.015,
                    g: 0.018,
                    b: 0.032,
                    a: 1.0,
                }),
            )
            .expect("video render");
        msdf_pipe
            .render_offscreen(&ctx, &uniforms, msdf_instances, None)
            .expect("msdf overlay");

        if f == 24 {
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            let screenshot_path = std::path::PathBuf::from(
                r"C:\Users\RazeVorteX\.gemini\antigravity\brain\50de69d9-3ffe-474b-8c4a-2bd6d56f023f\phase4_media_4k_msdf.png",
            );
            ctx.offscreen
                .as_mut()
                .unwrap()
                .save_png(&ctx.device, &ctx.queue, &screenshot_path)
                .expect("save phase4 PNG");
            println!("Saved screenshot: {}", screenshot_path.display());
        }
    }
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let elapsed_s = start.elapsed().as_secs_f64();
    let fps = FRAMES as f64 / elapsed_s;

    println!(
        "Phase 4 Benchmark (4K 3840x2160 NV12 + live Bezier morph + MSDF text, {FRAMES} frames): {fps:.2} FPS, max |A/V drift| = {max_abs_drift_ms:.3} ms"
    );
    assert!(
        max_abs_drift_ms < 5.0,
        "A/V sync drift {max_abs_drift_ms:.3} ms exceeded 5.0 ms threshold"
    );
    assert!(
        fps >= 60.0,
        "4K NV12 masked morph + MSDF framerate {fps:.2} FPS below 60 FPS target"
    );
}
