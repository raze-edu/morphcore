use std::f32::consts::TAU;

use morphcore_core::gpu_types::{node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind};
use morphcore_gpu::{AlphaReducePipeline, GpuContext, OffscreenTarget, PathMorphPipeline};

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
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
        let r0 = if seg.is_multiple_of(2) { 1.0 } else { inner_ratio };
        let r1 = if (seg + 1).is_multiple_of(2) { 1.0 } else { inner_ratio };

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

#[test]
fn gpu_compute_path_morph_star_to_circle_with_aa_and_oklch() {
    let width = 256;
    let height = 256;
    let ring_n = 64usize;

    let mut ctx = GpuContext::new_headless(width, height).expect("headless GPU init");
    let mut path_pipeline = PathMorphPipeline::new(
        &ctx.device,
        &ctx.queue,
        ring_n as u32,
        16,
        OffscreenTarget::FORMAT,
    );
    let alpha_reduce = AlphaReducePipeline::new(&ctx.device);

    let star_ring = make_star_ring(ring_n, 5, 0.42);
    let circle_ring = make_circle_ring(ring_n);

    let mut node = GpuNodeInstance {
        pos_size: [128.0, 128.0, 90.0, 90.0],
        params_a: [0.0; 4],
        params_b: [0.0, 0.0, 0.0, 0.0],
        color_a: [0.64, -0.04, -0.19, 1.0], // OKLab blue
        color_b: [0.88, -0.02, 0.17, 1.0],  // OKLab yellow
        grad_geom: [-1.0, 0.0, 1.0, 0.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(
                ShapeKind::VectorPath,
                ShapeKind::VectorPath,
                FillKind::LinearGradient,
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

    let initial_path_cap = path_pipeline.path_capacity();
    let initial_v_cap = path_pipeline.vertex_capacity();

    let mut frame_pixels: Vec<[u8; 4]> = Vec::new();
    let mut notch_alphas = Vec::new();

    for &t in &[0.0f32, 0.5, 1.0] {
        node.params_b[1] = t;
        path_pipeline
            .render_paths_offscreen(
                &ctx,
                &uniforms,
                &[node],
                &star_ring,
                &circle_ring,
                Some(wgpu::Color::TRANSPARENT),
            )
            .expect("render morphed path offscreen");

        let rgba = ctx
            .offscreen
            .as_mut()
            .unwrap()
            .readback_rgba(&ctx.device, &ctx.queue)
            .expect("readback offscreen");

        // Center must be fully opaque and non-black
        let center = pixel_at(&rgba, width, 128, 128);
        assert_eq!(
            center[3], 255,
            "t={t}: center pixel must be opaque, got {center:?}"
        );
        assert!(
            center[0] > 0 || center[1] > 0 || center[2] > 0,
            "t={t}: center pixel must be colored, got {center:?}"
        );

        // All 4 corners must remain transparent
        for (cx, cy) in [(2, 2), (253, 2), (2, 253), (253, 253)] {
            assert_eq!(
                pixel_at(&rgba, width, cx, cy),
                [0, 0, 0, 0],
                "t={t}: corner ({cx},{cy}) must be transparent"
            );
        }

        // OKLCH linear gradient across interior left vs right
        let left = pixel_at(&rgba, width, 108, 128);
        let right = pixel_at(&rgba, width, 148, 128);
        assert_ne!(left, right, "t={t}: gradient must vary across shape");

        // Partial alpha from analytical fwidth AA must be present
        let aa_count = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0 && px[3] < 255)
            .count();
        assert!(
            aa_count > 20,
            "t={t}: expected analytical AA edge pixels, found {aa_count}"
        );

        // Star upper-right notch is at angle -54 deg, radius ~0.42 (valley) vs 1.0 (circle):
        // At radius 0.65 * 90 = 58.5 px along angle -54 deg:
        // dx = 58.5 * cos(-54 deg) ~= +34, dy = 58.5 * sin(-54 deg) ~= -47 -> (162, 81)
        let notch_px = pixel_at(&rgba, width, 162, 81);
        notch_alphas.push(notch_px[3]);
        frame_pixels.push(center);

        // Cross-check alpha reduction on the rendered offscreen target
        let reduced = alpha_reduce
            .reduce_offscreen(&ctx)
            .expect("alpha reduce offscreen");
        assert!(!reduced.is_empty());
        assert!(reduced.min_x >= 30 && reduced.max_x <= 226);
        assert!(reduced.min_y >= 30 && reduced.max_y <= 226);
        assert!(reduced.sample_pixel(128, 128, width, height));
        assert!(!reduced.sample_pixel(2, 2, width, height));
    }

    // Star notch at (162, 81) is outside star at t=0.0, inside circle at t=1.0
    assert_eq!(notch_alphas[0], 0, "t=0.0 star notch must be outside");
    assert_eq!(notch_alphas[2], 255, "t=1.0 circle must cover notch point");

    // Steady-state capacity invariance
    assert_eq!(path_pipeline.path_capacity(), initial_path_cap);
    assert_eq!(path_pipeline.vertex_capacity(), initial_v_cap);
}

#[test]
fn gpu_alpha_reduction_tight_aabb_bitmask_and_empty_texture() {
    let width = 256u32;
    let height = 256u32;
    let ctx = GpuContext::new_headless(width, height).expect("headless GPU init");
    let pipeline = AlphaReducePipeline::new(&ctx.device);

    assert_eq!(std::mem::size_of_val(&[0u32; 128]), 512);

    for format in [
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ] {
        // Synthetic 256x256 RGBA texture with non-transparent shape inside [64..192, 48..176]
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        for y in 48..176u32 {
            for x in 64..192u32 {
                let idx = ((y * width + x) * 4) as usize;
                pixels[idx] = 200;
                pixels[idx + 1] = 120;
                pixels[idx + 2] = 240;
                pixels[idx + 3] = 255;
            }
        }

        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("synthetic_alpha_reduce_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            tex.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let out = pipeline
            .reduce_texture(&ctx.device, &ctx.queue, &view, width, height)
            .expect("alpha reduction succeeds");

        assert!(!out.is_empty());
        assert_eq!(out.min_x, 64);
        assert_eq!(out.min_y, 48);
        assert_eq!(out.max_x, 191);
        assert_eq!(out.max_y, 175);
        assert_eq!(out.bounds(), Some([64, 48, 191, 175]));
        assert_eq!(out.to_region_rect(), Some([64.0, 48.0, 192.0, 176.0]));

        // On 256x256 -> 64x64 grid (4x4 pixels per cell), [64..192, 48..176] maps cleanly to [16..48, 12..44]
        for gy in 0..64u32 {
            for gx in 0..64u32 {
                let expected = (16..48).contains(&gx) && (12..44).contains(&gy);
                assert_eq!(
                    out.sample_cell(gx, gy),
                    expected,
                    "bitmask mismatch at cell ({gx}, {gy}) for {format:?}"
                );
            }
        }
    }

    // Empty / fully-transparent texture must be handled cleanly
    let empty_w = 128u32;
    let empty_h = 128u32;
    let empty_pixels = vec![0u8; (empty_w * empty_h * 4) as usize];
    let empty_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("empty_alpha_reduce_tex"),
        size: wgpu::Extent3d {
            width: empty_w,
            height: empty_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    ctx.queue.write_texture(
        empty_tex.as_image_copy(),
        &empty_pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(empty_w * 4),
            rows_per_image: Some(empty_h),
        },
        wgpu::Extent3d {
            width: empty_w,
            height: empty_h,
            depth_or_array_layers: 1,
        },
    );
    let empty_view = empty_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let empty_out = pipeline
        .reduce_texture(&ctx.device, &ctx.queue, &empty_view, empty_w, empty_h)
        .expect("empty alpha reduction succeeds");

    assert!(empty_out.is_empty());
    assert_eq!(empty_out.bounds(), None);
    assert_eq!(empty_out.to_region_rect(), None);
    assert_eq!(empty_out.bitmask, [0u32; 128]);
}
