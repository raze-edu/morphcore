//! Phase 2 Acceptance Demo:
//! Morphs arbitrary SVG paths into analytical circles/squircles via GPU compute shader,
//! verifies exact non-transparent pixel hit-testing via Dynamic BVH + winding number +
//! GPU Alpha Reduction (tight AABB + 512-byte 64x64 bitmask), and exports a 1280x720 PNG.

use morphcore_core::color::Oklch;
use morphcore_core::gpu_types::{node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind};
use morphcore_geom::{
    AlphaBitmask64, BvhEntry, DEFAULT_ALPHA_EPS, DynamicBvh, FillRule, HitElement, HitGeometry,
    NormalizedRing, PathSpace, build_element_bvh, collect_opaque_regions, hit_test_elements,
    parse_svg_path,
};
use morphcore_gpu::{AlphaReducePipeline, GpuContext, OffscreenTarget, PathMorphPipeline};

const RING_N: usize = 64;

fn main() {
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;

    // 1. Parse arbitrary SVG paths (star, bezier heart, arrow, crescent/shield)
    let star_svg = parse_svg_path(
        "M 0 -1 L 0.22 -0.31 L 0.95 -0.31 L 0.36 0.12 L 0.59 0.81 L 0 0.38 L -0.59 0.81 L -0.36 0.12 L -0.95 -0.31 L -0.22 -0.31 Z",
    )
    .expect("valid star SVG");

    let heart_svg = parse_svg_path(
        "M 0 0.85 C -0.9 0.2 -1.05 -0.55 -0.48 -0.85 C -0.15 -1.0 0 -0.7 0 -0.45 C 0 -0.7 0.15 -1.0 0.48 -0.85 C 1.05 -0.55 0.9 0.2 0 0.85 Z",
    )
    .expect("valid heart SVG");

    let arrow_svg = parse_svg_path(
        "M -0.9 -0.25 L 0.15 -0.25 L 0.15 -0.75 L 0.95 0 L 0.15 0.75 L 0.15 0.25 L -0.9 0.25 Z",
    )
    .expect("valid arrow SVG");

    let src_star = NormalizedRing::<RING_N>::from_svg_path(&star_svg);
    let src_heart = NormalizedRing::<RING_N>::from_svg_path(&heart_svg);
    let src_arrow = NormalizedRing::<RING_N>::from_svg_path(&arrow_svg);

    let dst_circle_raw = NormalizedRing::<RING_N>::from_shape(ShapeKind::Circle, [1.0, 1.0], 0.0, 0.0);
    let dst_squircle_raw = NormalizedRing::<RING_N>::from_shape(ShapeKind::Squircle, [1.0, 1.0], 4.0, 0.0);
    let dst_hex_raw = NormalizedRing::<RING_N>::from_shape(ShapeKind::RegularPolygon, [1.0, 1.0], 6.0, 0.0);

    // Twist-free optimal rotational alignment
    let (dst_circle, align_star) = dst_circle_raw.aligned_to(&src_star);
    let (dst_squircle, align_heart) = dst_squircle_raw.aligned_to(&src_heart);
    let (dst_hex, align_arrow) = dst_hex_raw.aligned_to(&src_arrow);
    println!(
        "Optimal twist-free alignment: star->circle shift={} rev={} dist2={:.4}, heart->squircle shift={} rev={}, arrow->hex shift={} rev={}",
        align_star.shift, align_star.reversed, align_star.squared_distance,
        align_heart.shift, align_heart.reversed,
        align_arrow.shift, align_arrow.reversed,
    );

    // Build 3 rows (Star->Circle, Heart->Squircle, Arrow->Hex) x 4 morph stages (t = 0.0, 0.35, 0.70, 1.0)
    let ts = [0.0f32, 0.35, 0.70, 1.0];
    let rows = [
        (&src_star, &dst_circle, Oklch::new(0.72, 0.18, 250.0, 1.0), Oklch::new(0.84, 0.19, 35.0, 1.0), 150.0f32),
        (&src_heart, &dst_squircle, Oklch::new(0.66, 0.22, 15.0, 1.0), Oklch::new(0.76, 0.20, 320.0, 1.0), 360.0f32),
        (&src_arrow, &dst_hex, Oklch::new(0.75, 0.17, 155.0, 1.0), Oklch::new(0.82, 0.16, 210.0, 1.0), 570.0f32),
    ];

    let mut instances = Vec::new();
    let mut src_vertices = Vec::new();
    let mut dst_vertices = Vec::new();
    let mut morphed_cpu_rings: Vec<Vec<[f32; 2]>> = Vec::new();

    for (row_idx, (src_ring, dst_ring, col_a, col_b, cy)) in rows.iter().enumerate() {
        for (col_idx, &t) in ts.iter().enumerate() {
            let cx = 200.0 + (col_idx as f32) * 293.0;
            let half = 78.0;

            instances.push(GpuNodeInstance {
                pos_size: [cx, *cy, half, half],
                params_a: [0.0; 4],
                params_b: [0.0, t, 0.0, 0.0],
                color_a: col_a.to_oklab().to_array(),
                color_b: col_b.to_oklab().to_array(),
                grad_geom: [-1.0, -0.6, 1.0, 0.6],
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
                    ((row_idx * 4 + col_idx) * RING_N) as u32,
                ],
            });

            src_vertices.extend_from_slice(src_ring.as_slice());
            dst_vertices.extend_from_slice(dst_ring.as_slice());

            let mut morphed = Vec::with_capacity(RING_N);
            for k in 0..RING_N {
                let p = src_ring.points[k];
                let q = dst_ring.points[k];
                morphed.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
            }
            morphed_cpu_rings.push(morphed);
        }
    }

    // 2. Render morphed paths on RTX 5070 via GPU compute shader + analytical winding AA
    let mut ctx = GpuContext::new_headless(WIDTH, HEIGHT).expect("GPU context init");
    let mut path_pipeline = PathMorphPipeline::new(
        &ctx.device,
        &ctx.queue,
        RING_N as u32,
        instances.len(),
        OffscreenTarget::FORMAT,
    );
    let alpha_reduce = AlphaReducePipeline::new(&ctx.device);

    let uniforms = FrameUniforms {
        viewport: [WIDTH as f32, HEIGHT as f32, 1.0, 0.0],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: [0.85, 0.0, 0.0, 1.0],
        counts: [instances.len() as u32, RING_N as u32, 0, 0],
    };

    path_pipeline
        .render_paths_offscreen(
            &ctx,
            &uniforms,
            &instances,
            &src_vertices,
            &dst_vertices,
            Some(wgpu::Color {
                r: 0.015,
                g: 0.018,
                b: 0.030,
                a: 1.0,
            }),
        )
        .expect("GPU path morph render failed");

    // Save 1280x720 screenshot
    let screenshot_path = std::path::PathBuf::from(
        r"C:\Users\RazeVorteX\.gemini\antigravity\brain\50de69d9-3ffe-474b-8c4a-2bd6d56f023f\phase2_svg_morph.png",
    );
    ctx.offscreen
        .as_mut()
        .unwrap()
        .save_png(&ctx.device, &ctx.queue, &screenshot_path)
        .expect("save phase2 PNG");
    println!("Saved screenshot: {}", screenshot_path.display());

    // 3. Verify GPU Alpha Reduction tight AABB + 512-byte bitmask on transparent-padded render
    // Re-render with transparent clear so alpha reduction measures exact opaque geometry bounds
    path_pipeline
        .render_paths_offscreen(
            &ctx,
            &uniforms,
            &instances,
            &src_vertices,
            &dst_vertices,
            Some(wgpu::Color::TRANSPARENT),
        )
        .expect("transparent pass failed");

    let reduced = alpha_reduce
        .reduce_offscreen(&ctx)
        .expect("alpha reduction failed");
    assert!(!reduced.is_empty(), "Alpha reduction reported empty scene");
    println!(
        "GPU Alpha Reduction tight AABB: [{}, {}, {}, {}], bitmask size={} bytes",
        reduced.min_x,
        reduced.min_y,
        reduced.max_x,
        reduced.max_y,
        core::mem::size_of_val(&reduced.bitmask)
    );
    assert!(reduced.min_x >= 110 && reduced.max_x <= 1180);
    assert!(reduced.min_y >= 60 && reduced.max_y <= 660);

    let cpu_bitmask = AlphaBitmask64::from_words(reduced.bitmask);
    assert!(
        cpu_bitmask.sample(493.0 / 1280.0, 360.0 / 720.0),
        "center of morphed heart must be opaque in 64x64 bitmask"
    );
    assert!(!cpu_bitmask.sample(0.01, 0.01), "top-left padded corner must be transparent");

    // 4. Verify Dynamic BVH + exact narrow-phase winding-number hit-testing
    let ring_slices: Vec<[&[[f32; 2]]; 1]> = morphed_cpu_rings
        .iter()
        .map(|r| [r.as_slice()])
        .collect();
    let hit_elements: Vec<HitElement<'_>> = instances
        .iter()
        .enumerate()
        .map(|(idx, inst)| HitElement {
            id: idx as u32 + 1,
            center: [inst.pos_size[0], inst.pos_size[1]],
            half_size: [inst.pos_size[2], inst.pos_size[3]],
            rotation_rad: 0.0,
            z_index: idx as i32,
            alpha: 1.0,
            visible: true,
            geometry: HitGeometry::VectorPath {
                rings: &ring_slices[idx],
                fill_rule: FillRule::NonZero,
                space: PathSpace::Normalized,
            },
        })
        .collect();

    let mut bvh = DynamicBvh::new();
    let mut entries_scratch: Vec<BvhEntry> = Vec::with_capacity(hit_elements.len());
    build_element_bvh(&mut bvh, &hit_elements, &mut entries_scratch, DEFAULT_ALPHA_EPS);

    // Star at (200, 150) has concave corner notch at local (-0.65, 0.65) -> must miss!
    assert_eq!(hit_test_elements(&bvh, &hit_elements, [200.0, 150.0], DEFAULT_ALPHA_EPS), Some(1));
    assert_eq!(
        hit_test_elements(&bvh, &hit_elements, [200.0 - 52.0, 150.0 - 52.0], DEFAULT_ALPHA_EPS),
        None,
        "transparent AABB corner of SVG star must NOT hit"
    );

    // Arrow at (200, 570) has transparent cutout above shaft at local (-0.5, -0.5) -> must miss!
    assert_eq!(hit_test_elements(&bvh, &hit_elements, [200.0, 570.0], DEFAULT_ALPHA_EPS), Some(9));
    assert_eq!(
        hit_test_elements(&bvh, &hit_elements, [200.0 - 40.0, 570.0 - 45.0], DEFAULT_ALPHA_EPS),
        None,
        "transparent cutout above arrow shaft must NOT hit"
    );

    // Morphed Circle (t=1.0) at (1079, 150) -> center hits, corner outside radius misses!
    assert_eq!(hit_test_elements(&bvh, &hit_elements, [1079.0, 150.0], DEFAULT_ALPHA_EPS), Some(4));
    assert_eq!(
        hit_test_elements(&bvh, &hit_elements, [1079.0 + 70.0, 150.0 + 70.0], DEFAULT_ALPHA_EPS),
        None,
        "corner outside morphed circle radius must NOT hit"
    );

    let opaque_regions = collect_opaque_regions(&hit_elements, DEFAULT_ALPHA_EPS);
    assert_eq!(opaque_regions.len(), 12);
    println!("Phase 2 hit-testing & opaque region verification PASSED ({} elements).", opaque_regions.len());
}
