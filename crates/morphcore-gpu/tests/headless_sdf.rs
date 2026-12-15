use morphcore_core::gpu_types::{node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind};
use morphcore_gpu::{MorphRenderer, ThemeUbo};

fn make_instance(
    pos_size: [f32; 4],
    shape_a: ShapeKind,
    shape_b: ShapeKind,
    fill: FillKind,
    csg: CsgOp,
) -> GpuNodeInstance {
    GpuNodeInstance {
        pos_size,
        params_a: [0.0, 0.0, 0.0, 0.0],
        params_b: [0.0, 0.0, 0.0, 0.0],
        color_a: [0.72, -0.05, -0.15, 1.0],
        color_b: [0.85, -0.02, 0.16, 1.0],
        grad_geom: [-1.0, -1.0, 1.0, 1.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(shape_a, shape_b, fill, csg),
            0,
            node_flags::VISIBLE,
            0,
        ],
    }
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

#[test]
fn headless_morphing_sdf_shapes_gradients_and_shadows() {
    let width = 512;
    let height = 256;
    let mut renderer = MorphRenderer::new_headless(width, height).expect("headless GPU init");
    println!(
        "Selected GPU adapter: {} ({:?}, {:?})",
        renderer.context.adapter_info.name,
        renderer.context.adapter_info.device_type,
        renderer.context.adapter_info.backend
    );

    let mut instances = Vec::new();

    // 1. Circle -> Squircle morph at t = 0.5 with soft elevation shadow + focus ring
    let mut morph_node = make_instance(
        [96.0, 128.0, 48.0, 48.0],
        ShapeKind::Circle,
        ShapeKind::Squircle,
        FillKind::Solid,
        CsgOp::None,
    );
    morph_node.params_b = [4.0, 0.5, 0.0, 0.0];
    morph_node.params_a = [0.0, 0.0, 18.0, 2.0];
    morph_node.flags[2] |= node_flags::FOCUSED;
    instances.push(morph_node);

    // 2. 5-point Star with OKLCH LinearGradient (blue -> yellow)
    let mut star_node = make_instance(
        [224.0, 128.0, 52.0, 52.0],
        ShapeKind::Star,
        ShapeKind::Star,
        FillKind::LinearGradient,
        CsgOp::None,
    );
    star_node.params_a = [5.0, 0.42, 12.0, 0.0];
    star_node.color_a = [0.62, -0.04, -0.20, 1.0];
    star_node.color_b = [0.88, -0.02, 0.17, 1.0];
    instances.push(star_node);

    // 3. RegularPolygon (hexagon) with RadialGradient + rotation
    let mut hex_node = make_instance(
        [344.0, 128.0, 46.0, 46.0],
        ShapeKind::RegularPolygon,
        ShapeKind::RegularPolygon,
        FillKind::RadialGradient,
        CsgOp::None,
    );
    hex_node.params_a = [6.0, 0.0, 0.0, 0.0];
    hex_node.params_b = [6.0, 0.0, 0.0, 0.25];
    hex_node.grad_geom = [0.0, 0.0, 1.0, 0.0];
    hex_node.color_a = [0.80, 0.15, 0.06, 1.0];
    hex_node.color_b = [0.45, -0.10, -0.15, 1.0];
    instances.push(hex_node);

    // 4. CSG SmoothMin of two Capsules / Circles with ConicGradient + Theme token A
    let mut csg_node = make_instance(
        [448.0, 128.0, 40.0, 40.0],
        ShapeKind::Circle,
        ShapeKind::RoundedRect,
        FillKind::ConicGradient,
        CsgOp::SmoothMin,
    );
    csg_node.params_a = [24.0, 18.0, 10.0, 0.0];
    csg_node.params_b = [10.0, 0.0, 16.0, 0.0];
    csg_node.flags[1] = GpuNodeInstance::pack_tokens(2, 7);
    csg_node.flags[2] |= node_flags::USE_TOKEN_A | node_flags::USE_TOKEN_B;
    instances.push(csg_node);

    let uniforms = FrameUniforms {
        viewport: [width as f32, height as f32, 1.0, 0.25],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: [0.85, -0.05, -0.16, 1.0],
        counts: [instances.len() as u32, 64, 0, 0],
    };

    renderer.update_theme(&ThemeUbo::default());
    renderer
        .render_offscreen(&uniforms, &instances)
        .expect("offscreen render succeeds");

    let rgba = renderer.readback_rgba().expect("readback succeeds");
    assert_eq!(rgba.len(), (width * height * 4) as usize);

    // Background corner must stay untouched transparent black
    let corner = pixel_at(&rgba, width, 2, 2);
    assert_eq!(corner, [0, 0, 0, 0], "corner should be transparent background");

    // Center of each shape must be opaque & non-black
    for (name, cx, cy) in [
        ("morph circle->squircle", 96, 128),
        ("star", 224, 128),
        ("hexagon", 344, 128),
        ("csg smoothmin", 448, 128),
    ] {
        let px = pixel_at(&rgba, width, cx, cy);
        assert_eq!(px[3], 255, "{name} center should be fully opaque, got {px:?}");
        assert!(
            px[0] > 0 || px[1] > 0 || px[2] > 0,
            "{name} center should be non-black, got {px:?}"
        );
    }

    // Verify gradient variation inside the star (left vs right side of star interior)
    let star_left = pixel_at(&rgba, width, 210, 128);
    let star_right = pixel_at(&rgba, width, 238, 128);
    assert_ne!(
        star_left, star_right,
        "OKLCH linear gradient should vary across star"
    );

    // Verify partial alpha coverage exists (from fwidth AA + soft shadows)
    let partial_alpha_count = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 0 && px[3] < 255)
        .count();
    assert!(
        partial_alpha_count > 100,
        "expected anti-aliased edge and soft shadow pixels with 0 < alpha < 255, found {partial_alpha_count}"
    );
}

#[test]
fn headless_all_fill_kinds_csg_and_kawase_blur_plus_png() {
    let width = 256;
    let height = 256;
    let mut renderer = MorphRenderer::new_headless(width, height).expect("headless GPU init");

    let mut capsule = make_instance(
        [64.0, 64.0, 44.0, 22.0],
        ShapeKind::Capsule,
        ShapeKind::Capsule,
        FillKind::MeshGradient,
        CsgOp::None,
    );
    capsule.color_a = [0.75, 0.14, 0.08, 1.0];
    capsule.color_b = [0.68, -0.10, -0.14, 1.0];

    let mut proc_sq = make_instance(
        [192.0, 64.0, 40.0, 40.0],
        ShapeKind::Squircle,
        ShapeKind::Squircle,
        FillKind::Procedural,
        CsgOp::None,
    );
    proc_sq.params_a = [4.0, 0.0, 0.0, 0.0];

    let mut tex_rect = make_instance(
        [64.0, 192.0, 40.0, 40.0],
        ShapeKind::RoundedRect,
        ShapeKind::RoundedRect,
        FillKind::TextureRgba,
        CsgOp::None,
    );
    tex_rect.params_a = [10.0, 0.0, 0.0, 0.0];
    tex_rect.color_a = [1.0, 0.0, 0.0, 1.0]; // white tint in OKLab

    let mut ring_sub = make_instance(
        [192.0, 192.0, 42.0, 42.0],
        ShapeKind::Circle,
        ShapeKind::Circle,
        FillKind::Solid,
        CsgOp::Subtract,
    );
    ring_sub.params_a = [40.0, 0.0, 0.0, 0.0];
    ring_sub.params_b = [20.0, 0.0, 0.0, 0.0];

    let instances = [capsule, proc_sq, tex_rect, ring_sub];
    let uniforms = FrameUniforms {
        viewport: [width as f32, height as f32, 1.0, 1.0],
        counts: [instances.len() as u32, 64, 0, 0],
        ..Default::default()
    };

    // Steady-state repeated renders
    for _ in 0..5 {
        renderer
            .render_offscreen(&uniforms, &instances)
            .expect("steady render");
    }

    let sharp = renderer.readback_rgba().expect("readback sharp");
    // Center of ring_sub (192, 192) should be subtracted (alpha == 0) while rim (192 + 30, 192) is opaque!
    assert_eq!(pixel_at(&sharp, width, 192, 192)[3], 0);
    assert_eq!(pixel_at(&sharp, width, 222, 192)[3], 255);

    // Run Dual-Filter Kawase blur pass
    renderer
        .render_offscreen_blurred(&uniforms, &instances, 3)
        .expect("kawase blur render");

    let mut blurred = Vec::with_capacity((width * height * 4) as usize);
    renderer
        .readback_rgba_into(&mut blurred)
        .expect("readback blurred");
    assert_ne!(sharp, blurred, "Kawase blur must modify pixel distribution");

    // Verify PNG export helper writes a valid PNG file
    let png_path = std::env::temp_dir().join("morphcore_phase1_test.png");
    renderer
        .save_offscreen_png(&png_path)
        .expect("save offscreen png");
    let bytes = std::fs::read(&png_path).expect("read png");
    assert!(bytes.len() > 64);
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let _ = std::fs::remove_file(&png_path);
}

#[test]
fn headless_morph_progression_and_csg_union_intersect() {
    let width = 128;
    let height = 128;
    let mut renderer = MorphRenderer::new_headless(width, height).expect("headless GPU init");
    let initial_cap = renderer.sdf_pipeline.instance_capacity();

    // Morph Circle -> Squircle from t=0.0 to t=1.0 and check diagonal corner pixels:
    // At r=48, (38.5, 38.5) has Euclidean radius 54.45 > 48 (outside Circle),
    // while for Squircle(n=4) 2*(38.5/48)^4 = 0.828 < 1.0 (well inside Squircle, alpha=255).
    // Meanwhile (40.5, 40.5) sits right on the Squircle AA boundary (0 < alpha < 255).
    let mut node = make_instance(
        [64.0, 64.0, 48.0, 48.0],
        ShapeKind::Circle,
        ShapeKind::Squircle,
        FillKind::Solid,
        CsgOp::None,
    );
    node.params_b = [4.0, 0.0, 0.0, 0.0];

    let uniforms = FrameUniforms {
        viewport: [width as f32, height as f32, 1.0, 0.0],
        counts: [1, 64, 0, 0],
        ..Default::default()
    };

    let mut buf = Vec::with_capacity((width * height * 4) as usize);
    let buf_ptr = buf.as_ptr();
    let buf_cap = buf.capacity();

    renderer.render_offscreen(&uniforms, &[node]).expect("circle frame");
    renderer.readback_rgba_into(&mut buf).expect("readback t=0");
    assert_eq!(pixel_at(&buf, width, 102, 102)[3], 0, "outside circle at (38,38)");

    node.params_b[1] = 1.0;
    renderer.render_offscreen(&uniforms, &[node]).expect("squircle frame");
    renderer.readback_rgba_into(&mut buf).expect("readback t=1");
    assert_eq!(pixel_at(&buf, width, 102, 102)[3], 255, "inside squircle at (38,38)");
    let aa_edge = pixel_at(&buf, width, 104, 104)[3];
    assert!(aa_edge > 0 && aa_edge < 255, "expected AA edge alpha at (40,40), got {aa_edge}");

    // Buffer & SSBO capacities stayed identical across steady-state frames
    assert_eq!(buf.as_ptr(), buf_ptr);
    assert_eq!(buf.capacity(), buf_cap);
    assert_eq!(renderer.sdf_pipeline.instance_capacity(), initial_cap);

    // CSG Union and Intersect of two offset circles
    let mut union_node = make_instance(
        [32.0, 64.0, 36.0, 36.0],
        ShapeKind::Circle,
        ShapeKind::Circle,
        FillKind::Solid,
        CsgOp::Union,
    );
    union_node.params_a = [14.0, 16.0, 0.0, 0.0];
    union_node.params_b = [14.0, 0.0, 0.0, 0.0];

    let mut isect_node = make_instance(
        [96.0, 64.0, 36.0, 36.0],
        ShapeKind::Circle,
        ShapeKind::Circle,
        FillKind::Solid,
        CsgOp::Intersect,
    );
    isect_node.params_a = [16.0, 16.0, 0.0, 0.0];
    isect_node.params_b = [16.0, 0.0, 0.0, 0.0];

    renderer
        .render_offscreen(&uniforms, &[union_node, isect_node])
        .expect("csg union & intersect");
    renderer.readback_rgba_into(&mut buf).expect("readback csg");
    // Union covers both left center (32,64) and offset right center (48,64)
    assert_eq!(pixel_at(&buf, width, 32, 64)[3], 255);
    assert_eq!(pixel_at(&buf, width, 48, 64)[3], 255);
    // Intersect covers overlap midpoint (96+8=104, 64) but NOT far left (96-10=86, 64)
    assert_eq!(pixel_at(&buf, width, 104, 64)[3], 255);
    assert_eq!(pixel_at(&buf, width, 86, 64)[3], 0);
}
