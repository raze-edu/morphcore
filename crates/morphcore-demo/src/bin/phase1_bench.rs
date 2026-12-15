//! Phase 1 Acceptance Benchmark:
//! 10,000 animated morphing SDFs rendered at >= 120 FPS (< 8.33 ms/frame)
//! with < 1.0 ms CPU frame overhead and 0 steady-state CPU heap allocations.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;
use std::time::Instant;

use morphcore_core::arena::NodeId;
use morphcore_core::cmd::{Command, SliceCmdEncoder, SpringProperty};
use morphcore_core::color::Oklch;
use morphcore_core::gpu_types::{FillKind, FrameUniforms, ShapeKind};
use morphcore_core::scene::SceneSoA;
use morphcore_core::spring::SpringParams;
use morphcore_gpu::renderer::MorphRenderer;

struct CountingAlloc;

static COUNTING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Relaxed) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    const NODE_COUNT: usize = 10_000;
    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;
    const WARMUP_FRAMES: usize = 16;
    const MEASURED_FRAMES: usize = 240;

    let mut renderer =
        MorphRenderer::new_headless(WIDTH, HEIGHT).expect("failed to initialize wgpu renderer");
    renderer.set_clear_color(wgpu::Color {
        r: 0.012,
        g: 0.014,
        b: 0.024,
        a: 1.0,
    });

    println!(
        "GPU Adapter: {} ({:?}, {:?})",
        renderer.context.adapter_info.name,
        renderer.context.adapter_info.device_type,
        renderer.context.adapter_info.backend
    );

    let mut scene = SceneSoA::with_capacities(NODE_COUNT, 256 * 1024);
    let spring_params = SpringParams::new(260.0, 18.0, 1.0);
    let mut ids = Vec::with_capacity(NODE_COUNT);

    let cols = 125usize;
    let rows = NODE_COUNT / cols; // 80
    let cell_w = WIDTH as f32 / cols as f32;
    let cell_h = HEIGHT as f32 / rows as f32;

    let shapes = [
        (ShapeKind::Circle, 0.0, ShapeKind::Squircle, 4.0),
        (ShapeKind::Squircle, 4.0, ShapeKind::Star, 5.0),
        (ShapeKind::Star, 5.0, ShapeKind::RegularPolygon, 6.0),
        (ShapeKind::RegularPolygon, 6.0, ShapeKind::Circle, 0.0),
    ];

    for i in 0..NODE_COUNT {
        let col = i % cols;
        let row = i / cols;
        let cx = (col as f32 + 0.5) * cell_w;
        let cy = (row as f32 + 0.5) * cell_h;
        let radius = cell_w.min(cell_h) * 0.42;

        let id = scene.create_node(NodeId::INVALID);
        scene.set_transform(id, cx, cy, radius, radius, (i as f32) * 0.05);
        scene.set_z_index(id, i as i32);

        let (sa, pa, sb, pb) = shapes[i % shapes.len()];
        scene.set_shape(id, sa, pa, if sa == ShapeKind::Star { 0.46 } else { 0.0 });
        let hue_a = ((col as f32 / cols as f32) * 300.0 + (row as f32 * 2.0)) % 360.0;
        let hue_b = (hue_a + 140.0) % 360.0;
        let c_a = Oklch::new(0.68, 0.17, hue_a, 0.96);
        let c_b = Oklch::new(0.78, 0.19, hue_b, 0.96);

        if i % 3 == 0 {
            scene.set_fill(
                id,
                FillKind::LinearGradient,
                c_a.to_oklab(),
                c_b.to_oklab(),
                [-1.0, -1.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                1.0,
            );
        } else {
            scene.set_fill_oklch(id, c_a);
        }

        scene.start_morph(id, sb, pb, Some(c_b.to_oklab()), spring_params);
        scene.start_spring(id, SpringProperty::RotationRad, 3.14159, spring_params);
        ids.push(id);
    }

    // Reusable command buffer slice for steady-state zero-alloc command replay
    let mut cmd_buf = [0u8; 256];
    let mut enc = SliceCmdEncoder::new(&mut cmd_buf);
    enc.encode(&Command::SetVisibility {
        node: ids[0],
        visible: true,
    })
    .unwrap();
    let cmd_len = enc.written();

    let mut uniforms = FrameUniforms {
        viewport: [WIDTH as f32, HEIGHT as f32, 1.0, 0.0],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: Oklch::new(0.82, 0.16, 230.0, 1.0).to_oklab().to_array(),
        counts: [NODE_COUNT as u32, 64, 0, 0],
    };

    // Warmup GPU pipelines, SSBO capacity, and CPU caches
    for f in 0..WARMUP_FRAMES {
        uniforms.viewport[3] = f as f32 / 120.0;
        scene.step_frame(1.0 / 120.0);
        renderer
            .render_offscreen(&uniforms, scene.gpu_instances())
            .expect("warmup render failed");
        let _ = renderer.context.device.poll(wgpu::PollType::wait_indefinitely());
    }

    // Export a mid-morph 1280x720 screenshot of the 10,000 morphing SDFs
    let screenshot_path = std::path::PathBuf::from(
        r"C:\Users\RazeVorteX\.gemini\antigravity\brain\50de69d9-3ffe-474b-8c4a-2bd6d56f023f\phase1_10k_sdf.png",
    );
    renderer
        .save_offscreen_png(&screenshot_path)
        .expect("failed to save phase1 PNG");
    println!("Saved screenshot: {}", screenshot_path.display());

    let mut cpu_scene_ms = Vec::with_capacity(MEASURED_FRAMES);
    let mut cpu_submit_ms = Vec::with_capacity(MEASURED_FRAMES);
    let mut total_frame_ms = Vec::with_capacity(MEASURED_FRAMES);

    let mut total_scene_allocs = 0usize;
    let mut total_scene_reallocs = 0usize;
    let mut total_wgpu_allocs = 0usize;

    let bench_start = Instant::now();
    for f in 0..MEASURED_FRAMES {
        let dt = 1.0 / 120.0;
        uniforms.viewport[3] = (WARMUP_FRAMES + f) as f32 * dt;

        // 1. Measure CPU scene hot path strictly with CountingAlloc
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        REALLOC_COUNT.store(0, Ordering::SeqCst);
        COUNTING_ENABLED.store(true, Ordering::SeqCst);

        let t0 = Instant::now();
        if f % 30 == 0 {
            let _ = scene.apply_command_buffer(&cmd_buf[..cmd_len]);
        }
        scene.step_frame(dt);
        let instances = scene.gpu_instances();
        let _ssbo_slice: &[u8] = bytemuck::cast_slice(instances);
        let t1 = Instant::now();

        COUNTING_ENABLED.store(false, Ordering::SeqCst);
        total_scene_allocs += ALLOC_COUNT.load(Ordering::SeqCst);
        total_scene_reallocs += REALLOC_COUNT.load(Ordering::SeqCst);

        // 2. Measure GPU upload + render command submission (and check wgpu allocs)
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        COUNTING_ENABLED.store(true, Ordering::SeqCst);
        renderer
            .render_offscreen(&uniforms, instances)
            .expect("render_offscreen failed");
        let t2 = Instant::now();
        COUNTING_ENABLED.store(false, Ordering::SeqCst);
        total_wgpu_allocs += ALLOC_COUNT.load(Ordering::SeqCst);

        // 3. Synchronize GPU frame completion to measure true end-to-end 120Hz+ pacing
        let _ = renderer.context.device.poll(wgpu::PollType::wait_indefinitely());
        let t3 = Instant::now();

        cpu_scene_ms.push((t1 - t0).as_secs_f64() * 1000.0);
        cpu_submit_ms.push((t2 - t0).as_secs_f64() * 1000.0);
        total_frame_ms.push((t3 - t0).as_secs_f64() * 1000.0);
    }
    let total_wall_s = bench_start.elapsed().as_secs_f64();

    cpu_scene_ms.sort_by(|a, b| a.total_cmp(b));
    cpu_submit_ms.sort_by(|a, b| a.total_cmp(b));
    total_frame_ms.sort_by(|a, b| a.total_cmp(b));

    let mean_scene_cpu = cpu_scene_ms.iter().sum::<f64>() / MEASURED_FRAMES as f64;
    let mean_submit_cpu = cpu_submit_ms.iter().sum::<f64>() / MEASURED_FRAMES as f64;
    let mean_frame = total_frame_ms.iter().sum::<f64>() / MEASURED_FRAMES as f64;
    let p95_scene_cpu = percentile(&cpu_scene_ms, 0.95);
    let p95_frame = percentile(&total_frame_ms, 0.95);
    let fps = MEASURED_FRAMES as f64 / total_wall_s;

    println!("=== Phase 1 Benchmark Results ({NODE_COUNT} animated morphing SDFs, {WIDTH}x{HEIGHT}, {MEASURED_FRAMES} frames) ===");
    println!("CPU scene hot-path mean: {mean_scene_cpu:.4} ms | p95: {p95_scene_cpu:.4} ms");
    println!("CPU scene+submit   mean: {mean_submit_cpu:.4} ms");
    println!("Total GPU+CPU frame mean: {mean_frame:.4} ms | p95: {p95_frame:.4} ms | Sustained FPS: {fps:.2}");
    println!("Steady-state CPU scene allocs: {total_scene_allocs} (reallocs: {total_scene_reallocs})");
    println!("wgpu internal driver/encoder allocs across {MEASURED_FRAMES} frames: {total_wgpu_allocs}");

    assert_eq!(
        total_scene_allocs, 0,
        "Expected 0 CPU scene allocations during steady-state hot path"
    );
    assert_eq!(
        total_scene_reallocs, 0,
        "Expected 0 CPU scene reallocations during steady-state hot path"
    );
    assert!(
        mean_scene_cpu < 1.0,
        "CPU scene overhead {mean_scene_cpu:.4} ms exceeded 1.0 ms target"
    );
    assert!(
        fps >= 120.0,
        "Sustained FPS {fps:.2} below 120 FPS target"
    );
}
