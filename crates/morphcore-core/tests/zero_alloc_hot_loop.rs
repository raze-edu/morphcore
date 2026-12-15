//! Verifies zero heap allocations on the 10,000-node animated morph hot path.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use morphcore_core::arena::NodeId;
use morphcore_core::cmd::{Command, SliceCmdEncoder, SpringProperty};
use morphcore_core::color::Oklch;
use morphcore_core::gpu_types::{GpuNodeInstance, ShapeKind};
use morphcore_core::scene::SceneSoA;
use morphcore_core::spring::SpringParams;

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

#[test]
fn ten_thousand_morphing_nodes_zero_heap_allocations() {
    const NODE_COUNT: usize = 10_000;
    const WARMUP_FRAMES: usize = 5;
    const MEASURED_FRAMES: usize = 100;

    let mut scene = SceneSoA::with_capacities(NODE_COUNT, 128 * 1024);
    let mut ids = Vec::with_capacity(NODE_COUNT);

    let spring_params = SpringParams::new(280.0, 22.0, 1.0);
    for i in 0..NODE_COUNT {
        let id = scene.create_node(NodeId::INVALID);
        let col = (i % 100) as f32;
        let row = (i / 100) as f32;
        scene.set_transform(id, col * 16.0, row * 16.0, 6.0, 6.0, 0.0);
        scene.set_z_index(id, (NODE_COUNT - i) as i32);
        scene.set_shape(id, ShapeKind::Circle, 0.0, 0.0);
        scene.set_fill_oklch(
            id,
            Oklch::new(0.65, 0.16, (i as f32 * 3.6) % 360.0, 1.0),
        );
        scene.start_morph(
            id,
            ShapeKind::Squircle,
            4.0,
            Some(Oklch::new(0.75, 0.18, ((i as f32 * 3.6) + 120.0) % 360.0, 1.0).to_oklab()),
            spring_params,
        );
        scene.start_spring(id, SpringProperty::RotationRad, 1.57, spring_params);
        ids.push(id);
    }

    // Pre-encode a reusable command buffer slice for mid-loop zero-alloc command replay.
    let mut cmd_buf = [0u8; 256];
    let mut enc = SliceCmdEncoder::new(&mut cmd_buf);
    enc.encode(&Command::SetVisibility {
        node: ids[0],
        visible: true,
    })
    .unwrap();
    enc.encode(&Command::SetTransform {
        node: ids[1],
        center_x: 16.0,
        center_y: 0.0,
        half_width: 6.0,
        half_height: 6.0,
        rotation_rad: 0.1,
        z_index: NODE_COUNT as i32,
    })
    .unwrap();
    let cmd_len = enc.written();

    // Warmup frames (runs initial z_order sort and warms CPU caches).
    for _ in 0..WARMUP_FRAMES {
        scene.step_frame(1.0 / 120.0);
        let ssbo_bytes: &[u8] = bytemuck::cast_slice(scene.gpu_instances());
        assert_eq!(
            ssbo_bytes.len(),
            NODE_COUNT * core::mem::size_of::<GpuNodeInstance>()
        );
    }

    // Enable strict zero-allocation counting across 100 consecutive frames.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);

    for frame in 0..MEASURED_FRAMES {
        // Every 25 frames, re-apply command buffer (triggers z_dirty + sort_unstable_by too).
        if frame % 25 == 0 {
            let applied = scene.apply_command_buffer(&cmd_buf[..cmd_len]).unwrap();
            assert_eq!(applied, 2);
        }

        scene.step_frame(1.0 / 120.0);

        // Exercise FrameArena scratch allocation in the hot loop.
        let scratch = scene.frame_arena().alloc_slice::<f32>(128).unwrap();
        scratch[0] = frame as f32;

        // Direct zero-copy SSBO slice view.
        let ssbo_bytes: &[u8] = bytemuck::cast_slice(scene.gpu_instances());
        assert_eq!(
            ssbo_bytes.len(),
            NODE_COUNT * core::mem::size_of::<GpuNodeInstance>()
        );

        // Zero-alloc AABB hit test.
        let hit = scene.hit_test_aabb(32.0, 0.0);
        assert!(hit.is_valid());
    }

    COUNTING_ENABLED.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);

    assert_eq!(allocs, 0, "expected 0 heap allocations in hot loop, got {allocs}");
    assert_eq!(reallocs, 0, "expected 0 heap reallocs in hot loop, got {reallocs}");
}
