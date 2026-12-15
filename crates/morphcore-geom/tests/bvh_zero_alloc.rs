//! Verifies DynamicBvh SAH accuracy vs brute-force across 10,000 random elements
//! and asserts zero heap allocations during BVH queries, refit, and hit-testing.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use morphcore_core::ShapeKind;
use morphcore_geom::{
    Aabb2, BvhEntry, DEFAULT_ALPHA_EPS, DynamicBvh, HitElement, build_element_bvh,
    compute_opaque_regions, hit_test_elements,
};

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

/// Deterministic Xorshift64 PRNG so tests are 100% reproducible without external crates.
struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[test]
fn bvh_10000_random_elements_accuracy_and_zero_alloc_queries() {
    const N: usize = 10_000;
    let mut rng = Rng64(0x9E37_79B9_7F4A_7C15);

    let mut entries = Vec::with_capacity(N);
    let mut elements = Vec::with_capacity(N);

    for i in 0..N {
        let cx = rng.range(0.0, 4000.0);
        let cy = rng.range(0.0, 4000.0);
        let hx = rng.range(4.0, 48.0);
        let hy = rng.range(4.0, 48.0);
        let z = (rng.next_u64() % 500) as i32 - 250;
        let aabb = Aabb2::from_center_half_size([cx, cy], [hx, hy]);
        entries.push(BvhEntry::new(i as u32, aabb, z));
        elements.push(HitElement::sdf(
            i as u32,
            [cx, cy],
            [hx, hy],
            0.0,
            z,
            1.0,
            ShapeKind::Circle,
            0.0,
            0.0,
        ));
    }

    let mut bvh = DynamicBvh::with_capacity(N);
    bvh.build_sah(&entries);
    assert_eq!(bvh.len(), N);
    assert!(bvh.height() <= 24, "unexpected SAH depth: {}", bvh.height());

    // Pre-allocate scratch output vectors before measuring zero-alloc hot path.
    let mut bvh_hits = Vec::with_capacity(256);
    let mut brute_hits = Vec::with_capacity(256);
    let mut slice_hits = [0u32; 256];
    let mut regions_out = Vec::with_capacity(N);
    let mut entries_scratch = Vec::with_capacity(N);

    // 1. Accuracy check vs brute-force across 300 random point queries.
    for _ in 0..300 {
        let p = [rng.range(-50.0, 4050.0), rng.range(-50.0, 4050.0)];

        bvh.query_point_into(p, &mut bvh_hits);
        bvh_hits.sort_unstable();

        brute_hits.clear();
        for e in &entries {
            if e.aabb.contains_point(p) {
                brute_hits.push(e.id);
            }
        }
        assert_eq!(bvh_hits, brute_hits, "point mismatch at {p:?}");

        let brute_top = entries
            .iter()
            .filter(|e| e.aabb.contains_point(p))
            .max_by_key(|e| (e.z_index, e.id))
            .map(|e| e.id);
        assert_eq!(bvh.query_point_top(p), brute_top);
    }

    // 2. Accuracy check vs brute-force across 150 random rectangle queries.
    for _ in 0..150 {
        let x0 = rng.range(0.0, 3900.0);
        let y0 = rng.range(0.0, 3900.0);
        let rect = Aabb2::new([x0, y0], [x0 + rng.range(10.0, 200.0), y0 + rng.range(10.0, 200.0)]);

        bvh.query_rect_into(rect, &mut bvh_hits);
        bvh_hits.sort_unstable();

        brute_hits.clear();
        for e in &entries {
            if e.aabb.intersects(rect) {
                brute_hits.push(e.id);
            }
        }
        assert_eq!(bvh_hits, brute_hits, "rect mismatch for {rect:?}");
    }

    // 3. Test deferred O(N) refit + incremental updates vs brute-force.
    for i in (0..N).step_by(7) {
        let dx = rng.range(-15.0, 15.0);
        let dy = rng.range(-15.0, 15.0);
        entries[i].aabb.min[0] += dx;
        entries[i].aabb.max[0] += dx;
        entries[i].aabb.min[1] += dy;
        entries[i].aabb.max[1] += dy;
        bvh.set_leaf_aabb_deferred(i as u32, entries[i].aabb, None);
    }
    bvh.refit();

    for i in (1..N).step_by(97) {
        let cx = rng.range(0.0, 4000.0);
        let cy = rng.range(0.0, 4000.0);
        entries[i].aabb = Aabb2::from_center_half_size([cx, cy], [20.0, 20.0]);
        entries[i].z_index += 100;
        assert!(bvh.update_incremental(i as u32, entries[i].aabb, entries[i].z_index));
    }

    for _ in 0..150 {
        let p = [rng.range(0.0, 4000.0), rng.range(0.0, 4000.0)];
        bvh.query_point_into(p, &mut bvh_hits);
        bvh_hits.sort_unstable();
        brute_hits.clear();
        for e in &entries {
            if e.aabb.contains_point(p) {
                brute_hits.push(e.id);
            }
        }
        assert_eq!(bvh_hits, brute_hits, "post-update mismatch at {p:?}");
    }

    // Rebuild SDF BVH for combined broad + narrow phase zero-alloc measurement.
    build_element_bvh(&mut bvh, &elements, &mut entries_scratch, DEFAULT_ALPHA_EPS);

    // 4. Strict zero-allocation measurement on queries, refit, hit-testing, and region aggregation.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);

    for step in 0..200 {
        let p = [
            ((step * 73) % 4000) as f32,
            ((step * 137) % 4000) as f32,
        ];
        let rect = Aabb2::from_center_half_size(p, [60.0, 60.0]);

        bvh.query_point_into(p, &mut bvh_hits);
        let _ = bvh.query_point_slice(p, &mut slice_hits);
        let _ = bvh.query_point_top(p);
        bvh.query_rect_into(rect, &mut bvh_hits);
        let _ = bvh.query_rect_slice(rect, &mut slice_hits);
        let _ = hit_test_elements(&bvh, &elements, p, DEFAULT_ALPHA_EPS);
    }

    // Deferred O(N) refit + rebuild from pre-reserved buffers + opaque regions aggregation
    bvh.refit();
    build_element_bvh(&mut bvh, &elements, &mut entries_scratch, DEFAULT_ALPHA_EPS);
    compute_opaque_regions(&elements[..64], DEFAULT_ALPHA_EPS, &mut regions_out);

    COUNTING_ENABLED.store(false, Ordering::SeqCst);

    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(allocs, 0, "expected 0 heap allocations in BVH hot path, got {allocs}");
    assert_eq!(reallocs, 0, "expected 0 heap reallocs in BVH hot path, got {reallocs}");
}
