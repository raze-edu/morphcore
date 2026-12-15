//! Verifies zero heap allocations during 120Hz theme transitions and auto-contrast enforcement.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use morphcore_core::color::Oklch;
use morphcore_theme::{
    ThemeTransition, ThemeUbo, TokenId, DARK_OKLCH, HIGH_CONTRAST, LIGHT_OKLCH,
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

#[test]
fn theme_transition_120hz_and_auto_contrast_zero_allocations() {
    let mut ubo = DARK_OKLCH.to_ubo();
    let mut transition = ThemeTransition::new(&DARK_OKLCH, &LIGHT_OKLCH, 0.200);
    let mut custom = DARK_OKLCH;
    custom.set_oklch(TokenId::TextPrimary, Oklch::new(0.25, 0.02, 260.0, 1.0));

    // Warmup
    let dt = 1.0 / 120.0;
    let _ = transition.advance(dt, &mut ubo);

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ENABLED.store(true, Ordering::SeqCst);

    // 120Hz crossfade Dark -> Light, mid-flight retarget -> High Contrast, then snap & enforce
    for _ in 0..12 {
        let _ = transition.advance(dt, &mut ubo);
    }
    transition.set_target(&HIGH_CONTRAST, 0.200);
    while transition.advance(dt, &mut ubo) {}

    custom.enforce_auto_contrast();
    custom.write_ubo(&mut ubo);

    COUNTING_ENABLED.store(false, Ordering::SeqCst);

    assert_eq!(ALLOC_COUNT.load(Ordering::SeqCst), 0, "expected 0 heap allocs");
    assert_eq!(REALLOC_COUNT.load(Ordering::SeqCst), 0, "expected 0 heap reallocs");
    assert_eq!(std::mem::size_of::<ThemeUbo>(), 4096);
    assert_eq!(ubo, custom.to_ubo());
}
