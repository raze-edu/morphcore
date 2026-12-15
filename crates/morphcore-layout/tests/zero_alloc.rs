//! Zero-allocation steady-state verification for `LayoutSolver::solve` using `CountingAlloc`.

use morphcore_layout::{
    AlignItems, AnchorEdge, AnchorTarget, Direction, DisplayMode, Edges, FlexDirection, FlexWrap,
    JustifyContent, LayoutSolver, LayoutStyle, LayoutViewport, Length, parse_length,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

static GLOBAL_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ENABLED.try_with(|enabled| {
            if enabled.get() {
                GLOBAL_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
                let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING_ENABLED.try_with(|enabled| {
            if enabled.get() {
                GLOBAL_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
                let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    COUNTING_ENABLED.with(|e| e.set(true));
    f();
    COUNTING_ENABLED.with(|e| e.set(false));
    THREAD_ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn steady_state_solve_performs_zero_heap_allocations() {
    let mut solver = LayoutSolver::with_capacity(256);

    let root = solver.add_root(
        LayoutStyle::default()
            .with_display(DisplayMode::Flex)
            .with_flex_direction(FlexDirection::Column)
            .with_size(Length::Vw(100.0), Length::Vh(100.0))
            .with_padding(Edges::all(Length::Vmin(2.0)))
            .with_gap(Length::Vmin(1.5)),
    );

    // Header row with RTL + calc() + clamp() + interactive 44x44 hit-slop
    let header = solver.add_node(
        root,
        LayoutStyle::default()
            .with_direction(Direction::Rtl)
            .with_size(Length::Percent(100.0), parse_length("clamp(48dp, 8vh, 96dp)").unwrap())
            .with_justify_content(JustifyContent::SpaceBetween)
            .with_align_items(AlignItems::Center),
    );
    let _logo = solver.add_node(
        header,
        LayoutStyle::default()
            .with_size(Length::Dp(32.0), Length::Dp(32.0))
            .with_interactive(true),
    );
    let title = solver.add_node(
        header,
        LayoutStyle::default()
            .with_size(parse_length("calc(50% - 2vmin)").unwrap(), Length::Rem(2.0)),
    );
    let _badge = solver.add_node(
        header,
        LayoutStyle::default()
            .with_size(Length::Dp(16.0), Length::Dp(16.0))
            .with_interactive(true)
            .attach(
                AnchorEdge::Start,
                AnchorTarget::Node(title),
                AnchorEdge::End,
                Length::Dp(8.0),
            ),
    );

    // CSS-Grid body with `fr` tracks, aspect-ratio lock, and 60 nested cards
    let grid = solver.add_node(
        root,
        LayoutStyle::default()
            .with_display(DisplayMode::Grid)
            .with_flex(1.0, 1.0)
            .with_size(Length::Percent(100.0), Length::Auto)
            .with_gap(Length::Dp(12.0)),
    );
    solver.set_grid_columns(grid, &[Length::Fr(1.0), Length::Fr(2.0), Length::Fr(1.0)]);
    solver.set_grid_rows(grid, &[Length::Fr(1.0), Length::Fr(1.0)]);

    for i in 0..6 {
        let card = solver.add_node(
            grid,
            LayoutStyle::default()
                .with_flex_wrap(FlexWrap::Wrap)
                .with_aspect_ratio(16.0 / 9.0),
        );
        for j in 0..4 {
            let _child = solver.add_node(
                card,
                LayoutStyle::default()
                    .with_size(Length::Percent(25.0), Length::Dp(20.0 + j as f32))
                    .with_interactive((i + j) % 2 == 0),
            );
        }
    }

    let viewports = [
        LayoutViewport::new(320.0, 480.0, 1.0, 16.0),
        LayoutViewport::new(1280.0, 720.0, 1.25, 16.0),
        LayoutViewport::new(1920.0, 1080.0, 1.75, 16.0),
        LayoutViewport::new(3840.0, 2160.0, 2.0, 18.0),
    ];

    // Verify 0 heap allocations even across repeated dynamic resizes!
    for &vp in &viewports {
        let allocs = measure_allocs(|| {
            solver.solve(vp);
        });
        assert_eq!(
            allocs, 0,
            "LayoutSolver::solve allocated {} times for viewport {:?}",
            allocs, vp
        );
    }

    // Verify parse_length itself also performs 0 heap allocations.
    let parse_allocs = measure_allocs(|| {
        let _ = parse_length("calc(50% - 2vmin + 1.5rem)").unwrap();
        let _ = parse_length("clamp(12dp, 2vw, 24dp)").unwrap();
    });
    assert_eq!(parse_allocs, 0, "parse_length performed heap allocations");
}
