//! MorphCore thin OS platform layer & decoupled compositor thread.

pub mod chrome;
#[cfg(windows)]
pub mod clickthrough;
pub mod compositor;
pub mod error;
#[cfg(windows)]
pub mod win32;

pub use chrome::{
    ResizeEdge, WindowChromeRegistry, WindowControlElement, WindowControlRole, WindowCursor,
};
#[cfg(windows)]
pub use clickthrough::{
    RegionCombineOp, WindowRegionCache, WindowRegionShape, WindowShapeEntry,
    apply_opaque_window_region, apply_shaped_window_region, point_in_opaque_rects,
    reset_window_region, wm_nchittest_from_hit,
};
pub use compositor::{BoundedQueue, CompositorConfig, CompositorThread};
pub use error::PlatformError;

#[cfg(windows)]
pub use win32::{
    DpiAwareness, PlatformEvent, TransparencyMode, Win32Window, WindowConfig,
    dpi_to_scale_factor, enable_per_monitor_dpi_awareness, extract_dropped_files,
    prefers_reduced_motion, query_dpi_awareness, system_dpi,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    #[cfg(windows)]
    #[test]
    fn dpi_awareness_and_scale_query_work() {
        enable_per_monitor_dpi_awareness().expect("enabling Per-Monitor V2 DPI awareness should succeed");
        let awareness = query_dpi_awareness();
        assert_ne!(awareness, DpiAwareness::Unknown);

        let sys_dpi = system_dpi();
        assert!(sys_dpi >= 96);
        let scale = dpi_to_scale_factor(sys_dpi);
        assert!(scale >= 1.0 && scale.is_finite());

        assert!((dpi_to_scale_factor(120) - 1.25).abs() < 1e-6);
        assert!((dpi_to_scale_factor(168) - 1.75).abs() < 1e-6);
    }

    #[cfg(windows)]
    #[test]
    fn prefers_reduced_motion_does_not_panic() {
        let _reduced: bool = prefers_reduced_motion();
    }

    #[cfg(windows)]
    #[test]
    fn win32_borderless_transparent_window_and_raw_handles() {
        use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

        let mut window = Win32Window::create(WindowConfig {
            title: String::from("MorphCore Test Window"),
            width: 320,
            height: 240,
            borderless: true,
            transparency: TransparencyMode::DwmTransparent,
            accept_file_drop: true,
            click_through: false,
            skip_taskbar: true,
            visible: false,
            ..Default::default()
        })
        .expect("Win32Window creation should succeed");

        assert!(window.hwnd_isize() != 0);
        assert!(window.dpi() >= 96);
        assert!(window.scale_factor() >= 1.0);
        assert_eq!(window.client_size(), (320, 240));

        let wh = window.window_handle().expect("window handle should be valid");
        let dh = window.display_handle().expect("display handle should be valid");
        assert!(matches!(wh.as_raw(), RawWindowHandle::Win32(_)));
        assert!(matches!(dh.as_raw(), RawDisplayHandle::Windows(_)));
        assert!(matches!(
            window.raw_window_handle().expect("raw_window_handle"),
            RawWindowHandle::Win32(_)
        ));
        assert!(matches!(
            window.raw_display_handle().expect("raw_display_handle"),
            RawDisplayHandle::Windows(_)
        ));

        window.set_click_through(true).expect("enable click-through");
        window.set_click_through(false).expect("disable click-through");

        let mut events = Vec::new();
        assert!(window.poll_events(&mut events));
    }

    #[test]
    fn compositor_ticks_at_120hz_processes_commands_and_drops_cleanly() {
        let cmd_sum = Arc::new(AtomicU64::new(0));
        let closure_hits = Arc::new(AtomicUsize::new(0));
        let last_frame = Arc::new(AtomicU64::new(0));
        let tick_count = Arc::new(AtomicU64::new(0));

        let cmd_sum_c = Arc::clone(&cmd_sum);
        let last_frame_c = Arc::clone(&last_frame);
        let tick_count_c = Arc::clone(&tick_count);

        let start = Instant::now();
        let mut compositor = CompositorThread::spawn_with_commands(
            CompositorConfig::default(),
            move |bytes| {
                let sum: u64 = bytes.iter().map(|&b| b as u64).sum();
                cmd_sum_c.fetch_add(sum, Ordering::Relaxed);
            },
            move |dt_sec, frame_idx| {
                assert!(dt_sec > 0.0 && dt_sec.is_finite());
                last_frame_c.store(frame_idx, Ordering::Relaxed);
                tick_count_c.fetch_add(1, Ordering::Relaxed);
            },
        )
        .expect("CompositorThread should spawn");

        assert!(compositor.is_running());
        assert!((compositor.target_hz() - 120.0).abs() < f64::EPSILON);

        compositor
            .submit_bytes(&[10, 20, 30, 40])
            .expect("submit_bytes should succeed");
        let closure_hits_c = Arc::clone(&closure_hits);
        compositor
            .submit_closure(move || {
                closure_hits_c.fetch_add(1, Ordering::Relaxed);
            })
            .expect("submit_closure should succeed");

        std::thread::sleep(Duration::from_millis(250));
        let elapsed = start.elapsed().as_secs_f64();
        let frames = tick_count.load(Ordering::Acquire);
        let measured_hz = frames as f64 / elapsed;

        assert_eq!(cmd_sum.load(Ordering::Acquire), 100);
        assert_eq!(closure_hits.load(Ordering::Acquire), 1);
        assert!(compositor.frame_count() >= 1);
        // Expected ~30 frames in 250ms at 120Hz; allow generous CI/scheduler tolerance [75Hz..150Hz].
        assert!(
            (75.0..=150.0).contains(&measured_hz),
            "expected ~120Hz compositor pacing, measured {measured_hz:.1} Hz ({frames} frames in {elapsed:.3}s)"
        );

        compositor.shutdown();
        assert!(!compositor.is_running());
        assert!(matches!(
            compositor.submit_bytes(&[1]),
            Err(PlatformError::CompositorStopped(_))
        ));
    }

    #[test]
    fn compositor_drop_shuts_down_promptly_even_at_low_hz() {
        let ran = Arc::new(AtomicBool::new(false));
        let ran_c = Arc::clone(&ran);
        let compositor = CompositorThread::spawn(
            CompositorConfig {
                target_hz: 2.0, // 500ms period; Drop must wake the stop event immediately.
                ..Default::default()
            },
            move |_dt, _idx| {
                ran_c.store(true, Ordering::Release);
            },
        )
        .expect("spawn low-hz compositor");

        std::thread::sleep(Duration::from_millis(20));
        assert!(ran.load(Ordering::Acquire));

        let drop_start = Instant::now();
        drop(compositor);
        assert!(
            drop_start.elapsed() < Duration::from_millis(150),
            "RAII Drop shutdown took {:?}",
            drop_start.elapsed()
        );
    }

    #[cfg(windows)]
    #[test]
    fn win32_layered_window_works() {
        let window = Win32Window::create(WindowConfig {
            title: String::from("MorphCore Layered Test"),
            width: 200,
            height: 150,
            borderless: true,
            transparency: TransparencyMode::Layered { alpha: 200 },
            accept_file_drop: true,
            skip_taskbar: true,
            visible: false,
            ..Default::default()
        })
        .expect("layered Win32Window should succeed");

        assert_eq!(window.client_size(), (200, 150));
    }

    #[test]
    fn bounded_queue_fifo_wraparound_and_backpressure() {
        let q = BoundedQueue::with_capacity(4);
        assert_eq!(q.capacity(), 4);
        for i in 0..4 {
            assert!(q.try_push(i).is_ok());
        }
        assert_eq!(q.try_push(99), Err(99));

        for i in 0..4 {
            assert_eq!(q.try_pop(), Some(i));
        }
        assert_eq!(q.try_pop(), None);

        for round in 0..16 {
            assert!(q.try_push(round).is_ok());
            assert_eq!(q.try_pop(), Some(round));
        }
    }

    #[test]
    fn compositor_rejects_invalid_hz_and_handles_concurrent_producers() {
        let invalid = CompositorThread::spawn(
            CompositorConfig {
                target_hz: 0.0,
                ..Default::default()
            },
            |_, _| {},
        );
        assert!(matches!(invalid, Err(PlatformError::InvalidConfig(_))));

        let total = Arc::new(AtomicU64::new(0));
        let total_c = Arc::clone(&total);
        let compositor = Arc::new(
            CompositorThread::spawn_with_commands(
                CompositorConfig::default(),
                move |bytes| {
                    let sum: u64 = bytes.iter().map(|&b| b as u64).sum();
                    total_c.fetch_add(sum, Ordering::Relaxed);
                },
                |_, _| {},
            )
            .expect("spawn compositor"),
        );

        let mut producers = Vec::new();
        for t in 0..4u8 {
            let c = Arc::clone(&compositor);
            producers.push(std::thread::spawn(move || {
                for _ in 0..20 {
                    while c.submit_bytes(&[t + 1, 2, 3]).is_err() {
                        std::thread::yield_now();
                    }
                }
            }));
        }
        for p in producers {
            p.join().expect("producer join");
        }

        // Wait briefly for compositor to drain final batches.
        std::thread::sleep(Duration::from_millis(30));
        let expected: u64 = (0..4u64).map(|t| 20 * ((t + 1) + 2 + 3)).sum();
        assert_eq!(total.load(Ordering::Acquire), expected);
    }

    #[cfg(windows)]
    #[test]
    fn win32_clickthrough_region_and_nchittest() {
        use windows::Win32::Foundation::LRESULT;
        use windows::Win32::Graphics::Gdi::{
            CreateRectRgn, DeleteObject, GDI_REGION_TYPE, GetWindowRgn, NULLREGION, PtInRegion,
        };
        const REGION_ERROR: GDI_REGION_TYPE = GDI_REGION_TYPE(0);
        use windows::Win32::UI::WindowsAndMessaging::{HTCLIENT, HTTRANSPARENT};

        assert_eq!(wm_nchittest_from_hit(true), LRESULT(HTCLIENT as isize));
        assert_eq!(wm_nchittest_from_hit(false), LRESULT(HTTRANSPARENT as isize));

        let rects = [[10.0, 20.0, 90.0, 80.0], [150.0, 40.0, 220.0, 120.0]];
        assert!(point_in_opaque_rects(50.0, 50.0, &rects));
        assert!(point_in_opaque_rects(180.0, 90.0, &rects));
        assert!(!point_in_opaque_rects(110.0, 50.0, &rects));

        let window = Win32Window::create(WindowConfig {
            title: String::from("MorphCore ClickThrough Region Test"),
            width: 300,
            height: 200,
            borderless: true,
            transparency: TransparencyMode::DwmTransparent,
            accept_file_drop: false,
            click_through: false,
            skip_taskbar: true,
            visible: false,
            ..Default::default()
        })
        .expect("Win32Window creation should succeed");

        apply_opaque_window_region(window.hwnd(), &rects).expect("apply opaque region");

        let query_rgn = unsafe { CreateRectRgn(0, 0, 0, 0) };
        let rgn_type = unsafe { GetWindowRgn(window.hwnd(), query_rgn) };
        assert_ne!(rgn_type, REGION_ERROR);
        assert_ne!(rgn_type, NULLREGION);
        assert!(unsafe { PtInRegion(query_rgn, 50, 50) }.as_bool());
        assert!(unsafe { PtInRegion(query_rgn, 180, 90) }.as_bool());
        assert!(!unsafe { PtInRegion(query_rgn, 110, 50) }.as_bool());
        assert!(!unsafe { PtInRegion(query_rgn, 5, 5) }.as_bool());
        unsafe {
            let _ = DeleteObject(query_rgn.into());
        }

        // Empty region makes the whole window click-through
        apply_opaque_window_region(window.hwnd(), &[]).expect("apply empty opaque region");
        let empty_rgn = unsafe { CreateRectRgn(0, 0, 0, 0) };
        let empty_type = unsafe { GetWindowRgn(window.hwnd(), empty_rgn) };
        assert_eq!(empty_type, NULLREGION);
        unsafe {
            let _ = DeleteObject(empty_rgn.into());
        }

        // Reset restores full rectangular region (no custom window region)
        reset_window_region(window.hwnd()).expect("reset window region");
        let reset_rgn = unsafe { CreateRectRgn(0, 0, 0, 0) };
        let reset_type = unsafe { GetWindowRgn(window.hwnd(), reset_rgn) };
        assert_eq!(reset_type, REGION_ERROR);
        unsafe {
            let _ = DeleteObject(reset_rgn.into());
        }
    }

    #[cfg(windows)]
    #[test]
    fn shaped_window_region_supports_polygons_islands_and_cutout_holes() {
        use windows::Win32::Graphics::Gdi::{
            CreateRectRgn, DeleteObject, GetWindowRgn, PtInRegion,
        };

        let mut window = Win32Window::create(WindowConfig {
            title: String::from("MorphCore Shaped Window Test"),
            width: 400,
            height: 300,
            borderless: true,
            transparency: TransparencyMode::DwmTransparent,
            accept_file_drop: false,
            click_through: false,
            skip_taskbar: true,
            visible: false,
            ..Default::default()
        })
        .expect("Win32Window creation should succeed");

        assert!(window.is_borderless());
        window.set_borderless(false).expect("switch to framed");
        assert!(!window.is_borderless());
        window.set_borderless(true).expect("switch back to frameless");
        assert!(window.is_borderless());

        // Diamond polygon on left + detached floating ellipse on right + circular cutout hole in diamond
        let diamond = [[100.0, 20.0], [180.0, 150.0], [100.0, 280.0], [20.0, 150.0]];
        let shapes = [
            WindowShapeEntry::union_polygon(&diamond),
            WindowShapeEntry::union_ellipse([250.0, 80.0, 370.0, 200.0]),
            WindowShapeEntry::subtract_ellipse([75.0, 125.0, 125.0, 175.0]),
        ];

        let mut cache = WindowRegionCache::new();
        assert!(cache.apply_if_changed(window.hwnd(), &shapes).expect("first apply"));
        // Second identical apply should be a cached no-op
        assert!(!cache.apply_if_changed(window.hwnd(), &shapes).expect("cached apply"));

        let query = unsafe { CreateRectRgn(0, 0, 0, 0) };
        let _ = unsafe { GetWindowRgn(window.hwnd(), query) };

        // Inside diamond ring (away from cutout hole) -> hit
        assert!(unsafe { PtInRegion(query, 100, 60) }.as_bool());
        // Inside center cutout hole -> transparent / click-through!
        assert!(!unsafe { PtInRegion(query, 100, 150) }.as_bool());
        // Corner outside diamond -> transparent / click-through!
        assert!(!unsafe { PtInRegion(query, 10, 10) }.as_bool());
        // Empty gap between left diamond and right floating ellipse -> transparent / click-through!
        assert!(!unsafe { PtInRegion(query, 215, 150) }.as_bool());
        // Inside right detached floating ellipse island -> hit!
        assert!(unsafe { PtInRegion(query, 310, 140) }.as_bool());

        unsafe {
            let _ = DeleteObject(query.into());
        }
    }

    #[test]
    fn window_chrome_registry_resolves_drag_resize_and_action_priorities() {
        let mut reg = WindowChromeRegistry::with_capacity(16);
        reg.register_perimeter_resize_handles([0.0, 0.0, 1000.0, 700.0], 8.0, 18.0, 100, 10);
        reg.register(
            WindowControlElement::new(1, [0.0, 0.0, 1000.0, 48.0], WindowControlRole::DragMove)
                .with_priority(5),
        );
        reg.register(
            WindowControlElement::new(2, [950.0, 8.0, 32.0, 32.0], WindowControlRole::Close)
                .with_priority(20),
        );

        // Top-left corner hits NorthWest resize (priority 11 > DragMove priority 5)
        let nw = reg.hit_test(4.0, 4.0).expect("corner hit");
        assert_eq!(nw.role, WindowControlRole::Resize(ResizeEdge::NorthWest));
        assert_eq!(reg.cursor_at(4.0, 4.0), Some(WindowCursor::SizeNWSE));

        // Top-right close button (priority 20 > resize edge priority 10)
        let close = reg.hit_test(966.0, 20.0).expect("close hit");
        assert_eq!(close.role, WindowControlRole::Close);
        assert_eq!(reg.cursor_at(966.0, 20.0), Some(WindowCursor::Hand));

        // Middle of header bar hits DragMove
        let drag = reg.hit_test(450.0, 24.0).expect("drag hit");
        assert_eq!(drag.role, WindowControlRole::DragMove);
        assert_eq!(reg.cursor_at(450.0, 24.0), Some(WindowCursor::SizeAll));

        // Bottom-right corner hits SouthEast resize
        let se = reg.hit_test(995.0, 695.0).expect("se corner hit");
        assert_eq!(se.role, WindowControlRole::Resize(ResizeEdge::SouthEast));
        assert_eq!(reg.cursor_at(995.0, 695.0), Some(WindowCursor::SizeNWSE));
    }
}
