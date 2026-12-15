//! MorphCore Live Interactive Win32 Windowed Demo
//!
//! Controls:
//! - Mouse Hover: Spring-driven scale lift (exact narrow-phase SDF hit-testing via DynamicBvh)
//! - Left Click: Morph the clicked shape (or toggle theme on the top-right pill)
//! - [T]: Smooth 120Hz 4KB ThemeUBO crossfade (Dark OKLCH -> Light OKLCH -> High Contrast)
//! - [Tab] / [Shift+Tab] / [Arrow Keys]: 2D spatial focus navigation with shape-conforming GPU focus ring
//! - [Enter] / [Space]: Activate / morph the currently focused element
//! - Resize window: Fluid relative layout reflows in real time
//! - [Esc]: Quit
//!
//! Optional CLI flag: `--smoke-frames N` renders N frames to the real Win32 swapchain and exits.

use std::time::{Duration, Instant};

use morphcore_core::color::Oklab;
use morphcore_core::gpu_types::{
    node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind,
};
use morphcore_core::spring::{SpringParams, SpringState};
use morphcore_events::focus::{FocusManager, FocusNode, FocusRect};
use morphcore_events::ring::{KeyCode, Modifiers};
use morphcore_geom::{
    DEFAULT_ALPHA_EPS, DynamicBvh, HitElement, HitGeometry, build_element_bvh, hit_test_elements,
};
use morphcore_gpu::msdf::{MsdfGlyphInstance, MsdfPipeline};
use morphcore_gpu::{GpuContext, MorphRenderer};
use morphcore_layout::{
    AlignItems, DisplayMode, Edges, FlexDirection, JustifyContent, LayoutSolver, LayoutStyle,
    LayoutViewport, parse_length,
};
use morphcore_media::text::{
    MsdfAtlas, MsdfConfig, ShapingOptions, TextAlign, TextShaper, load_system_font,
};
use morphcore_platform::{
    PlatformEvent, TransparencyMode, Win32Window, WindowConfig, enable_per_monitor_dpi_awareness,
};
use morphcore_theme::{
    DARK_OKLCH, HIGH_CONTRAST, LIGHT_OKLCH, ThemePalette, ThemeTransition, TokenId,
};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};

/// Owned raw Win32 handle wrapper so `wgpu::Surface<'static>` does not borrow `Win32Window`
/// across `window.poll_events(&mut events)`. Dropped explicitly before `Win32Window`.
struct OwnedWin32Handle {
    window: raw_window_handle::RawWindowHandle,
    display: raw_window_handle::RawDisplayHandle,
}

// SAFETY: Created and dropped strictly on the Win32 UI thread before `Win32Window` drops.
unsafe impl Send for OwnedWin32Handle {}
unsafe impl Sync for OwnedWin32Handle {}

impl HasWindowHandle for OwnedWin32Handle {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: `Win32Window` outlives `GpuSurface` (dropped explicitly at end of `main`).
        Ok(unsafe { WindowHandle::borrow_raw(self.window) })
    }
}

impl HasDisplayHandle for OwnedWin32Handle {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: Win32 display handle is valid for the lifetime of the process.
        Ok(unsafe { DisplayHandle::borrow_raw(self.display) })
    }
}

#[derive(Clone, Copy)]
struct InteractiveCard {
    id: u32,
    shape_a: ShapeKind,
    param0_a: f32,
    param1_a: f32,
    shape_b: ShapeKind,
    param0_b: f32,
    token_a: TokenId,
    token_b: TokenId,
    fill: FillKind,
    toggled: bool,
    morph_spring: SpringState,
    scale_spring: SpringState,
    rot_spring: SpringState,
    width_boost_spring: SpringState,
    is_hero: bool,
    is_theme_btn: bool,
}

impl InteractiveCard {
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: u32,
        shape_a: ShapeKind,
        param0_a: f32,
        param1_a: f32,
        shape_b: ShapeKind,
        param0_b: f32,
        token_a: TokenId,
        token_b: TokenId,
        fill: FillKind,
        is_hero: bool,
        is_theme_btn: bool,
    ) -> Self {
        Self {
            id,
            shape_a,
            param0_a,
            param1_a,
            shape_b,
            param0_b,
            token_a,
            token_b,
            fill,
            toggled: false,
            morph_spring: SpringState::settled_at(0.0),
            scale_spring: SpringState::settled_at(1.0),
            rot_spring: SpringState::settled_at(0.0),
            width_boost_spring: SpringState::settled_at(1.0),
            is_hero,
            is_theme_btn,
        }
    }

    fn toggle(&mut self, spring_params: SpringParams) {
        self.toggled = !self.toggled;
        let target_t = if self.toggled { 1.0 } else { 0.0 };
        self.morph_spring.retarget_with_params(target_t, spring_params);
        let target_rot = if self.toggled && !self.is_hero && !self.is_theme_btn {
            std::f32::consts::FRAC_PI_4
        } else {
            0.0
        };
        self.rot_spring.retarget_with_params(target_rot, spring_params);
        if self.is_hero {
            let target_w = if self.toggled { 2.6 } else { 1.0 };
            self.width_boost_spring
                .retarget_with_params(target_w, spring_params);
        }
    }

    fn set_hovered(&mut self, hovered: bool) {
        let target = if hovered { 1.09 } else { 1.0 };
        if (self.scale_spring.target - target).abs() > 1e-4 {
            self.scale_spring
                .retarget_with_params(target, SpringParams::new(380.0, 24.0, 1.0));
        }
    }

    fn step(&mut self, dt: f32) {
        self.morph_spring.step(dt);
        self.scale_spring.step(dt);
        self.rot_spring.step(dt);
        self.width_boost_spring.step(dt);
    }
}

fn parse_smoke_frames() -> Option<u32> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--smoke-frames"
            && let Some(val) = args.next()
            && let Ok(n) = val.parse::<u32>()
        {
            return Some(n.max(1));
        }
    }
    None
}

fn vk_to_keycode(vk: u16) -> Option<KeyCode> {
    match vk {
        0x09 => Some(KeyCode::Tab),
        0x0D => Some(KeyCode::Enter),
        0x1B => Some(KeyCode::Escape),
        0x20 => Some(KeyCode::Space),
        0x25 => Some(KeyCode::ArrowLeft),
        0x26 => Some(KeyCode::ArrowUp),
        0x27 => Some(KeyCode::ArrowRight),
        0x28 => Some(KeyCode::ArrowDown),
        _ => None,
    }
}

const THEMES: [(&str, &ThemePalette); 3] = [
    ("Dark OKLCH", &DARK_OKLCH),
    ("Light OKLCH", &LIGHT_OKLCH),
    ("High Contrast", &HIGH_CONTRAST),
];

fn main() {
    let smoke_frames = parse_smoke_frames();
    let _ = enable_per_monitor_dpi_awareness();

    let mut width = 1280u32;
    let mut height = 720u32;

    let mut window = Win32Window::create(WindowConfig {
        title: String::from("MorphCore Interactive Demo — Dark OKLCH"),
        width,
        height,
        borderless: false,
        transparency: TransparencyMode::Opaque,
        accept_file_drop: false,
        click_through: false,
        skip_taskbar: false,
        visible: true,
        ..Default::default()
    })
    .expect("failed to create Win32 window");

    let (cw, ch) = window.client_size();
    if cw > 0 && ch > 0 {
        width = cw;
        height = ch;
    }

    let (mut renderer, mut gpu_surface) = {
        let target = OwnedWin32Handle {
            window: window.raw_window_handle().expect("raw window handle"),
            display: window.raw_display_handle().expect("raw display handle"),
        };
        let (ctx, surface) =
            GpuContext::new_with_surface(target, width, height).expect("failed to init wgpu surface");
        let fmt = surface.config.format;
        (MorphRenderer::from_context(ctx, fmt), surface)
    };
    let surface_format = gpu_surface.config.format;

    println!(
        "MorphCore Interactive Demo running on {} ({:?}, {:?})",
        renderer.context.adapter_info.name,
        renderer.context.adapter_info.device_type,
        renderer.context.adapter_info.backend
    );

    // Setup MSDF typography HUD
    let font = load_system_font().ok();
    let mut shaper = TextShaper::new();
    let mut atlas = MsdfAtlas::new(512, 512, MsdfConfig::default());
    let mut msdf_pipeline = MsdfPipeline::new(
        &renderer.context.device,
        &renderer.context.queue,
        256,
        surface_format,
    );
    let mut last_atlas_gen = u64::MAX;

    // Setup responsive LayoutSolver
    let mut solver = LayoutSolver::with_capacity(32);
    let root = solver.add_root(LayoutStyle {
        display: DisplayMode::Flex,
        flex_direction: FlexDirection::Column,
        justify_content: JustifyContent::SpaceBetween,
        padding: Edges::all(parse_length("3.5vmin").unwrap()),
        row_gap: parse_length("2.5vh").unwrap(),
        width: parse_length("100%").unwrap(),
        height: parse_length("100%").unwrap(),
        ..Default::default()
    });

    let header = solver.add_node(
        root,
        LayoutStyle {
            display: DisplayMode::Flex,
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            padding: Edges::symmetric(parse_length("2vw").unwrap(), parse_length("1vh").unwrap()),
            width: parse_length("100%").unwrap(),
            height: parse_length("clamp(56dp, 10vh, 88dp)").unwrap(),
            ..Default::default()
        },
    );

    let brand_node = solver.add_node(
        header,
        LayoutStyle {
            width: parse_length("clamp(36dp, 6vmin, 56dp)").unwrap(),
            height: parse_length("clamp(36dp, 6vmin, 56dp)").unwrap(),
            aspect_ratio: Some(1.0),
            interactive: true,
            ..Default::default()
        },
    );

    let theme_btn_node = solver.add_node(
        header,
        LayoutStyle {
            width: parse_length("clamp(120dp, 16vw, 210dp)").unwrap(),
            height: parse_length("clamp(40dp, 6vh, 54dp)").unwrap(),
            interactive: true,
            ..Default::default()
        },
    );

    let stage = solver.add_node(
        root,
        LayoutStyle {
            display: DisplayMode::Flex,
            flex_direction: FlexDirection::Column,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            flex_grow: 1.0,
            width: parse_length("100%").unwrap(),
            ..Default::default()
        },
    );

    let hero_node = solver.add_node(
        stage,
        LayoutStyle {
            width: parse_length("clamp(96dp, 19vmin, 190dp)").unwrap(),
            height: parse_length("clamp(96dp, 19vmin, 190dp)").unwrap(),
            interactive: true,
            ..Default::default()
        },
    );

    let dock = solver.add_node(
        root,
        LayoutStyle {
            display: DisplayMode::Flex,
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceEvenly,
            align_items: AlignItems::Center,
            padding: Edges::symmetric(parse_length("2vw").unwrap(), parse_length("1.5vh").unwrap()),
            width: parse_length("100%").unwrap(),
            height: parse_length("clamp(108dp, 22vh, 190dp)").unwrap(),
            column_gap: parse_length("2vw").unwrap(),
            ..Default::default()
        },
    );

    let mut dock_nodes = Vec::with_capacity(4);
    for _ in 0..4 {
        dock_nodes.push(solver.add_node(
            dock,
            LayoutStyle {
                width: parse_length("clamp(74dp, 13vmin, 135dp)").unwrap(),
                height: parse_length("clamp(74dp, 13vmin, 135dp)").unwrap(),
                aspect_ratio: Some(1.0),
                interactive: true,
                ..Default::default()
            },
        ));
    }

    // Interactive cards (0 = theme btn, 1 = hero, 2..=5 = dock morph gallery)
    let mut cards = vec![
        InteractiveCard::new(
            1,
            ShapeKind::Capsule,
            0.0,
            0.0,
            ShapeKind::RoundedRect,
            12.0,
            TokenId::AccentPrimary,
            TokenId::AccentHover,
            FillKind::LinearGradient,
            false,
            true,
        ),
        InteractiveCard::new(
            2,
            ShapeKind::Circle,
            0.0,
            0.0,
            ShapeKind::Squircle,
            4.2,
            TokenId::AccentPrimary,
            TokenId::Success,
            FillKind::RadialGradient,
            true,
            false,
        ),
        InteractiveCard::new(
            3,
            ShapeKind::Circle,
            0.0,
            0.0,
            ShapeKind::Star,
            5.0,
            TokenId::Info,
            TokenId::AccentHover,
            FillKind::LinearGradient,
            false,
            false,
        ),
        InteractiveCard::new(
            4,
            ShapeKind::Squircle,
            4.0,
            0.0,
            ShapeKind::RegularPolygon,
            6.0,
            TokenId::Success,
            TokenId::Info,
            FillKind::LinearGradient,
            false,
            false,
        ),
        InteractiveCard::new(
            5,
            ShapeKind::Capsule,
            0.0,
            0.0,
            ShapeKind::RoundedRect,
            16.0,
            TokenId::Warning,
            TokenId::Danger,
            FillKind::LinearGradient,
            false,
            false,
        ),
        InteractiveCard::new(
            6,
            ShapeKind::Star,
            5.0,
            0.46,
            ShapeKind::Circle,
            0.0,
            TokenId::Danger,
            TokenId::Warning,
            FillKind::RadialGradient,
            false,
            false,
        ),
    ];
    let card_layout_ids = [
        theme_btn_node,
        hero_node,
        dock_nodes[0],
        dock_nodes[1],
        dock_nodes[2],
        dock_nodes[3],
    ];

    // Theme & Focus state
    let mut theme_idx = 0usize;
    let mut theme_transition = ThemeTransition::idle(THEMES[0].1);
    let mut theme_ubo = THEMES[0].1.to_ubo();
    renderer.update_theme(&theme_ubo);

    let mut focus_manager = FocusManager::new();
    let mut bvh = DynamicBvh::with_capacity(16);
    let mut bvh_entries = Vec::with_capacity(16);
    let mut events = Vec::with_capacity(64);
    let mut instances = Vec::with_capacity(16);
    let mut hud_quads = Vec::with_capacity(128);

    let spring_morph = SpringParams::new(280.0, 22.0, 1.0);
    let mut pointer_pos = [-1000.0f32, -1000.0f32];
    let mut layout_dirty = true;

    let start_time = Instant::now();
    let mut last_frame = Instant::now();
    let mut fps_timer = Instant::now();
    let mut fps_frames = 0u32;
    let mut total_frames = 0u32;

    while window.poll_events(&mut events) {
        if let Some(limit) = smoke_frames
            && total_frames >= limit
        {
            break;
        }

        let now = Instant::now();
        let dt = (now - last_frame).as_secs_f32().clamp(1.0 / 500.0, 0.05);
        last_frame = now;

        // 1. Re-solve fluid layout when resized
        if layout_dirty {
            let dpi = window.scale_factor();
            solver.solve(LayoutViewport::new(width as f32, height as f32, dpi, 16.0));
            let focus_nodes: Vec<FocusNode> = card_layout_ids
                .iter()
                .enumerate()
                .map(|(i, &lid)| {
                    let r = solver.get_layout(lid).unwrap().rect;
                    FocusNode::new(
                        morphcore_core::NodeId::from_raw((i as u64 + 1) | (1u64 << 32)),
                        FocusRect::new(r[0], r[1], r[2], r[3]),
                    )
                    .with_tab_index(i as i32)
                    .with_focusable(true)
                })
                .collect();
            focus_manager.set_nodes(focus_nodes);
            layout_dirty = false;
        }

        // Helper to build exact HitElements for the 6 interactive cards
        let build_hit_elements = |cards: &[InteractiveCard], solver: &LayoutSolver| -> Vec<HitElement<'static>> {
            cards
                .iter()
                .enumerate()
                .map(|(idx, card)| {
                    let r = solver.get_layout(card_layout_ids[idx]).unwrap().rect;
                    let scale = card.scale_spring.value;
                    let hw = (r[2] * 0.5) * scale * card.width_boost_spring.value;
                    let hh = (r[3] * 0.5) * scale;
                    HitElement {
                        id: card.id,
                        center: [r[0] + r[2] * 0.5, r[1] + r[3] * 0.5],
                        half_size: [hw, hh],
                        rotation_rad: card.rot_spring.value,
                        z_index: 10 + idx as i32,
                        alpha: 1.0,
                        visible: true,
                        geometry: HitGeometry::Sdf {
                            shape_a: card.shape_a,
                            shape_b: card.shape_b,
                            param0_a: card.param0_a,
                            param1_a: card.param1_a,
                            param0_b: card.param0_b,
                            morph_t: card.morph_spring.value.clamp(0.0, 1.0),
                            csg_op: CsgOp::None,
                            smooth_k: 0.0,
                        },
                    }
                })
                .collect()
        };

        // 2. Process Win32 input events
        let mut quit = false;
        let mut cycle_theme = false;
        for ev in events.drain(..) {
            match ev {
                PlatformEvent::Resized { width: nw, height: nh } if nw > 0 && nh > 0 => {
                    width = nw;
                    height = nh;
                    gpu_surface.resize(&renderer.context.device, width, height);
                    layout_dirty = true;
                }
                PlatformEvent::PointerMoved { x, y } => {
                    pointer_pos = [x, y];
                }
                PlatformEvent::PointerDown { x, y, button: 0 } => {
                    pointer_pos = [x, y];
                    let hit_elems = build_hit_elements(&cards, &solver);
                    build_element_bvh(&mut bvh, &hit_elems, &mut bvh_entries, DEFAULT_ALPHA_EPS);
                    if let Some(hit_id) =
                        hit_test_elements(&bvh, &hit_elems, [x, y], DEFAULT_ALPHA_EPS)
                        && let Some(card) = cards.iter_mut().find(|c| c.id == hit_id)
                    {
                        let focus_nid =
                            morphcore_core::NodeId::from_raw((hit_id as u64) | (1u64 << 32));
                        let _ = focus_manager.set_focus(Some(focus_nid));
                        if card.is_theme_btn {
                            cycle_theme = true;
                        }
                        card.toggle(spring_morph);
                    }
                }
                PlatformEvent::KeyDown { vk, shift } => {
                    if vk == 0x1B {
                        quit = true;
                    } else if vk == b'T' as u16 {
                        cycle_theme = true;
                    } else if let Some(kc) = vk_to_keycode(vk) {
                        if kc == KeyCode::Enter || kc == KeyCode::Space {
                            if let Some(focused) = focus_manager.current_focus() {
                                let target_id = focused.index();
                                if let Some(card) = cards.iter_mut().find(|c| c.id == target_id) {
                                    if card.is_theme_btn {
                                        cycle_theme = true;
                                    }
                                    card.toggle(spring_morph);
                                }
                            }
                        } else {
                            let mods = Modifiers {
                                shift,
                                ..Default::default()
                            };
                            let _ = focus_manager.handle_key(kc, mods);
                        }
                    }
                }
                PlatformEvent::CloseRequested | PlatformEvent::Destroyed => {
                    quit = true;
                }
                _ => {}
            }
        }
        if quit {
            break;
        }

        if cycle_theme {
            theme_idx = (theme_idx + 1) % THEMES.len();
            theme_transition.set_target(THEMES[theme_idx].1, 0.22);
        }

        // 3. Exact BVH hover check + advance springs & 120Hz ThemeTransition
        let hit_elems = build_hit_elements(&cards, &solver);
        build_element_bvh(&mut bvh, &hit_elems, &mut bvh_entries, DEFAULT_ALPHA_EPS);
        let hovered_id = hit_test_elements(&bvh, &hit_elems, pointer_pos, DEFAULT_ALPHA_EPS);

        for card in &mut cards {
            card.set_hovered(hovered_id == Some(card.id));
            card.step(dt);
        }

        theme_transition.advance(dt, &mut theme_ubo);
        renderer.update_theme(&theme_ubo);

        // 4. Pack GPU instances referencing 4KB ThemeUBO tokens
        instances.clear();

        let header_r = solver.get_layout(header).unwrap().rect;
        let dock_r = solver.get_layout(dock).unwrap().rect;
        let brand_r = solver.get_layout(brand_node).unwrap().rect;
        let stage_r = solver.get_layout(stage).unwrap().rect;

        // Background panels
        for &(r, shape, p0, tok_a, tok_b, blur) in &[
            (header_r, ShapeKind::Squircle, 18.0, TokenId::SurfaceElevated, TokenId::SurfaceSecondary, 14.0),
            (stage_r, ShapeKind::Squircle, 24.0, TokenId::SurfaceSecondary, TokenId::AccentSubtle, 18.0),
            (dock_r, ShapeKind::Squircle, 20.0, TokenId::SurfaceElevated, TokenId::SurfaceSecondary, 14.0),
            (brand_r, ShapeKind::Circle, 0.0, TokenId::AccentPrimary, TokenId::Info, 8.0),
        ] {
            instances.push(GpuNodeInstance {
                pos_size: [r[0] + r[2] * 0.5, r[1] + r[3] * 0.5, r[2] * 0.5, r[3] * 0.5],
                params_a: [p0, 0.0, blur, 0.0],
                params_b: [p0, 0.0, 0.0, 0.0],
                color_a: Oklab::WHITE.to_array(),
                color_b: Oklab::WHITE.to_array(),
                grad_geom: [-1.0, -0.5, 1.0, 0.5],
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                flags: [
                    GpuNodeInstance::pack_kinds(shape, shape, FillKind::LinearGradient, CsgOp::None),
                    GpuNodeInstance::pack_tokens(tok_a.0, tok_b.0),
                    node_flags::VISIBLE | node_flags::USE_TOKEN_A | node_flags::USE_TOKEN_B,
                    0,
                ],
            });
        }

        let focused_id = focus_manager.current_focus().map(|n| n.index());

        for (idx, card) in cards.iter().enumerate() {
            let r = solver.get_layout(card_layout_ids[idx]).unwrap().rect;
            let scale = card.scale_spring.value;
            let hw = (r[2] * 0.5) * scale * card.width_boost_spring.value;
            let hh = (r[3] * 0.5) * scale;
            let mut nflags = node_flags::VISIBLE | node_flags::USE_TOKEN_A | node_flags::USE_TOKEN_B;
            if focused_id == Some(card.id) {
                nflags |= node_flags::FOCUSED;
            }
            let t = card.morph_spring.value.clamp(0.0, 1.0);
            let (tok_a, tok_b) = if card.toggled {
                (card.token_b, card.token_a)
            } else {
                (card.token_a, card.token_b)
            };
            instances.push(GpuNodeInstance {
                pos_size: [r[0] + r[2] * 0.5, r[1] + r[3] * 0.5, hw, hh],
                params_a: [card.param0_a, card.param1_a, 16.0, 0.0],
                params_b: [card.param0_b, t, 0.0, card.rot_spring.value],
                color_a: Oklab::WHITE.to_array(),
                color_b: Oklab::WHITE.to_array(),
                grad_geom: [-1.0, -0.7, 1.0, 0.7],
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                flags: [
                    GpuNodeInstance::pack_kinds(card.shape_a, card.shape_b, card.fill, CsgOp::None),
                    GpuNodeInstance::pack_tokens(tok_a.0, tok_b.0),
                    nflags,
                    0,
                ],
            });
        }

        // 5. Prepare MSDF HUD text quads
        hud_quads.clear();
        if let Some(ref f) = font {
            let text_col = theme_ubo.get(TokenId::TextPrimary).to_array();
            let sub_col = theme_ubo.get(TokenId::TextSecondary).to_array();
            let btn_col = theme_ubo.get(TokenId::TextOnAccent).to_array();

            if let Ok(shaped_title) = shaper.shape(
                f,
                "MorphCore Live GPU Engine",
                &ShapingOptions {
                    font_size_px: (height as f32 * 0.036).clamp(18.0, 34.0),
                    ..Default::default()
                },
            ) {
                let _ = atlas.prepare_text_quads_into(
                    f,
                    &shaped_title,
                    [brand_r[0] + brand_r[2] + 18.0, header_r[1] + header_r[3] * 0.62],
                    text_col,
                    TextAlign::Left,
                    0.0,
                    &mut hud_quads,
                );
            }

            let theme_r = solver.get_layout(theme_btn_node).unwrap().rect;
            if let Ok(shaped_theme) = shaper.shape(
                f,
                THEMES[theme_idx].0,
                &ShapingOptions {
                    font_size_px: (height as f32 * 0.024).clamp(13.0, 22.0),
                    ..Default::default()
                },
            ) {
                let _ = atlas.prepare_text_quads_into(
                    f,
                    &shaped_theme,
                    [theme_r[0] + theme_r[2] * 0.5, theme_r[1] + theme_r[3] * 0.62],
                    btn_col,
                    TextAlign::Center,
                    0.0,
                    &mut hud_quads,
                );
            }

            if let Ok(shaped_hint) = shaper.shape(
                f,
                "Click shapes to morph  •  [T] Switch Theme  •  [Tab / Arrows] Focus Ring  •  [Enter] Activate  •  [Esc] Quit",
                &ShapingOptions {
                    font_size_px: (height as f32 * 0.022).clamp(12.0, 20.0),
                    ..Default::default()
                },
            ) {
                let _ = atlas.prepare_text_quads_into(
                    f,
                    &shaped_hint,
                    [width as f32 * 0.5, stage_r[1] + stage_r[3] - 18.0],
                    sub_col,
                    TextAlign::Center,
                    0.0,
                    &mut hud_quads,
                );
            }

            if atlas.generation() != last_atlas_gen {
                msdf_pipeline.upload_atlas(
                    &renderer.context.device,
                    &renderer.context.queue,
                    atlas.width(),
                    atlas.height(),
                    atlas.rgba8_pixels(),
                );
                last_atlas_gen = atlas.generation();
            }
        }

        // 6. Render SDF scene + MSDF HUD onto the Win32 swapchain surface
        let bg = theme_ubo.get(TokenId::SurfacePrimary).to_linear_srgb();
        let clear_color = wgpu::Color {
            r: bg.r as f64,
            g: bg.g as f64,
            b: bg.b as f64,
            a: 1.0,
        };
        let uniforms = FrameUniforms {
            viewport: [
                width as f32,
                height as f32,
                window.scale_factor(),
                start_time.elapsed().as_secs_f32(),
            ],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: theme_ubo.get(TokenId::FocusRing).to_array(),
            counts: [instances.len() as u32, 64, 0, 0],
        };

        let frame = match gpu_surface.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gpu_surface.reconfigure(&renderer.context.device);
                continue;
            }
            _ => continue,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        renderer.sdf_pipeline.upload_frame(
            &renderer.context.device,
            &renderer.context.queue,
            &uniforms,
            &instances,
        );

        let msdf_instances: &[MsdfGlyphInstance] = bytemuck::cast_slice(&hud_quads);
        if !msdf_instances.is_empty() {
            msdf_pipeline.upload_frame(
                &renderer.context.device,
                &renderer.context.queue,
                &uniforms,
                msdf_instances,
            );
        }

        let mut encoder =
            renderer
                .context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("morphcore_interactive_frame"),
                });

        renderer.sdf_pipeline.record_pass(
            &renderer.context.device,
            &mut encoder,
            &view,
            clear_color,
            surface_format,
            instances.len() as u32,
        );

        if !msdf_instances.is_empty() {
            msdf_pipeline.record_pass(
                &renderer.context.device,
                &mut encoder,
                &view,
                None,
                surface_format,
                msdf_instances.len() as u32,
            );
        }

        renderer.context.queue.submit(Some(encoder.finish()));
        renderer.context.queue.present(frame);

        total_frames += 1;
        fps_frames += 1;
        if fps_timer.elapsed() >= Duration::from_millis(500) {
            let fps = fps_frames as f64 / fps_timer.elapsed().as_secs_f64();
            window.set_title(&format!(
                "MorphCore Interactive Demo — {} | {:.0} FPS | {}x{}",
                THEMES[theme_idx].0, fps, width, height
            ));
            fps_frames = 0;
            fps_timer = Instant::now();
        }
    }

    if let Some(limit) = smoke_frames {
        println!("Smoke test completed cleanly ({total_frames}/{limit} live Win32 swapchain frames rendered).");
    }

    // Drop wgpu surface and device before destroying the underlying Win32 HWND.
    drop(msdf_pipeline);
    drop(gpu_surface);
    drop(renderer);
    drop(window);
}
