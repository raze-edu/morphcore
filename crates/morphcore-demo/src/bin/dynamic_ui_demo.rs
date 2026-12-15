//! MorphCore Dynamic Multi-Screen & Shaped Frameless Interface Demo
//!
//! Showcases a fluid GPU-accelerated interface built on MorphCore's analytical SDFs,
//! MSDF typography, spring physics, 4KB OKLCH ThemeUBO, and Win32 frameless shaped windows:
//! - Frameless mode (`WS_POPUP` + `DwmTransparent`) toggleable live with `[F]` or top-bar button
//! - Flexible non-rectangular OS window shapes with **true OS click-through** (`SetWindowRgn`):
//!   1. `Floating Rounded`: Smooth 24px rounded frameless shell
//!   2. `Floating Islands`: Detached top bar, sliding sidebar, cards, inspector drawer & dropdowns
//!      with completely transparent click-through gaps exposing interactive windows behind!
//!   3. `Squircle Shell`: Organic continuous-curvature superellipse sampled from `morphcore-geom`
//!   4. `Chamfered Cut`: Faceted octagon silhouette with click-through corners
//!   5. `Portal Cutout`: Rounded shell with a live CSG `Subtract` click-through circular hole!
//! - Composable Window Control Elements (`WindowChromeRegistry` + `WindowControlRole`):
//!   - Drag-move title bar & grip pill (supports Windows Aero Snap)
//!   - 8-directional perimeter edge/corner resize zones + visible bottom-right corner resize grip
//!   - Native OS hover cursors (`SizeNWSE`, `SizeNESW`, `SizeWE`, `SizeNS`, `SizeAll`, `IBeam`, `Hand`)
//!   - Pin (Always-on-Top), Frame toggle, Minimize, Maximize/Restore, and Close controls
//! - 4 interactive screens (Overview, Inputs Studio, Menus & Morph, Settings), 2 sliding sidebars,
//!   floating layered Dropdown Menus, and diverse input controls.
//!
//! Controls:
//! - Drag top header / grip pill: Reposition window natively
//! - Drag window edges / bottom-right corner grip: Resize window natively
//! - `[1]`..`[4]`: Switch screens  |  `[B]`: Left Sidebar  |  `[I]`: Right Inspector Drawer
//! - `[T]`: Cycle OKLCH Theme  |  `[F]`: Toggle OS Frame  |  `[W]`: Cycle Window Shape  |  `[Esc]`: Close/Quit
//!
//! CLI flags:
//! - `--framed`: Start with a standard native OS window frame instead of frameless
//! - `--smoke-frames N`: Render N frames on the live Win32 swapchain and exit cleanly
//! - `--capture-dir DIR`: Render 5 offscreen PNG snapshots (with real alpha transparency!) and exit

use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use morphcore_core::color::Oklab;
use morphcore_core::gpu_types::{
    node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind,
};
use morphcore_core::spring::{SpringParams, SpringState};
use morphcore_geom::sample_sdf_world_contour;
use morphcore_gpu::msdf::{MsdfGlyphInstance, MsdfPipeline};
use morphcore_gpu::{GpuContext, MorphRenderer, OffscreenTarget};
use morphcore_media::text::{
    FontFace, MsdfAtlas, MsdfConfig, MsdfGlyphQuad, ShapingOptions, TextAlign, TextShaper,
    load_system_font,
};
use morphcore_platform::{
    PlatformEvent, ResizeEdge, TransparencyMode, Win32Window, WindowChromeRegistry, WindowConfig,
    WindowControlElement, WindowControlRole, WindowCursor, WindowRegionCache, WindowShapeEntry,
    enable_per_monitor_dpi_awareness,
};
use morphcore_theme::{
    DARK_OKLCH, HIGH_CONTRAST, LIGHT_OKLCH, ThemePalette, ThemeTransition, ThemeUbo, TokenId,
};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};

// ---------------------------------------------------------------------------
// Win32 surface handle wrapper
// ---------------------------------------------------------------------------

struct OwnedWin32Handle {
    window: raw_window_handle::RawWindowHandle,
    display: raw_window_handle::RawDisplayHandle,
}

unsafe impl Send for OwnedWin32Handle {}
unsafe impl Sync for OwnedWin32Handle {}

impl HasWindowHandle for OwnedWin32Handle {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        Ok(unsafe { WindowHandle::borrow_raw(self.window) })
    }
}

impl HasDisplayHandle for OwnedWin32Handle {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(unsafe { DisplayHandle::borrow_raw(self.display) })
    }
}

// ---------------------------------------------------------------------------
// Geometry & Layered Compositing Helper
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl Rect {
    const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.w && py >= self.y && py <= self.y + self.h
    }

    fn cx(self) -> f32 {
        self.x + self.w * 0.5
    }

    fn cy(self) -> f32 {
        self.y + self.h * 0.5
    }

    fn inset(self, pad: f32) -> Self {
        Self::new(
            self.x + pad,
            self.y + pad,
            (self.w - pad * 2.0).max(0.0),
            (self.h - pad * 2.0).max(0.0),
        )
    }

    fn to_bounds(self) -> [f32; 4] {
        [self.x, self.y, self.x + self.w, self.y + self.h]
    }

    fn to_xywh(self) -> [f32; 4] {
        [self.x, self.y, self.w, self.h]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Layer {
    Screen = 0,
    Chrome = 1,
    Drawer = 2,
    Overlay = 3,
}

const LAYER_COUNT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Screen {
    Overview = 0,
    Inputs = 1,
    Menus = 2,
    Settings = 3,
}

impl Screen {
    const ALL: [Self; 4] = [Self::Overview, Self::Inputs, Self::Menus, Self::Settings];

    const fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Inputs => "Inputs Studio",
            Self::Menus => "Menus & Morph",
            Self::Settings => "Settings",
        }
    }

    const fn short_label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Inputs => "Inputs",
            Self::Menus => "Menus & Morph",
            Self::Settings => "Settings",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowShapeMode {
    FloatingRounded = 0,
    FloatingIslands = 1,
    SquircleShell = 2,
    ChamferedCut = 3,
    PortalCutout = 4,
}

impl WindowShapeMode {
    const COUNT: usize = 5;

    const fn from_index(i: usize) -> Self {
        match i % Self::COUNT {
            0 => Self::FloatingRounded,
            1 => Self::FloatingIslands,
            2 => Self::SquircleShell,
            3 => Self::ChamferedCut,
            _ => Self::PortalCutout,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::FloatingRounded => "Floating Rounded",
            Self::FloatingIslands => "Floating Islands",
            Self::SquircleShell => "Squircle Shell",
            Self::ChamferedCut => "Chamfered Cut",
            Self::PortalCutout => "Portal Cutout",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextFieldId {
    Search,
    DisplayName,
    WorkspaceHandle,
    ApiSecret,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SliderId {
    Stiffness,
    Roundness,
    HeroRotation,
    HeroScale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DropdownId {
    Environment,
    ShapePreset,
    FillStyle,
    SpringFeel,
    ThemePalette,
    NotifyChannel,
    WindowShape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HitAction {
    ToggleLeftSidebar,
    ToggleRightDrawer,
    CloseRightDrawer,
    SelectScreen(Screen),
    CycleTheme,
    CycleWindowShape,
    WindowRole(WindowControlRole),
    FocusTextField(TextFieldId),
    ClearTextField(TextFieldId),
    TogglePasswordReveal,
    StartSlider(SliderId),
    StepperDelta(i32),
    ToggleSwitch(usize),
    ToggleCheckbox(usize),
    SelectRadio(usize),
    ToggleChip(usize),
    SelectSegment(usize),
    ToggleDropdown(DropdownId),
    SelectDropdownItem(DropdownId, usize),
    DeployPreview,
    MorphHero,
    RandomizeMorph,
    ResetAll,
    SaveSettings,
    ClearLog,
    DrawerBackdrop,
}

#[derive(Clone, Copy, Debug)]
struct HitTarget {
    rect: Rect,
    layer: usize,
    action: HitAction,
}

#[derive(Clone, Copy, Debug)]
struct OpenDropdownVisual {
    id: DropdownId,
    trigger: Rect,
}

/// Owned region silhouette primitive collected per frame for OS `SetWindowRgn` click-through.
#[derive(Clone, Debug)]
enum OwnedRegionPiece {
    UnionRoundRect { rect: [f32; 4], radius: f32 },
    UnionPolygon(Vec<[f32; 2]>),
    SubtractEllipse([f32; 4]),
}

// ---------------------------------------------------------------------------
// Static Option Lists
// ---------------------------------------------------------------------------

const THEMES: [(&str, &ThemePalette); 3] = [
    ("Dark OKLCH", &DARK_OKLCH),
    ("Light OKLCH", &LIGHT_OKLCH),
    ("High Contrast", &HIGH_CONTRAST),
];

const WINDOW_SHAPE_OPTIONS: [&str; 5] = [
    "Floating Rounded",
    "Floating Islands",
    "Squircle Shell",
    "Chamfered Cut",
    "Portal Cutout",
];

const ENV_OPTIONS: [&str; 4] = ["Production", "Staging", "Development", "Local Sandbox"];
const SHAPE_OPTIONS: [(&str, ShapeKind, f32, f32); 6] = [
    ("Squircle", ShapeKind::Squircle, 4.2, 0.0),
    ("Circle", ShapeKind::Circle, 0.0, 0.0),
    ("Rounded Rect", ShapeKind::RoundedRect, 22.0, 0.0),
    ("Hexagon", ShapeKind::RegularPolygon, 6.0, 0.0),
    ("5-Point Star", ShapeKind::Star, 5.0, 0.46),
    ("Capsule", ShapeKind::Capsule, 0.0, 0.0),
];
const FILL_OPTIONS: [(&str, FillKind); 6] = [
    ("Linear Gradient", FillKind::LinearGradient),
    ("Radial Gradient", FillKind::RadialGradient),
    ("Conic Gradient", FillKind::ConicGradient),
    ("Mesh Gradient", FillKind::MeshGradient),
    ("Procedural Wave", FillKind::Procedural),
    ("Solid Fill", FillKind::Solid),
];
const SPRING_PRESETS: [(&str, f32, f32); 4] = [
    ("Snappy", 380.0, 28.0),
    ("Bouncy", 300.0, 14.0),
    ("Silky", 180.0, 22.0),
    ("Instant", 800.0, 56.0),
];
const NOTIFY_OPTIONS: [&str; 4] = [
    "In-App Toast",
    "Email Digest",
    "Slack Webhook",
    "Silent Mode",
];
const RADIO_OPTIONS: [&str; 3] = ["Eco 60Hz", "Balanced", "Ultra 120Hz"];
const CHIP_LABELS: [&str; 6] = ["SDF", "OKLCH", "Springs", "MSDF", "BVH", "Shaders"];
const SEGMENT_LABELS: [&str; 3] = ["Viewer", "Editor", "Admin"];
const SWITCH_LABELS: [&str; 3] = [
    "Live Motion Physics",
    "Compact Density",
    "Elevation Shadows",
];
const CHECKBOX_LABELS: [&str; 3] = [
    "Auto-Save Drafts",
    "Activity Audit Log",
    "Keyboard Shortcuts",
];

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------

struct AppState {
    screen: Screen,
    screen_slide: SpringState,
    tab_pill_x: SpringState,
    nav_indicator_y: SpringState,

    // Frameless & Shaped Window State
    frameless: bool,
    always_on_top: bool,
    window_shape: WindowShapeMode,
    window_pos: [i32; 2],
    window_size: [u32; 2],
    pending_window_role: Option<WindowControlRole>,

    // Sliding sidebars
    left_sidebar_open: bool,
    left_sidebar_t: SpringState,
    right_drawer_open: bool,
    right_drawer_t: SpringState,

    // Theme
    theme_idx: usize,
    theme_transition: ThemeTransition,
    theme_ubo: ThemeUbo,

    // Dropdowns
    open_dropdown: Option<DropdownId>,
    dropdown_t: SpringState,
    env_idx: usize,
    shape_idx: usize,
    fill_idx: usize,
    spring_preset_idx: usize,
    notify_idx: usize,

    // Text inputs
    focused_text: Option<TextFieldId>,
    search_text: String,
    display_name: String,
    workspace_handle: String,
    api_secret: String,
    password_visible: bool,

    // Sliders & Numeric stepper
    stiffness: f32,     // 120..=600
    roundness: f32,     // 2..=26
    hero_rotation: f32, // 0..=360 deg
    hero_scale: f32,    // 0.55..=1.25
    workers: i32,       // 1..=12
    dragging_slider: Option<SliderId>,
    slider_tracks: [Rect; 4],

    // Toggles, Checkboxes, Radios, Chips, Segmented Control
    switches: [bool; 3],
    switch_springs: [SpringState; 3],
    checkboxes: [bool; 3],
    radio_idx: usize,
    chips: [bool; 6],
    segment_idx: usize,
    segment_pill_t: SpringState,

    // Morph stage state
    hero_morphed: bool,
    hero_morph_t: SpringState,
    overview_orb_morphed: bool,
    overview_orb_t: SpringState,

    // Floating toast & inspector activity log
    toast_text: String,
    toast_timer: f32,
    toast_t: SpringState,
    activity_log: VecDeque<String>,
    log_scroll: usize,

    // Pointer & hover
    pointer_pos: [f32; 2],
    hovered: Option<HitAction>,
    elapsed: f32,
}

impl AppState {
    fn new(frameless: bool) -> Self {
        let mut s = Self {
            screen: Screen::Overview,
            screen_slide: SpringState::settled_at(0.0),
            tab_pill_x: SpringState::settled_at(0.0),
            nav_indicator_y: SpringState::settled_at(0.0),

            frameless,
            always_on_top: false,
            window_shape: WindowShapeMode::FloatingRounded,
            window_pos: [80, 50],
            window_size: [1360, 820],
            pending_window_role: None,

            left_sidebar_open: true,
            left_sidebar_t: SpringState::settled_at(1.0),
            right_drawer_open: false,
            right_drawer_t: SpringState::settled_at(0.0),

            theme_idx: 0,
            theme_transition: ThemeTransition::idle(THEMES[0].1),
            theme_ubo: THEMES[0].1.to_ubo(),

            open_dropdown: None,
            dropdown_t: SpringState::settled_at(0.0),
            env_idx: 0,
            shape_idx: 0,
            fill_idx: 0,
            spring_preset_idx: 0,
            notify_idx: 0,

            focused_text: None,
            search_text: String::new(),
            display_name: String::from("Ada Lovelace"),
            workspace_handle: String::from("morph-studio"),
            api_secret: String::from("mc_live_9482x"),
            password_visible: false,

            stiffness: 340.0,
            roundness: 14.0,
            hero_rotation: 12.0,
            hero_scale: 0.92,
            workers: 6,
            dragging_slider: None,
            slider_tracks: [Rect::default(); 4],

            switches: [true, false, true],
            switch_springs: [
                SpringState::settled_at(1.0),
                SpringState::settled_at(0.0),
                SpringState::settled_at(1.0),
            ],
            checkboxes: [true, true, true],
            radio_idx: 2,
            chips: [true, true, true, true, false, false],
            segment_idx: 1,
            segment_pill_t: SpringState::settled_at(1.0),

            hero_morphed: false,
            hero_morph_t: SpringState::settled_at(0.0),
            overview_orb_morphed: false,
            overview_orb_t: SpringState::settled_at(0.0),

            toast_text: String::new(),
            toast_timer: 0.0,
            toast_t: SpringState::settled_at(0.0),
            activity_log: VecDeque::with_capacity(32),
            log_scroll: 0,

            pointer_pos: [-1000.0, -1000.0],
            hovered: None,
            elapsed: 0.0,
        };
        s.push_log(if frameless {
            "Frameless shaped window ready (click-through active)"
        } else {
            "Framed window ready (press [F] for frameless)"
        });
        s.push_log("120Hz SDF & MSDF pipelines ready");
        s
    }

    fn spring_params(&self) -> SpringParams {
        if !self.switches[0] {
            return SpringParams::new(1400.0, 75.0, 1.0);
        }
        let (_, _, base_damp) = SPRING_PRESETS[self.spring_preset_idx];
        let damp = (base_damp * (self.stiffness / 340.0).sqrt()).clamp(10.0, 64.0);
        SpringParams::new(self.stiffness, damp, 1.0)
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        if !self.checkboxes[1] {
            return;
        }
        let secs = self.elapsed as u32;
        let entry = format!("[{:02}:{:02}] {}", secs / 60, secs % 60, msg.into());
        self.activity_log.push_front(entry);
        while self.activity_log.len() > 28 {
            self.activity_log.pop_back();
        }
        self.log_scroll = 0;
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast_text = msg.into();
        self.toast_timer = 3.2;
        self.toast_t
            .retarget_with_params(1.0, self.spring_params());
    }

    fn set_screen(&mut self, next: Screen) {
        if self.screen == next {
            return;
        }
        let dir = if next.index() > self.screen.index() {
            1.0
        } else {
            -1.0
        };
        self.screen = next;
        self.open_dropdown = None;
        self.focused_text = None;
        let sp = self.spring_params();
        self.screen_slide.value = dir * 34.0;
        self.screen_slide.velocity = 0.0;
        self.screen_slide.retarget_with_params(0.0, sp);
        self.tab_pill_x
            .retarget_with_params(next.index() as f32, sp);
        self.nav_indicator_y
            .retarget_with_params(next.index() as f32, sp);
        self.push_log(format!("Screen -> {}", next.label()));
    }

    fn set_theme(&mut self, idx: usize) {
        self.theme_idx = idx % THEMES.len();
        self.theme_transition
            .set_target(THEMES[self.theme_idx].1, 0.24);
        self.push_log(format!("Theme -> {}", THEMES[self.theme_idx].0));
    }

    fn set_window_shape(&mut self, mode: WindowShapeMode) {
        self.window_shape = mode;
        if !self.frameless {
            self.pending_window_role = Some(WindowControlRole::ToggleFrameless);
        }
        self.push_log(format!("Window shape -> {}", mode.label()));
        self.show_toast(format!("Window shape: {} (true OS click-through)", mode.label()));
    }

    fn toggle_left_sidebar(&mut self) {
        self.left_sidebar_open = !self.left_sidebar_open;
        let target = if self.left_sidebar_open { 1.0 } else { 0.0 };
        self.left_sidebar_t
            .retarget_with_params(target, self.spring_params());
        self.push_log(if self.left_sidebar_open {
            "Left sidebar expanded"
        } else {
            "Left sidebar collapsed"
        });
    }

    fn set_right_drawer(&mut self, open: bool) {
        if self.right_drawer_open == open {
            return;
        }
        self.right_drawer_open = open;
        if open {
            self.open_dropdown = None;
        }
        let target = if open { 1.0 } else { 0.0 };
        self.right_drawer_t
            .retarget_with_params(target, self.spring_params());
        self.push_log(if open {
            "Inspector drawer opened"
        } else {
            "Inspector drawer closed"
        });
    }

    fn toggle_dropdown(&mut self, id: DropdownId) {
        if self.open_dropdown == Some(id) {
            self.open_dropdown = None;
            self.dropdown_t
                .retarget_with_params(0.0, self.spring_params());
        } else {
            self.open_dropdown = Some(id);
            self.focused_text = None;
            self.dropdown_t.value = 0.0;
            self.dropdown_t.velocity = 0.0;
            self.dropdown_t
                .retarget_with_params(1.0, self.spring_params());
        }
    }

    fn dropdown_options(id: DropdownId) -> &'static [&'static str] {
        match id {
            DropdownId::Environment => &ENV_OPTIONS,
            DropdownId::ShapePreset => &[
                SHAPE_OPTIONS[0].0,
                SHAPE_OPTIONS[1].0,
                SHAPE_OPTIONS[2].0,
                SHAPE_OPTIONS[3].0,
                SHAPE_OPTIONS[4].0,
                SHAPE_OPTIONS[5].0,
            ],
            DropdownId::FillStyle => &[
                FILL_OPTIONS[0].0,
                FILL_OPTIONS[1].0,
                FILL_OPTIONS[2].0,
                FILL_OPTIONS[3].0,
                FILL_OPTIONS[4].0,
                FILL_OPTIONS[5].0,
            ],
            DropdownId::SpringFeel => &[
                SPRING_PRESETS[0].0,
                SPRING_PRESETS[1].0,
                SPRING_PRESETS[2].0,
                SPRING_PRESETS[3].0,
            ],
            DropdownId::ThemePalette => &[THEMES[0].0, THEMES[1].0, THEMES[2].0],
            DropdownId::NotifyChannel => &NOTIFY_OPTIONS,
            DropdownId::WindowShape => &WINDOW_SHAPE_OPTIONS,
        }
    }

    fn dropdown_selected(&self, id: DropdownId) -> usize {
        match id {
            DropdownId::Environment => self.env_idx,
            DropdownId::ShapePreset => self.shape_idx,
            DropdownId::FillStyle => self.fill_idx,
            DropdownId::SpringFeel => self.spring_preset_idx,
            DropdownId::ThemePalette => self.theme_idx,
            DropdownId::NotifyChannel => self.notify_idx,
            DropdownId::WindowShape => self.window_shape as usize,
        }
    }

    fn select_dropdown(&mut self, id: DropdownId, item_idx: usize) {
        let label = Self::dropdown_options(id)
            .get(item_idx)
            .copied()
            .unwrap_or("");
        match id {
            DropdownId::Environment => {
                self.env_idx = item_idx;
                self.push_log(format!("Environment -> {label}"));
            }
            DropdownId::ShapePreset => {
                self.shape_idx = item_idx;
                self.push_log(format!("Shape -> {label}"));
            }
            DropdownId::FillStyle => {
                self.fill_idx = item_idx;
                self.push_log(format!("Fill -> {label}"));
            }
            DropdownId::SpringFeel => {
                self.spring_preset_idx = item_idx;
                self.stiffness = SPRING_PRESETS[item_idx].1.clamp(120.0, 600.0);
                self.push_log(format!("Spring preset -> {label}"));
            }
            DropdownId::ThemePalette => {
                self.set_theme(item_idx);
            }
            DropdownId::NotifyChannel => {
                self.notify_idx = item_idx;
                self.push_log(format!("Notifications -> {label}"));
            }
            DropdownId::WindowShape => {
                self.set_window_shape(WindowShapeMode::from_index(item_idx));
            }
        }
        self.open_dropdown = None;
        self.dropdown_t
            .retarget_with_params(0.0, self.spring_params());
    }

    fn text_field_mut(&mut self, id: TextFieldId) -> &mut String {
        match id {
            TextFieldId::Search => &mut self.search_text,
            TextFieldId::DisplayName => &mut self.display_name,
            TextFieldId::WorkspaceHandle => &mut self.workspace_handle,
            TextFieldId::ApiSecret => &mut self.api_secret,
        }
    }

    fn update_slider_from_x(&mut self, id: SliderId, px: f32) {
        let track = self.slider_tracks[id as usize];
        if track.w <= 1.0 {
            return;
        }
        let t = ((px - track.x) / track.w).clamp(0.0, 1.0);
        match id {
            SliderId::Stiffness => self.stiffness = 120.0 + t * 480.0,
            SliderId::Roundness => self.roundness = 2.0 + t * 24.0,
            SliderId::HeroRotation => self.hero_rotation = t * 360.0,
            SliderId::HeroScale => self.hero_scale = 0.55 + t * 0.70,
        }
    }

    fn reset_all(&mut self) {
        self.env_idx = 0;
        self.shape_idx = 0;
        self.fill_idx = 0;
        self.spring_preset_idx = 0;
        self.notify_idx = 0;
        self.window_shape = WindowShapeMode::FloatingRounded;
        self.search_text.clear();
        self.display_name = String::from("Ada Lovelace");
        self.workspace_handle = String::from("morph-studio");
        self.api_secret = String::from("mc_live_9482x");
        self.password_visible = false;
        self.stiffness = 340.0;
        self.roundness = 14.0;
        self.hero_rotation = 12.0;
        self.hero_scale = 0.92;
        self.workers = 6;
        self.switches = [true, false, true];
        let sp = self.spring_params();
        for (i, &on) in self.switches.iter().enumerate() {
            self.switch_springs[i].retarget_with_params(if on { 1.0 } else { 0.0 }, sp);
        }
        self.checkboxes = [true, true, true];
        self.radio_idx = 2;
        self.chips = [true, true, true, true, false, false];
        self.segment_idx = 1;
        self.segment_pill_t.retarget_with_params(1.0, sp);
        self.hero_morphed = false;
        self.hero_morph_t.retarget_with_params(0.0, sp);
        self.set_theme(0);
        self.push_log("All controls reset to defaults");
        self.show_toast("All controls restored to default values");
    }

    fn handle_action(&mut self, action: HitAction) {
        let sp = self.spring_params();
        match action {
            HitAction::ToggleLeftSidebar => self.toggle_left_sidebar(),
            HitAction::ToggleRightDrawer => self.set_right_drawer(!self.right_drawer_open),
            HitAction::CloseRightDrawer | HitAction::DrawerBackdrop => {
                self.set_right_drawer(false);
            }
            HitAction::SelectScreen(scr) => self.set_screen(scr),
            HitAction::CycleTheme => self.set_theme((self.theme_idx + 1) % THEMES.len()),
            HitAction::CycleWindowShape => {
                let next = WindowShapeMode::from_index(self.window_shape as usize + 1);
                self.set_window_shape(next);
            }
            HitAction::WindowRole(role) => {
                self.pending_window_role = Some(role);
            }
            HitAction::FocusTextField(tf) => {
                self.focused_text = Some(tf);
            }
            HitAction::ClearTextField(tf) => {
                self.text_field_mut(tf).clear();
                self.focused_text = Some(tf);
            }
            HitAction::TogglePasswordReveal => {
                self.password_visible = !self.password_visible;
                self.push_log(if self.password_visible {
                    "Secret token revealed"
                } else {
                    "Secret token masked"
                });
            }
            HitAction::StartSlider(sid) => {
                self.dragging_slider = Some(sid);
                self.update_slider_from_x(sid, self.pointer_pos[0]);
            }
            HitAction::StepperDelta(delta) => {
                self.workers = (self.workers + delta).clamp(1, 12);
                self.push_log(format!("Workers -> {} nodes", self.workers));
            }
            HitAction::ToggleSwitch(i) => {
                self.switches[i] = !self.switches[i];
                let target = if self.switches[i] { 1.0 } else { 0.0 };
                self.switch_springs[i].retarget_with_params(target, sp);
                self.push_log(format!(
                    "{}: {}",
                    SWITCH_LABELS[i],
                    if self.switches[i] { "ON" } else { "OFF" }
                ));
            }
            HitAction::ToggleCheckbox(i) => {
                self.checkboxes[i] = !self.checkboxes[i];
                self.push_log(format!(
                    "{}: {}",
                    CHECKBOX_LABELS[i],
                    if self.checkboxes[i] { "Checked" } else { "Off" }
                ));
            }
            HitAction::SelectRadio(i) => {
                self.radio_idx = i;
                self.push_log(format!("Render priority -> {}", RADIO_OPTIONS[i]));
            }
            HitAction::ToggleChip(i) => {
                self.chips[i] = !self.chips[i];
                self.push_log(format!(
                    "Filter {}: {}",
                    CHIP_LABELS[i],
                    if self.chips[i] { "ON" } else { "OFF" }
                ));
            }
            HitAction::SelectSegment(i) => {
                self.segment_idx = i;
                self.segment_pill_t.retarget_with_params(i as f32, sp);
                self.push_log(format!("Access role -> {}", SEGMENT_LABELS[i]));
            }
            HitAction::ToggleDropdown(id) => self.toggle_dropdown(id),
            HitAction::SelectDropdownItem(id, idx) => self.select_dropdown(id, idx),
            HitAction::DeployPreview => {
                let env = ENV_OPTIONS[self.env_idx];
                let msg = format!("Deployed to {env} ({})", self.window_shape.label());
                self.push_log(msg.clone());
                self.show_toast(msg);
                self.overview_orb_morphed = !self.overview_orb_morphed;
                self.overview_orb_t.retarget_with_params(
                    if self.overview_orb_morphed { 1.0 } else { 0.0 },
                    sp,
                );
            }
            HitAction::MorphHero => {
                self.hero_morphed = !self.hero_morphed;
                self.hero_morph_t.retarget_with_params(
                    if self.hero_morphed { 1.0 } else { 0.0 },
                    sp,
                );
                self.push_log(if self.hero_morphed {
                    "Hero morphed -> Alternate target"
                } else {
                    "Hero morphed -> Base shape"
                });
            }
            HitAction::RandomizeMorph => {
                self.shape_idx = (self.shape_idx + 1) % SHAPE_OPTIONS.len();
                self.fill_idx = (self.fill_idx + 2) % FILL_OPTIONS.len();
                self.hero_rotation = (self.hero_rotation + 45.0) % 360.0;
                self.hero_morphed = !self.hero_morphed;
                self.hero_morph_t.retarget_with_params(
                    if self.hero_morphed { 1.0 } else { 0.0 },
                    sp,
                );
                self.push_log(format!(
                    "Randomized -> {} + {}",
                    SHAPE_OPTIONS[self.shape_idx].0, FILL_OPTIONS[self.fill_idx].0
                ));
            }
            HitAction::ResetAll => self.reset_all(),
            HitAction::SaveSettings => {
                let msg = format!(
                    "Saved profile '{}' ({})",
                    self.display_name, SEGMENT_LABELS[self.segment_idx]
                );
                self.push_log(msg.clone());
                self.show_toast(msg);
            }
            HitAction::ClearLog => {
                self.activity_log.clear();
                self.log_scroll = 0;
            }
        }
    }

    fn step(&mut self, dt: f32) {
        self.elapsed += dt;
        self.screen_slide.step(dt);
        self.tab_pill_x.step(dt);
        self.nav_indicator_y.step(dt);
        self.left_sidebar_t.step(dt);
        self.right_drawer_t.step(dt);
        self.dropdown_t.step(dt);
        self.segment_pill_t.step(dt);
        self.hero_morph_t.step(dt);
        self.overview_orb_t.step(dt);
        self.toast_t.step(dt);
        for sw in &mut self.switch_springs {
            sw.step(dt);
        }
        if self.toast_timer > 0.0 {
            self.toast_timer -= dt;
            if self.toast_timer <= 0.0 {
                self.toast_t
                    .retarget_with_params(0.0, self.spring_params());
            }
        }
        self.theme_transition.advance(dt, &mut self.theme_ubo);
    }

    fn active_chip_count(&self) -> usize {
        self.chips.iter().filter(|&&b| b).count()
    }
}

// ---------------------------------------------------------------------------
// Immediate-Mode GPU UI Builder (with Shape Region & Window Chrome Collection)
// ---------------------------------------------------------------------------

struct UiBuilder<'a> {
    sdf: [Vec<GpuNodeInstance>; LAYER_COUNT],
    text: [Vec<MsdfGlyphQuad>; LAYER_COUNT],
    hits: Vec<HitTarget>,
    chrome: WindowChromeRegistry,
    region_pieces: Vec<OwnedRegionPiece>,
    open_dd_visual: Option<OpenDropdownVisual>,
    slider_tracks: [Rect; 4],

    font: Option<&'a FontFace<'a>>,
    shaper: &'a mut TextShaper,
    atlas: &'a mut MsdfAtlas,
    theme_ubo: &'a ThemeUbo,
    shadows_enabled: bool,
    card_radius: f32,
    island_mode: bool,
}

impl<'a> UiBuilder<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        font: Option<&'a FontFace<'a>>,
        shaper: &'a mut TextShaper,
        atlas: &'a mut MsdfAtlas,
        theme_ubo: &'a ThemeUbo,
        shadows_enabled: bool,
        card_radius: f32,
        island_mode: bool,
    ) -> Self {
        Self {
            sdf: std::array::from_fn(|_| Vec::with_capacity(128)),
            text: std::array::from_fn(|_| Vec::with_capacity(512)),
            hits: Vec::with_capacity(128),
            chrome: WindowChromeRegistry::with_capacity(24),
            region_pieces: Vec::with_capacity(32),
            open_dd_visual: None,
            slider_tracks: [Rect::default(); 4],
            font,
            shaper,
            atlas,
            theme_ubo,
            shadows_enabled,
            card_radius,
            island_mode,
        }
    }

    fn add_region_round_rect(&mut self, rect: Rect, radius: f32) {
        self.region_pieces.push(OwnedRegionPiece::UnionRoundRect {
            rect: rect.to_bounds(),
            radius,
        });
    }

    fn add_region_polygon(&mut self, pts: Vec<[f32; 2]>) {
        self.region_pieces.push(OwnedRegionPiece::UnionPolygon(pts));
    }

    fn subtract_region_ellipse(&mut self, rect: Rect) {
        self.region_pieces
            .push(OwnedRegionPiece::SubtractEllipse(rect.to_bounds()));
    }

    fn hit(&mut self, layer: Layer, rect: Rect, action: HitAction) {
        self.hits.push(HitTarget {
            rect,
            layer: layer as usize,
            action,
        });
    }

    fn register_window_control(
        &mut self,
        layer: Layer,
        id: u32,
        rect: Rect,
        role: WindowControlRole,
        priority: i32,
    ) {
        self.chrome
            .register(WindowControlElement::new(id, rect.to_xywh(), role).with_priority(priority));
        self.hit(layer, rect, HitAction::WindowRole(role));
    }

    #[allow(clippy::too_many_arguments)]
    fn push_sdf(
        &mut self,
        layer: Layer,
        rect: Rect,
        shape: ShapeKind,
        p0: f32,
        tok_a: TokenId,
        tok_b: TokenId,
        fill: FillKind,
        blur: f32,
        focused: bool,
    ) {
        let mut flags = node_flags::VISIBLE | node_flags::USE_TOKEN_A | node_flags::USE_TOKEN_B;
        if focused {
            flags |= node_flags::FOCUSED;
        }
        let eff_blur = if self.shadows_enabled { blur } else { 0.0 };
        self.sdf[layer as usize].push(GpuNodeInstance {
            pos_size: [rect.cx(), rect.cy(), rect.w * 0.5, rect.h * 0.5],
            params_a: [p0, 0.0, eff_blur, 0.0],
            params_b: [p0, 0.0, 0.0, 0.0],
            color_a: Oklab::WHITE.to_array(),
            color_b: Oklab::WHITE.to_array(),
            grad_geom: [-1.0, -0.6, 1.0, 0.6],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            flags: [
                GpuNodeInstance::pack_kinds(shape, shape, fill, CsgOp::None),
                GpuNodeInstance::pack_tokens(tok_a.0, tok_b.0),
                flags,
                0,
            ],
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_sdf_color(
        &mut self,
        layer: Layer,
        rect: Rect,
        shape: ShapeKind,
        p0: f32,
        color: [f32; 4],
        rot_rad: f32,
        blur: f32,
    ) {
        let eff_blur = if self.shadows_enabled { blur } else { 0.0 };
        self.sdf[layer as usize].push(GpuNodeInstance {
            pos_size: [rect.cx(), rect.cy(), rect.w * 0.5, rect.h * 0.5],
            params_a: [p0, 0.0, eff_blur, 0.0],
            params_b: [p0, 0.0, 0.0, rot_rad],
            color_a: color,
            color_b: color,
            grad_geom: [-1.0, 0.0, 1.0, 0.0],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            flags: [
                GpuNodeInstance::pack_kinds(shape, shape, FillKind::Solid, CsgOp::None),
                0,
                node_flags::VISIBLE,
                0,
            ],
        });
    }

    fn card(&mut self, layer: Layer, rect: Rect, blur: f32) {
        if self.island_mode {
            self.add_region_round_rect(rect, self.card_radius);
        }
        self.push_sdf(
            layer,
            rect,
            ShapeKind::RoundedRect,
            self.card_radius,
            TokenId::BorderStrong,
            TokenId::BorderSubtle,
            FillKind::Solid,
            if self.island_mode { 0.0 } else { blur },
            false,
        );
        self.push_sdf(
            layer,
            rect.inset(1.2),
            ShapeKind::RoundedRect,
            (self.card_radius - 1.2).max(1.0),
            TokenId::SurfaceElevated,
            TokenId::SurfaceElevated,
            FillKind::Solid,
            0.0,
            false,
        );
    }

    fn bordered_rect(
        &mut self,
        layer: Layer,
        rect: Rect,
        radius: f32,
        fill_tok: TokenId,
        border_tok: TokenId,
        border_w: f32,
        focused: bool,
    ) {
        self.push_sdf(
            layer,
            rect,
            ShapeKind::RoundedRect,
            radius,
            border_tok,
            border_tok,
            FillKind::Solid,
            0.0,
            focused,
        );
        self.push_sdf(
            layer,
            rect.inset(border_w),
            ShapeKind::RoundedRect,
            (radius - border_w).max(1.0),
            fill_tok,
            fill_tok,
            FillKind::Solid,
            0.0,
            false,
        );
    }

    fn draw_text(
        &mut self,
        layer: Layer,
        text: &str,
        pos: [f32; 2],
        size_px: f32,
        token: TokenId,
        align: TextAlign,
    ) -> f32 {
        self.draw_text_alpha(layer, text, pos, size_px, token, 1.0, align)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text_alpha(
        &mut self,
        layer: Layer,
        text: &str,
        pos: [f32; 2],
        size_px: f32,
        token: TokenId,
        alpha_mul: f32,
        align: TextAlign,
    ) -> f32 {
        if text.is_empty() || alpha_mul <= 0.02 {
            return 0.0;
        }
        let Some(font) = self.font else {
            return 0.0;
        };
        let mut col = self.theme_ubo.get(token).to_array();
        col[3] *= alpha_mul.clamp(0.0, 1.0);
        if let Ok(shaped) = self.shaper.shape(
            font,
            text,
            &ShapingOptions {
                font_size_px: size_px,
                ..Default::default()
            },
        ) {
            let adv = shaped.total_advance_x;
            let _ = self.atlas.prepare_text_quads_into(
                font,
                &shaped,
                pos,
                col,
                align,
                0.0,
                &mut self.text[layer as usize],
            );
            return adv;
        }
        0.0
    }

    fn fit_text(&mut self, text: &str, size_px: f32, max_w: f32) -> String {
        let Some(font) = self.font else {
            return text.to_string();
        };
        if max_w <= 12.0 {
            return String::new();
        }
        let opts = ShapingOptions {
            font_size_px: size_px,
            ..Default::default()
        };
        if let Ok(sh) = self.shaper.shape(font, text, &opts)
            && sh.total_advance_x <= max_w
        {
            return text.to_string();
        }
        let chars: Vec<char> = text.chars().collect();
        let mut lo = 0usize;
        let mut hi = chars.len();
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let mut cand: String = chars[..mid].iter().collect();
            cand.push_str("...");
            let w = self
                .shaper
                .shape(font, &cand, &opts)
                .map(|s| s.total_advance_x)
                .unwrap_or(f32::MAX);
            if w <= max_w {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let mut out: String = chars[..lo].iter().collect();
        if lo < chars.len() {
            out.push_str("...");
        }
        out
    }

    fn draw_chevron(&mut self, layer: Layer, cx: f32, cy: f32, open_t: f32, token: TokenId) {
        let col = self.theme_ubo.get(token).to_array();
        let flip = 1.0 - 2.0 * open_t.clamp(0.0, 1.0);
        let a = 0.72 * flip;
        self.push_sdf_color(
            layer,
            Rect::new(cx - 5.5, cy - 1.0, 7.0, 2.2),
            ShapeKind::Capsule,
            0.0,
            col,
            a,
            0.0,
        );
        self.push_sdf_color(
            layer,
            Rect::new(cx - 1.5, cy - 1.0, 7.0, 2.2),
            ShapeKind::Capsule,
            0.0,
            col,
            -a,
            0.0,
        );
    }

    fn draw_close_x(&mut self, layer: Layer, cx: f32, cy: f32, size: f32, token: TokenId) {
        let col = self.theme_ubo.get(token).to_array();
        let r = Rect::new(cx - size * 0.5, cy - 1.1, size, 2.2);
        self.push_sdf_color(
            layer,
            r,
            ShapeKind::Capsule,
            0.0,
            col,
            std::f32::consts::FRAC_PI_4,
            0.0,
        );
        self.push_sdf_color(
            layer,
            r,
            ShapeKind::Capsule,
            0.0,
            col,
            -std::f32::consts::FRAC_PI_4,
            0.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn button(
        &mut self,
        layer: Layer,
        rect: Rect,
        label: &str,
        primary: bool,
        hovered: bool,
        action: HitAction,
    ) {
        let r = (self.card_radius * 0.75).clamp(6.0, 18.0);
        if primary {
            let (t0, t1) = if hovered {
                (TokenId::AccentHover, TokenId::AccentPrimary)
            } else {
                (TokenId::AccentPrimary, TokenId::AccentHover)
            };
            self.push_sdf(
                layer,
                rect,
                ShapeKind::RoundedRect,
                r,
                t0,
                t1,
                FillKind::LinearGradient,
                if hovered { 12.0 } else { 7.0 },
                false,
            );
            self.draw_text(
                layer,
                label,
                [rect.cx(), rect.cy() + 5.0],
                14.0,
                TokenId::TextOnAccent,
                TextAlign::Center,
            );
        } else {
            let border = if hovered {
                TokenId::AccentPrimary
            } else {
                TokenId::BorderStrong
            };
            let fill = if hovered {
                TokenId::SurfaceElevated
            } else {
                TokenId::SurfaceSecondary
            };
            self.bordered_rect(layer, rect, r, fill, border, 1.2, false);
            self.draw_text(
                layer,
                label,
                [rect.cx(), rect.cy() + 5.0],
                14.0,
                TokenId::TextPrimary,
                TextAlign::Center,
            );
        }
        self.hit(layer, rect, action);
    }

    #[allow(clippy::too_many_arguments)]
    fn text_input(
        &mut self,
        layer: Layer,
        rect: Rect,
        label: &str,
        value: &str,
        placeholder: &str,
        masked: bool,
        id: TextFieldId,
        state: &AppState,
        extra_right_pad: f32,
    ) {
        self.draw_text(
            layer,
            label,
            [rect.x + 2.0, rect.y - 8.0],
            12.5,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
        let focused = state.focused_text == Some(id);
        let hovered = state.hovered == Some(HitAction::FocusTextField(id));
        let border = if focused {
            TokenId::FocusRing
        } else if hovered {
            TokenId::BorderStrong
        } else {
            TokenId::BorderSubtle
        };
        let r = (self.card_radius * 0.65).clamp(6.0, 14.0);
        self.bordered_rect(
            layer,
            rect,
            r,
            TokenId::SurfaceSunken,
            border,
            if focused { 1.6 } else { 1.2 },
            focused,
        );
        self.hit(layer, rect, HitAction::FocusTextField(id));

        let avail_w = (rect.w - 28.0 - extra_right_pad).max(30.0);
        let display = if value.is_empty() {
            String::new()
        } else if masked {
            "*".repeat(value.chars().count())
        } else {
            value.to_string()
        };

        let text_x = rect.x + 12.0;
        let text_y = rect.cy() + 5.0;
        if display.is_empty() {
            let ph = self.fit_text(placeholder, 14.0, avail_w);
            self.draw_text(
                layer,
                &ph,
                [text_x, text_y],
                14.0,
                TokenId::TextMuted,
                TextAlign::Left,
            );
            if focused && ((state.elapsed * 2.1) as i32) % 2 == 0 {
                self.push_sdf(
                    layer,
                    Rect::new(text_x, rect.y + 8.0, 2.0, rect.h - 16.0),
                    ShapeKind::Capsule,
                    0.0,
                    TokenId::AccentPrimary,
                    TokenId::AccentPrimary,
                    FillKind::Solid,
                    0.0,
                    false,
                );
            }
        } else {
            let shown = self.fit_text(&display, 14.0, avail_w);
            let adv = self.draw_text(
                layer,
                &shown,
                [text_x, text_y],
                14.0,
                TokenId::TextPrimary,
                TextAlign::Left,
            );
            if focused && ((state.elapsed * 2.1) as i32) % 2 == 0 {
                self.push_sdf(
                    layer,
                    Rect::new(
                        (text_x + adv + 2.0).min(rect.x + rect.w - 14.0 - extra_right_pad),
                        rect.y + 8.0,
                        2.0,
                        rect.h - 16.0,
                    ),
                    ShapeKind::Capsule,
                    0.0,
                    TokenId::AccentPrimary,
                    TokenId::AccentPrimary,
                    FillKind::Solid,
                    0.0,
                    false,
                );
            }
            if extra_right_pad <= 1.0 && !value.is_empty() {
                let clear_r = Rect::new(rect.x + rect.w - 28.0, rect.cy() - 10.0, 20.0, 20.0);
                let clr_hov = state.hovered == Some(HitAction::ClearTextField(id));
                if clr_hov {
                    self.push_sdf(
                        layer,
                        clear_r,
                        ShapeKind::Circle,
                        0.0,
                        TokenId::SurfaceElevated,
                        TokenId::SurfaceElevated,
                        FillKind::Solid,
                        0.0,
                        false,
                    );
                }
                self.draw_close_x(
                    layer,
                    clear_r.cx(),
                    clear_r.cy(),
                    8.0,
                    if clr_hov {
                        TokenId::TextPrimary
                    } else {
                        TokenId::TextMuted
                    },
                );
                self.hit(layer, clear_r, HitAction::ClearTextField(id));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dropdown_trigger(
        &mut self,
        layer: Layer,
        rect: Rect,
        label: &str,
        id: DropdownId,
        state: &AppState,
    ) {
        self.draw_text(
            layer,
            label,
            [rect.x + 2.0, rect.y - 8.0],
            12.5,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
        let is_open = state.open_dropdown == Some(id);
        let hovered = state.hovered == Some(HitAction::ToggleDropdown(id));
        let border = if is_open {
            TokenId::FocusRing
        } else if hovered {
            TokenId::BorderStrong
        } else {
            TokenId::BorderSubtle
        };
        let r = (self.card_radius * 0.65).clamp(6.0, 14.0);
        self.bordered_rect(
            layer,
            rect,
            r,
            TokenId::SurfaceSunken,
            border,
            if is_open { 1.6 } else { 1.2 },
            is_open,
        );
        let selected_idx = state.dropdown_selected(id);
        let selected_label = AppState::dropdown_options(id)
            .get(selected_idx)
            .copied()
            .unwrap_or("");
        let fitted = self.fit_text(selected_label, 14.0, rect.w - 40.0);
        self.draw_text(
            layer,
            &fitted,
            [rect.x + 12.0, rect.cy() + 5.0],
            14.0,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        self.draw_chevron(
            layer,
            rect.x + rect.w - 18.0,
            rect.cy(),
            if is_open {
                state.dropdown_t.value
            } else {
                0.0
            },
            if is_open {
                TokenId::AccentPrimary
            } else {
                TokenId::TextSecondary
            },
        );
        self.hit(layer, rect, HitAction::ToggleDropdown(id));
        if is_open {
            self.open_dd_visual = Some(OpenDropdownVisual { id, trigger: rect });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn slider(
        &mut self,
        layer: Layer,
        rect: Rect,
        label: &str,
        value_text: &str,
        norm_t: f32,
        id: SliderId,
        state: &AppState,
    ) {
        self.draw_text(
            layer,
            label,
            [rect.x, rect.y + 13.0],
            13.0,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        self.draw_text(
            layer,
            value_text,
            [rect.x + rect.w, rect.y + 13.0],
            13.0,
            TokenId::AccentPrimary,
            TextAlign::Right,
        );
        let track_y = rect.y + 28.0;
        let track = Rect::new(rect.x, track_y, rect.w, 8.0);
        self.slider_tracks[id as usize] = track;
        let hit_rect = Rect::new(rect.x - 6.0, track_y - 11.0, rect.w + 12.0, 30.0);

        self.push_sdf(
            layer,
            track,
            ShapeKind::Capsule,
            0.0,
            TokenId::SurfaceSunken,
            TokenId::BorderSubtle,
            FillKind::Solid,
            0.0,
            false,
        );
        let fill_w = (track.w * norm_t.clamp(0.0, 1.0)).max(8.0);
        self.push_sdf(
            layer,
            Rect::new(track.x, track.y, fill_w, track.h),
            ShapeKind::Capsule,
            0.0,
            TokenId::AccentPrimary,
            TokenId::Info,
            FillKind::LinearGradient,
            0.0,
            false,
        );

        let active =
            state.dragging_slider == Some(id) || state.hovered == Some(HitAction::StartSlider(id));
        let thumb_d = if active { 20.0 } else { 18.0 };
        let thumb_cx = track.x + track.w * norm_t.clamp(0.0, 1.0);
        let thumb_r = Rect::new(
            thumb_cx - thumb_d * 0.5,
            track.cy() - thumb_d * 0.5,
            thumb_d,
            thumb_d,
        );
        self.push_sdf(
            layer,
            thumb_r,
            ShapeKind::Circle,
            0.0,
            TokenId::AccentPrimary,
            TokenId::AccentHover,
            FillKind::Solid,
            8.0,
            active,
        );
        self.push_sdf(
            layer,
            thumb_r.inset(2.5),
            ShapeKind::Circle,
            0.0,
            TokenId::TextOnAccent,
            TokenId::TextOnAccent,
            FillKind::Solid,
            0.0,
            false,
        );
        self.hit(layer, hit_rect, HitAction::StartSlider(id));
    }

    fn toggle_switch(
        &mut self,
        layer: Layer,
        rect: Rect,
        label: &str,
        idx: usize,
        state: &AppState,
    ) {
        let t = state.switch_springs[idx].value.clamp(0.0, 1.0);
        let hovered = state.hovered == Some(HitAction::ToggleSwitch(idx));
        self.draw_text(
            layer,
            label,
            [rect.x, rect.cy() + 5.0],
            13.5,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        let pill = Rect::new(rect.x + rect.w - 46.0, rect.cy() - 12.0, 46.0, 24.0);
        let track_a = self.theme_ubo.get(TokenId::SurfaceSunken);
        let track_b = self.theme_ubo.get(TokenId::AccentPrimary);
        let track_col = track_a.lerp(track_b, t).to_array();
        self.push_sdf_color(layer, pill, ShapeKind::Capsule, 0.0, track_col, 0.0, 0.0);

        let knob_x = pill.x + 3.0 + t * (pill.w - 24.0);
        let knob = Rect::new(knob_x, pill.y + 3.0, 18.0, 18.0);
        self.push_sdf(
            layer,
            knob,
            ShapeKind::Circle,
            0.0,
            TokenId::TextOnAccent,
            TokenId::TextPrimary,
            FillKind::Solid,
            4.0,
            hovered,
        );
        self.hit(layer, rect, HitAction::ToggleSwitch(idx));
    }

    fn checkbox(&mut self, layer: Layer, rect: Rect, label: &str, idx: usize, state: &AppState) {
        let checked = state.checkboxes[idx];
        let hovered = state.hovered == Some(HitAction::ToggleCheckbox(idx));
        let box_r = Rect::new(rect.x, rect.cy() - 10.0, 20.0, 20.0);
        let border = if checked || hovered {
            TokenId::AccentPrimary
        } else {
            TokenId::BorderStrong
        };
        let fill = if checked {
            TokenId::AccentPrimary
        } else {
            TokenId::SurfaceSunken
        };
        self.bordered_rect(layer, box_r, 6.0, fill, border, 1.4, false);
        if checked {
            let col = self.theme_ubo.get(TokenId::TextOnAccent).to_array();
            self.push_sdf_color(
                layer,
                Rect::new(box_r.x + 4.0, box_r.cy() + 0.5, 6.0, 2.2),
                ShapeKind::Capsule,
                0.0,
                col,
                0.78,
                0.0,
            );
            self.push_sdf_color(
                layer,
                Rect::new(box_r.x + 7.2, box_r.cy() - 1.2, 9.5, 2.2),
                ShapeKind::Capsule,
                0.0,
                col,
                -0.82,
                0.0,
            );
        }
        self.draw_text(
            layer,
            label,
            [rect.x + 28.0, rect.cy() + 5.0],
            13.5,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        self.hit(layer, rect, HitAction::ToggleCheckbox(idx));
    }

    fn radio(&mut self, layer: Layer, rect: Rect, label: &str, idx: usize, state: &AppState) {
        let selected = state.radio_idx == idx;
        let hovered = state.hovered == Some(HitAction::SelectRadio(idx));
        let circle = Rect::new(rect.x, rect.cy() - 9.0, 18.0, 18.0);
        self.push_sdf(
            layer,
            circle,
            ShapeKind::Circle,
            0.0,
            if selected || hovered {
                TokenId::AccentPrimary
            } else {
                TokenId::BorderStrong
            },
            TokenId::AccentPrimary,
            FillKind::Solid,
            0.0,
            false,
        );
        self.push_sdf(
            layer,
            circle.inset(2.0),
            ShapeKind::Circle,
            0.0,
            TokenId::SurfaceSunken,
            TokenId::SurfaceSunken,
            FillKind::Solid,
            0.0,
            false,
        );
        if selected {
            self.push_sdf(
                layer,
                circle.inset(5.0),
                ShapeKind::Circle,
                0.0,
                TokenId::AccentPrimary,
                TokenId::AccentHover,
                FillKind::Solid,
                0.0,
                false,
            );
        }
        self.draw_text(
            layer,
            label,
            [rect.x + 25.0, rect.cy() + 5.0],
            13.0,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        self.hit(layer, rect, HitAction::SelectRadio(idx));
    }
}

// ---------------------------------------------------------------------------
// Shaped Window Shell + Chrome + Screens Builder
// ---------------------------------------------------------------------------

fn chamfered_octagon_points(r: Rect, cut: f32) -> Vec<[f32; 2]> {
    let c = cut.min(r.w * 0.25).min(r.h * 0.25);
    vec![
        [r.x + c, r.y],
        [r.x + r.w - c, r.y],
        [r.x + r.w, r.y + c],
        [r.x + r.w, r.y + r.h - c],
        [r.x + r.w - c, r.y + r.h],
        [r.x + c, r.y + r.h],
        [r.x, r.y + r.h - c],
        [r.x, r.y + c],
    ]
}

fn build_window_shell(ui: &mut UiBuilder<'_>, state: &AppState, width: f32, height: f32) {
    let full = Rect::new(0.0, 0.0, width, height);
    if !state.frameless {
        // Framed native window: solid rectangular background
        ui.push_sdf(
            Layer::Screen,
            full,
            ShapeKind::RoundedRect,
            0.0,
            TokenId::SurfacePrimary,
            TokenId::SurfacePrimary,
            FillKind::Solid,
            0.0,
            false,
        );
        return;
    }

    match state.window_shape {
        WindowShapeMode::FloatingRounded => {
            let r = 24.0;
            ui.add_region_round_rect(full, r);
            ui.bordered_rect(
                Layer::Screen,
                full,
                r,
                TokenId::SurfacePrimary,
                TokenId::BorderStrong,
                1.5,
                false,
            );
        }
        WindowShapeMode::FloatingIslands => {
            // No monolithic window slab! Each island (top bar, sidebar, cards, drawers, dropdowns)
            // adds its own shape piece; the gaps between them are transparent & OS click-through.
        }
        WindowShapeMode::SquircleShell => {
            let mut contour = [[0.0f32; 2]; 128];
            let n = sample_sdf_world_contour(
                [width * 0.5, height * 0.5],
                [width * 0.5 - 1.0, height * 0.5 - 1.0],
                0.0,
                ShapeKind::Squircle,
                ShapeKind::Squircle,
                3.8,
                0.0,
                3.8,
                0.0,
                CsgOp::None,
                0.0,
                &mut contour,
            );
            ui.add_region_polygon(contour[..n].to_vec());
            ui.push_sdf(
                Layer::Screen,
                full.inset(1.0),
                ShapeKind::Squircle,
                3.8,
                TokenId::BorderStrong,
                TokenId::AccentPrimary,
                FillKind::LinearGradient,
                0.0,
                false,
            );
            ui.push_sdf(
                Layer::Screen,
                full.inset(2.6),
                ShapeKind::Squircle,
                3.8,
                TokenId::SurfacePrimary,
                TokenId::SurfacePrimary,
                FillKind::Solid,
                0.0,
                false,
            );
        }
        WindowShapeMode::ChamferedCut => {
            let cut = 42.0;
            ui.add_region_polygon(chamfered_octagon_points(full, cut));
            ui.bordered_rect(
                Layer::Screen,
                full,
                0.0,
                TokenId::SurfacePrimary,
                TokenId::AccentPrimary,
                2.0,
                false,
            );
        }
        WindowShapeMode::PortalCutout => {
            let r = 24.0;
            ui.add_region_round_rect(full, r);
            ui.bordered_rect(
                Layer::Screen,
                full,
                r,
                TokenId::SurfacePrimary,
                TokenId::BorderStrong,
                1.5,
                false,
            );
        }
    }
}

fn build_ui(ui: &mut UiBuilder<'_>, state: &AppState, width: f32, height: f32) {
    let island = state.frameless && state.window_shape == WindowShapeMode::FloatingIslands;
    let curved_shell = state.frameless
        && matches!(
            state.window_shape,
            WindowShapeMode::SquircleShell | WindowShapeMode::ChamferedCut
        );
    let rounded_chrome = island || curved_shell;
    let (inset_x, inset_y): (f32, f32) = if !state.frameless {
        (0.0, 0.0)
    } else {
        match state.window_shape {
            WindowShapeMode::FloatingRounded | WindowShapeMode::PortalCutout => (0.0, 0.0),
            WindowShapeMode::FloatingIslands => (12.0, 12.0),
            WindowShapeMode::SquircleShell => (52.0, 34.0),
            WindowShapeMode::ChamferedCut => (42.0, 26.0),
        }
    };

    // 0. Shaped Window Shell Background & OS Silhouette
    build_window_shell(ui, state, width, height);

    // Register 8-directional perimeter resize zones when frameless
    if state.frameless {
        let bounds = [
            inset_x.min(12.0),
            inset_y.min(12.0),
            (width - inset_x.min(12.0) * 2.0).max(200.0),
            (height - inset_y.min(12.0) * 2.0).max(200.0),
        ];
        ui.chrome
            .register_perimeter_resize_handles(bounds, 8.0, 22.0, 900, 10);
    }

    let top_h = if rounded_chrome { 56.0 } else { 64.0 };
    let top_rect = Rect::new(
        inset_x,
        inset_y,
        (width - inset_x * 2.0).max(320.0),
        top_h,
    );
    let sidebar_t = state.left_sidebar_t.value.clamp(0.0, 1.0);
    let sidebar_w = 68.0 + (236.0 - 68.0) * sidebar_t;
    let pad = if state.switches[1] { 12.0 } else { 18.0 };
    let gap = if state.switches[1] { 12.0 } else { 16.0 };

    // 1. Top Header Bar with Composable Drag Handle + Window Controls (Layer::Chrome)
    build_top_bar(ui, state, top_rect, rounded_chrome);

    // 2. Left Collapsible Sliding Navigation Sidebar (Layer::Chrome)
    let side_y = top_rect.y + top_rect.h + if rounded_chrome { 12.0 } else { 0.0 };
    let side_h = (height - side_y - inset_y).max(200.0);
    let side_rect = Rect::new(inset_x, side_y, sidebar_w, side_h);
    build_left_sidebar(ui, state, side_rect, sidebar_t, rounded_chrome);

    // 3. Active Screen Content (Layer::Screen) with spring slide transition
    let content_x = side_rect.x + side_rect.w + if rounded_chrome { 14.0 } else { pad };
    let content_y = side_y + if rounded_chrome { 0.0 } else { pad };
    let content_w = (width - inset_x - content_x - if rounded_chrome { 0.0 } else { pad }).max(320.0);
    let content_h = (height - inset_y - content_y - if rounded_chrome { 0.0 } else { pad }).max(320.0);
    let content = Rect::new(
        content_x + state.screen_slide.value,
        content_y,
        content_w,
        content_h,
    );
    match state.screen {
        Screen::Overview => build_overview_screen(ui, state, content, gap),
        Screen::Inputs => build_inputs_screen(ui, state, content, gap),
        Screen::Menus => build_menus_screen(ui, state, content, gap),
        Screen::Settings => build_settings_screen(ui, state, content, gap),
    }

    // 3b. Portal Cutout CSG Hole (when WindowShapeMode::PortalCutout is active & frameless)
    if state.frameless && state.window_shape == WindowShapeMode::PortalCutout {
        let hole_d = 128.0;
        let hole_r = Rect::new(width - hole_d - 52.0, height - hole_d - 64.0, hole_d, hole_d);
        ui.push_sdf(
            Layer::Chrome,
            Rect::new(hole_r.x - 4.0, hole_r.y - 4.0, hole_r.w + 8.0, hole_r.h + 8.0),
            ShapeKind::Circle,
            0.0,
            TokenId::AccentPrimary,
            TokenId::Info,
            FillKind::LinearGradient,
            0.0,
            false,
        );
        ui.draw_text(
            Layer::Chrome,
            "CLICK-THROUGH PORTAL",
            [hole_r.cx(), hole_r.y - 12.0],
            11.0,
            TokenId::AccentPrimary,
            TextAlign::Center,
        );
        ui.subtract_region_ellipse(hole_r);
    }

    // 3c. Visible Bottom-Right Corner Resize Grip Element (when frameless!)
    if state.frameless {
        let grip_r = Rect::new(
            width - inset_x.max(10.0) - 28.0,
            height - inset_y.max(10.0) - 28.0,
            26.0,
            26.0,
        );
        if rounded_chrome {
            ui.add_region_round_rect(grip_r, 9.0);
        }
        let grip_hov = state.hovered
            == Some(HitAction::WindowRole(WindowControlRole::Resize(
                ResizeEdge::SouthEast,
            )));
        ui.bordered_rect(
            Layer::Chrome,
            grip_r,
            8.0,
            if grip_hov {
                TokenId::AccentSubtle
            } else {
                TokenId::SurfaceElevated
            },
            if grip_hov {
                TokenId::AccentPrimary
            } else {
                TokenId::BorderStrong
            },
            1.2,
            false,
        );
        let gcol = ui
            .theme_ubo
            .get(if grip_hov {
                TokenId::AccentPrimary
            } else {
                TokenId::TextSecondary
            })
            .to_array();
        for (i, len) in [(0, 14.0f32), (1, 9.5), (2, 5.0)] {
            let off = i as f32 * 4.2;
            ui.push_sdf_color(
                Layer::Chrome,
                Rect::new(
                    grip_r.cx() - len * 0.5 + off * 0.45,
                    grip_r.cy() + off * 0.45 - 1.0,
                    len,
                    2.0,
                ),
                ShapeKind::Capsule,
                0.0,
                gcol,
                -std::f32::consts::FRAC_PI_4,
                0.0,
            );
        }
        ui.register_window_control(
            Layer::Chrome,
            950,
            grip_r,
            WindowControlRole::Resize(ResizeEdge::SouthEast),
            30,
        );
    }

    // 4. Right Sliding Inspector Drawer + Scrim (Layer::Drawer)
    build_right_drawer(ui, state, width, height, side_y, inset_x, inset_y, rounded_chrome, island);

    // 5. Floating Open Dropdown Popover & Toast Banner (Layer::Overlay)
    build_open_dropdown_popover(ui, state, width, height);
    build_toast(ui, state, width, height);
}

fn build_top_bar(
    ui: &mut UiBuilder<'_>,
    state: &AppState,
    bar: Rect,
    rounded: bool,
) {
    let bar_r = if rounded { 16.0 } else { 0.0 };
    if rounded {
        ui.add_region_round_rect(bar, bar_r);
        ui.bordered_rect(
            Layer::Chrome,
            bar,
            bar_r,
            TokenId::SurfaceSecondary,
            TokenId::BorderStrong,
            1.2,
            false,
        );
    } else {
        ui.push_sdf(
            Layer::Chrome,
            bar,
            ShapeKind::RoundedRect,
            0.0,
            TokenId::SurfaceSecondary,
            TokenId::SurfaceSecondary,
            FillKind::Solid,
            0.0,
            false,
        );
        ui.push_sdf(
            Layer::Chrome,
            Rect::new(bar.x, bar.y + bar.h - 1.0, bar.w, 1.0),
            ShapeKind::RoundedRect,
            0.0,
            TokenId::BorderSubtle,
            TokenId::BorderSubtle,
            FillKind::Solid,
            0.0,
            false,
        );
    }

    // Register the entire top bar background as a composable WindowControlRole::DragMove element!
    // Interactive buttons drawn on top have higher layer/order hit priority so clicks on buttons work,
    // while grabbing any open area of the bar (or the dedicated grip) drags the window natively.
    ui.register_window_control(Layer::Chrome, 10, bar, WindowControlRole::DragMove, 1);

    let cy = bar.cy();

    // Hamburger button to slide Left Sidebar
    let menu_btn = Rect::new(bar.x + 12.0, cy - 17.0, 36.0, 34.0);
    let menu_hov = state.hovered == Some(HitAction::ToggleLeftSidebar);
    ui.bordered_rect(
        Layer::Chrome,
        menu_btn,
        10.0,
        if menu_hov {
            TokenId::SurfaceElevated
        } else {
            TokenId::SurfaceSunken
        },
        if menu_hov {
            TokenId::AccentPrimary
        } else {
            TokenId::BorderSubtle
        },
        1.2,
        false,
    );
    let bar_col = ui.theme_ubo.get(TokenId::TextPrimary).to_array();
    for dy in [-5.0f32, 0.0, 5.0] {
        ui.push_sdf_color(
            Layer::Chrome,
            Rect::new(menu_btn.cx() - 8.0, menu_btn.cy() + dy - 1.0, 16.0, 2.0),
            ShapeKind::Capsule,
            0.0,
            bar_col,
            0.0,
            0.0,
        );
    }
    ui.hit(Layer::Chrome, menu_btn, HitAction::ToggleLeftSidebar);

    // Dedicated visible Drag-Move Grip Dots (:::) — makes positioning affordance obvious!
    let grip_pill = Rect::new(menu_btn.x + menu_btn.w + 8.0, cy - 14.0, 24.0, 28.0);
    let dot_col = ui.theme_ubo.get(TokenId::TextMuted).to_array();
    for row in [-5.0f32, 0.0, 5.0] {
        for col_x in [-3.5f32, 3.5] {
            ui.push_sdf_color(
                Layer::Chrome,
                Rect::new(grip_pill.cx() + col_x - 1.5, grip_pill.cy() + row - 1.5, 3.0, 3.0),
                ShapeKind::Circle,
                0.0,
                dot_col,
                0.0,
                0.0,
            );
        }
    }
    ui.register_window_control(Layer::Chrome, 11, grip_pill, WindowControlRole::DragMove, 15);

    // Brand emblem + title (also draggable!)
    let brand_r = Rect::new(grip_pill.x + grip_pill.w + 6.0, cy - 14.0, 28.0, 28.0);
    ui.push_sdf(
        Layer::Chrome,
        brand_r,
        ShapeKind::Squircle,
        4.2,
        TokenId::AccentPrimary,
        TokenId::Info,
        FillKind::LinearGradient,
        6.0,
        false,
    );
    ui.draw_text(
        Layer::Chrome,
        "MorphCore",
        [brand_r.x + 36.0, cy + 6.0],
        17.0,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    // Right side window controls (Pin, Frame toggle, Shape pill, Theme, Inspector, Min/Max/Close)
    let mut right_cursor = bar.x + bar.w - 12.0;

    if state.frameless {
        // Close [X]
        let close_r = Rect::new(right_cursor - 32.0, cy - 15.0, 32.0, 30.0);
        let c_hov = state.hovered == Some(HitAction::WindowRole(WindowControlRole::Close));
        ui.bordered_rect(
            Layer::Chrome,
            close_r,
            9.0,
            if c_hov {
                TokenId::Danger
            } else {
                TokenId::SurfaceSunken
            },
            if c_hov {
                TokenId::Danger
            } else {
                TokenId::BorderSubtle
            },
            1.1,
            false,
        );
        ui.draw_close_x(
            Layer::Chrome,
            close_r.cx(),
            close_r.cy(),
            10.0,
            if c_hov {
                TokenId::TextOnAccent
            } else {
                TokenId::TextPrimary
            },
        );
        ui.register_window_control(Layer::Chrome, 20, close_r, WindowControlRole::Close, 25);
        right_cursor = close_r.x - 6.0;

        // Maximize / Restore []
        let max_r = Rect::new(right_cursor - 32.0, cy - 15.0, 32.0, 30.0);
        let m_hov =
            state.hovered == Some(HitAction::WindowRole(WindowControlRole::MaximizeToggle));
        ui.bordered_rect(
            Layer::Chrome,
            max_r,
            9.0,
            if m_hov {
                TokenId::SurfaceElevated
            } else {
                TokenId::SurfaceSunken
            },
            if m_hov {
                TokenId::AccentPrimary
            } else {
                TokenId::BorderSubtle
            },
            1.1,
            false,
        );
        ui.bordered_rect(
            Layer::Chrome,
            Rect::new(max_r.cx() - 5.5, max_r.cy() - 5.5, 11.0, 11.0),
            2.5,
            if m_hov {
                TokenId::SurfaceElevated
            } else {
                TokenId::SurfaceSunken
            },
            TokenId::TextPrimary,
            1.6,
            false,
        );
        ui.register_window_control(
            Layer::Chrome,
            21,
            max_r,
            WindowControlRole::MaximizeToggle,
            25,
        );
        right_cursor = max_r.x - 6.0;

        // Minimize [_]
        let min_r = Rect::new(right_cursor - 32.0, cy - 15.0, 32.0, 30.0);
        let n_hov = state.hovered == Some(HitAction::WindowRole(WindowControlRole::Minimize));
        ui.bordered_rect(
            Layer::Chrome,
            min_r,
            9.0,
            if n_hov {
                TokenId::SurfaceElevated
            } else {
                TokenId::SurfaceSunken
            },
            if n_hov {
                TokenId::AccentPrimary
            } else {
                TokenId::BorderSubtle
            },
            1.1,
            false,
        );
        ui.push_sdf(
            Layer::Chrome,
            Rect::new(min_r.cx() - 5.5, min_r.cy() + 2.5, 11.0, 2.0),
            ShapeKind::Capsule,
            0.0,
            TokenId::TextPrimary,
            TokenId::TextPrimary,
            FillKind::Solid,
            0.0,
            false,
        );
        ui.register_window_control(Layer::Chrome, 22, min_r, WindowControlRole::Minimize, 25);
        right_cursor = min_r.x - 10.0;
    }

    // Pin (Always-on-Top) pill
    let pin_r = Rect::new(right_cursor - 54.0, cy - 16.0, 54.0, 32.0);
    let pin_hov =
        state.hovered == Some(HitAction::WindowRole(WindowControlRole::ToggleAlwaysOnTop));
    ui.bordered_rect(
        Layer::Chrome,
        pin_r,
        9.0,
        if state.always_on_top {
            TokenId::AccentPrimary
        } else if pin_hov {
            TokenId::SurfaceElevated
        } else {
            TokenId::SurfaceSunken
        },
        if state.always_on_top || pin_hov {
            TokenId::AccentPrimary
        } else {
            TokenId::BorderSubtle
        },
        1.1,
        false,
    );
    ui.draw_text(
        Layer::Chrome,
        if state.always_on_top { "Pinned" } else { "Pin" },
        [pin_r.cx(), pin_r.cy() + 4.5],
        11.5,
        if state.always_on_top {
            TokenId::TextOnAccent
        } else {
            TokenId::TextSecondary
        },
        TextAlign::Center,
    );
    ui.register_window_control(
        Layer::Chrome,
        23,
        pin_r,
        WindowControlRole::ToggleAlwaysOnTop,
        25,
    );
    right_cursor = pin_r.x - 8.0;

    // Frame On/Off toggle pill
    let frm_r = Rect::new(right_cursor - 74.0, cy - 16.0, 74.0, 32.0);
    let frm_hov =
        state.hovered == Some(HitAction::WindowRole(WindowControlRole::ToggleFrameless));
    ui.bordered_rect(
        Layer::Chrome,
        frm_r,
        9.0,
        if frm_hov {
            TokenId::SurfaceElevated
        } else {
            TokenId::SurfaceSunken
        },
        if frm_hov {
            TokenId::AccentPrimary
        } else {
            TokenId::BorderSubtle
        },
        1.1,
        false,
    );
    ui.draw_text(
        Layer::Chrome,
        if state.frameless { "No Frame" } else { "Framed" },
        [frm_r.cx(), frm_r.cy() + 4.5],
        11.5,
        TokenId::TextPrimary,
        TextAlign::Center,
    );
    ui.register_window_control(
        Layer::Chrome,
        24,
        frm_r,
        WindowControlRole::ToggleFrameless,
        25,
    );
    right_cursor = frm_r.x - 8.0;

    // Inspector Drawer Toggle Pill
    let insp_r = Rect::new(right_cursor - 94.0, cy - 16.0, 94.0, 32.0);
    let insp_hov = state.hovered == Some(HitAction::ToggleRightDrawer);
    ui.bordered_rect(
        Layer::Chrome,
        insp_r,
        9.0,
        if state.right_drawer_open {
            TokenId::AccentSubtle
        } else if insp_hov {
            TokenId::SurfaceElevated
        } else {
            TokenId::SurfaceSunken
        },
        if state.right_drawer_open || insp_hov {
            TokenId::AccentPrimary
        } else {
            TokenId::BorderSubtle
        },
        1.2,
        false,
    );
    ui.push_sdf(
        Layer::Chrome,
        Rect::new(insp_r.x + 10.0, insp_r.cy() - 3.5, 7.0, 7.0),
        ShapeKind::Circle,
        0.0,
        if state.right_drawer_open {
            TokenId::Success
        } else {
            TokenId::AccentPrimary
        },
        TokenId::Info,
        FillKind::Solid,
        0.0,
        false,
    );
    ui.draw_text(
        Layer::Chrome,
        "Inspector",
        [insp_r.x + 23.0, insp_r.cy() + 4.5],
        12.0,
        TokenId::TextPrimary,
        TextAlign::Left,
    );
    ui.hit(Layer::Chrome, insp_r, HitAction::ToggleRightDrawer);
    right_cursor = insp_r.x - 8.0;

    // Window Silhouette quick-cycle pill
    let shape_r = Rect::new(right_cursor - 122.0, cy - 16.0, 122.0, 32.0);
    let shape_hov = state.hovered == Some(HitAction::CycleWindowShape);
    ui.bordered_rect(
        Layer::Chrome,
        shape_r,
        9.0,
        if shape_hov {
            TokenId::SurfaceElevated
        } else {
            TokenId::SurfaceSunken
        },
        if shape_hov {
            TokenId::AccentPrimary
        } else {
            TokenId::BorderSubtle
        },
        1.1,
        false,
    );
    let sfit = ui.fit_text(state.window_shape.label(), 11.5, shape_r.w - 14.0);
    ui.draw_text(
        Layer::Chrome,
        &sfit,
        [shape_r.cx(), shape_r.cy() + 4.5],
        11.5,
        TokenId::AccentPrimary,
        TextAlign::Center,
    );
    ui.hit(Layer::Chrome, shape_r, HitAction::CycleWindowShape);
    right_cursor = shape_r.x - 14.0;

    // Center Segmented Screen Switcher (auto-fits between Brand title and right controls!)
    let left_limit = brand_r.x + 132.0;
    let avail_mid = (right_cursor - left_limit).max(240.0);
    let seg_w = avail_mid.min(400.0);
    let seg_x = left_limit + (avail_mid - seg_w) * 0.5;
    let seg_rect = Rect::new(seg_x, cy - 18.0, seg_w, 36.0);
    ui.bordered_rect(
        Layer::Chrome,
        seg_rect,
        11.0,
        TokenId::SurfaceSunken,
        TokenId::BorderSubtle,
        1.0,
        false,
    );
    let tab_w = (seg_rect.w - 8.0) / Screen::ALL.len() as f32;
    let pill_x = seg_rect.x + 4.0 + state.tab_pill_x.value.clamp(0.0, 3.0) * tab_w;
    ui.push_sdf(
        Layer::Chrome,
        Rect::new(pill_x, seg_rect.y + 4.0, tab_w, seg_rect.h - 8.0),
        ShapeKind::RoundedRect,
        8.0,
        TokenId::AccentPrimary,
        TokenId::AccentHover,
        FillKind::LinearGradient,
        5.0,
        false,
    );
    for (i, scr) in Screen::ALL.iter().enumerate() {
        let tr = Rect::new(
            seg_rect.x + 4.0 + i as f32 * tab_w,
            seg_rect.y + 4.0,
            tab_w,
            seg_rect.h - 8.0,
        );
        let active = state.screen == *scr;
        ui.draw_text(
            Layer::Chrome,
            scr.short_label(),
            [tr.cx(), tr.cy() + 4.5],
            12.5,
            if active {
                TokenId::TextOnAccent
            } else {
                TokenId::TextSecondary
            },
            TextAlign::Center,
        );
        ui.hit(Layer::Chrome, tr, HitAction::SelectScreen(*scr));
    }
}

fn build_left_sidebar(
    ui: &mut UiBuilder<'_>,
    state: &AppState,
    r: Rect,
    t: f32,
    rounded: bool,
) {
    if rounded {
        ui.add_region_round_rect(r, 16.0);
        ui.bordered_rect(
            Layer::Chrome,
            r,
            16.0,
            TokenId::SurfaceSecondary,
            TokenId::BorderStrong,
            1.2,
            false,
        );
    } else {
        ui.push_sdf(
            Layer::Chrome,
            r,
            ShapeKind::RoundedRect,
            0.0,
            TokenId::SurfaceSecondary,
            TokenId::SurfaceSecondary,
            FillKind::Solid,
            0.0,
            false,
        );
        ui.push_sdf(
            Layer::Chrome,
            Rect::new(r.x + r.w - 1.0, r.y, 1.0, r.h),
            ShapeKind::RoundedRect,
            0.0,
            TokenId::BorderSubtle,
            TokenId::BorderSubtle,
            FillKind::Solid,
            0.0,
            false,
        );
    }

    let text_alpha = ((t - 0.35) / 0.55).clamp(0.0, 1.0);
    ui.draw_text_alpha(
        Layer::Chrome,
        "NAVIGATION",
        [r.x + 18.0, r.y + 26.0],
        11.0,
        TokenId::TextMuted,
        text_alpha,
        TextAlign::Left,
    );

    let nav_y0 = r.y + 40.0;
    let item_h = 44.0;
    let item_gap = 8.0;

    // Animated sliding vertical accent indicator pill
    let ind_y = nav_y0 + state.nav_indicator_y.value * (item_h + item_gap) + 8.0;
    ui.push_sdf(
        Layer::Chrome,
        Rect::new(r.x + 4.0, ind_y, 4.0, item_h - 16.0),
        ShapeKind::Capsule,
        0.0,
        TokenId::AccentPrimary,
        TokenId::Info,
        FillKind::LinearGradient,
        4.0,
        false,
    );

    let icons = [
        (ShapeKind::Squircle, 4.0, TokenId::AccentPrimary),
        (ShapeKind::Capsule, 0.0, TokenId::Success),
        (ShapeKind::Star, 5.0, TokenId::Warning),
        (ShapeKind::RegularPolygon, 6.0, TokenId::Info),
    ];

    for (i, scr) in Screen::ALL.iter().enumerate() {
        let item_r = Rect::new(
            r.x + 12.0,
            nav_y0 + i as f32 * (item_h + item_gap),
            r.w - 24.0,
            item_h,
        );
        let active = state.screen == *scr;
        let hovered = state.hovered == Some(HitAction::SelectScreen(*scr));
        if active || hovered {
            ui.push_sdf(
                Layer::Chrome,
                item_r,
                ShapeKind::RoundedRect,
                11.0,
                if active {
                    TokenId::AccentSubtle
                } else {
                    TokenId::SurfaceElevated
                },
                TokenId::SurfaceElevated,
                FillKind::Solid,
                0.0,
                false,
            );
        }
        let (ishape, ip0, itok) = icons[i];
        let (iw, ih) = if ishape == ShapeKind::Capsule {
            (20.0, 11.0)
        } else {
            (18.0, 18.0)
        };
        ui.push_sdf(
            Layer::Chrome,
            Rect::new(
                item_r.x + 12.0 + (18.0 - iw) * 0.5,
                item_r.cy() - ih * 0.5,
                iw,
                ih,
            ),
            ishape,
            ip0,
            if active { itok } else { TokenId::TextSecondary },
            TokenId::AccentHover,
            FillKind::Solid,
            0.0,
            false,
        );
        ui.draw_text_alpha(
            Layer::Chrome,
            scr.label(),
            [item_r.x + 42.0, item_r.cy() + 5.0],
            14.0,
            if active {
                TokenId::TextPrimary
            } else {
                TokenId::TextSecondary
            },
            text_alpha,
            TextAlign::Left,
        );
        if text_alpha > 0.2 {
            let badge = match scr {
                Screen::Overview => ENV_OPTIONS[state.env_idx].chars().take(4).collect::<String>(),
                Screen::Inputs => format!("{}", state.active_chip_count()),
                Screen::Menus => format!("{}d", state.hero_rotation as i32),
                Screen::Settings => SEGMENT_LABELS[state.segment_idx]
                    .chars()
                    .take(3)
                    .collect::<String>(),
            };
            let br = Rect::new(item_r.x + item_r.w - 44.0, item_r.cy() - 10.0, 36.0, 20.0);
            let mut bcol = ui.theme_ubo.get(TokenId::SurfaceSunken).to_array();
            bcol[3] *= text_alpha;
            ui.push_sdf_color(Layer::Chrome, br, ShapeKind::Capsule, 0.0, bcol, 0.0, 0.0);
            ui.draw_text_alpha(
                Layer::Chrome,
                &badge,
                [br.cx(), br.cy() + 4.0],
                10.5,
                TokenId::TextSecondary,
                text_alpha,
                TextAlign::Center,
            );
        }
        ui.hit(Layer::Chrome, item_r, HitAction::SelectScreen(*scr));
    }

    // Quick Theme switch button in sidebar
    if text_alpha > 0.15 {
        let info_r = Rect::new(r.x + 14.0, r.y + r.h - 178.0, r.w - 28.0, 108.0);
        let mut bg = ui.theme_ubo.get(TokenId::SurfaceSunken).to_array();
        bg[3] *= text_alpha;
        ui.push_sdf_color(
            Layer::Chrome,
            info_r,
            ShapeKind::RoundedRect,
            12.0,
            bg,
            0.0,
            0.0,
        );
        ui.draw_text_alpha(
            Layer::Chrome,
            "LIVE WINDOW",
            [info_r.x + 12.0, info_r.y + 20.0],
            10.5,
            TokenId::TextMuted,
            text_alpha,
            TextAlign::Left,
        );
        let mode_str = ui.fit_text(state.window_shape.label(), 13.0, info_r.w - 24.0);
        ui.draw_text_alpha(
            Layer::Chrome,
            &mode_str,
            [info_r.x + 12.0, info_r.y + 40.0],
            13.0,
            TokenId::AccentPrimary,
            text_alpha,
            TextAlign::Left,
        );
        let geo_str = format!(
            "{}x{} @ ({}, {})",
            state.window_size[0], state.window_size[1], state.window_pos[0], state.window_pos[1]
        );
        let geo_fit = ui.fit_text(&geo_str, 11.0, info_r.w - 24.0);
        ui.draw_text_alpha(
            Layer::Chrome,
            &geo_fit,
            [info_r.x + 12.0, info_r.y + 60.0],
            11.0,
            TokenId::TextSecondary,
            text_alpha,
            TextAlign::Left,
        );
        let theme_btn = Rect::new(info_r.x + 10.0, info_r.y + 72.0, info_r.w - 20.0, 26.0);
        ui.bordered_rect(
            Layer::Chrome,
            theme_btn,
            7.0,
            TokenId::SurfaceElevated,
            TokenId::BorderSubtle,
            1.0,
            false,
        );
        ui.draw_text_alpha(
            Layer::Chrome,
            THEMES[state.theme_idx].0,
            [theme_btn.cx(), theme_btn.cy() + 4.0],
            11.0,
            TokenId::TextPrimary,
            text_alpha,
            TextAlign::Center,
        );
        ui.hit(Layer::Chrome, theme_btn, HitAction::CycleTheme);
    }

    // Bottom collapse/expand button
    let foot_btn = Rect::new(r.x + 14.0, r.y + r.h - 54.0, r.w - 28.0, 38.0);
    let foot_hov = state.hovered == Some(HitAction::ToggleLeftSidebar);
    ui.bordered_rect(
        Layer::Chrome,
        foot_btn,
        10.0,
        if foot_hov {
            TokenId::SurfaceElevated
        } else {
            TokenId::SurfaceSunken
        },
        TokenId::BorderSubtle,
        1.1,
        false,
    );
    let foot_txt = if t > 0.55 { "<< Collapse" } else { ">>" };
    ui.draw_text(
        Layer::Chrome,
        foot_txt,
        [foot_btn.cx(), foot_btn.cy() + 5.0],
        12.5,
        TokenId::TextSecondary,
        TextAlign::Center,
    );
    ui.hit(Layer::Chrome, foot_btn, HitAction::ToggleLeftSidebar);
}

fn draw_screen_header(ui: &mut UiBuilder<'_>, area: Rect, title: &str, subtitle: &str) -> f32 {
    if ui.island_mode {
        let hr = Rect::new(area.x, area.y, area.w, 60.0);
        ui.card(Layer::Screen, hr, 0.0);
        ui.draw_text(
            Layer::Screen,
            title,
            [hr.x + 18.0, hr.y + 26.0],
            20.0,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        let sub = ui.fit_text(subtitle, 12.5, hr.w - 36.0);
        ui.draw_text(
            Layer::Screen,
            &sub,
            [hr.x + 18.0, hr.y + 46.0],
            12.5,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
        area.y + 74.0
    } else {
        ui.draw_text(
            Layer::Screen,
            title,
            [area.x, area.y + 22.0],
            23.0,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        let sub = ui.fit_text(subtitle, 13.0, area.w);
        ui.draw_text(
            Layer::Screen,
            &sub,
            [area.x, area.y + 44.0],
            13.0,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
        area.y + 60.0
    }
}

// ---------------------------------------------------------------------------
// Screen 1: Overview
// ---------------------------------------------------------------------------

fn build_overview_screen(ui: &mut UiBuilder<'_>, state: &AppState, area: Rect, gap: f32) {
    let kpi_y = draw_screen_header(
        ui,
        area,
        "Workspace Overview",
        "Dynamic multi-screen command center — switch Window Shape above for detached click-through islands!",
    );

    // KPI Cards Row (4 cards)
    let kpi_h = 100.0;
    let kpi_w = (area.w - gap * 3.0) / 4.0;
    let kpis = [
        (
            "WINDOW SHAPE",
            state.window_shape.label().to_string(),
            if state.frameless {
                "Frameless + Click-Through".to_string()
            } else {
                "Native OS Frame".to_string()
            },
            TokenId::AccentPrimary,
            1.0f32,
        ),
        (
            "ACTIVE WORKERS",
            format!("{} Nodes", state.workers),
            RADIO_OPTIONS[state.radio_idx].to_string(),
            TokenId::Success,
            state.workers as f32 / 12.0,
        ),
        (
            "SPRING STIFFNESS",
            format!("{:.0} N/m", state.stiffness),
            format!("Preset: {}", SPRING_PRESETS[state.spring_preset_idx].0),
            TokenId::Info,
            (state.stiffness - 120.0) / 480.0,
        ),
        (
            "FILTER CHIPS",
            format!("{} / {} Active", state.active_chip_count(), CHIP_LABELS.len()),
            format!("Corner radius {:.0}px", state.roundness),
            TokenId::Warning,
            state.active_chip_count() as f32 / CHIP_LABELS.len() as f32,
        ),
    ];

    for (i, (title, val, sub, accent, prog)) in kpis.iter().enumerate() {
        let r = Rect::new(area.x + i as f32 * (kpi_w + gap), kpi_y, kpi_w, kpi_h);
        ui.card(Layer::Screen, r, 10.0);
        ui.draw_text(
            Layer::Screen,
            title,
            [r.x + 16.0, r.y + 22.0],
            11.0,
            TokenId::TextMuted,
            TextAlign::Left,
        );
        let vfit = ui.fit_text(val, 19.0, r.w - 32.0);
        ui.draw_text(
            Layer::Screen,
            &vfit,
            [r.x + 16.0, r.y + 49.0],
            19.0,
            TokenId::TextPrimary,
            TextAlign::Left,
        );
        let sfit = ui.fit_text(sub, 12.0, r.w - 32.0);
        ui.draw_text(
            Layer::Screen,
            &sfit,
            [r.x + 16.0, r.y + 70.0],
            12.0,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
        let bar_r = Rect::new(r.x + 16.0, r.y + r.h - 14.0, r.w - 32.0, 5.0);
        ui.push_sdf(
            Layer::Screen,
            bar_r,
            ShapeKind::Capsule,
            0.0,
            TokenId::SurfaceSunken,
            TokenId::SurfaceSunken,
            FillKind::Solid,
            0.0,
            false,
        );
        ui.push_sdf(
            Layer::Screen,
            Rect::new(bar_r.x, bar_r.y, (bar_r.w * prog.clamp(0.08, 1.0)).max(6.0), 5.0),
            ShapeKind::Capsule,
            0.0,
            *accent,
            TokenId::AccentHover,
            FillKind::LinearGradient,
            0.0,
            false,
        );
    }

    // Bottom 2-column grid
    let body_y = kpi_y + kpi_h + gap;
    let body_h = (area.y + area.h - body_y).max(240.0);
    let left_w = (area.w - gap) * 0.57;
    let right_w = area.w - gap - left_w;

    // Left Card: Quick Command, Dropdowns & Deployment
    let left_r = Rect::new(area.x, body_y, left_w, body_h);
    ui.card(Layer::Screen, left_r, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Quick Command & Target Menus",
        [left_r.x + 20.0, left_r.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );
    ui.draw_text(
        Layer::Screen,
        "Type a command or pick deployment targets & window shapes from floating menus",
        [left_r.x + 20.0, left_r.y + 48.0],
        12.5,
        TokenId::TextSecondary,
        TextAlign::Left,
    );

    let search_r = Rect::new(left_r.x + 20.0, left_r.y + 82.0, left_r.w - 40.0, 40.0);
    let search_val = state.search_text.clone();
    ui.text_input(
        Layer::Screen,
        search_r,
        "COMMAND / SEARCH INPUT (PRESS ENTER TO RUN)",
        &search_val,
        "Type a command, note, or filter...",
        false,
        TextFieldId::Search,
        state,
        0.0,
    );

    let dd_y = search_r.y + 72.0;
    let dd_w = (left_r.w - 56.0) * 0.5;
    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, dd_y, dd_w, 40.0),
        "TARGET ENVIRONMENT",
        DropdownId::Environment,
        state,
    );
    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(left_r.x + 36.0 + dd_w, dd_y, dd_w, 40.0),
        "WINDOW SILHOUETTE (CLICK-THROUGH)",
        DropdownId::WindowShape,
        state,
    );

    let btn_y = (dd_y + 66.0).min(left_r.y + left_r.h - 104.0);
    let btn_w = ((left_r.w - 56.0) * 0.34).max(110.0);
    ui.button(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, btn_y, btn_w, 38.0),
        "Deploy Preview",
        true,
        state.hovered == Some(HitAction::DeployPreview),
        HitAction::DeployPreview,
    );
    ui.button(
        Layer::Screen,
        Rect::new(left_r.x + 32.0 + btn_w, btn_y, btn_w, 38.0),
        "Open Inspector",
        false,
        state.hovered == Some(HitAction::ToggleRightDrawer),
        HitAction::ToggleRightDrawer,
    );
    let third_x = left_r.x + 44.0 + btn_w * 2.0;
    let third_w = (left_r.x + left_r.w - 20.0 - third_x).max(90.0);
    ui.button(
        Layer::Screen,
        Rect::new(third_x, btn_y, third_w, 38.0),
        "Inputs ->",
        false,
        state.hovered == Some(HitAction::SelectScreen(Screen::Inputs)),
        HitAction::SelectScreen(Screen::Inputs),
    );

    let foot_r = Rect::new(
        left_r.x + 20.0,
        left_r.y + left_r.h - 52.0,
        left_r.w - 40.0,
        34.0,
    );
    ui.push_sdf(
        Layer::Screen,
        foot_r,
        ShapeKind::RoundedRect,
        10.0,
        TokenId::SurfaceSunken,
        TokenId::SurfaceSunken,
        FillKind::Solid,
        0.0,
        false,
    );
    let foot_msg = ui.fit_text(
        &format!(
            "Drag top bar to move  •  Drag edges/corner grip to resize  •  [F] Frame  •  [W] Window Shape"
        ),
        12.0,
        foot_r.w - 20.0,
    );
    ui.draw_text(
        Layer::Screen,
        &foot_msg,
        [foot_r.x + 10.0, foot_r.cy() + 4.5],
        12.0,
        TokenId::TextSecondary,
        TextAlign::Left,
    );

    // Right Card: Live Morphing Status & Recent Activity
    let right_r = Rect::new(left_r.x + left_r.w + gap, body_y, right_w, body_h);
    ui.card(Layer::Screen, right_r, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Live Engine Pulse",
        [right_r.x + 20.0, right_r.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    let orb_r = Rect::new(right_r.cx() - 46.0, right_r.y + 48.0, 92.0, 92.0);
    let mt = state.overview_orb_t.value.clamp(0.0, 1.0);
    ui.sdf[Layer::Screen as usize].push(GpuNodeInstance {
        pos_size: [orb_r.cx(), orb_r.cy(), 44.0, 44.0],
        params_a: [4.2, 0.46, if state.switches[2] { 18.0 } else { 0.0 }, 0.0],
        params_b: [5.0, mt, 0.0, state.elapsed * 0.35],
        color_a: Oklab::WHITE.to_array(),
        color_b: Oklab::WHITE.to_array(),
        grad_geom: [-1.0, -0.7, 1.0, 0.7],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(
                ShapeKind::Squircle,
                ShapeKind::Star,
                FillKind::MeshGradient,
                CsgOp::None,
            ),
            GpuNodeInstance::pack_tokens(TokenId::AccentPrimary.0, TokenId::Success.0),
            node_flags::VISIBLE | node_flags::USE_TOKEN_A | node_flags::USE_TOKEN_B,
            0,
        ],
    });
    ui.hit(Layer::Screen, orb_r, HitAction::DeployPreview);

    ui.draw_text(
        Layer::Screen,
        "Click orb to morph & trigger deploy toast",
        [right_r.cx(), orb_r.y + orb_r.h + 20.0],
        12.0,
        TokenId::TextMuted,
        TextAlign::Center,
    );

    let feed_y = orb_r.y + orb_r.h + 42.0;
    ui.draw_text(
        Layer::Screen,
        "RECENT ACTIVITY",
        [right_r.x + 20.0, feed_y],
        11.0,
        TokenId::TextMuted,
        TextAlign::Left,
    );
    for (idx, entry) in state.activity_log.iter().take(4).enumerate() {
        let row_y = feed_y + 14.0 + idx as f32 * 30.0;
        if row_y + 24.0 > right_r.y + right_r.h - 14.0 {
            break;
        }
        let rr = Rect::new(right_r.x + 18.0, row_y, right_r.w - 36.0, 24.0);
        ui.push_sdf(
            Layer::Screen,
            rr,
            ShapeKind::RoundedRect,
            7.0,
            TokenId::SurfaceSunken,
            TokenId::SurfaceSunken,
            FillKind::Solid,
            0.0,
            false,
        );
        let fit = ui.fit_text(entry, 12.0, rr.w - 18.0);
        ui.draw_text(
            Layer::Screen,
            &fit,
            [rr.x + 10.0, rr.cy() + 4.0],
            12.0,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
    }
}

// ---------------------------------------------------------------------------
// Screen 2: Inputs Studio
// ---------------------------------------------------------------------------

fn build_inputs_screen(ui: &mut UiBuilder<'_>, state: &AppState, area: Rect, gap: f32) {
    let body_y = draw_screen_header(
        ui,
        area,
        "Inputs Studio",
        "Live keyboard text inputs, password masking, sliders, stepper, switches, checkboxes, radios & filter chips",
    );

    let body_h = (area.y + area.h - body_y).max(380.0);
    let col_w = (area.w - gap) * 0.5;

    let left_r = Rect::new(area.x, body_y, col_w, body_h);
    ui.card(Layer::Screen, left_r, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Text, Credentials & Numeric Stepper",
        [left_r.x + 20.0, left_r.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    let f_w = left_r.w - 40.0;
    let name_val = state.display_name.clone();
    ui.text_input(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, left_r.y + 68.0, f_w, 38.0),
        "DISPLAY NAME",
        &name_val,
        "Enter display name...",
        false,
        TextFieldId::DisplayName,
        state,
        0.0,
    );

    let handle_val = state.workspace_handle.clone();
    let handle_label = format!("WORKSPACE HANDLE ({} chars)", handle_val.chars().count());
    ui.text_input(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, left_r.y + 138.0, f_w, 38.0),
        &handle_label,
        &handle_val,
        "workspace-slug",
        false,
        TextFieldId::WorkspaceHandle,
        state,
        0.0,
    );

    let pass_rect = Rect::new(left_r.x + 20.0, left_r.y + 208.0, f_w, 38.0);
    let secret_val = state.api_secret.clone();
    ui.text_input(
        Layer::Screen,
        pass_rect,
        "API SECRET TOKEN (PASSWORD INPUT)",
        &secret_val,
        "Enter secret token...",
        !state.password_visible,
        TextFieldId::ApiSecret,
        state,
        66.0,
    );
    let rev_btn = Rect::new(
        pass_rect.x + pass_rect.w - 62.0,
        pass_rect.y + 5.0,
        54.0,
        28.0,
    );
    let rev_hov = state.hovered == Some(HitAction::TogglePasswordReveal);
    ui.bordered_rect(
        Layer::Screen,
        rev_btn,
        8.0,
        if rev_hov {
            TokenId::AccentSubtle
        } else {
            TokenId::SurfaceElevated
        },
        TokenId::BorderStrong,
        1.0,
        false,
    );
    ui.draw_text(
        Layer::Screen,
        if state.password_visible { "Hide" } else { "Show" },
        [rev_btn.cx(), rev_btn.cy() + 4.5],
        12.0,
        TokenId::TextPrimary,
        TextAlign::Center,
    );
    ui.hit(Layer::Screen, rev_btn, HitAction::TogglePasswordReveal);

    let step_y = left_r.y + 282.0;
    ui.draw_text(
        Layer::Screen,
        "WORKER THREADS (NUMERIC STEPPER)",
        [left_r.x + 22.0, step_y - 8.0],
        12.0,
        TokenId::TextSecondary,
        TextAlign::Left,
    );
    let step_box = Rect::new(left_r.x + 20.0, step_y, f_w, 44.0);
    ui.bordered_rect(
        Layer::Screen,
        step_box,
        11.0,
        TokenId::SurfaceSunken,
        TokenId::BorderSubtle,
        1.1,
        false,
    );
    let minus_r = Rect::new(step_box.x + 6.0, step_box.y + 5.0, 40.0, 34.0);
    let plus_r = Rect::new(step_box.x + step_box.w - 46.0, step_box.y + 5.0, 40.0, 34.0);
    ui.button(
        Layer::Screen,
        minus_r,
        "-",
        false,
        state.hovered == Some(HitAction::StepperDelta(-1)),
        HitAction::StepperDelta(-1),
    );
    ui.button(
        Layer::Screen,
        plus_r,
        "+",
        true,
        state.hovered == Some(HitAction::StepperDelta(1)),
        HitAction::StepperDelta(1),
    );
    ui.draw_text(
        Layer::Screen,
        &format!("{} active workers", state.workers),
        [step_box.cx(), step_box.cy() + 5.5],
        15.0,
        TokenId::TextPrimary,
        TextAlign::Center,
    );

    let chips_y = step_y + 68.0;
    ui.draw_text(
        Layer::Screen,
        "MULTI-SELECT FILTER CHIPS",
        [left_r.x + 22.0, chips_y],
        12.0,
        TokenId::TextSecondary,
        TextAlign::Left,
    );
    let chip_cols = 3usize;
    let chip_gap = 10.0;
    let chip_w = (f_w - chip_gap * (chip_cols - 1) as f32) / chip_cols as f32;
    for (i, &lbl) in CHIP_LABELS.iter().enumerate() {
        let row = i / chip_cols;
        let col = i % chip_cols;
        let cr = Rect::new(
            left_r.x + 20.0 + col as f32 * (chip_w + chip_gap),
            chips_y + 14.0 + row as f32 * 38.0,
            chip_w,
            30.0,
        );
        if cr.y + cr.h > left_r.y + left_r.h - 10.0 {
            continue;
        }
        let on = state.chips[i];
        let hov = state.hovered == Some(HitAction::ToggleChip(i));
        if on {
            ui.push_sdf(
                Layer::Screen,
                cr,
                ShapeKind::Capsule,
                0.0,
                TokenId::AccentPrimary,
                TokenId::AccentHover,
                FillKind::LinearGradient,
                if hov { 8.0 } else { 3.0 },
                false,
            );
            ui.draw_text(
                Layer::Screen,
                lbl,
                [cr.cx(), cr.cy() + 4.5],
                13.0,
                TokenId::TextOnAccent,
                TextAlign::Center,
            );
        } else {
            ui.bordered_rect(
                Layer::Screen,
                cr,
                15.0,
                if hov {
                    TokenId::SurfaceElevated
                } else {
                    TokenId::SurfaceSunken
                },
                if hov {
                    TokenId::AccentPrimary
                } else {
                    TokenId::BorderSubtle
                },
                1.2,
                false,
            );
            ui.draw_text(
                Layer::Screen,
                lbl,
                [cr.cx(), cr.cy() + 4.5],
                13.0,
                TokenId::TextSecondary,
                TextAlign::Center,
            );
        }
        ui.hit(Layer::Screen, cr, HitAction::ToggleChip(i));
    }

    let right_x = left_r.x + left_r.w + gap;
    let top_card_h = (body_h - gap) * 0.54;
    let rt_r = Rect::new(right_x, body_y, col_w, top_card_h);
    ui.card(Layer::Screen, rt_r, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Live Physics Sliders & Toggle Switches",
        [rt_r.x + 20.0, rt_r.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    let sl_w = rt_r.w - 40.0;
    let stiff_norm = (state.stiffness - 120.0) / 480.0;
    let stiff_txt = format!("{:.0} N/m", state.stiffness);
    ui.slider(
        Layer::Screen,
        Rect::new(rt_r.x + 20.0, rt_r.y + 42.0, sl_w, 42.0),
        "Spring Stiffness",
        &stiff_txt,
        stiff_norm,
        SliderId::Stiffness,
        state,
    );

    let rad_norm = (state.roundness - 2.0) / 24.0;
    let rad_txt = format!("{:.0} px", state.roundness);
    ui.slider(
        Layer::Screen,
        Rect::new(rt_r.x + 20.0, rt_r.y + 96.0, sl_w, 42.0),
        "UI Corner Roundness",
        &rad_txt,
        rad_norm,
        SliderId::Roundness,
        state,
    );

    for (i, &lbl) in SWITCH_LABELS.iter().enumerate() {
        let sy = rt_r.y + 154.0 + i as f32 * 36.0;
        if sy + 28.0 > rt_r.y + rt_r.h - 6.0 {
            break;
        }
        ui.toggle_switch(
            Layer::Screen,
            Rect::new(rt_r.x + 20.0, sy, sl_w, 30.0),
            lbl,
            i,
            state,
        );
    }

    let rb_y = rt_r.y + rt_r.h + gap;
    let rb_h = (area.y + area.h - rb_y).max(160.0);
    let rb_r = Rect::new(right_x, rb_y, col_w, rb_h);
    ui.card(Layer::Screen, rb_r, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Checkboxes & Radio Selection",
        [rb_r.x + 20.0, rb_r.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    for (i, &lbl) in CHECKBOX_LABELS.iter().enumerate() {
        let cy = rb_r.y + 44.0 + i as f32 * 32.0;
        ui.checkbox(
            Layer::Screen,
            Rect::new(rb_r.x + 20.0, cy, rb_r.w - 40.0, 26.0),
            lbl,
            i,
            state,
        );
    }

    let radio_y = rb_r.y + 156.0;
    ui.draw_text(
        Layer::Screen,
        "RENDER PRIORITY (RADIO GROUP)",
        [rb_r.x + 20.0, radio_y],
        11.5,
        TokenId::TextSecondary,
        TextAlign::Left,
    );
    let rw = (rb_r.w - 40.0) / RADIO_OPTIONS.len() as f32;
    for (i, &lbl) in RADIO_OPTIONS.iter().enumerate() {
        ui.radio(
            Layer::Screen,
            Rect::new(rb_r.x + 20.0 + i as f32 * rw, radio_y + 12.0, rw - 6.0, 28.0),
            lbl,
            i,
            state,
        );
    }
}

// ---------------------------------------------------------------------------
// Screen 3: Menus & Morph Lab
// ---------------------------------------------------------------------------

fn build_menus_screen(ui: &mut UiBuilder<'_>, state: &AppState, area: Rect, gap: f32) {
    let body_y = draw_screen_header(
        ui,
        area,
        "Dropdown Menus & Live SDF Morph Lab",
        "Floating layered dropdown menus controlling live GPU SDF shapes, fills, springs, and OKLCH themes",
    );

    let body_h = (area.y + area.h - body_y).max(360.0);
    let left_w = (area.w - gap) * 0.46;
    let right_w = area.w - gap - left_w;

    let left_r = Rect::new(area.x, body_y, left_w, body_h);
    ui.card(Layer::Screen, left_r, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Interactive Dropdown Controls",
        [left_r.x + 20.0, left_r.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    let fw = left_r.w - 40.0;
    let half_w = (fw - 14.0) * 0.5;
    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, left_r.y + 66.0, half_w, 38.0),
        "GEOMETRY SHAPE",
        DropdownId::ShapePreset,
        state,
    );
    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(left_r.x + 34.0 + half_w, left_r.y + 66.0, half_w, 38.0),
        "OKLCH FILL SHADER",
        DropdownId::FillStyle,
        state,
    );
    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, left_r.y + 136.0, half_w, 38.0),
        "SPRING FEEL PRESET",
        DropdownId::SpringFeel,
        state,
    );
    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(left_r.x + 34.0 + half_w, left_r.y + 136.0, half_w, 38.0),
        "COLOR THEME (120HZ UBO)",
        DropdownId::ThemePalette,
        state,
    );

    let rot_txt = format!("{:.0} deg", state.hero_rotation);
    ui.slider(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, left_r.y + 196.0, fw, 42.0),
        "Rotation Angle",
        &rot_txt,
        state.hero_rotation / 360.0,
        SliderId::HeroRotation,
        state,
    );
    let scl_txt = format!("{:.0}%", state.hero_scale * 100.0);
    ui.slider(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, left_r.y + 252.0, fw, 42.0),
        "Preview Scale",
        &scl_txt,
        (state.hero_scale - 0.55) / 0.70,
        SliderId::HeroScale,
        state,
    );

    let (shape_name, shape_kind, p0, p1) = SHAPE_OPTIONS[state.shape_idx];
    let (morph_dst_kind, morph_dst_p0, morph_btn_label) = if shape_kind == ShapeKind::Star {
        (ShapeKind::Squircle, 4.2f32, "Morph -> Squircle")
    } else {
        (ShapeKind::Star, 5.0f32, "Morph -> Star")
    };

    let act_y = (left_r.y + 318.0).min(left_r.y + left_r.h - 54.0);
    ui.button(
        Layer::Screen,
        Rect::new(left_r.x + 20.0, act_y, half_w, 38.0),
        if state.hero_morphed {
            "Unmorph Shape"
        } else {
            morph_btn_label
        },
        true,
        state.hovered == Some(HitAction::MorphHero),
        HitAction::MorphHero,
    );
    ui.button(
        Layer::Screen,
        Rect::new(left_r.x + 34.0 + half_w, act_y, half_w, 38.0),
        "Randomize",
        false,
        state.hovered == Some(HitAction::RandomizeMorph),
        HitAction::RandomizeMorph,
    );

    let right_r = Rect::new(left_r.x + left_r.w + gap, body_y, right_w, body_h);
    ui.card(Layer::Screen, right_r, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Live GPU Preview Stage (Click Shape to Morph)",
        [right_r.x + 20.0, right_r.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    let stage_r = Rect::new(
        right_r.x + 20.0,
        right_r.y + 46.0,
        right_r.w - 40.0,
        right_r.h - 108.0,
    );
    ui.push_sdf(
        Layer::Screen,
        stage_r,
        ShapeKind::RoundedRect,
        (state.roundness * 0.85).clamp(6.0, 22.0),
        TokenId::SurfaceSunken,
        TokenId::SurfaceSecondary,
        FillKind::LinearGradient,
        0.0,
        false,
    );

    let (fill_name, fill_kind) = FILL_OPTIONS[state.fill_idx];
    let base_r = (stage_r.w.min(stage_r.h) * 0.34).clamp(48.0, 145.0) * state.hero_scale;
    let hero_hw = if shape_kind == ShapeKind::Capsule {
        base_r * 1.35
    } else {
        base_r
    };
    let hero_hh = if shape_kind == ShapeKind::Capsule {
        base_r * 0.62
    } else {
        base_r
    };
    let mt = state.hero_morph_t.value.clamp(0.0, 1.0);
    let rot_rad = state.hero_rotation.to_radians();
    let hovered_hero = state.hovered == Some(HitAction::MorphHero);
    ui.sdf[Layer::Screen as usize].push(GpuNodeInstance {
        pos_size: [stage_r.cx(), stage_r.cy(), hero_hw, hero_hh],
        params_a: [
            p0,
            if p1 > 0.0 { p1 } else { 0.45 },
            if state.switches[2] { 24.0 } else { 0.0 },
            0.0,
        ],
        params_b: [morph_dst_p0, mt, 0.0, rot_rad],
        color_a: Oklab::WHITE.to_array(),
        color_b: Oklab::WHITE.to_array(),
        grad_geom: [-1.0, -0.8, 1.0, 0.8],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(shape_kind, morph_dst_kind, fill_kind, CsgOp::None),
            GpuNodeInstance::pack_tokens(TokenId::AccentPrimary.0, TokenId::Success.0),
            node_flags::VISIBLE
                | node_flags::USE_TOKEN_A
                | node_flags::USE_TOKEN_B
                | if hovered_hero { node_flags::FOCUSED } else { 0 },
            0,
        ],
    });
    ui.hit(
        Layer::Screen,
        Rect::new(
            stage_r.cx() - hero_hw,
            stage_r.cy() - hero_hh,
            hero_hw * 2.0,
            hero_hh * 2.0,
        ),
        HitAction::MorphHero,
    );

    let meta = format!(
        "Shape: {}   •   Fill: {}   •   Morph: {:.0}%   •   Theme: {}",
        shape_name,
        fill_name,
        mt * 100.0,
        THEMES[state.theme_idx].0
    );
    let meta_fit = ui.fit_text(&meta, 13.0, right_r.w - 40.0);
    ui.draw_text(
        Layer::Screen,
        &meta_fit,
        [right_r.cx(), right_r.y + right_r.h - 26.0],
        13.0,
        TokenId::TextSecondary,
        TextAlign::Center,
    );
}

// ---------------------------------------------------------------------------
// Screen 4: Settings & Live State Summary
// ---------------------------------------------------------------------------

fn build_settings_screen(ui: &mut UiBuilder<'_>, state: &AppState, area: Rect, gap: f32) {
    let top_y = draw_screen_header(
        ui,
        area,
        "Settings & Synchronized State",
        "Frameless window silhouette, segmented controls, dropdowns, and full real-time state across all screens",
    );

    let top_h = 158.0;
    let top_card = Rect::new(area.x, top_y, area.w, top_h);
    ui.card(Layer::Screen, top_card, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Window Shape, Access & Behavior",
        [top_card.x + 20.0, top_card.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    let col_w = (top_card.w - 68.0) / 3.0;
    let ctrl_y = top_card.y + 74.0;

    ui.draw_text(
        Layer::Screen,
        "ACCESS ROLE (SEGMENTED CONTROL)",
        [top_card.x + 22.0, ctrl_y - 8.0],
        12.0,
        TokenId::TextSecondary,
        TextAlign::Left,
    );
    let seg_r = Rect::new(top_card.x + 20.0, ctrl_y, col_w, 38.0);
    ui.bordered_rect(
        Layer::Screen,
        seg_r,
        11.0,
        TokenId::SurfaceSunken,
        TokenId::BorderSubtle,
        1.1,
        false,
    );
    let sw = (seg_r.w - 8.0) / SEGMENT_LABELS.len() as f32;
    let sp_x = seg_r.x + 4.0 + state.segment_pill_t.value.clamp(0.0, 2.0) * sw;
    ui.push_sdf(
        Layer::Screen,
        Rect::new(sp_x, seg_r.y + 4.0, sw, seg_r.h - 8.0),
        ShapeKind::RoundedRect,
        8.0,
        TokenId::AccentPrimary,
        TokenId::AccentHover,
        FillKind::LinearGradient,
        4.0,
        false,
    );
    for (i, &lbl) in SEGMENT_LABELS.iter().enumerate() {
        let ir = Rect::new(
            seg_r.x + 4.0 + i as f32 * sw,
            seg_r.y + 4.0,
            sw,
            seg_r.h - 8.0,
        );
        ui.draw_text(
            Layer::Screen,
            lbl,
            [ir.cx(), ir.cy() + 5.0],
            13.0,
            if state.segment_idx == i {
                TokenId::TextOnAccent
            } else {
                TokenId::TextSecondary
            },
            TextAlign::Center,
        );
        ui.hit(Layer::Screen, ir, HitAction::SelectSegment(i));
    }

    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(top_card.x + 34.0 + col_w, ctrl_y, col_w, 38.0),
        "WINDOW SILHOUETTE",
        DropdownId::WindowShape,
        state,
    );
    ui.dropdown_trigger(
        Layer::Screen,
        Rect::new(top_card.x + 48.0 + col_w * 2.0, ctrl_y, col_w, 38.0),
        "NOTIFICATION CHANNEL",
        DropdownId::NotifyChannel,
        state,
    );

    let sum_y = top_y + top_h + gap;
    let sum_h = (area.y + area.h - sum_y).max(210.0);
    let sum_card = Rect::new(area.x, sum_y, area.w, sum_h);
    ui.card(Layer::Screen, sum_card, 12.0);
    ui.draw_text(
        Layer::Screen,
        "Live State Matrix",
        [sum_card.x + 20.0, sum_card.y + 28.0],
        16.5,
        TokenId::TextPrimary,
        TextAlign::Left,
    );

    let active_chips: Vec<&str> = CHIP_LABELS
        .iter()
        .enumerate()
        .filter(|(i, _)| state.chips[*i])
        .map(|(_, &s)| s)
        .collect();
    let chips_str = if active_chips.is_empty() {
        String::from("None")
    } else {
        active_chips.join(", ")
    };

    let rows: [(&str, String); 8] = [
        ("Display Name", state.display_name.clone()),
        ("Workspace Handle", format!("@{}", state.workspace_handle)),
        (
            "Window Silhouette",
            format!(
                "{} ({})",
                state.window_shape.label(),
                if state.frameless { "Frameless" } else { "Framed" }
            ),
        ),
        (
            "Window Geometry",
            format!(
                "{}x{} at ({}, {})",
                state.window_size[0], state.window_size[1], state.window_pos[0], state.window_pos[1]
            ),
        ),
        (
            "Shape & Fill",
            format!("{} / {}", SHAPE_OPTIONS[state.shape_idx].0, FILL_OPTIONS[state.fill_idx].0),
        ),
        (
            "Theme & Physics",
            format!(
                "{}  |  {:.0} N/m ({})",
                THEMES[state.theme_idx].0, state.stiffness, SPRING_PRESETS[state.spring_preset_idx].0
            ),
        ),
        ("Active Filter Chips", chips_str),
        (
            "Access & Channel",
            format!(
                "{}  •  {}",
                SEGMENT_LABELS[state.segment_idx], NOTIFY_OPTIONS[state.notify_idx]
            ),
        ),
    ];

    let cell_w = (sum_card.w - 56.0) * 0.5;
    for (idx, (k, v)) in rows.iter().enumerate() {
        let col = idx / 4;
        let row = idx % 4;
        let rx = sum_card.x + 20.0 + col as f32 * (cell_w + 16.0);
        let ry = sum_card.y + 44.0 + row as f32 * 38.0;
        if ry + 32.0 > sum_card.y + sum_card.h - 58.0 {
            continue;
        }
        let rr = Rect::new(rx, ry, cell_w, 30.0);
        ui.push_sdf(
            Layer::Screen,
            rr,
            ShapeKind::RoundedRect,
            8.0,
            TokenId::SurfaceSunken,
            TokenId::SurfaceSunken,
            FillKind::Solid,
            0.0,
            false,
        );
        ui.draw_text(
            Layer::Screen,
            k,
            [rr.x + 12.0, rr.cy() + 4.5],
            12.5,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
        let vfit = ui.fit_text(v, 12.5, rr.w * 0.56);
        ui.draw_text(
            Layer::Screen,
            &vfit,
            [rr.x + rr.w - 12.0, rr.cy() + 4.5],
            12.5,
            TokenId::TextPrimary,
            TextAlign::Right,
        );
    }

    let bar_y = sum_card.y + sum_card.h - 52.0;
    ui.button(
        Layer::Screen,
        Rect::new(sum_card.x + 20.0, bar_y, 168.0, 36.0),
        "Save & Notify",
        true,
        state.hovered == Some(HitAction::SaveSettings),
        HitAction::SaveSettings,
    );
    ui.button(
        Layer::Screen,
        Rect::new(sum_card.x + 200.0, bar_y, 152.0, 36.0),
        "Cycle Theme [T]",
        false,
        state.hovered == Some(HitAction::CycleTheme),
        HitAction::CycleTheme,
    );
    ui.button(
        Layer::Screen,
        Rect::new(sum_card.x + sum_card.w - 188.0, bar_y, 168.0, 36.0),
        "Reset All Defaults",
        false,
        state.hovered == Some(HitAction::ResetAll),
        HitAction::ResetAll,
    );
}

// ---------------------------------------------------------------------------
// Right Sliding Inspector Drawer (Layer::Drawer)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_right_drawer(
    ui: &mut UiBuilder<'_>,
    state: &AppState,
    width: f32,
    height: f32,
    top_y: f32,
    inset_x: f32,
    inset_y: f32,
    rounded: bool,
    island: bool,
) {
    let t = state.right_drawer_t.value.clamp(0.0, 1.0);
    if t <= 0.005 {
        return;
    }

    let drawer_w = 324.0f32.min(width * 0.85);
    let drawer_x = width - inset_x - drawer_w * t;
    let drawer_r = Rect::new(
        drawer_x,
        top_y,
        drawer_w,
        (height - top_y - inset_y).max(200.0),
    );

    if island {
        ui.add_region_round_rect(drawer_r, 16.0);
    } else {
        // Translucent backdrop scrim covering workspace behind the drawer
        let scrim_r = Rect::new(0.0, top_y, width, height - top_y);
        let mut scrim_col = ui.theme_ubo.get(TokenId::OverlayScrim).to_array();
        scrim_col[3] = (scrim_col[3].max(0.45)) * t;
        ui.push_sdf_color(
            Layer::Drawer,
            scrim_r,
            ShapeKind::RoundedRect,
            0.0,
            scrim_col,
            0.0,
            0.0,
        );
    }
    if state.right_drawer_open {
        ui.hit(
            Layer::Drawer,
            Rect::new(0.0, top_y, drawer_x.max(0.0), height - top_y),
            HitAction::DrawerBackdrop,
        );
    }

    let dr_rad = if rounded { 16.0 } else { 0.0 };
    if rounded {
        ui.bordered_rect(
            Layer::Drawer,
            drawer_r,
            dr_rad,
            TokenId::SurfaceElevated,
            TokenId::AccentPrimary,
            1.4,
            false,
        );
    } else {
        ui.push_sdf(
            Layer::Drawer,
            drawer_r,
            ShapeKind::RoundedRect,
            0.0,
            TokenId::SurfaceElevated,
            TokenId::SurfaceSecondary,
            FillKind::LinearGradient,
            24.0,
            false,
        );
        ui.push_sdf(
            Layer::Drawer,
            Rect::new(drawer_r.x, drawer_r.y, 1.5, drawer_r.h),
            ShapeKind::RoundedRect,
            0.0,
            TokenId::BorderStrong,
            TokenId::BorderStrong,
            FillKind::Solid,
            0.0,
            false,
        );
    }

    ui.draw_text(
        Layer::Drawer,
        "Live Inspector Drawer",
        [drawer_r.x + 20.0, drawer_r.y + 32.0],
        18.0,
        TokenId::TextPrimary,
        TextAlign::Left,
    );
    ui.draw_text(
        Layer::Drawer,
        "Real-time state, window & activity log",
        [drawer_r.x + 20.0, drawer_r.y + 52.0],
        12.0,
        TokenId::TextSecondary,
        TextAlign::Left,
    );

    let close_r = Rect::new(drawer_r.x + drawer_r.w - 46.0, drawer_r.y + 18.0, 30.0, 30.0);
    let close_hov = state.hovered == Some(HitAction::CloseRightDrawer);
    ui.bordered_rect(
        Layer::Drawer,
        close_r,
        8.0,
        if close_hov {
            TokenId::Danger
        } else {
            TokenId::SurfaceSunken
        },
        TokenId::BorderSubtle,
        1.0,
        false,
    );
    ui.draw_close_x(
        Layer::Drawer,
        close_r.cx(),
        close_r.cy(),
        10.0,
        if close_hov {
            TokenId::TextOnAccent
        } else {
            TokenId::TextPrimary
        },
    );
    ui.hit(Layer::Drawer, close_r, HitAction::CloseRightDrawer);

    let snap_r = Rect::new(drawer_r.x + 18.0, drawer_r.y + 68.0, drawer_r.w - 36.0, 174.0);
    ui.bordered_rect(
        Layer::Drawer,
        snap_r,
        12.0,
        TokenId::SurfaceSunken,
        TokenId::BorderSubtle,
        1.0,
        false,
    );
    let snap_items = [
        ("Screen", state.screen.label().to_string()),
        ("Shape", state.window_shape.label().to_string()),
        (
            "Bounds",
            format!("{}x{} ({},{})", state.window_size[0], state.window_size[1], state.window_pos[0], state.window_pos[1]),
        ),
        ("Theme", THEMES[state.theme_idx].0.to_string()),
        ("Profile", state.display_name.clone()),
        ("Stiffness", format!("{:.0} N/m", state.stiffness)),
    ];
    for (i, (k, v)) in snap_items.iter().enumerate() {
        let ry = snap_r.y + 24.0 + i as f32 * 26.0;
        ui.draw_text(
            Layer::Drawer,
            k,
            [snap_r.x + 14.0, ry],
            12.5,
            TokenId::TextMuted,
            TextAlign::Left,
        );
        let vf = ui.fit_text(v, 12.0, snap_r.w * 0.62);
        ui.draw_text(
            Layer::Drawer,
            &vf,
            [snap_r.x + snap_r.w - 14.0, ry],
            12.0,
            TokenId::TextPrimary,
            TextAlign::Right,
        );
    }

    let log_y = snap_r.y + snap_r.h + 24.0;
    ui.draw_text(
        Layer::Drawer,
        "ACTIVITY LOG (SCROLL WITH WHEEL)",
        [drawer_r.x + 20.0, log_y],
        11.0,
        TokenId::TextMuted,
        TextAlign::Left,
    );

    let list_bottom = drawer_r.y + drawer_r.h - 60.0;
    let mut cur_y = log_y + 14.0;
    for entry in state.activity_log.iter().skip(state.log_scroll) {
        if cur_y + 28.0 > list_bottom {
            break;
        }
        let rr = Rect::new(drawer_r.x + 18.0, cur_y, drawer_r.w - 36.0, 26.0);
        ui.push_sdf(
            Layer::Drawer,
            rr,
            ShapeKind::RoundedRect,
            7.0,
            TokenId::SurfaceSunken,
            TokenId::SurfaceSunken,
            FillKind::Solid,
            0.0,
            false,
        );
        let fit = ui.fit_text(entry, 12.0, rr.w - 18.0);
        ui.draw_text(
            Layer::Drawer,
            &fit,
            [rr.x + 10.0, rr.cy() + 4.0],
            12.0,
            TokenId::TextSecondary,
            TextAlign::Left,
        );
        cur_y += 32.0;
    }

    ui.button(
        Layer::Drawer,
        Rect::new(
            drawer_r.x + 18.0,
            drawer_r.y + drawer_r.h - 48.0,
            drawer_r.w - 36.0,
            34.0,
        ),
        "Clear Activity Log",
        false,
        state.hovered == Some(HitAction::ClearLog),
        HitAction::ClearLog,
    );
}

// ---------------------------------------------------------------------------
// Floating Dropdown Popover & Toast Banner (Layer::Overlay)
// ---------------------------------------------------------------------------

fn build_open_dropdown_popover(
    ui: &mut UiBuilder<'_>,
    state: &AppState,
    _width: f32,
    height: f32,
) {
    let Some(dd) = ui.open_dd_visual else {
        return;
    };
    let t = state.dropdown_t.value.clamp(0.0, 1.0);
    if t <= 0.02 {
        return;
    }

    let options = AppState::dropdown_options(dd.id);
    let selected = state.dropdown_selected(dd.id);
    let item_h = 34.0;
    let pad_y = 6.0;
    let full_h = options.len() as f32 * item_h + pad_y * 2.0;
    let anim_h = (full_h * (0.35 + 0.65 * t)).min(full_h);

    let below_y = dd.trigger.y + dd.trigger.h + 6.0;
    let pop_y = if below_y + full_h > height - 16.0 {
        (dd.trigger.y - full_h - 6.0).max(70.0)
    } else {
        below_y
    };
    let pop_r = Rect::new(dd.trigger.x, pop_y, dd.trigger.w, anim_h);

    // Ensure floating dropdown popover is ALWAYS part of the interactive OS window region
    // even if it extends across a gap in Floating Islands or Squircle mode!
    if state.frameless {
        ui.add_region_round_rect(pop_r, 12.0);
    }

    ui.push_sdf(
        Layer::Overlay,
        pop_r,
        ShapeKind::RoundedRect,
        12.0,
        TokenId::BorderStrong,
        TokenId::BorderStrong,
        FillKind::Solid,
        22.0,
        false,
    );
    ui.push_sdf(
        Layer::Overlay,
        pop_r.inset(1.2),
        ShapeKind::RoundedRect,
        10.8,
        TokenId::SurfaceElevated,
        TokenId::SurfaceElevated,
        FillKind::Solid,
        0.0,
        false,
    );

    let text_alpha = ((t - 0.15) / 0.65).clamp(0.0, 1.0);
    for (i, &opt) in options.iter().enumerate() {
        let ir = Rect::new(
            pop_r.x + 5.0,
            pop_r.y + pad_y + i as f32 * item_h,
            pop_r.w - 10.0,
            item_h - 2.0,
        );
        if ir.y + ir.h > pop_r.y + pop_r.h {
            break;
        }
        let is_sel = i == selected;
        let is_hov = state.hovered == Some(HitAction::SelectDropdownItem(dd.id, i));
        if is_hov || is_sel {
            ui.push_sdf(
                Layer::Overlay,
                ir,
                ShapeKind::RoundedRect,
                8.0,
                if is_hov {
                    TokenId::AccentPrimary
                } else {
                    TokenId::AccentSubtle
                },
                TokenId::AccentHover,
                FillKind::Solid,
                0.0,
                false,
            );
        }
        let fitted = ui.fit_text(opt, 13.5, ir.w - 34.0);
        ui.draw_text_alpha(
            Layer::Overlay,
            &fitted,
            [ir.x + 12.0, ir.cy() + 4.5],
            13.5,
            if is_hov {
                TokenId::TextOnAccent
            } else {
                TokenId::TextPrimary
            },
            text_alpha,
            TextAlign::Left,
        );
        if is_sel {
            ui.push_sdf(
                Layer::Overlay,
                Rect::new(ir.x + ir.w - 18.0, ir.cy() - 4.0, 8.0, 8.0),
                ShapeKind::Circle,
                0.0,
                if is_hov {
                    TokenId::TextOnAccent
                } else {
                    TokenId::AccentPrimary
                },
                TokenId::AccentPrimary,
                FillKind::Solid,
                0.0,
                false,
            );
        }
        ui.hit(Layer::Overlay, ir, HitAction::SelectDropdownItem(dd.id, i));
    }
}

fn build_toast(ui: &mut UiBuilder<'_>, state: &AppState, width: f32, height: f32) {
    let t = state.toast_t.value.clamp(0.0, 1.0);
    if t <= 0.02 || state.toast_text.is_empty() {
        return;
    }
    let tw = 440.0f32.min(width - 40.0);
    let th = 42.0;
    let ty = height - 20.0 - th * t;
    let tr = Rect::new((width - tw) * 0.5, ty, tw, th);
    if state.frameless {
        ui.add_region_round_rect(tr, th * 0.5);
    }
    ui.push_sdf(
        Layer::Overlay,
        tr,
        ShapeKind::Capsule,
        0.0,
        TokenId::AccentPrimary,
        TokenId::Success,
        FillKind::LinearGradient,
        18.0,
        false,
    );
    let msg = ui.fit_text(&state.toast_text, 13.0, tr.w - 32.0);
    ui.draw_text_alpha(
        Layer::Overlay,
        &msg,
        [tr.cx(), tr.cy() + 4.5],
        13.0,
        TokenId::TextOnAccent,
        t,
        TextAlign::Center,
    );
}

// ---------------------------------------------------------------------------
// Layered GPU Frame Submission & Region Sync
// ---------------------------------------------------------------------------

struct FrameScratch {
    all_sdf: Vec<GpuNodeInstance>,
    all_text: Vec<MsdfGlyphQuad>,
    sdf_ranges: [std::ops::Range<u32>; LAYER_COUNT],
    text_ranges: [std::ops::Range<u32>; LAYER_COUNT],
}

impl FrameScratch {
    fn new() -> Self {
        Self {
            all_sdf: Vec::with_capacity(512),
            all_text: Vec::with_capacity(4096),
            sdf_ranges: std::array::from_fn(|_| 0..0),
            text_ranges: std::array::from_fn(|_| 0..0),
        }
    }

    fn pack(&mut self, ui: &UiBuilder<'_>) {
        self.all_sdf.clear();
        self.all_text.clear();
        for i in 0..LAYER_COUNT {
            let s0 = self.all_sdf.len() as u32;
            self.all_sdf.extend_from_slice(&ui.sdf[i]);
            let s1 = self.all_sdf.len() as u32;
            self.sdf_ranges[i] = s0..s1;

            let t0 = self.all_text.len() as u32;
            self.all_text.extend_from_slice(&ui.text[i]);
            let t1 = self.all_text.len() as u32;
            self.text_ranges[i] = t0..t1;
        }
    }
}

fn sync_window_region(
    window: &Win32Window,
    cache: &mut WindowRegionCache,
    frameless: bool,
    pieces: &[OwnedRegionPiece],
) {
    if !frameless || window.is_maximized() {
        let _ = cache.reset_if_active(window.hwnd());
        return;
    }
    let entries: Vec<WindowShapeEntry<'_>> = pieces
        .iter()
        .map(|p| match p {
            OwnedRegionPiece::UnionRoundRect { rect, radius } => {
                WindowShapeEntry::union_round_rect(*rect, *radius)
            }
            OwnedRegionPiece::UnionPolygon(pts) => WindowShapeEntry::union_polygon(pts),
            OwnedRegionPiece::SubtractEllipse(rect) => WindowShapeEntry::subtract_ellipse(*rect),
        })
        .collect();
    let _ = cache.apply_if_changed(window.hwnd(), &entries);
}

#[allow(clippy::too_many_arguments)]
fn encode_layered_frame(
    renderer: &mut MorphRenderer,
    msdf_pipeline: &mut MsdfPipeline,
    atlas: &MsdfAtlas,
    last_atlas_gen: &mut u64,
    scratch: &FrameScratch,
    theme_ubo: &ThemeUbo,
    uniforms: &FrameUniforms,
    target_view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
    transparent_clear: bool,
) {
    if atlas.generation() != *last_atlas_gen {
        msdf_pipeline.upload_atlas(
            &renderer.context.device,
            &renderer.context.queue,
            atlas.width(),
            atlas.height(),
            atlas.rgba8_pixels(),
        );
        *last_atlas_gen = atlas.generation();
    }

    renderer.update_theme(theme_ubo);
    renderer.sdf_pipeline.upload_frame(
        &renderer.context.device,
        &renderer.context.queue,
        uniforms,
        &scratch.all_sdf,
    );
    let msdf_instances: &[MsdfGlyphInstance] = bytemuck::cast_slice(&scratch.all_text);
    if !msdf_instances.is_empty() {
        msdf_pipeline.upload_frame(
            &renderer.context.device,
            &renderer.context.queue,
            uniforms,
            msdf_instances,
        );
    }

    let clear_color = if transparent_clear {
        wgpu::Color::TRANSPARENT
    } else {
        let bg = theme_ubo.get(TokenId::SurfacePrimary).to_linear_srgb();
        wgpu::Color {
            r: bg.r as f64,
            g: bg.g as f64,
            b: bg.b as f64,
            a: 1.0,
        }
    };

    let mut encoder =
        renderer
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("morphcore_dynamic_ui_frame"),
            });

    for layer in 0..LAYER_COUNT {
        let sr = scratch.sdf_ranges[layer].clone();
        let tr = scratch.text_ranges[layer].clone();
        let clr = if layer == 0 { Some(clear_color) } else { None };
        if layer == 0 || sr.start < sr.end {
            renderer.sdf_pipeline.record_pass_range(
                &renderer.context.device,
                &mut encoder,
                target_view,
                clr,
                format,
                sr,
            );
        }
        if tr.start < tr.end {
            msdf_pipeline.record_pass_range(
                &renderer.context.device,
                &mut encoder,
                target_view,
                None,
                format,
                tr,
            );
        }
    }

    renderer.context.queue.submit(Some(encoder.finish()));
}

// ---------------------------------------------------------------------------
// Hit & Cursor Resolution + CLI Flags
// ---------------------------------------------------------------------------

fn resolve_hit(hits: &[HitTarget], px: f32, py: f32) -> Option<(usize, HitAction)> {
    let mut best: Option<(usize, HitAction)> = None;
    for h in hits {
        if h.rect.contains(px, py) {
            match best {
                None => best = Some((h.layer, h.action)),
                Some((best_layer, _)) if h.layer >= best_layer => {
                    best = Some((h.layer, h.action));
                }
                _ => {}
            }
        }
    }
    best
}

fn resolve_cursor(
    state: &AppState,
    chrome: &WindowChromeRegistry,
    px: f32,
    py: f32,
) -> WindowCursor {
    // Perimeter resize edges take top visual cursor priority when near window border
    if let Some(el) = chrome.hit_test(px, py)
        && matches!(el.role, WindowControlRole::Resize(_))
    {
        return el.role.cursor();
    }
    match state.hovered {
        Some(HitAction::WindowRole(role)) => role.cursor(),
        Some(HitAction::FocusTextField(_)) => WindowCursor::IBeam,
        Some(HitAction::StartSlider(_)) => WindowCursor::SizeWE,
        Some(_) => WindowCursor::Hand,
        None => WindowCursor::Arrow,
    }
}

struct CliArgs {
    framed: bool,
    smoke_frames: Option<u32>,
    capture_dir: Option<PathBuf>,
}

fn parse_cli() -> CliArgs {
    let mut out = CliArgs {
        framed: false,
        smoke_frames: None,
        capture_dir: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--framed" {
            out.framed = true;
        } else if arg == "--smoke-frames"
            && let Some(val) = args.next()
            && let Ok(n) = val.parse::<u32>()
        {
            out.smoke_frames = Some(n.max(1));
        } else if arg == "--capture-dir"
            && let Some(val) = args.next()
        {
            out.capture_dir = Some(PathBuf::from(val));
        }
    }
    out
}

/// Renders 5 scripted offscreen PNG snapshots demonstrating frameless shaped silhouettes,
/// detached floating islands (with real transparent alpha gaps!), squircle shell, dropdowns & drawers.
fn run_capture_mode(dir: &PathBuf) {
    std::fs::create_dir_all(dir).expect("create capture dir");
    let width = 1360u32;
    let height = 820u32;

    let mut renderer = MorphRenderer::new_headless(width, height).expect("headless GPU init");
    let format = OffscreenTarget::FORMAT;
    let font = load_system_font().ok();
    let mut shaper = TextShaper::new();
    let mut atlas = MsdfAtlas::new(1024, 1024, MsdfConfig::default());
    let mut msdf_pipeline = MsdfPipeline::new(
        &renderer.context.device,
        &renderer.context.queue,
        4096,
        format,
    );
    let mut last_atlas_gen = u64::MAX;
    let mut scratch = FrameScratch::new();
    let mut state = AppState::new(true);

    let mut render_snapshot = |state: &mut AppState, filename: &str| {
        for _ in 0..45 {
            state.step(1.0 / 60.0);
        }
        let island = state.frameless && state.window_shape == WindowShapeMode::FloatingIslands;
        let mut ui = UiBuilder::new(
            font.as_ref(),
            &mut shaper,
            &mut atlas,
            &state.theme_ubo,
            state.switches[2],
            state.roundness,
            island,
        );
        build_ui(&mut ui, state, width as f32, height as f32);
        scratch.pack(&ui);
        let tracks = ui.slider_tracks;
        drop(ui);
        state.slider_tracks = tracks;

        let uniforms = FrameUniforms {
            viewport: [width as f32, height as f32, 1.0, state.elapsed],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: state.theme_ubo.get(TokenId::FocusRing).to_array(),
            counts: [scratch.all_sdf.len() as u32, 64, 0, 0],
        };
        let off_view = renderer
            .context
            .offscreen
            .as_ref()
            .expect("offscreen")
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        encode_layered_frame(
            &mut renderer,
            &mut msdf_pipeline,
            &atlas,
            &mut last_atlas_gen,
            &scratch,
            &state.theme_ubo,
            &uniforms,
            &off_view,
            format,
            state.frameless,
        );
        let path = dir.join(filename);
        renderer.save_offscreen_png(&path).expect("save snapshot png");
        println!("Saved snapshot: {}", path.display());
    };

    // Snapshot 1: Detached Floating Islands (transparent gaps between top bar, sidebar, cards & dropdown!)
    state.window_shape = WindowShapeMode::FloatingIslands;
    state.toggle_dropdown(DropdownId::WindowShape);
    render_snapshot(&mut state, "01_floating_islands_dropdown.png");

    // Snapshot 2: Organic Squircle Shell + Inputs Studio + Collapsed Left Sidebar
    state.open_dropdown = None;
    state.window_shape = WindowShapeMode::SquircleShell;
    state.toggle_left_sidebar();
    state.set_screen(Screen::Inputs);
    state.focused_text = Some(TextFieldId::DisplayName);
    render_snapshot(&mut state, "02_squircle_shell_inputs.png");

    // Snapshot 3: Floating Rounded (Light OKLCH) + Menus & Morph + Open Fill Dropdown
    state.toggle_left_sidebar();
    state.window_shape = WindowShapeMode::FloatingRounded;
    state.set_screen(Screen::Menus);
    state.set_theme(1);
    state.shape_idx = 4;
    state.fill_idx = 2;
    state.toggle_dropdown(DropdownId::FillStyle);
    render_snapshot(&mut state, "03_frameless_menus_light.png");

    // Snapshot 4: Floating Islands + Settings + Detached Right Sliding Inspector Drawer + Toast
    state.open_dropdown = None;
    state.set_theme(0);
    state.window_shape = WindowShapeMode::FloatingIslands;
    state.set_screen(Screen::Settings);
    state.set_right_drawer(true);
    state.show_toast("Floating Islands: gaps & outside areas click right through!");
    render_snapshot(&mut state, "04_islands_settings_drawer.png");
}

// ---------------------------------------------------------------------------
// Main Live Win32 Event Loop
// ---------------------------------------------------------------------------

fn main() {
    let cli = parse_cli();
    if let Some(ref dir) = cli.capture_dir {
        run_capture_mode(dir);
        return;
    }

    let _ = enable_per_monitor_dpi_awareness();
    let mut width = 1360u32;
    let mut height = 820u32;
    let start_frameless = !cli.framed;

    let mut window = Win32Window::create(WindowConfig {
        title: String::from("MorphCore Frameless Shaped Interface Demo"),
        width,
        height,
        x: Some(80),
        y: Some(50),
        borderless: start_frameless,
        transparency: TransparencyMode::DwmTransparent,
        accept_file_drop: false,
        click_through: false,
        skip_taskbar: false,
        visible: true,
    })
    .expect("failed to create Win32 window");
    window.set_min_size(960, 620);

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
        "MorphCore Shaped Interface Demo running on {} ({:?}, {:?}, frameless={})",
        renderer.context.adapter_info.name,
        renderer.context.adapter_info.device_type,
        renderer.context.adapter_info.backend,
        start_frameless
    );

    let font = load_system_font().ok();
    let mut shaper = TextShaper::new();
    let mut atlas = MsdfAtlas::new(1024, 1024, MsdfConfig::default());
    let mut msdf_pipeline = MsdfPipeline::new(
        &renderer.context.device,
        &renderer.context.queue,
        4096,
        surface_format,
    );
    let mut last_atlas_gen = u64::MAX;

    let mut state = AppState::new(start_frameless);
    let wr = window.window_rect();
    state.window_pos = [wr[0], wr[1]];
    state.window_size = [width, height];

    let mut scratch = FrameScratch::new();
    let mut last_hits: Vec<HitTarget> = Vec::with_capacity(128);
    let mut last_chrome = WindowChromeRegistry::with_capacity(24);
    let mut region_cache = WindowRegionCache::new();
    let mut events = Vec::with_capacity(64);

    let mut last_frame = Instant::now();
    let mut fps_timer = Instant::now();
    let mut fps_frames = 0u32;
    let mut total_frames = 0u32;

    while window.poll_events(&mut events) {
        if let Some(limit) = cli.smoke_frames
            && total_frames >= limit
        {
            break;
        }

        let now = Instant::now();
        let dt = (now - last_frame).as_secs_f32().clamp(1.0 / 500.0, 0.05);
        last_frame = now;

        let mut quit = false;
        for ev in events.drain(..) {
            match ev {
                PlatformEvent::Resized { width: nw, height: nh } if nw > 0 && nh > 0 => {
                    width = nw;
                    height = nh;
                    state.window_size = [width, height];
                    gpu_surface.resize(&renderer.context.device, width, height);
                    region_cache.invalidate();
                }
                PlatformEvent::Moved { x, y } => {
                    state.window_pos = [x, y];
                }
                PlatformEvent::PointerMoved { x, y } => {
                    state.pointer_pos = [x, y];
                    if let Some(sid) = state.dragging_slider {
                        state.update_slider_from_x(sid, x);
                    } else {
                        state.hovered = resolve_hit(&last_hits, x, y).map(|(_, a)| a);
                        let cursor = resolve_cursor(&state, &last_chrome, x, y);
                        window.set_cursor(cursor);
                    }
                }
                PlatformEvent::PointerDown { x, y, button: 0 } => {
                    state.pointer_pos = [x, y];

                    // 1. Check frameless perimeter resize edges first (if no dropdown covers it)
                    if state.open_dropdown.is_none()
                        && let Some(el) = last_chrome.hit_test(x, y)
                        && matches!(el.role, WindowControlRole::Resize(_))
                    {
                        let _ = window.execute_control_role(el.role);
                        continue;
                    }

                    let hit = resolve_hit(&last_hits, x, y);
                    if let Some(open_dd) = state.open_dropdown {
                        match hit {
                            Some((layer, action)) if layer == Layer::Overlay as usize => {
                                state.handle_action(action);
                            }
                            Some((_, HitAction::ToggleDropdown(other_dd)))
                                if other_dd != open_dd =>
                            {
                                state.toggle_dropdown(other_dd);
                            }
                            _ => {
                                state.open_dropdown = None;
                                state
                                    .dropdown_t
                                    .retarget_with_params(0.0, state.spring_params());
                            }
                        }
                    } else if let Some((_, action)) = hit {
                        if !matches!(action, HitAction::FocusTextField(_)) {
                            state.focused_text = None;
                        }
                        state.handle_action(action);
                    } else {
                        state.focused_text = None;
                    }
                }
                PlatformEvent::PointerUp { button: 0, .. } => {
                    if let Some(sid) = state.dragging_slider.take() {
                        match sid {
                            SliderId::Stiffness => {
                                state.push_log(format!("Stiffness -> {:.0} N/m", state.stiffness));
                            }
                            SliderId::Roundness => {
                                state.push_log(format!("Roundness -> {:.0} px", state.roundness));
                            }
                            SliderId::HeroRotation => {
                                state.push_log(format!(
                                    "Hero rotation -> {:.0} deg",
                                    state.hero_rotation
                                ));
                            }
                            SliderId::HeroScale => {
                                state.push_log(format!(
                                    "Hero scale -> {:.0}%",
                                    state.hero_scale * 100.0
                                ));
                            }
                        }
                    }
                }
                PlatformEvent::MouseWheel { delta, .. } => {
                    if state.right_drawer_open && !state.activity_log.is_empty() {
                        if delta < 0.0 {
                            state.log_scroll = (state.log_scroll + 1)
                                .min(state.activity_log.len().saturating_sub(1));
                        } else if delta > 0.0 {
                            state.log_scroll = state.log_scroll.saturating_sub(1);
                        }
                    }
                }
                PlatformEvent::CharInput(ch) => {
                    if let Some(tf) = state.focused_text {
                        let s = state.text_field_mut(tf);
                        if s.chars().count() < 48 {
                            s.push(ch);
                        }
                    }
                }
                PlatformEvent::KeyDown { vk, .. } => {
                    if let Some(tf) = state.focused_text {
                        match vk {
                            0x08 => {
                                state.text_field_mut(tf).pop();
                            }
                            0x0D => {
                                if tf == TextFieldId::Search && !state.search_text.is_empty() {
                                    let cmd = state.search_text.clone();
                                    state.push_log(format!("Command: {cmd}"));
                                    state.show_toast(format!("Executed: {cmd}"));
                                }
                                state.focused_text = None;
                            }
                            0x1B => {
                                state.focused_text = None;
                            }
                            _ => {}
                        }
                    } else if vk == 0x1B {
                        if state.open_dropdown.is_some() {
                            state.open_dropdown = None;
                            state
                                .dropdown_t
                                .retarget_with_params(0.0, state.spring_params());
                        } else if state.right_drawer_open {
                            state.set_right_drawer(false);
                        } else {
                            quit = true;
                        }
                    } else if state.checkboxes[2] {
                        match vk {
                            0x31 => state.set_screen(Screen::Overview),
                            0x32 => state.set_screen(Screen::Inputs),
                            0x33 => state.set_screen(Screen::Menus),
                            0x34 => state.set_screen(Screen::Settings),
                            b if b == b'B' as u16 => state.toggle_left_sidebar(),
                            b if b == b'I' as u16 => {
                                state.set_right_drawer(!state.right_drawer_open)
                            }
                            b if b == b'T' as u16 => {
                                state.set_theme((state.theme_idx + 1) % THEMES.len())
                            }
                            b if b == b'F' as u16 => {
                                state.pending_window_role =
                                    Some(WindowControlRole::ToggleFrameless);
                            }
                            b if b == b'W' as u16 => {
                                let next =
                                    WindowShapeMode::from_index(state.window_shape as usize + 1);
                                state.set_window_shape(next);
                            }
                            _ => {}
                        }
                    }
                }
                PlatformEvent::CloseRequested | PlatformEvent::Destroyed => {
                    quit = true;
                }
                _ => {}
            }
        }

        // Execute any deferred OS window control action (move, resize, frameless, pin, close, etc.)
        if let Some(role) = state.pending_window_role.take() {
            let _ = window.execute_control_role(role);
            state.frameless = window.is_borderless();
            state.always_on_top = window.is_always_on_top();
            if matches!(role, WindowControlRole::ToggleFrameless) {
                region_cache.invalidate();
                let (nw, nh) = window.client_size();
                if nw > 0 && nh > 0 {
                    width = nw;
                    height = nh;
                    state.window_size = [width, height];
                    gpu_surface.resize(&renderer.context.device, width, height);
                }
                state.push_log(if state.frameless {
                    "OS window frame removed (frameless)"
                } else {
                    "OS window frame restored"
                });
            } else if matches!(role, WindowControlRole::ToggleAlwaysOnTop) {
                state.push_log(if state.always_on_top {
                    "Window pinned always-on-top"
                } else {
                    "Window unpinned"
                });
            } else if matches!(role, WindowControlRole::Close) {
                quit = true;
            }
        }

        if quit {
            break;
        }

        state.step(dt);

        // Build immediate-mode layered UI + collect shaped window silhouette & chrome elements
        let island = state.frameless && state.window_shape == WindowShapeMode::FloatingIslands;
        let mut ui = UiBuilder::new(
            font.as_ref(),
            &mut shaper,
            &mut atlas,
            &state.theme_ubo,
            state.switches[2],
            state.roundness,
            island,
        );
        build_ui(&mut ui, &state, width as f32, height as f32);
        scratch.pack(&ui);
        last_hits.clear();
        last_hits.extend_from_slice(&ui.hits);
        last_chrome = ui.chrome.clone();
        let tracks = ui.slider_tracks;
        let region_pieces = std::mem::take(&mut ui.region_pieces);
        drop(ui);
        state.slider_tracks = tracks;

        // Sync flexible non-rectangular click-through window region with Windows OS!
        sync_window_region(&window, &mut region_cache, state.frameless, &region_pieces);

        let frame = match gpu_surface.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gpu_surface.reconfigure(&renderer.context.device);
                continue;
            }
            _ => continue,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let uniforms = FrameUniforms {
            viewport: [
                width as f32,
                height as f32,
                window.scale_factor(),
                state.elapsed,
            ],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: state.theme_ubo.get(TokenId::FocusRing).to_array(),
            counts: [scratch.all_sdf.len() as u32, 64, 0, 0],
        };

        encode_layered_frame(
            &mut renderer,
            &mut msdf_pipeline,
            &atlas,
            &mut last_atlas_gen,
            &scratch,
            &state.theme_ubo,
            &uniforms,
            &view,
            surface_format,
            state.frameless,
        );
        renderer.context.queue.present(frame);

        total_frames += 1;
        fps_frames += 1;
        if fps_timer.elapsed() >= Duration::from_millis(500) {
            let fps = fps_frames as f64 / fps_timer.elapsed().as_secs_f64();
            window.set_title(&format!(
                "MorphCore Shaped UI — {} | {} | {:.0} FPS | {}x{}",
                state.screen.label(),
                state.window_shape.label(),
                fps,
                width,
                height
            ));
            fps_frames = 0;
            fps_timer = Instant::now();
        }
    }

    if let Some(limit) = cli.smoke_frames {
        println!(
            "Shaped Dynamic UI smoke test completed cleanly ({total_frames}/{limit} live Win32 frames rendered)."
        );
    }

    drop(msdf_pipeline);
    drop(gpu_surface);
    drop(renderer);
    drop(window);
}
