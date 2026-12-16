//! MorphCore Rich Media, Audio Time-Stretching, Typography & Notations Showcase Demo
//!
//! Built on the frameless shaped multi-screen foundation of `dynamic_ui_demo`, adding live
//! interactive showcases for all new MorphCore capabilities:
//! - Frameless non-rectangular OS window (`Floating Rounded`, `Floating Islands`, `Squircle Shell`,
//!   `Portal Cutout`) with true OS click-through (`SetWindowRgn`) & composable drag/resize chrome
//! - Sliding Left Sidebar (`[B]`) + Live Viewport Background Projection (`None` / `Image` / `NV12 Video`)
//! - **Screen 1 — Fonts & Paragraphs (`[1]`):** System font switcher (`FontRegistry`), wrapped
//!   multiline `Paragraph` (`layout_paragraph`) with alignment & size controls, and interactive
//!   `TextField` (`TextFieldState`) with typing, cursor navigation & password masking.
//! - **Screen 2 — Media Projection & Universal Morph (`[2]`):** RGBA Image texture & live NV12
//!   Video projected onto morphing shapes (`Circle`/`Squircle`/`Star`/`Polygon`/`Capsule`), `Cover`/
//!   `Contain`/`Fill` aspect-fit switcher, and full-window background image/video projection.
//! - **Screen 3 — Audio & Synced Time-Stretch (`[3]`):** Standalone Audio Player (Play/Pause/Stop/
//!   Loop/Seek/Volume/Rate + live progress telemetry) and Animation-Synced SFX Lab where changing
//!   animation duration live stretches/compresses the playing sound with optional pitch preservation.
//! - **Screen 4 — Math & Dynamic Graphs (`[4]`):** Structured LaTeX Math Equations (fraction/radical/
//!   matrix bars + MSDF glyphs) and interactive morphable `Bar` / `Line` / `Scatter` / `Network` Graphs.
//! - **Screen 5 — Editable Table & Live Theme Studio (`[5]`):** Dynamic sortable/inline-editable Table
//!   (`+ Add Row`, `- Remove`, click cell to edit with keyboard) and live OKLCH Theme Editor
//!   (Hue/Chroma/Lightness sliders + APCA Auto-Contrast + independent Scoped Theme preview card).
//!
//! Controls:
//! - Drag top header bar: Reposition window natively
//! - Drag perimeter edges / bottom-right corner grip: Resize window natively
//! - `[1]`..`[5]`: Switch screens  |  `[B]`: Toggle sidebar  |  `[F]`: Toggle OS frame
//! - `[W]`: Cycle window shape  |  `[T]`: Cycle theme  |  `[Esc]`: Cancel edit / Quit
//!
//! CLI flags:
//! - `--framed`: Start with a native OS window frame
//! - `--smoke-frames N`: Render N frames on the live Win32 swapchain and exit cleanly
//! - `--capture-dir DIR`: Render headless PNG snapshots of all 5 screens and exit

use std::f32::consts::TAU;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use morphcore_core::color::{Oklab, Oklch};
use morphcore_core::gpu_types::{
    CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind, node_flags,
};
use morphcore_core::spring::{SpringParams, SpringState};
use morphcore_geom::sample_sdf_world_contour;
use morphcore_gpu::msdf::{MsdfGlyphInstance, MsdfPipeline};
use morphcore_gpu::video_nv12::VideoNv12Pipeline;
use morphcore_gpu::{GpuContext, MorphRenderer, OffscreenTarget};
use morphcore_media::audio::{AudioEngine, SfxId, SfxPlayOptions, VoiceHandle};
use morphcore_media::image::{DecodedImage, ImageFit};
use morphcore_media::text::{
    FontFace, FontRegistry, MsdfAtlas, MsdfConfig, MsdfGlyphQuad, ParagraphOptions,
    ShapingOptions, TextAlign, TextFieldState, TextShaper, layout_paragraph,
    prepare_paragraph_quads_into,
};
use morphcore_media::video::{Nv12Frame, Synthetic4kNv12Stream};
use morphcore_platform::{
    PlatformEvent, ResizeEdge, TransparencyMode, Win32Window, WindowChromeRegistry, WindowConfig,
    WindowControlElement, WindowControlRole, WindowCursor, WindowRegionCache, WindowShapeEntry,
    enable_per_monitor_dpi_awareness, reset_window_region,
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
// Geometry & Enums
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
    fn to_bounds(self) -> [f32; 4] {
        [self.x, self.y, self.x + self.w, self.y + self.h]
    }
    fn to_xywh(self) -> [f32; 4] {
        [self.x, self.y, self.w, self.h]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Screen {
    Typography = 0,
    MediaMorph = 1,
    AudioLab = 2,
    MathGraphs = 3,
    TableTheme = 4,
}

impl Screen {
    const ALL: [Self; 5] = [
        Self::Typography,
        Self::MediaMorph,
        Self::AudioLab,
        Self::MathGraphs,
        Self::TableTheme,
    ];
    const fn label(self) -> &'static str {
        match self {
            Self::Typography => "1. Fonts & Text",
            Self::MediaMorph => "2. Media & Morph",
            Self::AudioLab => "3. Audio & Sync",
            Self::MathGraphs => "4. Math & Graphs",
            Self::TableTheme => "5. Table & Theme",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowShapeMode {
    FloatingRounded = 0,
    FloatingIslands = 1,
    SquircleShell = 2,
    PortalCutout = 3,
}

impl WindowShapeMode {
    const COUNT: usize = 4;
    const fn from_idx(i: usize) -> Self {
        match i % Self::COUNT {
            0 => Self::FloatingRounded,
            1 => Self::FloatingIslands,
            2 => Self::SquircleShell,
            _ => Self::PortalCutout,
        }
    }
    const fn label(self) -> &'static str {
        match self {
            Self::FloatingRounded => "Rounded",
            Self::FloatingIslands => "Islands",
            Self::SquircleShell => "Squircle",
            Self::PortalCutout => "Portal Cut",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BgProjection {
    None = 0,
    Image = 1,
    Video = 2,
}

impl BgProjection {
    const fn label(self) -> &'static str {
        match self {
            Self::None => "BG: Solid",
            Self::Image => "BG: Image",
            Self::Video => "BG: Video",
        }
    }
    const fn next(self) -> Self {
        match self {
            Self::None => Self::Image,
            Self::Image => Self::Video,
            Self::Video => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GraphKind {
    Bar = 0,
    Line = 1,
    Scatter = 2,
    Network = 3,
}

impl GraphKind {
    const ALL: [Self; 4] = [Self::Bar, Self::Line, Self::Scatter, Self::Network];
    const fn label(self) -> &'static str {
        match self {
            Self::Bar => "Bar",
            Self::Line => "Line",
            Self::Scatter => "Scatter",
            Self::Network => "Network",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SliderId {
    FontSize,
    AnimDuration,
    AudioVolume,
    AudioRate,
    ThemeHue,
    ThemeChroma,
    ThemeLightness,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HitAction {
    ToggleSidebar,
    SelectScreen(Screen),
    CycleBgProjection,
    CycleWindowShape,
    CycleTheme,
    WindowRole(WindowControlRole),
    // Screen 1
    SelectFont(usize),
    SetAlign(usize),
    FocusTextField,
    TogglePassword,
    // Screen 2
    SelectMorphShape(usize),
    SetImageFit(usize),
    TriggerMediaMorph,
    // Screen 3
    AudioPlayPause,
    AudioStop,
    AudioToggleLoop,
    TriggerSyncedMorph,
    TogglePreservePitch,
    PlayPreset(usize),
    // Screen 4
    SelectEquation(usize),
    SelectGraphKind(GraphKind),
    RandomizeGraph,
    ClickGraphItem(usize),
    // Screen 5
    TableAddRow,
    TableRemoveRow,
    TableSort(usize),
    TableEditCell(usize, usize),
    TableScroll(i32),
    ThemeAutoContrast,
    ThemeReset,
    ScopedThemeCycle,
    // Sliders
    StartSlider(SliderId),
}

#[derive(Clone, Copy)]
struct HitTarget {
    rect: Rect,
    action: HitAction,
    _layer: u8,
}

// ---------------------------------------------------------------------------
// Procedural High-Res RGBA Image Generator (no external file dependency)
// ---------------------------------------------------------------------------

fn generate_aurora_image(width: u32, height: u32) -> DecodedImage {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for y in 0..height {
        let v = y as f32 / height as f32;
        for x in 0..width {
            let u = x as f32 / width as f32;
            let wave1 = (u * 5.0 + v * 3.0).sin() * 0.5 + 0.5;
            let wave2 = (u * 8.0 - v * 6.0).cos() * 0.5 + 0.5;
            let glow = (-((u - 0.52).powi(2) + (v - 0.42).powi(2)) * 6.5).exp();
            let r = (24.0 + 170.0 * wave1 * (1.0 - v * 0.4) + 95.0 * glow).clamp(0.0, 255.0) as u8;
            let g = (38.0 + 150.0 * wave2 * v + 110.0 * glow).clamp(0.0, 255.0) as u8;
            let b = (92.0 + 155.0 * (1.0 - wave1 * 0.5) + 40.0 * glow).clamp(0.0, 255.0) as u8;
            let idx = ((y * width + x) * 4) as usize;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = 255;
        }
    }
    DecodedImage::from_rgba8(width, height, rgba).expect("valid procedural RGBA8")
}

// ---------------------------------------------------------------------------
// Table Row
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct TableRow {
    name: String,
    fps: f32,
    memory_mb: f32,
    status: String,
}

// ---------------------------------------------------------------------------
// App State
// ---------------------------------------------------------------------------

const PRESET_NAMES: [&str; 8] = [
    "click", "hover", "whoosh", "pop", "chime", "error", "toggle", "morph",
];

struct DemoState {
    frameless: bool,
    always_on_top: bool,
    window_shape: WindowShapeMode,
    bg_projection: BgProjection,
    screen: Screen,
    sidebar_open: bool,
    sidebar_x: SpringState,

    // Themes
    theme_idx: usize,
    custom_palette: ThemePalette,
    theme_transition: ThemeTransition,
    theme_ubo: ThemeUbo,
    theme_hue: f32,
    theme_chroma: f32,
    theme_lightness: f32,
    scoped_theme_idx: usize,

    // Screen 1: Fonts, Paragraph, TextField
    font_names: Vec<String>,
    font_idx: usize,
    para_font_size: f32,
    para_align_idx: usize,
    textfield: TextFieldState,
    textfield_focused: bool,

    // Screen 2: Media Projection & Morph
    morph_shape_idx: usize,
    image_fit_idx: usize,
    media_morph_t: SpringState,
    media_scale: SpringState,
    media_prev_shape: ShapeKind,
    media_target_shape: ShapeKind,

    // Screen 3: Audio & Synced Time-Stretch
    audio: AudioEngine,
    preset_ids: [Option<SfxId>; 8],
    player_voice: Option<VoiceHandle>,
    player_playing: bool,
    player_loop: bool,
    player_volume: f32,
    player_rate: f32,
    synced_duration_ms: f32,
    synced_preserve_pitch: bool,
    synced_voice: Option<VoiceHandle>,
    synced_orb_scale: SpringState,
    synced_orb_rot: SpringState,
    synced_elapsed: f32,

    // Screen 4: Math & Graphs
    eq_idx: usize,
    graph_kind: GraphKind,
    graph_values: [f32; 6],
    graph_springs: [SpringState; 6],
    graph_selected: Option<usize>,
    rng_state: u64,

    // Screen 5: Editable Table
    table_rows: Vec<TableRow>,
    table_scroll: usize,
    table_sort_col: Option<usize>,
    table_sort_desc: bool,
    table_editing: Option<(usize, usize)>,
    table_edit_buf: String,

    // Interaction
    pointer: [f32; 2],
    hovered: Option<HitAction>,
    dragging_slider: Option<SliderId>,
    slider_rects: [(SliderId, Rect); 7],
    content_scroll: f32,
    content_max_scroll: f32,
    was_compact: bool,
    toast: Option<(String, f32)>,
    elapsed: f32,
}

impl DemoState {
    fn new(frameless: bool, font_registry: &mut FontRegistry) -> Self {
        let mut available = font_registry.list_families();
        let preferred = ["Segoe UI", "Consolas", "Georgia", "Arial", "Calibri", "Verdana"];
        let mut font_names: Vec<String> = Vec::new();
        for p in preferred {
            if available.iter().any(|f| f.eq_ignore_ascii_case(p)) {
                font_names.push(p.to_string());
            }
        }
        if font_names.is_empty() {
            available.truncate(6);
            font_names = available;
        }
        if font_names.is_empty() {
            font_names.push(String::from("Segoe UI"));
        }

        let audio = AudioEngine::new().expect("audio engine init");
        let mut preset_ids = [None; 8];
        for (i, name) in PRESET_NAMES.iter().enumerate() {
            preset_ids[i] = audio.register_preset(name).map(|(id, _)| id);
        }

        let snappy = SpringParams::new(320.0, 26.0, 1.0);
        let init_vals = [42.0, 78.0, 56.0, 91.0, 64.0, 85.0];
        let mut graph_springs = [SpringState::new(50.0, 50.0, 0.0, snappy); 6];
        for (i, &v) in init_vals.iter().enumerate() {
            graph_springs[i] = SpringState::new(v, v, 0.0, snappy);
        }

        let mut tf = TextFieldState::new("MorphCore GPU TextField!");
        tf.cursor = tf.text.len();

        let pal = DARK_OKLCH;
        let media_sp = SpringParams::from_duration_ms(320.0, 0.9, 1.0);
        let sync_sp = SpringParams::from_duration_ms(650.0, 0.85, 1.0);
        Self {
            frameless,
            always_on_top: false,
            window_shape: WindowShapeMode::FloatingRounded,
            bg_projection: BgProjection::None,
            screen: Screen::Typography,
            sidebar_open: true,
            sidebar_x: SpringState::new(1.0, 1.0, 0.0, snappy),
            theme_idx: 0,
            custom_palette: pal,
            theme_transition: ThemeTransition::idle(&pal),
            theme_ubo: pal.to_ubo(),
            theme_hue: 255.0,
            theme_chroma: 0.185,
            theme_lightness: 0.52,
            scoped_theme_idx: 0,
            font_names,
            font_idx: 0,
            para_font_size: 16.0,
            para_align_idx: 0,
            textfield: tf,
            textfield_focused: false,
            morph_shape_idx: 1,
            image_fit_idx: 0,
            media_morph_t: SpringState::new(1.0, 1.0, 0.0, media_sp),
            media_scale: SpringState::new(1.0, 1.0, 0.0, snappy),
            media_prev_shape: ShapeKind::Circle,
            media_target_shape: ShapeKind::Squircle,
            audio,
            preset_ids,
            player_voice: None,
            player_playing: false,
            player_loop: true,
            player_volume: 0.75,
            player_rate: 1.0,
            synced_duration_ms: 650.0,
            synced_preserve_pitch: true,
            synced_voice: None,
            synced_orb_scale: SpringState::new(1.0, 1.0, 0.0, sync_sp),
            synced_orb_rot: SpringState::new(0.0, 0.0, 0.0, sync_sp),
            synced_elapsed: 0.0,
            eq_idx: 0,
            graph_kind: GraphKind::Bar,
            graph_values: init_vals,
            graph_springs,
            graph_selected: Some(3),
            rng_state: 0x9E37_79B9_7F4A_7C15,
            table_rows: vec![
                TableRow { name: "SDF Pass".into(), fps: 144.0, memory_mb: 12.4, status: "Active".into() },
                TableRow { name: "NV12 Video".into(), fps: 120.0, memory_mb: 24.0, status: "Active".into() },
                TableRow { name: "MSDF Atlas".into(), fps: 144.0, memory_mb: 4.0, status: "Cached".into() },
                TableRow { name: "Audio OLA".into(), fps: 480.0, memory_mb: 1.2, status: "Synced".into() },
            ],
            table_scroll: 0,
            table_sort_col: None,
            table_sort_desc: false,
            table_editing: None,
            table_edit_buf: String::new(),
            pointer: [0.0; 2],
            hovered: None,
            dragging_slider: None,
            slider_rects: [
                (SliderId::FontSize, Rect::default()),
                (SliderId::AnimDuration, Rect::default()),
                (SliderId::AudioVolume, Rect::default()),
                (SliderId::AudioRate, Rect::default()),
                (SliderId::ThemeHue, Rect::default()),
                (SliderId::ThemeChroma, Rect::default()),
                (SliderId::ThemeLightness, Rect::default()),
            ],
            content_scroll: 0.0,
            content_max_scroll: 0.0,
            was_compact: false,
            toast: None,
            elapsed: 0.0,
        }
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), 2.6));
    }

    fn play_ui_sfx(&self, idx: usize) {
        if let Some(id) = self.preset_ids[idx % 8] {
            let _ = self.audio.play_media_clip(
                id,
                false,
                true,
                SfxPlayOptions {
                    gain: 0.45,
                    ..Default::default()
                },
            );
        }
    }

    fn apply_custom_accent(&mut self) {
        let accent = Oklch::new(self.theme_lightness, self.theme_chroma, self.theme_hue, 1.0);
        let hover = Oklch::new(
            (self.theme_lightness + 0.08).clamp(0.15, 0.95),
            self.theme_chroma,
            self.theme_hue,
            1.0,
        );
        self.custom_palette.set_oklch(TokenId::AccentPrimary, accent);
        self.custom_palette.set_oklch(TokenId::AccentHover, hover);
        self.custom_palette.set_oklch(TokenId::FocusRing, hover);
        self.theme_transition
            .set_target(&self.custom_palette, 0.08);
    }

    fn cycle_theme(&mut self) {
        self.theme_idx = (self.theme_idx + 1) % 3;
        self.custom_palette = match self.theme_idx {
            1 => LIGHT_OKLCH,
            2 => HIGH_CONTRAST,
            _ => DARK_OKLCH,
        };
        self.theme_transition
            .set_target(&self.custom_palette, 0.22);
        let label = match self.theme_idx {
            1 => "Light OKLCH",
            2 => "High Contrast",
            _ => "Dark OKLCH",
        };
        self.show_toast(format!("Theme -> {label}"));
    }

    fn next_rand(&mut self) -> f32 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.rng_state >> 33) as f32) / (u32::MAX as f32)
    }

    fn trigger_synced_morph(&mut self) {
        let params = SpringParams::from_duration_ms(self.synced_duration_ms, 0.85, 1.0);
        let next_scale = if self.synced_orb_scale.target > 1.05 {
            0.78
        } else {
            1.35
        };
        self.synced_orb_scale.retarget_with_params(next_scale, params);
        self.synced_orb_rot
            .retarget_with_params(self.synced_orb_rot.target + TAU * 0.5, params);
        self.synced_elapsed = 0.0;

        if let Some(prev) = self.synced_voice.take() {
            let _ = self.audio.stop_voice(prev);
        }
        if let Some(id) = self.preset_ids[7] {
            // `morph` preset stretched to exact animation duration
            self.synced_voice = self.audio.play_sfx_synced(
                id,
                self.synced_duration_ms / 1000.0,
                self.synced_preserve_pitch,
                SfxPlayOptions {
                    gain: 0.7,
                    ..Default::default()
                },
            );
        }
        self.show_toast(format!(
            "Synced morph: {:.0} ms (preserve_pitch={})",
            self.synced_duration_ms, self.synced_preserve_pitch
        ));
    }

    fn update_slider(&mut self, sid: SliderId, px: f32) {
        let Some((_, r)) = self.slider_rects.iter().find(|(id, _)| *id == sid) else {
            return;
        };
        if r.w <= 1.0 {
            return;
        }
        let t = ((px - r.x) / r.w).clamp(0.0, 1.0);
        match sid {
            SliderId::FontSize => {
                self.para_font_size = 12.0 + t * 14.0;
            }
            SliderId::AnimDuration => {
                self.synced_duration_ms = 180.0 + t * 1620.0;
                // Dynamically stretch/compress live synced audio & springs!
                let rem_ms = (self.synced_duration_ms - self.synced_elapsed * 1000.0).max(40.0);
                let p = SpringParams::from_duration_ms(rem_ms, 0.85, 1.0);
                self.synced_orb_scale.params = p;
                self.synced_orb_rot.params = p;
                if let Some(vh) = self.synced_voice {
                    let _ = self.audio.update_voice_duration(vh, rem_ms / 1000.0);
                }
            }
            SliderId::AudioVolume => {
                self.player_volume = t;
                if let Some(vh) = self.player_voice {
                    let _ = self
                        .audio
                        .set_voice_params(vh, Some(self.player_volume), None, None, None);
                }
            }
            SliderId::AudioRate => {
                self.player_rate = 0.4 + t * 1.6;
                if let Some(vh) = self.player_voice {
                    let _ = self
                        .audio
                        .set_voice_params(vh, None, None, Some(self.player_rate), None);
                }
            }
            SliderId::ThemeHue => {
                self.theme_hue = t * 360.0;
                self.apply_custom_accent();
            }
            SliderId::ThemeChroma => {
                self.theme_chroma = t * 0.28;
                self.apply_custom_accent();
            }
            SliderId::ThemeLightness => {
                self.theme_lightness = 0.25 + t * 0.65;
                self.apply_custom_accent();
            }
        }
    }

    fn step(&mut self, dt: f32) {
        self.elapsed += dt;
        self.synced_elapsed += dt;
        self.sidebar_x.step(dt);
        self.media_morph_t.step(dt);
        self.media_scale.step(dt);
        self.synced_orb_scale.step(dt);
        self.synced_orb_rot.step(dt);
        for s in &mut self.graph_springs {
            s.step(dt);
        }
        self.theme_transition.advance(dt, &mut self.theme_ubo);
        if let Some((_, ref mut rem)) = self.toast {
            *rem -= dt;
            if *rem <= 0.0 {
                self.toast = None;
            }
        }
        if let Some(vh) = self.player_voice
            && let Some(tel) = self.audio.voice_telemetry(vh)
        {
            self.player_playing = tel.active && !tel.paused;
        }
    }

    fn handle_action(&mut self, action: HitAction, window: Option<&mut Win32Window>) -> bool {
        match action {
            HitAction::WindowRole(role) => {
                if role == WindowControlRole::Close {
                    return true;
                }
                if role == WindowControlRole::ToggleFrameless {
                    self.frameless = !self.frameless;
                    if let Some(w) = window {
                        let _ = w.set_borderless(self.frameless);
                    }
                    self.show_toast(if self.frameless {
                        "Frameless shaped mode ON"
                    } else {
                        "Native OS frame restored"
                    });
                } else if role == WindowControlRole::ToggleAlwaysOnTop {
                    self.always_on_top = !self.always_on_top;
                    if let Some(w) = window {
                        let _ = w.set_always_on_top(self.always_on_top);
                    }
                    self.show_toast(if self.always_on_top {
                        "Pinned Always-on-Top"
                    } else {
                        "Unpinned"
                    });
                } else if let Some(w) = window {
                    let _ = w.execute_control_role(role);
                }
            }
            HitAction::ToggleSidebar => {
                self.sidebar_open = !self.sidebar_open;
                self.sidebar_x.retarget(if self.sidebar_open { 1.0 } else { 0.0 });
                self.play_ui_sfx(6);
            }
            HitAction::SelectScreen(scr) => {
                self.screen = scr;
                self.table_editing = None;
                self.textfield_focused = false;
                self.content_scroll = 0.0;
                self.play_ui_sfx(0);
            }
            HitAction::CycleBgProjection => {
                self.bg_projection = self.bg_projection.next();
                self.play_ui_sfx(2);
                self.show_toast(format!("Viewport {}", self.bg_projection.label()));
            }
            HitAction::CycleWindowShape => {
                self.window_shape = WindowShapeMode::from_idx(self.window_shape as usize + 1);
                self.play_ui_sfx(3);
                self.show_toast(format!("Window Shape -> {}", self.window_shape.label()));
            }
            HitAction::CycleTheme => {
                self.cycle_theme();
                self.play_ui_sfx(4);
            }
            HitAction::SelectFont(idx) => {
                self.font_idx = idx % self.font_names.len().max(1);
                self.play_ui_sfx(0);
                self.show_toast(format!("Font -> {}", self.font_names[self.font_idx]));
            }
            HitAction::SetAlign(idx) => {
                self.para_align_idx = idx % 3;
                self.play_ui_sfx(0);
            }
            HitAction::FocusTextField => {
                self.textfield_focused = true;
                self.table_editing = None;
            }
            HitAction::TogglePassword => {
                self.textfield.password = !self.textfield.password;
                self.play_ui_sfx(6);
            }
            HitAction::SelectMorphShape(idx) => {
                let shapes = [
                    ShapeKind::Circle,
                    ShapeKind::Squircle,
                    ShapeKind::Star,
                    ShapeKind::RegularPolygon,
                    ShapeKind::Capsule,
                ];
                self.morph_shape_idx = idx % shapes.len();
                self.media_prev_shape = self.media_target_shape;
                self.media_target_shape = shapes[self.morph_shape_idx];
                self.media_morph_t = SpringState::new(
                    0.0,
                    1.0,
                    0.0,
                    SpringParams::from_duration_ms(340.0, 0.85, 1.0),
                );
                if let Some(id) = self.preset_ids[7] {
                    let _ = self.audio.play_sfx_synced(
                        id,
                        0.34,
                        true,
                        SfxPlayOptions {
                            gain: 0.55,
                            ..Default::default()
                        },
                    );
                }
            }
            HitAction::SetImageFit(idx) => {
                self.image_fit_idx = idx % 3;
                self.play_ui_sfx(0);
            }
            HitAction::TriggerMediaMorph => {
                let next = (self.morph_shape_idx + 1) % 5;
                self.handle_action(HitAction::SelectMorphShape(next), None);
            }
            HitAction::AudioPlayPause => {
                if let Some(vh) = self.player_voice
                    && let Some(tel) = self.audio.voice_telemetry(vh)
                    && tel.active
                {
                    let _ = self.audio.set_voice_paused(vh, !tel.paused);
                    self.player_playing = tel.paused;
                } else if let Some(id) = self.preset_ids[4] {
                    self.player_voice = self.audio.play_media_clip(
                        id,
                        self.player_loop,
                        true,
                        SfxPlayOptions {
                            gain: self.player_volume,
                            pitch: self.player_rate,
                            ..Default::default()
                        },
                    );
                    self.player_playing = true;
                }
            }
            HitAction::AudioStop => {
                if let Some(vh) = self.player_voice.take() {
                    let _ = self.audio.stop_voice(vh);
                }
                self.player_playing = false;
            }
            HitAction::AudioToggleLoop => {
                self.player_loop = !self.player_loop;
                if let Some(vh) = self.player_voice {
                    let _ = self
                        .audio
                        .set_voice_params(vh, None, None, None, Some(self.player_loop));
                }
                self.play_ui_sfx(6);
            }
            HitAction::TriggerSyncedMorph => {
                self.trigger_synced_morph();
            }
            HitAction::TogglePreservePitch => {
                self.synced_preserve_pitch = !self.synced_preserve_pitch;
                self.play_ui_sfx(6);
            }
            HitAction::PlayPreset(i) => {
                self.play_ui_sfx(i);
                self.show_toast(format!("Played SFX preset '{}'", PRESET_NAMES[i % 8]));
            }
            HitAction::SelectEquation(i) => {
                self.eq_idx = i % 4;
                self.play_ui_sfx(0);
            }
            HitAction::SelectGraphKind(k) => {
                self.graph_kind = k;
                self.play_ui_sfx(2);
            }
            HitAction::RandomizeGraph => {
                for i in 0..6 {
                    let v = 18.0 + self.next_rand() * 80.0;
                    self.graph_values[i] = v;
                    self.graph_springs[i].retarget(v);
                }
                self.play_ui_sfx(3);
            }
            HitAction::ClickGraphItem(idx) => {
                self.graph_selected = Some(idx);
                self.play_ui_sfx(4);
                self.show_toast(format!("Selected item #{}: {:.1}", idx + 1, self.graph_values[idx]));
            }
            HitAction::TableAddRow => {
                let n = self.table_rows.len() + 1;
                let fps = ((90.0 + self.next_rand() * 150.0) * 10.0).round() / 10.0;
                let mem = ((2.0 + self.next_rand() * 18.0) * 10.0).round() / 10.0;
                self.table_rows.push(TableRow {
                    name: format!("Pass #{n}"),
                    fps,
                    memory_mb: mem,
                    status: "Live".into(),
                });
                let max_scroll = self.table_rows.len().saturating_sub(5);
                self.table_scroll = max_scroll;
                self.play_ui_sfx(3);
            }
            HitAction::TableRemoveRow => {
                if self.table_rows.len() > 1 {
                    self.table_rows.pop();
                    self.table_editing = None;
                    let max_scroll = self.table_rows.len().saturating_sub(5);
                    self.table_scroll = self.table_scroll.min(max_scroll);
                    self.play_ui_sfx(0);
                }
            }
            HitAction::TableScroll(delta) => {
                let max_scroll = self.table_rows.len().saturating_sub(5);
                if delta < 0 {
                    self.table_scroll = self.table_scroll.saturating_sub((-delta) as usize);
                } else {
                    self.table_scroll = (self.table_scroll + delta as usize).min(max_scroll);
                }
            }
            HitAction::TableSort(col) => {
                if self.table_sort_col == Some(col) {
                    self.table_sort_desc = !self.table_sort_desc;
                } else {
                    self.table_sort_col = Some(col);
                    self.table_sort_desc = false;
                }
                let desc = self.table_sort_desc;
                self.table_rows.sort_by(|a, b| {
                    let ord = match col {
                        0 => a.name.cmp(&b.name),
                        1 => a.fps.total_cmp(&b.fps),
                        2 => a.memory_mb.total_cmp(&b.memory_mb),
                        _ => a.status.cmp(&b.status),
                    };
                    if desc { ord.reverse() } else { ord }
                });
                self.play_ui_sfx(0);
            }
            HitAction::TableEditCell(r, c) => {
                if let Some(row) = self.table_rows.get(r) {
                    self.table_editing = Some((r, c));
                    self.table_edit_buf = match c {
                        0 => row.name.clone(),
                        1 => format!("{:.1}", row.fps),
                        2 => format!("{:.1}", row.memory_mb),
                        _ => row.status.clone(),
                    };
                    self.textfield_focused = false;
                }
            }
            HitAction::ThemeAutoContrast => {
                self.custom_palette.enforce_auto_contrast();
                self.theme_transition
                    .set_target(&self.custom_palette, 0.18);
                self.play_ui_sfx(4);
                self.show_toast("APCA + WCAG 2.2 auto-contrast applied!");
            }
            HitAction::ThemeReset => {
                self.custom_palette = DARK_OKLCH;
                self.theme_idx = 0;
                self.theme_hue = 255.0;
                self.theme_chroma = 0.185;
                self.theme_lightness = 0.52;
                self.theme_transition
                    .set_target(&self.custom_palette, 0.22);
                self.play_ui_sfx(6);
            }
            HitAction::ScopedThemeCycle => {
                self.scoped_theme_idx = (self.scoped_theme_idx + 1) % 3;
                self.play_ui_sfx(0);
            }
            HitAction::StartSlider(sid) => {
                self.dragging_slider = Some(sid);
                self.update_slider(sid, self.pointer[0]);
            }
        }
        false
    }

    fn commit_table_edit(&mut self) {
        if let Some((r, c)) = self.table_editing.take()
            && let Some(row) = self.table_rows.get_mut(r)
        {
            match c {
                0 => row.name = self.table_edit_buf.clone(),
                1 => {
                    if let Ok(v) = self.table_edit_buf.trim().parse::<f32>() {
                        row.fps = v;
                    }
                }
                2 => {
                    if let Ok(v) = self.table_edit_buf.trim().parse::<f32>() {
                        row.memory_mb = v;
                    }
                }
                _ => row.status = self.table_edit_buf.clone(),
            }
            self.play_ui_sfx(4);
        }
    }
}

// ---------------------------------------------------------------------------
// Frame Builder Helpers
// ---------------------------------------------------------------------------

enum OwnedShape {
    RoundRect([f32; 4], f32),
    Polygon(Vec<[f32; 2]>),
    SubtractEllipse([f32; 4]),
}

struct FrameScratch {
    sdf: Vec<GpuNodeInstance>,
    video: Vec<GpuNodeInstance>,
    glyphs: Vec<MsdfGlyphQuad>,
    hits: Vec<HitTarget>,
    chrome: WindowChromeRegistry,
    shapes: Vec<OwnedShape>,
}

impl FrameScratch {
    fn new() -> Self {
        Self {
            sdf: Vec::with_capacity(512),
            video: Vec::with_capacity(8),
            glyphs: Vec::with_capacity(2048),
            hits: Vec::with_capacity(128),
            chrome: WindowChromeRegistry::with_capacity(24),
            shapes: Vec::with_capacity(32),
        }
    }
    fn clear(&mut self) {
        self.sdf.clear();
        self.video.clear();
        self.glyphs.clear();
        self.hits.clear();
        self.chrome.clear();
        self.shapes.clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn push_rect_token(
    out: &mut Vec<GpuNodeInstance>,
    r: Rect,
    radius: f32,
    tok: TokenId,
    alpha: f32,
) {
    out.push(GpuNodeInstance {
        pos_size: [r.cx(), r.cy(), r.w * 0.5, r.h * 0.5],
        params_a: [radius, 0.0, 0.0, 0.0],
        params_b: [radius, 0.0, 0.0, 0.0],
        color_a: [0.0, 0.0, 0.0, alpha],
        color_b: [0.0, 0.0, 0.0, alpha],
        grad_geom: [-1.0, 0.0, 1.0, 0.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(
                ShapeKind::RoundedRect,
                ShapeKind::RoundedRect,
                FillKind::Solid,
                CsgOp::None,
            ),
            GpuNodeInstance::pack_tokens(u16::from(tok), u16::from(tok)),
            node_flags::VISIBLE | node_flags::USE_TOKEN_A | node_flags::USE_TOKEN_B,
            0,
        ],
    });
}

fn push_shape_color(
    out: &mut Vec<GpuNodeInstance>,
    r: Rect,
    shape: ShapeKind,
    p0: f32,
    p1: f32,
    rot: f32,
    color: Oklab,
) {
    out.push(GpuNodeInstance {
        pos_size: [r.cx(), r.cy(), r.w * 0.5, r.h * 0.5],
        params_a: [p0, p1, 0.0, 0.0],
        params_b: [p0, 0.0, 0.0, rot],
        color_a: color.to_array(),
        color_b: color.to_array(),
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

#[allow(clippy::too_many_arguments)]
fn push_text(
    glyphs: &mut Vec<MsdfGlyphQuad>,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    face: &FontFace,
    text: &str,
    x: f32,
    y: f32,
    size: f32,
    color: [f32; 4],
    align: TextAlign,
) {
    if text.is_empty() {
        return;
    }
    let opts = ShapingOptions {
        font_size_px: size,
        ..Default::default()
    };
    if let Ok(shaped) = shaper.shape(face, text, &opts) {
        let _ = atlas.prepare_text_quads_into(face, &shaped, [x, y], color, align, 0.0, glyphs);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_button(
    scratch: &mut FrameScratch,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    face: &FontFace,
    r: Rect,
    label: &str,
    active: bool,
    hovered: bool,
    ubo: &ThemeUbo,
    action: HitAction,
) {
    let bg_tok = if active {
        TokenId::AccentPrimary
    } else if hovered {
        TokenId::SurfaceElevated
    } else {
        TokenId::SurfaceSecondary
    };
    let fg_tok = if active {
        TokenId::TextOnAccent
    } else {
        TokenId::TextPrimary
    };
    push_rect_token(&mut scratch.sdf, r, 9.0, bg_tok, 1.0);
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        face,
        label,
        r.cx(),
        r.cy() + 5.0,
        13.5,
        ubo.get(fg_tok).to_array(),
        TextAlign::Center,
    );
    scratch.hits.push(HitTarget {
        rect: r,
        action,
        _layer: 1,
    });
}

#[allow(clippy::too_many_arguments)]
fn push_slider(
    scratch: &mut FrameScratch,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    face: &FontFace,
    r: Rect,
    label: &str,
    value_str: &str,
    frac: f32,
    ubo: &ThemeUbo,
    sid: SliderId,
    slider_rects: &mut [(SliderId, Rect); 7],
) {
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        face,
        label,
        r.x,
        r.y - 6.0,
        12.5,
        ubo.get(TokenId::TextSecondary).to_array(),
        TextAlign::Left,
    );
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        face,
        value_str,
        r.x + r.w,
        r.y - 6.0,
        12.5,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Right,
    );
    let track = Rect::new(r.x, r.y + 4.0, r.w, 10.0);
    push_rect_token(&mut scratch.sdf, track, 5.0, TokenId::SurfaceSunken, 1.0);
    let fill = Rect::new(track.x, track.y, (track.w * frac.clamp(0.0, 1.0)).max(6.0), 10.0);
    push_rect_token(&mut scratch.sdf, fill, 5.0, TokenId::AccentPrimary, 1.0);
    let knob = Rect::new(track.x + track.w * frac.clamp(0.0, 1.0) - 9.0, track.cy() - 9.0, 18.0, 18.0);
    push_shape_color(
        &mut scratch.sdf,
        knob,
        ShapeKind::Circle,
        0.0,
        0.0,
        0.0,
        ubo.get(TokenId::TextOnAccent),
    );
    let hit_r = Rect::new(r.x - 6.0, r.y - 4.0, r.w + 12.0, 28.0);
    for (id, slot) in slider_rects.iter_mut() {
        if *id == sid {
            *slot = track;
        }
    }
    scratch.hits.push(HitTarget {
        rect: hit_r,
        action: HitAction::StartSlider(sid),
        _layer: 1,
    });
}

// ---------------------------------------------------------------------------
// Build Full Frame UI
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_frame(
    state: &mut DemoState,
    width: f32,
    height: f32,
    image: &DecodedImage,
    font_registry: &mut FontRegistry,
    ui_face: &FontFace,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    scratch: &mut FrameScratch,
) {
    scratch.clear();
    let ubo = state.theme_ubo;
    let is_compact = width < 960.0 || height > width;
    if is_compact && !state.was_compact && state.sidebar_open {
        state.sidebar_open = false;
        state.sidebar_x.retarget(0.0);
    } else if !is_compact && state.was_compact && !state.sidebar_open {
        state.sidebar_open = true;
        state.sidebar_x.retarget(1.0);
    }
    state.was_compact = is_compact;

    let margin = if state.frameless { 12.0 } else { 0.0 };
    let shell = Rect::new(margin, margin, width - margin * 2.0, height - margin * 2.0);
    let top_h = 52.0;
    let top_bar = Rect::new(shell.x + 10.0, shell.y + 8.0, shell.w - 20.0, top_h);
    let side_w = 215.0 * state.sidebar_x.value.clamp(0.0, 1.0);
    let body_y = top_bar.y + top_bar.h + 10.0;
    let body_h = (shell.y + shell.h - body_y - 12.0).max(120.0);
    let sidebar_rect = Rect::new(shell.x + 10.0, body_y, side_w, body_h);
    let content_x = sidebar_rect.x + if side_w > 6.0 { side_w + 12.0 } else { 0.0 };
    let content = Rect::new(
        content_x,
        body_y,
        (shell.x + shell.w - content_x - 10.0).max(200.0),
        body_h,
    );

    // 1. Frameless Window Shell & OS Click-Through Region Shapes
    let mut shell_shape = ShapeKind::RoundedRect;
    let mut shell_p0 = 20.0;
    let mut shell_csg = CsgOp::None;
    match state.window_shape {
        WindowShapeMode::FloatingRounded => {
            if state.frameless {
                scratch.shapes.push(OwnedShape::RoundRect(shell.to_bounds(), 20.0));
            }
        }
        WindowShapeMode::FloatingIslands => {
            if state.frameless {
                scratch.shapes.push(OwnedShape::RoundRect(top_bar.to_bounds(), 14.0));
                if side_w > 12.0 {
                    scratch.shapes.push(OwnedShape::RoundRect(sidebar_rect.to_bounds(), 16.0));
                }
                scratch.shapes.push(OwnedShape::RoundRect(content.to_bounds(), 16.0));
            }
        }
        WindowShapeMode::SquircleShell => {
            shell_shape = ShapeKind::Squircle;
            shell_p0 = 4.2;
            if state.frameless {
                let mut pts = vec![[0.0f32; 2]; 64];
                sample_sdf_world_contour(
                    [shell.cx(), shell.cy()],
                    [shell.w * 0.5, shell.h * 0.5],
                    0.0,
                    ShapeKind::Squircle,
                    ShapeKind::Squircle,
                    4.2,
                    0.0,
                    0.0,
                    0.0,
                    CsgOp::None,
                    0.0,
                    &mut pts,
                );
                scratch.shapes.push(OwnedShape::Polygon(pts));
            }
        }
        WindowShapeMode::PortalCutout => {
            shell_csg = CsgOp::None;
            if state.frameless {
                scratch.shapes.push(OwnedShape::RoundRect(shell.to_bounds(), 20.0));
                let hole_r = 38.0;
                let hole_cx = shell.x + shell.w - 64.0;
                let hole_cy = shell.y + shell.h - 64.0;
                scratch.shapes.push(OwnedShape::SubtractEllipse([
                    hole_cx - hole_r,
                    hole_cy - hole_r,
                    hole_cx + hole_r,
                    hole_cy + hole_r,
                ]));
            }
        }
    }

    // Background / Shell Rendering (supports Solid, Image, or Live NV12 Video Projection!)
    if state.window_shape != WindowShapeMode::FloatingIslands {
        match state.bg_projection {
            BgProjection::None => {
                scratch.sdf.push(GpuNodeInstance {
                    pos_size: [shell.cx(), shell.cy(), shell.w * 0.5, shell.h * 0.5],
                    params_a: [shell_p0, 0.0, 0.0, 0.0],
                    params_b: [shell_p0, 0.0, 0.0, 0.0],
                    color_a: [0.0, 0.0, 0.0, 0.96],
                    color_b: [0.0, 0.0, 0.0, 0.96],
                    grad_geom: [-1.0, 0.0, 1.0, 0.0],
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    flags: [
                        GpuNodeInstance::pack_kinds(
                            shell_shape,
                            shell_shape,
                            FillKind::Solid,
                            shell_csg,
                        ),
                        GpuNodeInstance::pack_tokens(
                            u16::from(TokenId::SurfacePrimary),
                            u16::from(TokenId::SurfacePrimary),
                        ),
                        node_flags::VISIBLE | node_flags::USE_TOKEN_A | node_flags::USE_TOKEN_B,
                        0,
                    ],
                });
            }
            BgProjection::Image => {
                let uv = image.compute_uv_rect(shell.w, shell.h, ImageFit::Cover);
                scratch.sdf.push(GpuNodeInstance {
                    pos_size: [shell.cx(), shell.cy(), shell.w * 0.5, shell.h * 0.5],
                    params_a: [shell_p0, 0.0, 0.0, 0.0],
                    params_b: [shell_p0, 0.0, 0.0, 0.0],
                    color_a: [0.75, 0.0, 0.0, 0.92],
                    color_b: [0.75, 0.0, 0.0, 0.92],
                    grad_geom: [-1.0, 0.0, 1.0, 0.0],
                    uv_rect: uv,
                    flags: [
                        GpuNodeInstance::pack_kinds(
                            shell_shape,
                            shell_shape,
                            FillKind::TextureRgba,
                            CsgOp::None,
                        ),
                        0,
                        node_flags::VISIBLE,
                        0,
                    ],
                });
            }
            BgProjection::Video => {
                scratch.video.push(GpuNodeInstance {
                    pos_size: [shell.cx(), shell.cy(), shell.w * 0.5, shell.h * 0.5],
                    params_a: [shell_p0, 0.0, 0.0, 0.0],
                    params_b: [shell_p0, 0.0, 0.0, 0.0],
                    color_a: [0.70, 0.0, 0.0, 0.92],
                    color_b: [0.70, 0.0, 0.0, 0.92],
                    grad_geom: [0.0, 0.0, 1.0, 1.0],
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    flags: [
                        GpuNodeInstance::pack_kinds(
                            shell_shape,
                            shell_shape,
                            FillKind::VideoNv12,
                            CsgOp::None,
                        ),
                        0,
                        node_flags::VISIBLE,
                        0,
                    ],
                });
            }
        }
    }

    // Perimeter 8-way resize handles for frameless mode
    if state.frameless {
        let t = 8.0;
        let edges = [
            (Rect::new(shell.x + t, shell.y, shell.w - t * 2.0, t), ResizeEdge::North),
            (Rect::new(shell.x + t, shell.y + shell.h - t, shell.w - t * 2.0, t), ResizeEdge::South),
            (Rect::new(shell.x, shell.y + t, t, shell.h - t * 2.0), ResizeEdge::West),
            (Rect::new(shell.x + shell.w - t, shell.y + t, t, shell.h - t * 2.0), ResizeEdge::East),
            (Rect::new(shell.x, shell.y, t * 2.0, t * 2.0), ResizeEdge::NorthWest),
            (Rect::new(shell.x + shell.w - t * 2.0, shell.y, t * 2.0, t * 2.0), ResizeEdge::NorthEast),
            (Rect::new(shell.x, shell.y + shell.h - t * 2.0, t * 2.0, t * 2.0), ResizeEdge::SouthWest),
            (Rect::new(shell.x + shell.w - t * 2.0, shell.y + shell.h - t * 2.0, t * 2.0, t * 2.0), ResizeEdge::SouthEast),
        ];
        for (i, (r, edge)) in edges.into_iter().enumerate() {
            scratch.chrome.register(WindowControlElement {
                id: i as u32 + 1,
                rect: r.to_xywh(),
                role: WindowControlRole::Resize(edge),
                priority: 10,
            });
        }
    }

    // 2. Top Chrome Bar (Drag Handle + Controls)
    push_rect_token(&mut scratch.sdf, top_bar, 14.0, TokenId::SurfaceElevated, 0.96);
    let menu_btn = Rect::new(top_bar.x + 10.0, top_bar.y + 9.0, 34.0, 34.0);
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        menu_btn,
        "=",
        state.sidebar_open,
        state.hovered == Some(HitAction::ToggleSidebar),
        &ubo,
        HitAction::ToggleSidebar,
    );
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "MorphCore Rich Media Studio",
        menu_btn.x + menu_btn.w + 14.0,
        top_bar.cy() + 5.5,
        16.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    // Top-right quick controls: BG Projection, Window Shape, Theme, Pin, Frame, Close
    let mut rx = top_bar.x + top_bar.w - 10.0;
    let close_r = Rect::new(rx - 32.0, top_bar.y + 10.0, 32.0, 32.0);
    rx -= 38.0;
    push_shape_color(
        &mut scratch.sdf,
        close_r,
        ShapeKind::Circle,
        0.0,
        0.0,
        0.0,
        ubo.get(TokenId::Danger),
    );
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "X",
        close_r.cx(),
        close_r.cy() + 5.0,
        13.0,
        ubo.get(TokenId::TextOnAccent).to_array(),
        TextAlign::Center,
    );
    scratch.hits.push(HitTarget {
        rect: close_r,
        action: HitAction::WindowRole(WindowControlRole::Close),
        _layer: 2,
    });

    let frame_r = Rect::new(rx - 74.0, top_bar.y + 10.0, 74.0, 32.0);
    rx -= 82.0;
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        frame_r,
        if state.frameless { "Framed" } else { "Frameless" },
        !state.frameless,
        state.hovered == Some(HitAction::WindowRole(WindowControlRole::ToggleFrameless)),
        &ubo,
        HitAction::WindowRole(WindowControlRole::ToggleFrameless),
    );

    let shape_r = Rect::new(rx - 94.0, top_bar.y + 10.0, 94.0, 32.0);
    rx -= 102.0;
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        shape_r,
        state.window_shape.label(),
        false,
        state.hovered == Some(HitAction::CycleWindowShape),
        &ubo,
        HitAction::CycleWindowShape,
    );

    let bg_r = Rect::new(rx - 96.0, top_bar.y + 10.0, 96.0, 32.0);
    rx -= 104.0;
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        bg_r,
        state.bg_projection.label(),
        state.bg_projection != BgProjection::None,
        state.hovered == Some(HitAction::CycleBgProjection),
        &ubo,
        HitAction::CycleBgProjection,
    );

    let theme_r = Rect::new(rx - 78.0, top_bar.y + 10.0, 78.0, 32.0);
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        theme_r,
        "Theme",
        false,
        state.hovered == Some(HitAction::CycleTheme),
        &ubo,
        HitAction::CycleTheme,
    );

    // Drag-move strip on unused top bar area
    let drag_r = Rect::new(
        menu_btn.x + menu_btn.w + 4.0,
        top_bar.y,
        (theme_r.x - (menu_btn.x + menu_btn.w + 12.0)).max(20.0),
        top_bar.h,
    );
    scratch.chrome.register(WindowControlElement {
        id: 100,
        rect: drag_r.to_xywh(),
        role: WindowControlRole::DragMove,
        priority: 1,
    });
    scratch.hits.push(HitTarget {
        rect: drag_r,
        action: HitAction::WindowRole(WindowControlRole::DragMove),
        _layer: 0,
    });

    // 3. Sliding Left Sidebar
    if side_w > 24.0 {
        push_rect_token(&mut scratch.sdf, sidebar_rect, 16.0, TokenId::SurfaceElevated, 0.94);
        push_text(
            &mut scratch.glyphs,
            shaper,
            atlas,
            ui_face,
            "SHOWCASE SCREENS",
            sidebar_rect.x + 14.0,
            sidebar_rect.y + 26.0,
            11.0,
            ubo.get(TokenId::TextMuted).to_array(),
            TextAlign::Left,
        );
        for (i, scr) in Screen::ALL.iter().enumerate() {
            let r = Rect::new(
                sidebar_rect.x + 10.0,
                sidebar_rect.y + 42.0 + i as f32 * 48.0,
                (side_w - 20.0).max(10.0),
                40.0,
            );
            push_button(
                scratch,
                shaper,
                atlas,
                ui_face,
                r,
                scr.label(),
                state.screen == *scr,
                state.hovered == Some(HitAction::SelectScreen(*scr)),
                &ubo,
                HitAction::SelectScreen(*scr),
            );
        }
        // Bottom hint (2 separate lines for crisp single-line shaping)
        push_text(
            &mut scratch.glyphs,
            shaper,
            atlas,
            ui_face,
            "[1-5] Screens   [B] Sidebar",
            sidebar_rect.x + 14.0,
            sidebar_rect.y + sidebar_rect.h - 36.0,
            11.5,
            ubo.get(TokenId::TextMuted).to_array(),
            TextAlign::Left,
        );
        push_text(
            &mut scratch.glyphs,
            shaper,
            atlas,
            ui_face,
            "[W] Shape  [T] Theme  [F] Frame",
            sidebar_rect.x + 14.0,
            sidebar_rect.y + sidebar_rect.h - 18.0,
            11.5,
            ubo.get(TokenId::TextMuted).to_array(),
            TextAlign::Left,
        );
    }

    // 4. Main Content Surface (with responsive reflow + vertical scroll when stacked)
    push_rect_token(&mut scratch.sdf, content, 16.0, TokenId::SurfaceSecondary, 0.88);
    state.content_max_scroll = 0.0;

    let scrolled_c = Rect::new(
        content.x,
        content.y - state.content_scroll,
        if state.content_max_scroll > 0.0 {
            content.w - 12.0
        } else {
            content.w
        },
        content.h,
    );

    match state.screen {
        Screen::Typography => {
            build_typography_screen(state, scrolled_c, font_registry, ui_face, shaper, atlas, scratch);
        }
        Screen::MediaMorph => {
            build_media_morph_screen(state, scrolled_c, image, ui_face, shaper, atlas, scratch);
        }
        Screen::AudioLab => {
            build_audio_lab_screen(state, scrolled_c, ui_face, shaper, atlas, scratch);
        }
        Screen::MathGraphs => {
            build_math_graphs_screen(state, scrolled_c, ui_face, shaper, atlas, scratch);
        }
        Screen::TableTheme => {
            build_table_theme_screen(state, scrolled_c, ui_face, shaper, atlas, scratch);
        }
    }

    state.content_scroll = state.content_scroll.clamp(0.0, state.content_max_scroll);
    if state.content_max_scroll > 1.0 {
        let track_r = Rect::new(content.x + content.w - 12.0, content.y + 12.0, 6.0, (content.h - 24.0).max(40.0));
        push_rect_token(&mut scratch.sdf, track_r, 3.0, TokenId::SurfaceSunken, 0.9);
        let ratio = (content.h / (content.h + state.content_max_scroll)).clamp(0.15, 0.95);
        let thumb_h = (track_r.h * ratio).max(28.0);
        let frac = (state.content_scroll / state.content_max_scroll).clamp(0.0, 1.0);
        let thumb_y = track_r.y + frac * (track_r.h - thumb_h);
        push_rect_token(
            &mut scratch.sdf,
            Rect::new(track_r.x, thumb_y, track_r.w, thumb_h),
            3.0,
            TokenId::AccentPrimary,
            0.95,
        );
    }

    // 5. Toast notification
    if let Some((ref msg, _)) = state.toast {
        let tw = (msg.len() as f32 * 7.8 + 44.0).clamp(220.0, 560.0);
        let tr = Rect::new(content.cx() - tw * 0.5, content.y + content.h - 52.0, tw, 38.0);
        push_rect_token(&mut scratch.sdf, tr, 19.0, TokenId::AccentPrimary, 0.96);
        push_text(
            &mut scratch.glyphs,
            shaper,
            atlas,
            ui_face,
            msg,
            tr.cx(),
            tr.cy() + 5.0,
            13.0,
            ubo.get(TokenId::TextOnAccent).to_array(),
            TextAlign::Center,
        );
    }
}

// ---------------------------------------------------------------------------
// Screen 1: Fonts, Wrapped Paragraphs & Interactive TextField
// ---------------------------------------------------------------------------

fn build_typography_screen(
    state: &mut DemoState,
    c: Rect,
    font_registry: &mut FontRegistry,
    ui_face: &FontFace,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    scratch: &mut FrameScratch,
) {
    let ubo = state.theme_ubo;
    let pad = 22.0;
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Fonts, Wrapped Multiline Paragraphs & Interactive TextField",
        c.x + pad,
        c.y + 34.0,
        20.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    // Font family chips
    let mut fx = c.x + pad;
    let fy = c.y + 54.0;
    for (i, name) in state.font_names.iter().enumerate() {
        let bw = (name.len() as f32 * 8.2 + 26.0).clamp(76.0, 140.0);
        let br = Rect::new(fx, fy, bw, 34.0);
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            br,
            name,
            state.font_idx == i,
            state.hovered == Some(HitAction::SelectFont(i)),
            &ubo,
            HitAction::SelectFont(i),
        );
        fx += bw + 8.0;
    }

    // Alignment chips + Font Size slider
    let aligns = ["Left", "Center", "Right"];
    let mut ax = c.x + pad;
    let ay = fy + 48.0;
    for (i, label) in aligns.iter().enumerate() {
        let br = Rect::new(ax, ay, 82.0, 32.0);
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            br,
            label,
            state.para_align_idx == i,
            state.hovered == Some(HitAction::SetAlign(i)),
            &ubo,
            HitAction::SetAlign(i),
        );
        ax += 90.0;
    }
    push_slider(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(ax + 16.0, ay + 12.0, 220.0, 20.0),
        "Paragraph Size",
        &format!("{:.0} px", state.para_font_size),
        (state.para_font_size - 12.0) / 14.0,
        &ubo,
        SliderId::FontSize,
        &mut state.slider_rects,
    );

    // Multiline Wrapped Paragraph card
    let para_card = Rect::new(c.x + pad, ay + 48.0, c.w - pad * 2.0, 230.0);
    push_rect_token(&mut scratch.sdf, para_card, 14.0, TokenId::SurfaceElevated, 1.0);

    let active_family = state.font_names[state.font_idx].clone();
    let loaded_face = font_registry.load(&active_family, false, false).ok();
    let para_face = loaded_face.as_ref().unwrap_or(ui_face);
    let align = match state.para_align_idx {
        1 => TextAlign::Center,
        2 => TextAlign::Right,
        _ => TextAlign::Left,
    };
    let sample_text = format!(
        "Active Font: {active_family} ({:.0}px)\n\
         MorphCore's pure-Rust MSDF glyph atlas renders crisp, resolution-independent typography \
         across any installed TrueType/OpenType system font or custom font file.\n\
         Multiline paragraphs wrap automatically inside morphable containers while keeping 120Hz GPU performance.",
        state.para_font_size
    );
    let popts = ParagraphOptions {
        font_size_px: state.para_font_size,
        max_width_px: Some(para_card.w - 36.0),
        line_height_mul: 1.4,
        align,
        wrap: true,
    };
    if let Ok(layout) = layout_paragraph(shaper, para_face, &sample_text, &popts) {
        let origin_x = match align {
            TextAlign::Left => para_card.x + 18.0,
            TextAlign::Center => para_card.cx() - layout.width_px * 0.5,
            TextAlign::Right => para_card.x + para_card.w - 18.0 - layout.width_px,
        };
        let _ = prepare_paragraph_quads_into(
            atlas,
            para_face,
            &layout,
            [origin_x, para_card.y + 34.0],
            align,
            ubo.get(TokenId::TextPrimary).to_array(),
            &mut scratch.glyphs,
        );
    }

    // Interactive TextField Card
    let tf_y = para_card.y + para_card.h + 24.0;
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Interactive TextField (click to focus, type, Backspace, Left/Right arrows):",
        c.x + pad,
        tf_y,
        13.5,
        ubo.get(TokenId::TextSecondary).to_array(),
        TextAlign::Left,
    );
    let tf_box = Rect::new(c.x + pad, tf_y + 14.0, (c.w - pad * 2.0 - 150.0).max(200.0), 48.0);
    push_rect_token(
        &mut scratch.sdf,
        tf_box,
        12.0,
        if state.textfield_focused {
            TokenId::AccentSubtle
        } else {
            TokenId::SurfaceSunken
        },
        1.0,
    );
    let mut shown = state.textfield.display_text();
    if state.textfield_focused {
        let cpos = state.textfield.cursor.min(shown.len());
        shown.insert(cpos, '|');
    }
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        para_face,
        &shown,
        tf_box.x + 16.0,
        tf_box.cy() + 6.0,
        16.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );
    scratch.hits.push(HitTarget {
        rect: tf_box,
        action: HitAction::FocusTextField,
        _layer: 1,
    });

    let pw_btn = Rect::new(tf_box.x + tf_box.w + 12.0, tf_box.y + 4.0, 134.0, 40.0);
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        pw_btn,
        if state.textfield.password { "Mask: ON" } else { "Mask: OFF" },
        state.textfield.password,
        state.hovered == Some(HitAction::TogglePassword),
        &ubo,
        HitAction::TogglePassword,
    );
}

// ---------------------------------------------------------------------------
// Screen 2: Media Projection (Image & Video) & Universal Morphing
// ---------------------------------------------------------------------------

fn build_media_morph_screen(
    state: &mut DemoState,
    c: Rect,
    image: &DecodedImage,
    ui_face: &FontFace,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    scratch: &mut FrameScratch,
) {
    let ubo = state.theme_ubo;
    let pad = 22.0;
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Image & Live Video Projection onto Morphing Shapes (+ Background)",
        c.x + pad,
        c.y + 34.0,
        20.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    // Shape buttons (wrap onto 2nd row if narrow)
    let shape_labels = ["Circle", "Squircle", "Star", "Hexagon", "Capsule"];
    let mut sx = c.x + pad;
    let mut sy = c.y + 52.0;
    for (i, lbl) in shape_labels.iter().enumerate() {
        if sx + 92.0 > c.x + c.w - pad {
            sx = c.x + pad;
            sy += 42.0;
        }
        let r = Rect::new(sx, sy, 92.0, 34.0);
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            r,
            lbl,
            state.morph_shape_idx == i,
            state.hovered == Some(HitAction::SelectMorphShape(i)),
            &ubo,
            HitAction::SelectMorphShape(i),
        );
        sx += 100.0;
    }

    // Fit mode chips (wrap cleanly onto next row if narrow)
    let fits = [("Cover", ImageFit::Cover), ("Contain", ImageFit::Contain), ("Fill", ImageFit::Fill)];
    let mut fx = if sx + 260.0 > c.x + c.w - pad {
        sy += 42.0;
        c.x + pad
    } else {
        sx + 14.0
    };
    for (i, (lbl, _)) in fits.iter().enumerate() {
        let r = Rect::new(fx, sy, 76.0, 34.0);
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            r,
            lbl,
            state.image_fit_idx == i,
            state.hovered == Some(HitAction::SetImageFit(i)),
            &ubo,
            HitAction::SetImageFit(i),
        );
        fx += 84.0;
    }

    let stacked = c.w < 740.0;
    let (left_card, right_card) = if stacked {
        let cw = c.w - pad * 2.0;
        let ch = 260.0;
        let top_c = Rect::new(c.x + pad, sy + 50.0, cw, ch);
        let bot_c = Rect::new(c.x + pad, top_c.y + ch + 16.0, cw, ch);
        let needed_h = (bot_c.y + bot_c.h + 24.0) - c.y;
        state.content_max_scroll = (needed_h - c.h).max(0.0);
        (top_c, bot_c)
    } else {
        let card_w = (c.w - pad * 3.0) * 0.5;
        let card_h = (c.h - (sy - c.y) - 70.0).max(260.0);
        let l_c = Rect::new(c.x + pad, sy + 50.0, card_w, card_h);
        let r_c = Rect::new(l_c.x + card_w + pad, sy + 50.0, card_w, card_h);
        (l_c, r_c)
    };

    push_rect_token(&mut scratch.sdf, left_card, 16.0, TokenId::SurfaceElevated, 0.92);
    push_rect_token(&mut scratch.sdf, right_card, 16.0, TokenId::SurfaceElevated, 0.92);

    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "RGBA Image Texture Projection (Click to Morph)",
        left_card.cx(),
        left_card.y + 28.0,
        14.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Center,
    );
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Live NV12 Video Projection (Click to Morph)",
        right_card.cx(),
        right_card.y + 28.0,
        14.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Center,
    );

    let shape_param = |k: ShapeKind| -> (f32, f32) {
        match k {
            ShapeKind::Squircle => (4.0, 0.0),
            ShapeKind::Star => (5.0, 0.48),
            ShapeKind::RegularPolygon => (6.0, 0.0),
            ShapeKind::RoundedRect => (22.0, 0.0),
            _ => (0.0, 0.0),
        }
    };
    let (pa0, pa1) = shape_param(state.media_prev_shape);
    let (pb0, _pb1) = shape_param(state.media_target_shape);
    let morph_t = state.media_morph_t.value.clamp(0.0, 1.0);
    let fit = fits[state.image_fit_idx].1;

    // Left: Morphable Image-Projected Object
    let obj_dim = (left_card.w.min(left_card.h - 60.0) * 0.72).max(120.0);
    let img_rect = Rect::new(
        left_card.cx() - obj_dim * 0.5,
        left_card.cy() + 10.0 - obj_dim * 0.5,
        obj_dim,
        obj_dim,
    );
    let img_uv = image.compute_uv_rect(img_rect.w, img_rect.h, fit);
    scratch.sdf.push(GpuNodeInstance {
        pos_size: [img_rect.cx(), img_rect.cy(), img_rect.w * 0.5, img_rect.h * 0.5],
        params_a: [pa0, pa1, 0.0, 0.0],
        params_b: [pb0, morph_t, 0.0, state.elapsed * 0.25],
        color_a: [1.0, 0.0, 0.0, 1.0],
        color_b: [1.0, 0.0, 0.0, 1.0],
        grad_geom: [-1.0, 0.0, 1.0, 0.0],
        uv_rect: img_uv,
        flags: [
            GpuNodeInstance::pack_kinds(
                state.media_prev_shape,
                state.media_target_shape,
                FillKind::TextureRgba,
                CsgOp::None,
            ),
            0,
            node_flags::VISIBLE,
            0,
        ],
    });
    scratch.hits.push(HitTarget {
        rect: img_rect,
        action: HitAction::TriggerMediaMorph,
        _layer: 1,
    });

    // Right: Morphable Live NV12 Video-Projected Object
    let vid_rect = Rect::new(
        right_card.cx() - obj_dim * 0.5,
        right_card.cy() + 10.0 - obj_dim * 0.5,
        obj_dim,
        obj_dim,
    );
    scratch.video.push(GpuNodeInstance {
        pos_size: [vid_rect.cx(), vid_rect.cy(), vid_rect.w * 0.5, vid_rect.h * 0.5],
        params_a: [pa0, pa1, 0.0, 0.0],
        params_b: [pb0, morph_t, 0.0, -state.elapsed * 0.2],
        color_a: [1.0, 0.0, 0.0, 1.0],
        color_b: [1.0, 0.0, 0.0, 1.0],
        grad_geom: [0.0, 0.0, 1.0, 1.0],
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        flags: [
            GpuNodeInstance::pack_kinds(
                state.media_prev_shape,
                state.media_target_shape,
                FillKind::VideoNv12,
                CsgOp::None,
            ),
            0,
            node_flags::VISIBLE,
            0,
        ],
    });
    scratch.hits.push(HitTarget {
        rect: vid_rect,
        action: HitAction::TriggerMediaMorph,
        _layer: 1,
    });
}

// ---------------------------------------------------------------------------
// Screen 3: Audio Player & Live Animation-Synced Time-Stretching
// ---------------------------------------------------------------------------

fn build_audio_lab_screen(
    state: &mut DemoState,
    c: Rect,
    ui_face: &FontFace,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    scratch: &mut FrameScratch,
) {
    let ubo = state.theme_ubo;
    let pad = 22.0;
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Standalone Audio Media & Live Animation-Synced Time-Stretching",
        c.x + pad,
        c.y + 34.0,
        20.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    // Top Card: Animation-Synced Time-Stretch Lab
    let sync_card = Rect::new(c.x + pad, c.y + 54.0, c.w - pad * 2.0, 230.0);
    push_rect_token(&mut scratch.sdf, sync_card, 16.0, TokenId::SurfaceElevated, 1.0);

    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Animation-Synced SFX (drag duration while playing to stretch audio live!)",
        sync_card.x + 18.0,
        sync_card.y + 28.0,
        14.5,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    let trigger_btn = Rect::new(sync_card.x + 18.0, sync_card.y + 46.0, 210.0, 42.0);
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        trigger_btn,
        "Trigger Synced Morph + SFX",
        true,
        state.hovered == Some(HitAction::TriggerSyncedMorph),
        &ubo,
        HitAction::TriggerSyncedMorph,
    );

    let pitch_btn = Rect::new(trigger_btn.x + 224.0, sync_card.y + 46.0, 170.0, 42.0);
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        pitch_btn,
        if state.synced_preserve_pitch {
            "Preserve Pitch: ON"
        } else {
            "Preserve Pitch: OFF"
        },
        state.synced_preserve_pitch,
        state.hovered == Some(HitAction::TogglePreservePitch),
        &ubo,
        HitAction::TogglePreservePitch,
    );

    push_slider(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(sync_card.x + 18.0, sync_card.y + 124.0, 390.0, 20.0),
        "Animation & SFX Duration",
        &format!("{:.0} ms", state.synced_duration_ms),
        (state.synced_duration_ms - 180.0) / 1620.0,
        &ubo,
        SliderId::AnimDuration,
        &mut state.slider_rects,
    );

    let tel_str = state
        .synced_voice
        .and_then(|vh| state.audio.voice_telemetry(vh))
        .map(|t| {
            format!(
                "Voice: active={}  pos={:.2}s / target={:.2}s  rate={:.2}x",
                t.active, t.position_sec, t.target_duration_sec, t.playback_rate
            )
        })
        .unwrap_or_else(|| "Voice: idle — click Trigger Synced Morph".into());
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        &tel_str,
        sync_card.x + 18.0,
        sync_card.y + 186.0,
        13.0,
        ubo.get(TokenId::TextSecondary).to_array(),
        TextAlign::Left,
    );

    // Visual animated orb on right side of sync card
    let orb_sz = 96.0 * state.synced_orb_scale.value.clamp(0.5, 1.5);
    let orb_r = Rect::new(
        sync_card.x + sync_card.w - 130.0 - orb_sz * 0.5,
        sync_card.cy() + 6.0 - orb_sz * 0.5,
        orb_sz,
        orb_sz,
    );
    push_shape_color(
        &mut scratch.sdf,
        orb_r,
        ShapeKind::Star,
        6.0,
        0.52,
        state.synced_orb_rot.value,
        ubo.get(TokenId::AccentPrimary),
    );
    scratch.hits.push(HitTarget {
        rect: orb_r,
        action: HitAction::TriggerSyncedMorph,
        _layer: 1,
    });

    // Bottom: Standalone Media Player & 8 SFX Preset Pads (stack vertically on narrow viewports)
    let bot_y = sync_card.y + sync_card.h + 18.0;
    let stacked = c.w < 740.0;
    let (player_card, pad_card) = if stacked {
        let cw = c.w - pad * 2.0;
        let p_c = Rect::new(c.x + pad, bot_y, cw, 200.0);
        let s_c = Rect::new(c.x + pad, p_c.y + p_c.h + 16.0, cw, 180.0);
        let needed_h = (s_c.y + s_c.h + 24.0) - c.y;
        state.content_max_scroll = (needed_h - c.h).max(0.0);
        (p_c, s_c)
    } else {
        let bot_h = (c.y + c.h - bot_y - 20.0).max(200.0);
        let half_w = (c.w - pad * 3.0) * 0.5;
        let p_c = Rect::new(c.x + pad, bot_y, half_w, bot_h);
        let s_c = Rect::new(p_c.x + half_w + pad, bot_y, half_w, bot_h);
        (p_c, s_c)
    };
    push_rect_token(&mut scratch.sdf, player_card, 16.0, TokenId::SurfaceElevated, 1.0);
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Standalone Audio Player",
        player_card.x + 18.0,
        player_card.y + 28.0,
        14.5,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(player_card.x + 18.0, player_card.y + 44.0, 96.0, 36.0),
        if state.player_playing { "Pause" } else { "Play" },
        state.player_playing,
        state.hovered == Some(HitAction::AudioPlayPause),
        &ubo,
        HitAction::AudioPlayPause,
    );
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(player_card.x + 122.0, player_card.y + 44.0, 82.0, 36.0),
        "Stop",
        false,
        state.hovered == Some(HitAction::AudioStop),
        &ubo,
        HitAction::AudioStop,
    );
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(player_card.x + 212.0, player_card.y + 44.0, 92.0, 36.0),
        if state.player_loop { "Loop: ON" } else { "Loop: OFF" },
        state.player_loop,
        state.hovered == Some(HitAction::AudioToggleLoop),
        &ubo,
        HitAction::AudioToggleLoop,
    );

    let sl_w = (player_card.w - 36.0).max(140.0);
    push_slider(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(player_card.x + 18.0, player_card.y + 114.0, sl_w, 20.0),
        "Volume",
        &format!("{:.0}%", state.player_volume * 100.0),
        state.player_volume,
        &ubo,
        SliderId::AudioVolume,
        &mut state.slider_rects,
    );
    push_slider(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(player_card.x + 18.0, player_card.y + 164.0, sl_w, 20.0),
        "Playback Rate",
        &format!("{:.2}x", state.player_rate),
        (state.player_rate - 0.4) / 1.6,
        &ubo,
        SliderId::AudioRate,
        &mut state.slider_rects,
    );

    // Bottom Right: 8 Synthesized UI SFX Preset Pads
    push_rect_token(&mut scratch.sdf, pad_card, 16.0, TokenId::SurfaceElevated, 1.0);
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Synthesized UI SFX Preset Pads",
        pad_card.x + 18.0,
        pad_card.y + 28.0,
        14.5,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );
    let cols = 4;
    let pw = ((pad_card.w - 36.0 - 24.0) / cols as f32).max(50.0);
    for (i, name) in PRESET_NAMES.iter().enumerate() {
        let col = i % cols;
        let row = i / cols;
        let pr = Rect::new(
            pad_card.x + 18.0 + col as f32 * (pw + 8.0),
            pad_card.y + 48.0 + row as f32 * 56.0,
            pw,
            46.0,
        );
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            pr,
            name,
            false,
            state.hovered == Some(HitAction::PlayPreset(i)),
            &ubo,
            HitAction::PlayPreset(i),
        );
    }
}

// ---------------------------------------------------------------------------
// Screen 4: LaTeX Math Equations & Dynamic Interactive Graphs
// ---------------------------------------------------------------------------

fn build_math_graphs_screen(
    state: &mut DemoState,
    c: Rect,
    ui_face: &FontFace,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    scratch: &mut FrameScratch,
) {
    let ubo = state.theme_ubo;
    let pad = 22.0;
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Structured Math Equations & Dynamic Morphable Graphs",
        c.x + pad,
        c.y + 34.0,
        20.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    // Top: Math Equation Panel
    let eq_card = Rect::new(c.x + pad, c.y + 52.0, c.w - pad * 2.0, 152.0);
    push_rect_token(&mut scratch.sdf, eq_card, 16.0, TokenId::SurfaceElevated, 1.0);

    let eq_names = ["Quadratic", "Gaussian Integral", "Rotation Matrix", "Spring ODE"];
    let mut ex = eq_card.x + 16.0;
    for (i, name) in eq_names.iter().enumerate() {
        let r = Rect::new(ex, eq_card.y + 14.0, 128.0, 30.0);
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            r,
            name,
            state.eq_idx == i,
            state.hovered == Some(HitAction::SelectEquation(i)),
            &ubo,
            HitAction::SelectEquation(i),
        );
        ex += 136.0;
    }

    let fg = ubo.get(TokenId::TextPrimary).to_array();
    let eq_cx = eq_card.cx();
    let eq_cy = eq_card.y + 98.0;
    match state.eq_idx {
        0 => {
            // x = (-b +- sqrt(b^2 - 4ac)) / 2a
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "x  =", eq_cx - 125.0, eq_cy + 6.0, 24.0, fg, TextAlign::Right);
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "-b ± √(b² - 4ac)", eq_cx + 12.0, eq_cy - 10.0, 22.0, fg, TextAlign::Center);
            push_rect_token(&mut scratch.sdf, Rect::new(eq_cx - 105.0, eq_cy + 1.0, 234.0, 2.5), 1.0, TokenId::TextPrimary, 1.0);
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "2a", eq_cx + 12.0, eq_cy + 28.0, 22.0, fg, TextAlign::Center);
        }
        1 => {
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "∫ e^(-x²) dx  =  √π", eq_cx, eq_cy + 8.0, 28.0, fg, TextAlign::Center);
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "-∞ .. +∞", eq_cx - 115.0, eq_cy + 28.0, 13.0, ubo.get(TokenId::TextSecondary).to_array(), TextAlign::Center);
        }
        2 => {
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "R(θ) =", eq_cx - 115.0, eq_cy + 6.0, 24.0, fg, TextAlign::Right);
            push_rect_token(&mut scratch.sdf, Rect::new(eq_cx - 98.0, eq_cy - 34.0, 3.0, 68.0), 1.0, TokenId::TextPrimary, 1.0);
            push_rect_token(&mut scratch.sdf, Rect::new(eq_cx + 120.0, eq_cy - 34.0, 3.0, 68.0), 1.0, TokenId::TextPrimary, 1.0);
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "cos θ    -sin θ", eq_cx + 12.0, eq_cy - 8.0, 21.0, fg, TextAlign::Center);
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "sin θ     cos θ", eq_cx + 12.0, eq_cy + 24.0, 21.0, fg, TextAlign::Center);
        }
        _ => {
            push_text(&mut scratch.glyphs, shaper, atlas, ui_face, "m·x''(t) + c·x'(t) + k·(x(t) - x*) = 0", eq_cx, eq_cy + 8.0, 24.0, fg, TextAlign::Center);
        }
    }

    // Bottom: Dynamic Interactive Graph
    let g_y = eq_card.y + eq_card.h + 18.0;
    let g_card = Rect::new(c.x + pad, g_y, c.w - pad * 2.0, (c.y + c.h - g_y - 20.0).max(200.0));
    push_rect_token(&mut scratch.sdf, g_card, 16.0, TokenId::SurfaceElevated, 1.0);

    let mut gx = g_card.x + 16.0;
    for kind in GraphKind::ALL {
        let r = Rect::new(gx, g_card.y + 14.0, 88.0, 32.0);
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            r,
            kind.label(),
            state.graph_kind == kind,
            state.hovered == Some(HitAction::SelectGraphKind(kind)),
            &ubo,
            HitAction::SelectGraphKind(kind),
        );
        gx += 96.0;
    }
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(g_card.x + g_card.w - 156.0, g_card.y + 14.0, 140.0, 32.0),
        "Randomize Data",
        false,
        state.hovered == Some(HitAction::RandomizeGraph),
        &ubo,
        HitAction::RandomizeGraph,
    );

    let plot = Rect::new(
        g_card.x + 56.0,
        g_card.y + 64.0,
        (g_card.w - 80.0).max(140.0),
        (g_card.h - 104.0).max(96.0),
    );
    push_rect_token(&mut scratch.sdf, plot, 10.0, TokenId::SurfaceSunken, 0.7);

    let y_top = plot.y + 14.0;
    let y_bot = plot.y + plot.h - 14.0;
    let y_span = (y_bot - y_top).max(20.0);

    // Visible Y/X Scale, Gridlines & Tick Labels for Bar / Line / Scatter
    if state.graph_kind != GraphKind::Network {
        for tick in [0.0f32, 25.0, 50.0, 75.0, 100.0] {
            let ty = y_bot - (tick / 100.0) * y_span;
            push_rect_token(
                &mut scratch.sdf,
                Rect::new(plot.x + 1.0, ty - 0.5, plot.w - 2.0, 1.0),
                0.0,
                TokenId::BorderSubtle,
                0.55,
            );
            push_text(
                &mut scratch.glyphs,
                shaper,
                atlas,
                ui_face,
                &format!("{tick:.0}"),
                plot.x - 10.0,
                ty + 4.0,
                11.0,
                ubo.get(TokenId::TextSecondary).to_array(),
                TextAlign::Right,
            );
        }
        // Y-axis & X-axis lines
        push_rect_token(
            &mut scratch.sdf,
            Rect::new(plot.x, y_top, 1.8, y_span),
            0.0,
            TokenId::BorderStrong,
            0.9,
        );
        push_rect_token(
            &mut scratch.sdf,
            Rect::new(plot.x, y_bot, plot.w, 1.8),
            0.0,
            TokenId::BorderStrong,
            0.9,
        );
    }

    let mut pts = [[0.0f32; 2]; 6];
    for i in 0..6 {
        let v = state.graph_springs[i].value.clamp(0.0, 100.0);
        let px = if state.graph_kind == GraphKind::Network {
            let ang = (i as f32 / 6.0) * TAU + state.elapsed * 0.12;
            plot.cx() + ang.cos() * plot.w * 0.34
        } else {
            plot.x + ((i as f32 + 0.5) / 6.0) * plot.w
        };
        let py = if state.graph_kind == GraphKind::Network {
            let ang = (i as f32 / 6.0) * TAU + state.elapsed * 0.12;
            plot.cy() + ang.sin() * plot.h * 0.36
        } else {
            y_bot - (v / 100.0) * y_span
        };
        pts[i] = [px, py];
        if state.graph_kind != GraphKind::Network {
            push_text(
                &mut scratch.glyphs,
                shaper,
                atlas,
                ui_face,
                &format!("T{}", i + 1),
                px,
                plot.y + plot.h + 16.0,
                11.0,
                ubo.get(TokenId::TextSecondary).to_array(),
                TextAlign::Center,
            );
        }
    }

    // Draw connecting edges for Line or Network mode
    if matches!(state.graph_kind, GraphKind::Line | GraphKind::Network) {
        let edge_count = if state.graph_kind == GraphKind::Network { 6 } else { 5 };
        for i in 0..edge_count {
            let a = pts[i];
            let b = pts[(i + 1) % 6];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = (dx * dx + dy * dy).sqrt().max(2.0);
            let ang = dy.atan2(dx);
            push_shape_color(
                &mut scratch.sdf,
                Rect::new((a[0] + b[0]) * 0.5 - len * 0.5, (a[1] + b[1]) * 0.5 - 2.0, len, 4.0),
                ShapeKind::Capsule,
                0.0,
                0.0,
                ang,
                ubo.get(TokenId::AccentHover),
            );
        }
    }

    for i in 0..6 {
        let selected = state.graph_selected == Some(i);
        let tok = if selected { TokenId::Success } else { TokenId::AccentPrimary };
        let v = state.graph_springs[i].value.clamp(0.0, 100.0);
        let hit_r = if state.graph_kind == GraphKind::Bar {
            let bw = (plot.w / 6.0 * 0.58).max(20.0);
            let bh = ((v / 100.0) * y_span).max(6.0);
            let br = Rect::new(pts[i][0] - bw * 0.5, y_bot - bh, bw, bh);
            push_rect_token(&mut scratch.sdf, br, 6.0, tok, 1.0);
            br
        } else {
            let d = if state.graph_kind == GraphKind::Network { 34.0 } else { 18.0 };
            let mr = Rect::new(pts[i][0] - d * 0.5, pts[i][1] - d * 0.5, d, d);
            push_shape_color(&mut scratch.sdf, mr, ShapeKind::Circle, 0.0, 0.0, 0.0, ubo.get(tok));
            mr
        };
        push_text(
            &mut scratch.glyphs,
            shaper,
            atlas,
            ui_face,
            &format!("{:.0}", v),
            pts[i][0],
            hit_r.y - 6.0,
            11.5,
            ubo.get(TokenId::TextSecondary).to_array(),
            TextAlign::Center,
        );
        scratch.hits.push(HitTarget {
            rect: hit_r,
            action: HitAction::ClickGraphItem(i),
            _layer: 1,
        });
    }
}

// ---------------------------------------------------------------------------
// Screen 5: Editable Table & Live Global/Scoped Theme Studio
// ---------------------------------------------------------------------------

fn build_table_theme_screen(
    state: &mut DemoState,
    c: Rect,
    ui_face: &FontFace,
    shaper: &mut TextShaper,
    atlas: &mut MsdfAtlas,
    scratch: &mut FrameScratch,
) {
    let ubo = state.theme_ubo;
    let pad = 22.0;
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Dynamic Editable Table & Live Global / Scoped OKLCH Theme Studio",
        c.x + pad,
        c.y + 34.0,
        20.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    // Top: Editable Table
    let tbl_card = Rect::new(c.x + pad, c.y + 52.0, c.w - pad * 2.0, 260.0);
    push_rect_token(&mut scratch.sdf, tbl_card, 16.0, TokenId::SurfaceElevated, 1.0);

    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(tbl_card.x + 14.0, tbl_card.y + 12.0, 108.0, 30.0),
        "+ Add Row",
        true,
        state.hovered == Some(HitAction::TableAddRow),
        &ubo,
        HitAction::TableAddRow,
    );
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(tbl_card.x + 130.0, tbl_card.y + 12.0, 120.0, 30.0),
        "- Remove Row",
        false,
        state.hovered == Some(HitAction::TableRemoveRow),
        &ubo,
        HitAction::TableRemoveRow,
    );
    let total_rows = state.table_rows.len();
    let vis_cap = 5usize;
    let max_scroll = total_rows.saturating_sub(vis_cap);
    state.table_scroll = state.table_scroll.min(max_scroll);
    let start_row = state.table_scroll;
    let end_row = (start_row + vis_cap).min(total_rows);

    let scroll_up_r = Rect::new(tbl_card.x + tbl_card.w - 102.0, tbl_card.y + 12.0, 40.0, 30.0);
    let scroll_dn_r = Rect::new(tbl_card.x + tbl_card.w - 56.0, tbl_card.y + 12.0, 40.0, 30.0);
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        scroll_up_r,
        "^",
        false,
        state.hovered == Some(HitAction::TableScroll(-1)),
        &ubo,
        HitAction::TableScroll(-1),
    );
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        scroll_dn_r,
        "v",
        false,
        state.hovered == Some(HitAction::TableScroll(1)),
        &ubo,
        HitAction::TableScroll(1),
    );
    let range_txt = if total_rows == 0 {
        String::from("0 rows")
    } else {
        format!("Rows {}-{end_row} of {total_rows}  |  Scroll wheel or ^/v", start_row + 1)
    };
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        &range_txt,
        tbl_card.x + 266.0,
        tbl_card.y + 31.0,
        12.5,
        ubo.get(TokenId::TextMuted).to_array(),
        TextAlign::Left,
    );

    let cols = ["Pipeline Pass", "FPS", "VRAM (MB)", "Status"];
    let col_fracs = [0.34, 0.20, 0.22, 0.24];
    let sb_pad = if total_rows > vis_cap { 16.0 } else { 0.0 };
    let inner_w = tbl_card.w - 28.0 - sb_pad;
    let hdr_y = tbl_card.y + 52.0;
    let mut cx_cur = tbl_card.x + 14.0;
    let mut col_xs = [0.0f32; 4];
    let mut col_ws = [0.0f32; 4];
    for i in 0..4 {
        let cw = inner_w * col_fracs[i];
        col_xs[i] = cx_cur;
        col_ws[i] = cw - 4.0;
        let hr = Rect::new(cx_cur, hdr_y, cw - 4.0, 32.0);
        let arrow = if state.table_sort_col == Some(i) {
            if state.table_sort_desc { " v" } else { " ^" }
        } else {
            ""
        };
        push_button(
            scratch,
            shaper,
            atlas,
            ui_face,
            hr,
            &format!("{}{arrow}", cols[i]),
            state.table_sort_col == Some(i),
            state.hovered == Some(HitAction::TableSort(i)),
            &ubo,
            HitAction::TableSort(i),
        );
        cx_cur += cw;
    }

    for (vis_idx, row) in state.table_rows[start_row..end_row].iter().enumerate() {
        let r_idx = start_row + vis_idx;
        let ry = hdr_y + 36.0 + vis_idx as f32 * 33.0;
        let vals = [
            row.name.clone(),
            format!("{:.1}", row.fps),
            format!("{:.1}", row.memory_mb),
            row.status.clone(),
        ];
        for c_idx in 0..4 {
            let cr = Rect::new(col_xs[c_idx], ry, col_ws[c_idx], 29.0);
            let editing = state.table_editing == Some((r_idx, c_idx));
            let tok = if editing {
                TokenId::AccentSubtle
            } else if r_idx % 2 == 0 {
                TokenId::SurfacePrimary
            } else {
                TokenId::SurfaceSunken
            };
            push_rect_token(&mut scratch.sdf, cr, 5.0, tok, 1.0);
            let disp = if editing {
                format!("{}|", state.table_edit_buf)
            } else {
                vals[c_idx].clone()
            };
            push_text(
                &mut scratch.glyphs,
                shaper,
                atlas,
                ui_face,
                &disp,
                cr.x + 10.0,
                cr.cy() + 5.0,
                13.0,
                ubo.get(TokenId::TextPrimary).to_array(),
                TextAlign::Left,
            );
            scratch.hits.push(HitTarget {
                rect: cr,
                action: HitAction::TableEditCell(r_idx, c_idx),
                _layer: 1,
            });
        }
    }

    // Visual scrollbar track & proportional thumb when rows exceed viewport
    if total_rows > vis_cap {
        let track_y = hdr_y + 36.0;
        let track_h = vis_cap as f32 * 33.0 - 4.0;
        let track_r = Rect::new(tbl_card.x + tbl_card.w - 20.0, track_y, 8.0, track_h);
        push_rect_token(&mut scratch.sdf, track_r, 4.0, TokenId::SurfaceSunken, 1.0);
        let thumb_h = (track_h * (vis_cap as f32 / total_rows as f32)).max(24.0);
        let frac = if max_scroll > 0 {
            state.table_scroll as f32 / max_scroll as f32
        } else {
            0.0
        };
        let thumb_y = track_y + frac * (track_h - thumb_h);
        push_rect_token(
            &mut scratch.sdf,
            Rect::new(track_r.x, thumb_y, track_r.w, thumb_h),
            4.0,
            TokenId::AccentPrimary,
            1.0,
        );
    }

    // Bottom: Editable Global Theme + Scoped Per-Object Theme Card (stack vertically on narrow viewports)
    let th_y = tbl_card.y + tbl_card.h + 18.0;
    let stacked = c.w < 740.0;
    let (global_card, scoped_card) = if stacked {
        let cw = c.w - pad * 2.0;
        let g_c = Rect::new(c.x + pad, th_y, cw, 224.0);
        let s_c = Rect::new(c.x + pad, g_c.y + g_c.h + 16.0, cw, 132.0);
        let needed_h = (s_c.y + s_c.h + 24.0) - c.y;
        state.content_max_scroll = (needed_h - c.h).max(0.0);
        (g_c, s_c)
    } else {
        let th_h = (c.y + c.h - th_y - 20.0).max(210.0);
        let g_c = Rect::new(c.x + pad, th_y, (c.w - pad * 3.0) * 0.62, th_h);
        let s_c = Rect::new(
            g_c.x + g_c.w + pad,
            th_y,
            (c.w - pad * 3.0) * 0.38,
            th_h,
        );
        (g_c, s_c)
    };

    push_rect_token(&mut scratch.sdf, global_card, 16.0, TokenId::SurfaceElevated, 1.0);
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Live Global Theme Editor (4KB GPU ThemeUbo)",
        global_card.x + 16.0,
        global_card.y + 26.0,
        14.0,
        ubo.get(TokenId::TextPrimary).to_array(),
        TextAlign::Left,
    );

    let sl_w = (global_card.w - 32.0).max(160.0);
    push_slider(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(global_card.x + 16.0, global_card.y + 58.0, sl_w, 18.0),
        "Accent Hue (OKLCH)",
        &format!("{:.0} deg", state.theme_hue),
        state.theme_hue / 360.0,
        &ubo,
        SliderId::ThemeHue,
        &mut state.slider_rects,
    );
    push_slider(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(global_card.x + 16.0, global_card.y + 98.0, sl_w, 18.0),
        "Accent Chroma",
        &format!("{:.3}", state.theme_chroma),
        state.theme_chroma / 0.28,
        &ubo,
        SliderId::ThemeChroma,
        &mut state.slider_rects,
    );
    push_slider(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(global_card.x + 16.0, global_card.y + 138.0, sl_w, 18.0),
        "Accent Lightness",
        &format!("{:.2}", state.theme_lightness),
        (state.theme_lightness - 0.25) / 0.65,
        &ubo,
        SliderId::ThemeLightness,
        &mut state.slider_rects,
    );
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(global_card.x + 16.0, global_card.y + global_card.h - 42.0, 174.0, 32.0),
        "APCA Auto-Contrast",
        true,
        state.hovered == Some(HitAction::ThemeAutoContrast),
        &ubo,
        HitAction::ThemeAutoContrast,
    );
    push_button(
        scratch,
        shaper,
        atlas,
        ui_face,
        Rect::new(global_card.x + 200.0, global_card.y + global_card.h - 42.0, 104.0, 32.0),
        "Reset",
        false,
        state.hovered == Some(HitAction::ThemeReset),
        &ubo,
        HitAction::ThemeReset,
    );

    // Scoped Per-Object Theme Preview Card (independent of global ThemeUbo!)
    let (sc_bg, sc_acc, sc_fg, sc_name) = match state.scoped_theme_idx {
        1 => (
            Oklch::new(0.95, 0.025, 70.0, 1.0).to_oklab(),
            Oklch::new(0.58, 0.19, 32.0, 1.0).to_oklab(),
            Oklch::new(0.18, 0.02, 70.0, 1.0).to_oklab(),
            "Warm Paper",
        ),
        2 => (
            Oklch::new(0.16, 0.04, 165.0, 1.0).to_oklab(),
            Oklch::new(0.74, 0.17, 155.0, 1.0).to_oklab(),
            Oklch::new(0.95, 0.02, 165.0, 1.0).to_oklab(),
            "Emerald Dark",
        ),
        _ => (
            Oklch::new(0.19, 0.05, 315.0, 1.0).to_oklab(),
            Oklch::new(0.68, 0.21, 330.0, 1.0).to_oklab(),
            Oklch::new(0.96, 0.01, 315.0, 1.0).to_oklab(),
            "Neon Orchid",
        ),
    };
    push_shape_color(
        &mut scratch.sdf,
        scoped_card,
        ShapeKind::RoundedRect,
        16.0,
        0.0,
        0.0,
        sc_bg,
    );
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        &format!("Scoped Object Theme: {sc_name}"),
        scoped_card.cx(),
        scoped_card.y + 32.0,
        13.5,
        sc_fg.to_array(),
        TextAlign::Center,
    );
    let sc_pill = Rect::new(scoped_card.cx() - 88.0, scoped_card.cy() - 8.0, 176.0, 42.0);
    push_shape_color(&mut scratch.sdf, sc_pill, ShapeKind::Capsule, 0.0, 0.0, 0.0, sc_acc);
    push_text(
        &mut scratch.glyphs,
        shaper,
        atlas,
        ui_face,
        "Cycle Scoped Style",
        sc_pill.cx(),
        sc_pill.cy() + 5.0,
        13.5,
        Oklab::new(0.98, 0.0, 0.0, 1.0).to_array(),
        TextAlign::Center,
    );
    scratch.hits.push(HitTarget {
        rect: sc_pill,
        action: HitAction::ScopedThemeCycle,
        _layer: 1,
    });
}

// ---------------------------------------------------------------------------
// GPU Upload & Render Pass Composition (BG Video -> SDF/Image -> Node Video -> MSDF)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn encode_frame(
    renderer: &mut MorphRenderer,
    video_pipeline: &mut VideoNv12Pipeline,
    msdf_pipeline: &mut MsdfPipeline,
    atlas: &MsdfAtlas,
    last_atlas_gen: &mut u64,
    nv12: &Nv12Frame,
    scratch: &FrameScratch,
    ubo: &ThemeUbo,
    width: f32,
    height: f32,
    elapsed: f32,
    has_bg_video: bool,
    target_view: &wgpu::TextureView,
    format: wgpu::TextureFormat,
) {
    let device = &renderer.context.device;
    let queue = &renderer.context.queue;

    renderer.sdf_pipeline.upload_theme(queue, ubo);
    let sdf_uniforms = FrameUniforms {
        viewport: [width, height, 1.0, elapsed],
        camera: [0.0, 0.0, 1.0, 0.0],
        focus_color: ubo.get(TokenId::FocusRing).to_array(),
        counts: [scratch.sdf.len() as u32, 64, 0, 0],
    };
    renderer
        .sdf_pipeline
        .upload_frame(device, queue, &sdf_uniforms, &scratch.sdf);

    let total_video = scratch.video.len() as u32;
    if total_video > 0 {
        video_pipeline.ensure_video_size(device, nv12.width, nv12.height);
        video_pipeline.upload_nv12_strided(
            queue,
            nv12.width,
            nv12.height,
            nv12.y_stride,
            &nv12.y_plane,
            nv12.uv_stride,
            &nv12.uv_plane,
        );
        video_pipeline.upload_theme(queue, ubo);
        let v_uniforms = FrameUniforms {
            viewport: [width, height, 1.0, elapsed],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: ubo.get(TokenId::FocusRing).to_array(),
            counts: [total_video, 64, 0, 0],
        };
        video_pipeline.upload_instances(device, queue, &v_uniforms, &scratch.video);
    }

    if !scratch.glyphs.is_empty() {
        if atlas.generation() != *last_atlas_gen {
            msdf_pipeline.upload_atlas(
                device,
                queue,
                atlas.width(),
                atlas.height(),
                atlas.rgba8_pixels(),
            );
            *last_atlas_gen = atlas.generation();
        }
        let glyphs: &[MsdfGlyphInstance] = bytemuck::cast_slice(&scratch.glyphs);
        let t_uniforms = FrameUniforms {
            viewport: [width, height, 1.0, elapsed],
            camera: [0.0, 0.0, 1.0, 0.0],
            focus_color: ubo.get(TokenId::FocusRing).to_array(),
            counts: [glyphs.len() as u32, 64, 0, 0],
        };
        msdf_pipeline.upload_frame(device, queue, &t_uniforms, glyphs);
    }

    let clear = wgpu::Color::TRANSPARENT;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("rich_media_demo_frame"),
    });

    let mut cleared = false;
    if has_bg_video && total_video > 0 {
        video_pipeline.record_render_pass_range(
            device,
            &mut encoder,
            target_view,
            Some(clear),
            format,
            0..1,
        );
        cleared = true;
    }

    renderer.sdf_pipeline.record_pass_range(
        device,
        &mut encoder,
        target_view,
        if cleared { None } else { Some(clear) },
        format,
        0..scratch.sdf.len() as u32,
    );

    let fg_vid_start = u32::from(has_bg_video);
    if fg_vid_start < total_video {
        video_pipeline.record_render_pass_range(
            device,
            &mut encoder,
            target_view,
            None,
            format,
            fg_vid_start..total_video,
        );
    }

    if !scratch.glyphs.is_empty() {
        msdf_pipeline.record_pass(
            device,
            &mut encoder,
            target_view,
            None,
            format,
            scratch.glyphs.len() as u32,
        );
    }

    queue.submit(Some(encoder.finish()));
}

fn upload_rgba_texture(renderer: &mut MorphRenderer, img: &DecodedImage) -> wgpu::Texture {
    let tex = renderer.context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rich_media_demo_rgba"),
        size: wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    renderer.context.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &img.rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(img.width * 4),
            rows_per_image: Some(img.height),
        },
        wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    renderer
        .sdf_pipeline
        .set_atlas_view(&renderer.context.device, view);
    tex
}

// ---------------------------------------------------------------------------
// CLI & Capture Mode
// ---------------------------------------------------------------------------

struct Cli {
    framed: bool,
    smoke_frames: Option<u32>,
    capture_dir: Option<PathBuf>,
}

fn parse_cli() -> Cli {
    let mut cli = Cli {
        framed: false,
        smoke_frames: None,
        capture_dir: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--framed" => cli.framed = true,
            "--smoke-frames" => {
                if let Some(v) = args.next() {
                    cli.smoke_frames = v.parse().ok();
                }
            }
            "--capture-dir" => {
                if let Some(v) = args.next() {
                    cli.capture_dir = Some(PathBuf::from(v));
                }
            }
            _ => {}
        }
    }
    cli
}

fn run_capture_mode(dir: &PathBuf) {
    std::fs::create_dir_all(dir).expect("create capture dir");
    let width = 1280u32;
    let height = 760u32;
    let ctx = GpuContext::new_headless(width, height).expect("headless GPU");
    let format = OffscreenTarget::FORMAT;
    let mut renderer = MorphRenderer::from_context(ctx, format);
    let image = generate_aurora_image(512, 320);
    let _tex = upload_rgba_texture(&mut renderer, &image);

    let mut video_pipeline = VideoNv12Pipeline::new(
        &renderer.context.device,
        &renderer.context.queue,
        640,
        360,
        format,
    );
    let mut vid_stream = Synthetic4kNv12Stream::with_dimensions(640, 360, 60);
    let _ = vid_stream.next_frame();

    let mut font_registry = FontRegistry::discover_system();
    let ui_face = font_registry
        .load("Segoe UI", false, false)
        .expect("system UI font");
    let mut shaper = TextShaper::new();
    let mut atlas = MsdfAtlas::new(1024, 1024, MsdfConfig::default());
    let mut msdf_pipeline = MsdfPipeline::new(
        &renderer.context.device,
        &renderer.context.queue,
        4096,
        format,
    );
    let mut last_atlas_gen = u64::MAX;

    let mut state = DemoState::new(true, &mut font_registry);
    let mut scratch = FrameScratch::new();

    let shots = [
        (Screen::Typography, BgProjection::None, "01_typography.png"),
        (Screen::MediaMorph, BgProjection::Image, "02_media_morph_bg_image.png"),
        (Screen::AudioLab, BgProjection::None, "03_audio_sync_lab.png"),
        (Screen::MathGraphs, BgProjection::None, "04_math_graphs.png"),
        (Screen::TableTheme, BgProjection::Video, "05_table_theme_bg_video.png"),
    ];
    for (scr, bg, name) in shots {
        state.screen = scr;
        state.bg_projection = bg;
        if scr == Screen::MathGraphs {
            state.graph_kind = GraphKind::Line;
        }
        state.step(0.05);
        let nv12 = vid_stream.next_frame();
        build_frame(
            &mut state,
            width as f32,
            height as f32,
            &image,
            &mut font_registry,
            &ui_face,
            &mut shaper,
            &mut atlas,
            &mut scratch,
        );
        let view = renderer
            .context
            .offscreen
            .as_ref()
            .expect("offscreen")
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        encode_frame(
            &mut renderer,
            &mut video_pipeline,
            &mut msdf_pipeline,
            &atlas,
            &mut last_atlas_gen,
            nv12,
            &scratch,
            &state.theme_ubo,
            width as f32,
            height as f32,
            state.elapsed,
            state.bg_projection == BgProjection::Video
                && state.window_shape != WindowShapeMode::FloatingIslands,
            &view,
            format,
        );
        let path = dir.join(name);
        renderer.save_offscreen_png(&path).expect("save png");
        println!("Saved {}", path.display());
    }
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
    let mut width = 1320u32;
    let mut height = 780u32;
    let start_frameless = !cli.framed;

    let mut window = Win32Window::create(WindowConfig {
        title: String::from("MorphCore Rich Media Studio Demo"),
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
    .expect("create Win32 window");
    window.set_min_size(580, 520);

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
            GpuContext::new_with_surface(target, width, height).expect("init wgpu surface");
        let fmt = surface.config.format;
        (MorphRenderer::from_context(ctx, fmt), surface)
    };
    let surface_format = gpu_surface.config.format;

    let image = generate_aurora_image(512, 320);
    let _rgba_tex = upload_rgba_texture(&mut renderer, &image);

    let mut video_pipeline = VideoNv12Pipeline::new(
        &renderer.context.device,
        &renderer.context.queue,
        640,
        360,
        surface_format,
    );
    let mut vid_stream = Synthetic4kNv12Stream::with_dimensions(640, 360, 60);
    let _ = vid_stream.next_frame();

    let mut font_registry = FontRegistry::discover_system();
    let ui_face = font_registry
        .load("Segoe UI", false, false)
        .expect("system font");
    let mut shaper = TextShaper::new();
    let mut atlas = MsdfAtlas::new(1024, 1024, MsdfConfig::default());
    let mut msdf_pipeline = MsdfPipeline::new(
        &renderer.context.device,
        &renderer.context.queue,
        4096,
        surface_format,
    );
    let mut last_atlas_gen = u64::MAX;

    let mut state = DemoState::new(start_frameless, &mut font_registry);
    let mut scratch = FrameScratch::new();
    let mut region_cache = WindowRegionCache::new();
    let mut events = Vec::with_capacity(64);

    let mut last_frame = Instant::now();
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
                    gpu_surface.resize(&renderer.context.device, width, height);
                    region_cache.invalidate();
                }
                PlatformEvent::PointerMoved { x, y } => {
                    state.pointer = [x, y];
                    if let Some(sid) = state.dragging_slider {
                        state.update_slider(sid, x);
                    } else {
                        state.hovered = scratch
                            .hits
                            .iter()
                            .rev()
                            .find(|h| h.rect.contains(x, y))
                            .map(|h| h.action);
                        let cursor = if let Some(el) = scratch.chrome.hit_test(x, y) {
                            el.role.cursor()
                        } else if matches!(
                            state.hovered,
                            Some(HitAction::FocusTextField | HitAction::TableEditCell(_, _))
                        ) {
                            WindowCursor::IBeam
                        } else if state.hovered.is_some() {
                            WindowCursor::Hand
                        } else {
                            WindowCursor::Arrow
                        };
                        window.set_cursor(cursor);
                    }
                }
                PlatformEvent::PointerDown { x, y, button: 0 } => {
                    state.pointer = [x, y];
                    if let Some(el) = scratch.chrome.hit_test(x, y)
                        && matches!(el.role, WindowControlRole::Resize(_))
                    {
                        let _ = window.execute_control_role(el.role);
                        continue;
                    }
                    if let Some(hit) = scratch.hits.iter().rev().find(|h| h.rect.contains(x, y)) {
                        let action = hit.action;
                        if !matches!(action, HitAction::FocusTextField) {
                            state.textfield_focused = false;
                        }
                        if !matches!(action, HitAction::TableEditCell(_, _)) {
                            state.commit_table_edit();
                        }
                        if state.handle_action(action, Some(&mut window)) {
                            quit = true;
                        }
                    } else {
                        state.textfield_focused = false;
                        state.commit_table_edit();
                    }
                }
                PlatformEvent::PointerUp { button: 0, .. } => {
                    state.dragging_slider = None;
                }
                PlatformEvent::MouseWheel { delta, .. } => {
                    if state.screen == Screen::TableTheme && state.table_rows.len() > 5 && state.content_max_scroll <= 1.0 {
                        let step = if delta < 0.0 { 1 } else { -1 };
                        state.handle_action(HitAction::TableScroll(step), None);
                    } else if state.content_max_scroll > 1.0 {
                        let step = if delta < 0.0 { 42.0 } else { -42.0 };
                        state.content_scroll =
                            (state.content_scroll + step).clamp(0.0, state.content_max_scroll);
                    } else if state.screen == Screen::TableTheme {
                        let step = if delta < 0.0 { 1 } else { -1 };
                        state.handle_action(HitAction::TableScroll(step), None);
                    }
                }
                PlatformEvent::CharInput(ch) => {
                    if state.textfield_focused && !ch.is_control() {
                        state.textfield.insert_char(ch);
                    } else if state.table_editing.is_some() && !ch.is_control() {
                        state.table_edit_buf.push(ch);
                    }
                }
                PlatformEvent::KeyDown { vk, .. } => {
                    if state.textfield_focused {
                        match vk {
                            0x08 => {
                                state.textfield.backspace();
                            }
                            0x2E => {
                                state.textfield.delete();
                            }
                            0x25 => state.textfield.move_left(false),
                            0x27 => state.textfield.move_right(false),
                            0x24 => state.textfield.move_home(false),
                            0x23 => state.textfield.move_end(false),
                            0x0D | 0x1B => state.textfield_focused = false,
                            _ => {}
                        }
                    } else if state.table_editing.is_some() {
                        match vk {
                            0x08 => {
                                state.table_edit_buf.pop();
                            }
                            0x0D => state.commit_table_edit(),
                            0x1B => state.table_editing = None,
                            _ => {}
                        }
                    } else {
                        match vk {
                            0x1B => quit = true,
                            0x31 => {
                                state.handle_action(HitAction::SelectScreen(Screen::Typography), None);
                            }
                            0x32 => {
                                state.handle_action(HitAction::SelectScreen(Screen::MediaMorph), None);
                            }
                            0x33 => {
                                state.handle_action(HitAction::SelectScreen(Screen::AudioLab), None);
                            }
                            0x34 => {
                                state.handle_action(HitAction::SelectScreen(Screen::MathGraphs), None);
                            }
                            0x35 => {
                                state.handle_action(HitAction::SelectScreen(Screen::TableTheme), None);
                            }
                            0x42 => {
                                state.handle_action(HitAction::ToggleSidebar, None);
                            }
                            0x46 => {
                                state.handle_action(
                                    HitAction::WindowRole(WindowControlRole::ToggleFrameless),
                                    Some(&mut window),
                                );
                            }
                            0x54 => {
                                state.handle_action(HitAction::CycleTheme, None);
                            }
                            0x57 => {
                                state.handle_action(HitAction::CycleWindowShape, None);
                            }
                            _ => {}
                        }
                    }
                }
                PlatformEvent::CloseRequested => quit = true,
                _ => {}
            }
        }
        if quit {
            break;
        }

        state.step(dt);
        if state.bg_projection == BgProjection::Video || state.screen == Screen::MediaMorph {
            let _ = vid_stream.next_frame();
        }

        build_frame(
            &mut state,
            width as f32,
            height as f32,
            &image,
            &mut font_registry,
            &ui_face,
            &mut shaper,
            &mut atlas,
            &mut scratch,
        );

        if state.frameless {
            let entries: Vec<WindowShapeEntry<'_>> = scratch
                .shapes
                .iter()
                .map(|s| match s {
                    OwnedShape::RoundRect(b, r) => WindowShapeEntry::union_round_rect(*b, *r),
                    OwnedShape::Polygon(pts) => WindowShapeEntry::union_polygon(pts),
                    OwnedShape::SubtractEllipse(b) => WindowShapeEntry::subtract_ellipse(*b),
                })
                .collect();
            let _ = region_cache.apply_if_changed(window.hwnd(), &entries);
        } else {
            let _ = reset_window_region(window.hwnd());
            region_cache.invalidate();
        }

        let frame = match gpu_surface.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                gpu_surface.reconfigure(&renderer.context.device);
                continue;
            }
            _ => {
                std::thread::sleep(Duration::from_millis(8));
                continue;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        encode_frame(
            &mut renderer,
            &mut video_pipeline,
            &mut msdf_pipeline,
            &atlas,
            &mut last_atlas_gen,
            vid_stream.current_frame(),
            &scratch,
            &state.theme_ubo,
            width as f32,
            height as f32,
            state.elapsed,
            state.bg_projection == BgProjection::Video
                && state.window_shape != WindowShapeMode::FloatingIslands,
            &view,
            surface_format,
        );
        renderer.context.queue.present(frame);
        total_frames += 1;
    }

    if let Some(limit) = cli.smoke_frames {
        println!(
            "Rich Media Studio smoke test completed cleanly ({total_frames}/{limit} live Win32 frames rendered)."
        );
    }
}
