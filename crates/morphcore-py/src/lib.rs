//! MorphCore Python bindings via PyO3.

use std::path::Path;

use glam::Vec2;
use morphcore_a11y::{A11yBridge, A11yNodeDescriptor, role_from_str};
use morphcore_core::arena::NodeId;
use morphcore_core::cmd::{CmdDecoder, Command};
use morphcore_core::gpu_types::{
    node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind,
};
use morphcore_core::scene::SceneSoA;
use morphcore_core::spring::SpringParams;
use morphcore_events::EventDispatcher;
use morphcore_events::focus::{FocusManager, FocusNode, FocusRect};
use morphcore_events::ring::{
    InputEvent, KeyCode, KeyPhase, Modifiers, PointerButton, PointerPhase,
};
use morphcore_geom::bvh::{BvhEntry, DynamicBvh};
use morphcore_geom::hittest::{
    DEFAULT_ALPHA_EPS, HitElement, HitGeometry, build_element_bvh, hit_test_elements,
};
use morphcore_gpu::MorphRenderer;
use morphcore_gpu::msdf::{MsdfGlyphInstance, MsdfPipeline};
use morphcore_gpu::video_nv12::VideoNv12Pipeline;
use morphcore_layout::units::{UnitContext, parse_length};
use morphcore_media::audio::{
    AudioEngine, DEFAULT_SAMPLE_RATE, SfxId, SfxPlayOptions, VoiceHandle,
};
use morphcore_media::image::{DecodedImage, ImageFit};
use morphcore_media::text::{
    FontRegistry, MsdfAtlas, MsdfConfig, MsdfGlyphQuad, ParagraphOptions, TextAlign, TextShaper,
    layout_paragraph, prepare_paragraph_quads_into,
};
#[cfg(windows)]
use morphcore_media::video::MfVideoDecoder;
use morphcore_media::video::{Nv12Frame, Synthetic4kNv12Stream};
use morphcore_theme::{
    DARK_OKLCH, HIGH_CONTRAST, LIGHT_OKLCH, THEME_TOKEN_COUNT, ThemePalette, ThemeTransition,
    ThemeUbo, TokenId,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};

#[derive(Debug, Clone)]
struct NodeMetaSlot {
    generation: u32,
    alive: bool,
    dense_pos: usize,
    parent: NodeId,
    z_index: i32,
    visible: bool,
    interactive: bool,
    focusable: bool,
    modal_scope: bool,
    tab_index: i32,
    role: String,
    shape_a: ShapeKind,
    shape_b: ShapeKind,
    param0_a: f32,
    param1_a: f32,
    param0_b: f32,
    csg_op: CsgOp,
    smooth_k: f32,
    rotation_rad: f32,
    opacity: f32,
}

impl Default for NodeMetaSlot {
    fn default() -> Self {
        Self {
            generation: 0,
            alive: false,
            dense_pos: 0,
            parent: NodeId::INVALID,
            z_index: 0,
            visible: true,
            interactive: true,
            focusable: false,
            modal_scope: false,
            tab_index: 0,
            role: String::from("generic"),
            shape_a: ShapeKind::Circle,
            shape_b: ShapeKind::Circle,
            param0_a: 0.0,
            param1_a: 0.0,
            param0_b: 0.0,
            csg_op: CsgOp::None,
            smooth_k: 0.0,
            rotation_rad: 0.0,
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct ImageSlot {
    image: DecodedImage,
    atlas_uv: [f32; 4],
}

#[derive(Debug, Clone)]
struct TextOverlayEntry {
    text: String,
    x: f32,
    y: f32,
    font_family: String,
    font_size: f32,
    bold: bool,
    italic: bool,
    color_oklab: [f32; 4],
    max_width: Option<f32>,
    line_height: f32,
    align: TextAlign,
    _layer: u8,
}

#[derive(Debug, Clone)]
enum BackgroundMedia {
    None,
    Image {
        image_id: u32,
        fit: ImageFit,
        opacity: f32,
    },
    Video {
        fit: ImageFit,
        opacity: f32,
    },
}

struct VideoSourceState {
    #[cfg(windows)]
    decoder: Option<MfVideoDecoder>,
    synthetic: Synthetic4kNv12Stream,
    current_frame: Nv12Frame,
    frame_dirty: bool,
}

fn palette_from_id(id: u32) -> &'static ThemePalette {
    match id {
        1 => &LIGHT_OKLCH,
        2 => &HIGH_CONTRAST,
        _ => &DARK_OKLCH,
    }
}

fn parse_theme_arg(theme: &Bound<'_, PyAny>) -> PyResult<(u32, &'static ThemePalette)> {
    if let Ok(id) = theme.extract::<u32>() {
        return Ok((id, palette_from_id(id)));
    }
    if let Ok(name) = theme.extract::<String>() {
        let lower = name.trim().to_ascii_lowercase();
        let id = match lower.as_str() {
            "dark" | "dark_oklch" => 0,
            "light" | "light_oklch" => 1,
            "high_contrast" | "high-contrast" | "hc" => 2,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown theme name: {name}"
                )));
            }
        };
        return Ok((id, palette_from_id(id)));
    }
    Err(PyValueError::new_err(
        "theme must be an int ID or theme name string",
    ))
}

fn parse_align(align: &str) -> TextAlign {
    match align.trim().to_ascii_lowercase().as_str() {
        "center" => TextAlign::Center,
        "right" => TextAlign::Right,
        _ => TextAlign::Left,
    }
}

fn key_name_str(code: KeyCode) -> Option<&'static str> {
    match code {
        KeyCode::Tab => Some("Tab"),
        KeyCode::Enter => Some("Enter"),
        KeyCode::Escape => Some("Escape"),
        KeyCode::Space => Some("Space"),
        KeyCode::Backspace => Some("Backspace"),
        KeyCode::Delete => Some("Delete"),
        KeyCode::Home => Some("Home"),
        KeyCode::End => Some("End"),
        KeyCode::PageUp => Some("PageUp"),
        KeyCode::PageDown => Some("PageDown"),
        KeyCode::ArrowUp => Some("ArrowUp"),
        KeyCode::ArrowDown => Some("ArrowDown"),
        KeyCode::ArrowLeft => Some("ArrowLeft"),
        KeyCode::ArrowRight => Some("ArrowRight"),
        _ => None,
    }
}

fn parse_key_code(key: &str, shift: bool) -> Option<(KeyCode, Modifiers)> {
    let mut mods = if shift {
        Modifiers::SHIFT
    } else {
        Modifiers::NONE
    };
    let trimmed = key.trim();
    let lower = trimmed.to_ascii_lowercase();
    let code = match lower.as_str() {
        "tab" => KeyCode::Tab,
        "shift+tab" => {
            mods.shift = true;
            KeyCode::Tab
        }
        "enter" | "return" => KeyCode::Enter,
        "escape" | "esc" => KeyCode::Escape,
        "space" | " " => KeyCode::Space,
        "backspace" => KeyCode::Backspace,
        "delete" | "del" => KeyCode::Delete,
        "home" => KeyCode::Home,
        "end" => KeyCode::End,
        "pageup" | "page_up" => KeyCode::PageUp,
        "pagedown" | "page_down" => KeyCode::PageDown,
        "arrowup" | "up" => KeyCode::ArrowUp,
        "arrowdown" | "down" => KeyCode::ArrowDown,
        "arrowleft" | "left" => KeyCode::ArrowLeft,
        "arrowright" | "right" => KeyCode::ArrowRight,
        _ => {
            let mut chars = trimmed.chars();
            let ch = chars.next()?;
            if chars.next().is_none() {
                KeyCode::Character(ch)
            } else {
                return None;
            }
        }
    };
    Some((code, mods))
}

#[pyclass(unsendable)]
pub struct Engine {
    scene: SceneSoA,
    renderer: Option<MorphRenderer>,
    theme_transition: ThemeTransition,
    theme_ubo: ThemeUbo,
    focus_manager: FocusManager,
    a11y_bridge: A11yBridge,
    bvh: DynamicBvh,
    bvh_entries_scratch: Vec<BvhEntry>,
    hit_node_ids: Vec<NodeId>,
    bvh_dirty: bool,
    bvh_interactive_only: bool,
    focus_dirty: bool,
    focus_nodes_scratch: Vec<FocusNode>,
    event_dispatcher: EventDispatcher,
    pending_events: Vec<(u64, String)>,
    slots: Vec<NodeMetaSlot>,
    live_ids: Vec<NodeId>,
    render_scratch: Vec<GpuNodeInstance>,
    sdf_instances_scratch: Vec<GpuNodeInstance>,
    video_instances_scratch: Vec<GpuNodeInstance>,
    ancestor_scratch: Vec<NodeId>,
    width: u32,
    height: u32,
    time_sec: f32,

    // Fonts & MSDF Text overlays
    font_registry: FontRegistry,
    text_shaper: TextShaper,
    msdf_atlas: MsdfAtlas,
    msdf_pipeline: Option<MsdfPipeline>,
    msdf_atlas_gen: u64,
    text_entries: Vec<TextOverlayEntry>,
    msdf_quads_scratch: Vec<MsdfGlyphQuad>,

    // Image atlas & Video projection (objects + background)
    image_slots: Vec<ImageSlot>,
    image_atlas_tex: Option<wgpu::Texture>,
    image_atlas_dirty: bool,
    video_pipeline: Option<VideoNv12Pipeline>,
    video_source: Option<VideoSourceState>,
    background_media: BackgroundMedia,

    // Lock-free Audio engine & SFX playback
    audio: AudioEngine,
}

impl Engine {
    fn register_node(&mut self, id: NodeId, parent: NodeId, z_index: i32, visible: bool) {
        let idx = id.index() as usize;
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, NodeMetaSlot::default);
        }
        let dense_pos = self.live_ids.len();
        self.live_ids.push(id);
        self.slots[idx] = NodeMetaSlot {
            generation: id.generation(),
            alive: true,
            dense_pos,
            parent,
            z_index,
            visible,
            interactive: true,
            focusable: false,
            modal_scope: false,
            tab_index: 0,
            role: String::from("generic"),
            shape_a: ShapeKind::Circle,
            shape_b: ShapeKind::Circle,
            param0_a: 0.0,
            param1_a: 0.0,
            param0_b: 0.0,
            csg_op: CsgOp::None,
            smooth_k: 0.0,
            rotation_rad: 0.0,
            opacity: 1.0,
        };
    }

    fn unregister_node(&mut self, id: NodeId) {
        let idx = id.index() as usize;
        let Some(slot) = self.slots.get_mut(idx) else {
            return;
        };
        if !slot.alive || slot.generation != id.generation() {
            return;
        }
        let dense_pos = slot.dense_pos;
        slot.alive = false;
        self.live_ids.swap_remove(dense_pos);
        if dense_pos < self.live_ids.len() {
            let moved_id = self.live_ids[dense_pos];
            if let Some(moved_slot) = self.slots.get_mut(moved_id.index() as usize) {
                moved_slot.dense_pos = dense_pos;
            }
        }
        self.focus_manager.remove_node(id);
        self.event_dispatcher.release_all_captures_for_node(id);
    }

    #[inline]
    fn get_slot(&self, id: NodeId) -> Option<&NodeMetaSlot> {
        let slot = self.slots.get(id.index() as usize)?;
        if slot.alive && slot.generation == id.generation() {
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    fn get_slot_mut(&mut self, id: NodeId) -> Option<&mut NodeMetaSlot> {
        let slot = self.slots.get_mut(id.index() as usize)?;
        if slot.alive && slot.generation == id.generation() {
            Some(slot)
        } else {
            None
        }
    }

    fn apply_theme_internal(&mut self, theme_id: u32, duration_ms: f32) {
        let palette = palette_from_id(theme_id);
        self.scene.set_theme(theme_id, duration_ms);
        self.apply_palette(palette, duration_ms);
    }

    fn apply_palette(&mut self, palette: &ThemePalette, duration_ms: f32) {
        let duration_sec = (duration_ms / 1000.0).max(0.0);
        if duration_sec <= 0.0 {
            self.theme_transition.snap_to(palette);
            palette.write_ubo(&mut self.theme_ubo);
            if let Some(renderer) = &self.renderer {
                renderer.update_theme(&self.theme_ubo);
            }
        } else {
            self.theme_transition.set_target(palette, duration_sec);
        }
    }

    fn update_meta_before_apply(&mut self, cmd: &Command<'_>) {
        match *cmd {
            Command::CreateNode { .. } => {}
            Command::DestroyNode { node } => {
                self.unregister_node(node);
                self.bvh_dirty = true;
                self.focus_dirty = true;
            }
            Command::SetTransform {
                node,
                rotation_rad,
                z_index,
                ..
            } => {
                if let Some(slot) = self.get_slot_mut(node) {
                    slot.rotation_rad = rotation_rad;
                    slot.z_index = z_index;
                }
                self.bvh_dirty = true;
                self.focus_dirty = true;
            }
            Command::SetShape {
                node,
                shape,
                param0,
                param1,
                csg_op,
                smooth_k,
                ..
            } => {
                if let Some(slot) = self.get_slot_mut(node) {
                    slot.shape_a = shape;
                    slot.shape_b = shape;
                    slot.param0_a = param0;
                    slot.param1_a = param1;
                    slot.param0_b = param0;
                    slot.csg_op = csg_op;
                    slot.smooth_k = smooth_k;
                }
                self.bvh_dirty = true;
            }
            Command::SetFill { node, opacity, .. } => {
                if let Some(slot) = self.get_slot_mut(node) {
                    slot.opacity = opacity;
                }
                self.bvh_dirty = true;
            }
            Command::StartMorph {
                node,
                target_shape,
                target_param0,
                ..
            } => {
                let morph_done = self.scene.morph_t(node).unwrap_or(0.0) >= 0.999;
                if let Some(slot) = self.get_slot_mut(node) {
                    if morph_done {
                        slot.shape_a = slot.shape_b;
                        slot.param0_a = slot.param0_b;
                    }
                    slot.shape_b = target_shape;
                    slot.param0_b = target_param0;
                }
                self.bvh_dirty = true;
            }
            Command::StartSpring { .. } | Command::SetLayout { .. } => {
                self.bvh_dirty = true;
                self.focus_dirty = true;
            }
            Command::SetTheme {
                theme_id,
                transition_ms,
            } => {
                let palette = palette_from_id(theme_id);
                self.apply_palette(palette, transition_ms);
            }
            Command::SetAriaLabel { .. } => {}
            Command::SetVisibility { node, visible } => {
                if let Some(slot) = self.get_slot_mut(node) {
                    slot.visible = visible;
                }
                self.bvh_dirty = true;
                self.focus_dirty = true;
            }
            Command::SetParent { node, parent } => {
                if let Some(slot) = self.get_slot_mut(node) {
                    slot.parent = parent;
                }
                self.focus_dirty = true;
            }
            Command::SetNodeTokens { .. } => {}
        }
    }

    fn sync_focus_nodes(&mut self) {
        if !self.focus_dirty {
            return;
        }
        self.focus_nodes_scratch.clear();
        for &id in &self.live_ids {
            let Some(slot) = self.slots.get(id.index() as usize) else {
                continue;
            };
            if !slot.alive || slot.generation != id.generation() {
                continue;
            }
            let parent = {
                let p = self.scene.parent_of(id);
                if p.is_valid() { p } else { slot.parent }
            };
            if slot.modal_scope || !slot.focusable || !slot.visible {
                self.focus_manager.register_container(id, parent);
            }
            if slot.visible && slot.focusable {
                if let Some([cx, cy, hw, hh]) = self.scene.transform(id) {
                    let rect = FocusRect::from_center_size(
                        Vec2::new(cx, cy),
                        Vec2::new(hw * 2.0, hh * 2.0),
                    );
                    self.focus_nodes_scratch.push(
                        FocusNode::new(id, rect)
                            .with_parent(parent)
                            .with_tab_index(slot.tab_index)
                            .with_focusable(true),
                    );
                }
            }
        }
        self.focus_manager
            .set_nodes(self.focus_nodes_scratch.iter().copied());
        self.focus_dirty = false;
    }

    fn hit_test_internal(&mut self, x: f32, y: f32, interactive_only: bool) -> Option<NodeId> {
        let mut elements = Vec::with_capacity(self.live_ids.len());
        self.hit_node_ids.clear();

        for &id in &self.live_ids {
            let Some(slot) = self.slots.get(id.index() as usize) else {
                continue;
            };
            if !slot.alive || slot.generation != id.generation() {
                continue;
            }
            if !slot.visible || slot.opacity <= DEFAULT_ALPHA_EPS {
                continue;
            }
            if interactive_only && !slot.interactive {
                continue;
            }
            let Some([cx, cy, hw, hh]) = self.scene.transform(id) else {
                continue;
            };
            let morph_t = self.scene.morph_t(id).unwrap_or(0.0);
            let elem_idx = self.hit_node_ids.len() as u32;
            self.hit_node_ids.push(id);
            elements.push(HitElement {
                id: elem_idx,
                center: [cx, cy],
                half_size: [hw, hh],
                rotation_rad: slot.rotation_rad,
                z_index: slot.z_index,
                alpha: slot.opacity,
                visible: true,
                geometry: HitGeometry::Sdf {
                    shape_a: slot.shape_a,
                    shape_b: slot.shape_b,
                    param0_a: slot.param0_a,
                    param1_a: slot.param1_a,
                    param0_b: slot.param0_b,
                    morph_t,
                    csg_op: slot.csg_op,
                    smooth_k: slot.smooth_k,
                },
            });
        }

        build_element_bvh(
            &mut self.bvh,
            &elements,
            &mut self.bvh_entries_scratch,
            DEFAULT_ALPHA_EPS,
        );
        self.bvh_dirty = false;
        self.bvh_interactive_only = interactive_only;

        let hit_idx = hit_test_elements(&self.bvh, &elements, [x, y], DEFAULT_ALPHA_EPS)?;
        self.hit_node_ids.get(hit_idx as usize).copied()
    }

    fn build_ancestor_path(&mut self, target: NodeId) {
        self.ancestor_scratch.clear();
        let mut curr = target;
        for _ in 0..256 {
            if !curr.is_valid() {
                break;
            }
            self.ancestor_scratch.push(curr);
            let p = self.scene.parent_of(curr);
            let next = if p.is_valid() {
                p
            } else {
                self.get_slot(curr)
                    .map(|s| s.parent)
                    .unwrap_or(NodeId::INVALID)
            };
            if next == curr {
                break;
            }
            curr = next;
        }
        self.ancestor_scratch.reverse();
    }

    fn build_frame_uniforms(&self, count: u32) -> FrameUniforms {
        FrameUniforms {
            viewport: [self.width as f32, self.height as f32, 1.0, self.time_sec],
            camera: [0.0, 0.0, 1.0, self.scene.theme_mix_t()],
            focus_color: self.theme_ubo.get(TokenId::FocusRing).to_array(),
            counts: [count, 64, 0, 0],
        }
    }

    fn rebuild_image_atlas(&mut self) {
        if !self.image_atlas_dirty || self.image_slots.is_empty() {
            return;
        }
        self.image_atlas_dirty = false;

        // Simple shelf packer into an RGBA8 atlas texture
        let gutter = 2u32;
        let max_w = 2048u32;
        let mut shelf_x = gutter;
        let mut shelf_y = gutter;
        let mut shelf_h = 0u32;
        let mut placements = Vec::with_capacity(self.image_slots.len());

        for slot in &self.image_slots {
            let iw = slot.image.width.min(max_w - gutter * 2);
            let ih = slot.image.height;
            if shelf_x + iw + gutter > max_w {
                shelf_x = gutter;
                shelf_y += shelf_h + gutter;
                shelf_h = 0;
            }
            placements.push((shelf_x, shelf_y, iw, ih));
            shelf_x += iw + gutter;
            shelf_h = shelf_h.max(ih);
        }

        let atlas_w = max_w.min(
            placements
                .iter()
                .map(|(x, _, w, _)| x + w + gutter)
                .max()
                .unwrap_or(16)
                .next_power_of_two()
                .max(16),
        );
        let atlas_h = (shelf_y + shelf_h + gutter).next_power_of_two().max(16);

        for (slot, &(px, py, iw, ih)) in self.image_slots.iter_mut().zip(placements.iter()) {
            slot.atlas_uv = [
                px as f32 / atlas_w as f32,
                py as f32 / atlas_h as f32,
                (px + iw) as f32 / atlas_w as f32,
                (py + ih) as f32 / atlas_h as f32,
            ];
        }

        let Some(renderer) = &mut self.renderer else {
            return;
        };

        let mut pixels = vec![0u8; (atlas_w as usize) * (atlas_h as usize) * 4];
        for (slot, &(px, py, iw, ih)) in self.image_slots.iter().zip(placements.iter()) {
            let copy_w = iw.min(slot.image.width) as usize;
            let copy_h = ih.min(slot.image.height) as usize;
            for row in 0..copy_h {
                let src_off = row * (slot.image.width as usize) * 4;
                let dst_off = ((py as usize + row) * (atlas_w as usize) + px as usize) * 4;
                pixels[dst_off..dst_off + copy_w * 4]
                    .copy_from_slice(&slot.image.rgba8[src_off..src_off + copy_w * 4]);
            }
        }

        let device = &renderer.context.device;
        let queue = &renderer.context.queue;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("morphcore_py_image_atlas"),
            size: wgpu::Extent3d {
                width: atlas_w,
                height: atlas_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        queue.write_texture(
            tex.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas_w * 4),
                rows_per_image: Some(atlas_h),
            },
            wgpu::Extent3d {
                width: atlas_w,
                height: atlas_h,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.sdf_pipeline.set_atlas_view(device, view);
        self.image_atlas_tex = Some(tex);
    }

    fn ensure_video_source_mut(&mut self) -> &mut VideoSourceState {
        if self.video_source.is_none() {
            let synthetic = Synthetic4kNv12Stream::with_dimensions(640, 360, 60);
            let current_frame = synthetic.current_frame().clone();
            self.video_source = Some(VideoSourceState {
                #[cfg(windows)]
                decoder: None,
                synthetic,
                current_frame,
                frame_dirty: true,
            });
        }
        self.video_source.as_mut().unwrap()
    }

    fn advance_video_frame(&mut self) {
        let src = self.ensure_video_source_mut();
        #[cfg(windows)]
        if let Some(ref mut dec) = src.decoder {
            match dec.read_next_frame_into(&mut src.current_frame) {
                Ok(true) => {
                    src.frame_dirty = true;
                    return;
                }
                _ => {
                    // Fall back to deterministic synthetic NV12 frame on EOF or unavailable codec
                    src.decoder = None;
                }
            }
        }
        let next = src.synthetic.next_frame().clone();
        src.current_frame = next;
        src.frame_dirty = true;
    }

    fn prepare_msdf_text_overlays(&mut self) {
        self.msdf_quads_scratch.clear();
        if self.text_entries.is_empty() {
            return;
        }
        let entries = std::mem::take(&mut self.text_entries);
        for entry in &entries {
            let Ok(face) = self
                .font_registry
                .load(&entry.font_family, entry.bold, entry.italic)
            else {
                continue;
            };
            let opts = ParagraphOptions {
                font_size_px: entry.font_size.max(6.0),
                max_width_px: entry.max_width,
                line_height_mul: entry.line_height.max(0.8),
                align: entry.align,
                wrap: entry.max_width.is_some(),
            };
            if let Ok(layout) = layout_paragraph(&mut self.text_shaper, &face, &entry.text, &opts)
            {
                let _ = prepare_paragraph_quads_into(
                    &mut self.msdf_atlas,
                    &face,
                    &layout,
                    [entry.x, entry.y],
                    entry.align,
                    entry.color_oklab,
                    &mut self.msdf_quads_scratch,
                );
            }
        }
        self.text_entries = entries;
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (width=1280, height=720, headless=true, live_audio=false))]
    fn new(width: u32, height: u32, headless: bool, live_audio: bool) -> PyResult<Self> {
        let renderer = if headless {
            Some(
                MorphRenderer::new_headless(width.max(1), height.max(1))
                    .map_err(|e| PyRuntimeError::new_err(format!("GPU init failed: {e}")))?,
            )
        } else {
            None
        };

        let theme_ubo = DARK_OKLCH.to_ubo();
        if let Some(r) = &renderer {
            r.update_theme(&theme_ubo);
        }

        let mut a11y_bridge = A11yBridge::new();
        a11y_bridge.set_viewport(width.max(1) as f32, height.max(1) as f32);

        let audio = if headless && !live_audio {
            AudioEngine::new_headless(DEFAULT_SAMPLE_RATE, 2)
        } else {
            AudioEngine::new().unwrap_or_else(|_| AudioEngine::new_headless(DEFAULT_SAMPLE_RATE, 2))
        };

        Ok(Self {
            scene: SceneSoA::with_capacity(256),
            renderer,
            theme_transition: ThemeTransition::idle(&DARK_OKLCH),
            theme_ubo,
            focus_manager: FocusManager::new(),
            a11y_bridge,
            bvh: DynamicBvh::with_capacity(256),
            bvh_entries_scratch: Vec::with_capacity(256),
            hit_node_ids: Vec::with_capacity(256),
            bvh_dirty: true,
            bvh_interactive_only: false,
            focus_dirty: true,
            focus_nodes_scratch: Vec::with_capacity(256),
            event_dispatcher: EventDispatcher::new(),
            pending_events: Vec::new(),
            slots: Vec::with_capacity(256),
            live_ids: Vec::with_capacity(256),
            render_scratch: Vec::new(),
            sdf_instances_scratch: Vec::with_capacity(256),
            video_instances_scratch: Vec::with_capacity(16),
            ancestor_scratch: Vec::with_capacity(32),
            width: width.max(1),
            height: height.max(1),
            time_sec: 0.0,
            font_registry: FontRegistry::new_lazy_system(),
            text_shaper: TextShaper::new(),
            msdf_atlas: MsdfAtlas::new(1024, 1024, MsdfConfig::default()),
            msdf_pipeline: None,
            msdf_atlas_gen: u64::MAX,
            text_entries: Vec::new(),
            msdf_quads_scratch: Vec::new(),
            image_slots: Vec::new(),
            image_atlas_tex: None,
            image_atlas_dirty: false,
            video_pipeline: None,
            video_source: None,
            background_media: BackgroundMedia::None,
            audio,
        })
    }

    /// Creates `count` scene nodes in batch under `parent_id` (0 = root) and returns their `u64` NodeIds.
    #[pyo3(signature = (count, parent_id=0))]
    fn create_node_batch(&mut self, count: usize, parent_id: u64) -> Vec<u64> {
        let parent = NodeId::from_raw(parent_id);
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            let id = self.scene.create_node(parent);
            self.register_node(id, parent, 0, true);
            ids.push(id.to_raw());
        }
        if count > 0 {
            self.bvh_dirty = true;
            self.focus_dirty = true;
        }
        ids
    }

    /// Sets interactive, focusable, ARIA role, optional aria_label, modal_scope, and tab_index metadata.
    #[pyo3(signature = (node_id, interactive=true, focusable=true, role_str="generic", aria_label=None, modal_scope=false, tab_index=0))]
    fn set_node_meta(
        &mut self,
        node_id: u64,
        interactive: bool,
        focusable: bool,
        role_str: &str,
        aria_label: Option<&str>,
        modal_scope: bool,
        tab_index: i32,
    ) -> PyResult<bool> {
        let nid = NodeId::from_raw(node_id);
        if !self.scene.contains(nid) {
            return Ok(false);
        }
        if let Some(label) = aria_label {
            self.scene.set_aria_label(nid, label);
        }
        if let Some(slot) = self.get_slot_mut(nid) {
            slot.interactive = interactive;
            slot.focusable = focusable;
            slot.modal_scope = modal_scope;
            slot.tab_index = tab_index;
            slot.role.clear();
            slot.role.push_str(role_str);
        }
        self.focus_dirty = true;
        self.bvh_dirty = true;
        Ok(true)
    }

    /// Triggers a theme transition by name ("dark", "light", "high_contrast") or numeric ID over `duration_ms`.
    #[pyo3(signature = (name_or_id, duration_ms=200.0))]
    fn set_theme(&mut self, name_or_id: &Bound<'_, PyAny>, duration_ms: f32) -> PyResult<()> {
        let (theme_id, _) = parse_theme_arg(name_or_id)?;
        self.apply_theme_internal(theme_id, duration_ms);
        Ok(())
    }

    /// Applies an editable custom OKLab token palette onto the 4KB GPU ThemeUbo.
    #[pyo3(signature = (tokens_oklab, duration_ms=200.0))]
    fn set_custom_theme(&mut self, tokens_oklab: Vec<[f32; 4]>, duration_ms: f32) {
        let mut pal = DARK_OKLCH;
        for (i, tok) in tokens_oklab.into_iter().take(THEME_TOKEN_COUNT).enumerate() {
            pal.slots[i] = tok;
        }
        self.apply_palette(&pal, duration_ms);
    }

    /// Runs APCA + WCAG 2.2 `enforce_auto_contrast` on a custom OKLab token list and returns compliant tokens.
    #[pyo3(signature = (tokens_oklab))]
    fn enforce_theme_contrast(&self, tokens_oklab: Vec<[f32; 4]>) -> Vec<[f32; 4]> {
        let mut pal = DARK_OKLCH;
        let count = tokens_oklab.len().min(THEME_TOKEN_COUNT);
        for (i, tok) in tokens_oklab.into_iter().take(count).enumerate() {
            pal.slots[i] = tok;
        }
        pal.enforce_auto_contrast();
        pal.slots[..count.max(23)].to_vec()
    }

    /// Lists all discovered TrueType/OpenType font families installed on the system.
    fn list_fonts(&mut self) -> Vec<String> {
        self.font_registry.list_families()
    }

    /// Registers a custom `.ttf`, `.otf`, or `.ttc` font file for MSDF text rendering.
    fn register_font_file(&mut self, path: &str) -> PyResult<usize> {
        self.font_registry
            .register_file(path)
            .map_err(|e| PyValueError::new_err(format!("register_font_file failed: {e}")))
    }

    /// Measures and wraps a multiline paragraph, returning `(width_px, height_px, [(line_text, width_px, baseline_y), ...])`.
    #[pyo3(signature = (text, font_family="Segoe UI", font_size=16.0, bold=false, italic=false, max_width=None, line_height=1.35, align="left"))]
    #[allow(clippy::too_many_arguments)]
    fn measure_paragraph(
        &mut self,
        text: &str,
        font_family: &str,
        font_size: f32,
        bold: bool,
        italic: bool,
        max_width: Option<f32>,
        line_height: f32,
        align: &str,
    ) -> PyResult<(f32, f32, Vec<(String, f32, f32)>)> {
        let face = self
            .font_registry
            .load(font_family, bold, italic)
            .map_err(|e| PyRuntimeError::new_err(format!("font load failed: {e}")))?;
        let opts = ParagraphOptions {
            font_size_px: font_size.max(6.0),
            max_width_px: max_width,
            line_height_mul: line_height.max(0.8),
            align: parse_align(align),
            wrap: max_width.is_some(),
        };
        let layout = layout_paragraph(&mut self.text_shaper, &face, text, &opts)
            .map_err(|e| PyRuntimeError::new_err(format!("paragraph layout failed: {e}")))?;
        let lines = layout
            .lines
            .iter()
            .map(|l| (l.text.clone(), l.width_px, l.baseline_y))
            .collect();
        Ok((layout.width_px, layout.height_px, lines))
    }

    /// Clears queued MSDF text overlay draw commands for the next frame.
    fn clear_text_overlays(&mut self) {
        self.text_entries.clear();
    }

    /// Queues an MSDF text overlay (single line or wrapped paragraph) at `(x, y)`.
    #[pyo3(signature = (text, x, y, font_family="Segoe UI", font_size=16.0, bold=false, italic=false, color_oklab=[0.96, 0.0, 0.0, 1.0], max_width=None, line_height=1.35, align="left", layer=0))]
    #[allow(clippy::too_many_arguments)]
    fn add_text_overlay(
        &mut self,
        text: &str,
        x: f32,
        y: f32,
        font_family: &str,
        font_size: f32,
        bold: bool,
        italic: bool,
        color_oklab: [f32; 4],
        max_width: Option<f32>,
        line_height: f32,
        align: &str,
        layer: u8,
    ) {
        self.text_entries.push(TextOverlayEntry {
            text: text.to_string(),
            x,
            y,
            font_family: font_family.to_string(),
            font_size,
            bold,
            italic,
            color_oklab,
            max_width,
            line_height,
            align: parse_align(align),
            _layer: layer,
        });
    }

    /// Loads an image file (PNG, JPEG, BMP, GIF, WebP) into the GPU texture atlas.
    /// Returns `(image_id, width, height, atlas_uv_rect)`.
    fn load_image(&mut self, path: &str) -> PyResult<(u32, u32, u32, [f32; 4])> {
        let img = DecodedImage::from_file(path)
            .map_err(|e| PyValueError::new_err(format!("load_image failed: {e}")))?;
        let w = img.width;
        let h = img.height;
        let id = self.image_slots.len() as u32;
        self.image_slots.push(ImageSlot {
            image: img,
            atlas_uv: [0.0, 0.0, 1.0, 1.0],
        });
        self.image_atlas_dirty = true;
        self.rebuild_image_atlas();
        let uv = self.image_slots[id as usize].atlas_uv;
        Ok((id, w, h, uv))
    }

    /// Loads raw RGBA8 pixels into the GPU texture atlas, returning `(image_id, atlas_uv_rect)`.
    fn load_image_rgba(&mut self, width: u32, height: u32, rgba: &[u8]) -> PyResult<(u32, [f32; 4])> {
        let img = DecodedImage::from_rgba8(width, height, rgba.to_vec())
            .map_err(|e| PyValueError::new_err(format!("load_image_rgba failed: {e}")))?;
        let id = self.image_slots.len() as u32;
        self.image_slots.push(ImageSlot {
            image: img,
            atlas_uv: [0.0, 0.0, 1.0, 1.0],
        });
        self.image_atlas_dirty = true;
        self.rebuild_image_atlas();
        let uv = self.image_slots[id as usize].atlas_uv;
        Ok((id, uv))
    }

    /// Computes `[u0, v0, u1, v1]` sub-rect within the image atlas honoring `fit` (`"cover"`, `"contain"`, `"fill"`).
    #[pyo3(signature = (image_id, target_w, target_h, fit="cover"))]
    fn compute_image_uv(
        &self,
        image_id: u32,
        target_w: f32,
        target_h: f32,
        fit: &str,
    ) -> PyResult<[f32; 4]> {
        let slot = self
            .image_slots
            .get(image_id as usize)
            .ok_or_else(|| PyValueError::new_err(format!("invalid image_id: {image_id}")))?;
        let local = slot
            .image
            .compute_uv_rect(target_w, target_h, ImageFit::parse(fit));
        let base = slot.atlas_uv;
        let du = base[2] - base[0];
        let dv = base[3] - base[1];
        Ok([
            base[0] + local[0] * du,
            base[1] + local[1] * dv,
            base[0] + local[2] * du,
            base[1] + local[3] * dv,
        ])
    }

    /// Configures the NV12 video stream source (hardware Media Foundation if available, else synthetic NV12).
    #[pyo3(signature = (path, width=640, height=360))]
    fn set_video_source(&mut self, path: &str, width: u32, height: u32) -> (u32, u32) {
        let w = (width.max(2) / 2) * 2;
        let h = (height.max(2) / 2) * 2;
        let synthetic = Synthetic4kNv12Stream::with_dimensions(w, h, 60);
        let mut out_dims = (w, h);
        #[cfg(windows)]
        let decoder = match MfVideoDecoder::open(path) {
            Ok(d) => {
                out_dims = (d.width(), d.height());
                Some(d)
            }
            Err(_) => None,
        };
        let current_frame = synthetic.current_frame().clone();
        self.video_source = Some(VideoSourceState {
            #[cfg(windows)]
            decoder,
            synthetic,
            current_frame,
            frame_dirty: true,
        });
        out_dims
    }

    /// Configures background image or video projection (`kind`: `"none"`, `"image"`, `"video"`).
    #[pyo3(signature = (kind, media_id=0, path="", fit="cover", opacity=1.0))]
    fn set_background_media(
        &mut self,
        kind: &str,
        media_id: u32,
        path: &str,
        fit: &str,
        opacity: f32,
    ) -> PyResult<()> {
        let parsed_fit = ImageFit::parse(fit);
        let op = opacity.clamp(0.0, 1.0);
        match kind.trim().to_ascii_lowercase().as_str() {
            "none" | "" => {
                self.background_media = BackgroundMedia::None;
            }
            "image" => {
                let img_id = if !path.is_empty() && media_id == u32::MAX {
                    self.load_image(path)?.0
                } else {
                    media_id
                };
                self.background_media = BackgroundMedia::Image {
                    image_id: img_id,
                    fit: parsed_fit,
                    opacity: op,
                };
            }
            "video" => {
                if !path.is_empty() {
                    self.set_video_source(path, 640, 360);
                } else {
                    self.ensure_video_source_mut();
                }
                self.background_media = BackgroundMedia::Video {
                    fit: parsed_fit,
                    opacity: op,
                };
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown background media kind: {other}"
                )));
            }
        }
        Ok(())
    }

    /// Loads a WAV file into the audio engine, returning `(clip_id, duration_sec)`.
    fn load_audio_wav(&self, path: &str) -> PyResult<(u32, f32)> {
        let (id, dur) = self
            .audio
            .register_wav_file(path)
            .map_err(|e| PyValueError::new_err(format!("load_audio_wav failed: {e}")))?;
        Ok((id.0, dur))
    }

    /// Synthesizes and registers a built-in UI audio preset (`click`, `hover`, `whoosh`, `pop`, `chime`, `error`, `toggle`, `morph`).
    fn register_audio_preset(&self, name: &str) -> PyResult<(u32, f32)> {
        let (id, dur) = self
            .audio
            .register_preset(name)
            .ok_or_else(|| PyRuntimeError::new_err("max audio SFX clip slots reached"))?;
        Ok((id.0, dur))
    }

    /// Plays a registered audio clip with full playback controls, returning `voice_id`.
    #[pyo3(signature = (clip_id, volume=1.0, pan=0.0, rate=1.0, looping=false, preserve_pitch=true))]
    fn play_audio_clip(
        &self,
        clip_id: u32,
        volume: f32,
        pan: f32,
        rate: f32,
        looping: bool,
        preserve_pitch: bool,
    ) -> Option<u64> {
        let opts = SfxPlayOptions {
            gain: volume.clamp(0.0, 4.0),
            pan: pan.clamp(-1.0, 1.0),
            pitch: rate.clamp(0.1, 8.0),
            ..Default::default()
        };
        let handle = self
            .audio
            .play_media_clip(SfxId(clip_id), looping, preserve_pitch, opts)?;
        Some(handle.0)
    }

    /// Plays an animation-synced audio clip automatically time-stretched to `duration_sec`.
    #[pyo3(signature = (clip_id, duration_sec, volume=1.0, pan=0.0, preserve_pitch=true))]
    fn play_animation_sfx(
        &self,
        clip_id: u32,
        duration_sec: f32,
        volume: f32,
        pan: f32,
        preserve_pitch: bool,
    ) -> Option<u64> {
        let opts = SfxPlayOptions {
            gain: volume.clamp(0.0, 4.0),
            pan: pan.clamp(-1.0, 1.0),
            ..Default::default()
        };
        let handle =
            self.audio
                .play_sfx_synced(SfxId(clip_id), duration_sec, preserve_pitch, opts)?;
        Some(handle.0)
    }

    /// Dynamically updates a live synced audio voice's remaining duration to match a changing animation.
    fn update_voice_duration(&self, voice_id: u64, remaining_duration_sec: f32) -> bool {
        self.audio
            .update_voice_duration(VoiceHandle(voice_id), remaining_duration_sec)
    }

    fn set_voice_paused(&self, voice_id: u64, paused: bool) -> bool {
        self.audio.set_voice_paused(VoiceHandle(voice_id), paused)
    }

    fn stop_voice(&self, voice_id: u64) -> bool {
        self.audio.stop_voice(VoiceHandle(voice_id))
    }

    fn seek_voice(&self, voice_id: u64, position_sec: f32) -> bool {
        self.audio
            .seek_voice(VoiceHandle(voice_id), position_sec)
    }

    #[pyo3(signature = (voice_id, volume=None, pan=None, rate=None, looping=None))]
    fn set_voice_params(
        &self,
        voice_id: u64,
        volume: Option<f32>,
        pan: Option<f32>,
        rate: Option<f32>,
        looping: Option<bool>,
    ) -> bool {
        self.audio
            .set_voice_params(VoiceHandle(voice_id), volume, pan, rate, looping)
    }

    /// Returns `(active, paused, looping, position_sec, natural_dur, target_dur, playback_rate, preserve_pitch)`.
    fn voice_state(&self, voice_id: u64) -> Option<(bool, bool, bool, f32, f32, f32, f32, bool)> {
        let s = self.audio.voice_telemetry(VoiceHandle(voice_id))?;
        Some((
            s.active,
            s.paused,
            s.looping,
            s.position_sec,
            s.natural_duration_sec,
            s.target_duration_sec,
            s.playback_rate,
            s.preserve_pitch,
        ))
    }

    /// Renders `frame_count` stereo audio frames in headless mode, returning interleaved PCM samples.
    fn render_audio_frames(&self, frame_count: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frame_count * 2);
        self.audio.render_frames(frame_count, Some(&mut out));
        out
    }

    /// Computes `(stiffness, damping, mass)` calibrated to settle in `duration_ms`.
    #[pyo3(signature = (duration_ms, damping_ratio=1.0, mass=1.0))]
    fn spring_for_duration(&self, duration_ms: f32, damping_ratio: f32, mass: f32) -> (f32, f32, f32) {
        let p = SpringParams::from_duration_ms(duration_ms, damping_ratio, mass);
        (p.stiffness, p.damping, p.mass)
    }

    /// Analytically estimates settling time in seconds for `(stiffness, damping, mass)`.
    #[pyo3(signature = (stiffness, damping, mass=1.0))]
    fn spring_settling_sec(&self, stiffness: f32, damping: f32, mass: f32) -> f32 {
        SpringParams::new(stiffness, damping, mass).estimated_settling_sec()
    }

    /// Zero-copy batched binary command buffer flush (`bytes`, `bytearray`, or buffer protocol).
    fn submit_commands(&mut self, buf: &Bound<'_, PyAny>) -> PyResult<usize> {
        let mut apply_slice = |bytes: &[u8]| -> PyResult<usize> {
            let mut count = 0usize;
            for item in CmdDecoder::new(bytes) {
                let cmd =
                    item.map_err(|e| PyValueError::new_err(format!("command decode error: {e}")))?;
                match cmd {
                    Command::CreateNode {
                        node: _,
                        parent,
                        z_index,
                        flags,
                    } => {
                        let id = self.scene.create_node(parent);
                        let visible = (flags & node_flags::VISIBLE) != 0 || flags == 0;
                        self.register_node(id, parent, z_index, visible);
                        self.scene.set_z_index(id, z_index);
                        self.scene.set_visibility(id, visible);
                        self.bvh_dirty = true;
                        self.focus_dirty = true;
                    }
                    _ => {
                        self.update_meta_before_apply(&cmd);
                        self.scene.apply_command(&cmd);
                    }
                }
                count += 1;
            }
            Ok(count)
        };

        if let Ok(py_bytes) = buf.cast::<PyBytes>() {
            return apply_slice(py_bytes.as_bytes());
        }
        if let Ok(py_ba) = buf.cast::<PyByteArray>() {
            // SAFETY: GIL is held and `apply_slice` does not invoke Python callbacks or mutate `py_ba`.
            let slice = unsafe { py_ba.as_bytes() };
            return apply_slice(slice);
        }
        if let Ok(py_buf) = PyBuffer::<u8>::get(buf) {
            if py_buf.is_c_contiguous() {
                // SAFETY: `py_buf` is C-contiguous 1-byte items and GIL is held without mutation.
                let bytes = unsafe {
                    std::slice::from_raw_parts(py_buf.buf_ptr() as *const u8, py_buf.len_bytes())
                };
                return apply_slice(bytes);
            }
            let vec = py_buf.to_vec(buf.py())?;
            return apply_slice(&vec);
        }
        let slice = buf.extract::<&[u8]>()?;
        apply_slice(slice)
    }

    /// Advances all active springs, morphs, theme transitions, and video frames by `dt_sec`.
    #[pyo3(signature = (dt_sec=1.0/120.0))]
    fn step_frame(&mut self, dt_sec: f32) -> PyResult<usize> {
        self.time_sec += dt_sec;
        self.scene.step_frame(dt_sec);

        if !self.theme_transition.is_complete() {
            self.theme_transition.advance(dt_sec, &mut self.theme_ubo);
            if let Some(renderer) = &self.renderer {
                renderer.update_theme(&self.theme_ubo);
            }
        }

        if self.video_source.is_some() {
            self.advance_video_frame();
        }

        if !self.scene.is_empty() {
            self.bvh_dirty = true;
            self.focus_dirty = true;
        }
        Ok(self.scene.len())
    }

    /// Renders background media, SDF nodes, masked NV12 video nodes, and MSDF text overlays to the offscreen target.
    fn render_frame(&mut self) -> PyResult<()> {
        if self.renderer.is_none() {
            return Ok(());
        }
        if self.image_atlas_dirty {
            self.rebuild_image_atlas();
        }
        self.prepare_msdf_text_overlays();

        let focused = self.focus_manager.current_focus();
        let focused_transform = focused.and_then(|fid| self.scene.transform(fid));

        self.render_scratch.clear();
        self.render_scratch
            .extend_from_slice(self.scene.gpu_instances());

        if let Some(target_rect) = focused_transform {
            for inst in &mut self.render_scratch {
                if (inst.pos_size[0] - target_rect[0]).abs() < 1e-4
                    && (inst.pos_size[1] - target_rect[1]).abs() < 1e-4
                    && (inst.pos_size[2] - target_rect[2]).abs() < 1e-4
                    && (inst.pos_size[3] - target_rect[3]).abs() < 1e-4
                {
                    inst.flags[2] |= node_flags::FOCUSED;
                }
            }
        }

        // Partition into SDF / TextureRgba instances vs VideoNv12 instances
        self.sdf_instances_scratch.clear();
        self.video_instances_scratch.clear();

        let vw = self.width as f32;
        let vh = self.height as f32;
        match self.background_media {
            BackgroundMedia::None => {}
            BackgroundMedia::Image {
                image_id,
                fit,
                opacity,
            } => {
                if let Some(slot) = self.image_slots.get(image_id as usize) {
                    let local = slot.image.compute_uv_rect(vw, vh, fit);
                    let base = slot.atlas_uv;
                    let du = base[2] - base[0];
                    let dv = base[3] - base[1];
                    let uv = [
                        base[0] + local[0] * du,
                        base[1] + local[1] * dv,
                        base[0] + local[2] * du,
                        base[1] + local[3] * dv,
                    ];
                    self.sdf_instances_scratch.push(GpuNodeInstance {
                        pos_size: [vw * 0.5, vh * 0.5, vw * 0.5, vh * 0.5],
                        params_a: [0.0; 4],
                        params_b: [0.0; 4],
                        color_a: [1.0, 0.0, 0.0, opacity],
                        color_b: [1.0, 0.0, 0.0, opacity],
                        grad_geom: [-1.0, -1.0, 1.0, 1.0],
                        uv_rect: uv,
                        flags: [
                            GpuNodeInstance::pack_kinds(
                                ShapeKind::RoundedRect,
                                ShapeKind::RoundedRect,
                                FillKind::TextureRgba,
                                CsgOp::None,
                            ),
                            0,
                            node_flags::VISIBLE,
                            0,
                        ],
                    });
                }
            }
            BackgroundMedia::Video { fit, opacity } => {
                let (src_w, src_h) = self
                    .video_source
                    .as_ref()
                    .map(|s| (s.current_frame.width as f32, s.current_frame.height as f32))
                    .unwrap_or((640.0, 360.0));
                let uv = if src_w > 0.0 && src_h > 0.0 && vw > 0.0 && vh > 0.0 {
                    let img_aspect = src_w / src_h;
                    let box_aspect = vw / vh;
                    match fit {
                        ImageFit::Fill => [0.0, 0.0, 1.0, 1.0],
                        ImageFit::Cover => {
                            if (img_aspect - box_aspect).abs() < 1e-4 {
                                [0.0, 0.0, 1.0, 1.0]
                            } else if img_aspect > box_aspect {
                                let frac = (box_aspect / img_aspect).clamp(0.0, 1.0);
                                let pad = 0.5 * (1.0 - frac);
                                [pad, 0.0, 1.0 - pad, 1.0]
                            } else {
                                let frac = (img_aspect / box_aspect).clamp(0.0, 1.0);
                                let pad = 0.5 * (1.0 - frac);
                                [0.0, pad, 1.0, 1.0 - pad]
                            }
                        }
                        ImageFit::Contain => {
                            if (img_aspect - box_aspect).abs() < 1e-4 {
                                [0.0, 0.0, 1.0, 1.0]
                            } else if img_aspect > box_aspect {
                                let scale = img_aspect / box_aspect;
                                let pad = 0.5 * (1.0 - scale);
                                [0.0, pad, 1.0, 1.0 - pad]
                            } else {
                                let scale = box_aspect / img_aspect;
                                let pad = 0.5 * (1.0 - scale);
                                [pad, 0.0, 1.0 - pad, 1.0]
                            }
                        }
                    }
                } else {
                    [0.0, 0.0, 1.0, 1.0]
                };
                self.video_instances_scratch.push(GpuNodeInstance {
                    pos_size: [vw * 0.5, vh * 0.5, vw * 0.5, vh * 0.5],
                    params_a: [0.0; 4],
                    params_b: [0.0; 4],
                    color_a: [1.0, 0.0, 0.0, opacity],
                    color_b: [1.0, 0.0, 0.0, opacity],
                    grad_geom: [0.0, 0.0, 1.0, 1.0],
                    uv_rect: uv,
                    flags: [
                        GpuNodeInstance::pack_kinds(
                            ShapeKind::RoundedRect,
                            ShapeKind::RoundedRect,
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

        for inst in &self.render_scratch {
            let fill_kind = (inst.flags[0] >> 16) & 0xff;
            if fill_kind == FillKind::VideoNv12 as u32 {
                let mut v = *inst;
                // Ensure white tint if color_a was zeroed
                if v.color_a[0] == 0.0 && v.color_a[3] == 0.0 {
                    v.color_a = [1.0, 0.0, 0.0, 1.0];
                }
                self.video_instances_scratch.push(v);
            } else {
                self.sdf_instances_scratch.push(*inst);
            }
        }

        let need_video = !self.video_instances_scratch.is_empty();
        if need_video {
            let _ = self.ensure_video_source_mut();
            let (vid_w, vid_h) = {
                let s = self.video_source.as_ref().unwrap();
                (s.current_frame.width, s.current_frame.height)
            };
            let format = self
                .renderer
                .as_ref()
                .unwrap()
                .context
                .offscreen
                .as_ref()
                .unwrap()
                .format;
            if self.video_pipeline.is_none() {
                let renderer = self.renderer.as_ref().unwrap();
                self.video_pipeline = Some(VideoNv12Pipeline::new(
                    &renderer.context.device,
                    &renderer.context.queue,
                    vid_w,
                    vid_h,
                    format,
                ));
            }
            let renderer = self.renderer.as_ref().unwrap();
            let vp = self.video_pipeline.as_mut().unwrap();
            let src = self.video_source.as_mut().unwrap();
            vp.ensure_video_size(&renderer.context.device, vid_w, vid_h);
            vp.upload_nv12_strided(
                &renderer.context.queue,
                vid_w,
                vid_h,
                src.current_frame.y_stride,
                &src.current_frame.y_plane,
                src.current_frame.uv_stride,
                &src.current_frame.uv_plane,
            );
            vp.upload_theme(&renderer.context.queue, &self.theme_ubo);
            src.frame_dirty = false;
        }

        let need_msdf = !self.msdf_quads_scratch.is_empty();
        if need_msdf {
            let renderer = self.renderer.as_ref().unwrap();
            let format = renderer.context.offscreen.as_ref().unwrap().format;
            if self.msdf_pipeline.is_none() {
                self.msdf_pipeline = Some(MsdfPipeline::new(
                    &renderer.context.device,
                    &renderer.context.queue,
                    1024,
                    format,
                ));
            }
            let mp = self.msdf_pipeline.as_mut().unwrap();
            if self.msdf_atlas.generation() != self.msdf_atlas_gen {
                mp.upload_atlas(
                    &renderer.context.device,
                    &renderer.context.queue,
                    self.msdf_atlas.width(),
                    self.msdf_atlas.height(),
                    self.msdf_atlas.rgba8_pixels(),
                );
                self.msdf_atlas_gen = self.msdf_atlas.generation();
            }
        }

        let sdf_uniforms = self.build_frame_uniforms(self.sdf_instances_scratch.len() as u32);
        let bg = self.theme_ubo.get(TokenId::SurfacePrimary).to_linear_srgb();
        let clear_color = wgpu::Color {
            r: bg.r as f64,
            g: bg.g as f64,
            b: bg.b as f64,
            a: 1.0,
        };

        let renderer = self.renderer.as_mut().unwrap();
        let offscreen = renderer
            .context
            .offscreen
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("missing offscreen target"))?;
        let target_format = offscreen.format;

        renderer.sdf_pipeline.upload_frame(
            &renderer.context.device,
            &renderer.context.queue,
            &sdf_uniforms,
            &self.sdf_instances_scratch,
        );

        let total_video = self.video_instances_scratch.len() as u32;
        if total_video > 0 && let Some(vp) = &mut self.video_pipeline {
            let v_uniforms = FrameUniforms {
                viewport: [vw, vh, 1.0, self.time_sec],
                camera: [0.0, 0.0, 1.0, self.scene.theme_mix_t()],
                focus_color: self.theme_ubo.get(TokenId::FocusRing).to_array(),
                counts: [total_video, 64, 0, 0],
            };
            vp.upload_instances(
                &renderer.context.device,
                &renderer.context.queue,
                &v_uniforms,
                &self.video_instances_scratch,
            );
        }

        let mut encoder =
            renderer
                .context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("morphcore_py_frame"),
                });

        let mut cleared = false;
        // If background is VideoNv12, draw background video first with Clear
        let has_bg_video = matches!(self.background_media, BackgroundMedia::Video { .. });
        if has_bg_video && let Some(vp) = &mut self.video_pipeline {
            vp.record_render_pass_range(
                &renderer.context.device,
                &mut encoder,
                &offscreen.view,
                Some(clear_color),
                target_format,
                0..1,
            );
            cleared = true;
        }

        // Render SDF + Image-projected instances
        renderer.sdf_pipeline.record_pass_range(
            &renderer.context.device,
            &mut encoder,
            &offscreen.view,
            if cleared { None } else { Some(clear_color) },
            target_format,
            0..self.sdf_instances_scratch.len() as u32,
        );
        cleared = true;

        // Render node-level masked VideoNv12 instances
        let node_video_start = u32::from(has_bg_video);
        if node_video_start < total_video
            && let Some(vp) = &mut self.video_pipeline
        {
            vp.record_render_pass_range(
                &renderer.context.device,
                &mut encoder,
                &offscreen.view,
                if cleared { None } else { Some(clear_color) },
                target_format,
                node_video_start..total_video,
            );
        }

        // Render MSDF text overlays on top
        if need_msdf && let Some(mp) = &mut self.msdf_pipeline {
            let msdf_instances: &[MsdfGlyphInstance] =
                bytemuck::cast_slice(&self.msdf_quads_scratch);
            let t_uniforms = FrameUniforms {
                viewport: [vw, vh, 1.0, self.time_sec],
                camera: [0.0, 0.0, 1.0, self.scene.theme_mix_t()],
                focus_color: self.theme_ubo.get(TokenId::FocusRing).to_array(),
                counts: [msdf_instances.len() as u32, 64, 0, 0],
            };
            mp.upload_frame(
                &renderer.context.device,
                &renderer.context.queue,
                &t_uniforms,
                msdf_instances,
            );
            mp.record_pass(
                &renderer.context.device,
                &mut encoder,
                &offscreen.view,
                None,
                target_format,
                msdf_instances.len() as u32,
            );
        }

        renderer.context.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Saves the current offscreen render target to a PNG file.
    fn save_png(&mut self, path: &str) -> PyResult<()> {
        let renderer = self
            .renderer
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("no headless GPU renderer available"))?;
        renderer
            .save_offscreen_png(Path::new(path))
            .map_err(|e| PyRuntimeError::new_err(format!("save_png failed: {e}")))
    }

    /// Renders a frame and saves the offscreen target to a PNG file.
    fn render_to_png(&mut self, path: &str) -> PyResult<()> {
        self.render_frame()?;
        self.save_png(path)
    }

    /// Reads back the current offscreen render target as tight 8-bit RGBA bytes in memory.
    fn read_rgba_bytes<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let renderer = self
            .renderer
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("no headless GPU renderer available"))?;
        let pixels = renderer
            .readback_offscreen_rgba()
            .map_err(|e| PyRuntimeError::new_err(format!("read_rgba_bytes failed: {e}")))?;
        Ok(pyo3::types::PyBytes::new(py, pixels))
    }

    /// Exact BVH + narrow-phase SDF hit-test at logical coordinates `(x, y)`.
    fn hit_test(&mut self, x: f32, y: f32) -> Option<u64> {
        self.hit_test_internal(x, y, false).map(|id| id.to_raw())
    }

    /// Injects a pointer click at `(x, y)`, dispatches through `EventDispatcher`, updates focus, and queues `"click"`.
    fn inject_click(&mut self, x: f32, y: f32) -> Option<u64> {
        let target = self.hit_test_internal(x, y, true)?;
        self.build_ancestor_path(target);

        let ts = (self.time_sec.max(0.0) * 1_000_000.0) as u64;
        let down = InputEvent::pointer(
            ts,
            1,
            PointerPhase::Down,
            Vec2::new(x, y),
            Some(PointerButton::Primary),
            Modifiers::NONE,
        );
        let up = InputEvent::pointer(
            ts + 1,
            1,
            PointerPhase::Up,
            Vec2::new(x, y),
            Some(PointerButton::Primary),
            Modifiers::NONE,
        );
        let path = self.ancestor_scratch.clone();
        self.event_dispatcher.dispatch(down, &path, |_| {});
        let outcome = self.event_dispatcher.dispatch(up, &path, |_| {});

        self.sync_focus_nodes();
        let prev_focus = self.focus_manager.current_focus();
        if self.focus_manager.set_focus(Some(target)) && prev_focus != Some(target) {
            if let Some(prev) = prev_focus {
                self.pending_events
                    .push((prev.to_raw(), String::from("blur")));
            }
            self.pending_events
                .push((target.to_raw(), String::from("focus")));
        }
        if !outcome.default_prevented {
            self.pending_events
                .push((target.to_raw(), String::from("click")));
        }
        Some(target.to_raw())
    }

    /// Injects a typed character into the currently focused node (for TextField / EditableTable).
    fn inject_char(&mut self, ch: &str) -> Option<u64> {
        self.sync_focus_nodes();
        let focused = self.focus_manager.current_focus()?;
        for c in ch.chars() {
            if !c.is_control() || c == '\n' {
                self.pending_events
                    .push((focused.to_raw(), format!("char:{c}")));
            }
        }
        Some(focused.to_raw())
    }

    /// Injects a keyboard press (`Tab`, `ArrowUp`/`Down`/`Left`/`Right`, `Enter`, `Backspace`, etc.).
    #[pyo3(signature = (key, shift=false))]
    fn inject_key(&mut self, key: &str, shift: bool) -> Option<u64> {
        let (code, mods) = parse_key_code(key, shift)?;
        self.sync_focus_nodes();

        if let Some(target) = self.focus_manager.current_focus() {
            self.build_ancestor_path(target);
            let path = self.ancestor_scratch.clone();
            let ts = (self.time_sec.max(0.0) * 1_000_000.0) as u64;
            let kev = InputEvent::keyboard(ts, KeyPhase::Down, code, mods);
            self.event_dispatcher.dispatch(kev, &path, |_| {});

            let role_str = self.get_slot(target).map(|s| s.role.as_str()).unwrap_or("");
            let is_text_input = role_str == "textbox" || role_str == "textinput";
            let is_slider = role_str == "slider";
            if is_slider
                && matches!(
                    code,
                    KeyCode::ArrowLeft | KeyCode::ArrowRight | KeyCode::ArrowUp | KeyCode::ArrowDown
                )
            {
                if let Some(name) = key_name_str(code) {
                    self.pending_events
                        .push((target.to_raw(), format!("key:{name}")));
                }
                return Some(target.to_raw());
            }
            if is_text_input {
                match code {
                    KeyCode::Backspace
                    | KeyCode::Delete
                    | KeyCode::Home
                    | KeyCode::End
                    | KeyCode::ArrowLeft
                    | KeyCode::ArrowRight
                    | KeyCode::Enter
                    | KeyCode::Escape => {
                        if let Some(name) = key_name_str(code) {
                            self.pending_events
                                .push((target.to_raw(), format!("key:{name}")));
                        }
                        return Some(target.to_raw());
                    }
                    KeyCode::Space => {
                        self.pending_events
                            .push((target.to_raw(), String::from("char: ")));
                        return Some(target.to_raw());
                    }
                    KeyCode::Character(c) => {
                        self.pending_events
                            .push((target.to_raw(), format!("char:{c}")));
                        return Some(target.to_raw());
                    }
                    _ => {}
                }
            }
        }

        match code {
            KeyCode::Tab
            | KeyCode::ArrowUp
            | KeyCode::ArrowDown
            | KeyCode::ArrowLeft
            | KeyCode::ArrowRight => {
                let prev = self.focus_manager.current_focus();
                let next = self.focus_manager.handle_key(code, mods)?;
                if prev != Some(next) {
                    if let Some(p) = prev {
                        self.pending_events
                            .push((p.to_raw(), String::from("blur")));
                    }
                    self.pending_events
                        .push((next.to_raw(), String::from("focus")));
                }
                Some(next.to_raw())
            }
            KeyCode::Enter | KeyCode::Space => {
                let focused = self.focus_manager.current_focus()?;
                self.pending_events
                    .push((focused.to_raw(), String::from("activate")));
                Some(focused.to_raw())
            }
            _ => {
                if let Some(focused) = self.focus_manager.current_focus()
                    && let Some(name) = key_name_str(code)
                {
                    self.pending_events
                        .push((focused.to_raw(), format!("key:{name}")));
                    return Some(focused.to_raw());
                }
                self.focus_manager.current_focus().map(|id| id.to_raw())
            }
        }
    }

    /// Pushes a modal focus trap rooted at `Some(root_id)`, or pops the active trap when `None`.
    #[pyo3(signature = (root_id=None))]
    fn set_focus_trap(&mut self, root_id: Option<u64>) -> bool {
        self.sync_focus_nodes();
        match root_id {
            Some(raw) if raw != 0 => {
                let root = NodeId::from_raw(raw);
                if !self.scene.contains(root) {
                    return false;
                }
                let prev = self.focus_manager.current_focus();
                self.focus_manager.push_focus_trap(root);
                let next = self.focus_manager.current_focus();
                if prev != next {
                    if let Some(p) = prev {
                        self.pending_events
                            .push((p.to_raw(), String::from("blur")));
                    }
                    if let Some(nid) = next {
                        self.pending_events
                            .push((nid.to_raw(), String::from("focus")));
                    }
                }
                true
            }
            _ => {
                let prev = self.focus_manager.current_focus();
                let popped = self.focus_manager.pop_focus_trap().is_some();
                let next = self.focus_manager.current_focus();
                if popped && prev != next {
                    if let Some(p) = prev {
                        self.pending_events
                            .push((p.to_raw(), String::from("blur")));
                    }
                    if let Some(nid) = next {
                        self.pending_events
                            .push((nid.to_raw(), String::from("focus")));
                    }
                }
                popped
            }
        }
    }

    /// Sets focus directly to `node_id` (or clears focus when `None`).
    #[pyo3(signature = (node_id=None))]
    fn set_focus(&mut self, node_id: Option<u64>) -> bool {
        self.sync_focus_nodes();
        let prev = self.focus_manager.current_focus();
        let ok = self
            .focus_manager
            .set_focus(node_id.filter(|&id| id != 0).map(NodeId::from_raw));
        let next = self.focus_manager.current_focus();
        if ok && prev != next {
            if let Some(p) = prev {
                self.pending_events
                    .push((p.to_raw(), String::from("blur")));
            }
            if let Some(nid) = next {
                self.pending_events
                    .push((nid.to_raw(), String::from("focus")));
            }
        }
        ok
    }

    /// Returns the currently focused `NodeId`, or `None`.
    fn focused_node(&self) -> Option<u64> {
        self.focus_manager.current_focus().map(|id| id.to_raw())
    }

    /// Returns and drains batched `(node_id, event_type)` events since last poll.
    fn poll_events(&mut self) -> Vec<(u64, String)> {
        std::mem::take(&mut self.pending_events)
    }

    /// Returns a semantic accessibility snapshot `[(node_id, role, aria_label, is_focused, [x, y, w, h])]`.
    fn a11y_snapshot(&self) -> Vec<(u64, String, String, bool, [f32; 4])> {
        let focused = self.focus_manager.current_focus();
        let mut out = Vec::with_capacity(self.live_ids.len());
        for &id in &self.live_ids {
            let Some(slot) = self.get_slot(id) else {
                continue;
            };
            if !slot.visible {
                continue;
            }
            let Some([cx, cy, hw, hh]) = self.scene.transform(id) else {
                continue;
            };
            let label = self.scene.aria_label(id).unwrap_or("").to_string();
            let bounds = [cx - hw, cy - hh, hw * 2.0, hh * 2.0];
            out.push((
                id.to_raw(),
                slot.role.clone(),
                label,
                focused == Some(id),
                bounds,
            ));
        }
        out
    }

    /// Synchronizes live `SceneSoA` + `FocusManager` into the AccessKit `A11yBridge`,
    /// builds a full `accesskit::TreeUpdate`, and returns the JSON accessibility snapshot.
    fn a11y_tree_json(&mut self) -> String {
        self.sync_focus_nodes();
        for &id in &self.live_ids {
            let Some(slot) = self.get_slot(id) else {
                continue;
            };
            let mut desc = A11yNodeDescriptor::new(id, role_from_str(&slot.role))
                .with_parent(slot.parent)
                .with_interactive(slot.interactive)
                .with_focusable(slot.focusable)
                .with_hidden(!slot.visible)
                .with_modal(slot.modal_scope)
                .with_tab_index(slot.tab_index);
            if let Some(lbl) = self.scene.aria_label(id)
                && !lbl.is_empty()
            {
                desc = desc.with_label(lbl);
            }
            self.a11y_bridge.upsert_node(desc);
        }
        let _tree_update = self
            .a11y_bridge
            .build_tree_update(&self.scene, &mut self.focus_manager);
        self.a11y_bridge.snapshot_json()
    }

    /// Returns the number of active nodes in the scene.
    fn node_count(&self) -> usize {
        self.scene.len()
    }

    /// Returns `(cx, cy, hw, hh, shape_a, morph_t)` for `node_id`, or `None` if invalid/stale.
    fn node_state(&self, node_id: u64) -> Option<(f32, f32, f32, f32, u8, f32)> {
        let nid = NodeId::from_raw(node_id);
        let [cx, cy, hw, hh] = self.scene.transform(nid)?;
        let morph_t = self.scene.morph_t(nid)?;
        let shape_a = self.get_slot(nid).map(|s| s.shape_a as u8).unwrap_or(0);
        Some((cx, cy, hw, hh, shape_a, morph_t))
    }

    /// Returns `(shape_a, shape_b, morph_t)` for `node_id`, or `None` if invalid/stale.
    fn node_morph_state(&self, node_id: u64) -> Option<(u8, u8, f32)> {
        let nid = NodeId::from_raw(node_id);
        let morph_t = self.scene.morph_t(nid)?;
        let slot = self.get_slot(nid)?;
        Some((slot.shape_a as u8, slot.shape_b as u8, morph_t))
    }

    /// Resolves a CSS-style relative length expression (`vmin`, `vw`, `vh`, `%`, `dp`, `calc(...)`, `clamp(...)`)
    /// using `morphcore_layout` relative to the engine viewport.
    #[pyo3(signature = (expr, parent_size=None, element_font_px=16.0, root_font_px=16.0))]
    fn resolve_length(
        &self,
        expr: &str,
        parent_size: Option<f32>,
        element_font_px: f32,
        root_font_px: f32,
    ) -> PyResult<f32> {
        let len = parse_length(expr)
            .map_err(|e| PyValueError::new_err(format!("invalid length '{expr}': {e}")))?;
        let ctx = UnitContext {
            parent_size: parent_size.unwrap_or(self.width as f32),
            viewport_width: self.width as f32,
            viewport_height: self.height as f32,
            element_font_px,
            root_font_px,
            fr_unit_px: 0.0,
        };
        Ok(len.resolve(&ctx).unwrap_or(0.0))
    }

    /// Returns `(width, height)` of the engine viewport.
    fn viewport(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns current theme crossfade factor `theme_mix_t` in `[0.0, 1.0]`.
    fn theme_mix_t(&self) -> f32 {
        self.scene.theme_mix_t()
    }
}

#[pymodule]
fn _morphcore(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
