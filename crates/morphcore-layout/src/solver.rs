//! Hybrid two-pass zero-allocation layout solver: Flexbox, `fr` Grid, Anchor constraints,
//! aspect-ratio locks, RTL mirroring, fractional DPI subpixel coordinates, and 44x44 dp hit-slop.

use crate::units::{Length, UnitContext};
use morphcore_core::{GenerationalPool, NodeId};

/// Minimum interactive touch target extent in logical dp (WCAG / platform ergonomics).
pub const MIN_TOUCH_TARGET_DP: f32 = 44.0;

/// Writing and layout direction for RTL mirroring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Direction {
    #[default]
    Ltr,
    Rtl,
}

/// Container layout algorithm mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayMode {
    #[default]
    Flex,
    Grid,
    Anchored,
}

/// Flexbox main-axis direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlexDirection {
    #[default]
    Row,
    Column,
    RowReverse,
    ColumnReverse,
}

/// Flexbox line wrapping mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlexWrap {
    #[default]
    NoWrap,
    Wrap,
    WrapReverse,
}

/// Flexbox main-axis distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JustifyContent {
    #[default]
    Start,
    End,
    Center,
    SpaceBetween,
    SpaceAround,
    SpaceEvenly,
}

/// Flexbox / Grid cross-axis alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignItems {
    #[default]
    Stretch,
    Start,
    End,
    Center,
}

/// Logical box edges (`start` / `end` mirror with [`Direction`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Edges {
    pub start: Length,
    pub end: Length,
    pub top: Length,
    pub bottom: Length,
}

impl Default for Edges {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl Edges {
    /// Zero edges on all four sides.
    pub const ZERO: Self = Self {
        start: Length::ZERO,
        end: Length::ZERO,
        top: Length::ZERO,
        bottom: Length::ZERO,
    };

    /// Uniform length on all four sides.
    #[inline]
    pub const fn all(len: Length) -> Self {
        Self {
            start: len,
            end: len,
            top: len,
            bottom: len,
        }
    }

    /// Symmetric horizontal (`start`/`end`) and vertical (`top`/`bottom`) edges.
    #[inline]
    pub const fn symmetric(horizontal: Length, vertical: Length) -> Self {
        Self {
            start: horizontal,
            end: horizontal,
            top: vertical,
            bottom: vertical,
        }
    }

    /// Explicit `start`, `top`, `end`, `bottom` edges.
    #[inline]
    pub const fn new(start: Length, top: Length, end: Length, bottom: Length) -> Self {
        Self {
            start,
            end,
            top,
            bottom,
        }
    }

    #[inline]
    fn resolve_physical(
        self,
        dir: Direction,
        ctx_w: &UnitContext,
        ctx_h: &UnitContext,
    ) -> PhysicalEdges {
        let s = self.start.resolve(ctx_w).unwrap_or(0.0);
        let e = self.end.resolve(ctx_w).unwrap_or(0.0);
        let t = self.top.resolve(ctx_h).unwrap_or(0.0);
        let b = self.bottom.resolve(ctx_h).unwrap_or(0.0);
        match dir {
            Direction::Ltr => PhysicalEdges {
                left: s,
                right: e,
                top: t,
                bottom: b,
            },
            Direction::Rtl => PhysicalEdges {
                left: e,
                right: s,
                top: t,
                bottom: b,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PhysicalEdges {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
}

/// Target reference for a relative [`AnchorConstraint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorTarget {
    /// Attach relative to the parent's inner content box.
    Parent,
    /// Attach relative to another node's resolved bounding box.
    Node(NodeId),
}

/// Edge or center line of a node box used in [`AnchorConstraint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorEdge {
    Left,
    Right,
    Top,
    Bottom,
    /// Logical horizontal start (`Left` in LTR, `Right` in RTL).
    Start,
    /// Logical horizontal end (`Right` in LTR, `Left` in RTL).
    End,
    CenterX,
    CenterY,
}

impl AnchorEdge {
    #[inline]
    const fn is_horizontal(self) -> bool {
        matches!(
            self,
            Self::Left | Self::Right | Self::Start | Self::End | Self::CenterX
        )
    }

    #[inline]
    const fn is_logical_horizontal(self) -> bool {
        matches!(self, Self::Start | Self::End)
    }

    #[inline]
    const fn to_physical(self, dir: Direction) -> Self {
        match (self, dir) {
            (Self::Start, Direction::Ltr) | (Self::End, Direction::Rtl) => Self::Left,
            (Self::End, Direction::Ltr) | (Self::Start, Direction::Rtl) => Self::Right,
            _ => self,
        }
    }
}

/// Relative anchor attachment constraint: `node.node_edge = target.target_edge + offset`.
///
/// When both `node_edge` and `target_edge` use logical edges (`Start`/`End`), the offset
/// sign mirrors automatically in [`Direction::Rtl`] (`node_x = target_x - offset`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorConstraint {
    pub node_edge: AnchorEdge,
    pub target: AnchorTarget,
    pub target_edge: AnchorEdge,
    pub offset: Length,
}

impl AnchorConstraint {
    /// Creates an anchor constraint attaching `node_edge` to `target`'s `target_edge` with `offset`.
    #[inline]
    pub const fn attach(
        node_edge: AnchorEdge,
        target: AnchorTarget,
        target_edge: AnchorEdge,
        offset: Length,
    ) -> Self {
        Self {
            node_edge,
            target,
            target_edge,
            offset,
        }
    }
}

/// Viewport and DPI context passed into [`LayoutSolver::solve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutViewport {
    /// Logical viewport width in dp.
    pub width: f32,
    /// Logical viewport height in dp.
    pub height: f32,
    /// Display scale factor (e.g. `1.0`, `1.25` for 125%, `1.75` for 175%).
    pub dpi_scale: f32,
    /// Root font size in logical dp (used by `rem`).
    pub root_font_px: f32,
}

impl Default for LayoutViewport {
    #[inline]
    fn default() -> Self {
        Self {
            width: 1280.0,
            height: 720.0,
            dpi_scale: 1.0,
            root_font_px: 16.0,
        }
    }
}

impl LayoutViewport {
    /// Creates a logical viewport context.
    #[inline]
    pub const fn new(width: f32, height: f32, dpi_scale: f32, root_font_px: f32) -> Self {
        Self {
            width,
            height,
            dpi_scale,
            root_font_px,
        }
    }

    /// Constructs a logical viewport from physical pixel dimensions and a fractional DPI scale.
    #[inline]
    pub fn from_physical(
        physical_width: f32,
        physical_height: f32,
        dpi_scale: f32,
        root_font_px: f32,
    ) -> Self {
        let scale = if dpi_scale > 0.0 { dpi_scale } else { 1.0 };
        Self {
            width: physical_width / scale,
            height: physical_height / scale,
            dpi_scale: scale,
            root_font_px,
        }
    }

    /// Viewport width in physical device pixels (`width * dpi_scale`).
    #[inline]
    pub fn physical_width(self) -> f32 {
        self.width * self.dpi_scale
    }

    /// Viewport height in physical device pixels (`height * dpi_scale`).
    #[inline]
    pub fn physical_height(self) -> f32 {
        self.height * self.dpi_scale
    }
}

/// Per-node layout styling parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutStyle {
    pub display: DisplayMode,
    /// Optional writing direction override (`None` inherits from parent, root defaults to `Ltr`).
    pub direction: Option<Direction>,
    pub flex_direction: FlexDirection,
    pub flex_wrap: FlexWrap,
    pub justify_content: JustifyContent,
    pub align_items: AlignItems,
    pub align_self: Option<AlignItems>,
    pub flex_grow: f32,
    pub flex_shrink: f32,
    pub flex_basis: Length,
    pub width: Length,
    pub height: Length,
    pub min_width: Length,
    pub max_width: Length,
    pub min_height: Length,
    pub max_height: Length,
    pub margin: Edges,
    pub padding: Edges,
    pub row_gap: Length,
    pub column_gap: Length,
    /// Optional locked aspect ratio (`width / height`).
    pub aspect_ratio: Option<f32>,
    /// Optional element font size in logical dp (`None` inherits from parent / `root_font_px`).
    pub element_font_px: Option<f32>,
    /// Enables automatic minimum `44x44 dp` touch hit-slop expansion around visual center.
    pub interactive: bool,
    /// Optional explicit 0-based grid column index (`None` uses auto-placement).
    pub grid_column: Option<u16>,
    /// Optional explicit 0-based grid row index (`None` uses auto-placement).
    pub grid_row: Option<u16>,
    /// Number of grid columns spanned (minimum 1).
    pub grid_col_span: u16,
    /// Number of grid rows spanned (minimum 1).
    pub grid_row_span: u16,
    /// Track sizing for implicit grid rows created beyond explicit `grid_rows`.
    pub grid_auto_row: Length,
    /// Track sizing for implicit grid columns created beyond explicit `grid_columns`.
    pub grid_auto_column: Length,
    /// Up to 4 inline anchor constraints (zero heap allocation).
    pub anchors: [Option<AnchorConstraint>; 4],
}

impl Default for LayoutStyle {
    #[inline]
    fn default() -> Self {
        Self {
            display: DisplayMode::Flex,
            direction: None,
            flex_direction: FlexDirection::Row,
            flex_wrap: FlexWrap::NoWrap,
            justify_content: JustifyContent::Start,
            align_items: AlignItems::Stretch,
            align_self: None,
            flex_grow: 0.0,
            flex_shrink: 1.0,
            flex_basis: Length::Auto,
            width: Length::Auto,
            height: Length::Auto,
            min_width: Length::Auto,
            max_width: Length::Auto,
            min_height: Length::Auto,
            max_height: Length::Auto,
            margin: Edges::ZERO,
            padding: Edges::ZERO,
            row_gap: Length::ZERO,
            column_gap: Length::ZERO,
            aspect_ratio: None,
            element_font_px: None,
            interactive: false,
            grid_column: None,
            grid_row: None,
            grid_col_span: 1,
            grid_row_span: 1,
            grid_auto_row: Length::Auto,
            grid_auto_column: Length::Auto,
            anchors: [None; 4],
        }
    }
}

impl LayoutStyle {
    /// Builder helper setting [`Self::display`].
    #[inline]
    pub fn with_display(mut self, display: DisplayMode) -> Self {
        self.display = display;
        self
    }

    /// Builder helper setting [`Self::direction`].
    #[inline]
    pub fn with_direction(mut self, direction: Direction) -> Self {
        self.direction = Some(direction);
        self
    }

    /// Builder helper setting [`Self::width`] and [`Self::height`].
    #[inline]
    pub fn with_size(mut self, width: Length, height: Length) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Builder helper setting [`Self::flex_direction`].
    #[inline]
    pub fn with_flex_direction(mut self, flex_direction: FlexDirection) -> Self {
        self.flex_direction = flex_direction;
        self
    }

    /// Builder helper setting [`Self::flex_wrap`].
    #[inline]
    pub fn with_flex_wrap(mut self, flex_wrap: FlexWrap) -> Self {
        self.flex_wrap = flex_wrap;
        self
    }

    /// Builder helper setting [`Self::justify_content`].
    #[inline]
    pub fn with_justify_content(mut self, justify_content: JustifyContent) -> Self {
        self.justify_content = justify_content;
        self
    }

    /// Builder helper setting [`Self::align_items`].
    #[inline]
    pub fn with_align_items(mut self, align_items: AlignItems) -> Self {
        self.align_items = align_items;
        self
    }

    /// Builder helper setting uniform [`Self::row_gap`] and [`Self::column_gap`].
    #[inline]
    pub fn with_gap(mut self, gap: Length) -> Self {
        self.row_gap = gap;
        self.column_gap = gap;
        self
    }

    /// Builder helper setting [`Self::flex_grow`] and [`Self::flex_shrink`].
    #[inline]
    pub fn with_flex(mut self, grow: f32, shrink: f32) -> Self {
        self.flex_grow = grow;
        self.flex_shrink = shrink;
        self
    }

    /// Builder helper setting [`Self::padding`].
    #[inline]
    pub fn with_padding(mut self, padding: Edges) -> Self {
        self.padding = padding;
        self
    }

    /// Builder helper setting [`Self::margin`].
    #[inline]
    pub fn with_margin(mut self, margin: Edges) -> Self {
        self.margin = margin;
        self
    }

    /// Builder helper setting [`Self::aspect_ratio`].
    #[inline]
    pub fn with_aspect_ratio(mut self, ratio: f32) -> Self {
        self.aspect_ratio = Some(ratio);
        self
    }

    /// Builder helper setting [`Self::interactive`].
    #[inline]
    pub fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    /// Attaches an [`AnchorConstraint`], replacing any existing constraint on the same `node_edge`.
    pub fn attach(
        mut self,
        node_edge: AnchorEdge,
        target: AnchorTarget,
        target_edge: AnchorEdge,
        offset: Length,
    ) -> Self {
        let constraint = AnchorConstraint::attach(node_edge, target, target_edge, offset);
        for slot in &mut self.anchors {
            if let Some(existing) = slot {
                if existing.node_edge == node_edge {
                    *slot = Some(constraint);
                    return self;
                }
            } else {
                *slot = Some(constraint);
                return self;
            }
        }
        self.anchors[3] = Some(constraint);
        self
    }

    #[inline]
    fn has_anchors(&self) -> bool {
        self.anchors.iter().any(Option::is_some)
    }
}

/// Resolved layout geometry for a single node.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ComputedLayout {
    /// Visual bounding box in logical dp: `[x, y, width, height]`.
    pub rect: [f32; 4],
    /// Interactive touch hit-test box in logical dp: `[x, y, width, height]`.
    /// Expanded to at least `44.0 x 44.0` dp around visual center when `interactive == true`.
    pub hit_box: [f32; 4],
    /// Physical device pixel visual box (`rect * dpi_scale`): `[x, y, width, height]`.
    pub physical_rect: [f32; 4],
    /// Physical device pixel hit-test box (`hit_box * dpi_scale`): `[x, y, width, height]`.
    pub physical_hit_box: [f32; 4],
    /// Resolved writing direction (`Ltr` or `Rtl`).
    pub resolved_direction: Direction,
}

impl ComputedLayout {
    /// Visual rect as a SIMD `glam::Vec4` (`[x, y, width, height]`).
    #[inline]
    pub const fn rect_vec4(&self) -> glam::Vec4 {
        glam::Vec4::from_array(self.rect)
    }

    /// Hit-test box as a SIMD `glam::Vec4` (`[x, y, width, height]`).
    #[inline]
    pub const fn hit_box_vec4(&self) -> glam::Vec4 {
        glam::Vec4::from_array(self.hit_box)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct TrackSlice {
    offset: u32,
    len: u16,
}

#[derive(Debug, Clone)]
struct NodeRecord {
    id: NodeId,
    alive: bool,
    style: LayoutStyle,
    parent: Option<u32>,
    first_child: Option<u32>,
    last_child: Option<u32>,
    next_sibling: Option<u32>,
    prev_sibling: Option<u32>,
    grid_cols: TrackSlice,
    grid_rows: TrackSlice,
}

impl NodeRecord {
    fn empty() -> Self {
        Self {
            id: NodeId::INVALID,
            alive: false,
            style: LayoutStyle::default(),
            parent: None,
            first_child: None,
            last_child: None,
            next_sibling: None,
            prev_sibling: None,
            grid_cols: TrackSlice::default(),
            grid_rows: TrackSlice::default(),
        }
    }
}

/// Intrusive layout hierarchy and style storage backed by a generational pool.
pub struct LayoutTree {
    pool: GenerationalPool<()>,
    nodes: Vec<NodeRecord>,
    track_pool: Vec<Length>,
    first_root: Option<u32>,
    last_root: Option<u32>,
}

impl Default for LayoutTree {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutTree {
    /// Creates an empty layout tree.
    pub fn new() -> Self {
        Self {
            pool: GenerationalPool::new(),
            nodes: Vec::new(),
            track_pool: Vec::new(),
            first_root: None,
            last_root: None,
        }
    }

    /// Creates an empty layout tree pre-allocated for `capacity` nodes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            pool: GenerationalPool::with_capacity(capacity),
            nodes: Vec::with_capacity(capacity),
            track_pool: Vec::with_capacity(capacity * 4),
            first_root: None,
            last_root: None,
        }
    }

    /// Returns the number of live nodes in the tree.
    #[inline]
    pub fn len(&self) -> usize {
        self.pool.len()
    }

    /// Returns `true` if the tree contains no live nodes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pool.is_empty()
    }

    /// Adds a root node (`parent == NodeId::INVALID`) or child node under `parent`.
    ///
    /// Returns [`NodeId::INVALID`] if a non-`INVALID` `parent` does not resolve to a live node.
    pub fn add_node(&mut self, parent: NodeId, style: LayoutStyle) -> NodeId {
        let parent_slot = if parent == NodeId::INVALID {
            None
        } else {
            if !self.pool.contains(parent) {
                return NodeId::INVALID;
            }
            Some(parent.index())
        };

        let id = self.pool.alloc(());
        let slot = id.index() as usize;
        if slot == self.nodes.len() {
            self.nodes.push(NodeRecord::empty());
        }

        let rec = &mut self.nodes[slot];
        rec.id = id;
        rec.alive = true;
        rec.style = style;
        rec.parent = parent_slot;
        rec.first_child = None;
        rec.last_child = None;
        rec.next_sibling = None;
        rec.prev_sibling = None;
        rec.grid_cols = TrackSlice::default();
        rec.grid_rows = TrackSlice::default();

        self.link_tail(slot as u32, parent_slot);
        id
    }

    /// Adds a root node.
    #[inline]
    pub fn add_root(&mut self, style: LayoutStyle) -> NodeId {
        self.add_node(NodeId::INVALID, style)
    }

    /// Updates the [`LayoutStyle`] of a live node. Returns `false` if `id` is stale/invalid.
    pub fn set_style(&mut self, id: NodeId, style: LayoutStyle) -> bool {
        if !self.pool.contains(id) {
            return false;
        }
        self.nodes[id.index() as usize].style = style;
        true
    }

    /// Returns a shared reference to a live node's [`LayoutStyle`].
    pub fn style(&self, id: NodeId) -> Option<&LayoutStyle> {
        if !self.pool.contains(id) {
            return None;
        }
        Some(&self.nodes[id.index() as usize].style)
    }

    /// Returns a mutable reference to a live node's [`LayoutStyle`].
    pub fn style_mut(&mut self, id: NodeId) -> Option<&mut LayoutStyle> {
        if !self.pool.contains(id) {
            return None;
        }
        Some(&mut self.nodes[id.index() as usize].style)
    }

    /// Attaches an [`AnchorConstraint`] to `id`. Returns `false` if `id` is stale/invalid.
    pub fn attach_anchor(&mut self, id: NodeId, constraint: AnchorConstraint) -> bool {
        if !self.pool.contains(id) {
            return false;
        }
        let style = &mut self.nodes[id.index() as usize].style;
        *style = style.attach(
            constraint.node_edge,
            constraint.target,
            constraint.target_edge,
            constraint.offset,
        );
        true
    }

    /// Assigns CSS-Grid column track templates (supporting `fr`, `%`, `vw`, `calc`, etc.) to `id`.
    pub fn set_grid_columns(&mut self, id: NodeId, tracks: &[Length]) -> bool {
        if !self.pool.contains(id) {
            return false;
        }
        let slice = self.alloc_track_slice(id.index() as usize, true, tracks);
        self.nodes[id.index() as usize].grid_cols = slice;
        true
    }

    /// Assigns CSS-Grid row track templates (supporting `fr`, `%`, `vh`, `calc`, etc.) to `id`.
    pub fn set_grid_rows(&mut self, id: NodeId, tracks: &[Length]) -> bool {
        if !self.pool.contains(id) {
            return false;
        }
        let slice = self.alloc_track_slice(id.index() as usize, false, tracks);
        self.nodes[id.index() as usize].grid_rows = slice;
        true
    }

    /// Removes `id` and its entire subtree from the tree, invalidating their handles.
    pub fn remove_node(&mut self, id: NodeId) -> bool {
        if !self.pool.contains(id) {
            return false;
        }
        let root_slot = id.index();
        self.unlink(root_slot);
        self.remove_subtree_recursive(root_slot);
        true
    }

    /// Clears all nodes while retaining allocated backing storage.
    pub fn clear(&mut self) {
        self.pool.clear();
        for node in &mut self.nodes {
            node.alive = false;
            node.parent = None;
            node.first_child = None;
            node.last_child = None;
            node.next_sibling = None;
            node.prev_sibling = None;
            node.grid_cols = TrackSlice::default();
            node.grid_rows = TrackSlice::default();
        }
        self.track_pool.clear();
        self.first_root = None;
        self.last_root = None;
    }

    fn alloc_track_slice(&mut self, slot: usize, is_cols: bool, tracks: &[Length]) -> TrackSlice {
        let existing = if is_cols {
            self.nodes[slot].grid_cols
        } else {
            self.nodes[slot].grid_rows
        };
        if tracks.len() <= existing.len as usize && existing.len > 0 {
            let start = existing.offset as usize;
            self.track_pool[start..start + tracks.len()].copy_from_slice(tracks);
            return TrackSlice {
                offset: existing.offset,
                len: tracks.len() as u16,
            };
        }
        let offset = self.track_pool.len() as u32;
        self.track_pool.extend_from_slice(tracks);
        TrackSlice {
            offset,
            len: tracks.len().min(u16::MAX as usize) as u16,
        }
    }

    #[inline]
    fn grid_cols(&self, slot: u32) -> &[Length] {
        let s = self.nodes[slot as usize].grid_cols;
        if s.len == 0 {
            &[]
        } else {
            let start = s.offset as usize;
            &self.track_pool[start..start + s.len as usize]
        }
    }

    #[inline]
    fn grid_rows(&self, slot: u32) -> &[Length] {
        let s = self.nodes[slot as usize].grid_rows;
        if s.len == 0 {
            &[]
        } else {
            let start = s.offset as usize;
            &self.track_pool[start..start + s.len as usize]
        }
    }

    fn link_tail(&mut self, slot: u32, parent_slot: Option<u32>) {
        match parent_slot {
            Some(p) => {
                let prev_tail = self.nodes[p as usize].last_child;
                self.nodes[slot as usize].prev_sibling = prev_tail;
                if let Some(tail) = prev_tail {
                    self.nodes[tail as usize].next_sibling = Some(slot);
                } else {
                    self.nodes[p as usize].first_child = Some(slot);
                }
                self.nodes[p as usize].last_child = Some(slot);
            }
            None => {
                let prev_tail = self.last_root;
                self.nodes[slot as usize].prev_sibling = prev_tail;
                if let Some(tail) = prev_tail {
                    self.nodes[tail as usize].next_sibling = Some(slot);
                } else {
                    self.first_root = Some(slot);
                }
                self.last_root = Some(slot);
            }
        }
    }

    fn unlink(&mut self, slot: u32) {
        let parent = self.nodes[slot as usize].parent;
        let prev = self.nodes[slot as usize].prev_sibling;
        let next = self.nodes[slot as usize].next_sibling;

        if let Some(p) = prev {
            self.nodes[p as usize].next_sibling = next;
        } else if let Some(par) = parent {
            self.nodes[par as usize].first_child = next;
        } else {
            self.first_root = next;
        }

        if let Some(n) = next {
            self.nodes[n as usize].prev_sibling = prev;
        } else if let Some(par) = parent {
            self.nodes[par as usize].last_child = prev;
        } else {
            self.last_root = prev;
        }

        self.nodes[slot as usize].parent = None;
        self.nodes[slot as usize].prev_sibling = None;
        self.nodes[slot as usize].next_sibling = None;
    }

    fn remove_subtree_recursive(&mut self, slot: u32) {
        let mut child = self.nodes[slot as usize].first_child;
        while let Some(c) = child {
            let next = self.nodes[c as usize].next_sibling;
            self.remove_subtree_recursive(c);
            child = next;
        }
        let id = self.nodes[slot as usize].id;
        self.nodes[slot as usize].alive = false;
        self.nodes[slot as usize].first_child = None;
        self.nodes[slot as usize].last_child = None;
        self.nodes[slot as usize].next_sibling = None;
        self.nodes[slot as usize].prev_sibling = None;
        let _ = self.pool.free(id);
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct FlexItem {
    slot: u32,
    base_main: f32,
    main_size: f32,
    cross_size: f32,
    min_main: f32,
    max_main: f32,
    min_cross: f32,
    max_cross: f32,
    margin_main_start: f32,
    margin_main_end: f32,
    margin_cross_start: f32,
    margin_cross_end: f32,
    flex_grow: f32,
    flex_shrink: f32,
    cross_is_auto: bool,
    frozen: bool,
    align: AlignItems,
}

#[derive(Debug, Clone, Copy, Default)]
struct FlexLine {
    start_idx: usize,
    end_idx: usize,
    cross_size: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct GridTrackResolved {
    size: f32,
    offset: f32,
    is_fr: bool,
    fr_weight: f32,
    is_auto: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct GridCellSpan {
    row: u16,
    col: u16,
    row_span: u16,
    col_span: u16,
}

/// Pre-allocated hybrid two-pass layout solver.
///
/// Guarantees **zero heap allocations** during [`LayoutSolver::solve`] once node capacity
/// is established via [`LayoutSolver::with_capacity`] or prior tree setup.
pub struct LayoutSolver {
    tree: LayoutTree,
    results: Vec<ComputedLayout>,
    intrinsic_w: Vec<f32>,
    intrinsic_h: Vec<f32>,
    resolved_dir: Vec<Direction>,
    resolved_font: Vec<f32>,

    // Pre-allocated scratch buffers (never reallocate during solve())
    traversal_stack: Vec<(u32, bool)>,
    shift_stack: Vec<u32>,
    scratch_items: Vec<FlexItem>,
    scratch_lines: Vec<FlexLine>,
    scratch_col_tracks: Vec<GridTrackResolved>,
    scratch_row_tracks: Vec<GridTrackResolved>,
    scratch_grid_items: Vec<(u32, GridCellSpan)>,
    scratch_anchors: Vec<u32>,
    scratch_anchor_state: Vec<u8>,
    scratch_anchor_order: Vec<u32>,
    scratch_deferred: Vec<u32>,
}

impl Default for LayoutSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutSolver {
    /// Creates an empty layout solver.
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Creates a layout solver with pre-allocated storage for `capacity` nodes.
    pub fn with_capacity(capacity: usize) -> Self {
        let track_cap = (capacity * 4).max(64);
        Self {
            tree: LayoutTree::with_capacity(capacity),
            results: Vec::with_capacity(capacity),
            intrinsic_w: Vec::with_capacity(capacity),
            intrinsic_h: Vec::with_capacity(capacity),
            resolved_dir: Vec::with_capacity(capacity),
            resolved_font: Vec::with_capacity(capacity),
            traversal_stack: Vec::with_capacity(capacity.max(16)),
            shift_stack: Vec::with_capacity(capacity.max(16)),
            scratch_items: Vec::with_capacity(capacity.max(16)),
            scratch_lines: Vec::with_capacity(capacity.max(16)),
            scratch_col_tracks: Vec::with_capacity(track_cap),
            scratch_row_tracks: Vec::with_capacity(track_cap),
            scratch_grid_items: Vec::with_capacity(capacity.max(16)),
            scratch_anchors: Vec::with_capacity(capacity.max(16)),
            scratch_anchor_state: Vec::with_capacity(capacity.max(16)),
            scratch_anchor_order: Vec::with_capacity(capacity.max(16)),
            scratch_deferred: Vec::with_capacity(capacity.max(16)),
        }
    }

    /// Returns a shared reference to the underlying [`LayoutTree`].
    #[inline]
    pub fn tree(&self) -> &LayoutTree {
        &self.tree
    }

    /// Returns a mutable reference to the underlying [`LayoutTree`].
    #[inline]
    pub fn tree_mut(&mut self) -> &mut LayoutTree {
        &mut self.tree
    }

    /// Reserves solver buffers for at least `self.tree.nodes.len()` slots so `solve()`
    /// never allocates even on its first invocation.
    fn sync_capacity(&mut self) {
        let n = self.tree.nodes.len();
        if self.results.len() < n {
            self.results.resize(n, ComputedLayout::default());
            self.intrinsic_w.resize(n, 0.0);
            self.intrinsic_h.resize(n, 0.0);
            self.resolved_dir.resize(n, Direction::Ltr);
            self.resolved_font.resize(n, 16.0);
        }
        reserve_to(&mut self.traversal_stack, n.max(16));
        reserve_to(&mut self.shift_stack, n.max(16));
        reserve_to(&mut self.scratch_items, n.max(16));
        reserve_to(&mut self.scratch_lines, n.max(16));
        reserve_to(&mut self.scratch_grid_items, n.max(16));
        reserve_to(&mut self.scratch_anchors, n.max(16));
        reserve_to(&mut self.scratch_anchor_state, n.max(16));
        reserve_to(&mut self.scratch_anchor_order, n.max(16));
        reserve_to(&mut self.scratch_deferred, n.max(16));
        reserve_to(&mut self.scratch_col_tracks, (n * 4).max(64));
        reserve_to(&mut self.scratch_row_tracks, (n * 4).max(64));
    }

    /// Adds a root or child node and ensures solver scratch buffers are pre-sized.
    pub fn add_node(&mut self, parent: NodeId, style: LayoutStyle) -> NodeId {
        let id = self.tree.add_node(parent, style);
        self.sync_capacity();
        id
    }

    /// Adds a root node and ensures solver scratch buffers are pre-sized.
    #[inline]
    pub fn add_root(&mut self, style: LayoutStyle) -> NodeId {
        self.add_node(NodeId::INVALID, style)
    }

    /// Updates the style of `id`.
    #[inline]
    pub fn set_style(&mut self, id: NodeId, style: LayoutStyle) -> bool {
        self.tree.set_style(id, style)
    }

    /// Attaches an [`AnchorConstraint`] to `id`.
    #[inline]
    pub fn attach_anchor(&mut self, id: NodeId, constraint: AnchorConstraint) -> bool {
        self.tree.attach_anchor(id, constraint)
    }

    /// Assigns CSS-Grid column tracks to `id` and ensures track scratch capacity.
    pub fn set_grid_columns(&mut self, id: NodeId, tracks: &[Length]) -> bool {
        let ok = self.tree.set_grid_columns(id, tracks);
        if ok {
            reserve_to(&mut self.scratch_col_tracks, tracks.len().max(64));
        }
        ok
    }

    /// Assigns CSS-Grid row tracks to `id` and ensures track scratch capacity.
    pub fn set_grid_rows(&mut self, id: NodeId, tracks: &[Length]) -> bool {
        let ok = self.tree.set_grid_rows(id, tracks);
        if ok {
            reserve_to(&mut self.scratch_row_tracks, tracks.len().max(64));
        }
        ok
    }

    /// Removes `id` and its subtree.
    #[inline]
    pub fn remove_node(&mut self, id: NodeId) -> bool {
        self.tree.remove_node(id)
    }

    /// Clears all nodes while keeping pre-allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.tree.clear();
    }

    /// Returns the computed layout for `id`, or `None` if `id` is stale/invalid.
    #[inline]
    pub fn get_layout(&self, id: NodeId) -> Option<ComputedLayout> {
        if !self.tree.pool.contains(id) {
            return None;
        }
        Some(self.results[id.index() as usize])
    }

    /// Runs the two-pass hybrid layout solver across the entire tree for `viewport`.
    ///
    /// Performs **zero heap allocations** when node/track capacity was already established
    /// (e.g. via [`LayoutSolver::with_capacity`] or [`LayoutSolver::add_node`]).
    pub fn solve(&mut self, viewport: LayoutViewport) {
        if self.tree.is_empty() {
            return;
        }

        // 0. Propagate inherited writing direction and font size top-down.
        self.propagate_context(viewport);

        // 1. Pass 1 (Bottom-up): compute intrinsic widths & heights.
        self.pass1_intrinsic(viewport);

        // 2. Pass 2 (Top-down): place roots and recursively solve Flex, Grid, and local Anchors.
        self.scratch_deferred.clear();
        let mut root = self.tree.first_root;
        while let Some(r_slot) = root {
            let next = self.tree.nodes[r_slot as usize].next_sibling;
            self.layout_root(r_slot, viewport);
            self.layout_children_recursive(r_slot, viewport);
            root = next;
        }

        // 3. Deferred cross-subtree anchor pass (if any anchor targeted a non-parent/non-sibling).
        if !self.scratch_deferred.is_empty() {
            self.resolve_deferred_anchors(viewport);
        }

        // 4. Finalize hit-boxes (44x44 dp expansion) and physical pixel coordinates (DPI scaling).
        self.finalize_outputs(viewport);
    }

    fn propagate_context(&mut self, viewport: LayoutViewport) {
        self.traversal_stack.clear();
        let mut root = self.tree.first_root;
        while let Some(r) = root {
            self.traversal_stack.push((r, false));
            root = self.tree.nodes[r as usize].next_sibling;
        }

        while let Some((slot, _)) = self.traversal_stack.pop() {
            let parent = self.tree.nodes[slot as usize].parent;
            let parent_dir = parent
                .map(|p| self.resolved_dir[p as usize])
                .unwrap_or(Direction::Ltr);
            let parent_font = parent
                .map(|p| self.resolved_font[p as usize])
                .unwrap_or(viewport.root_font_px);

            let style = &self.tree.nodes[slot as usize].style;
            self.resolved_dir[slot as usize] = style.direction.unwrap_or(parent_dir);
            self.resolved_font[slot as usize] = style.element_font_px.unwrap_or(parent_font);

            let mut child = self.tree.nodes[slot as usize].first_child;
            while let Some(c) = child {
                self.traversal_stack.push((c, false));
                child = self.tree.nodes[c as usize].next_sibling;
            }
        }
    }

    fn pass1_intrinsic(&mut self, viewport: LayoutViewport) {
        self.traversal_stack.clear();
        let mut root = self.tree.first_root;
        while let Some(r) = root {
            self.traversal_stack.push((r, false));
            root = self.tree.nodes[r as usize].next_sibling;
        }

        while let Some((slot, expanded)) = self.traversal_stack.pop() {
            if !expanded {
                self.traversal_stack.push((slot, true));
                let mut child = self.tree.nodes[slot as usize].first_child;
                while let Some(c) = child {
                    self.traversal_stack.push((c, false));
                    child = self.tree.nodes[c as usize].next_sibling;
                }
                continue;
            }

            let style = self.tree.nodes[slot as usize].style;
            let dir = self.resolved_dir[slot as usize];
            let font_px = self.resolved_font[slot as usize];
            let ctx_w = self.make_ctx(viewport.width, viewport, font_px);
            let ctx_h = self.make_ctx(viewport.height, viewport, font_px);

            let pad = style.padding.resolve_physical(dir, &ctx_w, &ctx_h);
            let pad_w = pad.left + pad.right;
            let pad_h = pad.top + pad.bottom;

            let (content_w, content_h) = match style.display {
                DisplayMode::Flex => self.intrinsic_flex(slot, viewport, &style),
                DisplayMode::Grid => self.intrinsic_grid(slot, viewport, &style),
                DisplayMode::Anchored => (0.0, 0.0),
            };

            let raw_w = if !style.width.is_auto() && !style.width.depends_on_parent() && style.width.fr_value().is_none() {
                style.width.resolve(&ctx_w).unwrap_or(content_w + pad_w)
            } else {
                content_w + pad_w
            };

            let raw_h = if !style.height.is_auto() && !style.height.depends_on_parent() && style.height.fr_value().is_none() {
                style.height.resolve(&ctx_h).unwrap_or(content_h + pad_h)
            } else {
                content_h + pad_h
            };

            let (w, h) = apply_aspect_and_bounds(
                raw_w,
                raw_h,
                style.width.is_auto(),
                style.height.is_auto(),
                style.aspect_ratio,
                resolve_min(style.min_width, &ctx_w),
                resolve_max(style.max_width, &ctx_w),
                resolve_min(style.min_height, &ctx_h),
                resolve_max(style.max_height, &ctx_h),
            );

            self.intrinsic_w[slot as usize] = w;
            self.intrinsic_h[slot as usize] = h;
        }
    }

    fn intrinsic_flex(&self, slot: u32, viewport: LayoutViewport, style: &LayoutStyle) -> (f32, f32) {
        let font_px = self.resolved_font[slot as usize];
        let ctx_w = self.make_ctx(viewport.width, viewport, font_px);
        let ctx_h = self.make_ctx(viewport.height, viewport, font_px);
        let is_row = matches!(
            style.flex_direction,
            FlexDirection::Row | FlexDirection::RowReverse
        );
        let main_gap = if is_row {
            style.column_gap.resolve(&ctx_w).unwrap_or(0.0)
        } else {
            style.row_gap.resolve(&ctx_h).unwrap_or(0.0)
        };

        let mut sum_main = 0.0f32;
        let mut max_cross = 0.0f32;
        let mut count = 0usize;
        let dir = self.resolved_dir[slot as usize];

        let mut child = self.tree.nodes[slot as usize].first_child;
        while let Some(c) = child {
            let cs = &self.tree.nodes[c as usize].style;
            if !cs.has_anchors() {
                let cf = self.resolved_font[c as usize];
                let ccw = self.make_ctx(viewport.width, viewport, cf);
                let cch = self.make_ctx(viewport.height, viewport, cf);
                let m = cs.margin.resolve_physical(dir, &ccw, &cch);
                let cw = self.intrinsic_w[c as usize] + m.left + m.right;
                let ch = self.intrinsic_h[c as usize] + m.top + m.bottom;
                if is_row {
                    sum_main += cw;
                    max_cross = max_cross.max(ch);
                } else {
                    sum_main += ch;
                    max_cross = max_cross.max(cw);
                }
                count += 1;
            }
            child = self.tree.nodes[c as usize].next_sibling;
        }

        if count > 1 {
            sum_main += main_gap * (count - 1) as f32;
        }

        if is_row {
            (sum_main, max_cross)
        } else {
            (max_cross, sum_main)
        }
    }

    fn intrinsic_grid(&self, slot: u32, viewport: LayoutViewport, style: &LayoutStyle) -> (f32, f32) {
        let font_px = self.resolved_font[slot as usize];
        let ctx_w = self.make_ctx(viewport.width, viewport, font_px);
        let ctx_h = self.make_ctx(viewport.height, viewport, font_px);
        let col_gap = style.column_gap.resolve(&ctx_w).unwrap_or(0.0);
        let row_gap = style.row_gap.resolve(&ctx_h).unwrap_or(0.0);

        let cols = self.tree.grid_cols(slot);
        let rows = self.tree.grid_rows(slot);

        let mut total_w = 0.0f32;
        for &track in cols {
            if track.fr_value().is_none() && !track.is_auto() && !track.depends_on_parent() {
                total_w += track.resolve(&ctx_w).unwrap_or(0.0);
            }
        }
        if cols.len() > 1 {
            total_w += col_gap * (cols.len() - 1) as f32;
        }

        let mut total_h = 0.0f32;
        for &track in rows {
            if track.fr_value().is_none() && !track.is_auto() && !track.depends_on_parent() {
                total_h += track.resolve(&ctx_h).unwrap_or(0.0);
            }
        }
        if rows.len() > 1 {
            total_h += row_gap * (rows.len() - 1) as f32;
        }

        // Fall back to max child intrinsic bounds if tracks are purely auto/fr.
        let mut child_max_w = 0.0f32;
        let mut child_sum_h = 0.0f32;
        let mut child = self.tree.nodes[slot as usize].first_child;
        while let Some(c) = child {
            if !self.tree.nodes[c as usize].style.has_anchors() {
                child_max_w = child_max_w.max(self.intrinsic_w[c as usize]);
                child_sum_h += self.intrinsic_h[c as usize];
            }
            child = self.tree.nodes[c as usize].next_sibling;
        }

        (total_w.max(child_max_w), total_h.max(child_sum_h))
    }

    fn layout_root(&mut self, slot: u32, viewport: LayoutViewport) {
        let style = self.tree.nodes[slot as usize].style;
        let dir = self.resolved_dir[slot as usize];
        let font_px = self.resolved_font[slot as usize];
        let ctx_w = self.make_ctx(viewport.width, viewport, font_px);
        let ctx_h = self.make_ctx(viewport.height, viewport, font_px);
        let margins = style.margin.resolve_physical(dir, &ctx_w, &ctx_h);

        let w_auto = style.width.is_auto();
        let h_auto = style.height.is_auto();
        let raw_w = style
            .width
            .resolve(&ctx_w)
            .unwrap_or((viewport.width - margins.left - margins.right).max(0.0));
        let raw_h = style
            .height
            .resolve(&ctx_h)
            .unwrap_or((viewport.height - margins.top - margins.bottom).max(0.0));

        let (mut w, mut h) = apply_aspect_and_bounds(
            raw_w,
            raw_h,
            w_auto,
            h_auto,
            style.aspect_ratio,
            resolve_min(style.min_width, &ctx_w),
            resolve_max(style.max_width, &ctx_w),
            resolve_min(style.min_height, &ctx_h),
            resolve_max(style.max_height, &ctx_h),
        );

        let mut x = margins.left;
        let mut y = margins.top;

        if style.has_anchors() {
            let parent_content = [0.0, 0.0, viewport.width, viewport.height];
            let mut deferred = false;
            self.solve_node_anchors(
                slot,
                parent_content,
                dir,
                viewport,
                &mut x,
                &mut y,
                &mut w,
                &mut h,
                &mut deferred,
            );
        }

        self.results[slot as usize].rect = [x, y, w, h];
        self.results[slot as usize].resolved_direction = dir;
    }

    fn layout_children_recursive(&mut self, parent_slot: u32, viewport: LayoutViewport) {
        if self.tree.nodes[parent_slot as usize].first_child.is_none() {
            return;
        }

        let parent_rect = self.results[parent_slot as usize].rect;
        let parent_style = self.tree.nodes[parent_slot as usize].style;
        let parent_dir = self.resolved_dir[parent_slot as usize];
        let parent_font = self.resolved_font[parent_slot as usize];

        let ctx_w = self.make_ctx(parent_rect[2], viewport, parent_font);
        let ctx_h = self.make_ctx(parent_rect[3], viewport, parent_font);
        let pad = parent_style.padding.resolve_physical(parent_dir, &ctx_w, &ctx_h);

        let content_x = parent_rect[0] + pad.left;
        let content_y = parent_rect[1] + pad.top;
        let content_w = (parent_rect[2] - pad.left - pad.right).max(0.0);
        let content_h = (parent_rect[3] - pad.top - pad.bottom).max(0.0);
        let content_rect = [content_x, content_y, content_w, content_h];

        match parent_style.display {
            DisplayMode::Flex => {
                self.layout_flex_children(parent_slot, content_rect, parent_dir, viewport);
            }
            DisplayMode::Grid => {
                self.layout_grid_children(parent_slot, content_rect, parent_dir, viewport);
            }
            DisplayMode::Anchored => {
                self.layout_unanchored_defaults(parent_slot, content_rect, parent_dir, viewport);
            }
        }

        // Resolve anchored children in dependency order before recursing into their children.
        self.layout_anchored_children(parent_slot, content_rect, parent_dir, viewport);

        // Recurse into direct children using intrusive linked list (zero allocations).
        let mut child = self.tree.nodes[parent_slot as usize].first_child;
        while let Some(c) = child {
            let next = self.tree.nodes[c as usize].next_sibling;
            self.layout_children_recursive(c, viewport);
            child = next;
        }
    }

    fn layout_unanchored_defaults(
        &mut self,
        parent_slot: u32,
        content_rect: [f32; 4],
        parent_dir: Direction,
        viewport: LayoutViewport,
    ) {
        let mut child = self.tree.nodes[parent_slot as usize].first_child;
        while let Some(c) = child {
            let cs = self.tree.nodes[c as usize].style;
            if !cs.has_anchors() {
                let (w, h, m) = self.resolve_standalone_size(c, content_rect, parent_dir, viewport);
                let x = match parent_dir {
                    Direction::Ltr => content_rect[0] + m.left,
                    Direction::Rtl => content_rect[0] + content_rect[2] - m.right - w,
                };
                let y = content_rect[1] + m.top;
                self.results[c as usize].rect = [x, y, w, h];
                self.results[c as usize].resolved_direction = self.resolved_dir[c as usize];
            }
            child = self.tree.nodes[c as usize].next_sibling;
        }
    }

    fn layout_flex_children(
        &mut self,
        parent_slot: u32,
        content_rect: [f32; 4],
        parent_dir: Direction,
        viewport: LayoutViewport,
    ) {
        let p_style = self.tree.nodes[parent_slot as usize].style;
        let p_font = self.resolved_font[parent_slot as usize];
        let ctx_pw = self.make_ctx(content_rect[2], viewport, p_font);
        let ctx_ph = self.make_ctx(content_rect[3], viewport, p_font);

        let is_row = matches!(
            p_style.flex_direction,
            FlexDirection::Row | FlexDirection::RowReverse
        );
        let is_rev = matches!(
            p_style.flex_direction,
            FlexDirection::RowReverse | FlexDirection::ColumnReverse
        );
        let flip_main = if is_row {
            (parent_dir == Direction::Rtl) ^ is_rev
        } else {
            is_rev
        };
        let wrap_reverse = p_style.flex_wrap == FlexWrap::WrapReverse;
        let flip_cross = if is_row {
            wrap_reverse
        } else {
            (parent_dir == Direction::Rtl) ^ wrap_reverse
        };

        let container_main = if is_row { content_rect[2] } else { content_rect[3] };
        let container_cross = if is_row { content_rect[3] } else { content_rect[2] };
        let main_gap = if is_row {
            p_style.column_gap.resolve(&ctx_pw).unwrap_or(0.0).max(0.0)
        } else {
            p_style.row_gap.resolve(&ctx_ph).unwrap_or(0.0).max(0.0)
        };
        let cross_gap = if is_row {
            p_style.row_gap.resolve(&ctx_ph).unwrap_or(0.0).max(0.0)
        } else {
            p_style.column_gap.resolve(&ctx_pw).unwrap_or(0.0).max(0.0)
        };

        let item_base = self.scratch_items.len();
        let line_base = self.scratch_lines.len();

        let mut child = self.tree.nodes[parent_slot as usize].first_child;
        while let Some(c) = child {
            let cs = self.tree.nodes[c as usize].style;
            if !cs.has_anchors() {
                let cf = self.resolved_font[c as usize];
                let ccw = self.make_ctx(content_rect[2], viewport, cf);
                let cch = self.make_ctx(content_rect[3], viewport, cf);
                let m = cs.margin.resolve_physical(parent_dir, &ccw, &cch);

                let (margin_main_start, margin_main_end, margin_cross_start, margin_cross_end) =
                    if is_row {
                        if flip_main {
                            (m.right, m.left, m.top, m.bottom)
                        } else {
                            (m.left, m.right, m.top, m.bottom)
                        }
                    } else if flip_cross {
                        (m.top, m.bottom, m.right, m.left)
                    } else {
                        (m.top, m.bottom, m.left, m.right)
                    };

                let (main_len, cross_len, min_main, max_main, min_cross, max_cross, intr_main, intr_cross) =
                    if is_row {
                        (
                            if cs.flex_basis.is_auto() { cs.width } else { cs.flex_basis },
                            cs.height,
                            resolve_min(cs.min_width, &ccw),
                            resolve_max(cs.max_width, &ccw),
                            resolve_min(cs.min_height, &cch),
                            resolve_max(cs.max_height, &cch),
                            self.intrinsic_w[c as usize],
                            self.intrinsic_h[c as usize],
                        )
                    } else {
                        (
                            if cs.flex_basis.is_auto() { cs.height } else { cs.flex_basis },
                            cs.width,
                            resolve_min(cs.min_height, &cch),
                            resolve_max(cs.max_height, &cch),
                            resolve_min(cs.min_width, &ccw),
                            resolve_max(cs.max_width, &ccw),
                            self.intrinsic_h[c as usize],
                            self.intrinsic_w[c as usize],
                        )
                    };

                let main_ctx = if is_row { &ccw } else { &cch };
                let cross_ctx = if is_row { &cch } else { &ccw };

                let mut flex_grow = cs.flex_grow.max(0.0);
                let raw_base_main = if let Some(fr_w) = main_len.fr_value() {
                    if flex_grow == 0.0 {
                        flex_grow = fr_w.max(0.0);
                    }
                    0.0
                } else {
                    main_len.resolve(main_ctx).unwrap_or(intr_main)
                };

                let cross_is_auto = cross_len.is_auto() || cross_len.fr_value().is_some();
                let main_is_auto = main_len.is_auto() || main_len.fr_value().is_some();
                let mut base_cross = cross_len.resolve(cross_ctx).unwrap_or(intr_cross);
                let mut base_main = clamp_bounds(raw_base_main, min_main, max_main);
                base_cross = clamp_bounds(base_cross, min_cross, max_cross);

                // If aspect_ratio is set, apply full aspect-ratio + min/max transfer.
                if let Some(ratio) = cs.aspect_ratio
                    && ratio > 0.0
                {
                    if is_row {
                        let (nw, nh) = apply_aspect_and_bounds(
                            base_main,
                            base_cross,
                            main_is_auto,
                            cross_is_auto,
                            Some(ratio),
                            min_main,
                            max_main,
                            min_cross,
                            max_cross,
                        );
                        base_main = nw;
                        base_cross = nh;
                    } else {
                        let (nw, nh) = apply_aspect_and_bounds(
                            base_cross,
                            base_main,
                            cross_is_auto,
                            main_is_auto,
                            Some(ratio),
                            min_cross,
                            max_cross,
                            min_main,
                            max_main,
                        );
                        base_cross = nw;
                        base_main = nh;
                    }
                }

                self.scratch_items.push(FlexItem {
                    slot: c,
                    base_main,
                    main_size: base_main,
                    cross_size: base_cross,
                    min_main,
                    max_main,
                    min_cross,
                    max_cross,
                    margin_main_start,
                    margin_main_end,
                    margin_cross_start,
                    margin_cross_end,
                    flex_grow,
                    flex_shrink: cs.flex_shrink.max(0.0),
                    cross_is_auto,
                    frozen: false,
                    align: cs.align_self.unwrap_or(p_style.align_items),
                });
            }
            child = self.tree.nodes[c as usize].next_sibling;
        }

        let item_end = self.scratch_items.len();
        if item_end == item_base {
            return;
        }

        // Partition items into flex lines.
        if p_style.flex_wrap == FlexWrap::NoWrap {
            self.scratch_lines.push(FlexLine {
                start_idx: item_base,
                end_idx: item_end,
                cross_size: 0.0,
            });
        } else {
            let mut cur_start = item_base;
            let mut cur_used = 0.0f32;
            for i in item_base..item_end {
                let it = self.scratch_items[i];
                let outer = it.base_main + it.margin_main_start + it.margin_main_end;
                let extra_gap = if i > cur_start { main_gap } else { 0.0 };
                if i > cur_start && cur_used + extra_gap + outer > container_main + 1e-3 {
                    self.scratch_lines.push(FlexLine {
                        start_idx: cur_start,
                        end_idx: i,
                        cross_size: 0.0,
                    });
                    cur_start = i;
                    cur_used = outer;
                } else {
                    cur_used += extra_gap + outer;
                }
            }
            self.scratch_lines.push(FlexLine {
                start_idx: cur_start,
                end_idx: item_end,
                cross_size: 0.0,
            });
        }

        let line_end = self.scratch_lines.len();
        let single_line = line_end - line_base == 1;

        // Solve flexible main sizes + line cross sizes for each flex line.
        for li in line_base..line_end {
            let line = self.scratch_lines[li];
            let count = line.end_idx - line.start_idx;
            let gap_total = if count > 1 {
                main_gap * (count - 1) as f32
            } else {
                0.0
            };

            let mut used_base = gap_total;
            for it in &self.scratch_items[line.start_idx..line.end_idx] {
                used_base += it.base_main + it.margin_main_start + it.margin_main_end;
            }
            let initial_free = container_main - used_base;

            // Freeze-loop flex grow/shrink distribution (zero heap allocations).
            if initial_free > 0.0 {
                let items = &mut self.scratch_items[line.start_idx..line.end_idx];
                for it in items.iter_mut() {
                    it.frozen = it.flex_grow <= 0.0;
                }
                for _ in 0..count {
                    let mut rem_free = container_main - gap_total;
                    let mut total_grow = 0.0f32;
                    for it in items.iter() {
                        rem_free -= it.margin_main_start + it.margin_main_end;
                        if it.frozen {
                            rem_free -= it.main_size;
                        } else {
                            rem_free -= it.base_main;
                            total_grow += it.flex_grow;
                        }
                    }
                    if rem_free <= 1e-4 || total_grow <= 0.0 {
                        break;
                    }
                    let mut newly_frozen = false;
                    for it in items.iter_mut() {
                        if !it.frozen {
                            let target = it.base_main + rem_free * (it.flex_grow / total_grow);
                            let clamped = clamp_bounds(target, it.min_main, it.max_main);
                            if (clamped - target).abs() > 1e-4 {
                                it.frozen = true;
                                newly_frozen = true;
                            }
                            it.main_size = clamped;
                        }
                    }
                    if !newly_frozen {
                        break;
                    }
                }
            } else if initial_free < 0.0 {
                let items = &mut self.scratch_items[line.start_idx..line.end_idx];
                for it in items.iter_mut() {
                    it.frozen = it.flex_shrink <= 0.0 || it.base_main <= 0.0;
                }
                for _ in 0..count {
                    let mut rem_deficit = gap_total - container_main;
                    let mut total_scaled_shrink = 0.0f32;
                    for it in items.iter() {
                        rem_deficit += it.margin_main_start + it.margin_main_end;
                        if it.frozen {
                            rem_deficit += it.main_size;
                        } else {
                            rem_deficit += it.base_main;
                            total_scaled_shrink += it.flex_shrink * it.base_main;
                        }
                    }
                    if rem_deficit <= 1e-4 || total_scaled_shrink <= 0.0 {
                        break;
                    }
                    let mut newly_frozen = false;
                    for it in items.iter_mut() {
                        if !it.frozen {
                            let weight = (it.flex_shrink * it.base_main) / total_scaled_shrink;
                            let target = it.base_main - rem_deficit * weight;
                            let clamped = clamp_bounds(target, it.min_main, it.max_main);
                            if (clamped - target).abs() > 1e-4 {
                                it.frozen = true;
                                newly_frozen = true;
                            }
                            it.main_size = clamped;
                        }
                    }
                    if !newly_frozen {
                        break;
                    }
                }
            }

            // Recompute cross size if aspect_ratio links cross to the flexed main size.
            let mut max_line_cross = 0.0f32;
            for it in &mut self.scratch_items[line.start_idx..line.end_idx] {
                let cs = &self.tree.nodes[it.slot as usize].style;
                if let Some(ratio) = cs.aspect_ratio
                    && ratio > 0.0
                    && it.cross_is_auto
                {
                    let target_cross = if is_row {
                        it.main_size / ratio
                    } else {
                        it.main_size * ratio
                    };
                    it.cross_size = clamp_bounds(target_cross, it.min_cross, it.max_cross);
                }
                let outer_cross = it.cross_size + it.margin_cross_start + it.margin_cross_end;
                max_line_cross = max_line_cross.max(outer_cross);
            }

            self.scratch_lines[li].cross_size = if single_line && !p_style.height.is_auto() && is_row
                || single_line && !p_style.width.is_auto() && !is_row
                || single_line && self.tree.nodes[parent_slot as usize].parent.is_none()
            {
                container_cross
            } else {
                max_line_cross
            };
        }

        // Place lines along cross axis and items along main axis.
        let mut cross_cursor = 0.0f32;
        for li in line_base..line_end {
            let line = self.scratch_lines[li];
            let count = line.end_idx - line.start_idx;
            let gap_total = if count > 1 {
                main_gap * (count - 1) as f32
            } else {
                0.0
            };

            let mut used_main = gap_total;
            for it in &self.scratch_items[line.start_idx..line.end_idx] {
                used_main += it.main_size + it.margin_main_start + it.margin_main_end;
            }
            let remaining = container_main - used_main;

            let (mut main_cursor, step_gap) = match p_style.justify_content {
                JustifyContent::Start => (0.0, main_gap),
                JustifyContent::End => (remaining, main_gap),
                JustifyContent::Center => (remaining * 0.5, main_gap),
                JustifyContent::SpaceBetween => {
                    if count > 1 {
                        (0.0, main_gap + remaining.max(0.0) / (count - 1) as f32)
                    } else {
                        (0.0, main_gap)
                    }
                }
                JustifyContent::SpaceAround => {
                    let extra = remaining.max(0.0) / count as f32;
                    (extra * 0.5, main_gap + extra)
                }
                JustifyContent::SpaceEvenly => {
                    let extra = remaining.max(0.0) / (count + 1) as f32;
                    (extra, main_gap + extra)
                }
            };

            for idx in line.start_idx..line.end_idx {
                let it = self.scratch_items[idx];
                let item_main_pos = main_cursor + it.margin_main_start;
                main_cursor += it.margin_main_start + it.main_size + it.margin_main_end + step_gap;

                let mut item_cross_size = it.cross_size;
                let cs = &self.tree.nodes[it.slot as usize].style;
                if it.align == AlignItems::Stretch && it.cross_is_auto && cs.aspect_ratio.is_none() {
                    let stretched =
                        (line.cross_size - it.margin_cross_start - it.margin_cross_end).max(0.0);
                    item_cross_size = clamp_bounds(stretched, it.min_cross, it.max_cross);
                }

                let avail_cross = line.cross_size
                    - (item_cross_size + it.margin_cross_start + it.margin_cross_end);
                let item_cross_pos = match it.align {
                    AlignItems::Start | AlignItems::Stretch => cross_cursor + it.margin_cross_start,
                    AlignItems::End => cross_cursor + it.margin_cross_start + avail_cross,
                    AlignItems::Center => cross_cursor + it.margin_cross_start + avail_cross * 0.5,
                };

                let phys_main = if flip_main {
                    if is_row {
                        content_rect[0] + content_rect[2] - item_main_pos - it.main_size
                    } else {
                        content_rect[1] + content_rect[3] - item_main_pos - it.main_size
                    }
                } else if is_row {
                    content_rect[0] + item_main_pos
                } else {
                    content_rect[1] + item_main_pos
                };

                let phys_cross = if flip_cross {
                    if is_row {
                        content_rect[1] + content_rect[3] - item_cross_pos - item_cross_size
                    } else {
                        content_rect[0] + content_rect[2] - item_cross_pos - item_cross_size
                    }
                } else if is_row {
                    content_rect[1] + item_cross_pos
                } else {
                    content_rect[0] + item_cross_pos
                };

                self.results[it.slot as usize].rect = if is_row {
                    [phys_main, phys_cross, it.main_size, item_cross_size]
                } else {
                    [phys_cross, phys_main, item_cross_size, it.main_size]
                };
                self.results[it.slot as usize].resolved_direction = self.resolved_dir[it.slot as usize];
            }

            cross_cursor += line.cross_size + cross_gap;
        }

        self.scratch_items.truncate(item_base);
        self.scratch_lines.truncate(line_base);
    }

    fn layout_grid_children(
        &mut self,
        parent_slot: u32,
        content_rect: [f32; 4],
        parent_dir: Direction,
        viewport: LayoutViewport,
    ) {
        let p_style = self.tree.nodes[parent_slot as usize].style;
        let p_font = self.resolved_font[parent_slot as usize];
        let ctx_pw = self.make_ctx(content_rect[2], viewport, p_font);
        let ctx_ph = self.make_ctx(content_rect[3], viewport, p_font);

        let col_gap = p_style.column_gap.resolve(&ctx_pw).unwrap_or(0.0).max(0.0);
        let row_gap = p_style.row_gap.resolve(&ctx_ph).unwrap_or(0.0).max(0.0);

        let explicit_cols_len = self.tree.nodes[parent_slot as usize].grid_cols.len as usize;
        let explicit_rows_len = self.tree.nodes[parent_slot as usize].grid_rows.len as usize;
        let num_cols = explicit_cols_len.max(1);

        let grid_item_base = self.scratch_grid_items.len();

        // Pass A: place explicit items first, then auto-place remaining flow items.
        let mut child = self.tree.nodes[parent_slot as usize].first_child;
        let mut max_row_used = explicit_rows_len;
        let mut max_col_used = num_cols;

        while let Some(c) = child {
            let cs = self.tree.nodes[c as usize].style;
            if !cs.has_anchors() {
                let col_span = cs.grid_col_span.max(1).min(max_col_used as u16);
                let row_span = cs.grid_row_span.max(1);
                if let (Some(r), Some(col)) = (cs.grid_row, cs.grid_column) {
                    let span = GridCellSpan {
                        row: r,
                        col,
                        row_span,
                        col_span,
                    };
                    max_row_used = max_row_used.max((r + row_span) as usize);
                    max_col_used = max_col_used.max((col + col_span) as usize);
                    self.scratch_grid_items.push((c, span));
                }
            }
            child = self.tree.nodes[c as usize].next_sibling;
        }

        // Auto-place remaining items in row-major order without overlapping explicit items.
        let mut auto_r: u16 = 0;
        let mut auto_c: u16 = 0;
        child = self.tree.nodes[parent_slot as usize].first_child;
        while let Some(c) = child {
            let cs = self.tree.nodes[c as usize].style;
            if !cs.has_anchors() && (cs.grid_row.is_none() || cs.grid_column.is_none()) {
                let col_span = cs.grid_col_span.max(1).min(num_cols as u16);
                let row_span = cs.grid_row_span.max(1);

                let (placed_r, placed_c) = match (cs.grid_row, cs.grid_column) {
                    (Some(r), None) => {
                        let mut col_cursor = 0u16;
                        while col_cursor + col_span <= num_cols as u16
                            && grid_overlaps(
                                &self.scratch_grid_items[grid_item_base..],
                                r,
                                col_cursor,
                                row_span,
                                col_span,
                            )
                        {
                            col_cursor += 1;
                        }
                        (r, col_cursor)
                    }
                    (None, Some(col)) => {
                        let mut row_cursor = 0u16;
                        while grid_overlaps(
                            &self.scratch_grid_items[grid_item_base..],
                            row_cursor,
                            col,
                            row_span,
                            col_span,
                        ) {
                            row_cursor += 1;
                        }
                        (row_cursor, col)
                    }
                    (None, None) => {
                        loop {
                            if auto_c + col_span > num_cols as u16 {
                                auto_r += 1;
                                auto_c = 0;
                                continue;
                            }
                            if !grid_overlaps(
                                &self.scratch_grid_items[grid_item_base..],
                                auto_r,
                                auto_c,
                                row_span,
                                col_span,
                            ) {
                                let res = (auto_r, auto_c);
                                auto_c += col_span;
                                break res;
                            }
                            auto_c += 1;
                        }
                    }
                    (Some(_), Some(_)) => unreachable!(),
                };

                max_row_used = max_row_used.max((placed_r + row_span) as usize);
                max_col_used = max_col_used.max((placed_c + col_span) as usize);
                self.scratch_grid_items.push((
                    c,
                    GridCellSpan {
                        row: placed_r,
                        col: placed_c,
                        row_span,
                        col_span,
                    },
                ));
            }
            child = self.tree.nodes[c as usize].next_sibling;
        }

        let grid_item_end = self.scratch_grid_items.len();
        if grid_item_end == grid_item_base {
            return;
        }

        // Resolve column tracks.
        let col_base = self.scratch_col_tracks.len();
        for ci in 0..max_col_used {
            let len = if explicit_cols_len == 0 {
                Length::Fr(1.0)
            } else if ci < explicit_cols_len {
                self.tree.grid_cols(parent_slot)[ci]
            } else {
                p_style.grid_auto_column
            };
            let track = init_grid_track(len, &ctx_pw);
            self.scratch_col_tracks.push(track);
        }
        // Size `Auto` column tracks from single-column items' intrinsic widths.
        for &(c_slot, span) in &self.scratch_grid_items[grid_item_base..grid_item_end] {
            if span.col_span == 1 {
                let col_idx = col_base + span.col as usize;
                if self.scratch_col_tracks[col_idx].is_auto {
                    let cs = &self.tree.nodes[c_slot as usize].style;
                    let cf = self.resolved_font[c_slot as usize];
                    let ccw = self.make_ctx(content_rect[2], viewport, cf);
                    let cch = self.make_ctx(content_rect[3], viewport, cf);
                    let m = cs.margin.resolve_physical(parent_dir, &ccw, &cch);
                    let need = self.intrinsic_w[c_slot as usize] + m.left + m.right;
                    self.scratch_col_tracks[col_idx].size =
                        self.scratch_col_tracks[col_idx].size.max(need);
                }
            }
        }
        distribute_fr_tracks(
            &mut self.scratch_col_tracks[col_base..col_base + max_col_used],
            content_rect[2],
            col_gap,
            parent_dir == Direction::Rtl,
        );

        // Resolve row tracks.
        let row_base = self.scratch_row_tracks.len();
        let effective_rows = max_row_used.max(1);
        for ri in 0..effective_rows {
            let len = if ri < explicit_rows_len {
                self.tree.grid_rows(parent_slot)[ri]
            } else {
                p_style.grid_auto_row
            };
            let track = init_grid_track(len, &ctx_ph);
            self.scratch_row_tracks.push(track);
        }
        // Size `Auto` row tracks from single-row items' intrinsic/resolved heights.
        for &(c_slot, span) in &self.scratch_grid_items[grid_item_base..grid_item_end] {
            if span.row_span == 1 {
                let row_idx = row_base + span.row as usize;
                if self.scratch_row_tracks[row_idx].is_auto {
                    let cs = &self.tree.nodes[c_slot as usize].style;
                    let cf = self.resolved_font[c_slot as usize];
                    let ccw = self.make_ctx(content_rect[2], viewport, cf);
                    let cch = self.make_ctx(content_rect[3], viewport, cf);
                    let m = cs.margin.resolve_physical(parent_dir, &ccw, &cch);
                    // Compute cell width in case aspect_ratio determines height!
                    let cell_w = span_extent(
                        &self.scratch_col_tracks[col_base..col_base + max_col_used],
                        span.col as usize,
                        span.col_span as usize,
                        col_gap,
                    );
                    let mut item_h = self.intrinsic_h[c_slot as usize];
                    if let Some(ratio) = cs.aspect_ratio
                        && ratio > 0.0
                        && cs.height.is_auto()
                    {
                        let w_est = cs
                            .width
                            .resolve(&self.make_ctx(cell_w, viewport, cf))
                            .unwrap_or((cell_w - m.left - m.right).max(0.0));
                        item_h = w_est / ratio;
                    }
                    let need = item_h + m.top + m.bottom;
                    self.scratch_row_tracks[row_idx].size =
                        self.scratch_row_tracks[row_idx].size.max(need);
                }
            }
        }
        distribute_fr_tracks(
            &mut self.scratch_row_tracks[row_base..row_base + effective_rows],
            content_rect[3],
            row_gap,
            false,
        );

        // Place each grid item inside its spanned cell rect.
        let col_tracks = &self.scratch_col_tracks[col_base..col_base + max_col_used];
        let row_tracks = &self.scratch_row_tracks[row_base..row_base + effective_rows];

        for i in grid_item_base..grid_item_end {
            let (c_slot, span) = self.scratch_grid_items[i];
            let cs = self.tree.nodes[c_slot as usize].style;
            let cf = self.resolved_font[c_slot as usize];

            let cell_w = span_extent(col_tracks, span.col as usize, span.col_span as usize, col_gap);
            let cell_h = span_extent(row_tracks, span.row as usize, span.row_span as usize, row_gap);
            let cell_x = content_rect[0]
                + if parent_dir == Direction::Rtl {
                    let first_col_end =
                        col_tracks[span.col as usize].offset + col_tracks[span.col as usize].size;
                    first_col_end - cell_w
                } else {
                    col_tracks[span.col as usize].offset
                };
            let cell_y = content_rect[1] + row_tracks[span.row as usize].offset;

            let ccw = self.make_ctx(cell_w, viewport, cf);
            let cch = self.make_ctx(cell_h, viewport, cf);
            let m = cs.margin.resolve_physical(parent_dir, &ccw, &cch);

            let align_h = cs.align_self.unwrap_or(p_style.align_items);
            let align_v = cs.align_self.unwrap_or(p_style.align_items);

            let w_auto = cs.width.is_auto();
            let h_auto = cs.height.is_auto();
            let raw_w = cs.width.resolve(&ccw).unwrap_or_else(|| {
                if align_h == AlignItems::Stretch {
                    (cell_w - m.left - m.right).max(0.0)
                } else {
                    self.intrinsic_w[c_slot as usize]
                }
            });
            let raw_h = cs.height.resolve(&cch).unwrap_or_else(|| {
                if align_v == AlignItems::Stretch {
                    (cell_h - m.top - m.bottom).max(0.0)
                } else {
                    self.intrinsic_h[c_slot as usize]
                }
            });

            let (w, h) = apply_aspect_and_bounds(
                raw_w,
                raw_h,
                w_auto,
                h_auto,
                cs.aspect_ratio,
                resolve_min(cs.min_width, &ccw),
                resolve_max(cs.max_width, &ccw),
                resolve_min(cs.min_height, &cch),
                resolve_max(cs.max_height, &cch),
            );

            let avail_x = cell_w - (w + m.left + m.right);
            let x = match (align_h, parent_dir) {
                (AlignItems::Start | AlignItems::Stretch, Direction::Ltr) => cell_x + m.left,
                (AlignItems::Start | AlignItems::Stretch, Direction::Rtl) => {
                    cell_x + cell_w - m.right - w
                }
                (AlignItems::End, Direction::Ltr) => cell_x + m.left + avail_x,
                (AlignItems::End, Direction::Rtl) => cell_x + m.left,
                (AlignItems::Center, _) => cell_x + m.left + avail_x * 0.5,
            };

            let avail_y = cell_h - (h + m.top + m.bottom);
            let y = match align_v {
                AlignItems::Start | AlignItems::Stretch => cell_y + m.top,
                AlignItems::End => cell_y + m.top + avail_y,
                AlignItems::Center => cell_y + m.top + avail_y * 0.5,
            };

            self.results[c_slot as usize].rect = [x, y, w, h];
            self.results[c_slot as usize].resolved_direction = self.resolved_dir[c_slot as usize];
        }

        self.scratch_grid_items.truncate(grid_item_base);
        self.scratch_col_tracks.truncate(col_base);
        self.scratch_row_tracks.truncate(row_base);
    }

    fn layout_anchored_children(
        &mut self,
        parent_slot: u32,
        content_rect: [f32; 4],
        parent_dir: Direction,
        viewport: LayoutViewport,
    ) {
        self.scratch_anchors.clear();
        let mut child = self.tree.nodes[parent_slot as usize].first_child;
        while let Some(c) = child {
            if self.tree.nodes[c as usize].style.has_anchors() {
                self.scratch_anchors.push(c);
            }
            child = self.tree.nodes[c as usize].next_sibling;
        }
        if self.scratch_anchors.is_empty() {
            return;
        }

        // Topologically sort anchored siblings so A resolves before B when B attaches to A.
        self.scratch_anchor_state.clear();
        self.scratch_anchor_state
            .resize(self.scratch_anchors.len(), 0);
        self.scratch_anchor_order.clear();

        for i in 0..self.scratch_anchors.len() {
            if self.scratch_anchor_state[i] == 0 {
                self.topo_visit_anchor(i);
            }
        }

        for idx in 0..self.scratch_anchor_order.len() {
            let slot = self.scratch_anchor_order[idx];
            let (mut w, mut h, m) =
                self.resolve_standalone_size(slot, content_rect, parent_dir, viewport);
            let mut x = match parent_dir {
                Direction::Ltr => content_rect[0] + m.left,
                Direction::Rtl => content_rect[0] + content_rect[2] - m.right - w,
            };
            let mut y = content_rect[1] + m.top;

            let mut deferred = false;
            self.solve_node_anchors(
                slot,
                content_rect,
                parent_dir,
                viewport,
                &mut x,
                &mut y,
                &mut w,
                &mut h,
                &mut deferred,
            );
            if deferred {
                self.scratch_deferred.push(slot);
            }

            self.results[slot as usize].rect = [x, y, w, h];
            self.results[slot as usize].resolved_direction = self.resolved_dir[slot as usize];
        }
    }

    fn topo_visit_anchor(&mut self, idx: usize) {
        self.scratch_anchor_state[idx] = 1;
        let slot = self.scratch_anchors[idx];
        let anchors = self.tree.nodes[slot as usize].style.anchors;
        for c in anchors.into_iter().flatten() {
            if let AnchorTarget::Node(target_id) = c.target
                && self.tree.pool.contains(target_id)
            {
                let target_slot = target_id.index();
                if let Some(dep_idx) = self
                    .scratch_anchors
                    .iter()
                    .position(|&s| s == target_slot)
                    && self.scratch_anchor_state[dep_idx] == 0
                {
                    self.topo_visit_anchor(dep_idx);
                }
            }
        }
        self.scratch_anchor_state[idx] = 2;
        self.scratch_anchor_order.push(slot);
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_node_anchors(
        &self,
        slot: u32,
        parent_content: [f32; 4],
        parent_dir: Direction,
        viewport: LayoutViewport,
        x: &mut f32,
        y: &mut f32,
        w: &mut f32,
        h: &mut f32,
        deferred: &mut bool,
    ) {
        let style = &self.tree.nodes[slot as usize].style;
        let font_px = self.resolved_font[slot as usize];
        let ctx_w = self.make_ctx(parent_content[2], viewport, font_px);
        let ctx_h = self.make_ctx(parent_content[3], viewport, font_px);

        let mut left_anchor: Option<f32> = None;
        let mut right_anchor: Option<f32> = None;
        let mut center_x_anchor: Option<f32> = None;
        let mut top_anchor: Option<f32> = None;
        let mut bottom_anchor: Option<f32> = None;
        let mut center_y_anchor: Option<f32> = None;

        for constraint in style.anchors.into_iter().flatten() {
            let target_rect = match constraint.target {
                AnchorTarget::Parent => parent_content,
                AnchorTarget::Node(tid) => {
                    if !self.tree.pool.contains(tid) {
                        continue;
                    }
                    let t_slot = tid.index();
                    let tr = self.results[t_slot as usize].rect;
                    // If target hasn't been laid out yet (zero rect on cross-subtree node), defer.
                    if tr == [0.0; 4] && !self.is_sibling_or_ancestor(slot, t_slot) {
                        *deferred = true;
                        continue;
                    }
                    tr
                }
            };

            let ctx = if constraint.node_edge.is_horizontal() {
                &ctx_w
            } else {
                &ctx_h
            };
            let raw_offset = constraint.offset.resolve(ctx).unwrap_or(0.0);
            let signed_offset = if parent_dir == Direction::Rtl
                && constraint.node_edge.is_logical_horizontal()
            {
                -raw_offset
            } else {
                raw_offset
            };

            let target_pos = eval_rect_edge(target_rect, constraint.target_edge, parent_dir);
            let pos = target_pos + signed_offset;

            match constraint.node_edge.to_physical(parent_dir) {
                AnchorEdge::Left => left_anchor = Some(pos),
                AnchorEdge::Right => right_anchor = Some(pos),
                AnchorEdge::CenterX => center_x_anchor = Some(pos),
                AnchorEdge::Top => top_anchor = Some(pos),
                AnchorEdge::Bottom => bottom_anchor = Some(pos),
                AnchorEdge::CenterY => center_y_anchor = Some(pos),
                AnchorEdge::Start | AnchorEdge::End => unreachable!(),
            }
        }

        let mut w_fixed = !style.width.is_auto();
        let mut h_fixed = !style.height.is_auto();

        if let (Some(lx), Some(rx)) = (left_anchor, right_anchor)
            && style.width.is_auto()
        {
            *w = (rx - lx).max(0.0);
            w_fixed = true;
        }
        if let (Some(ty), Some(by)) = (top_anchor, bottom_anchor)
            && style.height.is_auto()
        {
            *h = (by - ty).max(0.0);
            h_fixed = true;
        }

        let (nw, nh) = apply_aspect_and_bounds(
            *w,
            *h,
            !w_fixed,
            !h_fixed,
            style.aspect_ratio,
            resolve_min(style.min_width, &ctx_w),
            resolve_max(style.max_width, &ctx_w),
            resolve_min(style.min_height, &ctx_h),
            resolve_max(style.max_height, &ctx_h),
        );
        *w = nw;
        *h = nh;

        if let Some(lx) = left_anchor {
            *x = lx;
        } else if let Some(rx) = right_anchor {
            *x = rx - *w;
        } else if let Some(cx) = center_x_anchor {
            *x = cx - *w * 0.5;
        }

        if let Some(ty) = top_anchor {
            *y = ty;
        } else if let Some(by) = bottom_anchor {
            *y = by - *h;
        } else if let Some(cy) = center_y_anchor {
            *y = cy - *h * 0.5;
        }
    }

    fn resolve_deferred_anchors(&mut self, viewport: LayoutViewport) {
        let count = self.scratch_deferred.len();
        for i in 0..count {
            let slot = self.scratch_deferred[i];
            let parent = self.tree.nodes[slot as usize].parent;
            let (parent_content, parent_dir) = match parent {
                Some(p) => {
                    let pr = self.results[p as usize].rect;
                    let ps = self.tree.nodes[p as usize].style;
                    let pd = self.resolved_dir[p as usize];
                    let pf = self.resolved_font[p as usize];
                    let pad = ps.padding.resolve_physical(
                        pd,
                        &self.make_ctx(pr[2], viewport, pf),
                        &self.make_ctx(pr[3], viewport, pf),
                    );
                    (
                        [
                            pr[0] + pad.left,
                            pr[1] + pad.top,
                            (pr[2] - pad.left - pad.right).max(0.0),
                            (pr[3] - pad.top - pad.bottom).max(0.0),
                        ],
                        pd,
                    )
                }
                None => ([0.0, 0.0, viewport.width, viewport.height], Direction::Ltr),
            };

            let old = self.results[slot as usize].rect;
            let mut x = old[0];
            let mut y = old[1];
            let mut w = old[2];
            let mut h = old[3];
            let mut ignored = false;
            self.solve_node_anchors(
                slot,
                parent_content,
                parent_dir,
                viewport,
                &mut x,
                &mut y,
                &mut w,
                &mut h,
                &mut ignored,
            );
            let dx = x - old[0];
            let dy = y - old[1];
            self.results[slot as usize].rect = [x, y, w, h];

            if dx.abs() > 1e-5 || dy.abs() > 1e-5 {
                self.shift_children_subtree(slot, dx, dy);
            }
        }
    }

    fn shift_children_subtree(&mut self, root_slot: u32, dx: f32, dy: f32) {
        self.shift_stack.clear();
        let mut child = self.tree.nodes[root_slot as usize].first_child;
        while let Some(c) = child {
            self.shift_stack.push(c);
            child = self.tree.nodes[c as usize].next_sibling;
        }
        while let Some(s) = self.shift_stack.pop() {
            self.results[s as usize].rect[0] += dx;
            self.results[s as usize].rect[1] += dy;
            let mut c = self.tree.nodes[s as usize].first_child;
            while let Some(ch) = c {
                self.shift_stack.push(ch);
                c = self.tree.nodes[ch as usize].next_sibling;
            }
        }
    }

    fn is_sibling_or_ancestor(&self, slot: u32, candidate: u32) -> bool {
        let p = self.tree.nodes[slot as usize].parent;
        if self.tree.nodes[candidate as usize].parent == p {
            return true;
        }
        let mut cur = p;
        while let Some(anc) = cur {
            if anc == candidate {
                return true;
            }
            cur = self.tree.nodes[anc as usize].parent;
        }
        false
    }

    fn resolve_standalone_size(
        &self,
        slot: u32,
        content_rect: [f32; 4],
        parent_dir: Direction,
        viewport: LayoutViewport,
    ) -> (f32, f32, PhysicalEdges) {
        let cs = &self.tree.nodes[slot as usize].style;
        let cf = self.resolved_font[slot as usize];
        let ccw = self.make_ctx(content_rect[2], viewport, cf);
        let cch = self.make_ctx(content_rect[3], viewport, cf);
        let m = cs.margin.resolve_physical(parent_dir, &ccw, &cch);

        let w_auto = cs.width.is_auto();
        let h_auto = cs.height.is_auto();
        let raw_w = cs.width.resolve(&ccw).unwrap_or(self.intrinsic_w[slot as usize]);
        let raw_h = cs.height.resolve(&cch).unwrap_or(self.intrinsic_h[slot as usize]);

        let (w, h) = apply_aspect_and_bounds(
            raw_w,
            raw_h,
            w_auto,
            h_auto,
            cs.aspect_ratio,
            resolve_min(cs.min_width, &ccw),
            resolve_max(cs.max_width, &ccw),
            resolve_min(cs.min_height, &cch),
            resolve_max(cs.max_height, &cch),
        );
        (w, h, m)
    }

    fn finalize_outputs(&mut self, viewport: LayoutViewport) {
        let scale = if viewport.dpi_scale > 0.0 {
            viewport.dpi_scale
        } else {
            1.0
        };
        for (slot, node) in self.tree.nodes.iter().enumerate() {
            if !node.alive {
                continue;
            }
            let r = self.results[slot].rect;
            let hit_box = if node.style.interactive {
                expand_hit_slop(r, MIN_TOUCH_TARGET_DP)
            } else {
                r
            };
            self.results[slot].hit_box = hit_box;
            self.results[slot].physical_rect = [
                r[0] * scale,
                r[1] * scale,
                r[2] * scale,
                r[3] * scale,
            ];
            self.results[slot].physical_hit_box = [
                hit_box[0] * scale,
                hit_box[1] * scale,
                hit_box[2] * scale,
                hit_box[3] * scale,
            ];
        }
    }

    #[inline]
    fn make_ctx(&self, parent_size: f32, viewport: LayoutViewport, font_px: f32) -> UnitContext {
        UnitContext {
            parent_size,
            viewport_width: viewport.width,
            viewport_height: viewport.height,
            element_font_px: font_px,
            root_font_px: viewport.root_font_px,
            fr_unit_px: 0.0,
        }
    }
}

#[inline]
fn reserve_to<T>(v: &mut Vec<T>, target_cap: usize) {
    if v.capacity() < target_cap {
        v.reserve(target_cap - v.capacity());
    }
}

#[inline]
fn resolve_min(len: Length, ctx: &UnitContext) -> f32 {
    len.resolve(ctx).unwrap_or(0.0).max(0.0)
}

#[inline]
fn resolve_max(len: Length, ctx: &UnitContext) -> f32 {
    len.resolve(ctx).unwrap_or(f32::INFINITY).max(0.0)
}

#[inline]
fn clamp_bounds(val: f32, min_v: f32, max_v: f32) -> f32 {
    let hi = max_v.max(min_v);
    val.min(hi).max(min_v)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_aspect_and_bounds(
    raw_w: f32,
    raw_h: f32,
    w_auto: bool,
    h_auto: bool,
    aspect_ratio: Option<f32>,
    min_w: f32,
    max_w: f32,
    min_h: f32,
    max_h: f32,
) -> (f32, f32) {
    let mut w = clamp_bounds(raw_w, min_w, max_w);
    let mut h = clamp_bounds(raw_h, min_h, max_h);

    if let Some(ratio) = aspect_ratio
        && ratio > 0.0
    {
        if !w_auto && h_auto {
            let target_h = w / ratio;
            if target_h < min_h {
                h = min_h;
                w = clamp_bounds(h * ratio, min_w, max_w);
            } else if target_h > max_h {
                h = max_h;
                w = clamp_bounds(h * ratio, min_w, max_w);
            } else {
                h = target_h;
            }
        } else if w_auto && !h_auto {
            let target_w = h * ratio;
            if target_w < min_w {
                w = min_w;
                h = clamp_bounds(w / ratio, min_h, max_h);
            } else if target_w > max_w {
                w = max_w;
                h = clamp_bounds(w / ratio, min_h, max_h);
            } else {
                w = target_w;
            }
        } else if w_auto && h_auto {
            if w > 0.0 {
                h = clamp_bounds(w / ratio, min_h, max_h);
            } else if h > 0.0 {
                w = clamp_bounds(h * ratio, min_w, max_w);
            }
        }
    }

    (clamp_bounds(w, min_w, max_w), clamp_bounds(h, min_h, max_h))
}

#[inline]
fn eval_rect_edge(rect: [f32; 4], edge: AnchorEdge, dir: Direction) -> f32 {
    match edge.to_physical(dir) {
        AnchorEdge::Left => rect[0],
        AnchorEdge::Right => rect[0] + rect[2],
        AnchorEdge::CenterX => rect[0] + rect[2] * 0.5,
        AnchorEdge::Top => rect[1],
        AnchorEdge::Bottom => rect[1] + rect[3],
        AnchorEdge::CenterY => rect[1] + rect[3] * 0.5,
        AnchorEdge::Start | AnchorEdge::End => unreachable!(),
    }
}

/// Expands a visual `[x, y, width, height]` box symmetrically around its center
/// so both dimensions are at least `min_dp` (e.g., `44.0` dp).
#[inline]
pub fn expand_hit_slop(rect: [f32; 4], min_dp: f32) -> [f32; 4] {
    let cx = rect[0] + rect[2] * 0.5;
    let cy = rect[1] + rect[3] * 0.5;
    let hw = rect[2].max(min_dp);
    let hh = rect[3].max(min_dp);
    [cx - hw * 0.5, cy - hh * 0.5, hw, hh]
}

fn init_grid_track(len: Length, ctx: &UnitContext) -> GridTrackResolved {
    if let Some(fr) = len.fr_value() {
        GridTrackResolved {
            size: 0.0,
            offset: 0.0,
            is_fr: true,
            fr_weight: fr.max(0.0),
            is_auto: false,
        }
    } else if len.is_auto() {
        GridTrackResolved {
            size: 0.0,
            offset: 0.0,
            is_fr: false,
            fr_weight: 0.0,
            is_auto: true,
        }
    } else {
        GridTrackResolved {
            size: len.resolve(ctx).unwrap_or(0.0).max(0.0),
            offset: 0.0,
            is_fr: false,
            fr_weight: 0.0,
            is_auto: false,
        }
    }
}

fn distribute_fr_tracks(
    tracks: &mut [GridTrackResolved],
    available: f32,
    gap: f32,
    reverse_rtl: bool,
) {
    let count = tracks.len();
    let total_gap = if count > 1 {
        gap * (count - 1) as f32
    } else {
        0.0
    };
    let mut fixed_used = total_gap;
    let mut total_fr = 0.0f32;
    for t in tracks.iter() {
        if t.is_fr {
            total_fr += t.fr_weight;
        } else {
            fixed_used += t.size;
        }
    }

    let free = (available - fixed_used).max(0.0);
    if total_fr > 0.0 {
        let fr_unit = free / total_fr;
        for t in tracks.iter_mut() {
            if t.is_fr {
                t.size = t.fr_weight * fr_unit;
            }
        }
    }

    if reverse_rtl {
        let mut cursor = available;
        for t in tracks.iter_mut() {
            cursor -= t.size;
            t.offset = cursor;
            cursor -= gap;
        }
    } else {
        let mut cursor = 0.0f32;
        for t in tracks.iter_mut() {
            t.offset = cursor;
            cursor += t.size + gap;
        }
    }
}

fn span_extent(tracks: &[GridTrackResolved], start: usize, span: usize, gap: f32) -> f32 {
    if start >= tracks.len() || span == 0 {
        return 0.0;
    }
    let end = (start + span).min(tracks.len());
    let actual_span = end - start;
    let mut total = 0.0f32;
    for t in &tracks[start..end] {
        total += t.size;
    }
    if actual_span > 1 {
        total += gap * (actual_span - 1) as f32;
    }
    total
}

fn grid_overlaps(
    placed: &[(u32, GridCellSpan)],
    row: u16,
    col: u16,
    row_span: u16,
    col_span: u16,
) -> bool {
    let r_end = row + row_span;
    let c_end = col + col_span;
    for &(_, p) in placed {
        let pr_end = p.row + p.row_span;
        let pc_end = p.col + p.col_span;
        let overlap_r = row < pr_end && r_end > p.row;
        let overlap_c = col < pc_end && c_end > p.col;
        if overlap_r && overlap_c {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::parse_length;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    fn assert_rect_approx(actual: [f32; 4], expected: [f32; 4]) {
        assert!(
            approx(actual[0], expected[0])
                && approx(actual[1], expected[1])
                && approx(actual[2], expected[2])
                && approx(actual[3], expected[3]),
            "expected rect {:?}, got {:?}",
            expected,
            actual
        );
    }

    #[test]
    fn flexbox_row_justify_align_gap_grow_shrink_and_wrap() {
        let mut solver = LayoutSolver::with_capacity(16);
        let root = solver.add_root(
            LayoutStyle::default()
                .with_size(Length::Dp(400.0), Length::Dp(200.0))
                .with_gap(Length::Dp(10.0))
                .with_align_items(AlignItems::Center),
        );

        let a = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(Length::Dp(80.0), Length::Dp(40.0))
                .with_flex(1.0, 1.0),
        );
        let b = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(Length::Dp(80.0), Length::Dp(60.0))
                .with_flex(2.0, 1.0),
        );

        let vp = LayoutViewport::new(1280.0, 720.0, 1.0, 16.0);
        solver.solve(vp);

        // Free space = 400 - (80 + 80 + 10) = 230. a gets +230/3, b gets +460/3.
        let ra = solver.get_layout(a).unwrap().rect;
        let rb = solver.get_layout(b).unwrap().rect;
        assert_rect_approx(ra, [0.0, 80.0, 80.0 + 230.0 / 3.0, 40.0]);
        assert_rect_approx(
            rb,
            [80.0 + 230.0 / 3.0 + 10.0, 70.0, 80.0 + 460.0 / 3.0, 60.0],
        );

        // Shrink test with max/min constraints: 3 items of 200dp inside 400dp
        solver.clear();
        let root2 = solver.add_root(
            LayoutStyle::default()
                .with_size(Length::Dp(400.0), Length::Dp(100.0))
                .with_align_items(AlignItems::Stretch),
        );
        let mut s1 = LayoutStyle::default()
            .with_size(Length::Dp(200.0), Length::Auto)
            .with_flex(0.0, 1.0);
        s1.min_width = Length::Dp(150.0);
        let n1 = solver.add_node(root2, s1);
        let n2 = solver.add_node(
            root2,
            LayoutStyle::default()
                .with_size(Length::Dp(200.0), Length::Auto)
                .with_flex(0.0, 1.0),
        );
        let n3 = solver.add_node(
            root2,
            LayoutStyle::default()
                .with_size(Length::Dp(200.0), Length::Auto)
                .with_flex(0.0, 1.0),
        );
        solver.solve(vp);
        // n1 hits min_width 150, n2 and n3 share remaining 250 equally -> 125 each.
        assert_rect_approx(solver.get_layout(n1).unwrap().rect, [0.0, 0.0, 150.0, 100.0]);
        assert_rect_approx(solver.get_layout(n2).unwrap().rect, [150.0, 0.0, 125.0, 100.0]);
        assert_rect_approx(solver.get_layout(n3).unwrap().rect, [275.0, 0.0, 125.0, 100.0]);

        // FlexWrap test: 3 items of 150dp in 350dp width with 10dp gap -> 2 on line 1, 1 on line 2
        solver.clear();
        let wrap_root = solver.add_root(
            LayoutStyle::default()
                .with_size(Length::Dp(350.0), Length::Dp(200.0))
                .with_flex_wrap(FlexWrap::Wrap)
                .with_gap(Length::Dp(10.0))
                .with_justify_content(JustifyContent::SpaceBetween),
        );
        let w1 = solver.add_node(
            wrap_root,
            LayoutStyle::default().with_size(Length::Dp(150.0), Length::Dp(40.0)),
        );
        let w2 = solver.add_node(
            wrap_root,
            LayoutStyle::default().with_size(Length::Dp(150.0), Length::Dp(50.0)),
        );
        let w3 = solver.add_node(
            wrap_root,
            LayoutStyle::default().with_size(Length::Dp(150.0), Length::Dp(30.0)),
        );
        solver.solve(vp);
        assert_rect_approx(solver.get_layout(w1).unwrap().rect, [0.0, 0.0, 150.0, 40.0]);
        assert_rect_approx(solver.get_layout(w2).unwrap().rect, [200.0, 0.0, 150.0, 50.0]);
        // Line 1 cross size = 50, row_gap = 10 -> line 2 starts at y = 60
        assert_rect_approx(solver.get_layout(w3).unwrap().rect, [0.0, 60.0, 150.0, 30.0]);
    }

    #[test]
    fn css_grid_fr_track_distribution() {
        let mut solver = LayoutSolver::with_capacity(16);
        let grid = solver.add_root(
            LayoutStyle::default()
                .with_display(DisplayMode::Grid)
                .with_size(Length::Dp(620.0), Length::Dp(310.0))
                .with_gap(Length::Dp(10.0)),
        );
        solver.set_grid_columns(
            grid,
            &[Length::Dp(100.0), Length::Fr(1.0), Length::Fr(2.0)],
        );
        solver.set_grid_rows(grid, &[Length::Dp(100.0), Length::Fr(1.0)]);

        // Total column gaps = 20; remaining width = 620 - 100 - 20 = 500 -> 1fr = 500/3, 2fr = 1000/3
        let c0 = solver.add_node(grid, LayoutStyle::default());
        let c1 = solver.add_node(grid, LayoutStyle::default());
        let c2 = solver.add_node(grid, LayoutStyle::default());
        let span_item = LayoutStyle {
            grid_col_span: 2,
            ..Default::default()
        };
        let c3 = solver.add_node(grid, span_item);

        solver.solve(LayoutViewport::default());

        let fr1 = 500.0 / 3.0;
        let fr2 = 1000.0 / 3.0;
        assert_rect_approx(solver.get_layout(c0).unwrap().rect, [0.0, 0.0, 100.0, 100.0]);
        assert_rect_approx(
            solver.get_layout(c1).unwrap().rect,
            [110.0, 0.0, fr1, 100.0],
        );
        assert_rect_approx(
            solver.get_layout(c2).unwrap().rect,
            [110.0 + fr1 + 10.0, 0.0, fr2, 100.0],
        );
        // Row 1 height = 310 - 100 - 10 = 200; col_span 2 spans col 0 + gap + col 1 = 100 + 10 + fr1
        assert_rect_approx(
            solver.get_layout(c3).unwrap().rect,
            [0.0, 110.0, 100.0 + 10.0 + fr1, 200.0],
        );
    }

    #[test]
    fn anchor_constraints_attach_sibling_and_parent() {
        let mut solver = LayoutSolver::with_capacity(8);
        let root = solver.add_root(
            LayoutStyle::default()
                .with_size(Length::Vw(100.0), Length::Vh(100.0))
                .with_padding(Edges::all(Length::Dp(20.0))),
        );

        let a = solver.add_node(
            root,
            LayoutStyle::default().with_size(Length::Dp(100.0), Length::Dp(50.0)),
        );
        // B attached to A.Right + 2vw, and vertically centered on A.
        let b = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(Length::Dp(60.0), Length::Dp(30.0))
                .attach(
                    AnchorEdge::Start,
                    AnchorTarget::Node(a),
                    AnchorEdge::End,
                    Length::Vw(2.0),
                )
                .attach(
                    AnchorEdge::CenterY,
                    AnchorTarget::Node(a),
                    AnchorEdge::CenterY,
                    Length::ZERO,
                ),
        );
        // C stretches between Parent.Start + 10dp and Parent.End - 10dp, attached below A by 12dp.
        let c = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(Length::Auto, Length::Dp(40.0))
                .attach(
                    AnchorEdge::Start,
                    AnchorTarget::Parent,
                    AnchorEdge::Start,
                    Length::Dp(10.0),
                )
                .attach(
                    AnchorEdge::End,
                    AnchorTarget::Parent,
                    AnchorEdge::End,
                    Length::Dp(-10.0),
                )
                .attach(
                    AnchorEdge::Top,
                    AnchorTarget::Node(a),
                    AnchorEdge::Bottom,
                    Length::Dp(12.0),
                ),
        );

        solver.solve(LayoutViewport::new(1000.0, 500.0, 1.0, 16.0));
        // A is at [20, 20, 100, 50]
        assert_rect_approx(solver.get_layout(a).unwrap().rect, [20.0, 20.0, 100.0, 50.0]);
        // 2vw of 1000 = 20 -> B.x = 120 + 20 = 140; A centerY = 45 -> B.y = 45 - 15 = 30
        assert_rect_approx(solver.get_layout(b).unwrap().rect, [140.0, 30.0, 60.0, 30.0]);
        // Parent content = [20, 20, 960, 460] -> C.x = 30, C.right = 970 -> w = 940; C.y = 70 + 12 = 82
        assert_rect_approx(solver.get_layout(c).unwrap().rect, [30.0, 82.0, 940.0, 40.0]);
    }

    #[test]
    fn aspect_ratio_lock_and_min_max_clamping() {
        let mut solver = LayoutSolver::with_capacity(8);
        let root = solver.add_root(
            LayoutStyle::default()
                .with_size(Length::Vw(100.0), Length::Vh(100.0))
                .with_align_items(AlignItems::Start),
        );

        let mut video_style = LayoutStyle::default()
            .with_size(Length::Vw(60.0), Length::Auto)
            .with_aspect_ratio(16.0 / 9.0);
        video_style.max_height = Length::Dp(270.0);

        let video = solver.add_node(root, video_style);

        // At 1000x800: 60vw = 600 -> 600 * 9 / 16 = 337.5 -> clamped to max_height 270 -> width transfers to 480!
        solver.solve(LayoutViewport::new(1000.0, 800.0, 1.0, 16.0));
        assert_rect_approx(
            solver.get_layout(video).unwrap().rect,
            [0.0, 0.0, 480.0, 270.0],
        );
    }

    #[test]
    fn rtl_mirroring_flex_grid_padding_and_anchors() {
        let mut solver = LayoutSolver::with_capacity(8);
        let root = solver.add_root(
            LayoutStyle::default()
                .with_direction(Direction::Rtl)
                .with_size(Length::Dp(500.0), Length::Dp(200.0))
                .with_padding(Edges::new(
                    Length::Dp(20.0),
                    Length::Dp(10.0),
                    Length::Dp(5.0),
                    Length::Dp(10.0),
                ))
                .with_gap(Length::Dp(10.0))
                .with_align_items(AlignItems::Start),
        );
        // Content box in RTL: left=5, right=480 (width=475).
        let a = solver.add_node(
            root,
            LayoutStyle::default().with_size(Length::Dp(100.0), Length::Dp(40.0)),
        );
        let b = solver.add_node(
            root,
            LayoutStyle::default().with_size(Length::Dp(80.0), Length::Dp(40.0)),
        );
        // Anchored badge attached 10dp past A's logical End (which is A.Left in RTL -> 380 - 10 - 30 = 340).
        let badge = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(Length::Dp(30.0), Length::Dp(20.0))
                .attach(
                    AnchorEdge::Start,
                    AnchorTarget::Node(a),
                    AnchorEdge::End,
                    Length::Dp(10.0),
                ),
        );

        solver.solve(LayoutViewport::default());
        assert_eq!(
            solver.get_layout(a).unwrap().resolved_direction,
            Direction::Rtl
        );
        // In RTL, A is at right edge of content: 480 - 100 = 380.
        assert_rect_approx(solver.get_layout(a).unwrap().rect, [380.0, 10.0, 100.0, 40.0]);
        // B is 10dp left of A: 380 - 10 - 80 = 290.
        assert_rect_approx(solver.get_layout(b).unwrap().rect, [290.0, 10.0, 80.0, 40.0]);
        // Badge.Start (Right) = A.End (Left = 380) - 10 = 370 -> Badge.x = 370 - 30 = 340.
        assert_rect_approx(
            solver.get_layout(badge).unwrap().rect,
            [340.0, 10.0, 30.0, 20.0],
        );
    }

    #[test]
    fn fractional_dpi_and_44dp_touch_hit_slop() {
        let mut solver = LayoutSolver::with_capacity(4);
        let root = solver.add_root(
            LayoutStyle::default()
                .with_size(Length::Vw(100.0), Length::Vh(100.0))
                .with_align_items(AlignItems::Start),
        );
        let small_btn = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(Length::Dp(20.0), Length::Dp(20.0))
                .with_margin(Edges::new(
                    Length::Dp(100.0),
                    Length::Dp(100.0),
                    Length::ZERO,
                    Length::ZERO,
                ))
                .with_interactive(true),
        );
        let label = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(Length::Dp(20.0), Length::Dp(20.0))
                .with_interactive(false),
        );

        // 125% DPI
        let vp125 = LayoutViewport::new(1280.0, 720.0, 1.25, 16.0);
        solver.solve(vp125);
        let btn_res = solver.get_layout(small_btn).unwrap();
        // Visual rect remains 20x20 at (100, 100)
        assert_rect_approx(btn_res.rect, [100.0, 100.0, 20.0, 20.0]);
        // Hit box expands symmetrically around center (110, 110) to 44x44 -> [88, 88, 44, 44]
        assert_rect_approx(btn_res.hit_box, [88.0, 88.0, 44.0, 44.0]);
        // Physical coordinates scale by 1.25: 44 * 1.25 = 55.0 physical px
        assert_rect_approx(btn_res.physical_rect, [125.0, 125.0, 25.0, 25.0]);
        assert_rect_approx(btn_res.physical_hit_box, [110.0, 110.0, 55.0, 55.0]);

        // Non-interactive element does NOT expand hit_box
        let lbl_res = solver.get_layout(label).unwrap();
        assert_rect_approx(lbl_res.hit_box, lbl_res.rect);

        // 175% DPI with physical viewport constructor (e.g., 2240x1260 physical -> 1280x720 logical)
        let vp175 = LayoutViewport::from_physical(2240.0, 1260.0, 1.75, 16.0);
        assert!(approx(vp175.width, 1280.0));
        assert!(approx(vp175.height, 720.0));
        solver.solve(vp175);
        let btn_175 = solver.get_layout(small_btn).unwrap();
        assert_rect_approx(btn_175.hit_box, [88.0, 88.0, 44.0, 44.0]);
        // 44 * 1.75 = 77.0 physical px
        assert_rect_approx(btn_175.physical_hit_box, [154.0, 154.0, 77.0, 77.0]);
    }

    #[test]
    fn dynamic_scaling_320x480_to_1280x720_to_3840x2160() {
        let mut solver = LayoutSolver::with_capacity(8);
        let root = solver.add_root(
            LayoutStyle::default()
                .with_size(Length::Vw(100.0), Length::Vh(100.0))
                .with_flex_direction(FlexDirection::Column)
                .with_justify_content(JustifyContent::Center)
                .with_align_items(AlignItems::Center)
                .with_gap(parse_length("2vmin").unwrap()),
        );

        // Fluid card: width = clamp(280dp, 60vw, 1400dp), height = 16:9 aspect ratio
        let card = solver.add_node(
            root,
            LayoutStyle::default()
                .with_size(parse_length("clamp(280dp, 60vw, 1400dp)").unwrap(), Length::Auto)
                .with_aspect_ratio(16.0 / 9.0),
        );
        // Calc footer: calc(50% - 2vmin) wide
        let footer = solver.add_node(
            root,
            LayoutStyle::default().with_size(
                parse_length("calc(50% - 2vmin)").unwrap(),
                parse_length("clamp(44dp, 5vh, 96dp)").unwrap(),
            ),
        );

        // 1. Mobile: 320x480 -> 60vw = 192 -> clamped to 280dp; 2vmin = 6.4; 50% - 2vmin = 160 - 6.4 = 153.6
        solver.solve(LayoutViewport::new(320.0, 480.0, 1.0, 16.0));
        let card_mob = solver.get_layout(card).unwrap().rect;
        let foot_mob = solver.get_layout(footer).unwrap().rect;
        assert!(approx(card_mob[2], 280.0));
        assert!(approx(card_mob[3], 280.0 * 9.0 / 16.0));
        assert!(approx(foot_mob[2], 153.6));
        assert!(approx(foot_mob[3], 44.0));

        // 2. Desktop HD: 1280x720 -> 60vw = 768 -> unclamped; 2vmin = 14.4; 50% - 2vmin = 640 - 14.4 = 625.6
        solver.solve(LayoutViewport::new(1280.0, 720.0, 1.25, 16.0));
        let card_hd = solver.get_layout(card).unwrap().rect;
        let foot_hd = solver.get_layout(footer).unwrap().rect;
        assert!(approx(card_hd[2], 768.0));
        assert!(approx(card_hd[3], 432.0));
        assert!(approx(foot_hd[2], 625.6));
        assert!(approx(foot_hd[3], 44.0)); // 5vh = 36 -> clamped to 44dp

        // 3. 4K UHD: 3840x2160 -> 60vw = 2304 -> clamped to 1400dp; 2vmin = 43.2; 50% - 2vmin = 1920 - 43.2 = 1876.8
        solver.solve(LayoutViewport::new(3840.0, 2160.0, 2.0, 16.0));
        let card_4k = solver.get_layout(card).unwrap().rect;
        let foot_4k = solver.get_layout(footer).unwrap().rect;
        assert!(approx(card_4k[2], 1400.0));
        assert!(approx(card_4k[3], 1400.0 * 9.0 / 16.0));
        assert!(approx(foot_4k[2], 1876.8));
        assert!(approx(foot_4k[3], 96.0)); // 5vh = 108 -> clamped to 96dp
    }

    #[test]
    fn rtl_grid_column_column_flex_and_node_removal_reuse() {
        let mut solver = LayoutSolver::with_capacity(16);
        let grid = solver.add_root(
            LayoutStyle::default()
                .with_display(DisplayMode::Grid)
                .with_direction(Direction::Rtl)
                .with_size(Length::Dp(320.0), Length::Dp(100.0))
                .with_gap(Length::Dp(20.0)),
        );
        solver.set_grid_columns(grid, &[Length::Fr(1.0), Length::Fr(2.0)]);
        solver.set_grid_rows(grid, &[Length::Fr(1.0)]);

        // Available width = 320 - 20 = 300 -> col 0 = 100, col 1 = 200.
        // In RTL, col 0 sits on the right [220..320], col 1 sits on the left [0..200].
        let g0 = solver.add_node(grid, LayoutStyle::default());
        let g1 = solver.add_node(grid, LayoutStyle::default());
        solver.solve(LayoutViewport::default());
        assert_rect_approx(solver.get_layout(g0).unwrap().rect, [220.0, 0.0, 100.0, 100.0]);
        assert_rect_approx(solver.get_layout(g1).unwrap().rect, [0.0, 0.0, 200.0, 100.0]);

        // Column flex in RTL: AlignItems::Start aligns to physical right!
        solver.clear();
        let col = solver.add_root(
            LayoutStyle::default()
                .with_direction(Direction::Rtl)
                .with_flex_direction(FlexDirection::Column)
                .with_align_items(AlignItems::Start)
                .with_size(Length::Dp(300.0), Length::Dp(200.0)),
        );
        let c0 = solver.add_node(
            col,
            LayoutStyle::default().with_size(Length::Dp(80.0), Length::Dp(40.0)),
        );
        let c1 = solver.add_node(
            col,
            LayoutStyle::default().with_size(Length::Dp(120.0), Length::Dp(40.0)),
        );
        solver.solve(LayoutViewport::default());
        assert_rect_approx(solver.get_layout(c0).unwrap().rect, [220.0, 0.0, 80.0, 40.0]);
        assert_rect_approx(solver.get_layout(c1).unwrap().rect, [180.0, 40.0, 120.0, 40.0]);

        // Node removal invalidates handle and allows clean slot reuse.
        assert!(solver.remove_node(c0));
        assert!(solver.get_layout(c0).is_none());
        let c2 = solver.add_node(
            col,
            LayoutStyle::default().with_size(Length::Dp(60.0), Length::Dp(50.0)),
        );
        solver.solve(LayoutViewport::default());
        assert!(solver.get_layout(c0).is_none());
        assert_rect_approx(solver.get_layout(c1).unwrap().rect, [180.0, 0.0, 120.0, 40.0]);
        assert_rect_approx(solver.get_layout(c2).unwrap().rect, [240.0, 40.0, 60.0, 50.0]);
    }
}
