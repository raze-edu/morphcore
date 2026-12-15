//! Data-oriented Structure-of-Arrays (SoA) scene graph and zero-allocation frame stepper.
//!
//! Active nodes are stored densely in parallel arrays mapped from generational [`NodeId`]s,
//! updating a pre-allocated `Vec<GpuNodeInstance>` in-place during [`SceneSoA::step_frame`]
//! with zero heap allocations.

use crate::arena::{FrameArena, GenerationalPool, NodeId};
use crate::cmd::{CmdDecoder, CmdError, Command, SpringProperty};
use crate::color::{Oklab, Oklch};
use crate::gpu_types::{CsgOp, FillKind, GpuNodeInstance, ShapeKind, node_flags};
use crate::spring::{SpringParams, SpringState};

/// Dirty tracking bitmask flags per scene node.
pub mod dirty_flags {
    pub const TRANSFORM: u32 = 1 << 0;
    pub const SHAPE: u32 = 1 << 1;
    pub const FILL: u32 = 1 << 2;
    pub const HIERARCHY: u32 = 1 << 3;
    pub const LAYOUT: u32 = 1 << 4;
    pub const A11Y: u32 = 1 << 5;
    pub const ALL: u32 = TRANSFORM | SHAPE | FILL | HIERARCHY | LAYOUT | A11Y;
}

mod spring_mask {
    pub const MORPH: u8 = 1 << 0;
    pub const POS_X: u8 = 1 << 1;
    pub const POS_Y: u8 = 1 << 2;
    pub const HALF_W: u8 = 1 << 3;
    pub const HALF_H: u8 = 1 << 4;
    pub const ROT: u8 = 1 << 5;
    pub const OPACITY: u8 = 1 << 6;
}

/// Structure-of-Arrays scene graph with O(1) generational node management
/// and zero-allocation GPU instance packing.
pub struct SceneSoA {
    pool: GenerationalPool<u32>,
    node_ids: Vec<NodeId>,

    // Spatial transforms
    center_x: Vec<f32>,
    center_y: Vec<f32>,
    half_width: Vec<f32>,
    half_height: Vec<f32>,
    rotation_rad: Vec<f32>,

    // Shape & morph parameters
    shape_a: Vec<ShapeKind>,
    shape_b: Vec<ShapeKind>,
    param0_a: Vec<f32>,
    param1_a: Vec<f32>,
    param0_b: Vec<f32>,
    morph_t: Vec<f32>,
    csg_op: Vec<CsgOp>,
    smooth_k: Vec<f32>,
    elevation_blur: Vec<f32>,
    elevation_spread: Vec<f32>,

    // Active analytical springs (inline SoA -> zero heap allocs)
    spring_active_mask: Vec<u8>,
    morph_spring: Vec<SpringState>,
    pos_x_spring: Vec<SpringState>,
    pos_y_spring: Vec<SpringState>,
    half_w_spring: Vec<SpringState>,
    half_h_spring: Vec<SpringState>,
    rot_spring: Vec<SpringState>,
    opacity_spring: Vec<SpringState>,

    // Perceptual OKLab fill & gradients
    fill_kind: Vec<FillKind>,
    color_a: Vec<Oklab>,
    color_b: Vec<Oklab>,
    grad_geom: Vec<[f32; 4]>,
    uv_rect: Vec<[f32; 4]>,

    // Rendering / semantic attributes
    opacity: Vec<f32>,
    z_index: Vec<i32>,
    dirty_flags: Vec<u32>,
    node_flags: Vec<u32>,
    token_a: Vec<u16>,
    token_b: Vec<u16>,
    layout_unit_flags: Vec<u32>,

    // Intrusive NodeId hierarchy links (zero per-node Vec allocations)
    parent: Vec<NodeId>,
    first_child: Vec<NodeId>,
    next_sibling: Vec<NodeId>,
    prev_sibling: Vec<NodeId>,

    // Accessibility labels (empty String allocates 0 bytes)
    aria_labels: Vec<String>,

    // Global theme state
    active_theme_id: u32,
    theme_mix_t: f32,
    theme_spring: SpringState,

    // Pre-allocated GPU upload buffer & z-sorted dense draw order
    gpu_instances: Vec<GpuNodeInstance>,
    draw_order: Vec<u32>,
    z_dirty: bool,

    // Per-frame scratch arena
    frame_arena: FrameArena,
}

impl Default for SceneSoA {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneSoA {
    const DEFAULT_FRAME_ARENA_BYTES: usize = 64 * 1024;

    /// Creates an empty scene with a default 64 KiB frame scratch arena.
    pub fn new() -> Self {
        Self::with_capacities(0, Self::DEFAULT_FRAME_ARENA_BYTES)
    }

    /// Creates a scene pre-allocated for `node_capacity` active nodes.
    pub fn with_capacity(node_capacity: usize) -> Self {
        Self::with_capacities(node_capacity, Self::DEFAULT_FRAME_ARENA_BYTES)
    }

    /// Creates a scene with explicit node and frame-arena capacities.
    pub fn with_capacities(node_capacity: usize, arena_bytes: usize) -> Self {
        Self {
            pool: GenerationalPool::with_capacity(node_capacity),
            node_ids: Vec::with_capacity(node_capacity),
            center_x: Vec::with_capacity(node_capacity),
            center_y: Vec::with_capacity(node_capacity),
            half_width: Vec::with_capacity(node_capacity),
            half_height: Vec::with_capacity(node_capacity),
            rotation_rad: Vec::with_capacity(node_capacity),
            shape_a: Vec::with_capacity(node_capacity),
            shape_b: Vec::with_capacity(node_capacity),
            param0_a: Vec::with_capacity(node_capacity),
            param1_a: Vec::with_capacity(node_capacity),
            param0_b: Vec::with_capacity(node_capacity),
            morph_t: Vec::with_capacity(node_capacity),
            csg_op: Vec::with_capacity(node_capacity),
            smooth_k: Vec::with_capacity(node_capacity),
            elevation_blur: Vec::with_capacity(node_capacity),
            elevation_spread: Vec::with_capacity(node_capacity),
            spring_active_mask: Vec::with_capacity(node_capacity),
            morph_spring: Vec::with_capacity(node_capacity),
            pos_x_spring: Vec::with_capacity(node_capacity),
            pos_y_spring: Vec::with_capacity(node_capacity),
            half_w_spring: Vec::with_capacity(node_capacity),
            half_h_spring: Vec::with_capacity(node_capacity),
            rot_spring: Vec::with_capacity(node_capacity),
            opacity_spring: Vec::with_capacity(node_capacity),
            fill_kind: Vec::with_capacity(node_capacity),
            color_a: Vec::with_capacity(node_capacity),
            color_b: Vec::with_capacity(node_capacity),
            grad_geom: Vec::with_capacity(node_capacity),
            uv_rect: Vec::with_capacity(node_capacity),
            opacity: Vec::with_capacity(node_capacity),
            z_index: Vec::with_capacity(node_capacity),
            dirty_flags: Vec::with_capacity(node_capacity),
            node_flags: Vec::with_capacity(node_capacity),
            token_a: Vec::with_capacity(node_capacity),
            token_b: Vec::with_capacity(node_capacity),
            layout_unit_flags: Vec::with_capacity(node_capacity),
            parent: Vec::with_capacity(node_capacity),
            first_child: Vec::with_capacity(node_capacity),
            next_sibling: Vec::with_capacity(node_capacity),
            prev_sibling: Vec::with_capacity(node_capacity),
            aria_labels: Vec::with_capacity(node_capacity),
            active_theme_id: 0,
            theme_mix_t: 0.0,
            theme_spring: SpringState::settled_at(0.0),
            gpu_instances: Vec::with_capacity(node_capacity),
            draw_order: Vec::with_capacity(node_capacity),
            z_dirty: false,
            frame_arena: FrameArena::new(arena_bytes),
        }
    }

    /// Number of currently active nodes in the scene.
    #[inline]
    pub fn len(&self) -> usize {
        self.node_ids.len()
    }

    /// Returns `true` if there are no active nodes in the scene.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.node_ids.is_empty()
    }

    /// Returns `true` if `id` resolves to a live node.
    #[inline]
    pub fn contains(&self, id: NodeId) -> bool {
        self.pool.contains(id)
    }

    /// Current active theme identifier.
    #[inline]
    pub const fn active_theme_id(&self) -> u32 {
        self.active_theme_id
    }

    /// Current theme crossfade interpolation factor `[0.0, 1.0]`.
    #[inline]
    pub const fn theme_mix_t(&self) -> f32 {
        self.theme_mix_t
    }

    /// Borrow the per-frame bump arena.
    #[inline]
    pub const fn frame_arena(&self) -> &FrameArena {
        &self.frame_arena
    }

    /// Borrow the per-frame bump arena mutably.
    #[inline]
    pub fn frame_arena_mut(&mut self) -> &mut FrameArena {
        &mut self.frame_arena
    }

    /// Pre-allocated contiguous slice of packed GPU instances ready for SSBO upload
    /// via `bytemuck::cast_slice(scene.gpu_instances())`.
    #[inline]
    pub fn gpu_instances(&self) -> &[GpuNodeInstance] {
        &self.gpu_instances
    }

    #[inline]
    fn dense_index(&self, id: NodeId) -> Option<usize> {
        self.pool.get(id).map(|&idx| idx as usize)
    }

    /// Creates a new node with default attributes and optional parent, returning its generational [`NodeId`].
    pub fn create_node(&mut self, parent: NodeId) -> NodeId {
        let dense_idx = self.node_ids.len() as u32;
        let id = self.pool.alloc(dense_idx);

        self.node_ids.push(id);
        self.center_x.push(0.0);
        self.center_y.push(0.0);
        self.half_width.push(32.0);
        self.half_height.push(32.0);
        self.rotation_rad.push(0.0);

        self.shape_a.push(ShapeKind::Circle);
        self.shape_b.push(ShapeKind::Circle);
        self.param0_a.push(0.0);
        self.param1_a.push(0.0);
        self.param0_b.push(0.0);
        self.morph_t.push(0.0);
        self.csg_op.push(CsgOp::None);
        self.smooth_k.push(0.0);
        self.elevation_blur.push(0.0);
        self.elevation_spread.push(0.0);

        self.spring_active_mask.push(0);
        self.morph_spring.push(SpringState::settled_at(0.0));
        self.pos_x_spring.push(SpringState::settled_at(0.0));
        self.pos_y_spring.push(SpringState::settled_at(0.0));
        self.half_w_spring.push(SpringState::settled_at(32.0));
        self.half_h_spring.push(SpringState::settled_at(32.0));
        self.rot_spring.push(SpringState::settled_at(0.0));
        self.opacity_spring.push(SpringState::settled_at(1.0));

        self.fill_kind.push(FillKind::Solid);
        self.color_a.push(Oklab::WHITE);
        self.color_b.push(Oklab::WHITE);
        self.grad_geom.push([-1.0, 0.0, 1.0, 0.0]);
        self.uv_rect.push([0.0, 0.0, 1.0, 1.0]);

        self.opacity.push(1.0);
        self.z_index.push(0);
        self.dirty_flags.push(dirty_flags::ALL);
        self.node_flags.push(node_flags::VISIBLE);
        self.token_a.push(0);
        self.token_b.push(0);
        self.layout_unit_flags.push(0);

        self.parent.push(NodeId::INVALID);
        self.first_child.push(NodeId::INVALID);
        self.next_sibling.push(NodeId::INVALID);
        self.prev_sibling.push(NodeId::INVALID);
        self.aria_labels.push(String::new());

        self.gpu_instances.push(GpuNodeInstance::default());
        self.draw_order.push(dense_idx);
        self.z_dirty = true;

        if parent.is_valid() && self.contains(parent) {
            self.set_parent(id, parent);
        }

        id
    }

    /// Destroys a node in O(1) time via swap-remove, detaching hierarchy links
    /// and advancing the slot's generation counter.
    pub fn destroy_node(&mut self, id: NodeId) -> bool {
        if !self.contains(id) {
            return false;
        }

        // Unlink from parent/sibling chain and detach children before swap-remove.
        self.detach_from_parent(id);
        self.detach_all_children(id);

        let Some(dense_idx_u32) = self.pool.free(id) else {
            return false;
        };
        let idx = dense_idx_u32 as usize;

        self.node_ids.swap_remove(idx);
        self.center_x.swap_remove(idx);
        self.center_y.swap_remove(idx);
        self.half_width.swap_remove(idx);
        self.half_height.swap_remove(idx);
        self.rotation_rad.swap_remove(idx);

        self.shape_a.swap_remove(idx);
        self.shape_b.swap_remove(idx);
        self.param0_a.swap_remove(idx);
        self.param1_a.swap_remove(idx);
        self.param0_b.swap_remove(idx);
        self.morph_t.swap_remove(idx);
        self.csg_op.swap_remove(idx);
        self.smooth_k.swap_remove(idx);
        self.elevation_blur.swap_remove(idx);
        self.elevation_spread.swap_remove(idx);

        self.spring_active_mask.swap_remove(idx);
        self.morph_spring.swap_remove(idx);
        self.pos_x_spring.swap_remove(idx);
        self.pos_y_spring.swap_remove(idx);
        self.half_w_spring.swap_remove(idx);
        self.half_h_spring.swap_remove(idx);
        self.rot_spring.swap_remove(idx);
        self.opacity_spring.swap_remove(idx);

        self.fill_kind.swap_remove(idx);
        self.color_a.swap_remove(idx);
        self.color_b.swap_remove(idx);
        self.grad_geom.swap_remove(idx);
        self.uv_rect.swap_remove(idx);

        self.opacity.swap_remove(idx);
        self.z_index.swap_remove(idx);
        self.dirty_flags.swap_remove(idx);
        self.node_flags.swap_remove(idx);
        self.token_a.swap_remove(idx);
        self.token_b.swap_remove(idx);
        self.layout_unit_flags.swap_remove(idx);

        self.parent.swap_remove(idx);
        self.first_child.swap_remove(idx);
        self.next_sibling.swap_remove(idx);
        self.prev_sibling.swap_remove(idx);
        self.aria_labels.swap_remove(idx);

        self.gpu_instances.pop();
        self.draw_order.pop();
        self.z_dirty = true;

        if idx < self.node_ids.len() {
            let moved_id = self.node_ids[idx];
            if let Some(slot_dense) = self.pool.get_mut(moved_id) {
                *slot_dense = idx as u32;
            }
        }

        true
    }

    fn detach_from_parent(&mut self, child: NodeId) {
        let Some(c_idx) = self.dense_index(child) else {
            return;
        };
        let parent_id = self.parent[c_idx];
        if !parent_id.is_valid() {
            return;
        }
        let prev = self.prev_sibling[c_idx];
        let next = self.next_sibling[c_idx];

        if prev.is_valid() {
            if let Some(p_idx) = self.dense_index(prev) {
                self.next_sibling[p_idx] = next;
            }
        } else if let Some(par_idx) = self.dense_index(parent_id) {
            if self.first_child[par_idx] == child {
                self.first_child[par_idx] = next;
            }
        }

        if next.is_valid() {
            if let Some(n_idx) = self.dense_index(next) {
                self.prev_sibling[n_idx] = prev;
            }
        }

        self.parent[c_idx] = NodeId::INVALID;
        self.prev_sibling[c_idx] = NodeId::INVALID;
        self.next_sibling[c_idx] = NodeId::INVALID;
        self.dirty_flags[c_idx] |= dirty_flags::HIERARCHY;
    }

    fn detach_all_children(&mut self, parent: NodeId) {
        let Some(p_idx) = self.dense_index(parent) else {
            return;
        };
        let mut cur = self.first_child[p_idx];
        self.first_child[p_idx] = NodeId::INVALID;
        while cur.is_valid() {
            let Some(c_idx) = self.dense_index(cur) else {
                break;
            };
            let next = self.next_sibling[c_idx];
            self.parent[c_idx] = NodeId::INVALID;
            self.prev_sibling[c_idx] = NodeId::INVALID;
            self.next_sibling[c_idx] = NodeId::INVALID;
            self.dirty_flags[c_idx] |= dirty_flags::HIERARCHY;
            cur = next;
        }
    }

    /// Re-parents `child` under `new_parent` (or detaches to root when `new_parent == NodeId::INVALID`).
    pub fn set_parent(&mut self, child: NodeId, new_parent: NodeId) -> bool {
        if child == new_parent || !self.contains(child) {
            return false;
        }
        if new_parent.is_valid() && !self.contains(new_parent) {
            return false;
        }

        self.detach_from_parent(child);

        if new_parent.is_valid() {
            let c_idx = self.dense_index(child).unwrap();
            let p_idx = self.dense_index(new_parent).unwrap();
            let old_first = self.first_child[p_idx];

            self.parent[c_idx] = new_parent;
            self.prev_sibling[c_idx] = NodeId::INVALID;
            self.next_sibling[c_idx] = old_first;
            if old_first.is_valid() {
                if let Some(of_idx) = self.dense_index(old_first) {
                    self.prev_sibling[of_idx] = child;
                }
            }
            self.first_child[p_idx] = child;
            self.dirty_flags[c_idx] |= dirty_flags::HIERARCHY;
        }
        true
    }

    /// Returns the parent of `id`, or [`NodeId::INVALID`] if root or invalid.
    #[inline]
    pub fn parent_of(&self, id: NodeId) -> NodeId {
        self.dense_index(id)
            .map(|i| self.parent[i])
            .unwrap_or(NodeId::INVALID)
    }

    /// Returns the first child of `id`, or [`NodeId::INVALID`] if leaf or invalid.
    #[inline]
    pub fn first_child_of(&self, id: NodeId) -> NodeId {
        self.dense_index(id)
            .map(|i| self.first_child[i])
            .unwrap_or(NodeId::INVALID)
    }

    /// Sets a node's transform and bounding half-extents.
    pub fn set_transform(
        &mut self,
        id: NodeId,
        center_x: f32,
        center_y: f32,
        half_width: f32,
        half_height: f32,
        rotation_rad: f32,
    ) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        self.center_x[i] = center_x;
        self.center_y[i] = center_y;
        self.half_width[i] = half_width;
        self.half_height[i] = half_height;
        self.rotation_rad[i] = rotation_rad;

        self.pos_x_spring[i].snap_to(center_x);
        self.pos_y_spring[i].snap_to(center_y);
        self.half_w_spring[i].snap_to(half_width);
        self.half_h_spring[i].snap_to(half_height);
        self.rot_spring[i].snap_to(rotation_rad);
        self.spring_active_mask[i] &= !(spring_mask::POS_X
            | spring_mask::POS_Y
            | spring_mask::HALF_W
            | spring_mask::HALF_H
            | spring_mask::ROT);

        self.dirty_flags[i] |= dirty_flags::TRANSFORM;
        true
    }

    /// Updates a node's z-index, marking draw order dirty if changed.
    pub fn set_z_index(&mut self, id: NodeId, z_index: i32) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        if self.z_index[i] != z_index {
            self.z_index[i] = z_index;
            self.z_dirty = true;
            self.dirty_flags[i] |= dirty_flags::TRANSFORM;
        }
        true
    }

    /// Sets the primary analytical/vector shape and parameters on a node.
    pub fn set_shape(
        &mut self,
        id: NodeId,
        shape: ShapeKind,
        param0: f32,
        param1: f32,
    ) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        self.shape_a[i] = shape;
        self.shape_b[i] = shape;
        self.param0_a[i] = param0;
        self.param1_a[i] = param1;
        self.param0_b[i] = param0;
        self.morph_t[i] = 0.0;
        self.morph_spring[i].snap_to(0.0);
        self.spring_active_mask[i] &= !spring_mask::MORPH;
        self.dirty_flags[i] |= dirty_flags::SHAPE;
        true
    }

    /// Sets extended shape parameters including CSG mode and elevation shadows.
    pub fn set_shape_full(
        &mut self,
        id: NodeId,
        shape: ShapeKind,
        param0: f32,
        param1: f32,
        csg_op: CsgOp,
        smooth_k: f32,
        elevation_blur: f32,
        elevation_spread: f32,
    ) -> bool {
        if !self.set_shape(id, shape, param0, param1) {
            return false;
        }
        let i = self.dense_index(id).unwrap();
        self.csg_op[i] = csg_op;
        self.smooth_k[i] = smooth_k;
        self.elevation_blur[i] = elevation_blur;
        self.elevation_spread[i] = elevation_spread;
        true
    }

    /// Sets solid OKLCH fill on a node.
    pub fn set_fill_oklch(&mut self, id: NodeId, color: Oklch) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        let mut lab = color.to_oklab();
        lab.alpha = 1.0;
        self.fill_kind[i] = FillKind::Solid;
        self.color_a[i] = lab;
        self.color_b[i] = lab;
        self.opacity[i] = color.alpha;
        self.opacity_spring[i].snap_to(color.alpha);
        self.spring_active_mask[i] &= !spring_mask::OPACITY;
        self.dirty_flags[i] |= dirty_flags::FILL;
        true
    }

    /// Sets full fill configuration (solid, gradient, UV rect, opacity) in OKLab.
    pub fn set_fill(
        &mut self,
        id: NodeId,
        fill_kind: FillKind,
        color_a: Oklab,
        color_b: Oklab,
        grad_geom: [f32; 4],
        uv_rect: [f32; 4],
        opacity: f32,
    ) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        self.fill_kind[i] = fill_kind;
        self.color_a[i] = color_a;
        self.color_b[i] = color_b;
        self.grad_geom[i] = grad_geom;
        self.uv_rect[i] = uv_rect;
        self.opacity[i] = opacity;
        self.opacity_spring[i].snap_to(opacity);
        self.spring_active_mask[i] &= !spring_mask::OPACITY;
        self.dirty_flags[i] |= dirty_flags::FILL;
        true
    }

    /// Starts an analytical spring-driven shape (and optional color) morph on `id`.
    ///
    /// If the node already completed a prior morph (`morph_t >= 0.999`), the previous
    /// target becomes the new source before animating smoothly to `target_shape`.
    pub fn start_morph(
        &mut self,
        id: NodeId,
        target_shape: ShapeKind,
        target_param0: f32,
        target_color: Option<Oklab>,
        params: SpringParams,
    ) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };

        if self.morph_t[i] >= 0.999 {
            self.shape_a[i] = self.shape_b[i];
            self.param0_a[i] = self.param0_b[i];
            self.color_a[i] = self.color_b[i];
            self.morph_t[i] = 0.0;
            self.morph_spring[i].snap_to(0.0);
        }

        self.shape_b[i] = target_shape;
        self.param0_b[i] = target_param0;
        if let Some(c) = target_color {
            self.color_b[i] = c;
        } else {
            self.color_b[i] = self.color_a[i];
        }

        self.morph_spring[i].retarget_with_params(1.0, params);
        if !self.morph_spring[i].is_settled() {
            self.spring_active_mask[i] |= spring_mask::MORPH;
        }
        self.dirty_flags[i] |= dirty_flags::SHAPE | dirty_flags::FILL;
        true
    }

    /// Starts or interruptibly re-targets a spring on a scalar node property.
    pub fn start_spring(
        &mut self,
        id: NodeId,
        property: SpringProperty,
        target: f32,
        params: SpringParams,
    ) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };

        let (spring, mask_bit) = match property {
            SpringProperty::PosX => (&mut self.pos_x_spring[i], spring_mask::POS_X),
            SpringProperty::PosY => (&mut self.pos_y_spring[i], spring_mask::POS_Y),
            SpringProperty::HalfWidth => (&mut self.half_w_spring[i], spring_mask::HALF_W),
            SpringProperty::HalfHeight => (&mut self.half_h_spring[i], spring_mask::HALF_H),
            SpringProperty::RotationRad => (&mut self.rot_spring[i], spring_mask::ROT),
            SpringProperty::Opacity => (&mut self.opacity_spring[i], spring_mask::OPACITY),
            SpringProperty::MorphT => (&mut self.morph_spring[i], spring_mask::MORPH),
        };

        spring.retarget_with_params(target, params);
        if !spring.is_settled() {
            self.spring_active_mask[i] |= mask_bit;
        }
        self.dirty_flags[i] |= dirty_flags::TRANSFORM;
        true
    }

    /// Sets semantic theme token IDs and enable flags on a node.
    pub fn set_node_tokens(
        &mut self,
        id: NodeId,
        token_a: u16,
        token_b: u16,
        use_token_a: bool,
        use_token_b: bool,
    ) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        self.token_a[i] = token_a;
        self.token_b[i] = token_b;
        if use_token_a {
            self.node_flags[i] |= node_flags::USE_TOKEN_A;
        } else {
            self.node_flags[i] &= !node_flags::USE_TOKEN_A;
        }
        if use_token_b {
            self.node_flags[i] |= node_flags::USE_TOKEN_B;
        } else {
            self.node_flags[i] &= !node_flags::USE_TOKEN_B;
        }
        self.dirty_flags[i] |= dirty_flags::FILL;
        true
    }

    /// Sets visibility flag on a node.
    pub fn set_visibility(&mut self, id: NodeId, visible: bool) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        if visible {
            self.node_flags[i] |= node_flags::VISIBLE;
        } else {
            self.node_flags[i] &= !node_flags::VISIBLE;
        }
        self.dirty_flags[i] |= dirty_flags::TRANSFORM;
        true
    }

    /// Sets the accessibility label for `id`.
    pub fn set_aria_label(&mut self, id: NodeId, label: &str) -> bool {
        let Some(i) = self.dense_index(id) else {
            return false;
        };
        self.aria_labels[i].clear();
        self.aria_labels[i].push_str(label);
        self.dirty_flags[i] |= dirty_flags::A11Y;
        true
    }

    /// Returns the accessibility label for `id`, if valid.
    #[inline]
    pub fn aria_label(&self, id: NodeId) -> Option<&str> {
        self.dense_index(id).map(|i| self.aria_labels[i].as_str())
    }

    /// Triggers a theme transition to `theme_id` over `transition_ms`.
    pub fn set_theme(&mut self, theme_id: u32, transition_ms: f32) {
        self.active_theme_id = theme_id;
        if transition_ms <= 0.0 {
            self.theme_mix_t = 1.0;
            self.theme_spring.snap_to(1.0);
        } else {
            // Critically damped spring scaled so ~99% settles around transition_ms.
            let tau = (transition_ms as f32 / 1000.0).max(0.001);
            let omega = 5.0 / tau;
            let params = SpringParams::critically_damped(omega * omega, 1.0);
            self.theme_mix_t = 0.0;
            self.theme_spring = SpringState::new(0.0, 1.0, 0.0, params);
        }
    }

    /// Applies a single decoded [`Command`].
    pub fn apply_command(&mut self, cmd: &Command<'_>) {
        match *cmd {
            Command::CreateNode {
                node: _,
                parent,
                z_index,
                flags,
            } => {
                let id = self.create_node(parent);
                if let Some(i) = self.dense_index(id) {
                    self.z_index[i] = z_index;
                    self.node_flags[i] = flags | node_flags::VISIBLE;
                    self.z_dirty = true;
                }
            }
            Command::DestroyNode { node } => {
                self.destroy_node(node);
            }
            Command::SetTransform {
                node,
                center_x,
                center_y,
                half_width,
                half_height,
                rotation_rad,
                z_index,
            } => {
                self.set_transform(node, center_x, center_y, half_width, half_height, rotation_rad);
                self.set_z_index(node, z_index);
            }
            Command::SetShape {
                node,
                shape,
                param0,
                param1,
                csg_op,
                smooth_k,
                elevation_blur,
                elevation_spread,
            } => {
                self.set_shape_full(
                    node,
                    shape,
                    param0,
                    param1,
                    csg_op,
                    smooth_k,
                    elevation_blur,
                    elevation_spread,
                );
            }
            Command::SetFill {
                node,
                fill_kind,
                color_a,
                color_b,
                grad_geom,
                uv_rect,
                opacity,
            } => {
                self.set_fill(node, fill_kind, color_a, color_b, grad_geom, uv_rect, opacity);
            }
            Command::StartMorph {
                node,
                target_shape,
                target_param0,
                target_color,
                stiffness,
                damping,
                mass,
            } => {
                self.start_morph(
                    node,
                    target_shape,
                    target_param0,
                    Some(target_color),
                    SpringParams::new(stiffness, damping, mass),
                );
            }
            Command::StartSpring {
                node,
                property,
                target,
                stiffness,
                damping,
                mass,
            } => {
                self.start_spring(
                    node,
                    property,
                    target,
                    SpringParams::new(stiffness, damping, mass),
                );
            }
            Command::SetTheme {
                theme_id,
                transition_ms,
            } => {
                self.set_theme(theme_id, transition_ms);
            }
            Command::SetLayout {
                node,
                pos_x,
                pos_y,
                half_width,
                half_height,
                unit_flags,
            } => {
                if let Some(i) = self.dense_index(node) {
                    self.center_x[i] = pos_x;
                    self.center_y[i] = pos_y;
                    self.half_width[i] = half_width;
                    self.half_height[i] = half_height;
                    self.layout_unit_flags[i] = unit_flags;
                    self.dirty_flags[i] |= dirty_flags::LAYOUT | dirty_flags::TRANSFORM;
                }
            }
            Command::SetAriaLabel { node, label } => {
                self.set_aria_label(node, label);
            }
            Command::SetVisibility { node, visible } => {
                self.set_visibility(node, visible);
            }
            Command::SetParent { node, parent } => {
                self.set_parent(node, parent);
            }
            Command::SetNodeTokens {
                node,
                token_a,
                token_b,
                use_token_a,
                use_token_b,
            } => {
                self.set_node_tokens(node, token_a, token_b, use_token_a, use_token_b);
            }
        }
    }

    /// Decodes and applies all commands from a binary command buffer slice with zero heap allocations.
    ///
    /// Returns the number of commands executed on success.
    pub fn apply_command_buffer(&mut self, bytes: &[u8]) -> Result<usize, CmdError> {
        let mut count = 0usize;
        for item in CmdDecoder::new(bytes) {
            let cmd = item?;
            self.apply_command(&cmd);
            count += 1;
        }
        Ok(count)
    }

    /// Advances all active springs by `dt_sec` and packs `GpuNodeInstance`s in-place
    /// sorted back-to-front by `z_index`.
    ///
    /// Guaranteed **zero heap allocations** on the hot path.
    pub fn step_frame(&mut self, dt_sec: f32) {
        self.frame_arena.reset();

        if !self.theme_spring.is_settled() {
            self.theme_mix_t = self.theme_spring.step(dt_sec).clamp(0.0, 1.0);
        }

        let n = self.node_ids.len();
        for i in 0..n {
            let mut mask = self.spring_active_mask[i];
            if mask == 0 {
                continue;
            }

            if (mask & spring_mask::MORPH) != 0 {
                let v = self.morph_spring[i].step(dt_sec);
                self.morph_t[i] = v.clamp(0.0, 1.0);
                if self.morph_spring[i].is_settled() {
                    mask &= !spring_mask::MORPH;
                }
            }
            if (mask & spring_mask::POS_X) != 0 {
                self.center_x[i] = self.pos_x_spring[i].step(dt_sec);
                if self.pos_x_spring[i].is_settled() {
                    mask &= !spring_mask::POS_X;
                }
            }
            if (mask & spring_mask::POS_Y) != 0 {
                self.center_y[i] = self.pos_y_spring[i].step(dt_sec);
                if self.pos_y_spring[i].is_settled() {
                    mask &= !spring_mask::POS_Y;
                }
            }
            if (mask & spring_mask::HALF_W) != 0 {
                self.half_width[i] = self.half_w_spring[i].step(dt_sec);
                if self.half_w_spring[i].is_settled() {
                    mask &= !spring_mask::HALF_W;
                }
            }
            if (mask & spring_mask::HALF_H) != 0 {
                self.half_height[i] = self.half_h_spring[i].step(dt_sec);
                if self.half_h_spring[i].is_settled() {
                    mask &= !spring_mask::HALF_H;
                }
            }
            if (mask & spring_mask::ROT) != 0 {
                self.rotation_rad[i] = self.rot_spring[i].step(dt_sec);
                if self.rot_spring[i].is_settled() {
                    mask &= !spring_mask::ROT;
                }
            }
            if (mask & spring_mask::OPACITY) != 0 {
                self.opacity[i] = self.opacity_spring[i].step(dt_sec).clamp(0.0, 1.0);
                if self.opacity_spring[i].is_settled() {
                    mask &= !spring_mask::OPACITY;
                }
            }

            self.spring_active_mask[i] = mask;
            self.dirty_flags[i] |= dirty_flags::TRANSFORM | dirty_flags::SHAPE;
        }

        if self.z_dirty {
            for (pos, slot) in self.draw_order.iter_mut().enumerate() {
                *slot = pos as u32;
            }
            let z_slice = &self.z_index;
            // `sort_unstable_by` uses pdqsort in-place with zero heap allocations.
            self.draw_order
                .sort_unstable_by(|&a, &b| z_slice[a as usize].cmp(&z_slice[b as usize]));
            self.z_dirty = false;
        }

        for out_idx in 0..n {
            let i = self.draw_order[out_idx] as usize;
            let op = self.opacity[i];
            let mut ca = self.color_a[i].to_array();
            ca[3] *= op;
            let mut cb = self.color_b[i].to_array();
            cb[3] *= op;

            self.gpu_instances[out_idx] = GpuNodeInstance {
                pos_size: [
                    self.center_x[i],
                    self.center_y[i],
                    self.half_width[i],
                    self.half_height[i],
                ],
                params_a: [
                    self.param0_a[i],
                    self.param1_a[i],
                    self.elevation_blur[i],
                    self.elevation_spread[i],
                ],
                params_b: [
                    self.param0_b[i],
                    self.morph_t[i],
                    self.smooth_k[i],
                    self.rotation_rad[i],
                ],
                color_a: ca,
                color_b: cb,
                grad_geom: self.grad_geom[i],
                uv_rect: self.uv_rect[i],
                flags: [
                    GpuNodeInstance::pack_kinds(
                        self.shape_a[i],
                        self.shape_b[i],
                        self.fill_kind[i],
                        self.csg_op[i],
                    ),
                    GpuNodeInstance::pack_tokens(self.token_a[i], self.token_b[i]),
                    self.node_flags[i],
                    0,
                ],
            };
            self.dirty_flags[i] = 0;
        }
    }

    /// Performs front-to-back AABB hit testing over visible nodes in zero heap allocations.
    ///
    /// Returns the topmost [`NodeId`] whose bounding box contains `(x, y)`, or [`NodeId::INVALID`].
    pub fn hit_test_aabb(&self, x: f32, y: f32) -> NodeId {
        if self.z_dirty {
            // Walk front-to-back by linear scan over highest z_index when unsorted,
            // avoiding any mutation or allocation on `&self`.
            let mut best_id = NodeId::INVALID;
            let mut best_z = i32::MIN;
            for i in 0..self.node_ids.len() {
                if (self.node_flags[i] & node_flags::VISIBLE) == 0 {
                    continue;
                }
                let cx = self.center_x[i];
                let cy = self.center_y[i];
                let hw = self.half_width[i];
                let hh = self.half_height[i];
                if (x >= cx - hw) && (x <= cx + hw) && (y >= cy - hh) && (y <= cy + hh) {
                    let z = self.z_index[i];
                    if z >= best_z {
                        best_z = z;
                        best_id = self.node_ids[i];
                    }
                }
            }
            return best_id;
        }

        for &dense_idx in self.draw_order.iter().rev() {
            let i = dense_idx as usize;
            if (self.node_flags[i] & node_flags::VISIBLE) == 0 {
                continue;
            }
            let cx = self.center_x[i];
            let cy = self.center_y[i];
            let hw = self.half_width[i];
            let hh = self.half_height[i];
            if (x >= cx - hw) && (x <= cx + hw) && (y >= cy - hh) && (y <= cy + hh) {
                return self.node_ids[i];
            }
        }
        NodeId::INVALID
    }

    /// Returns the current `morph_t` value `[0.0, 1.0]` for `id`, if valid.
    #[inline]
    pub fn morph_t(&self, id: NodeId) -> Option<f32> {
        self.dense_index(id).map(|i| self.morph_t[i])
    }

    /// Returns the current transform `[center_x, center_y, half_width, half_height]` for `id`.
    #[inline]
    pub fn transform(&self, id: NodeId) -> Option<[f32; 4]> {
        self.dense_index(id).map(|i| {
            [
                self.center_x[i],
                self.center_y[i],
                self.half_width[i],
                self.half_height[i],
            ]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::CmdEncoder;
    use crate::color::Oklch;

    #[test]
    fn scene_hierarchy_swap_remove_and_aba() {
        let mut scene = SceneSoA::with_capacity(8);
        let root = scene.create_node(NodeId::INVALID);
        let c1 = scene.create_node(root);
        let c2 = scene.create_node(root);
        assert_eq!(scene.len(), 3);
        assert_eq!(scene.parent_of(c1), root);
        assert_eq!(scene.parent_of(c2), root);
        assert_eq!(scene.first_child_of(root), c2);

        // Destroying root detaches children and preserves dense indices via swap-remove.
        assert!(scene.destroy_node(root));
        assert!(!scene.contains(root));
        assert_eq!(scene.len(), 2);
        assert_eq!(scene.parent_of(c1), NodeId::INVALID);
        assert_eq!(scene.parent_of(c2), NodeId::INVALID);

        // New node reuses freed slot with higher generation; old `root` remains stale.
        let replacement = scene.create_node(NodeId::INVALID);
        assert_ne!(replacement, root);
        assert!(!scene.contains(root));
        assert!(scene.contains(replacement));
    }

    #[test]
    fn scene_z_order_morph_and_ssbo_slice() {
        let mut scene = SceneSoA::with_capacity(4);
        let back = scene.create_node(NodeId::INVALID);
        let front = scene.create_node(NodeId::INVALID);

        scene.set_transform(back, 50.0, 50.0, 40.0, 40.0, 0.0);
        scene.set_z_index(back, 1);
        scene.set_shape(back, ShapeKind::Circle, 0.0, 0.0);
        scene.set_fill_oklch(back, Oklch::new(0.7, 0.15, 30.0, 1.0));

        scene.set_transform(front, 55.0, 55.0, 20.0, 20.0, 0.0);
        scene.set_z_index(front, 10);
        scene.set_shape(front, ShapeKind::RoundedRect, 8.0, 0.0);
        scene.set_fill_oklch(front, Oklch::new(0.6, 0.18, 250.0, 0.5));

        scene.start_morph(
            back,
            ShapeKind::Squircle,
            12.0,
            Some(Oklch::new(0.8, 0.12, 140.0, 1.0).to_oklab()),
            SpringParams::default(),
        );

        for _ in 0..180 {
            scene.step_frame(1.0 / 120.0);
        }

        assert!(scene.morph_t(back).unwrap() > 0.99);
        assert_eq!(scene.hit_test_aabb(55.0, 55.0), front);
        assert_eq!(scene.hit_test_aabb(20.0, 20.0), back);

        let instances = scene.gpu_instances();
        assert_eq!(instances.len(), 2);
        // Back node is packed first (z=1 < z=10).
        assert_eq!(instances[0].pos_size, [50.0, 50.0, 40.0, 40.0]);
        assert_eq!(instances[1].pos_size, [55.0, 55.0, 20.0, 20.0]);
        // Opacity 0.5 multiplied into color_a alpha.
        assert!((instances[1].color_a[3] - 0.5).abs() < 1e-6);

        let bytes: &[u8] = bytemuck::cast_slice(instances);
        assert_eq!(bytes.len(), 2 * core::mem::size_of::<GpuNodeInstance>());
    }

    #[test]
    fn scene_applies_command_buffer() {
        let mut scene = SceneSoA::with_capacity(4);
        let n = scene.create_node(NodeId::INVALID);

        let mut enc = CmdEncoder::new();
        enc.encode(&Command::SetTransform {
            node: n,
            center_x: 200.0,
            center_y: 300.0,
            half_width: 60.0,
            half_height: 30.0,
            rotation_rad: 0.25,
            z_index: 3,
        });
        enc.encode(&Command::SetAriaLabel {
            node: n,
            label: "Submit",
        });
        enc.encode(&Command::SetNodeTokens {
            node: n,
            token_a: 4,
            token_b: 9,
            use_token_a: true,
            use_token_b: true,
        });

        let applied = scene.apply_command_buffer(enc.as_bytes()).unwrap();
        assert_eq!(applied, 3);
        assert_eq!(scene.aria_label(n), Some("Submit"));
        assert_eq!(scene.transform(n), Some([200.0, 300.0, 60.0, 30.0]));

        scene.step_frame(1.0 / 120.0);
        let inst = &scene.gpu_instances()[0];
        assert_eq!(inst.flags[1], GpuNodeInstance::pack_tokens(4, 9));
        assert_ne!(inst.flags[2] & node_flags::USE_TOKEN_A, 0);
        assert_ne!(inst.flags[2] & node_flags::USE_TOKEN_B, 0);
    }
}
