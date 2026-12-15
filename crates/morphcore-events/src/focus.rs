//! Spatial 2D keyboard focus navigation (Tab / Shift+Tab / Arrow keys) and Modal Focus Traps.

use crate::ring::{KeyCode, Modifiers};
use glam::Vec2;
use morphcore_core::NodeId;

/// Axis-aligned bounding rectangle in logical coordinates for focus scoring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl FocusRect {
    /// Creates a [`FocusRect`] from top-left `(x, y)` and `(width, height)`.
    #[inline]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Creates a [`FocusRect`] from minimum and maximum corner coordinates.
    #[inline]
    pub fn from_min_max(min: Vec2, max: Vec2) -> Self {
        Self {
            x: min.x,
            y: min.y,
            width: (max.x - min.x).max(0.0),
            height: (max.y - min.y).max(0.0),
        }
    }

    /// Creates a [`FocusRect`] from a center point and full `(width, height)`.
    #[inline]
    pub fn from_center_size(center: Vec2, size: Vec2) -> Self {
        let w = size.x.max(0.0);
        let h = size.y.max(0.0);
        Self {
            x: center.x - w * 0.5,
            y: center.y - h * 0.5,
            width: w,
            height: h,
        }
    }

    #[inline]
    pub const fn left(self) -> f32 {
        self.x
    }

    #[inline]
    pub const fn right(self) -> f32 {
        self.x + self.width
    }

    #[inline]
    pub const fn top(self) -> f32 {
        self.y
    }

    #[inline]
    pub const fn bottom(self) -> f32 {
        self.y + self.height
    }

    #[inline]
    pub fn center(self) -> Vec2 {
        Vec2::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }
}

/// Direction of keyboard focus traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FocusDirection {
    /// Logical forward (`Tab`).
    Next,
    /// Logical backward (`Shift+Tab`).
    Prev,
    /// Spatial 2D upward (`ArrowUp`).
    Up,
    /// Spatial 2D downward (`ArrowDown`).
    Down,
    /// Spatial 2D leftward (`ArrowLeft`).
    Left,
    /// Spatial 2D rightward (`ArrowRight`).
    Right,
}

impl FocusDirection {
    /// Maps a keyboard key press and modifier flags to a [`FocusDirection`].
    #[inline]
    pub const fn from_key(key: KeyCode, modifiers: Modifiers) -> Option<Self> {
        match key {
            KeyCode::Tab => {
                if modifiers.shift {
                    Some(Self::Prev)
                } else {
                    Some(Self::Next)
                }
            }
            KeyCode::ArrowUp => Some(Self::Up),
            KeyCode::ArrowDown => Some(Self::Down),
            KeyCode::ArrowLeft => Some(Self::Left),
            KeyCode::ArrowRight => Some(Self::Right),
            _ => None,
        }
    }
}

/// Focusable element descriptor registered with [`FocusManager`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusNode {
    /// Node identifier.
    pub id: NodeId,
    /// Optional parent node identifier (`NodeId::INVALID` for root-level nodes),
    /// used to determine modal focus trap subtree membership.
    pub parent: NodeId,
    /// Logical bounding rectangle in layout/viewport coordinates.
    pub rect: FocusRect,
    /// Sequential tab order (`>= 0` participates in `Tab`/`Shift+Tab`; `< 0` is
    /// skipped by `Tab` while still reachable via `set_focus` or arrow keys).
    pub tab_index: i32,
    /// Whether this node can currently receive focus.
    pub focusable: bool,
}

impl FocusNode {
    /// Creates a focusable root-level node with `tab_index = 0`.
    #[inline]
    pub const fn new(id: NodeId, rect: FocusRect) -> Self {
        Self {
            id,
            parent: NodeId::INVALID,
            rect,
            tab_index: 0,
            focusable: true,
        }
    }

    /// Sets the parent node for modal scope resolution.
    #[inline]
    pub const fn with_parent(mut self, parent: NodeId) -> Self {
        self.parent = parent;
        self
    }

    /// Sets the sequential `tab_index`.
    #[inline]
    pub const fn with_tab_index(mut self, tab_index: i32) -> Self {
        self.tab_index = tab_index;
        self
    }

    /// Sets whether this node can receive focus.
    #[inline]
    pub const fn with_focusable(mut self, focusable: bool) -> Self {
        self.focusable = focusable;
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct FocusTrap {
    scope_root: NodeId,
    restore_focus: Option<NodeId>,
}

/// Manages 2D spatial focus navigation, logical `Tab` order, and nested Modal Focus Traps.
#[derive(Debug, Default)]
pub struct FocusManager {
    nodes: Vec<FocusNode>,
    containers: Vec<(NodeId, NodeId)>,
    current_focus: Option<NodeId>,
    trap_stack: Vec<FocusTrap>,
}

impl FocusManager {
    /// Half-angle tangent for the directional search cone (`tan(75 deg)`).
    const CONE_TAN_75: f32 = 3.732_051;
    const MAX_HIERARCHY_DEPTH: usize = 256;

    /// Creates an empty [`FocusManager`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Removes all nodes, container links, traps, and clears focus.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.containers.clear();
        self.current_focus = None;
        self.trap_stack.clear();
    }

    /// Replaces the focusable node list while preserving active traps if still valid.
    pub fn set_nodes<I: IntoIterator<Item = FocusNode>>(&mut self, nodes: I) {
        self.nodes.clear();
        self.nodes.extend(nodes);
        if let Some(curr) = self.current_focus
            && !self.is_eligible_focus(curr)
        {
            self.current_focus = None;
        }
    }

    /// Inserts or updates a [`FocusNode`].
    pub fn upsert_node(&mut self, node: FocusNode) {
        if let Some(existing) = self.nodes.iter_mut().find(|n| n.id == node.id) {
            *existing = node;
        } else {
            self.nodes.push(node);
        }
        if self.current_focus == Some(node.id) && !self.is_eligible_focus(node.id) {
            self.current_focus = None;
        }
    }

    /// Removes a node from the focus registry.
    pub fn remove_node(&mut self, id: NodeId) {
        self.nodes.retain(|n| n.id != id);
        if self.current_focus == Some(id) {
            self.current_focus = None;
        }
    }

    /// Registers a non-focusable container's parent link so nested modal subtrees
    /// can be traced up to a trap's `scope_root`.
    pub fn register_container(&mut self, id: NodeId, parent: NodeId) {
        if let Some((_, existing_parent)) = self.containers.iter_mut().find(|(c, _)| *c == id) {
            *existing_parent = parent;
        } else {
            self.containers.push((id, parent));
        }
    }

    /// Returns the currently focused node, if any.
    #[inline]
    pub fn current_focus(&self) -> Option<NodeId> {
        self.current_focus
    }

    /// Returns the currently active modal focus trap's `scope_root`, if any.
    #[inline]
    pub fn active_focus_trap(&self) -> Option<NodeId> {
        self.trap_stack.last().map(|t| t.scope_root)
    }

    /// Attempts to set focus to `id` (or clears focus when `None`).
    ///
    /// Returns `false` and leaves focus unchanged if `Some(id)` is non-focusable,
    /// unknown, or outside the active modal focus trap.
    pub fn set_focus(&mut self, id: Option<NodeId>) -> bool {
        match id {
            None => {
                if self.trap_stack.is_empty() {
                    self.current_focus = None;
                    true
                } else {
                    false
                }
            }
            Some(target) => {
                if self.is_eligible_focus(target) {
                    self.current_focus = Some(target);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Pushes a modal focus trap rooted at `scope_root`.
    ///
    /// Focus is constrained to `scope_root` and its descendants until
    /// [`pop_focus_trap`](Self::pop_focus_trap) is called. If the current focus
    /// is outside `scope_root`, focus automatically moves to the first focusable
    /// node inside `scope_root` (if one exists).
    pub fn push_focus_trap(&mut self, scope_root: NodeId) {
        let restore_focus = self.current_focus;
        self.trap_stack.push(FocusTrap {
            scope_root,
            restore_focus,
        });

        let already_inside = self
            .current_focus
            .is_some_and(|id| self.is_eligible_focus(id));
        if !already_inside {
            self.current_focus = self.first_focusable_in_active_scope();
        }
    }

    /// Pops the top modal focus trap and restores the prior focus if still eligible.
    ///
    /// Returns the popped `scope_root`, or `None` if no trap was active.
    pub fn pop_focus_trap(&mut self) -> Option<NodeId> {
        let popped = self.trap_stack.pop()?;
        if let Some(prev) = popped.restore_focus
            && self.is_eligible_focus(prev)
        {
            self.current_focus = Some(prev);
        } else if let Some(curr) = self.current_focus
            && !self.is_eligible_focus(curr)
        {
            self.current_focus = self.first_focusable_in_active_scope();
        } else if self.current_focus.is_none() || popped.restore_focus.is_none() {
            self.current_focus = popped
                .restore_focus
                .filter(|&id| self.is_eligible_focus(id));
        }
        Some(popped.scope_root)
    }

    /// Returns `true` if `node` equals `scope_root` or descends from `scope_root`.
    pub fn is_in_scope(&self, node: NodeId, scope_root: NodeId) -> bool {
        if !node.is_valid() || !scope_root.is_valid() {
            return false;
        }
        let mut curr = node;
        for _ in 0..Self::MAX_HIERARCHY_DEPTH {
            if curr == scope_root {
                return true;
            }
            let Some(parent) = self.parent_of(curr) else {
                return false;
            };
            if !parent.is_valid() {
                return false;
            }
            curr = parent;
        }
        false
    }

    /// Handles a keyboard press (`Tab`, `Shift+Tab`, or Arrow keys) and moves
    /// focus if applicable. Returns `Some(new_focus)` when focus moved.
    pub fn handle_key(&mut self, key: KeyCode, modifiers: Modifiers) -> Option<NodeId> {
        let dir = FocusDirection::from_key(key, modifiers)?;
        self.navigate(dir)
    }

    /// Moves focus in `direction`, respecting logical `tab_index` order,
    /// 2D spatial cone/distance scoring, and any active modal focus trap.
    ///
    /// Returns `Some(new_focus)` if focus moved to a node, or `None` if no
    /// valid target existed in that direction.
    pub fn navigate(&mut self, direction: FocusDirection) -> Option<NodeId> {
        match direction {
            FocusDirection::Next => self.navigate_logical(true),
            FocusDirection::Prev => self.navigate_logical(false),
            FocusDirection::Up
            | FocusDirection::Down
            | FocusDirection::Left
            | FocusDirection::Right => self.navigate_spatial(direction),
        }
    }

    fn navigate_logical(&mut self, forward: bool) -> Option<NodeId> {
        let mut order = self.logical_tab_indices();
        if order.is_empty() {
            return None;
        }

        let next_node_idx = match self
            .current_focus
            .and_then(|curr| order.iter().position(|&idx| self.nodes[idx].id == curr))
        {
            Some(pos) => {
                let len = order.len();
                if forward {
                    order[(pos + 1) % len]
                } else {
                    order[(pos + len - 1) % len]
                }
            }
            None => {
                if forward {
                    order[0]
                } else {
                    *order.last().unwrap()
                }
            }
        };

        order.clear();
        let target = self.nodes[next_node_idx].id;
        self.current_focus = Some(target);
        Some(target)
    }

    fn navigate_spatial(&mut self, direction: FocusDirection) -> Option<NodeId> {
        let current_node = self
            .current_focus
            .and_then(|id| self.nodes.iter().find(|n| n.id == id && self.in_active_trap(n.id)));

        let Some(curr) = current_node else {
            let fallback = self.first_focusable_in_active_scope()?;
            self.current_focus = Some(fallback);
            return Some(fallback);
        };

        let curr_id = curr.id;
        let curr_rect = curr.rect;
        let curr_center = curr_rect.center();

        let mut best: Option<(f32, usize, NodeId)> = None;

        for (order_idx, cand) in self.nodes.iter().enumerate() {
            if cand.id == curr_id || !cand.focusable || !self.in_active_trap(cand.id) {
                continue;
            }

            let cand_center = cand.rect.center();
            let delta = cand_center - curr_center;
            let (d_par, d_perp) = match direction {
                FocusDirection::Right => (delta.x, delta.y.abs()),
                FocusDirection::Left => (-delta.x, delta.y.abs()),
                FocusDirection::Down => (delta.y, delta.x.abs()),
                FocusDirection::Up => (-delta.y, delta.x.abs()),
                FocusDirection::Next | FocusDirection::Prev => unreachable!(),
            };

            if d_par <= 1e-3 {
                continue;
            }

            let in_cone = d_perp <= d_par * Self::CONE_TAN_75;
            let ortho_overlap = Self::orthogonal_overlap(curr_rect, cand.rect, direction);
            if !in_cone && !ortho_overlap {
                continue;
            }

            // Primary distance + weighted orthogonal penalty favors aligned neighbors.
            let score = d_par * d_par + 4.0 * d_perp * d_perp;
            match best {
                None => best = Some((score, order_idx, cand.id)),
                Some((best_score, best_order, _)) => {
                    if score < best_score - 1e-4
                        || ((score - best_score).abs() <= 1e-4 && order_idx < best_order)
                    {
                        best = Some((score, order_idx, cand.id));
                    }
                }
            }
        }

        let (_, _, target) = best?;
        self.current_focus = Some(target);
        Some(target)
    }

    #[inline]
    fn orthogonal_overlap(a: FocusRect, b: FocusRect, direction: FocusDirection) -> bool {
        match direction {
            FocusDirection::Left | FocusDirection::Right => {
                a.top() < b.bottom() && b.top() < a.bottom()
            }
            FocusDirection::Up | FocusDirection::Down => {
                a.left() < b.right() && b.left() < a.right()
            }
            FocusDirection::Next | FocusDirection::Prev => false,
        }
    }

    fn logical_tab_indices(&self) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.focusable && n.tab_index >= 0 && self.in_active_trap(n.id))
            .map(|(i, _)| i)
            .collect();
        indices.sort_by_key(|&i| (self.nodes[i].tab_index, i));
        indices
    }

    fn first_focusable_in_active_scope(&self) -> Option<NodeId> {
        let tab_order = self.logical_tab_indices();
        if let Some(&first_idx) = tab_order.first() {
            return Some(self.nodes[first_idx].id);
        }
        self.nodes
            .iter()
            .find(|n| n.focusable && self.in_active_trap(n.id))
            .map(|n| n.id)
    }

    #[inline]
    fn in_active_trap(&self, node: NodeId) -> bool {
        match self.trap_stack.last() {
            Some(trap) => self.is_in_scope(node, trap.scope_root),
            None => true,
        }
    }

    #[inline]
    fn is_eligible_focus(&self, node: NodeId) -> bool {
        self.nodes
            .iter()
            .any(|n| n.id == node && n.focusable && self.in_active_trap(node))
    }

    #[inline]
    fn parent_of(&self, node: NodeId) -> Option<NodeId> {
        if let Some(n) = self.nodes.iter().find(|n| n.id == node) {
            return Some(n.parent);
        }
        self.containers
            .iter()
            .find(|(c, _)| *c == node)
            .map(|(_, p)| *p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(idx: u32) -> NodeId {
        NodeId::from_parts(idx, 1)
    }

    #[test]
    fn logical_tab_and_shift_tab_order_and_wrap() {
        let a = node(1);
        let b = node(2);
        let c = node(3);
        let skipped = node(4);

        let mut fm = FocusManager::new();
        fm.set_nodes([
            FocusNode::new(c, FocusRect::new(200.0, 0.0, 50.0, 30.0)).with_tab_index(2),
            FocusNode::new(a, FocusRect::new(0.0, 0.0, 50.0, 30.0)).with_tab_index(0),
            FocusNode::new(skipped, FocusRect::new(300.0, 0.0, 50.0, 30.0)).with_tab_index(-1),
            FocusNode::new(b, FocusRect::new(100.0, 0.0, 50.0, 30.0)).with_tab_index(1),
        ]);

        assert_eq!(fm.handle_key(KeyCode::Tab, Modifiers::NONE), Some(a));
        assert_eq!(fm.handle_key(KeyCode::Tab, Modifiers::NONE), Some(b));
        assert_eq!(fm.handle_key(KeyCode::Tab, Modifiers::NONE), Some(c));
        // Wraps around to start (`a`), skipping `tab_index == -1`.
        assert_eq!(fm.handle_key(KeyCode::Tab, Modifiers::NONE), Some(a));
        // Shift+Tab wraps backward to `c`, then `b`.
        assert_eq!(fm.handle_key(KeyCode::Tab, Modifiers::SHIFT), Some(c));
        assert_eq!(fm.handle_key(KeyCode::Tab, Modifiers::SHIFT), Some(b));
    }

    #[test]
    fn spatial_2d_arrow_navigation_grid() {
        // 3x2 grid:
        // [1] [2] [3]
        // [4] [5] [6]
        let n1 = node(1);
        let n2 = node(2);
        let n3 = node(3);
        let n4 = node(4);
        let n5 = node(5);
        let n6 = node(6);

        let mut fm = FocusManager::new();
        fm.set_nodes([
            FocusNode::new(n1, FocusRect::new(0.0, 0.0, 80.0, 40.0)),
            FocusNode::new(n2, FocusRect::new(100.0, 0.0, 80.0, 40.0)),
            FocusNode::new(n3, FocusRect::new(200.0, 0.0, 80.0, 40.0)),
            FocusNode::new(n4, FocusRect::new(0.0, 60.0, 80.0, 40.0)),
            FocusNode::new(n5, FocusRect::new(100.0, 60.0, 80.0, 40.0)),
            FocusNode::new(n6, FocusRect::new(200.0, 60.0, 80.0, 40.0)),
        ]);

        assert!(fm.set_focus(Some(n1)));
        assert_eq!(fm.handle_key(KeyCode::ArrowRight, Modifiers::NONE), Some(n2));
        assert_eq!(fm.handle_key(KeyCode::ArrowRight, Modifiers::NONE), Some(n3));
        // Boundary: pressing Right at rightmost column leaves focus on n3.
        assert_eq!(fm.handle_key(KeyCode::ArrowRight, Modifiers::NONE), None);
        assert_eq!(fm.current_focus(), Some(n3));

        assert_eq!(fm.handle_key(KeyCode::ArrowDown, Modifiers::NONE), Some(n6));
        assert_eq!(fm.handle_key(KeyCode::ArrowLeft, Modifiers::NONE), Some(n5));
        assert_eq!(fm.handle_key(KeyCode::ArrowUp, Modifiers::NONE), Some(n2));
        assert_eq!(fm.handle_key(KeyCode::ArrowLeft, Modifiers::NONE), Some(n1));
    }

    #[test]
    fn modal_focus_trap_containment_and_nested_restore() {
        let root = node(100);
        let bg_btn = node(1);
        let modal = node(200);
        let modal_container = node(201);
        let m1 = node(2);
        let m2 = node(3);

        let mut fm = FocusManager::new();
        fm.register_container(modal_container, modal);
        fm.set_nodes([
            FocusNode::new(bg_btn, FocusRect::new(0.0, 0.0, 100.0, 40.0)).with_parent(root),
            FocusNode::new(m1, FocusRect::new(50.0, 100.0, 100.0, 40.0))
                .with_parent(modal_container),
            FocusNode::new(m2, FocusRect::new(180.0, 100.0, 100.0, 40.0)).with_parent(modal),
        ]);

        assert!(fm.set_focus(Some(bg_btn)));
        assert_eq!(fm.current_focus(), Some(bg_btn));

        // Pushing modal trap automatically moves focus inside `modal`.
        fm.push_focus_trap(modal);
        assert_eq!(fm.active_focus_trap(), Some(modal));
        assert_eq!(fm.current_focus(), Some(m1));

        // Direct set_focus outside the modal trap is rejected.
        assert!(!fm.set_focus(Some(bg_btn)));
        assert_eq!(fm.current_focus(), Some(m1));

        // Tab and Arrows stay strictly contained inside `modal`.
        assert_eq!(fm.navigate(FocusDirection::Next), Some(m2));
        assert_eq!(fm.navigate(FocusDirection::Next), Some(m1));
        assert_eq!(fm.navigate(FocusDirection::Up), None);
        assert_eq!(fm.current_focus(), Some(m1));

        // Popping the trap restores focus to `bg_btn`.
        assert_eq!(fm.pop_focus_trap(), Some(modal));
        assert_eq!(fm.active_focus_trap(), None);
        assert_eq!(fm.current_focus(), Some(bg_btn));
    }
}
