//! Tight 2D AABBs and a zero-allocation dynamic SAH Bounding Volume Hierarchy (BVH).
//!
//! All point and rectangle queries traverse the tree using a fixed `[u32; 64]`
//! stack on the call stack, performing zero heap allocations.

use bytemuck::{Pod, Zeroable};

/// Traversal stack capacity for iterative BVH queries.
pub const BVH_STACK_CAP: usize = 64;

/// Sentinel index indicating no node / invalid handle.
const INVALID_NODE: u32 = u32::MAX;

/// Tight 2D Axis-Aligned Bounding Box (`[min_x, min_y]` to `[max_x, max_y]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Aabb2 {
    pub min: [f32; 2],
    pub max: [f32; 2],
}

impl Default for Aabb2 {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb2 {
    /// Empty inverted bounding box ready for point/box union accumulation.
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY, f32::INFINITY],
        max: [f32::NEG_INFINITY, f32::NEG_INFINITY],
    };

    /// Creates an AABB from `min` and `max` corners.
    #[inline]
    pub const fn new(min: [f32; 2], max: [f32; 2]) -> Self {
        Self { min, max }
    }

    /// Creates an AABB from `[min_x, min_y, max_x, max_y]`.
    #[inline]
    pub const fn from_rect(rect: [f32; 4]) -> Self {
        Self {
            min: [rect[0], rect[1]],
            max: [rect[2], rect[3]],
        }
    }

    /// Converts this AABB to `[min_x, min_y, max_x, max_y]`.
    #[inline]
    pub const fn to_rect(self) -> [f32; 4] {
        [self.min[0], self.min[1], self.max[0], self.max[1]]
    }

    /// Creates an AABB from center and half-extents.
    #[inline]
    pub fn from_center_half_size(center: [f32; 2], half_size: [f32; 2]) -> Self {
        let hx = half_size[0].abs();
        let hy = half_size[1].abs();
        Self {
            min: [center[0] - hx, center[1] - hy],
            max: [center[0] + hx, center[1] + hy],
        }
    }

    /// Creates a tight world-space AABB for a rotated local box `[-hx..hx, -hy..hy]`.
    #[inline]
    pub fn from_rotated_box(center: [f32; 2], half_size: [f32; 2], rotation_rad: f32) -> Self {
        let hx = half_size[0].abs();
        let hy = half_size[1].abs();
        if rotation_rad == 0.0 {
            return Self::from_center_half_size(center, [hx, hy]);
        }
        let c = rotation_rad.cos().abs();
        let s = rotation_rad.sin().abs();
        let rx = c * hx + s * hy;
        let ry = s * hx + c * hy;
        Self {
            min: [center[0] - rx, center[1] - ry],
            max: [center[0] + rx, center[1] + ry],
        }
    }

    /// Returns `true` if the AABB is empty (inverted or NaN).
    #[inline]
    pub fn is_empty(self) -> bool {
        !(self.min[0] <= self.max[0] && self.min[1] <= self.max[1])
    }

    /// Returns `true` if point `p` lies inside or on the boundary of this AABB.
    #[inline]
    pub fn contains_point(self, p: [f32; 2]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
    }

    /// Returns `true` if `other` is completely contained inside `self`.
    #[inline]
    pub fn contains_aabb(self, other: Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && other.min[0] >= self.min[0]
            && other.min[1] >= self.min[1]
            && other.max[0] <= self.max[0]
            && other.max[1] <= self.max[1]
    }

    /// Returns `true` if `self` overlaps `other` (inclusive of touching edges).
    #[inline]
    pub fn intersects(self, other: Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
    }

    /// Returns the union of two AABBs.
    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: [self.min[0].min(other.min[0]), self.min[1].min(other.min[1])],
            max: [self.max[0].max(other.max[0]), self.max[1].max(other.max[1])],
        }
    }

    /// Expands this AABB in-place to include point `p`.
    #[inline]
    pub fn expand_point(&mut self, p: [f32; 2]) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
    }

    /// Expands this AABB symmetrically by `margin` on all sides.
    #[inline]
    pub fn pad(self, margin: f32) -> Self {
        if self.is_empty() {
            return self;
        }
        Self {
            min: [self.min[0] - margin, self.min[1] - margin],
            max: [self.max[0] + margin, self.max[1] + margin],
        }
    }

    /// Center point of the AABB.
    #[inline]
    pub fn center(self) -> [f32; 2] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
        ]
    }

    /// Width and height `[w, h]`.
    #[inline]
    pub fn size(self) -> [f32; 2] {
        if self.is_empty() {
            [0.0, 0.0]
        } else {
            [
                (self.max[0] - self.min[0]).max(0.0),
                (self.max[1] - self.min[1]).max(0.0),
            ]
        }
    }

    /// Half-perimeter `w + h`, used as the 2D SAH surface-area proxy.
    #[inline]
    pub fn half_perimeter(self) -> f32 {
        if self.is_empty() {
            0.0
        } else {
            (self.max[0] - self.min[0]).max(0.0) + (self.max[1] - self.min[1]).max(0.0)
        }
    }

    /// Area `w * h`.
    #[inline]
    pub fn area(self) -> f32 {
        if self.is_empty() {
            0.0
        } else {
            (self.max[0] - self.min[0]).max(0.0) * (self.max[1] - self.min[1]).max(0.0)
        }
    }

    /// Combined 2D SAH cost metric (area + small perimeter tie-breaker for zero-area lines).
    #[inline]
    fn sah_cost(self) -> f32 {
        if self.is_empty() {
            0.0
        } else {
            let w = (self.max[0] - self.min[0]).max(0.0);
            let h = (self.max[1] - self.min[1]).max(0.0);
            w * h + 1e-3 * (w + h)
        }
    }
}

/// Entry inserted into [`DynamicBvh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhEntry {
    pub id: u32,
    pub aabb: Aabb2,
    pub z_index: i32,
}

impl BvhEntry {
    /// Creates a new BVH entry.
    #[inline]
    pub const fn new(id: u32, aabb: Aabb2, z_index: i32) -> Self {
        Self { id, aabb, z_index }
    }
}

/// Internal flat-array node of [`DynamicBvh`].
#[derive(Debug, Clone, Copy)]
struct BvhNode {
    aabb: Aabb2,
    parent: u32,
    /// For leaves: user `id`. For internal nodes: left child index.
    left_or_id: u32,
    /// For leaves: `INVALID_NODE`. For internal nodes: right child index. For free nodes: next free index.
    right_or_next: u32,
    /// Subtree maximum `z_index` (leaf's own `z_index` for leaves).
    max_z: i32,
    /// Subtree height (`0` for leaves, `-1` when freed).
    height: i32,
}

impl BvhNode {
    #[inline]
    const fn is_leaf(&self) -> bool {
        self.height == 0
    }
}

const SAH_BINS: usize = 12;

#[derive(Debug, Clone, Copy)]
struct SahBin {
    aabb: Aabb2,
    count: u32,
}

impl SahBin {
    const EMPTY: Self = Self {
        aabb: Aabb2::EMPTY,
        count: 0,
    };
}

/// Dynamic 2D Bounding Volume Hierarchy with SAH construction, O(N) refit,
/// incremental updates, and zero-allocation fixed-stack queries.
#[derive(Debug, Clone)]
pub struct DynamicBvh {
    nodes: Vec<BvhNode>,
    root: u32,
    free_head: u32,
    /// Maps handle index `0..H` -> node index (or `INVALID_NODE` if removed).
    leaf_nodes: Vec<u32>,
    /// Free list of recycled handles.
    free_handles: Vec<u32>,
    /// Active leaf count.
    leaf_count: usize,
    /// True directly after `build_sah` (parent index < child index for all internal nodes).
    topo_sorted: bool,
    /// Pre-allocated scratch buffers for zero-alloc `build_sah` rebuilds.
    scratch_indices: Vec<u32>,
    scratch_entries: Vec<BvhEntry>,
}

impl Default for DynamicBvh {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicBvh {
    /// Creates an empty BVH.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: INVALID_NODE,
            free_head: INVALID_NODE,
            leaf_nodes: Vec::new(),
            free_handles: Vec::new(),
            leaf_count: 0,
            topo_sorted: false,
            scratch_indices: Vec::new(),
            scratch_entries: Vec::new(),
        }
    }

    /// Creates an empty BVH pre-allocated for `capacity` active leaves.
    pub fn with_capacity(capacity: usize) -> Self {
        let node_cap = capacity.saturating_mul(2);
        Self {
            nodes: Vec::with_capacity(node_cap),
            root: INVALID_NODE,
            free_head: INVALID_NODE,
            leaf_nodes: Vec::with_capacity(capacity),
            free_handles: Vec::new(),
            leaf_count: 0,
            topo_sorted: false,
            scratch_indices: Vec::with_capacity(capacity),
            scratch_entries: Vec::with_capacity(capacity),
        }
    }

    /// Number of active leaf entries currently stored in the BVH.
    #[inline]
    pub fn len(&self) -> usize {
        self.leaf_count
    }

    /// Returns `true` if the BVH contains no active leaves.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.leaf_count == 0
    }

    /// Clears all nodes and handles while keeping allocated buffer capacities.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root = INVALID_NODE;
        self.free_head = INVALID_NODE;
        self.leaf_nodes.clear();
        self.free_handles.clear();
        self.leaf_count = 0;
        self.topo_sorted = true;
    }

    /// Builds a balanced Surface Area Heuristic (SAH) BVH over `entries`.
    ///
    /// Returns handles implicitly equal to `0..entries.len()` for valid non-empty
    /// entries (empty AABBs are skipped with `INVALID_NODE` handles so `handle == i`
    /// always maps directly to `entries[i]`).
    ///
    /// Reuses internal buffer capacities; after warm-up of capacity `>= entries.len()`,
    /// repeated rebuilds perform zero heap allocations.
    pub fn build_sah(&mut self, entries: &[BvhEntry]) {
        self.clear();
        if entries.is_empty() {
            return;
        }

        self.scratch_entries.clear();
        self.scratch_entries.extend_from_slice(entries);
        self.scratch_indices.clear();
        self.leaf_nodes.resize(entries.len(), INVALID_NODE);

        for (i, entry) in entries.iter().enumerate() {
            if !entry.aabb.is_empty() {
                self.scratch_indices.push(i as u32);
            }
        }

        if self.scratch_indices.is_empty() {
            return;
        }

        let active_count = self.scratch_indices.len();
        self.leaf_count = active_count;
        let needed_nodes = active_count * 2 - 1;
        if self.nodes.capacity() < needed_nodes {
            self.nodes.reserve(needed_nodes - self.nodes.len());
        }

        self.root = self.build_sah_recursive(0, active_count, INVALID_NODE);
        self.topo_sorted = true;
    }

    fn build_sah_recursive(&mut self, start: usize, end: usize, parent: u32) -> u32 {
        let count = end - start;
        debug_assert!(count >= 1);

        if count == 1 {
            let handle = self.scratch_indices[start];
            let entry = self.scratch_entries[handle as usize];
            let node_idx = self.nodes.len() as u32;
            self.nodes.push(BvhNode {
                aabb: entry.aabb,
                parent,
                left_or_id: entry.id,
                right_or_next: INVALID_NODE,
                max_z: entry.z_index,
                height: 0,
            });
            self.leaf_nodes[handle as usize] = node_idx;
            return node_idx;
        }

        // Compute bounds of primitives and centroids in [start, end).
        let mut bounds = Aabb2::EMPTY;
        let mut centroid_bounds = Aabb2::EMPTY;
        for &h in &self.scratch_indices[start..end] {
            let aabb = self.scratch_entries[h as usize].aabb;
            bounds = bounds.union(aabb);
            centroid_bounds.expand_point(aabb.center());
        }

        let parent_cost = bounds.sah_cost().max(1e-9);
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;

        // Evaluate binned SAH along both X and Y axes.
        for axis in 0..2 {
            let cmin = centroid_bounds.min[axis];
            let cmax = centroid_bounds.max[axis];
            let span = cmax - cmin;
            if span <= 1e-6 {
                continue;
            }

            let mut bins = [SahBin::EMPTY; SAH_BINS];
            let scale = (SAH_BINS as f32) / span;

            for &h in &self.scratch_indices[start..end] {
                let aabb = self.scratch_entries[h as usize].aabb;
                let c = aabb.center()[axis];
                let mut b = ((c - cmin) * scale) as usize;
                if b >= SAH_BINS {
                    b = SAH_BINS - 1;
                }
                bins[b].count += 1;
                bins[b].aabb = bins[b].aabb.union(aabb);
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_count = [0u32; SAH_BINS - 1];
            let mut acc_box = Aabb2::EMPTY;
            let mut acc_cnt = 0u32;
            for i in 0..(SAH_BINS - 1) {
                acc_box = acc_box.union(bins[i].aabb);
                acc_cnt += bins[i].count;
                left_area[i] = acc_box.sah_cost();
                left_count[i] = acc_cnt;
            }

            let mut right_area = [0.0f32; SAH_BINS - 1];
            let mut right_count = [0u32; SAH_BINS - 1];
            acc_box = Aabb2::EMPTY;
            acc_cnt = 0;
            for i in (0..(SAH_BINS - 1)).rev() {
                acc_box = acc_box.union(bins[i + 1].aabb);
                acc_cnt += bins[i + 1].count;
                right_area[i] = acc_box.sah_cost();
                right_count[i] = acc_cnt;
            }

            for i in 0..(SAH_BINS - 1) {
                if left_count[i] == 0 || right_count[i] == 0 {
                    continue;
                }
                let cost = (left_count[i] as f32 * left_area[i]
                    + right_count[i] as f32 * right_area[i])
                    / parent_cost;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = cmin + ((i + 1) as f32) * (span / SAH_BINS as f32);
                }
            }
        }

        let mid = if best_cost.is_finite() {
            // Partition in-place around best_split_pos on best_axis.
            let mut i = start;
            let mut j = end;
            while i < j {
                let c = self.scratch_entries[self.scratch_indices[i] as usize]
                    .aabb
                    .center()[best_axis];
                if c < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    self.scratch_indices.swap(i, j);
                }
            }
            if i == start || i == end {
                start + count / 2
            } else {
                i
            }
        } else {
            // Median fallback on longest centroid axis (keeps depth <= log2(N) + 1).
            let c_span_x = centroid_bounds.max[0] - centroid_bounds.min[0];
            let c_span_y = centroid_bounds.max[1] - centroid_bounds.min[1];
            let axis = usize::from(c_span_y > c_span_x);
            let mid = start + count / 2;
            let entries = &self.scratch_entries;
            self.scratch_indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                let ca = entries[a as usize].aabb.center()[axis];
                let cb = entries[b as usize].aabb.center()[axis];
                ca.total_cmp(&cb)
            });
            mid
        };

        // Pre-allocate internal node BEFORE recursing so parent idx < child idx (topo_sorted).
        let node_idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode {
            aabb: bounds,
            parent,
            left_or_id: INVALID_NODE,
            right_or_next: INVALID_NODE,
            max_z: i32::MIN,
            height: 0,
        });

        let left = self.build_sah_recursive(start, mid, node_idx);
        let right = self.build_sah_recursive(mid, end, node_idx);

        let left_node = self.nodes[left as usize];
        let right_node = self.nodes[right as usize];
        let node = &mut self.nodes[node_idx as usize];
        node.left_or_id = left;
        node.right_or_next = right;
        node.aabb = left_node.aabb.union(right_node.aabb);
        node.max_z = left_node.max_z.max(right_node.max_z);
        node.height = 1 + left_node.height.max(right_node.height);

        node_idx
    }

    fn alloc_node(&mut self, node: BvhNode) -> u32 {
        if self.free_head != INVALID_NODE {
            let idx = self.free_head;
            self.free_head = self.nodes[idx as usize].right_or_next;
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        self.nodes[idx as usize].height = -1;
        self.nodes[idx as usize].right_or_next = self.free_head;
        self.free_head = idx;
    }

    /// Inserts a new entry using SAH-guided sibling selection and AVL tree balancing.
    /// Returns its handle `u32`.
    pub fn insert(&mut self, entry: BvhEntry) -> u32 {
        let handle = if let Some(h) = self.free_handles.pop() {
            h
        } else {
            let h = self.leaf_nodes.len() as u32;
            self.leaf_nodes.push(INVALID_NODE);
            h
        };

        if entry.aabb.is_empty() {
            self.leaf_nodes[handle as usize] = INVALID_NODE;
            return handle;
        }

        self.topo_sorted = false;
        self.leaf_count += 1;
        let leaf_idx = self.alloc_node(BvhNode {
            aabb: entry.aabb,
            parent: INVALID_NODE,
            left_or_id: entry.id,
            right_or_next: INVALID_NODE,
            max_z: entry.z_index,
            height: 0,
        });
        self.leaf_nodes[handle as usize] = leaf_idx;
        self.insert_leaf_node(leaf_idx);
        handle
    }

    /// Removes a previously inserted/built leaf by handle, returning its entry if active.
    pub fn remove(&mut self, handle: u32) -> Option<BvhEntry> {
        let &leaf_idx = self.leaf_nodes.get(handle as usize)?;
        if leaf_idx == INVALID_NODE {
            return None;
        }
        let leaf = self.nodes[leaf_idx as usize];
        let entry = BvhEntry {
            id: leaf.left_or_id,
            aabb: leaf.aabb,
            z_index: leaf.max_z,
        };
        self.remove_leaf_node(leaf_idx);
        self.free_node(leaf_idx);
        self.leaf_nodes[handle as usize] = INVALID_NODE;
        self.free_handles.push(handle);
        self.leaf_count -= 1;
        self.topo_sorted = false;
        Some(entry)
    }

    /// Updates a leaf's tight AABB (and optionally `z_index`) via $O(\log N)$ ancestor refit.
    ///
    /// Keeps existing tree topology; fast when elements move small distances.
    pub fn update_aabb(&mut self, handle: u32, new_aabb: Aabb2, new_z: Option<i32>) -> bool {
        let Some(&leaf_idx) = self.leaf_nodes.get(handle as usize) else {
            return false;
        };
        if leaf_idx == INVALID_NODE || new_aabb.is_empty() {
            return false;
        }
        self.nodes[leaf_idx as usize].aabb = new_aabb;
        if let Some(z) = new_z {
            self.nodes[leaf_idx as usize].max_z = z;
        }
        self.refit_ancestors(self.nodes[leaf_idx as usize].parent);
        true
    }

    /// Incrementally updates a leaf by removing and re-inserting at the SAH-optimal sibling.
    ///
    /// Maintains tight AABBs and optimal SAH quality when elements teleport or resize wildly.
    pub fn update_incremental(&mut self, handle: u32, new_aabb: Aabb2, new_z: i32) -> bool {
        let Some(&leaf_idx) = self.leaf_nodes.get(handle as usize) else {
            return false;
        };
        if leaf_idx == INVALID_NODE {
            return false;
        }
        if new_aabb.is_empty() {
            self.remove(handle);
            return true;
        }

        self.remove_leaf_node(leaf_idx);
        self.nodes[leaf_idx as usize].aabb = new_aabb;
        self.nodes[leaf_idx as usize].max_z = new_z;
        self.nodes[leaf_idx as usize].parent = INVALID_NODE;
        self.insert_leaf_node(leaf_idx);
        self.topo_sorted = false;
        true
    }

    /// Updates a leaf's AABB without refitting ancestors yet; call [`DynamicBvh::refit`] once
    /// after updating all moved leaves to refit the entire tree in $O(N)$ time.
    #[inline]
    pub fn set_leaf_aabb_deferred(&mut self, handle: u32, new_aabb: Aabb2, new_z: Option<i32>) {
        if let Some(&leaf_idx) = self.leaf_nodes.get(handle as usize)
            && leaf_idx != INVALID_NODE
        {
            self.nodes[leaf_idx as usize].aabb = new_aabb;
            if let Some(z) = new_z {
                self.nodes[leaf_idx as usize].max_z = z;
            }
        }
    }

    /// Fast $O(N)$ bottom-up refit of all internal AABBs, `max_z`, and heights.
    ///
    /// After `build_sah`, executes in a single sequential reverse pass over the flat
    /// node array with zero stack overhead and zero allocations.
    pub fn refit(&mut self) {
        if self.root == INVALID_NODE {
            return;
        }
        if self.topo_sorted {
            for idx in (0..self.nodes.len()).rev() {
                let node = self.nodes[idx];
                if node.height > 0 {
                    let left = self.nodes[node.left_or_id as usize];
                    let right = self.nodes[node.right_or_next as usize];
                    let n = &mut self.nodes[idx];
                    n.aabb = left.aabb.union(right.aabb);
                    n.max_z = left.max_z.max(right.max_z);
                    n.height = 1 + left.height.max(right.height);
                }
            }
            return;
        }

        // General iterative post-order refit using fixed stack (zero heap allocations).
        let mut stack = [0u32; BVH_STACK_CAP * 2];
        let mut visited = [false; BVH_STACK_CAP * 2];
        let mut sp = 1usize;
        stack[0] = self.root;
        visited[0] = false;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let is_vis = visited[sp];
            let node = self.nodes[idx as usize];
            if node.is_leaf() {
                continue;
            }
            if is_vis {
                let left = self.nodes[node.left_or_id as usize];
                let right = self.nodes[node.right_or_next as usize];
                let n = &mut self.nodes[idx as usize];
                n.aabb = left.aabb.union(right.aabb);
                n.max_z = left.max_z.max(right.max_z);
                n.height = 1 + left.height.max(right.height);
            } else if sp + 3 <= stack.len() {
                stack[sp] = idx;
                visited[sp] = true;
                sp += 1;
                stack[sp] = node.left_or_id;
                visited[sp] = false;
                sp += 1;
                stack[sp] = node.right_or_next;
                visited[sp] = false;
                sp += 1;
            }
        }
    }

    fn insert_leaf_node(&mut self, leaf_idx: u32) {
        if self.root == INVALID_NODE {
            self.root = leaf_idx;
            self.nodes[leaf_idx as usize].parent = INVALID_NODE;
            return;
        }

        // Find best sibling using branch-and-bound SAH cost.
        let leaf_aabb = self.nodes[leaf_idx as usize].aabb;
        let leaf_cost = leaf_aabb.sah_cost();

        let mut best_sibling = self.root;
        let mut best_cost = self.nodes[self.root as usize].aabb.union(leaf_aabb).sah_cost();

        // Iterative branch-and-bound priority-free walk using fixed stack.
        let mut stack_node = [0u32; BVH_STACK_CAP];
        let mut stack_inh = [0.0f32; BVH_STACK_CAP];
        stack_node[0] = self.root;
        stack_inh[0] = 0.0;
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let cur = stack_node[sp];
            let inherited = stack_inh[sp];
            let node = self.nodes[cur as usize];

            let combined_cost = node.aabb.union(leaf_aabb).sah_cost();
            let total_cost = combined_cost + inherited;
            if total_cost < best_cost {
                best_cost = total_cost;
                best_sibling = cur;
            }

            if !node.is_leaf() {
                let delta = combined_cost - node.aabb.sah_cost();
                let child_inherited = inherited + delta;
                let lower_bound = leaf_cost + child_inherited;
                if lower_bound < best_cost && sp + 2 <= BVH_STACK_CAP {
                    let left = node.left_or_id;
                    let right = node.right_or_next;
                    let lc = self.nodes[left as usize].aabb.union(leaf_aabb).sah_cost();
                    let rc = self.nodes[right as usize].aabb.union(leaf_aabb).sah_cost();
                    // Push larger cost first so smaller cost is popped first.
                    if lc < rc {
                        stack_node[sp] = right;
                        stack_inh[sp] = child_inherited;
                        stack_node[sp + 1] = left;
                        stack_inh[sp + 1] = child_inherited;
                    } else {
                        stack_node[sp] = left;
                        stack_inh[sp] = child_inherited;
                        stack_node[sp + 1] = right;
                        stack_inh[sp + 1] = child_inherited;
                    }
                    sp += 2;
                }
            }
        }

        // Create a new parent joining `best_sibling` and `leaf_idx`.
        let old_parent = self.nodes[best_sibling as usize].parent;
        let sib = self.nodes[best_sibling as usize];
        let leaf = self.nodes[leaf_idx as usize];
        let new_parent = self.alloc_node(BvhNode {
            aabb: sib.aabb.union(leaf.aabb),
            parent: old_parent,
            left_or_id: best_sibling,
            right_or_next: leaf_idx,
            max_z: sib.max_z.max(leaf.max_z),
            height: sib.height + 1,
        });

        self.nodes[best_sibling as usize].parent = new_parent;
        self.nodes[leaf_idx as usize].parent = new_parent;

        if old_parent != INVALID_NODE {
            if self.nodes[old_parent as usize].left_or_id == best_sibling {
                self.nodes[old_parent as usize].left_or_id = new_parent;
            } else {
                self.nodes[old_parent as usize].right_or_next = new_parent;
            }
        } else {
            self.root = new_parent;
        }

        self.refit_and_balance_ancestors(old_parent);
    }

    fn remove_leaf_node(&mut self, leaf_idx: u32) {
        if leaf_idx == self.root {
            self.root = INVALID_NODE;
            return;
        }

        let parent = self.nodes[leaf_idx as usize].parent;
        let grand_parent = self.nodes[parent as usize].parent;
        let sibling = if self.nodes[parent as usize].left_or_id == leaf_idx {
            self.nodes[parent as usize].right_or_next
        } else {
            self.nodes[parent as usize].left_or_id
        };

        if grand_parent != INVALID_NODE {
            if self.nodes[grand_parent as usize].left_or_id == parent {
                self.nodes[grand_parent as usize].left_or_id = sibling;
            } else {
                self.nodes[grand_parent as usize].right_or_next = sibling;
            }
            self.nodes[sibling as usize].parent = grand_parent;
            self.free_node(parent);
            self.refit_and_balance_ancestors(grand_parent);
        } else {
            self.root = sibling;
            self.nodes[sibling as usize].parent = INVALID_NODE;
            self.free_node(parent);
        }
    }

    fn refit_ancestors(&mut self, mut idx: u32) {
        while idx != INVALID_NODE {
            let left_idx = self.nodes[idx as usize].left_or_id;
            let right_idx = self.nodes[idx as usize].right_or_next;
            let left = self.nodes[left_idx as usize];
            let right = self.nodes[right_idx as usize];
            let node = &mut self.nodes[idx as usize];
            node.aabb = left.aabb.union(right.aabb);
            node.max_z = left.max_z.max(right.max_z);
            node.height = 1 + left.height.max(right.height);
            idx = node.parent;
        }
    }

    fn refit_and_balance_ancestors(&mut self, mut idx: u32) {
        while idx != INVALID_NODE {
            idx = self.balance_node(idx);
            let left_idx = self.nodes[idx as usize].left_or_id;
            let right_idx = self.nodes[idx as usize].right_or_next;
            let left = self.nodes[left_idx as usize];
            let right = self.nodes[right_idx as usize];
            let node = &mut self.nodes[idx as usize];
            node.aabb = left.aabb.union(right.aabb);
            node.max_z = left.max_z.max(right.max_z);
            node.height = 1 + left.height.max(right.height);
            idx = node.parent;
        }
    }

    /// Erin Catto / Box2D style AVL rotation keeping tree depth <= ~1.44 * log2(N).
    fn balance_node(&mut self, a: u32) -> u32 {
        let node_a = self.nodes[a as usize];
        if node_a.height < 2 {
            return a;
        }
        let b = node_a.left_or_id;
        let c = node_a.right_or_next;
        let balance = self.nodes[c as usize].height - self.nodes[b as usize].height;

        if balance > 1 {
            // Rotate C up
            let f = self.nodes[c as usize].left_or_id;
            let g = self.nodes[c as usize].right_or_next;
            self.nodes[c as usize].left_or_id = a;
            self.nodes[c as usize].parent = node_a.parent;
            self.nodes[a as usize].parent = c;

            if self.nodes[c as usize].parent != INVALID_NODE {
                let p = self.nodes[c as usize].parent;
                if self.nodes[p as usize].left_or_id == a {
                    self.nodes[p as usize].left_or_id = c;
                } else {
                    self.nodes[p as usize].right_or_next = c;
                }
            } else {
                self.root = c;
            }

            if self.nodes[f as usize].height > self.nodes[g as usize].height {
                self.nodes[c as usize].right_or_next = f;
                self.nodes[a as usize].right_or_next = g;
                self.nodes[g as usize].parent = a;
                self.sync_internal(a);
                self.sync_internal(c);
            } else {
                self.nodes[c as usize].right_or_next = g;
                self.nodes[a as usize].right_or_next = f;
                self.nodes[f as usize].parent = a;
                self.sync_internal(a);
                self.sync_internal(c);
            }
            return c;
        }

        if balance < -1 {
            // Rotate B up
            let d = self.nodes[b as usize].left_or_id;
            let e = self.nodes[b as usize].right_or_next;
            self.nodes[b as usize].left_or_id = a;
            self.nodes[b as usize].parent = node_a.parent;
            self.nodes[a as usize].parent = b;

            if self.nodes[b as usize].parent != INVALID_NODE {
                let p = self.nodes[b as usize].parent;
                if self.nodes[p as usize].left_or_id == a {
                    self.nodes[p as usize].left_or_id = b;
                } else {
                    self.nodes[p as usize].right_or_next = b;
                }
            } else {
                self.root = b;
            }

            if self.nodes[d as usize].height > self.nodes[e as usize].height {
                self.nodes[b as usize].right_or_next = d;
                self.nodes[a as usize].left_or_id = e;
                self.nodes[e as usize].parent = a;
                self.sync_internal(a);
                self.sync_internal(b);
            } else {
                self.nodes[b as usize].right_or_next = e;
                self.nodes[a as usize].left_or_id = d;
                self.nodes[d as usize].parent = a;
                self.sync_internal(a);
                self.sync_internal(b);
            }
            return b;
        }

        a
    }

    #[inline]
    fn sync_internal(&mut self, idx: u32) {
        let l = self.nodes[self.nodes[idx as usize].left_or_id as usize];
        let r = self.nodes[self.nodes[idx as usize].right_or_next as usize];
        let n = &mut self.nodes[idx as usize];
        n.aabb = l.aabb.union(r.aabb);
        n.max_z = l.max_z.max(r.max_z);
        n.height = 1 + l.height.max(r.height);
    }

    /// Root bounding box, or [`Aabb2::EMPTY`] if empty.
    #[inline]
    pub fn root_aabb(&self) -> Aabb2 {
        if self.root == INVALID_NODE {
            Aabb2::EMPTY
        } else {
            self.nodes[self.root as usize].aabb
        }
    }

    /// Current tree height (`0` for single leaf or empty).
    #[inline]
    pub fn height(&self) -> i32 {
        if self.root == INVALID_NODE {
            0
        } else {
            self.nodes[self.root as usize].height
        }
    }

    /// Zero-allocation visitor point query using a fixed `[u32; 64]` traversal stack.
    ///
    /// Visitor returns `true` to continue traversal or `false` to stop early.
    #[inline]
    pub fn query_point_with<F>(&self, p: [f32; 2], mut visitor: F)
    where
        F: FnMut(u32) -> bool,
    {
        if self.root == INVALID_NODE {
            return;
        }

        let mut stack = [0u32; BVH_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = self.root;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !node.aabb.contains_point(p) {
                continue;
            }
            if node.is_leaf() {
                if !visitor(node.left_or_id) {
                    return;
                }
            } else {
                if sp < BVH_STACK_CAP {
                    stack[sp] = node.right_or_next;
                    sp += 1;
                }
                if sp < BVH_STACK_CAP {
                    stack[sp] = node.left_or_id;
                    sp += 1;
                }
            }
        }
    }

    /// Zero-allocation point query appending all hit `id`s into a pre-allocated `Vec<u32>`.
    ///
    /// Clears `out` before populating (retaining its heap capacity).
    pub fn query_point_into(&self, p: [f32; 2], out: &mut Vec<u32>) {
        out.clear();
        self.query_point_with(p, |id| {
            out.push(id);
            true
        });
    }

    /// Zero-allocation point query writing hits into a caller-provided slice,
    /// returning the number of hits written (capped at `out.len()`).
    pub fn query_point_slice(&self, p: [f32; 2], out: &mut [u32]) -> usize {
        let mut count = 0usize;
        if out.is_empty() {
            return 0;
        }
        self.query_point_with(p, |id| {
            out[count] = id;
            count += 1;
            count < out.len()
        });
        count
    }

    /// Front-to-back zero-allocation best point query using a fixed `[u32; 64]` stack.
    ///
    /// Traverses highest-`z_index` subtrees first, pruning any branch whose `max_z`
    /// cannot beat the current winning hit `(best_z, best_id)`.
    /// `narrow_hit(id)` evaluates exact narrow-phase containment for candidate `id`.
    #[inline]
    pub fn query_point_best<F>(&self, p: [f32; 2], mut narrow_hit: F) -> Option<u32>
    where
        F: FnMut(u32) -> bool,
    {
        if self.root == INVALID_NODE {
            return None;
        }

        let mut stack = [0u32; BVH_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = self.root;

        let mut best: Option<(i32, u32)> = None;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];

            if let Some((best_z, _)) = best
                && node.max_z < best_z
            {
                continue;
            }
            if !node.aabb.contains_point(p) {
                continue;
            }

            if node.is_leaf() {
                let candidate = (node.max_z, node.left_or_id);
                let beats_best = match best {
                    None => true,
                    Some(cur) => candidate > cur,
                };
                if beats_best && narrow_hit(node.left_or_id) {
                    best = Some(candidate);
                }
            } else {
                let left_idx = node.left_or_id;
                let right_idx = node.right_or_next;
                let left_z = self.nodes[left_idx as usize].max_z;
                let right_z = self.nodes[right_idx as usize].max_z;

                // Push lower max_z first so higher max_z is popped first (LIFO).
                if left_z >= right_z {
                    if sp < BVH_STACK_CAP {
                        stack[sp] = right_idx;
                        sp += 1;
                    }
                    if sp < BVH_STACK_CAP {
                        stack[sp] = left_idx;
                        sp += 1;
                    }
                } else {
                    if sp < BVH_STACK_CAP {
                        stack[sp] = left_idx;
                        sp += 1;
                    }
                    if sp < BVH_STACK_CAP {
                        stack[sp] = right_idx;
                        sp += 1;
                    }
                }
            }
        }

        best.map(|(_, id)| id)
    }

    /// Returns the front-most (highest `z_index`, tie-broken by highest `id`) AABB hit at `p`.
    #[inline]
    pub fn query_point_top(&self, p: [f32; 2]) -> Option<u32> {
        self.query_point_best(p, |_| true)
    }

    /// Zero-allocation visitor rectangle intersection query using a fixed `[u32; 64]` stack.
    #[inline]
    pub fn query_rect_with<F>(&self, rect: Aabb2, mut visitor: F)
    where
        F: FnMut(u32) -> bool,
    {
        if self.root == INVALID_NODE || rect.is_empty() {
            return;
        }

        let mut stack = [0u32; BVH_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = self.root;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !node.aabb.intersects(rect) {
                continue;
            }
            if node.is_leaf() {
                if !visitor(node.left_or_id) {
                    return;
                }
            } else {
                if sp < BVH_STACK_CAP {
                    stack[sp] = node.right_or_next;
                    sp += 1;
                }
                if sp < BVH_STACK_CAP {
                    stack[sp] = node.left_or_id;
                    sp += 1;
                }
            }
        }
    }

    /// Zero-allocation rectangle intersection query appending hit `id`s into `out`.
    pub fn query_rect_into(&self, rect: Aabb2, out: &mut Vec<u32>) {
        out.clear();
        self.query_rect_with(rect, |id| {
            out.push(id);
            true
        });
    }

    /// Zero-allocation rectangle intersection query writing hits into a caller slice.
    pub fn query_rect_slice(&self, rect: Aabb2, out: &mut [u32]) -> usize {
        let mut count = 0usize;
        if out.is_empty() {
            return 0;
        }
        self.query_rect_with(rect, |id| {
            out[count] = id;
            count += 1;
            count < out.len()
        });
        count
    }
}
