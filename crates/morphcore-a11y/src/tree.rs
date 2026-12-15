//! Live AccessKit semantic tree bridge synchronized from `SceneSoA` and `FocusManager`.

use std::collections::HashSet;
use std::fmt::Write as _;

use accesskit::{Action, Node, NodeId as AccessKitNodeId, Rect, Role, TreeId, TreeInfo, TreeUpdate};
use morphcore_core::{NodeId, SceneSoA};
use morphcore_events::focus::{FocusDirection, FocusManager, FocusNode, FocusRect};
use morphcore_events::ring::{KeyCode, Modifiers};

/// Reserved AccessKit root node ID representing the application window.
///
/// Live `morphcore_core::NodeId`s always carry a non-zero 32-bit generation
/// (`to_raw() >= (1 << 32)`), so `AccessKitNodeId(0)` never collides with a scene node.
pub const ROOT_A11Y_NODE_ID: AccessKitNodeId = AccessKitNodeId(0);

/// Converts a MorphCore generational [`NodeId`] into an [`accesskit::NodeId`].
#[inline]
pub const fn node_id_to_accesskit(id: NodeId) -> AccessKitNodeId {
    AccessKitNodeId(id.to_raw())
}

/// Converts an [`accesskit::NodeId`] back to a MorphCore [`NodeId`], returning `None`
/// for [`ROOT_A11Y_NODE_ID`] or syntactically invalid IDs.
#[inline]
pub const fn accesskit_to_node_id(id: AccessKitNodeId) -> Option<NodeId> {
    if id.0 == ROOT_A11Y_NODE_ID.0 {
        return None;
    }
    let node_id = NodeId::from_raw(id.0);
    if node_id.is_valid() {
        Some(node_id)
    } else {
        None
    }
}

/// Maps a semantic ARIA/role name string (case-insensitive) to an [`accesskit::Role`].
pub fn role_from_str(role: &str) -> Role {
    match role.trim().to_ascii_lowercase().as_str() {
        "button" => Role::Button,
        "default_button" | "defaultbutton" => Role::DefaultButton,
        "dialog" => Role::Dialog,
        "alert_dialog" | "alertdialog" => Role::AlertDialog,
        "alert" => Role::Alert,
        "checkbox" | "check_box" => Role::CheckBox,
        "radio" | "radiobutton" | "radio_button" => Role::RadioButton,
        "switch" => Role::Switch,
        "slider" => Role::Slider,
        "text_input" | "textinput" | "textbox" => Role::TextInput,
        "multiline_text_input" | "textarea" => Role::MultilineTextInput,
        "search_input" | "searchbox" => Role::SearchInput,
        "label" | "text" => Role::Label,
        "heading" => Role::Heading,
        "image" | "img" => Role::Image,
        "link" => Role::Link,
        "video" => Role::Video,
        "audio" => Role::Audio,
        "window" => Role::Window,
        "pane" | "panel" => Role::Pane,
        "group" => Role::Group,
        "region" => Role::Region,
        "navigation" | "nav" => Role::Navigation,
        "main" => Role::Main,
        "list" => Role::List,
        "list_item" | "listitem" => Role::ListItem,
        "tab" => Role::Tab,
        "tab_list" | "tablist" => Role::TabList,
        "tab_panel" | "tabpanel" => Role::TabPanel,
        "toolbar" => Role::Toolbar,
        "tooltip" => Role::Tooltip,
        "progress" | "progress_indicator" | "progressbar" => Role::ProgressIndicator,
        "menu" => Role::Menu,
        "menu_item" | "menuitem" => Role::MenuItem,
        "generic" | "generic_container" | "container" | "none" | "" => Role::GenericContainer,
        _ => Role::GenericContainer,
    }
}

/// Accessibility metadata descriptor attached to a scene node.
#[derive(Debug, Clone, PartialEq)]
pub struct A11yNodeDescriptor {
    /// Target scene node identifier.
    pub id: NodeId,
    /// Parent node identifier (`NodeId::INVALID` for top-level window children).
    pub parent: NodeId,
    /// Semantic AccessKit role.
    pub role: Role,
    /// Accessible name (`aria-label`). When non-empty in `SceneSoA`, the scene label takes precedence.
    pub label: Option<String>,
    /// Optional value string (e.g. text input or slider value text).
    pub value: Option<String>,
    /// Optional supplemental description (`aria-description`).
    pub description: Option<String>,
    /// Logical bounds `[x, y, width, height]`. Overridden by `SceneSoA::transform` during sync.
    pub bounds: Option<[f32; 4]>,
    /// Whether the node accepts click/activation (`Action::Click`).
    pub interactive: bool,
    /// Whether the node can receive keyboard focus (`Action::Focus` + `FocusManager`).
    pub focusable: bool,
    /// Whether the node is disabled (`aria-disabled`).
    pub disabled: bool,
    /// Whether the node is excluded from assistive technology (`aria-hidden`).
    pub hidden: bool,
    /// Whether this node represents a modal container (`aria-modal`).
    pub modal: bool,
    /// Sequential tab order (`>= 0` participates in Tab/Shift+Tab).
    pub tab_index: i32,
}

impl A11yNodeDescriptor {
    /// Creates a new accessibility descriptor for `id` with `role`.
    pub fn new(id: NodeId, role: Role) -> Self {
        Self {
            id,
            parent: NodeId::INVALID,
            role,
            label: None,
            value: None,
            description: None,
            bounds: None,
            interactive: matches!(
                role,
                Role::Button
                    | Role::DefaultButton
                    | Role::CheckBox
                    | Role::RadioButton
                    | Role::Switch
                    | Role::Link
                    | Role::Tab
                    | Role::MenuItem
            ),
            focusable: matches!(
                role,
                Role::Button
                    | Role::DefaultButton
                    | Role::CheckBox
                    | Role::RadioButton
                    | Role::Switch
                    | Role::Slider
                    | Role::TextInput
                    | Role::MultilineTextInput
                    | Role::SearchInput
                    | Role::Link
                    | Role::Tab
                    | Role::MenuItem
            ),
            disabled: false,
            hidden: false,
            modal: matches!(role, Role::Dialog | Role::AlertDialog),
            tab_index: 0,
        }
    }

    #[inline]
    pub fn with_parent(mut self, parent: NodeId) -> Self {
        self.parent = parent;
        self
    }

    #[inline]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    #[inline]
    pub fn with_value(mut self, value: impl Into<String>) -> Self {
        self.value = Some(value.into());
        self
    }

    #[inline]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    #[inline]
    pub fn with_bounds(mut self, x: f32, y: f32, width: f32, height: f32) -> Self {
        self.bounds = Some([x, y, width.max(0.0), height.max(0.0)]);
        self
    }

    #[inline]
    pub fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    #[inline]
    pub fn with_focusable(mut self, focusable: bool) -> Self {
        self.focusable = focusable;
        self
    }

    #[inline]
    pub fn with_disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    #[inline]
    pub fn with_hidden(mut self, hidden: bool) -> Self {
        self.hidden = hidden;
        self
    }

    #[inline]
    pub fn with_modal(mut self, modal: bool) -> Self {
        self.modal = modal;
        self
    }

    #[inline]
    pub fn with_tab_index(mut self, tab_index: i32) -> Self {
        self.tab_index = tab_index;
        self
    }
}

/// Inspectable snapshot of an accessibility node for automated verification and FFI/Python queries.
#[derive(Debug, Clone, PartialEq)]
pub struct A11ySnapshotNode {
    pub id: NodeId,
    pub accesskit_id: AccessKitNodeId,
    pub parent: Option<NodeId>,
    pub role: Role,
    pub label: String,
    pub value: Option<String>,
    /// `[x, y, width, height]` in logical coordinates.
    pub bounds: [f32; 4],
    pub interactive: bool,
    pub focusable: bool,
    pub focused: bool,
    pub disabled: bool,
    pub hidden: bool,
    pub modal: bool,
    pub tab_index: i32,
}

/// Synchronizes MorphCore's [`SceneSoA`] and [`FocusManager`] with AccessKit [`TreeUpdate`]s.
#[derive(Debug, Clone)]
pub struct A11yBridge {
    root_title: String,
    viewport: [f32; 2],
    descriptors: Vec<A11yNodeDescriptor>,
    snapshot_cache: Vec<A11ySnapshotNode>,
    focused: Option<NodeId>,
    active_trap: Option<NodeId>,
}

impl Default for A11yBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl A11yBridge {
    /// Creates an empty [`A11yBridge`] with a default `1280x720` viewport.
    pub fn new() -> Self {
        Self {
            root_title: String::from("MorphCore Application"),
            viewport: [1280.0, 720.0],
            descriptors: Vec::new(),
            snapshot_cache: Vec::new(),
            focused: None,
            active_trap: None,
        }
    }

    /// Sets the accessible window root title.
    pub fn set_root_title(&mut self, title: impl Into<String>) {
        self.root_title = title.into();
    }

    /// Returns the accessible window root title.
    #[inline]
    pub fn root_title(&self) -> &str {
        &self.root_title
    }

    /// Updates the logical viewport dimensions used for the root AccessKit window bounds.
    pub fn set_viewport(&mut self, width: f32, height: f32) {
        self.viewport = [width.max(1.0), height.max(1.0)];
    }

    /// Returns the logical viewport `[width, height]`.
    #[inline]
    pub const fn viewport(&self) -> [f32; 2] {
        self.viewport
    }

    /// Clears all registered semantic node descriptors and focus state.
    pub fn clear(&mut self) {
        self.descriptors.clear();
        self.snapshot_cache.clear();
        self.focused = None;
        self.active_trap = None;
    }

    /// Inserts or updates an [`A11yNodeDescriptor`].
    pub fn upsert_node(&mut self, descriptor: A11yNodeDescriptor) {
        if !descriptor.id.is_valid() {
            return;
        }
        if let Some(existing) = self
            .descriptors
            .iter_mut()
            .find(|d| d.id == descriptor.id)
        {
            *existing = descriptor;
        } else {
            self.descriptors.push(descriptor);
        }
        self.rebuild_snapshot_cache();
    }

    /// Removes a semantic node descriptor by [`NodeId`].
    pub fn remove_node(&mut self, id: NodeId) -> bool {
        let before = self.descriptors.len();
        self.descriptors.retain(|d| d.id != id);
        if self.focused == Some(id) {
            self.focused = None;
        }
        if self.active_trap == Some(id) {
            self.active_trap = None;
        }
        let removed = self.descriptors.len() != before;
        if removed {
            self.rebuild_snapshot_cache();
        }
        removed
    }

    /// Returns the descriptor for `id`, if registered.
    pub fn descriptor(&self, id: NodeId) -> Option<&A11yNodeDescriptor> {
        self.descriptors.iter().find(|d| d.id == id)
    }

    /// Synchronizes registered node metadata (hierarchy, bounds, `aria_label`) from
    /// [`SceneSoA`] and updates [`FocusManager`] focusable nodes and container hierarchy.
    pub fn sync(&mut self, scene: &SceneSoA, focus: &mut FocusManager) {
        // Prune nodes that have been destroyed from the generational SceneSoA.
        self.descriptors.retain(|d| scene.contains(d.id));

        for desc in &mut self.descriptors {
            let scene_parent = scene.parent_of(desc.id);
            if scene_parent.is_valid() {
                desc.parent = scene_parent;
            }
            if let Some([cx, cy, hw, hh]) = scene.transform(desc.id) {
                let w = (hw * 2.0).max(0.0);
                let h = (hh * 2.0).max(0.0);
                desc.bounds = Some([cx - hw, cy - hh, w, h]);
            }
            if let Some(scene_label) = scene.aria_label(desc.id)
                && !scene_label.is_empty()
            {
                desc.label = Some(scene_label.to_owned());
            }
        }

        // Register intermediate scene containers that may not have explicit A11yNodeDescriptors
        // so modal focus trap ancestry resolves across arbitrary SceneSoA subtrees.
        for desc in &self.descriptors {
            let mut cur = desc.parent;
            let mut depth = 0usize;
            while cur.is_valid() && depth < 256 {
                let p = scene.parent_of(cur);
                if p.is_valid() {
                    focus.register_container(cur, p);
                    cur = p;
                } else if let Some(parent_desc) = self.descriptors.iter().find(|d| d.id == cur) {
                    if parent_desc.parent.is_valid() {
                        focus.register_container(cur, parent_desc.parent);
                        cur = parent_desc.parent;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
                depth += 1;
            }
        }

        let focus_nodes: Vec<FocusNode> = self
            .descriptors
            .iter()
            .map(|d| {
                let [x, y, w, h] = d.bounds.unwrap_or([0.0, 0.0, 0.0, 0.0]);
                FocusNode::new(d.id, FocusRect::new(x, y, w, h))
                    .with_parent(d.parent)
                    .with_tab_index(d.tab_index)
                    .with_focusable(d.focusable && !d.disabled && !d.hidden)
            })
            .collect();
        focus.set_nodes(focus_nodes);

        self.focused = focus.current_focus();
        self.active_trap = focus.active_focus_trap();
        self.rebuild_snapshot_cache();
    }

    /// Applies a keyboard navigation event (`Tab`, `Shift+Tab`, `ArrowUp`, `ArrowDown`,
    /// `ArrowLeft`, `ArrowRight`) through [`FocusManager`] and updates bridge focus state.
    pub fn apply_keyboard_nav(
        &mut self,
        focus: &mut FocusManager,
        key: KeyCode,
        modifiers: Modifiers,
    ) -> Option<NodeId> {
        let next = focus.handle_key(key, modifiers);
        self.sync_focus_state(focus);
        next
    }

    /// Applies a semantic [`FocusDirection`] traversal through [`FocusManager`] and
    /// updates bridge focus state.
    pub fn apply_focus_direction(
        &mut self,
        focus: &mut FocusManager,
        direction: FocusDirection,
    ) -> Option<NodeId> {
        let next = focus.navigate(direction);
        self.sync_focus_state(focus);
        next
    }

    /// Requests programmatic focus on `target` (or clears focus when `None`) via [`FocusManager`].
    pub fn set_focus(&mut self, focus: &mut FocusManager, target: Option<NodeId>) -> bool {
        let changed = focus.set_focus(target);
        self.sync_focus_state(focus);
        changed
    }

    /// Activates a modal focus trap rooted at `scope_root` in [`FocusManager`].
    pub fn push_focus_trap(&mut self, focus: &mut FocusManager, scope_root: NodeId) {
        focus.push_focus_trap(scope_root);
        self.sync_focus_state(focus);
    }

    /// Pops the top modal focus trap in [`FocusManager`], restoring previous focus if eligible.
    pub fn pop_focus_trap(&mut self, focus: &mut FocusManager) -> Option<NodeId> {
        let popped = focus.pop_focus_trap();
        self.sync_focus_state(focus);
        popped
    }

    /// Updates cached focus and modal trap state directly from [`FocusManager`].
    pub fn sync_focus_state(&mut self, focus: &FocusManager) {
        self.focused = focus.current_focus();
        self.active_trap = focus.active_focus_trap();
        for snap in &mut self.snapshot_cache {
            snap.focused = self.focused == Some(snap.id);
        }
    }

    /// Returns the currently focused MorphCore [`NodeId`], if any.
    #[inline]
    pub const fn focused_node_id(&self) -> Option<NodeId> {
        self.focused
    }

    /// Returns the currently focused [`accesskit::NodeId`], falling back to [`ROOT_A11Y_NODE_ID`].
    #[inline]
    pub const fn focused_accesskit_id(&self) -> AccessKitNodeId {
        match self.focused {
            Some(id) => node_id_to_accesskit(id),
            None => ROOT_A11Y_NODE_ID,
        }
    }

    /// Returns the active modal focus trap root, if any.
    #[inline]
    pub const fn active_focus_trap(&self) -> Option<NodeId> {
        self.active_trap
    }

    /// Builds a complete [`accesskit::TreeUpdate`] synchronized against live [`SceneSoA`]
    /// transforms/labels/hierarchy and [`FocusManager`] focus.
    pub fn build_tree_update(&self, scene: &SceneSoA, focus: &FocusManager) -> TreeUpdate {
        let resolved = self.resolve_nodes_with_scene(Some(scene), focus.current_focus());
        self.build_tree_update_from_resolved(&resolved, focus.current_focus())
    }

    /// Builds a complete [`accesskit::TreeUpdate`] from the bridge's current synchronized snapshot.
    pub fn build_cached_tree_update(&self) -> TreeUpdate {
        let resolved = self.resolve_nodes_with_scene(None, self.focused);
        self.build_tree_update_from_resolved(&resolved, self.focused)
    }

    /// Returns an inspectable vector of all accessibility nodes in deterministic tree order.
    pub fn snapshot_nodes(&self) -> Vec<A11ySnapshotNode> {
        self.snapshot_cache.clone()
    }

    /// Serializes the current accessibility tree snapshot into formatted JSON.
    pub fn snapshot_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.snapshot_cache.len() * 192);
        out.push('{');
        out.push_str("\"root_title\":\"");
        push_json_escaped(&mut out, &self.root_title);
        out.push_str("\",\"viewport\":[");
        let _ = write!(out, "{:.3},{:.3}", self.viewport[0], self.viewport[1]);
        out.push_str("],\"focused_node_id\":");
        match self.focused {
            Some(id) => {
                let _ = write!(out, "{}", id.to_raw());
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"active_focus_trap\":");
        match self.active_trap {
            Some(id) => {
                let _ = write!(out, "{}", id.to_raw());
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"nodes\":[");
        for (idx, node) in self.snapshot_cache.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            let _ = write!(out, "{}", node.id.to_raw());
            out.push_str(",\"parent\":");
            match node.parent {
                Some(p) => {
                    let _ = write!(out, "{}", p.to_raw());
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"role\":\"");
            let _ = write!(out, "{:?}", node.role);
            out.push_str("\",\"label\":\"");
            push_json_escaped(&mut out, &node.label);
            out.push_str("\",\"value\":");
            match &node.value {
                Some(v) => {
                    out.push('"');
                    push_json_escaped(&mut out, v);
                    out.push('"');
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"bounds\":[");
            let _ = write!(
                out,
                "{:.3},{:.3},{:.3},{:.3}",
                node.bounds[0], node.bounds[1], node.bounds[2], node.bounds[3]
            );
            let _ = write!(
                out,
                "],\"interactive\":{},\"focusable\":{},\"focused\":{},\"disabled\":{},\"hidden\":{},\"modal\":{},\"tab_index\":{}}}",
                node.interactive,
                node.focusable,
                node.focused,
                node.disabled,
                node.hidden,
                node.modal,
                node.tab_index
            );
        }
        out.push_str("]}");
        out
    }

    /// Finds the first node whose accessible label matches `label` exactly.
    pub fn find_by_label(&self, label: &str) -> Option<A11ySnapshotNode> {
        self.snapshot_cache
            .iter()
            .find(|n| n.label == label)
            .cloned()
    }

    /// Finds all nodes whose accessible label matches `label`.
    pub fn find_all_by_label(&self, label: &str) -> Vec<A11ySnapshotNode> {
        self.snapshot_cache
            .iter()
            .filter(|n| n.label == label)
            .cloned()
            .collect()
    }

    fn rebuild_snapshot_cache(&mut self) {
        self.snapshot_cache = self.resolve_nodes_with_scene(None, self.focused);
    }

    fn resolve_nodes_with_scene(
        &self,
        scene: Option<&SceneSoA>,
        focused_id: Option<NodeId>,
    ) -> Vec<A11ySnapshotNode> {
        let mut live_ids: HashSet<NodeId> = HashSet::with_capacity(self.descriptors.len());
        for desc in &self.descriptors {
            let is_live = scene.is_none_or(|s| s.contains(desc.id));
            if is_live {
                live_ids.insert(desc.id);
            }
        }

        let mut resolved = Vec::with_capacity(live_ids.len());
        for desc in &self.descriptors {
            if !live_ids.contains(&desc.id) {
                continue;
            }

            let raw_parent = scene
                .map(|s| s.parent_of(desc.id))
                .filter(|p| p.is_valid())
                .unwrap_or(desc.parent);
            let parent = if raw_parent.is_valid() && live_ids.contains(&raw_parent) && raw_parent != desc.id {
                Some(raw_parent)
            } else {
                None
            };

            let bounds = scene
                .and_then(|s| s.transform(desc.id))
                .map(|[cx, cy, hw, hh]| [cx - hw, cy - hh, (hw * 2.0).max(0.0), (hh * 2.0).max(0.0)])
                .or(desc.bounds)
                .unwrap_or([0.0, 0.0, 0.0, 0.0]);

            let label = scene
                .and_then(|s| s.aria_label(desc.id))
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .or_else(|| desc.label.clone())
                .unwrap_or_default();

            resolved.push(A11ySnapshotNode {
                id: desc.id,
                accesskit_id: node_id_to_accesskit(desc.id),
                parent,
                role: desc.role,
                label,
                value: desc.value.clone(),
                bounds,
                interactive: desc.interactive,
                focusable: desc.focusable,
                focused: focused_id == Some(desc.id),
                disabled: desc.disabled,
                hidden: desc.hidden,
                modal: desc.modal,
                tab_index: desc.tab_index,
            });
        }

        resolved
    }

    fn build_tree_update_from_resolved(
        &self,
        resolved: &[A11ySnapshotNode],
        focused_id: Option<NodeId>,
    ) -> TreeUpdate {
        let mut nodes = Vec::with_capacity(resolved.len() + 1);
        let mut root_children = Vec::new();

        for item in resolved {
            if item.parent.is_none() {
                root_children.push(item.accesskit_id);
            }
        }

        let mut root_node = Node::new(Role::Window);
        if !self.root_title.is_empty() {
            root_node.set_label(self.root_title.as_str());
        }
        root_node.set_bounds(Rect::new(
            0.0,
            0.0,
            self.viewport[0] as f64,
            self.viewport[1] as f64,
        ));
        root_node.set_children(root_children);
        nodes.push((ROOT_A11Y_NODE_ID, root_node));

        for (idx, item) in resolved.iter().enumerate() {
            let desc = self.descriptors.iter().find(|d| d.id == item.id);
            let mut ak_node = Node::new(item.role);
            if !item.label.is_empty() {
                ak_node.set_label(item.label.as_str());
            }
            if let Some(val) = &item.value {
                ak_node.set_value(val.as_str());
            }
            if let Some(description) = desc.and_then(|d| d.description.as_deref())
                && !description.is_empty()
            {
                ak_node.set_description(description);
            }
            ak_node.set_bounds(Rect::new(
                item.bounds[0] as f64,
                item.bounds[1] as f64,
                (item.bounds[0] + item.bounds[2]) as f64,
                (item.bounds[1] + item.bounds[3]) as f64,
            ));

            if item.interactive && !item.disabled {
                ak_node.add_action(Action::Click);
            }
            if item.focusable && !item.disabled && !item.hidden {
                ak_node.add_action(Action::Focus);
            }
            if item.disabled {
                ak_node.set_disabled();
            }
            if item.hidden {
                ak_node.set_hidden();
            }
            if item.modal {
                ak_node.set_modal();
            }

            let children: Vec<AccessKitNodeId> = resolved
                .iter()
                .enumerate()
                .filter(|&(c_idx, c)| c_idx != idx && c.parent == Some(item.id))
                .map(|(_, c)| c.accesskit_id)
                .collect();
            if !children.is_empty() {
                ak_node.set_children(children);
            }

            nodes.push((item.accesskit_id, ak_node));
        }

        let focus_ak = focused_id
            .filter(|id| resolved.iter().any(|r| r.id == *id))
            .map(node_id_to_accesskit)
            .unwrap_or(ROOT_A11Y_NODE_ID);

        let mut tree_info = TreeInfo::new(ROOT_A11Y_NODE_ID);
        tree_info.toolkit_name = Some(String::from("MorphCore"));
        tree_info.toolkit_version = Some(String::from(env!("CARGO_PKG_VERSION")));

        TreeUpdate {
            nodes,
            tree: Some(tree_info),
            tree_id: TreeId::ROOT,
            focus: focus_ak,
        }
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_accesskit_tree_update_from_scene_and_focus() {
        let mut scene = SceneSoA::with_capacity(8);
        let play_btn = scene.create_node(NodeId::INVALID);
        scene.set_transform(play_btn, 640.0, 360.0, 48.0, 48.0, 0.0);
        scene.set_aria_label(play_btn, "Play Video");

        let mute_btn = scene.create_node(NodeId::INVALID);
        scene.set_transform(mute_btn, 760.0, 360.0, 32.0, 20.0, 0.0);
        scene.set_aria_label(mute_btn, "Mute");

        let mut focus = FocusManager::new();
        let mut bridge = A11yBridge::new();
        bridge.set_viewport(1280.0, 720.0);
        bridge.upsert_node(
            A11yNodeDescriptor::new(play_btn, Role::Button)
                .with_interactive(true)
                .with_focusable(true),
        );
        bridge.upsert_node(
            A11yNodeDescriptor::new(mute_btn, Role::Button)
                .with_interactive(true)
                .with_focusable(true),
        );
        bridge.sync(&scene, &mut focus);
        assert!(bridge.set_focus(&mut focus, Some(play_btn)));

        let update = bridge.build_tree_update(&scene, &focus);
        assert_eq!(update.tree_id, TreeId::ROOT);
        assert_eq!(update.focus, node_id_to_accesskit(play_btn));
        assert_eq!(bridge.focused_node_id(), Some(play_btn));

        let tree_info = update.tree.as_ref().expect("tree info included");
        assert_eq!(tree_info.root, ROOT_A11Y_NODE_ID);
        assert_eq!(tree_info.toolkit_name.as_deref(), Some("MorphCore"));

        let (_, play_node) = update
            .nodes
            .iter()
            .find(|(id, _)| *id == node_id_to_accesskit(play_btn))
            .expect("Play Video node present");
        assert_eq!(play_node.role(), Role::Button);
        assert_eq!(play_node.label(), Some("Play Video"));
        assert!(play_node.supports_action(Action::Click));
        assert!(play_node.supports_action(Action::Focus));
        assert_eq!(
            play_node.bounds(),
            Some(Rect::new(592.0, 312.0, 688.0, 408.0))
        );

        let snap = bridge.find_by_label("Play Video").expect("find_by_label");
        assert_eq!(snap.id, play_btn);
        assert!(snap.focused);
        assert_eq!(snap.bounds, [592.0, 312.0, 96.0, 96.0]);

        let json = bridge.snapshot_json();
        assert!(json.contains("\"label\":\"Play Video\""));
        assert!(json.contains("\"role\":\"Button\""));
        assert!(json.contains("\"focused\":true"));
    }

    #[test]
    fn keyboard_navigation_and_modal_focus_trap_sync_with_tree_update() {
        let mut scene = SceneSoA::with_capacity(8);
        let bg_btn = scene.create_node(NodeId::INVALID);
        scene.set_transform(bg_btn, 100.0, 100.0, 40.0, 20.0, 0.0);
        scene.set_aria_label(bg_btn, "Background");

        let modal = scene.create_node(NodeId::INVALID);
        scene.set_transform(modal, 640.0, 360.0, 240.0, 160.0, 0.0);
        scene.set_aria_label(modal, "Settings Dialog");

        let m_left = scene.create_node(modal);
        scene.set_transform(m_left, 560.0, 380.0, 50.0, 20.0, 0.0);
        scene.set_aria_label(m_left, "Cancel");

        let m_right = scene.create_node(modal);
        scene.set_transform(m_right, 720.0, 380.0, 50.0, 20.0, 0.0);
        scene.set_aria_label(m_right, "Confirm");

        let m_below = scene.create_node(modal);
        scene.set_transform(m_below, 560.0, 440.0, 50.0, 20.0, 0.0);
        scene.set_aria_label(m_below, "Help");

        let mut focus = FocusManager::new();
        let mut bridge = A11yBridge::new();
        bridge.upsert_node(A11yNodeDescriptor::new(bg_btn, Role::Button).with_tab_index(0));
        bridge.upsert_node(
            A11yNodeDescriptor::new(modal, Role::Dialog)
                .with_interactive(false)
                .with_focusable(false)
                .with_modal(true),
        );
        bridge.upsert_node(A11yNodeDescriptor::new(m_left, Role::Button).with_tab_index(1));
        bridge.upsert_node(A11yNodeDescriptor::new(m_right, Role::Button).with_tab_index(2));
        bridge.upsert_node(A11yNodeDescriptor::new(m_below, Role::Button).with_tab_index(3));
        bridge.sync(&scene, &mut focus);

        // Tab from initial -> bg_btn -> m_left -> m_right -> m_below -> wraps to bg_btn
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::Tab, Modifiers::NONE),
            Some(bg_btn)
        );
        assert_eq!(bridge.focused_node_id(), Some(bg_btn));
        assert_eq!(
            bridge.build_tree_update(&scene, &focus).focus,
            node_id_to_accesskit(bg_btn)
        );

        // Engage modal focus trap: moves focus inside modal to m_left
        bridge.push_focus_trap(&mut focus, modal);
        assert_eq!(bridge.focused_node_id(), Some(m_left));
        assert_eq!(
            bridge.build_tree_update(&scene, &focus).focus,
            node_id_to_accesskit(m_left)
        );

        // 2D Arrow navigation inside modal: Right -> m_right, Left -> m_left, Down -> m_below, Up -> m_left
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::ArrowRight, Modifiers::NONE),
            Some(m_right)
        );
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::ArrowLeft, Modifiers::NONE),
            Some(m_left)
        );
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::ArrowDown, Modifiers::NONE),
            Some(m_below)
        );
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::ArrowUp, Modifiers::NONE),
            Some(m_left)
        );

        // Tab & Shift+Tab stay strictly contained inside modal
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::Tab, Modifiers::NONE),
            Some(m_right)
        );
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::Tab, Modifiers::NONE),
            Some(m_below)
        );
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::Tab, Modifiers::NONE),
            Some(m_left)
        );
        assert_eq!(
            bridge.apply_keyboard_nav(&mut focus, KeyCode::Tab, Modifiers::SHIFT),
            Some(m_below)
        );

        let update = bridge.build_tree_update(&scene, &focus);
        assert_eq!(update.focus, node_id_to_accesskit(m_below));
        assert_eq!(focus.current_focus(), Some(m_below));

        // Pop trap -> restores bg_btn
        assert_eq!(bridge.pop_focus_trap(&mut focus), Some(modal));
        assert_eq!(bridge.focused_node_id(), Some(bg_btn));
        assert_eq!(
            bridge.build_tree_update(&scene, &focus).focus,
            node_id_to_accesskit(bg_btn)
        );
    }

    #[test]
    fn destroyed_scene_nodes_are_pruned_on_sync() {
        let mut scene = SceneSoA::with_capacity(4);
        let a = scene.create_node(NodeId::INVALID);
        scene.set_aria_label(a, "Alive");
        let b = scene.create_node(NodeId::INVALID);
        scene.set_aria_label(b, "Removed");

        let mut focus = FocusManager::new();
        let mut bridge = A11yBridge::new();
        bridge.upsert_node(A11yNodeDescriptor::new(a, Role::Button));
        bridge.upsert_node(A11yNodeDescriptor::new(b, Role::Button));
        bridge.sync(&scene, &mut focus);
        assert!(bridge.set_focus(&mut focus, Some(b)));

        assert!(scene.destroy_node(b));
        bridge.sync(&scene, &mut focus);

        assert_eq!(bridge.snapshot_nodes().len(), 1);
        assert!(bridge.find_by_label("Removed").is_none());
        assert_eq!(bridge.focused_node_id(), None);
        assert_eq!(
            bridge.build_tree_update(&scene, &focus).focus,
            ROOT_A11Y_NODE_ID
        );
    }
}
