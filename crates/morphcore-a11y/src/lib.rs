//! MorphCore accessibility bridge via AccessKit & Windows UIA.

pub mod tree;
#[cfg(windows)]
pub mod windows_uia;

pub use accesskit::{Action, ActionData, ActionRequest, Rect, Role, TreeId, TreeInfo, TreeUpdate};
pub use tree::{
    A11yBridge, A11yNodeDescriptor, A11ySnapshotNode, ROOT_A11Y_NODE_ID, accesskit_to_node_id,
    node_id_to_accesskit, role_from_str,
};
#[cfg(windows)]
pub use windows_uia::{
    A11yAction, A11yActionQueue, MorphCoreActionHandler, MorphCoreActivationHandler,
    WindowsUiaAdapter, WindowsUiaSubclassAdapter, apply_a11y_actions, hwnd_from_isize,
    to_accesskit_hwnd,
};
