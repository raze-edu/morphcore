//! Windows UI Automation (UIA) adapter built on `accesskit_windows` v0.35.3.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use accesskit::{
    Action, ActionData, ActionHandler, ActionRequest, ActivationHandler, TreeId, TreeUpdate,
};
use accesskit_windows::{Adapter, QueuedEvents, SubclassingAdapter};
use morphcore_core::{NodeId, SceneSoA};
use morphcore_events::focus::FocusManager;

pub use accesskit_windows::{HWND, LPARAM, LRESULT, WPARAM};

use crate::tree::{A11yBridge, accesskit_to_node_id};

/// Decoded accessibility action dispatched from Windows UIA / AccessKit.
#[derive(Debug, Clone, PartialEq)]
pub struct A11yAction {
    /// Target MorphCore node (`None` if targeting the root window node).
    pub target_node: Option<NodeId>,
    /// Requested AccessKit action (`Click`, `Focus`, etc.).
    pub action: Action,
    /// Optional action payload.
    pub data: Option<ActionData>,
    /// Original AccessKit request.
    pub raw_request: ActionRequest,
}

/// Thread-safe queue collecting [`A11yAction`] requests emitted by Windows UIA.
#[derive(Debug, Clone, Default)]
pub struct A11yActionQueue {
    inner: Arc<Mutex<VecDeque<A11yAction>>>,
}

impl A11yActionQueue {
    /// Creates an empty action queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues an incoming [`ActionRequest`].
    pub fn push(&self, request: ActionRequest) {
        let action = A11yAction {
            target_node: if request.target_tree == TreeId::ROOT {
                accesskit_to_node_id(request.target_node)
            } else {
                None
            },
            action: request.action,
            data: request.data.clone(),
            raw_request: request,
        };
        if let Ok(mut guard) = self.inner.lock() {
            guard.push_back(action);
        }
    }

    /// Drains all queued UIA actions in FIFO order.
    pub fn drain(&self) -> Vec<A11yAction> {
        match self.inner.lock() {
            Ok(mut guard) => guard.drain(..).collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Returns the number of pending actions in the queue.
    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.len()).unwrap_or(0)
    }

    /// Returns `true` if there are no pending actions.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// [`ActionHandler`] implementation routing Windows UIA action requests into [`A11yActionQueue`].
#[derive(Debug, Clone)]
pub struct MorphCoreActionHandler {
    queue: A11yActionQueue,
}

impl MorphCoreActionHandler {
    /// Creates a new action handler writing to `queue`.
    pub fn new(queue: A11yActionQueue) -> Self {
        Self { queue }
    }

    /// Returns the underlying shared action queue.
    #[inline]
    pub fn queue(&self) -> &A11yActionQueue {
        &self.queue
    }
}

impl ActionHandler for MorphCoreActionHandler {
    fn do_action(&mut self, request: ActionRequest) {
        self.queue.push(request);
    }
}

/// Applies queued accessibility actions to [`FocusManager`] and [`A11yBridge`], returning
/// any [`NodeId`]s that received [`Action::Click`] activation requests.
pub fn apply_a11y_actions(
    actions: &[A11yAction],
    bridge: &mut A11yBridge,
    focus: &mut FocusManager,
) -> Vec<NodeId> {
    let mut clicked = Vec::new();
    for item in actions {
        let Some(node_id) = item.target_node else {
            continue;
        };
        match item.action {
            Action::Focus => {
                bridge.set_focus(focus, Some(node_id));
            }
            Action::Blur => {
                if bridge.focused_node_id() == Some(node_id) {
                    bridge.set_focus(focus, None);
                }
            }
            Action::Click => {
                clicked.push(node_id);
            }
            _ => {}
        }
    }
    clicked
}

/// [`ActivationHandler`] providing an initial AccessKit [`TreeUpdate`] on lazy UIA activation.
pub struct MorphCoreActivationHandler {
    factory: Box<dyn FnMut() -> Option<TreeUpdate>>,
}

impl MorphCoreActivationHandler {
    /// Creates an activation handler backed by a custom [`TreeUpdate`] factory closure.
    pub fn new(factory: impl FnMut() -> Option<TreeUpdate> + 'static) -> Self {
        Self {
            factory: Box::new(factory),
        }
    }

    /// Creates an activation handler that serves the latest shared snapshot [`TreeUpdate`].
    pub fn from_shared_update(shared: Arc<Mutex<Option<TreeUpdate>>>) -> Self {
        Self::new(move || shared.lock().ok().and_then(|g| g.clone()))
    }

    /// Creates an activation handler from a static snapshot of an [`A11yBridge`].
    pub fn from_bridge_snapshot(bridge: &A11yBridge) -> Self {
        let initial = bridge.build_cached_tree_update();
        Self::new(move || Some(initial.clone()))
    }
}

impl ActivationHandler for MorphCoreActivationHandler {
    fn request_initial_tree(&mut self) -> Option<TreeUpdate> {
        (self.factory)()
    }
}

/// Converts a raw Win32 `HWND` pointer integer (`isize`) into [`accesskit_windows::HWND`].
#[inline]
pub const fn hwnd_from_isize(raw: isize) -> HWND {
    HWND(raw as *mut c_void)
}

/// Converts a workspace `windows` v0.101 `HWND` into [`accesskit_windows::HWND`].
#[inline]
pub const fn to_accesskit_hwnd(hwnd: windows::Win32::Foundation::HWND) -> HWND {
    HWND(hwnd.0)
}

/// Direct Windows UIA adapter wrapping [`accesskit_windows::Adapter`] for custom Win32 `WndProc`
/// message loops handling `WM_GETOBJECT`, `WM_SETFOCUS`, and `WM_KILLFOCUS`.
pub struct WindowsUiaAdapter {
    adapter: Adapter,
    action_queue: A11yActionQueue,
}

impl WindowsUiaAdapter {
    /// Creates a new Windows UIA adapter bound to `hwnd`.
    ///
    /// Must not be called from inside a `WM_GETOBJECT` handler.
    pub fn new(hwnd: HWND, is_window_focused: bool) -> Self {
        Self::with_action_queue(hwnd, is_window_focused, A11yActionQueue::new())
    }

    /// Creates a new Windows UIA adapter bound to `hwnd` using an existing [`A11yActionQueue`].
    pub fn with_action_queue(
        hwnd: HWND,
        is_window_focused: bool,
        action_queue: A11yActionQueue,
    ) -> Self {
        let handler = MorphCoreActionHandler::new(action_queue.clone());
        let adapter = Adapter::new(hwnd, is_window_focused, handler);
        Self {
            adapter,
            action_queue,
        }
    }

    /// Convenience constructor from a raw `isize` window handle (e.g. `Win32Window::hwnd_isize()`).
    pub fn from_raw_hwnd(hwnd: isize, is_window_focused: bool) -> Self {
        Self::new(hwnd_from_isize(hwnd), is_window_focused)
    }

    /// Returns the shared UIA action queue.
    #[inline]
    pub fn action_queue(&self) -> &A11yActionQueue {
        &self.action_queue
    }

    /// Drains all pending UIA action requests in FIFO order.
    pub fn drain_actions(&self) -> Vec<A11yAction> {
        self.action_queue.drain()
    }

    /// Pushes a live [`TreeUpdate`] built from `bridge`, `scene`, and `focus` if UIA is active.
    ///
    /// Note: The caller must invoke [`QueuedEvents::raise`] on the returned value outside any
    /// `WM_GETOBJECT` locks.
    pub fn update_if_active(
        &mut self,
        bridge: &A11yBridge,
        scene: &SceneSoA,
        focus: &FocusManager,
    ) -> Option<QueuedEvents> {
        self.adapter
            .update_if_active(|| bridge.build_tree_update(scene, focus))
    }

    /// Pushes a cached [`TreeUpdate`] from `bridge` if UIA is active.
    pub fn update_cached_if_active(&mut self, bridge: &A11yBridge) -> Option<QueuedEvents> {
        self.adapter
            .update_if_active(|| bridge.build_cached_tree_update())
    }

    /// Notifies AccessKit that the host Win32 window gained or lost OS focus.
    pub fn update_window_focus_state(&mut self, is_focused: bool) -> Option<QueuedEvents> {
        self.adapter.update_window_focus_state(is_focused)
    }

    /// Handles `WM_GETOBJECT` in a custom `WndProc`, returning `Some(LRESULT)` when handled.
    pub fn handle_wm_getobject<H: ActivationHandler + ?Sized>(
        &mut self,
        wparam: WPARAM,
        lparam: LPARAM,
        activation_handler: &mut H,
    ) -> Option<LRESULT> {
        self.adapter
            .handle_wm_getobject(wparam, lparam, activation_handler)
            .map(Into::into)
    }

    /// Borrows the underlying [`accesskit_windows::Adapter`].
    #[inline]
    pub fn inner(&self) -> &Adapter {
        &self.adapter
    }

    /// Mutably borrows the underlying [`accesskit_windows::Adapter`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut Adapter {
        &mut self.adapter
    }
}

/// Subclassing Windows UIA adapter wrapping [`accesskit_windows::SubclassingAdapter`].
///
/// Automatically intercepts `WM_GETOBJECT`, `WM_SETFOCUS`, and `WM_KILLFOCUS` on an `HWND`
/// before it is shown for the first time.
pub struct WindowsUiaSubclassAdapter {
    adapter: SubclassingAdapter,
    action_queue: A11yActionQueue,
}

impl WindowsUiaSubclassAdapter {
    /// Installs UIA window subclassing on an invisible `hwnd`.
    ///
    /// Panics if `hwnd` is already visible (enforced by `accesskit_windows::SubclassingAdapter`).
    pub fn new(hwnd: HWND, activation_handler: impl 'static + ActivationHandler) -> Self {
        Self::with_action_queue(hwnd, activation_handler, A11yActionQueue::new())
    }

    /// Installs UIA window subclassing on `hwnd` with an explicit [`A11yActionQueue`].
    pub fn with_action_queue(
        hwnd: HWND,
        activation_handler: impl 'static + ActivationHandler,
        action_queue: A11yActionQueue,
    ) -> Self {
        let action_handler = MorphCoreActionHandler::new(action_queue.clone());
        let adapter = SubclassingAdapter::new(hwnd, activation_handler, action_handler);
        Self {
            adapter,
            action_queue,
        }
    }

    /// Convenience constructor from a raw `isize` window handle.
    pub fn from_raw_hwnd(
        hwnd: isize,
        activation_handler: impl 'static + ActivationHandler,
    ) -> Self {
        Self::new(hwnd_from_isize(hwnd), activation_handler)
    }

    /// Returns the shared UIA action queue.
    #[inline]
    pub fn action_queue(&self) -> &A11yActionQueue {
        &self.action_queue
    }

    /// Drains all pending UIA action requests in FIFO order.
    pub fn drain_actions(&self) -> Vec<A11yAction> {
        self.action_queue.drain()
    }

    /// Pushes a live [`TreeUpdate`] built from `bridge`, `scene`, and `focus` if UIA is active.
    pub fn update_if_active(
        &mut self,
        bridge: &A11yBridge,
        scene: &SceneSoA,
        focus: &FocusManager,
    ) -> Option<QueuedEvents> {
        self.adapter
            .update_if_active(|| bridge.build_tree_update(scene, focus))
    }

    /// Pushes a cached [`TreeUpdate`] from `bridge` if UIA is active.
    pub fn update_cached_if_active(&mut self, bridge: &A11yBridge) -> Option<QueuedEvents> {
        self.adapter
            .update_if_active(|| bridge.build_cached_tree_update())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{A11yNodeDescriptor, node_id_to_accesskit};
    use accesskit::Role;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, HMENU, OBJID_CLIENT, WS_OVERLAPPEDWINDOW,
    };
    use windows::core::w;

    fn create_hidden_test_hwnd() -> windows::Win32::Foundation::HWND {
        let hinstance = unsafe { GetModuleHandleW(None) }.expect("module handle");
        unsafe {
            CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                w!("MorphCoreUiaTest"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                160,
                120,
                None,
                Some(HMENU::default()),
                Some(hinstance.into()),
                None,
            )
        }
        .expect("CreateWindowExW hidden window")
    }

    #[test]
    fn uia_action_handler_routes_focus_and_click_to_bridge() {
        let mut scene = SceneSoA::with_capacity(4);
        let btn_a = scene.create_node(NodeId::INVALID);
        scene.set_transform(btn_a, 100.0, 100.0, 40.0, 20.0, 0.0);
        scene.set_aria_label(btn_a, "Primary Action");

        let btn_b = scene.create_node(NodeId::INVALID);
        scene.set_transform(btn_b, 220.0, 100.0, 40.0, 20.0, 0.0);
        scene.set_aria_label(btn_b, "Secondary Action");

        let mut focus = FocusManager::new();
        let mut bridge = A11yBridge::new();
        bridge.upsert_node(A11yNodeDescriptor::new(btn_a, Role::Button));
        bridge.upsert_node(A11yNodeDescriptor::new(btn_b, Role::Button));
        bridge.sync(&scene, &mut focus);

        let queue = A11yActionQueue::new();
        let mut handler = MorphCoreActionHandler::new(queue.clone());

        handler.do_action(ActionRequest {
            action: Action::Focus,
            target_tree: TreeId::ROOT,
            target_node: node_id_to_accesskit(btn_b),
            data: None,
        });
        handler.do_action(ActionRequest {
            action: Action::Click,
            target_tree: TreeId::ROOT,
            target_node: node_id_to_accesskit(btn_b),
            data: None,
        });

        let drained = queue.drain();
        assert_eq!(drained.len(), 2);
        assert!(queue.is_empty());

        let clicked = apply_a11y_actions(&drained, &mut bridge, &mut focus);
        assert_eq!(clicked, vec![btn_b]);
        assert_eq!(bridge.focused_node_id(), Some(btn_b));
        assert_eq!(focus.current_focus(), Some(btn_b));
        assert_eq!(
            bridge.build_tree_update(&scene, &focus).focus,
            node_id_to_accesskit(btn_b)
        );
    }

    #[test]
    fn windows_uia_adapter_and_subclassing_adapter_initialize_and_activate() {
        let mut scene = SceneSoA::with_capacity(2);
        let btn = scene.create_node(NodeId::INVALID);
        scene.set_transform(btn, 320.0, 240.0, 60.0, 24.0, 0.0);
        scene.set_aria_label(btn, "Launch");

        let mut focus = FocusManager::new();
        let mut bridge = A11yBridge::new();
        bridge.upsert_node(A11yNodeDescriptor::new(btn, Role::Button));
        bridge.sync(&scene, &mut focus);
        assert!(bridge.set_focus(&mut focus, Some(btn)));

        let raw_hwnd = create_hidden_test_hwnd();
        let hwnd = to_accesskit_hwnd(raw_hwnd);

        // 1. Direct Adapter lifecycle: inactive -> WM_GETOBJECT activation -> active update_if_active
        let mut adapter = WindowsUiaAdapter::new(hwnd, true);
        assert!(adapter.update_if_active(&bridge, &scene, &focus).is_none());
        assert!(adapter.update_window_focus_state(false).is_none());
        assert!(adapter.update_window_focus_state(true).is_none());

        let mut activation = MorphCoreActivationHandler::from_bridge_snapshot(&bridge);
        let res = adapter.handle_wm_getobject(
            WPARAM(0),
            LPARAM(OBJID_CLIENT.0 as isize),
            &mut activation,
        );
        assert!(res.is_some(), "WM_GETOBJECT for OBJID_CLIENT must be handled");

        scene.set_aria_label(btn, "Launched");
        bridge.sync(&scene, &mut focus);
        let queued = adapter.update_if_active(&bridge, &scene, &focus);
        assert!(
            queued.is_some(),
            "active WindowsUiaAdapter should produce QueuedEvents on update"
        );
        drop(queued);
        drop(adapter);

        // 2. SubclassingAdapter lifecycle on invisible HWND
        let subclass_activation = MorphCoreActivationHandler::from_bridge_snapshot(&bridge);
        let mut sub_adapter = WindowsUiaSubclassAdapter::new(hwnd, subclass_activation);
        assert!(
            sub_adapter
                .update_if_active(&bridge, &scene, &focus)
                .is_none(),
            "inactive SubclassingAdapter returns None before WM_GETOBJECT"
        );
        drop(sub_adapter);

        // Clean up hidden test window (DefWindowProcW handles WM_DESTROY safely).
        let _ = DefWindowProcW;
        unsafe { DestroyWindow(raw_hwnd) }.expect("DestroyWindow");
    }
}
