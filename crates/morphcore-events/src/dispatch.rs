//! Event propagation (Capture -> Target -> Bubble) and Pointer Capture routing.

use crate::ring::{InputEvent, PointerId};
use morphcore_core::NodeId;

/// DOM-style event propagation phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventPhase {
    /// Travelling down from the root toward the target's parent.
    Capture,
    /// Delivered directly to the hit-tested or focused target node.
    Target,
    /// Bubbling back up from the target's parent toward the root.
    Bubble,
}

/// Dispatched event envelope passed to node handlers during propagation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UiEvent {
    /// Underlying timestamped OS input event.
    pub input: InputEvent,
    /// Final target node of this event (or capturing node under pointer capture).
    pub target: NodeId,
    /// Node whose handler is currently being invoked.
    pub current_target: NodeId,
    /// Current propagation phase.
    pub phase: EventPhase,
    /// Whether this event participates in the bubble phase after Target.
    pub bubbles: bool,
    propagation_stopped: bool,
    immediate_propagation_stopped: bool,
    default_prevented: bool,
}

impl UiEvent {
    /// Creates a bubbling [`UiEvent`] targeting `target`.
    #[inline]
    pub const fn new(input: InputEvent, target: NodeId, bubbles: bool) -> Self {
        Self {
            input,
            target,
            current_target: target,
            phase: EventPhase::Target,
            bubbles,
            propagation_stopped: false,
            immediate_propagation_stopped: false,
            default_prevented: false,
        }
    }

    /// Stops further propagation to subsequent nodes in the path.
    #[inline]
    pub fn stop_propagation(&mut self) {
        self.propagation_stopped = true;
    }

    /// Stops propagation both to subsequent nodes and remaining listeners on this node.
    #[inline]
    pub fn stop_immediate_propagation(&mut self) {
        self.propagation_stopped = true;
        self.immediate_propagation_stopped = true;
    }

    /// Marks the default engine action for this event as suppressed.
    #[inline]
    pub fn prevent_default(&mut self) {
        self.default_prevented = true;
    }

    /// Returns `true` if [`stop_propagation`](Self::stop_propagation) was called.
    #[inline]
    pub const fn is_propagation_stopped(&self) -> bool {
        self.propagation_stopped
    }

    /// Returns `true` if [`stop_immediate_propagation`](Self::stop_immediate_propagation) was called.
    #[inline]
    pub const fn is_immediate_propagation_stopped(&self) -> bool {
        self.immediate_propagation_stopped
    }

    /// Returns `true` if [`prevent_default`](Self::prevent_default) was called.
    #[inline]
    pub const fn is_default_prevented(&self) -> bool {
        self.default_prevented
    }
}

/// Summary returned after dispatching an event through [`EventDispatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchOutcome {
    /// Target node that received the event (or capturing node if pointer capture applied).
    pub target: NodeId,
    /// Whether a handler called `stop_propagation`.
    pub propagation_stopped: bool,
    /// Whether a handler called `prevent_default`.
    pub default_prevented: bool,
    /// Whether the event was routed directly via active pointer capture.
    pub captured_by_pointer: bool,
}

/// Event dispatcher supporting Capture -> Target -> Bubble propagation and Pointer Capture.
#[derive(Debug, Default)]
pub struct EventDispatcher {
    pointer_captures: Vec<(PointerId, NodeId)>,
}

impl EventDispatcher {
    /// Creates a new [`EventDispatcher`] with no active pointer captures.
    #[inline]
    pub fn new() -> Self {
        Self {
            pointer_captures: Vec::new(),
        }
    }

    /// Routes all subsequent pointer/touch/pen events matching `pointer_id` directly
    /// to `node_id` until [`release_pointer_capture`](Self::release_pointer_capture) is called.
    pub fn set_pointer_capture(&mut self, pointer_id: PointerId, node_id: NodeId) {
        if !node_id.is_valid() {
            return;
        }
        if let Some((_, existing)) = self
            .pointer_captures
            .iter_mut()
            .find(|(id, _)| *id == pointer_id)
        {
            *existing = node_id;
        } else {
            self.pointer_captures.push((pointer_id, node_id));
        }
    }

    /// Releases pointer capture for `pointer_id`, returning the previously capturing node if any.
    pub fn release_pointer_capture(&mut self, pointer_id: PointerId) -> Option<NodeId> {
        let pos = self
            .pointer_captures
            .iter()
            .position(|(id, _)| *id == pointer_id)?;
        Some(self.pointer_captures.swap_remove(pos).1)
    }

    /// Releases any pointer captures held by `node_id` (e.g., when the node is destroyed).
    pub fn release_all_captures_for_node(&mut self, node_id: NodeId) {
        self.pointer_captures.retain(|(_, owner)| *owner != node_id);
    }

    /// Returns the node currently capturing `pointer_id`, if any.
    #[inline]
    pub fn pointer_capture(&self, pointer_id: PointerId) -> Option<NodeId> {
        self.pointer_captures
            .iter()
            .find(|(id, _)| *id == pointer_id)
            .map(|(_, node)| *node)
    }

    /// Returns `true` if `node_id` currently holds pointer capture for `pointer_id`.
    #[inline]
    pub fn has_pointer_capture(&self, pointer_id: PointerId, node_id: NodeId) -> bool {
        self.pointer_capture(pointer_id) == Some(node_id)
    }

    /// Dispatches `event` across `path_from_root_to_target` (`[root, ..., parent, target]`).
    ///
    /// - If `event` has a `pointer_id` with an active pointer capture, the event is
    ///   routed directly to the capturing node in [`EventPhase::Target`] (bypassing
    ///   capture/bubble along `path_from_root_to_target`).
    /// - Otherwise, propagation runs in strict order:
    ///   1. [`EventPhase::Capture`] from `root` down to `parent`
    ///   2. [`EventPhase::Target`] on `target`
    ///   3. [`EventPhase::Bubble`] from `parent` back up to `root`
    pub fn dispatch<F>(
        &mut self,
        event: InputEvent,
        path_from_root_to_target: &[NodeId],
        handler: F,
    ) -> DispatchOutcome
    where
        F: FnMut(&mut UiEvent),
    {
        self.dispatch_with_options(event, path_from_root_to_target, true, handler)
    }

    /// Dispatches `event` with explicit control over whether the event bubbles.
    pub fn dispatch_with_options<F>(
        &mut self,
        event: InputEvent,
        path_from_root_to_target: &[NodeId],
        bubbles: bool,
        mut handler: F,
    ) -> DispatchOutcome
    where
        F: FnMut(&mut UiEvent),
    {
        if let Some(pid) = event.pointer_id()
            && let Some(capturing_node) = self.pointer_capture(pid)
        {
            let mut ui_event = UiEvent::new(event, capturing_node, false);
            ui_event.phase = EventPhase::Target;
            ui_event.current_target = capturing_node;
            handler(&mut ui_event);
            return DispatchOutcome {
                target: capturing_node,
                propagation_stopped: ui_event.is_propagation_stopped(),
                default_prevented: ui_event.is_default_prevented(),
                captured_by_pointer: true,
            };
        }

        let Some(&target) = path_from_root_to_target.last() else {
            return DispatchOutcome {
                target: NodeId::INVALID,
                propagation_stopped: false,
                default_prevented: false,
                captured_by_pointer: false,
            };
        };

        let ancestors = &path_from_root_to_target[..path_from_root_to_target.len() - 1];
        let mut ui_event = UiEvent::new(event, target, bubbles);

        // Phase 1: Capture (root -> parent)
        for &node in ancestors {
            ui_event.phase = EventPhase::Capture;
            ui_event.current_target = node;
            handler(&mut ui_event);
            if ui_event.is_propagation_stopped() {
                return DispatchOutcome {
                    target,
                    propagation_stopped: true,
                    default_prevented: ui_event.is_default_prevented(),
                    captured_by_pointer: false,
                };
            }
        }

        // Phase 2: Target
        ui_event.phase = EventPhase::Target;
        ui_event.current_target = target;
        handler(&mut ui_event);
        if ui_event.is_propagation_stopped() || !ui_event.bubbles {
            return DispatchOutcome {
                target,
                propagation_stopped: ui_event.is_propagation_stopped(),
                default_prevented: ui_event.is_default_prevented(),
                captured_by_pointer: false,
            };
        }

        // Phase 3: Bubble (parent -> root)
        for &node in ancestors.iter().rev() {
            ui_event.phase = EventPhase::Bubble;
            ui_event.current_target = node;
            handler(&mut ui_event);
            if ui_event.is_propagation_stopped() {
                break;
            }
        }

        DispatchOutcome {
            target,
            propagation_stopped: ui_event.is_propagation_stopped(),
            default_prevented: ui_event.is_default_prevented(),
            captured_by_pointer: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{Modifiers, PointerButton, PointerPhase};
    use glam::Vec2;

    fn node(idx: u32) -> NodeId {
        NodeId::from_parts(idx, 1)
    }

    fn pointer_down(id: PointerId) -> InputEvent {
        InputEvent::pointer(
            1000,
            id,
            PointerPhase::Down,
            Vec2::new(10.0, 20.0),
            Some(PointerButton::Primary),
            Modifiers::NONE,
        )
    }

    fn pointer_move(id: PointerId, pos: Vec2) -> InputEvent {
        InputEvent::pointer(2000, id, PointerPhase::Move, pos, None, Modifiers::NONE)
    }

    #[test]
    fn capture_target_bubble_order() {
        let root = node(1);
        let panel = node(2);
        let button = node(3);
        let mut dispatcher = EventDispatcher::new();
        let mut trace = Vec::new();

        let outcome = dispatcher.dispatch(pointer_down(1), &[root, panel, button], |ev| {
            trace.push((ev.current_target, ev.phase));
            assert_eq!(ev.target, button);
        });

        assert_eq!(
            trace,
            vec![
                (root, EventPhase::Capture),
                (panel, EventPhase::Capture),
                (button, EventPhase::Target),
                (panel, EventPhase::Bubble),
                (root, EventPhase::Bubble),
            ]
        );
        assert_eq!(
            outcome,
            DispatchOutcome {
                target: button,
                propagation_stopped: false,
                default_prevented: false,
                captured_by_pointer: false,
            }
        );
    }

    #[test]
    fn stop_propagation_in_capture_target_and_bubble() {
        let root = node(1);
        let panel = node(2);
        let button = node(3);
        let mut dispatcher = EventDispatcher::new();

        // Stop during Capture at root
        let mut trace_cap = Vec::new();
        let out_cap = dispatcher.dispatch(pointer_down(1), &[root, panel, button], |ev| {
            trace_cap.push((ev.current_target, ev.phase));
            if ev.current_target == root && ev.phase == EventPhase::Capture {
                ev.stop_propagation();
            }
        });
        assert_eq!(trace_cap, vec![(root, EventPhase::Capture)]);
        assert!(out_cap.propagation_stopped);

        // Stop during Target at button (prevents Bubble)
        let mut trace_target = Vec::new();
        let out_target = dispatcher.dispatch(pointer_down(1), &[root, panel, button], |ev| {
            trace_target.push((ev.current_target, ev.phase));
            if ev.phase == EventPhase::Target {
                ev.stop_propagation();
                ev.prevent_default();
            }
        });
        assert_eq!(
            trace_target,
            vec![
                (root, EventPhase::Capture),
                (panel, EventPhase::Capture),
                (button, EventPhase::Target),
            ]
        );
        assert!(out_target.propagation_stopped);
        assert!(out_target.default_prevented);

        // Stop during Bubble at panel (prevents Bubble reaching root)
        let mut trace_bubble = Vec::new();
        let out_bubble = dispatcher.dispatch(pointer_down(1), &[root, panel, button], |ev| {
            trace_bubble.push((ev.current_target, ev.phase));
            if ev.current_target == panel && ev.phase == EventPhase::Bubble {
                ev.stop_propagation();
            }
        });
        assert_eq!(
            trace_bubble,
            vec![
                (root, EventPhase::Capture),
                (panel, EventPhase::Capture),
                (button, EventPhase::Target),
                (panel, EventPhase::Bubble),
            ]
        );
        assert!(out_bubble.propagation_stopped);
    }

    #[test]
    fn pointer_capture_routes_directly_and_releases() {
        let root = node(1);
        let slider = node(2);
        let unrelated = node(3);
        let mut dispatcher = EventDispatcher::new();

        dispatcher.set_pointer_capture(42, slider);
        assert!(dispatcher.has_pointer_capture(42, slider));
        assert_eq!(dispatcher.pointer_capture(42), Some(slider));

        // Even though hit-test path points to `unrelated`, pointer 42 goes directly to `slider`.
        let mut trace = Vec::new();
        let outcome = dispatcher.dispatch(
            pointer_move(42, Vec2::new(500.0, 500.0)),
            &[root, unrelated],
            |ev| {
                trace.push((ev.current_target, ev.target, ev.phase));
            },
        );
        assert_eq!(trace, vec![(slider, slider, EventPhase::Target)]);
        assert!(outcome.captured_by_pointer);
        assert_eq!(outcome.target, slider);

        // Different pointer ID still follows normal propagation.
        let mut trace_other = Vec::new();
        let out_other = dispatcher.dispatch(
            pointer_move(99, Vec2::new(500.0, 500.0)),
            &[root, unrelated],
            |ev| {
                trace_other.push((ev.current_target, ev.phase));
            },
        );
        assert!(!out_other.captured_by_pointer);
        assert_eq!(
            trace_other,
            vec![
                (root, EventPhase::Capture),
                (unrelated, EventPhase::Target),
                (root, EventPhase::Bubble),
            ]
        );

        // Release capture and verify normal propagation resumes for pointer 42.
        assert_eq!(dispatcher.release_pointer_capture(42), Some(slider));
        assert_eq!(dispatcher.pointer_capture(42), None);

        let mut trace_after = Vec::new();
        let out_after = dispatcher.dispatch(
            pointer_move(42, Vec2::new(10.0, 10.0)),
            &[root, unrelated],
            |ev| {
                trace_after.push((ev.current_target, ev.phase));
            },
        );
        assert!(!out_after.captured_by_pointer);
        assert_eq!(
            trace_after,
            vec![
                (root, EventPhase::Capture),
                (unrelated, EventPhase::Target),
                (root, EventPhase::Bubble),
            ]
        );
    }
}
