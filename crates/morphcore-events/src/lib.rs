//! MorphCore event system: lock-free SPSC ring buffer, capture/target/bubble, gestures, spatial focus.

pub mod dispatch;
pub mod focus;
pub mod gesture;
pub mod ring;

pub use dispatch::{DispatchOutcome, EventDispatcher, EventPhase, UiEvent};
pub use focus::{FocusDirection, FocusManager, FocusNode, FocusRect};
pub use gesture::{Gesture, GestureConfig, GestureRecognizer, SwipeDirection, VelocityTracker};
pub use ring::{
    DEFAULT_RING_CAPACITY, GamepadInput, InputEvent, InputEventKind, KeyCode, KeyPhase, Modifiers,
    PenPhase, PointerButton, PointerId, PointerPhase, SpscConsumer, SpscProducer, SpscRing,
    TouchPhase,
};
