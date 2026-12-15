//! Lock-free Single-Producer Single-Consumer (SPSC) ring buffer and OS input event types.

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::ptr;
use core::sync::atomic::{AtomicUsize, Ordering};
use glam::Vec2;
use std::sync::Arc;

/// Default ring buffer capacity (4096 events).
pub const DEFAULT_RING_CAPACITY: usize = 4096;

/// Opaque OS pointer / touch / pen identifier.
pub type PointerId = u64;

/// Mouse or pointer button identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointerButton {
    Primary,
    Secondary,
    Middle,
    Back,
    Forward,
    Other(u16),
}

/// Lifecycle phase of a pointer (mouse / generic pointer) event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointerPhase {
    Move,
    Down,
    Up,
    Cancel,
}

/// Lifecycle phase of a touch contact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TouchPhase {
    Start,
    Move,
    End,
    Cancel,
}

/// Lifecycle phase of a stylus / pen contact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PenPhase {
    Hover,
    Down,
    Move,
    Up,
    Cancel,
}

/// Lifecycle phase of a key press.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyPhase {
    Down,
    Up,
}

/// Keyboard modifier flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub meta: bool,
}

impl Modifiers {
    pub const NONE: Self = Self {
        shift: false,
        ctrl: false,
        alt: false,
        meta: false,
    };

    pub const SHIFT: Self = Self {
        shift: true,
        ctrl: false,
        alt: false,
        meta: false,
    };

    pub const CTRL: Self = Self {
        shift: false,
        ctrl: true,
        alt: false,
        meta: false,
    };

    pub const ALT: Self = Self {
        shift: false,
        ctrl: false,
        alt: true,
        meta: false,
    };

    pub const META: Self = Self {
        shift: false,
        ctrl: false,
        alt: false,
        meta: true,
    };

    /// Returns `true` when no modifier keys are pressed.
    #[inline]
    pub const fn is_empty(self) -> bool {
        !self.shift && !self.ctrl && !self.alt && !self.meta
    }
}

/// Logical keyboard key code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyCode {
    Tab,
    Enter,
    Escape,
    Space,
    Backspace,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    MetaLeft,
    MetaRight,
    Character(char),
    F(u8),
    Raw(u32),
}

/// Gamepad event payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GamepadInput {
    ButtonDown { button: u16 },
    ButtonUp { button: u16 },
    Axis { axis: u16, value: f32 },
    Connected(bool),
}

/// OS input event payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InputEventKind {
    Pointer {
        pointer_id: PointerId,
        phase: PointerPhase,
        position: Vec2,
        button: Option<PointerButton>,
        modifiers: Modifiers,
    },
    Touch {
        pointer_id: PointerId,
        phase: TouchPhase,
        position: Vec2,
        pressure: f32,
        radius: Vec2,
    },
    Pen {
        pointer_id: PointerId,
        phase: PenPhase,
        position: Vec2,
        pressure: f32,
        tilt: Vec2,
        twist_rad: f32,
    },
    Keyboard {
        phase: KeyPhase,
        key: KeyCode,
        modifiers: Modifiers,
        repeat: bool,
    },
    Gamepad {
        gamepad_id: u32,
        input: GamepadInput,
    },
    Scroll {
        position: Vec2,
        dx: f32,
        dy: f32,
        modifiers: Modifiers,
    },
}

/// Timestamped OS input event queued into the lock-free SPSC ring buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InputEvent {
    /// Monotonic microsecond timestamp from the OS / platform layer.
    pub timestamp_us: u64,
    /// Specific input payload.
    pub kind: InputEventKind,
}

impl InputEvent {
    /// Creates an [`InputEvent`] with the given microsecond timestamp and payload.
    #[inline]
    pub const fn new(timestamp_us: u64, kind: InputEventKind) -> Self {
        Self { timestamp_us, kind }
    }

    /// Creates a pointer event.
    #[inline]
    pub const fn pointer(
        timestamp_us: u64,
        pointer_id: PointerId,
        phase: PointerPhase,
        position: Vec2,
        button: Option<PointerButton>,
        modifiers: Modifiers,
    ) -> Self {
        Self::new(
            timestamp_us,
            InputEventKind::Pointer {
                pointer_id,
                phase,
                position,
                button,
                modifiers,
            },
        )
    }

    /// Creates a touch event with default unit contact radius.
    #[inline]
    pub const fn touch(
        timestamp_us: u64,
        pointer_id: PointerId,
        phase: TouchPhase,
        position: Vec2,
        pressure: f32,
    ) -> Self {
        Self::new(
            timestamp_us,
            InputEventKind::Touch {
                pointer_id,
                phase,
                position,
                pressure,
                radius: Vec2::ONE,
            },
        )
    }

    /// Creates a pen/stylus event.
    #[inline]
    pub const fn pen(
        timestamp_us: u64,
        pointer_id: PointerId,
        phase: PenPhase,
        position: Vec2,
        pressure: f32,
        tilt: Vec2,
    ) -> Self {
        Self::new(
            timestamp_us,
            InputEventKind::Pen {
                pointer_id,
                phase,
                position,
                pressure,
                tilt,
                twist_rad: 0.0,
            },
        )
    }

    /// Creates a keyboard event.
    #[inline]
    pub const fn keyboard(
        timestamp_us: u64,
        phase: KeyPhase,
        key: KeyCode,
        modifiers: Modifiers,
    ) -> Self {
        Self::new(
            timestamp_us,
            InputEventKind::Keyboard {
                phase,
                key,
                modifiers,
                repeat: false,
            },
        )
    }

    /// Creates a gamepad event.
    #[inline]
    pub const fn gamepad(timestamp_us: u64, gamepad_id: u32, input: GamepadInput) -> Self {
        Self::new(
            timestamp_us,
            InputEventKind::Gamepad { gamepad_id, input },
        )
    }

    /// Creates a scroll event.
    #[inline]
    pub const fn scroll(
        timestamp_us: u64,
        position: Vec2,
        dx: f32,
        dy: f32,
        modifiers: Modifiers,
    ) -> Self {
        Self::new(
            timestamp_us,
            InputEventKind::Scroll {
                position,
                dx,
                dy,
                modifiers,
            },
        )
    }

    /// Extracts the `pointer_id` if this is a Pointer, Touch, or Pen event.
    #[inline]
    pub const fn pointer_id(&self) -> Option<PointerId> {
        match self.kind {
            InputEventKind::Pointer { pointer_id, .. }
            | InputEventKind::Touch { pointer_id, .. }
            | InputEventKind::Pen { pointer_id, .. } => Some(pointer_id),
            InputEventKind::Keyboard { .. }
            | InputEventKind::Gamepad { .. }
            | InputEventKind::Scroll { .. } => None,
        }
    }
}

/// Cache-line-padded wrapper (64 bytes) preventing false sharing between
/// producer `head` and consumer `tail` atomics.
#[repr(align(64))]
struct CachePadded<T>(T);

struct SpscInner<T, const CAP: usize> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    buffer: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// Soundness: SpscInner only grants shared mutable access across threads through
// single-producer (`head` writes) and single-consumer (`tail` writes) invariants
// enforced by `SpscProducer` and `SpscConsumer` being `!Sync`.
unsafe impl<T: Send, const CAP: usize> Send for SpscInner<T, CAP> {}
unsafe impl<T: Send, const CAP: usize> Sync for SpscInner<T, CAP> {}

impl<T, const CAP: usize> SpscInner<T, CAP> {
    fn new() -> Self {
        const {
            assert!(
                CAP > 0 && CAP.is_power_of_two(),
                "SpscRing capacity CAP must be a non-zero power of two"
            );
        }
        let mut slots = Vec::with_capacity(CAP);
        for _ in 0..CAP {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            buffer: slots.into_boxed_slice(),
        }
    }

    #[inline]
    fn mask(index: usize) -> usize {
        index & (CAP - 1)
    }

    #[inline]
    unsafe fn write_slot(&self, index: usize, value: T) {
        let slot = unsafe { self.buffer.get_unchecked(Self::mask(index)) };
        unsafe { (*slot.get()).write(value) };
    }

    #[inline]
    unsafe fn read_slot(&self, index: usize) -> T {
        let slot = unsafe { self.buffer.get_unchecked(Self::mask(index)) };
        unsafe { (*slot.get()).assume_init_read() }
    }
}

impl<T, const CAP: usize> Drop for SpscInner<T, CAP> {
    fn drop(&mut self) {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Relaxed);
        let len = head.wrapping_sub(tail);
        for offset in 0..len {
            let idx = Self::mask(tail.wrapping_add(offset));
            let slot = &self.buffer[idx];
            unsafe {
                ptr::drop_in_place((*slot.get()).as_mut_ptr());
            }
        }
    }
}

/// Lock-free Single-Producer Single-Consumer ring buffer with compile-time
/// power-of-two capacity (`CAP`, defaulting to `4096`).
///
/// Can be used directly from a single owner via [`try_push`](Self::try_push) /
/// [`try_pop`](Self::try_pop) or split via [`split`](Self::split) into [`Send`]
/// [`SpscProducer`] and [`SpscConsumer`] halves for cross-thread streaming.
pub struct SpscRing<T, const CAP: usize = DEFAULT_RING_CAPACITY> {
    inner: Arc<SpscInner<T, CAP>>,
    cached_head: usize,
    cached_tail: usize,
}

impl<T, const CAP: usize> Default for SpscRing<T, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const CAP: usize> SpscRing<T, CAP> {
    /// Allocates a new empty ring buffer of capacity `CAP`.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(SpscInner::new()),
            cached_head: 0,
            cached_tail: 0,
        }
    }

    /// Fixed capacity of the ring buffer.
    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Approximate number of queued items.
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.inner.head.0.load(Ordering::Acquire);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Returns `true` if the buffer currently holds no items.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the buffer is currently full.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len() == CAP
    }

    /// Attempts to push `value` without blocking. Returns `Err(value)` if full.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        if head.wrapping_sub(self.cached_tail) == CAP {
            self.cached_tail = self.inner.tail.0.load(Ordering::Acquire);
            if head.wrapping_sub(self.cached_tail) == CAP {
                return Err(value);
            }
        }
        unsafe { self.inner.write_slot(head, value) };
        self.inner.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Attempts to pop the oldest item without blocking.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        if self.cached_head == tail {
            self.cached_head = self.inner.head.0.load(Ordering::Acquire);
            if self.cached_head == tail {
                return None;
            }
        }
        let value = unsafe { self.inner.read_slot(tail) };
        self.inner.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(value)
    }

    /// Splits this ring buffer into independent [`Send`] producer and consumer halves.
    pub fn split(self) -> (SpscProducer<T, CAP>, SpscConsumer<T, CAP>) {
        let producer = SpscProducer {
            inner: Arc::clone(&self.inner),
            cached_tail: self.cached_tail,
        };
        let consumer = SpscConsumer {
            inner: self.inner,
            cached_head: self.cached_head,
        };
        (producer, consumer)
    }
}

/// Producer half of a split [`SpscRing`]. `Send` (when `T: Send`) and `!Sync`.
pub struct SpscProducer<T, const CAP: usize = DEFAULT_RING_CAPACITY> {
    inner: Arc<SpscInner<T, CAP>>,
    cached_tail: usize,
}

// `SpscProducer` is intentionally `!Sync` to enforce single-producer safety at compile time.
unsafe impl<T: Send, const CAP: usize> Send for SpscProducer<T, CAP> {}

impl<T, const CAP: usize> SpscProducer<T, CAP> {
    /// Fixed capacity of the ring buffer.
    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Approximate number of queued items.
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Returns `true` if the buffer appears empty from the producer side.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the buffer appears full from the producer side.
    #[inline]
    pub fn is_full(&self) -> bool {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        head.wrapping_sub(self.inner.tail.0.load(Ordering::Acquire)) == CAP
    }

    /// Attempts to push `value` without blocking or allocating.
    /// Returns `Err(value)` if the ring is full.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        if head.wrapping_sub(self.cached_tail) == CAP {
            self.cached_tail = self.inner.tail.0.load(Ordering::Acquire);
            if head.wrapping_sub(self.cached_tail) == CAP {
                return Err(value);
            }
        }
        unsafe { self.inner.write_slot(head, value) };
        self.inner.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

/// Consumer half of a split [`SpscRing`]. `Send` (when `T: Send`) and `!Sync`.
pub struct SpscConsumer<T, const CAP: usize = DEFAULT_RING_CAPACITY> {
    inner: Arc<SpscInner<T, CAP>>,
    cached_head: usize,
}

// `SpscConsumer` is intentionally `!Sync` to enforce single-consumer safety at compile time.
unsafe impl<T: Send, const CAP: usize> Send for SpscConsumer<T, CAP> {}

impl<T, const CAP: usize> SpscConsumer<T, CAP> {
    /// Fixed capacity of the ring buffer.
    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Approximate number of queued items.
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.inner.head.0.load(Ordering::Acquire);
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        head.wrapping_sub(tail)
    }

    /// Returns `true` if no items are currently available to pop.
    #[inline]
    pub fn is_empty(&self) -> bool {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        self.inner.head.0.load(Ordering::Acquire) == tail
    }

    /// Attempts to pop the oldest queued item without blocking.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        if self.cached_head == tail {
            self.cached_head = self.inner.head.0.load(Ordering::Acquire);
            if self.cached_head == tail {
                return None;
            }
        }
        let value = unsafe { self.inner.read_slot(tail) };
        self.inner.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(value)
    }

    /// Drains all currently available items into `out` and returns the count drained.
    pub fn drain_into(&mut self, out: &mut Vec<T>) -> usize {
        let mut count = 0;
        while let Some(item) = self.try_pop() {
            out.push(item);
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::align_of;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    #[test]
    fn cache_line_alignment_and_default_capacity() {
        assert_eq!(align_of::<CachePadded<AtomicUsize>>(), 64);
        let ring: SpscRing<InputEvent> = SpscRing::new();
        assert_eq!(ring.capacity(), 4096);
        assert!(ring.is_empty());
        assert!(!ring.is_full());
    }

    #[test]
    fn single_thread_push_pop_and_full_empty_bounds() {
        let mut ring: SpscRing<u32, 4> = SpscRing::new();
        assert_eq!(ring.try_pop(), None);
        assert_eq!(ring.try_push(10), Ok(()));
        assert_eq!(ring.try_push(20), Ok(()));
        assert_eq!(ring.try_push(30), Ok(()));
        assert_eq!(ring.try_push(40), Ok(()));
        assert!(ring.is_full());
        assert_eq!(ring.try_push(50), Err(50));

        assert_eq!(ring.try_pop(), Some(10));
        assert_eq!(ring.try_pop(), Some(20));
        assert_eq!(ring.try_push(50), Ok(()));
        assert_eq!(ring.try_push(60), Ok(()));
        assert_eq!(ring.try_pop(), Some(30));
        assert_eq!(ring.try_pop(), Some(40));
        assert_eq!(ring.try_pop(), Some(50));
        assert_eq!(ring.try_pop(), Some(60));
        assert_eq!(ring.try_pop(), None);
        assert!(ring.is_empty());
    }

    #[test]
    fn drops_remaining_items_without_leaking() {
        static DROPS: AtomicUsize = AtomicUsize::new(0);

        #[derive(Debug)]
        struct DropCounter(u32);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }

        DROPS.store(0, Ordering::Relaxed);
        {
            let mut ring: SpscRing<DropCounter, 8> = SpscRing::new();
            for i in 0..5 {
                ring.try_push(DropCounter(i)).unwrap();
            }
            assert_eq!(ring.try_pop().unwrap().0, 0);
            assert_eq!(DROPS.load(Ordering::Relaxed), 1);
        }
        assert_eq!(DROPS.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn input_event_variants_round_trip_through_ring() {
        let mut ring: SpscRing<InputEvent, 16> = SpscRing::new();
        let events = [
            InputEvent::pointer(
                100,
                1,
                PointerPhase::Down,
                Vec2::new(12.5, 24.0),
                Some(PointerButton::Primary),
                Modifiers::SHIFT,
            ),
            InputEvent::touch(200, 2, TouchPhase::Start, Vec2::new(50.0, 60.0), 0.75),
            InputEvent::pen(
                300,
                3,
                PenPhase::Move,
                Vec2::new(80.0, 90.0),
                0.5,
                Vec2::new(0.1, -0.2),
            ),
            InputEvent::keyboard(400, KeyPhase::Down, KeyCode::Tab, Modifiers::CTRL),
            InputEvent::gamepad(500, 0, GamepadInput::Axis { axis: 1, value: -0.85 }),
            InputEvent::scroll(600, Vec2::new(10.0, 20.0), 1.5, -12.0, Modifiers::NONE),
        ];

        for ev in events {
            ring.try_push(ev).unwrap();
        }
        for expected in events {
            assert_eq!(ring.try_pop(), Some(expected));
        }
        assert_eq!(ring.try_pop(), None);
    }

    #[test]
    fn multithreaded_spsc_stress_100k_events() {
        const TOTAL_EVENTS: usize = 100_000;
        let ring: SpscRing<InputEvent, 4096> = SpscRing::new();
        let (mut producer, mut consumer) = ring.split();

        let prod_handle = thread::spawn(move || {
            for i in 0..TOTAL_EVENTS {
                let mut ev = InputEvent::pointer(
                    (i as u64) * 10 + 1,
                    (i % 4) as PointerId,
                    PointerPhase::Move,
                    Vec2::new(i as f32, (i as f32) * 0.5),
                    None,
                    Modifiers::NONE,
                );
                loop {
                    match producer.try_push(ev) {
                        Ok(()) => break,
                        Err(returned) => {
                            ev = returned;
                            std::hint::spin_loop();
                        }
                    }
                }
            }
        });

        let cons_handle = thread::spawn(move || {
            let mut received = 0usize;
            while received < TOTAL_EVENTS {
                if let Some(ev) = consumer.try_pop() {
                    let expected_ts = (received as u64) * 10 + 1;
                    assert_eq!(ev.timestamp_us, expected_ts);
                    match ev.kind {
                        InputEventKind::Pointer {
                            pointer_id,
                            position,
                            ..
                        } => {
                            assert_eq!(pointer_id, (received % 4) as PointerId);
                            assert_eq!(position, Vec2::new(received as f32, (received as f32) * 0.5));
                        }
                        other => panic!("unexpected event payload: {other:?}"),
                    }
                    received += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
            assert!(consumer.is_empty());
            received
        });

        prod_handle.join().expect("producer thread panicked");
        let count = cons_handle.join().expect("consumer thread panicked");
        assert_eq!(count, TOTAL_EVENTS);
    }
}
