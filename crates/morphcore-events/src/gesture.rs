//! Built-in gesture recognizer and momentum velocity tracking.

use crate::ring::{
    InputEvent, InputEventKind, PenPhase, PointerButton, PointerId, PointerPhase, TouchPhase,
};
use core::f32::consts::PI;
use glam::Vec2;

/// Cardinal direction for recognized swipe gestures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwipeDirection {
    Up,
    Down,
    Left,
    Right,
}

/// High-level gesture produced by [`GestureRecognizer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gesture {
    Tap { position: Vec2 },
    DoubleTap { position: Vec2 },
    LongPress { position: Vec2 },
    Pan { delta: Vec2, velocity: Vec2 },
    PinchToZoom { scale: f32, center: Vec2 },
    Rotate { angle_rad: f32, center: Vec2 },
    Swipe { direction: SwipeDirection, velocity: Vec2 },
}

/// Tuning thresholds for [`GestureRecognizer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GestureConfig {
    /// Maximum pointer drift in logical pixels before a press becomes a pan.
    pub tap_slop_px: f32,
    /// Maximum time between two taps (microseconds) to classify as a double tap.
    pub double_tap_interval_us: u64,
    /// Maximum spatial distance between two taps (pixels) to classify as a double tap.
    pub double_tap_distance_px: f32,
    /// Hold duration (microseconds) required to emit a long press.
    pub long_press_duration_us: u64,
    /// Minimum release speed (px/sec) required to classify a pan release as a swipe.
    pub swipe_min_velocity_px_s: f32,
    /// Minimum total displacement (pixels) required to classify a pan release as a swipe.
    pub swipe_min_distance_px: f32,
    /// Minimum distance between two touch contacts to compute pinch/rotation safely.
    pub pinch_min_distance_px: f32,
    /// Rolling time window (microseconds) used by [`VelocityTracker`].
    pub velocity_window_us: u64,
}

impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            tap_slop_px: 10.0,
            double_tap_interval_us: 300_000,
            double_tap_distance_px: 24.0,
            long_press_duration_us: 500_000,
            swipe_min_velocity_px_s: 400.0,
            swipe_min_distance_px: 30.0,
            pinch_min_distance_px: 1.0,
            velocity_window_us: 100_000,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct VelocitySample {
    timestamp_us: u64,
    position: Vec2,
}

const VELOCITY_HISTORY_CAP: usize = 20;

/// Fixed-capacity, zero-allocation velocity tracker using weighted linear
/// regression over recent pointer samples for smooth momentum/inertia scrolling.
#[derive(Debug, Clone)]
pub struct VelocityTracker {
    samples: [VelocitySample; VELOCITY_HISTORY_CAP],
    head: usize,
    count: usize,
    window_us: u64,
}

impl Default for VelocityTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl VelocityTracker {
    /// Default sample lookback window (`100 ms`).
    pub const DEFAULT_WINDOW_US: u64 = 100_000;

    /// Creates a new tracker with the default `100 ms` lookback window.
    #[inline]
    pub const fn new() -> Self {
        Self::with_window_us(Self::DEFAULT_WINDOW_US)
    }

    /// Creates a new tracker with a custom lookback window in microseconds.
    #[inline]
    pub const fn with_window_us(window_us: u64) -> Self {
        Self {
            samples: [VelocitySample {
                timestamp_us: 0,
                position: Vec2::ZERO,
            }; VELOCITY_HISTORY_CAP],
            head: 0,
            count: 0,
            window_us,
        }
    }

    /// Clears all recorded samples.
    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
    }

    /// Appends a `(timestamp_us, position)` sample.
    ///
    /// Samples with strictly earlier timestamps than the newest sample reset
    /// the history to preserve monotonic time ordering.
    pub fn add_sample(&mut self, timestamp_us: u64, position: Vec2) {
        if self.count > 0 {
            let newest_idx = (self.head + VELOCITY_HISTORY_CAP - 1) % VELOCITY_HISTORY_CAP;
            let newest = self.samples[newest_idx];
            if timestamp_us < newest.timestamp_us {
                self.clear();
            } else if timestamp_us == newest.timestamp_us {
                self.samples[newest_idx].position = position;
                return;
            }
        }

        self.samples[self.head] = VelocitySample {
            timestamp_us,
            position,
        };
        self.head = (self.head + 1) % VELOCITY_HISTORY_CAP;
        if self.count < VELOCITY_HISTORY_CAP {
            self.count += 1;
        }
    }

    /// Estimates instantaneous pointer velocity in pixels per second (`px/s`).
    pub fn velocity(&self) -> Vec2 {
        if self.count < 2 {
            return Vec2::ZERO;
        }

        let oldest_idx = if self.count == VELOCITY_HISTORY_CAP {
            self.head
        } else {
            0
        };
        let newest_idx = (self.head + VELOCITY_HISTORY_CAP - 1) % VELOCITY_HISTORY_CAP;
        let newest_ts = self.samples[newest_idx].timestamp_us;
        let cutoff_ts = newest_ts.saturating_sub(self.window_us);

        // Collect samples in chronological order within the active time window.
        let mut win_samples = [VelocitySample::default(); VELOCITY_HISTORY_CAP];
        let mut win_len = 0usize;
        for i in 0..self.count {
            let idx = (oldest_idx + i) % VELOCITY_HISTORY_CAP;
            let s = self.samples[idx];
            if s.timestamp_us >= cutoff_ts {
                win_samples[win_len] = s;
                win_len += 1;
            }
        }

        if win_len < 2 {
            // Fall back to the two most recent samples if the window only caught one.
            let prev_idx = (self.head + VELOCITY_HISTORY_CAP - 2) % VELOCITY_HISTORY_CAP;
            let a = self.samples[prev_idx];
            let b = self.samples[newest_idx];
            let dt = (b.timestamp_us.saturating_sub(a.timestamp_us)) as f64 * 1e-6;
            if dt <= 1e-9 {
                return Vec2::ZERO;
            }
            return (b.position - a.position) / (dt as f32);
        }

        // Weighted linear regression over `(t_sec, pos)` relative to the window start.
        let t0 = win_samples[0].timestamp_us;
        let total_dt = (newest_ts.saturating_sub(t0)) as f64 * 1e-6;
        if total_dt <= 1e-9 {
            return Vec2::ZERO;
        }

        let mut sum_w = 0.0_f64;
        let mut sum_t = 0.0_f64;
        let mut sum_tt = 0.0_f64;
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut sum_tx = 0.0_f64;
        let mut sum_ty = 0.0_f64;

        for (i, s) in win_samples[..win_len].iter().enumerate() {
            let t = (s.timestamp_us - t0) as f64 * 1e-6;
            // Mild linear recency weighting [1.0 .. 2.0].
            let w = 1.0 + (i as f64) / ((win_len - 1) as f64);
            let x = s.position.x as f64;
            let y = s.position.y as f64;
            sum_w += w;
            sum_t += w * t;
            sum_tt += w * t * t;
            sum_x += w * x;
            sum_y += w * y;
            sum_tx += w * t * x;
            sum_ty += w * t * y;
        }

        let denom = sum_w * sum_tt - sum_t * sum_t;
        if denom.abs() <= 1e-12 {
            let first = win_samples[0];
            let last = win_samples[win_len - 1];
            return (last.position - first.position) / (total_dt as f32);
        }

        let vx = (sum_w * sum_tx - sum_t * sum_x) / denom;
        let vy = (sum_w * sum_ty - sum_t * sum_y) / denom;
        Vec2::new(vx as f32, vy as f32)
    }

    /// Advances an inertia/momentum scroll step over `dt_sec` using exponential
    /// friction decay (`v(t) = v0 * exp(-friction * t)`).
    ///
    /// Returns `(scroll_delta_px, next_velocity_px_s)`.
    #[inline]
    pub fn step_inertia(velocity: Vec2, friction: f32, dt_sec: f32) -> (Vec2, Vec2) {
        if dt_sec <= 0.0 || velocity == Vec2::ZERO {
            return (Vec2::ZERO, velocity);
        }
        if friction <= 0.0 {
            return (velocity * dt_sec, velocity);
        }
        let decay = (-friction * dt_sec).exp();
        // Analytical integral of v0 * exp(-friction * t) from 0 to dt_sec:
        let delta = velocity * ((1.0 - decay) / friction);
        let next_vel = velocity * decay;
        (delta, next_vel)
    }
}

#[derive(Debug, Clone, Copy)]
struct ActivePointer {
    id: PointerId,
    start_pos: Vec2,
    prev_pos: Vec2,
    pos: Vec2,
    start_ts: u64,
}

#[derive(Debug, Clone, Copy)]
enum PointerAction {
    Down { id: PointerId, pos: Vec2 },
    Move { id: PointerId, pos: Vec2 },
    Up { id: PointerId, pos: Vec2 },
    Cancel { id: PointerId },
}

/// Stateful single- and multi-touch gesture recognizer.
#[derive(Debug, Clone)]
pub struct GestureRecognizer {
    config: GestureConfig,
    active: Vec<ActivePointer>,
    velocity_tracker: VelocityTracker,
    is_panning: bool,
    moved_beyond_slop: bool,
    long_press_fired: bool,
    had_multi_touch: bool,
    prev_span: f32,
    prev_angle: f32,
    last_tap: Option<(u64, Vec2)>,
}

impl Default for GestureRecognizer {
    fn default() -> Self {
        Self::new()
    }
}

impl GestureRecognizer {
    /// Creates a [`GestureRecognizer`] with default thresholds.
    pub fn new() -> Self {
        Self::with_config(GestureConfig::default())
    }

    /// Creates a [`GestureRecognizer`] with custom configuration.
    pub fn with_config(config: GestureConfig) -> Self {
        Self {
            velocity_tracker: VelocityTracker::with_window_us(config.velocity_window_us),
            config,
            active: Vec::with_capacity(4),
            is_panning: false,
            moved_beyond_slop: false,
            long_press_fired: false,
            had_multi_touch: false,
            prev_span: 0.0,
            prev_angle: 0.0,
            last_tap: None,
        }
    }

    /// Resets all active gesture state and velocity history.
    pub fn reset(&mut self) {
        self.active.clear();
        self.velocity_tracker.clear();
        self.is_panning = false;
        self.moved_beyond_slop = false;
        self.long_press_fired = false;
        self.had_multi_touch = false;
        self.prev_span = 0.0;
        self.prev_angle = 0.0;
        self.last_tap = None;
    }

    /// Returns the current tracked pointer velocity (`px/s`).
    #[inline]
    pub fn velocity(&self) -> Vec2 {
        self.velocity_tracker.velocity()
    }

    /// Feeds one [`InputEvent`] and returns any newly recognized gestures.
    pub fn feed(&mut self, event: &InputEvent) -> Vec<Gesture> {
        let mut out = Vec::new();
        self.feed_into(event, &mut out);
        out
    }

    /// Feeds one [`InputEvent`] and appends recognized gestures to `out`.
    pub fn feed_into(&mut self, event: &InputEvent, out: &mut Vec<Gesture>) {
        let Some(action) = Self::to_action(&event.kind) else {
            return;
        };
        let ts = event.timestamp_us;

        match action {
            PointerAction::Down { id, pos } => {
                if let Some(existing) = self.active.iter_mut().find(|p| p.id == id) {
                    existing.start_pos = pos;
                    existing.prev_pos = pos;
                    existing.pos = pos;
                    existing.start_ts = ts;
                } else {
                    self.active.push(ActivePointer {
                        id,
                        start_pos: pos,
                        prev_pos: pos,
                        pos,
                        start_ts: ts,
                    });
                }

                if self.active.len() == 1 {
                    self.is_panning = false;
                    self.moved_beyond_slop = false;
                    self.long_press_fired = false;
                    self.had_multi_touch = false;
                    self.velocity_tracker.clear();
                    self.velocity_tracker.add_sample(ts, pos);
                } else if self.active.len() >= 2 {
                    self.had_multi_touch = true;
                    self.is_panning = false;
                    self.moved_beyond_slop = true;
                    self.init_two_finger_baseline();
                }
            }

            PointerAction::Move { id, pos } => {
                let Some(idx) = self.active.iter().position(|p| p.id == id) else {
                    return;
                };
                self.active[idx].prev_pos = self.active[idx].pos;
                self.active[idx].pos = pos;

                if self.active.len() >= 2 {
                    self.process_two_finger_move(out);
                    return;
                }

                // Single active pointer.
                self.velocity_tracker.add_sample(ts, pos);
                let ptr = self.active[0];
                let dist_from_start = ptr.pos.distance(ptr.start_pos);

                if !self.moved_beyond_slop && dist_from_start > self.config.tap_slop_px {
                    self.moved_beyond_slop = true;
                    if !self.had_multi_touch && !self.long_press_fired {
                        self.is_panning = true;
                    }
                }

                if !self.moved_beyond_slop
                    && !self.long_press_fired
                    && !self.had_multi_touch
                    && ts.saturating_sub(ptr.start_ts) >= self.config.long_press_duration_us
                {
                    self.long_press_fired = true;
                    out.push(Gesture::LongPress { position: ptr.pos });
                }

                if self.is_panning {
                    let delta = ptr.pos - ptr.prev_pos;
                    if delta != Vec2::ZERO {
                        out.push(Gesture::Pan {
                            delta,
                            velocity: self.velocity_tracker.velocity(),
                        });
                    }
                }
            }

            PointerAction::Up { id, pos } => {
                let Some(idx) = self.active.iter().position(|p| p.id == id) else {
                    return;
                };
                let mut ptr = self.active.remove(idx);
                ptr.prev_pos = ptr.pos;
                ptr.pos = pos;

                if self.had_multi_touch {
                    if self.active.len() >= 2 {
                        self.init_two_finger_baseline();
                    } else if self.active.is_empty() {
                        self.had_multi_touch = false;
                    }
                    return;
                }

                self.velocity_tracker.add_sample(ts, pos);

                if self.is_panning {
                    let delta = ptr.pos - ptr.prev_pos;
                    let velocity = self.velocity_tracker.velocity();
                    if delta != Vec2::ZERO {
                        out.push(Gesture::Pan { delta, velocity });
                    }

                    let displacement = ptr.pos - ptr.start_pos;
                    let speed = velocity.length();
                    if displacement.length() >= self.config.swipe_min_distance_px
                        && speed >= self.config.swipe_min_velocity_px_s
                    {
                        let direction = Self::classify_swipe(velocity);
                        out.push(Gesture::Swipe {
                            direction,
                            velocity,
                        });
                    }
                } else if !self.long_press_fired {
                    if ts.saturating_sub(ptr.start_ts) >= self.config.long_press_duration_us {
                        self.long_press_fired = true;
                        self.last_tap = None;
                        out.push(Gesture::LongPress { position: ptr.pos });
                    } else if let Some((prev_ts, prev_pos)) = self.last_tap
                        && ts.saturating_sub(prev_ts) <= self.config.double_tap_interval_us
                        && ptr.pos.distance(prev_pos) <= self.config.double_tap_distance_px
                    {
                        self.last_tap = None;
                        out.push(Gesture::DoubleTap { position: ptr.pos });
                    } else {
                        self.last_tap = Some((ts, ptr.pos));
                        out.push(Gesture::Tap { position: ptr.pos });
                    }
                }

                self.is_panning = false;
                self.moved_beyond_slop = false;
                self.long_press_fired = false;
            }

            PointerAction::Cancel { id } => {
                if let Some(idx) = self.active.iter().position(|p| p.id == id) {
                    self.active.remove(idx);
                }
                if self.active.is_empty() {
                    self.is_panning = false;
                    self.moved_beyond_slop = false;
                    self.long_press_fired = false;
                    self.had_multi_touch = false;
                    self.velocity_tracker.clear();
                } else if self.active.len() >= 2 {
                    self.init_two_finger_baseline();
                }
            }
        }
    }

    /// Advances clock time to `now_us` (for timer-driven `LongPress` detection when
    /// no pointer events arrive while the user holds stationary).
    pub fn tick(&mut self, now_us: u64) -> Vec<Gesture> {
        let mut out = Vec::new();
        self.tick_into(now_us, &mut out);
        out
    }

    /// Timer-driven tick appending any newly triggered gestures to `out`.
    pub fn tick_into(&mut self, now_us: u64, out: &mut Vec<Gesture>) {
        if self.active.len() == 1
            && !self.moved_beyond_slop
            && !self.long_press_fired
            && !self.had_multi_touch
        {
            let ptr = self.active[0];
            if now_us.saturating_sub(ptr.start_ts) >= self.config.long_press_duration_us {
                self.long_press_fired = true;
                self.last_tap = None;
                out.push(Gesture::LongPress { position: ptr.pos });
            }
        }
    }

    fn to_action(kind: &InputEventKind) -> Option<PointerAction> {
        match *kind {
            InputEventKind::Pointer {
                pointer_id,
                phase,
                position,
                button,
                ..
            } => match phase {
                PointerPhase::Down => {
                    if matches!(button, None | Some(PointerButton::Primary)) {
                        Some(PointerAction::Down {
                            id: pointer_id,
                            pos: position,
                        })
                    } else {
                        None
                    }
                }
                PointerPhase::Move => Some(PointerAction::Move {
                    id: pointer_id,
                    pos: position,
                }),
                PointerPhase::Up => Some(PointerAction::Up {
                    id: pointer_id,
                    pos: position,
                }),
                PointerPhase::Cancel => Some(PointerAction::Cancel { id: pointer_id }),
            },
            InputEventKind::Touch {
                pointer_id,
                phase,
                position,
                ..
            } => match phase {
                TouchPhase::Start => Some(PointerAction::Down {
                    id: pointer_id,
                    pos: position,
                }),
                TouchPhase::Move => Some(PointerAction::Move {
                    id: pointer_id,
                    pos: position,
                }),
                TouchPhase::End => Some(PointerAction::Up {
                    id: pointer_id,
                    pos: position,
                }),
                TouchPhase::Cancel => Some(PointerAction::Cancel { id: pointer_id }),
            },
            InputEventKind::Pen {
                pointer_id,
                phase,
                position,
                ..
            } => match phase {
                PenPhase::Down => Some(PointerAction::Down {
                    id: pointer_id,
                    pos: position,
                }),
                PenPhase::Move => Some(PointerAction::Move {
                    id: pointer_id,
                    pos: position,
                }),
                PenPhase::Up => Some(PointerAction::Up {
                    id: pointer_id,
                    pos: position,
                }),
                PenPhase::Cancel => Some(PointerAction::Cancel { id: pointer_id }),
                PenPhase::Hover => None,
            },
            InputEventKind::Keyboard { .. }
            | InputEventKind::Gamepad { .. }
            | InputEventKind::Scroll { .. } => None,
        }
    }

    fn init_two_finger_baseline(&mut self) {
        if self.active.len() >= 2 {
            let delta = self.active[1].pos - self.active[0].pos;
            self.prev_span = delta.length();
            self.prev_angle = delta.y.atan2(delta.x);
        }
    }

    fn process_two_finger_move(&mut self, out: &mut Vec<Gesture>) {
        let p0 = self.active[0].pos;
        let p1 = self.active[1].pos;
        let center = (p0 + p1) * 0.5;
        let vec = p1 - p0;
        let span = vec.length();
        let angle = vec.y.atan2(vec.x);

        if self.prev_span >= self.config.pinch_min_distance_px
            && span >= self.config.pinch_min_distance_px
        {
            let scale = span / self.prev_span;
            if (scale - 1.0).abs() > 1e-4 {
                out.push(Gesture::PinchToZoom { scale, center });
            }
        }

        let angle_delta = wrap_angle_pi(angle - self.prev_angle);
        if angle_delta.abs() > 1e-4
            && self.prev_span >= self.config.pinch_min_distance_px
            && span >= self.config.pinch_min_distance_px
        {
            out.push(Gesture::Rotate {
                angle_rad: angle_delta,
                center,
            });
        }

        self.prev_span = span;
        self.prev_angle = angle;
    }

    #[inline]
    fn classify_swipe(velocity: Vec2) -> SwipeDirection {
        if velocity.x.abs() >= velocity.y.abs() {
            if velocity.x >= 0.0 {
                SwipeDirection::Right
            } else {
                SwipeDirection::Left
            }
        } else if velocity.y >= 0.0 {
            SwipeDirection::Down
        } else {
            SwipeDirection::Up
        }
    }
}

#[inline]
fn wrap_angle_pi(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= 2.0 * PI;
    }
    while angle < -PI {
        angle += 2.0 * PI;
    }
    angle
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::Modifiers;
    use core::f32::consts::FRAC_PI_2;

    fn ptr_down(ts: u64, id: PointerId, pos: Vec2) -> InputEvent {
        InputEvent::pointer(
            ts,
            id,
            PointerPhase::Down,
            pos,
            Some(PointerButton::Primary),
            Modifiers::NONE,
        )
    }

    fn ptr_move(ts: u64, id: PointerId, pos: Vec2) -> InputEvent {
        InputEvent::pointer(ts, id, PointerPhase::Move, pos, None, Modifiers::NONE)
    }

    fn ptr_up(ts: u64, id: PointerId, pos: Vec2) -> InputEvent {
        InputEvent::pointer(
            ts,
            id,
            PointerPhase::Up,
            pos,
            Some(PointerButton::Primary),
            Modifiers::NONE,
        )
    }

    #[test]
    fn tap_and_double_tap_recognition() {
        let mut rec = GestureRecognizer::new();
        let pos = Vec2::new(100.0, 200.0);

        assert!(rec.feed(&ptr_down(0, 1, pos)).is_empty());
        let g1 = rec.feed(&ptr_up(40_000, 1, Vec2::new(102.0, 201.0)));
        assert_eq!(
            g1,
            vec![Gesture::Tap {
                position: Vec2::new(102.0, 201.0)
            }]
        );

        assert!(rec.feed(&ptr_down(150_000, 1, pos)).is_empty());
        let g2 = rec.feed(&ptr_up(190_000, 1, pos));
        assert_eq!(g2, vec![Gesture::DoubleTap { position: pos }]);

        // A third tap immediately after resets as a fresh Tap (not another DoubleTap).
        assert!(rec.feed(&ptr_down(250_000, 1, pos)).is_empty());
        let g3 = rec.feed(&ptr_up(280_000, 1, pos));
        assert_eq!(g3, vec![Gesture::Tap { position: pos }]);
    }

    #[test]
    fn long_press_via_tick_and_release() {
        let mut rec = GestureRecognizer::new();
        let pos = Vec2::new(50.0, 60.0);

        assert!(rec.feed(&ptr_down(1_000, 1, pos)).is_empty());
        assert!(rec.tick(400_000).is_empty());
        let fired = rec.tick(505_000);
        assert_eq!(fired, vec![Gesture::LongPress { position: pos }]);

        // Releasing after LongPress must not emit a duplicate LongPress or Tap.
        assert!(rec.feed(&ptr_up(550_000, 1, pos)).is_empty());

        // Also works without explicit tick if held past threshold before release.
        assert!(rec.feed(&ptr_down(1_000_000, 1, pos)).is_empty());
        let on_up = rec.feed(&ptr_up(1_600_000, 1, pos));
        assert_eq!(on_up, vec![Gesture::LongPress { position: pos }]);
    }

    #[test]
    fn pan_and_swipe_with_velocity_tracking() {
        let mut rec = GestureRecognizer::new();

        rec.feed(&ptr_down(0, 1, Vec2::new(0.0, 0.0)));
        // Move slowly first past slop, then fast rightwards at 1000 px/s.
        let mut pan_events = Vec::new();
        for step in 1..=6 {
            let t = step * 10_000; // 10 ms per step
            let x = (step as f32) * 15.0; // 15 px per 10 ms = 1500 px/s
            pan_events.extend(rec.feed(&ptr_move(t, 1, Vec2::new(x, 0.0))));
        }

        assert!(!pan_events.is_empty());
        for g in &pan_events {
            match *g {
                Gesture::Pan { delta, velocity } => {
                    assert!(delta.x > 0.0);
                    assert!(velocity.x > 1000.0);
                }
                other => panic!("expected Pan, got {other:?}"),
            }
        }

        let up_events = rec.feed(&ptr_up(70_000, 1, Vec2::new(105.0, 0.0)));
        let swipe = up_events
            .iter()
            .find(|g| matches!(g, Gesture::Swipe { .. }))
            .expect("expected Swipe on fast release");
        match *swipe {
            Gesture::Swipe {
                direction,
                velocity,
            } => {
                assert_eq!(direction, SwipeDirection::Right);
                assert!((velocity.x - 1500.0).abs() < 50.0, "vel={velocity:?}");
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn pinch_to_zoom_and_rotate_two_fingers() {
        let mut rec = GestureRecognizer::new();

        // Touch 1 at (100, 100), Touch 2 at (200, 100): center = (150, 100), span = 100, angle = 0
        rec.feed(&InputEvent::touch(
            0,
            1,
            TouchPhase::Start,
            Vec2::new(100.0, 100.0),
            1.0,
        ));
        rec.feed(&InputEvent::touch(
            0,
            2,
            TouchPhase::Start,
            Vec2::new(200.0, 100.0),
            1.0,
        ));

        // Expand symmetrically to span = 200 (scale = 2.0) around center (150, 100).
        let pinch_out = rec.feed(&InputEvent::touch(
            16_000,
            1,
            TouchPhase::Move,
            Vec2::new(50.0, 100.0),
            1.0,
        ));
        let pinch_out_2 = rec.feed(&InputEvent::touch(
            16_000,
            2,
            TouchPhase::Move,
            Vec2::new(250.0, 100.0),
            1.0,
        ));
        let mut combined_scale = 1.0_f32;
        for g in pinch_out.iter().chain(pinch_out_2.iter()) {
            if let Gesture::PinchToZoom { scale, center } = *g {
                combined_scale *= scale;
                assert!((center.y - 100.0).abs() < 1e-4);
            }
        }
        assert!((combined_scale - 2.0).abs() < 1e-3, "scale={combined_scale}");

        // Rotate 90 degrees counter-clockwise (in screen coords: p1=(150, 0), p2=(150, 200)).
        let r1 = rec.feed(&InputEvent::touch(
            32_000,
            1,
            TouchPhase::Move,
            Vec2::new(150.0, 0.0),
            1.0,
        ));
        let r2 = rec.feed(&InputEvent::touch(
            32_000,
            2,
            TouchPhase::Move,
            Vec2::new(150.0, 200.0),
            1.0,
        ));
        let total_angle: f32 = r1
            .iter()
            .chain(r2.iter())
            .filter_map(|g| match *g {
                Gesture::Rotate { angle_rad, .. } => Some(angle_rad),
                _ => None,
            })
            .sum();
        assert!(
            (total_angle - FRAC_PI_2).abs() < 1e-3,
            "angle={total_angle}"
        );

        // Lifting both fingers must not emit a spurious Tap.
        assert!(
            rec.feed(&InputEvent::touch(
                48_000,
                1,
                TouchPhase::End,
                Vec2::new(150.0, 0.0),
                0.0
            ))
            .is_empty()
        );
        assert!(
            rec.feed(&InputEvent::touch(
                48_000,
                2,
                TouchPhase::End,
                Vec2::new(150.0, 200.0),
                0.0
            ))
            .is_empty()
        );
    }

    #[test]
    fn velocity_tracker_and_inertia_decay() {
        let mut tracker = VelocityTracker::new();
        // Constant motion: +200 px/s in X, -100 px/s in Y over 50 ms.
        for i in 0..=5 {
            let t = i * 10_000;
            let dt = (t as f32) * 1e-6;
            tracker.add_sample(t, Vec2::new(200.0 * dt, -100.0 * dt));
        }
        let vel = tracker.velocity();
        assert!((vel.x - 200.0).abs() < 1e-2, "vel={vel:?}");
        assert!((vel.y + 100.0).abs() < 1e-2, "vel={vel:?}");

        let (delta, next_v) = VelocityTracker::step_inertia(vel, 5.0, 0.1);
        assert!(delta.x > 0.0 && delta.y < 0.0);
        assert!(next_v.length() < vel.length());
    }
}
