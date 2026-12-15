//! Decoupled native compositor thread with lock-free bounded command submission and 120Hz frame pacing.

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::error::PlatformError;

#[repr(align(64))]
struct CachePadded<T>(T);

struct Slot<T> {
    seq: AtomicUsize,
    data: UnsafeCell<MaybeUninit<T>>,
}

/// Lock-free bounded MPMC ring buffer (Vyukov queue) for zero-mutex command submission.
pub struct BoundedQueue<T> {
    buffer: Box<[Slot<T>]>,
    mask: usize,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
}

// SAFETY: Slots are synchronized via per-slot `seq` acquire/release transitions.
unsafe impl<T: Send> Send for BoundedQueue<T> {}
unsafe impl<T: Send> Sync for BoundedQueue<T> {}

impl<T> BoundedQueue<T> {
    /// Creates a lock-free bounded ring buffer with capacity rounded up to a power of two.
    pub fn with_capacity(min_capacity: usize) -> Self {
        let cap = min_capacity.max(2).next_power_of_two();
        let buffer: Vec<Slot<T>> = (0..cap)
            .map(|i| Slot {
                seq: AtomicUsize::new(i),
                data: UnsafeCell::new(MaybeUninit::uninit()),
            })
            .collect();

        Self {
            buffer: buffer.into_boxed_slice(),
            mask: cap - 1,
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// Attempts to enqueue `value` without blocking or allocating. Returns `Err(value)` if full.
    pub fn try_push(&self, value: T) -> Result<(), T> {
        let mut pos = self.head.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.buffer[pos & self.mask];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq as isize - pos as isize;
            if diff == 0 {
                match self.head.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe {
                            (*slot.data.get()).write(value);
                        }
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return Err(value);
            } else {
                pos = self.head.0.load(Ordering::Relaxed);
            }
        }
    }

    /// Attempts to dequeue an item without blocking.
    pub fn try_pop(&self) -> Option<T> {
        let mut pos = self.tail.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.buffer[pos & self.mask];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq as isize - (pos.wrapping_add(1)) as isize;
            if diff == 0 {
                match self.tail.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let value = unsafe { (*slot.data.get()).assume_init_read() };
                        slot.seq
                            .store(pos.wrapping_add(self.mask + 1), Ordering::Release);
                        return Some(value);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.tail.0.load(Ordering::Relaxed);
            }
        }
    }
}

impl<T> Drop for BoundedQueue<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

enum CompositorJob {
    Bytes(Vec<u8>),
    Closure(Box<dyn FnOnce() + Send + 'static>),
}

/// Configuration for [`CompositorThread`].
#[derive(Debug, Clone)]
pub struct CompositorConfig {
    /// Target compositor frame rate in Hz (default: `120.0`).
    pub target_hz: f64,
    /// Minimum capacity of the lock-free job queue (rounded up to power of two; default: `1024`).
    pub queue_capacity: usize,
    /// Number of pre-allocated reusable byte buffers for zero-alloc `submit_bytes` (default: `128`).
    pub byte_pool_slots: usize,
    /// Initial capacity in bytes of each pooled command buffer (default: `4096`).
    pub byte_slot_capacity: usize,
    /// Maximum clamped `dt_sec` passed to the tick callback (default: `0.1`).
    pub max_dt_sec: f32,
    /// Final spin-wait window before frame deadline in microseconds (default: `450`).
    pub spin_threshold_us: u64,
    /// Optional OS thread name.
    pub thread_name: String,
}

impl Default for CompositorConfig {
    fn default() -> Self {
        Self {
            target_hz: 120.0,
            queue_capacity: 1024,
            byte_pool_slots: 128,
            byte_slot_capacity: 4096,
            max_dt_sec: 0.1,
            spin_threshold_us: 450,
            thread_name: String::from("morphcore-compositor"),
        }
    }
}

struct SharedState {
    stop: AtomicBool,
    running: AtomicBool,
    frame_count: AtomicU64,
    jobs: BoundedQueue<CompositorJob>,
    free_byte_buffers: BoundedQueue<Vec<u8>>,
    #[cfg(windows)]
    stop_event: WinHandle,
}

#[cfg(windows)]
struct WinHandle(windows::Win32::Foundation::HANDLE);

#[cfg(windows)]
unsafe impl Send for WinHandle {}
#[cfg(windows)]
unsafe impl Sync for WinHandle {}

#[cfg(windows)]
impl Drop for WinHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            let _ = unsafe { windows::Win32::Foundation::CloseHandle(self.0) };
        }
    }
}

#[cfg(windows)]
struct FramePacer {
    timer: Option<WinHandle>,
}

#[cfg(windows)]
impl FramePacer {
    fn new() -> Self {
        use windows::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, TIMER_ALL_ACCESS,
        };
        let timer = unsafe {
            CreateWaitableTimerExW(
                None,
                None,
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS.0,
            )
        }
        .ok()
        .map(WinHandle);
        Self { timer }
    }

    fn wait_until(&self, deadline: Instant, spin_threshold: Duration, shared: &SharedState) {
        use windows::Win32::Foundation::WAIT_OBJECT_0;
        use windows::Win32::System::Threading::{
            INFINITE, SetWaitableTimer, WaitForMultipleObjects,
        };

        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let remaining = deadline - now;
        if remaining > spin_threshold {
            let sleep_dur = remaining - spin_threshold;
            if let Some(timer) = &self.timer {
                let due_100ns = -((sleep_dur.as_nanos() / 100) as i64).max(1);
                if unsafe { SetWaitableTimer(timer.0, &due_100ns, 0, None, None, false) }.is_ok() {
                    let handles = [shared.stop_event.0, timer.0];
                    let res = unsafe { WaitForMultipleObjects(&handles, false, INFINITE) };
                    if res == WAIT_OBJECT_0 {
                        return;
                    }
                }
            } else {
                thread::sleep(sleep_dur);
            }
        }

        while !shared.stop.load(Ordering::Relaxed) && Instant::now() < deadline {
            spin_loop();
        }
    }
}

#[cfg(not(windows))]
struct FramePacer;

#[cfg(not(windows))]
impl FramePacer {
    fn new() -> Self {
        Self
    }

    fn wait_until(&self, deadline: Instant, spin_threshold: Duration, shared: &SharedState) {
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let remaining = deadline - now;
        if remaining > spin_threshold {
            thread::sleep(remaining - spin_threshold);
        }
        while !shared.stop.load(Ordering::Relaxed) && Instant::now() < deadline {
            spin_loop();
        }
    }
}

/// Dedicated native compositor thread decoupled from Python/UI caller threads.
///
/// Drains lock-free bounded command byte slices and closures before invoking the frame tick
/// callback `(dt_sec, frame_index)` at the configured refresh rate (default 120Hz), and shuts
/// down cleanly on [`Drop`].
pub struct CompositorThread {
    target_hz: f64,
    shared: Arc<SharedState>,
    handle: Option<JoinHandle<()>>,
}

impl CompositorThread {
    /// Spawns a decoupled compositor thread invoking `on_tick(dt_sec, frame_index)` at `config.target_hz`.
    pub fn spawn<F>(config: CompositorConfig, on_tick: F) -> Result<Self, PlatformError>
    where
        F: FnMut(f32, u64) + Send + 'static,
    {
        Self::spawn_with_commands(config, |_| {}, on_tick)
    }

    /// Spawns a decoupled compositor thread with both a batched command slice handler `on_commands(&[u8])`
    /// and a frame tick callback `on_tick(dt_sec, frame_index)`.
    pub fn spawn_with_commands<C, F>(
        config: CompositorConfig,
        mut on_commands: C,
        mut on_tick: F,
    ) -> Result<Self, PlatformError>
    where
        C: FnMut(&[u8]) + Send + 'static,
        F: FnMut(f32, u64) + Send + 'static,
    {
        if !config.target_hz.is_finite() || config.target_hz <= 0.0 {
            return Err(PlatformError::InvalidConfig(format!(
                "target_hz must be finite and > 0, got {}",
                config.target_hz
            )));
        }

        let pool_slots = config.byte_pool_slots.max(2);
        let queue_cap = config.queue_capacity.max(pool_slots * 2);
        let free_byte_buffers = BoundedQueue::with_capacity(pool_slots);
        for _ in 0..pool_slots {
            let _ = free_byte_buffers.try_push(Vec::with_capacity(config.byte_slot_capacity));
        }

        #[cfg(windows)]
        let stop_event = {
            use windows::Win32::System::Threading::CreateEventW;
            let ev = unsafe { CreateEventW(None, true, false, None) }
                .map_err(|e| PlatformError::Win32(e.to_string()))?;
            WinHandle(ev)
        };

        let shared = Arc::new(SharedState {
            stop: AtomicBool::new(false),
            running: AtomicBool::new(true),
            frame_count: AtomicU64::new(0),
            jobs: BoundedQueue::with_capacity(queue_cap),
            free_byte_buffers,
            #[cfg(windows)]
            stop_event,
        });

        let thread_shared = Arc::clone(&shared);
        let target_hz = config.target_hz;
        let period = Duration::from_secs_f64(1.0 / target_hz);
        let spin_threshold = Duration::from_micros(config.spin_threshold_us);
        let max_dt_sec = if config.max_dt_sec.is_finite() && config.max_dt_sec > 0.0 {
            config.max_dt_sec
        } else {
            0.1
        };

        let builder = thread::Builder::new().name(config.thread_name);
        let handle = builder
            .spawn(move || {
                let pacer = FramePacer::new();
                let mut frame_index: u64 = 0;
                let mut last_tick = Instant::now();
                let mut next_deadline = last_tick + period;

                while !thread_shared.stop.load(Ordering::Acquire) {
                    while let Some(job) = thread_shared.jobs.try_pop() {
                        match job {
                            CompositorJob::Bytes(mut buf) => {
                                on_commands(&buf);
                                buf.clear();
                                let _ = thread_shared.free_byte_buffers.try_push(buf);
                            }
                            CompositorJob::Closure(f) => f(),
                        }
                    }

                    if thread_shared.stop.load(Ordering::Acquire) {
                        break;
                    }

                    let now = Instant::now();
                    let dt_sec = if frame_index == 0 {
                        period.as_secs_f32()
                    } else {
                        now.duration_since(last_tick)
                            .as_secs_f32()
                            .min(max_dt_sec)
                    };
                    last_tick = now;

                    on_tick(dt_sec, frame_index);
                    frame_index = frame_index.wrapping_add(1);
                    thread_shared.frame_count.fetch_add(1, Ordering::Release);

                    if thread_shared.stop.load(Ordering::Acquire) {
                        break;
                    }

                    let after_tick = Instant::now();
                    if after_tick >= next_deadline {
                        next_deadline = after_tick + period;
                    } else {
                        pacer.wait_until(next_deadline, spin_threshold, &thread_shared);
                        next_deadline += period;
                    }
                }

                // Drain any remaining jobs before exiting cleanly.
                while let Some(job) = thread_shared.jobs.try_pop() {
                    if let CompositorJob::Bytes(mut buf) = job {
                        buf.clear();
                        let _ = thread_shared.free_byte_buffers.try_push(buf);
                    }
                }
                thread_shared.running.store(false, Ordering::Release);
            })
            .map_err(|e| PlatformError::CompositorStopped(e.to_string()))?;

        Ok(Self {
            target_hz,
            shared,
            handle: Some(handle),
        })
    }

    /// Submits a batched command byte slice to the compositor thread without blocking.
    ///
    /// Uses pre-allocated pooled buffers so steady-state submission performs zero heap allocations.
    pub fn submit_bytes(&self, bytes: &[u8]) -> Result<(), PlatformError> {
        if self.shared.stop.load(Ordering::Acquire) || !self.shared.running.load(Ordering::Acquire) {
            return Err(PlatformError::CompositorStopped(String::from(
                "cannot submit bytes after shutdown",
            )));
        }

        let mut buf = self
            .shared
            .free_byte_buffers
            .try_pop()
            .ok_or(PlatformError::QueueFull)?;
        buf.clear();
        buf.extend_from_slice(bytes);

        match self.shared.jobs.try_push(CompositorJob::Bytes(buf)) {
            Ok(()) => Ok(()),
            Err(CompositorJob::Bytes(mut returned)) => {
                returned.clear();
                let _ = self.shared.free_byte_buffers.try_push(returned);
                Err(PlatformError::QueueFull)
            }
            Err(CompositorJob::Closure(_)) => unreachable!(),
        }
    }

    /// Submits a closure to execute on the compositor thread before the next frame tick.
    pub fn submit_closure<F>(&self, f: F) -> Result<(), PlatformError>
    where
        F: FnOnce() + Send + 'static,
    {
        if self.shared.stop.load(Ordering::Acquire) || !self.shared.running.load(Ordering::Acquire) {
            return Err(PlatformError::CompositorStopped(String::from(
                "cannot submit closure after shutdown",
            )));
        }

        self.shared
            .jobs
            .try_push(CompositorJob::Closure(Box::new(f)))
            .map_err(|_| PlatformError::QueueFull)
    }

    /// Configured target refresh rate in Hz.
    #[inline]
    pub fn target_hz(&self) -> f64 {
        self.target_hz
    }

    /// Number of completed frame ticks since thread startup.
    #[inline]
    pub fn frame_count(&self) -> u64 {
        self.shared.frame_count.load(Ordering::Acquire)
    }

    /// Returns `true` while the compositor thread is active.
    #[inline]
    pub fn is_running(&self) -> bool {
        self.shared.running.load(Ordering::Acquire)
    }

    /// Signals the compositor thread to stop and joins it cleanly.
    pub fn shutdown(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        #[cfg(windows)]
        {
            let _ = unsafe { windows::Win32::System::Threading::SetEvent(self.shared.stop_event.0) };
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.shared.running.store(false, Ordering::Release);
    }
}

impl Drop for CompositorThread {
    fn drop(&mut self) {
        self.shutdown();
    }
}
