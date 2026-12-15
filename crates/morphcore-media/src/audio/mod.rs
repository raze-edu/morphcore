//! Low-latency lock-free `cpal` audio engine, SFX mixing, spatial pan, envelopes & master A/V clock.

use std::cell::UnsafeCell;
use std::f32::consts::{FRAC_PI_4, PI, TAU};
use std::fmt;
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

/// Maximum simultaneous SFX voices mixed in the real-time audio graph (zero-alloc fixed pool).
pub const MAX_VOICES: usize = 32;
/// Maximum pre-registered SFX clips stored in the real-time audio thread's fixed table.
pub const MAX_SFX_SLOTS: usize = 128;
/// Default audio sample rate (48 kHz).
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Default A/V synchronization tolerance (`5 ms` = `5_000 us`).
pub const MAX_AV_DRIFT_US: i64 = 5_000;

/// Errors returned by [`AudioEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    NoOutputDevice,
    StreamBuildFailed(String),
    StreamPlayFailed(String),
    Io(String),
    InvalidWav(String),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoOutputDevice => write!(f, "no audio output device available"),
            Self::StreamBuildFailed(msg) => write!(f, "failed to build cpal output stream: {msg}"),
            Self::StreamPlayFailed(msg) => write!(f, "failed to start cpal output stream: {msg}"),
            Self::Io(msg) => write!(f, "audio I/O error: {msg}"),
            Self::InvalidWav(msg) => write!(f, "invalid WAV audio: {msg}"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Active audio output backend mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioBackendKind {
    CpalHardware,
    HeadlessVirtual,
}

/// Lock-free Single-Producer / Single-Consumer (SPSC) bounded ring buffer.
///
/// Uses `Acquire`/`Release` atomic head and tail indices over a pre-allocated
/// power-of-two buffer so the real-time audio thread never locks or allocates.
pub struct SpscRingBuffer<T> {
    mask: usize,
    storage: Box<[UnsafeCell<MaybeUninit<T>>]>,
    head: AtomicUsize, // written by consumer
    tail: AtomicUsize, // written by producer
}

// SAFETY: SPSC protocol guarantees only one thread writes `tail` and reads/writes
// slots up to `tail`, while only one consumer thread writes `head` and reads/drops
// slots up to `head`.
unsafe impl<T: Send> Send for SpscRingBuffer<T> {}
unsafe impl<T: Send> Sync for SpscRingBuffer<T> {}

impl<T> SpscRingBuffer<T> {
    /// Allocate a new ring buffer with capacity rounded up to a power of two.
    pub fn with_capacity(min_capacity: usize) -> Self {
        let cap = min_capacity.max(2).next_power_of_two();
        let mut storage = Vec::with_capacity(cap);
        for _ in 0..cap {
            storage.push(UnsafeCell::new(MaybeUninit::uninit()));
        }
        Self {
            mask: cap - 1,
            storage: storage.into_boxed_slice(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    /// Maximum usable capacity (`pow2 - 1` slots).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.mask
    }

    /// Approximate number of elements currently queued.
    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    /// Returns `true` when the ring buffer is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Push one item without blocking or allocating; returns `Err(item)` if full.
    ///
    /// # Safety contract (logical SPSC)
    /// Must only be called from the single producer thread.
    pub fn try_push(&self, item: T) -> Result<(), T> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.mask {
            return Err(item);
        }
        let idx = tail & self.mask;
        // SAFETY: `idx` is exclusively owned by producer while `tail - head < mask`.
        unsafe {
            (*self.storage[idx].get()).write(item);
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pop one item without blocking or allocating; returns `None` if empty.
    ///
    /// # Safety contract (logical SPSC)
    /// Must only be called from the single consumer thread.
    pub fn try_pop(&self) -> Option<T> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.mask;
        // SAFETY: `idx` was initialized by producer before `tail` Release store.
        let val = unsafe { (*self.storage[idx].get()).assume_init_read() };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

impl<T> Drop for SpscRingBuffer<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

/// Synchronization action computed by [`AvClock::sync_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AvSyncAction {
    /// Video frame is aligned within tolerance; present immediately.
    PresentNow,
    /// Video is ahead of the audio master clock by `wait_us` microseconds.
    WaitUs(u64),
    /// Video is behind the audio master clock by more than a frame; drop/catch up.
    DropFrame,
}

/// Synchronization telemetry & suggested audio rate trim for a video frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvSyncDecision {
    pub audio_clock_us: i64,
    pub video_pts_us: i64,
    /// Signed drift `video_pts_us - audio_clock_us` in microseconds.
    pub drift_us: i64,
    pub action: AvSyncAction,
    /// Subtle playback rate trim (`~0.995..=1.005`) to smoothly converge drift.
    pub suggested_audio_rate: f32,
}

/// Atomic microsecond master A/V clock driven by rendered audio frames.
pub struct AvClock {
    sample_rate: AtomicU32,
    played_frames: AtomicU64,
    base_offset_us: AtomicI64,
    clock_us: AtomicI64,
    last_video_pts_us: AtomicI64,
}

impl AvClock {
    /// Create a new master clock at `sample_rate` Hz starting at `0 us`.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate: AtomicU32::new(sample_rate.max(1)),
            played_frames: AtomicU64::new(0),
            base_offset_us: AtomicI64::new(0),
            clock_us: AtomicI64::new(0),
            last_video_pts_us: AtomicI64::new(0),
        }
    }

    /// Configured sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::Relaxed)
    }

    /// Total audio frames rendered since last reset.
    #[inline]
    pub fn played_frames(&self) -> u64 {
        self.played_frames.load(Ordering::Acquire)
    }

    /// Current master audio clock position in microseconds.
    #[inline]
    pub fn audio_clock_us(&self) -> i64 {
        self.clock_us.load(Ordering::Acquire)
    }

    /// Last observed video PTS in microseconds.
    #[inline]
    pub fn last_video_pts_us(&self) -> i64 {
        self.last_video_pts_us.load(Ordering::Acquire)
    }

    /// Reset played frame count and set base clock offset to `offset_us`.
    pub fn set_time_us(&self, offset_us: i64) {
        self.played_frames.store(0, Ordering::Release);
        self.base_offset_us.store(offset_us, Ordering::Release);
        self.clock_us.store(offset_us, Ordering::Release);
    }

    /// Reset clock back to zero.
    pub fn reset(&self) {
        self.set_time_us(0);
        self.last_video_pts_us.store(0, Ordering::Release);
    }

    /// Advance the master clock by `frames` rendered audio frames (lock-free).
    pub fn advance_frames(&self, frames: u64) -> i64 {
        let prev = self.played_frames.fetch_add(frames, Ordering::AcqRel);
        let total = prev.wrapping_add(frames);
        let sr = self.sample_rate.load(Ordering::Relaxed) as u128;
        let elapsed_us = ((total as u128) * 1_000_000u128 / sr) as i64;
        let now = self.base_offset_us.load(Ordering::Relaxed) + elapsed_us;
        self.clock_us.store(now, Ordering::Release);
        now
    }

    /// Compute signed A/V drift `video_pts_us - audio_clock_us` in microseconds.
    #[inline]
    pub fn drift_us(&self, video_pts_us: i64) -> i64 {
        self.last_video_pts_us.store(video_pts_us, Ordering::Release);
        video_pts_us - self.audio_clock_us()
    }

    /// Compute signed A/V drift in milliseconds.
    #[inline]
    pub fn drift_ms(&self, video_pts_us: i64) -> f64 {
        (self.drift_us(video_pts_us) as f64) * 1e-3
    }

    /// Returns `true` when `|video_pts_us - audio_clock_us| <= max_drift_us`.
    #[inline]
    pub fn is_in_sync(&self, video_pts_us: i64, max_drift_us: i64) -> bool {
        self.drift_us(video_pts_us).abs() <= max_drift_us
    }

    /// Evaluate synchronization for an incoming video frame and compute drift-correction rate.
    pub fn sync_step(&self, video_pts_us: i64, frame_duration_us: i64) -> AvSyncDecision {
        let audio_clock_us = self.audio_clock_us();
        self.last_video_pts_us.store(video_pts_us, Ordering::Release);
        let drift_us = video_pts_us - audio_clock_us;
        let frame_dur = frame_duration_us.max(1_000);

        let action = if drift_us > MAX_AV_DRIFT_US {
            AvSyncAction::WaitUs((drift_us - MAX_AV_DRIFT_US) as u64)
        } else if drift_us < -frame_dur.max(MAX_AV_DRIFT_US) {
            AvSyncAction::DropFrame
        } else {
            AvSyncAction::PresentNow
        };

        // Proportional micro-trim within +-0.5% to gently eliminate residual drift.
        let norm = (drift_us as f32 / 50_000.0).clamp(-1.0, 1.0);
        let suggested_audio_rate = 1.0 + norm * 0.005;

        AvSyncDecision {
            audio_clock_us,
            video_pts_us,
            drift_us,
            action,
            suggested_audio_rate,
        }
    }
}

/// Compute equal-power stereo `(left_gain, right_gain)` for `pan` in `[-1.0, 1.0]`.
///
/// - `pan = -1.0` -> `(1.0, 0.0)`
/// - `pan =  0.0` -> `(sqrt(2)/2, sqrt(2)/2)`
/// - `pan = +1.0` -> `(0.0, 1.0)`
#[inline]
pub fn equal_power_pan(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * FRAC_PI_4;
    (angle.cos(), angle.sin())
}

/// ADSR amplitude envelope for UI sound effects and synthesized tones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdsrEnvelope {
    pub attack_ms: f32,
    pub decay_ms: f32,
    pub sustain_level: f32,
    pub hold_ms: f32,
    pub release_ms: f32,
}

impl Default for AdsrEnvelope {
    fn default() -> Self {
        Self {
            attack_ms: 4.0,
            decay_ms: 25.0,
            sustain_level: 0.7,
            hold_ms: 40.0,
            release_ms: 60.0,
        }
    }
}

impl AdsrEnvelope {
    /// Evaluate envelope gain in `[0.0, 1.0]` at sample `elapsed_samples` (`(gain, finished)`).
    pub fn evaluate_at(&self, elapsed_samples: u64, sample_rate: f32) -> (f32, bool) {
        let sr = sample_rate.max(1.0);
        let t_ms = (elapsed_samples as f32) * 1000.0 / sr;
        let a = self.attack_ms.max(0.0);
        let d = self.decay_ms.max(0.0);
        let s = self.sustain_level.clamp(0.0, 1.0);
        let h = self.hold_ms.max(0.0);
        let r = self.release_ms.max(0.0);

        if t_ms < a {
            let g = if a > 0.0 { t_ms / a } else { 1.0 };
            return (g.clamp(0.0, 1.0), false);
        }
        let t_after_a = t_ms - a;
        if t_after_a < d {
            let frac = if d > 0.0 { t_after_a / d } else { 1.0 };
            return (1.0 + (s - 1.0) * frac, false);
        }
        let t_after_d = t_after_a - d;
        if t_after_d < h {
            return (s, false);
        }
        let t_after_h = t_after_d - h;
        if t_after_h < r {
            let frac = if r > 0.0 { t_after_h / r } else { 1.0 };
            return ((s * (1.0 - frac)).max(0.0), false);
        }
        (0.0, true)
    }
}

/// Linear pitch ramp envelope (`start_ratio -> end_ratio` over `ramp_ms`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchEnvelope {
    pub start_ratio: f32,
    pub end_ratio: f32,
    pub ramp_ms: f32,
}

impl PitchEnvelope {
    /// Evaluate pitch multiplier at sample `elapsed_samples`.
    #[inline]
    pub fn evaluate_at(&self, elapsed_samples: u64, sample_rate: f32) -> f32 {
        let sr = sample_rate.max(1.0);
        let t_ms = (elapsed_samples as f32) * 1000.0 / sr;
        if self.ramp_ms <= 0.0 {
            return self.end_ratio.max(0.05);
        }
        let frac = (t_ms / self.ramp_ms).clamp(0.0, 1.0);
        (self.start_ratio + (self.end_ratio - self.start_ratio) * frac).max(0.05)
    }
}

/// Opaque handle to a registered SFX sample buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SfxId(pub u32);

/// Opaque handle to a live playing or paused voice instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoiceHandle(pub u64);

/// Readback snapshot of a voice's live playback state and time-scaling parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceStateSnapshot {
    pub active: bool,
    pub paused: bool,
    pub looping: bool,
    pub position_sec: f32,
    pub natural_duration_sec: f32,
    pub target_duration_sec: f32,
    pub playback_rate: f32,
    pub preserve_pitch: bool,
}

/// Decoded mono `f32` PCM audio clip ready for lock-free registration.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Decodes a RIFF/WAVE byte buffer (8/16/24/32-bit PCM or 32-bit IEEE float) into mono `f32` PCM.
pub fn decode_wav_bytes(bytes: &[u8]) -> Result<DecodedAudio, AudioError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::InvalidWav(String::from("missing RIFF/WAVE header")));
    }

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut fmt_found = false;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(chunk_size).min(bytes.len());
        let chunk = &bytes[data_start..data_end];

        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE) stores subformat GUID first 2 bytes at offset 24
            if audio_format == 0xFFFE && chunk.len() >= 26 {
                audio_format = u16::from_le_bytes(chunk[24..26].try_into().unwrap());
            }
            fmt_found = true;
        } else if id == b"data" {
            data_slice = Some(chunk);
            break;
        }

        // RIFF chunks are word-aligned (padded to even size)
        pos = data_start.saturating_add(chunk_size + (chunk_size & 1));
    }

    if !fmt_found || channels == 0 || sample_rate == 0 {
        return Err(AudioError::InvalidWav(String::from("missing or invalid fmt chunk")));
    }
    let raw = data_slice.ok_or_else(|| AudioError::InvalidWav(String::from("missing data chunk")))?;
    let ch = channels as usize;
    let bytes_per_sample = (bits_per_sample as usize) / 8;
    if bytes_per_sample == 0 {
        return Err(AudioError::InvalidWav(String::from("zero bits_per_sample")));
    }
    let frame_bytes = ch * bytes_per_sample;
    let num_frames = raw.len() / frame_bytes;
    let mut mono = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = f * frame_bytes + c * bytes_per_sample;
            let sample = match (audio_format, bits_per_sample) {
                (1, 8) => (raw[off] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([raw[off], raw[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let v = ((raw[off] as i32)
                        | ((raw[off + 1] as i32) << 8)
                        | ((raw[off + 2] as i32) << 16))
                        << 8
                        >> 8;
                    v as f32 / 8388608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as f32
                        / 2147483648.0
                }
                (3, 32) => {
                    f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
                }
                _ => {
                    return Err(AudioError::InvalidWav(format!(
                        "unsupported WAV format={audio_format} bits={bits_per_sample}"
                    )));
                }
            };
            sum += sample;
        }
        mono.push((sum / ch as f32).clamp(-1.0, 1.0));
    }

    Ok(DecodedAudio {
        samples: mono,
        sample_rate,
    })
}

/// Loads and decodes a WAV file from disk into mono `f32` PCM.
pub fn load_wav_file(path: impl AsRef<Path>) -> Result<DecodedAudio, AudioError> {
    let bytes = std::fs::read(path.as_ref())
        .map_err(|e| AudioError::Io(format!("{}: {e}", path.as_ref().display())))?;
    decode_wav_bytes(&bytes)
}

/// Generates crisp procedural UI audio presets (`click`, `hover`, `whoosh`, `pop`, `chime`, `error`, `toggle`, `morph`).
pub fn synthesize_ui_preset(name: &str, sample_rate: u32) -> DecodedAudio {
    let sr = sample_rate.max(8_000);
    let sr_f = sr as f32;
    let key = name.trim().to_ascii_lowercase();
    let duration_sec = match key.as_str() {
        "hover" => 0.06,
        "click" | "toggle" => 0.09,
        "pop" => 0.14,
        "error" => 0.28,
        "chime" => 0.36,
        "whoosh" | "morph" | _ => 0.40,
    };
    let count = ((duration_sec * sr_f).round() as usize).max(1);
    let mut samples = Vec::with_capacity(count);
    let mut phase = 0.0f32;
    let mut lcg: u32 = 0x1357_9BDF;

    for i in 0..count {
        let t = i as f32 / sr_f;
        let u = i as f32 / count as f32;
        let env = ((u / 0.06).min(1.0)) * (1.0 - u).powf(1.25);

        let s = match key.as_str() {
            "hover" => {
                let f = 920.0 + 260.0 * u;
                phase += f / sr_f;
                (phase * TAU).sin() * env * 0.45
            }
            "click" => {
                let f = 1400.0 * (-u * 8.0).exp() + 260.0;
                phase += f / sr_f;
                let snap = (-u * 24.0).exp();
                (phase * TAU).sin() * snap * 0.75
            }
            "toggle" => {
                let f = if u < 0.45 { 520.0 } else { 780.0 };
                phase += f / sr_f;
                (phase * TAU).sin() * env * 0.6
            }
            "pop" => {
                let f = 220.0 + 420.0 * u.powf(0.5);
                phase += f / sr_f;
                (phase * TAU).sin() * (1.0 - u).powf(1.8) * 0.7
            }
            "chime" => {
                let a = (t * 523.25 * TAU).sin();
                let b = (t * 659.25 * TAU).sin() * 0.7;
                let c = (t * 783.99 * TAU).sin() * 0.5;
                (a + b + c) * 0.35 * env
            }
            "error" => {
                let f = if u < 0.5 { 240.0 } else { 185.0 };
                phase += f / sr_f;
                let tri = 2.0 * (phase.fract() - 0.5).abs() * 2.0 - 1.0;
                tri * env * 0.55
            }
            "whoosh" => {
                lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((lcg >> 9) as f32 / (u32::MAX >> 9) as f32) * 2.0 - 1.0;
                let f = 220.0 + 680.0 * (u * PI).sin();
                phase += f / sr_f;
                let body = (phase * TAU).sin() * 0.5 + noise * 0.35;
                body * (u * PI).sin() * 0.65
            }
            _ => {
                // "morph" — harmonic sweep resonant with shape interpolation
                let f = 260.0 + 380.0 * (0.5 - 0.5 * (u * PI).cos());
                phase += f / sr_f;
                let h1 = (phase * TAU).sin();
                let h2 = (phase * 2.0 * TAU).sin() * 0.35;
                (h1 + h2) * 0.55 * env
            }
        };
        samples.push(s.clamp(-1.0, 1.0));
    }

    DecodedAudio {
        samples,
        sample_rate: sr,
    }
}

/// Playback parameters for a triggered UI SFX voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SfxPlayOptions {
    pub gain: f32,
    /// Stereo pan in `[-1.0, 1.0]` (`-1.0` hard left, `0.0` center, `+1.0` hard right).
    pub pan: f32,
    /// Base pitch ratio (`1.0` = nominal speed).
    pub pitch: f32,
    pub gain_envelope: AdsrEnvelope,
    pub pitch_envelope: Option<PitchEnvelope>,
}

impl Default for SfxPlayOptions {
    fn default() -> Self {
        Self {
            gain: 1.0,
            pan: 0.0,
            pitch: 1.0,
            gain_envelope: AdsrEnvelope::default(),
            pitch_envelope: None,
        }
    }
}

#[derive(Clone)]
struct SfxClip {
    samples: Arc<[f32]>,
    sample_rate: u32,
}

enum AudioCommand {
    RegisterSfx {
        slot: usize,
        clip: SfxClip,
    },
    PlaySfx {
        slot: usize,
        opts: SfxPlayOptions,
    },
    PlayTone {
        freq_hz: f32,
        duration_ms: f32,
        opts: SfxPlayOptions,
    },
    PlaySfxControlled {
        voice_id: u64,
        slot: usize,
        target_duration_sec: Option<f32>,
        preserve_pitch: bool,
        looping: bool,
        opts: SfxPlayOptions,
    },
    UpdateVoiceDuration {
        voice_id: u64,
        remaining_duration_sec: f32,
    },
    SetVoicePaused {
        voice_id: u64,
        paused: bool,
    },
    StopVoice {
        voice_id: u64,
    },
    SeekVoice {
        voice_id: u64,
        position_sec: f32,
    },
    SetVoiceParams {
        voice_id: u64,
        gain: Option<f32>,
        pan: Option<f32>,
        rate: Option<f32>,
        looping: Option<bool>,
    },
    SetStreamGain {
        target: f32,
        ramp_ms: f32,
    },
    SetStreamPan {
        pan: f32,
    },
    SetStreamRate {
        rate: f32,
    },
    ClearStream,
}

#[derive(Clone, Copy)]
enum VoiceSource {
    Clip { slot: usize },
    Tone { freq_hz: f32, max_samples: u64 },
}

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    voice_id: u64,
    controlled: bool,
    paused: bool,
    looping: bool,
    preserve_pitch: bool,
    source: VoiceSource,
    phase: f64,
    grain_phase: f64,
    elapsed_samples: u64,
    natural_duration_sec: f32,
    target_duration_sec: f32,
    playback_rate: f32,
    opts: SfxPlayOptions,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            voice_id: 0,
            controlled: false,
            paused: false,
            looping: false,
            preserve_pitch: false,
            source: VoiceSource::Tone {
                freq_hz: 440.0,
                max_samples: 0,
            },
            phase: 0.0,
            grain_phase: 0.0,
            elapsed_samples: 0,
            natural_duration_sec: 0.0,
            target_duration_sec: 0.0,
            playback_rate: 1.0,
            opts: SfxPlayOptions::default(),
        }
    }
}

struct AtomicVoiceTelemetry {
    voice_id: AtomicU64,
    flags: AtomicU32, // bit 0=active, 1=paused, 2=looping, 3=preserve_pitch
    position_sec_bits: AtomicU32,
    natural_duration_bits: AtomicU32,
    target_duration_bits: AtomicU32,
    playback_rate_bits: AtomicU32,
}

impl AtomicVoiceTelemetry {
    fn new() -> Self {
        Self {
            voice_id: AtomicU64::new(0),
            flags: AtomicU32::new(0),
            position_sec_bits: AtomicU32::new(0.0f32.to_bits()),
            natural_duration_bits: AtomicU32::new(0.0f32.to_bits()),
            target_duration_bits: AtomicU32::new(0.0f32.to_bits()),
            playback_rate_bits: AtomicU32::new(1.0f32.to_bits()),
        }
    }

    fn store_from_voice(&self, v: &Voice, clip_sr: f32) {
        let mut f = 0u32;
        if v.active {
            f |= 1 << 0;
        }
        if v.paused {
            f |= 1 << 1;
        }
        if v.looping {
            f |= 1 << 2;
        }
        if v.preserve_pitch {
            f |= 1 << 3;
        }
        let pos_sec = if clip_sr > 0.0 {
            (v.phase as f32) / clip_sr
        } else {
            0.0
        };
        self.position_sec_bits
            .store(pos_sec.to_bits(), Ordering::Relaxed);
        self.natural_duration_bits
            .store(v.natural_duration_sec.to_bits(), Ordering::Relaxed);
        self.target_duration_bits
            .store(v.target_duration_sec.to_bits(), Ordering::Relaxed);
        self.playback_rate_bits
            .store(v.playback_rate.to_bits(), Ordering::Relaxed);
        self.flags.store(f, Ordering::Relaxed);
        self.voice_id.store(v.voice_id, Ordering::Release);
    }

    fn snapshot(&self) -> VoiceStateSnapshot {
        let f = self.flags.load(Ordering::Relaxed);
        VoiceStateSnapshot {
            active: (f & (1 << 0)) != 0,
            paused: (f & (1 << 1)) != 0,
            looping: (f & (1 << 2)) != 0,
            preserve_pitch: (f & (1 << 3)) != 0,
            position_sec: f32::from_bits(self.position_sec_bits.load(Ordering::Relaxed)),
            natural_duration_sec: f32::from_bits(
                self.natural_duration_bits.load(Ordering::Relaxed),
            ),
            target_duration_sec: f32::from_bits(self.target_duration_bits.load(Ordering::Relaxed)),
            playback_rate: f32::from_bits(self.playback_rate_bits.load(Ordering::Relaxed)),
        }
    }
}

/// Real-time audio DSP state mutated exclusively inside the audio render path
/// (either the `cpal` callback or [`AudioEngine::render_frames`] in headless mode).
struct RtGraphState {
    sample_rate: f32,
    clips: [Option<SfxClip>; MAX_SFX_SLOTS],
    voices: [Voice; MAX_VOICES],
    stream_gain: f32,
    stream_gain_target: f32,
    stream_gain_step: f32,
    stream_pan: f32,
    stream_rate: f32,
    stream_phase: f64,
    prev_stream_frame: [f32; 2],
    curr_stream_frame: [f32; 2],
    has_stream_frames: bool,
}

impl RtGraphState {
    fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate: sample_rate.max(1) as f32,
            clips: std::array::from_fn(|_| None),
            voices: [Voice::default(); MAX_VOICES],
            stream_gain: 1.0,
            stream_gain_target: 1.0,
            stream_gain_step: 0.0,
            stream_pan: 0.0,
            stream_rate: 1.0,
            stream_phase: 0.0,
            prev_stream_frame: [0.0, 0.0],
            curr_stream_frame: [0.0, 0.0],
            has_stream_frames: false,
        }
    }

    fn apply_command(&mut self, cmd: AudioCommand, stream_ring: &SpscRingBuffer<[f32; 2]>) {
        match cmd {
            AudioCommand::RegisterSfx { slot, clip } => {
                if slot < MAX_SFX_SLOTS {
                    self.clips[slot] = Some(clip);
                }
            }
            AudioCommand::PlaySfx { slot, opts } => {
                if slot < MAX_SFX_SLOTS && self.clips[slot].is_some() {
                    self.allocate_voice(VoiceSource::Clip { slot }, opts);
                }
            }
            AudioCommand::PlayTone {
                freq_hz,
                duration_ms,
                opts,
            } => {
                let max_samples =
                    ((duration_ms.max(0.0) * 0.001 * self.sample_rate).round() as u64).max(1);
                self.allocate_voice(
                    VoiceSource::Tone {
                        freq_hz: freq_hz.max(1.0),
                        max_samples,
                    },
                    opts,
                );
            }
            AudioCommand::PlaySfxControlled {
                voice_id,
                slot,
                target_duration_sec,
                preserve_pitch,
                looping,
                opts,
            } => {
                if slot < MAX_SFX_SLOTS
                    && let Some(clip) = &self.clips[slot]
                {
                    let nat_dur = (clip.samples.len() as f32 / clip.sample_rate.max(1) as f32)
                        .max(0.005);
                    let tgt_dur = target_duration_sec.unwrap_or(nat_dur).max(0.01);
                    let rate = if target_duration_sec.is_some() {
                        (nat_dur / tgt_dur).clamp(0.1, 8.0)
                    } else {
                        opts.pitch.clamp(0.1, 8.0)
                    };
                    let idx = self.allocate_voice(VoiceSource::Clip { slot }, opts);
                    let v = &mut self.voices[idx];
                    v.voice_id = voice_id;
                    v.controlled = true;
                    v.paused = false;
                    v.looping = looping;
                    v.preserve_pitch = preserve_pitch;
                    v.natural_duration_sec = nat_dur;
                    v.target_duration_sec = tgt_dur;
                    v.playback_rate = rate;
                }
            }
            AudioCommand::UpdateVoiceDuration {
                voice_id,
                remaining_duration_sec,
            } => {
                for v in &mut self.voices {
                    if v.active && v.voice_id == voice_id {
                        if let VoiceSource::Clip { slot } = v.source
                            && let Some(clip) = &self.clips[slot]
                        {
                            let sr_c = clip.sample_rate.max(1) as f32;
                            let total_sec = clip.samples.len() as f32 / sr_c;
                            let played_clip_sec = (v.phase as f32 / sr_c).clamp(0.0, total_sec);
                            let remaining_clip_sec = (total_sec - played_clip_sec).max(0.005);
                            let rem_target = remaining_duration_sec.max(0.01);
                            v.playback_rate = (remaining_clip_sec / rem_target).clamp(0.1, 8.0);
                            let elapsed_wall = v.elapsed_samples as f32 / self.sample_rate;
                            v.target_duration_sec = elapsed_wall + rem_target;
                        }
                        break;
                    }
                }
            }
            AudioCommand::SetVoicePaused { voice_id, paused } => {
                for v in &mut self.voices {
                    if v.active && v.voice_id == voice_id {
                        v.paused = paused;
                        break;
                    }
                }
            }
            AudioCommand::StopVoice { voice_id } => {
                for v in &mut self.voices {
                    if v.active && v.voice_id == voice_id {
                        v.active = false;
                        break;
                    }
                }
            }
            AudioCommand::SeekVoice {
                voice_id,
                position_sec,
            } => {
                for v in &mut self.voices {
                    if v.active && v.voice_id == voice_id {
                        if let VoiceSource::Clip { slot } = v.source
                            && let Some(clip) = &self.clips[slot]
                        {
                            let max_idx = clip.samples.len().saturating_sub(1) as f64;
                            v.phase = (position_sec.max(0.0) as f64
                                * clip.sample_rate.max(1) as f64)
                                .min(max_idx);
                        }
                        break;
                    }
                }
            }
            AudioCommand::SetVoiceParams {
                voice_id,
                gain,
                pan,
                rate,
                looping,
            } => {
                for v in &mut self.voices {
                    if v.active && v.voice_id == voice_id {
                        if let Some(g) = gain {
                            v.opts.gain = g.clamp(0.0, 4.0);
                        }
                        if let Some(p) = pan {
                            v.opts.pan = p.clamp(-1.0, 1.0);
                        }
                        if let Some(r) = rate {
                            v.playback_rate = r.clamp(0.1, 8.0);
                        }
                        if let Some(lp) = looping {
                            v.looping = lp;
                        }
                        break;
                    }
                }
            }
            AudioCommand::SetStreamGain { target, ramp_ms } => {
                let target = target.clamp(0.0, 4.0);
                self.stream_gain_target = target;
                let samples = (ramp_ms.max(0.0) * 0.001 * self.sample_rate).round();
                if samples <= 1.0 {
                    self.stream_gain = target;
                    self.stream_gain_step = 0.0;
                } else {
                    self.stream_gain_step = (target - self.stream_gain) / samples;
                }
            }
            AudioCommand::SetStreamPan { pan } => {
                self.stream_pan = pan.clamp(-1.0, 1.0);
            }
            AudioCommand::SetStreamRate { rate } => {
                self.stream_rate = rate.clamp(0.25, 4.0);
            }
            AudioCommand::ClearStream => {
                while stream_ring.try_pop().is_some() {}
                self.prev_stream_frame = [0.0, 0.0];
                self.curr_stream_frame = [0.0, 0.0];
                self.stream_phase = 0.0;
                self.has_stream_frames = false;
            }
        }
    }

    fn allocate_voice(&mut self, source: VoiceSource, opts: SfxPlayOptions) -> usize {
        let mut chosen = 0usize;
        let mut oldest_elapsed = 0u64;

        for (idx, v) in self.voices.iter().enumerate() {
            if !v.active {
                chosen = idx;
                break;
            }
            if v.elapsed_samples >= oldest_elapsed {
                oldest_elapsed = v.elapsed_samples;
                chosen = idx;
            }
        }

        self.voices[chosen] = Voice {
            active: true,
            voice_id: 0,
            controlled: false,
            paused: false,
            looping: false,
            preserve_pitch: false,
            source,
            phase: 0.0,
            grain_phase: 0.0,
            elapsed_samples: 0,
            natural_duration_sec: 0.0,
            target_duration_sec: 0.0,
            playback_rate: 1.0,
            opts,
        };
        chosen
    }

    #[inline]
    fn sample_clip_at(samples: &[f32], pos: f64) -> f32 {
        if samples.is_empty() || pos < 0.0 {
            return 0.0;
        }
        let idx = pos.floor() as usize;
        if idx >= samples.len() {
            return 0.0;
        }
        let frac = (pos - idx as f64) as f32;
        let s0 = samples[idx];
        let s1 = samples.get(idx + 1).copied().unwrap_or(0.0);
        s0 + (s1 - s0) * frac
    }

    fn sample_clip_voice(
        clip: &SfxClip,
        voice: &mut Voice,
        out_sample_rate: f32,
        pitch: f32,
    ) -> Option<f32> {
        let len = clip.samples.len();
        if len == 0 {
            return None;
        }
        let sr_ratio = clip.sample_rate as f64 / out_sample_rate as f64;
        let effective_rate = if voice.controlled {
            voice.playback_rate as f64
        } else {
            pitch as f64
        };

        if voice.phase >= len as f64 {
            if voice.looping {
                voice.phase %= len as f64;
            } else {
                return None;
            }
        }

        let mono = if !voice.preserve_pitch || (effective_rate - 1.0).abs() < 1e-3 {
            let s = Self::sample_clip_at(&clip.samples, voice.phase);
            voice.phase += sr_ratio * effective_rate;
            s
        } else {
            // Zero-allocation dual-grain 50%-overlapped Hann OLA pitch-preserving time-stretcher
            let grain_len = (0.022 * out_sample_rate as f64).max(64.0);
            let half_grain = grain_len * 0.5;
            let u0 = (voice.grain_phase / grain_len).fract();
            let u1 = ((voice.grain_phase + half_grain) / grain_len).fract();
            let w0 = 0.5 - 0.5 * (TAU * u0 as f32).cos();
            let w1 = 0.5 - 0.5 * (TAU * u1 as f32).cos();

            let off0 = (u0 - 0.5) * grain_len * sr_ratio;
            let off1 = (u1 - 0.5) * grain_len * sr_ratio;
            let p0 = (voice.phase + off0).clamp(0.0, (len - 1) as f64);
            let p1 = (voice.phase + off1).clamp(0.0, (len - 1) as f64);

            let s0 = Self::sample_clip_at(&clip.samples, p0);
            let s1 = Self::sample_clip_at(&clip.samples, p1);

            voice.grain_phase = (voice.grain_phase + 1.0) % grain_len;
            voice.phase += sr_ratio * effective_rate;
            s0 * w0 + s1 * w1
        };

        if voice.looping && voice.phase >= len as f64 {
            voice.phase %= len as f64;
        }
        Some(mono)
    }

    fn render_stereo_frame(&mut self, stream_ring: &SpscRingBuffer<[f32; 2]>) -> ([f32; 2], usize) {
        let mut left = 0.0f32;
        let mut right = 0.0f32;

        // 1. Streaming audio playback with fractional-rate resampling + gain ramp + equal-power pan
        if (self.stream_gain - self.stream_gain_target).abs() > 1e-6 && self.stream_gain_step != 0.0
        {
            self.stream_gain += self.stream_gain_step;
            if (self.stream_gain_step > 0.0 && self.stream_gain >= self.stream_gain_target)
                || (self.stream_gain_step < 0.0 && self.stream_gain <= self.stream_gain_target)
            {
                self.stream_gain = self.stream_gain_target;
                self.stream_gain_step = 0.0;
            }
        }

        if !self.has_stream_frames
            && let Some(first) = stream_ring.try_pop()
        {
            self.prev_stream_frame = first;
            self.curr_stream_frame = stream_ring.try_pop().unwrap_or(first);
            self.has_stream_frames = true;
            self.stream_phase = 0.0;
        }

        if self.has_stream_frames {
            while self.stream_phase >= 1.0 {
                self.prev_stream_frame = self.curr_stream_frame;
                if let Some(next) = stream_ring.try_pop() {
                    self.curr_stream_frame = next;
                    self.stream_phase -= 1.0;
                } else {
                    self.curr_stream_frame = [0.0, 0.0];
                    self.has_stream_frames = false;
                    self.stream_phase = 0.0;
                    break;
                }
            }
            if self.has_stream_frames {
                let frac = self.stream_phase as f32;
                let sl = self.prev_stream_frame[0]
                    + (self.curr_stream_frame[0] - self.prev_stream_frame[0]) * frac;
                let sr = self.prev_stream_frame[1]
                    + (self.curr_stream_frame[1] - self.prev_stream_frame[1]) * frac;
                let (pan_l, pan_r) = equal_power_pan(self.stream_pan);
                // Normalize center equal-power (sqrt(2)) so centered stereo unity stays at 1.0.
                let norm = std::f32::consts::SQRT_2;
                left += sl * self.stream_gain * pan_l * norm;
                right += sr * self.stream_gain * pan_r * norm;
                self.stream_phase += self.stream_rate as f64;
            }
        }

        // 2. Mix active SFX voices (equal-power pan + pitch/gain ADSR envelopes + time-scaling)
        let mut active_count = 0usize;
        for voice in self.voices.iter_mut() {
            if !voice.active {
                continue;
            }
            if voice.paused {
                active_count += 1;
                continue;
            }

            let env_gain = if voice.controlled {
                // Controlled / time-scaled voices fade smoothly at start and end of clip
                let len = match voice.source {
                    VoiceSource::Clip { slot } => self.clips[slot]
                        .as_ref()
                        .map(|c| c.samples.len().max(1) as f32)
                        .unwrap_or(1.0),
                    VoiceSource::Tone { max_samples, .. } => max_samples.max(1) as f32,
                };
                let prog = (voice.phase as f32 / len).clamp(0.0, 1.0);
                if voice.looping {
                    (prog / 0.02).min(1.0)
                } else {
                    let attack = (prog / 0.03).min(1.0);
                    let release = ((1.0 - prog) / 0.05).min(1.0);
                    attack.min(release)
                }
            } else {
                let (g, env_done) = voice
                    .opts
                    .gain_envelope
                    .evaluate_at(voice.elapsed_samples, self.sample_rate);
                if env_done {
                    voice.active = false;
                    continue;
                }
                g
            };

            let env_pitch = voice
                .opts
                .pitch_envelope
                .map(|pe| pe.evaluate_at(voice.elapsed_samples, self.sample_rate))
                .unwrap_or(1.0);
            let pitch = (voice.opts.pitch.max(0.05)) * env_pitch;

            let sample_opt = match voice.source {
                VoiceSource::Clip { slot } => {
                    if let Some(clip) = &self.clips[slot] {
                        Self::sample_clip_voice(clip, voice, self.sample_rate, pitch)
                    } else {
                        None
                    }
                }
                VoiceSource::Tone {
                    freq_hz,
                    max_samples,
                } => {
                    if voice.elapsed_samples >= max_samples {
                        None
                    } else {
                        let s = (voice.phase as f32 * TAU).sin();
                        let inc = (freq_hz as f64 * pitch as f64) / (self.sample_rate as f64);
                        voice.phase = (voice.phase + inc).fract();
                        Some(s)
                    }
                }
            };

            let Some(mono) = sample_opt else {
                voice.active = false;
                continue;
            };

            let amp = mono * voice.opts.gain * env_gain;
            let (pan_l, pan_r) = equal_power_pan(voice.opts.pan);
            left += amp * pan_l;
            right += amp * pan_r;
            voice.elapsed_samples = voice.elapsed_samples.saturating_add(1);
            active_count += 1;
        }

        (
            [left.clamp(-1.0, 1.0), right.clamp(-1.0, 1.0)],
            active_count,
        )
    }
}

struct SharedAudioEngine {
    command_ring: SpscRingBuffer<AudioCommand>,
    stream_ring: SpscRingBuffer<[f32; 2]>,
    clock: Arc<AvClock>,
    active_voices: AtomicUsize,
    voice_telemetry: [AtomicVoiceTelemetry; MAX_VOICES],
    rt_state: UnsafeCell<RtGraphState>,
}

// SAFETY: `rt_state` is only mutated inside the single audio consumer (the `cpal`
// callback when hardware mode is active, or `render_frames` in headless mode).
unsafe impl Send for SharedAudioEngine {}
unsafe impl Sync for SharedAudioEngine {}

impl SharedAudioEngine {
    fn publish_telemetry(&self, rt: &RtGraphState) {
        for (i, v) in rt.voices.iter().enumerate() {
            let clip_sr = match v.source {
                VoiceSource::Clip { slot } => rt.clips[slot]
                    .as_ref()
                    .map(|c| c.sample_rate as f32)
                    .unwrap_or(rt.sample_rate),
                VoiceSource::Tone { .. } => rt.sample_rate,
            };
            self.voice_telemetry[i].store_from_voice(v, clip_sr);
        }
    }

    fn drain_commands_only(&self) {
        // SAFETY: Called only when `backend == HeadlessVirtual` (single consumer).
        let rt = unsafe { &mut *self.rt_state.get() };
        while let Some(cmd) = self.command_ring.try_pop() {
            rt.apply_command(cmd, &self.stream_ring);
        }
        self.publish_telemetry(rt);
    }

    fn render_interleaved<T: SizedSample + FromSample<f32>>(
        &self,
        out: &mut [T],
        channels: usize,
    ) {
        let channels = channels.max(1);
        let frames = out.len() / channels;
        // SAFETY: Single-consumer audio render thread invariant.
        let rt = unsafe { &mut *self.rt_state.get() };

        while let Some(cmd) = self.command_ring.try_pop() {
            rt.apply_command(cmd, &self.stream_ring);
        }

        let mut last_active = 0usize;
        for frame_idx in 0..frames {
            let ([l, r], active) = rt.render_stereo_frame(&self.stream_ring);
            last_active = active;
            let base = frame_idx * channels;
            if channels == 1 {
                out[base] = T::from_sample(0.5 * (l + r));
            } else {
                out[base] = T::from_sample(l);
                out[base + 1] = T::from_sample(r);
                for ch in 2..channels {
                    out[base + ch] = T::from_sample(0.0f32);
                }
            }
        }

        self.publish_telemetry(rt);
        self.active_voices.store(last_active, Ordering::Release);
        self.clock.advance_frames(frames as u64);
    }
}

/// Lock-free real-time audio engine backed by `cpal` v0.18.2 with automatic headless virtual fallback.
pub struct AudioEngine {
    backend: AudioBackendKind,
    sample_rate: u32,
    channels: u16,
    shared: Arc<SharedAudioEngine>,
    retained_clips: Mutex<Vec<Arc<[f32]>>>,
    clip_durations: [AtomicU32; MAX_SFX_SLOTS],
    next_sfx_slot: AtomicUsize,
    next_voice_id: AtomicU64,
    _stream: Option<Stream>,
}

impl AudioEngine {
    /// Initialize the audio engine on the default `cpal` output device, automatically
    /// falling back to [`AudioBackendKind::HeadlessVirtual`] if no audio device exists.
    pub fn new() -> Result<Self, AudioError> {
        match Self::try_init_cpal() {
            Ok(engine) => Ok(engine),
            Err(_) => Ok(Self::new_headless(DEFAULT_SAMPLE_RATE, 2)),
        }
    }

    /// Initialize explicitly in headless virtual clock mode (zero OS audio device dependency).
    pub fn new_headless(sample_rate: u32, channels: u16) -> Self {
        let sample_rate = sample_rate.max(8_000);
        let channels = channels.max(1);
        let shared = Arc::new(SharedAudioEngine {
            command_ring: SpscRingBuffer::with_capacity(1024),
            stream_ring: SpscRingBuffer::with_capacity(65_536),
            clock: Arc::new(AvClock::new(sample_rate)),
            active_voices: AtomicUsize::new(0),
            voice_telemetry: std::array::from_fn(|_| AtomicVoiceTelemetry::new()),
            rt_state: UnsafeCell::new(RtGraphState::new(sample_rate)),
        });

        Self {
            backend: AudioBackendKind::HeadlessVirtual,
            sample_rate,
            channels,
            shared,
            retained_clips: Mutex::new(Vec::new()),
            clip_durations: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
            next_sfx_slot: AtomicUsize::new(0),
            next_voice_id: AtomicU64::new(1),
            _stream: None,
        }
    }

    fn try_init_cpal() -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or(AudioError::NoOutputDevice)?;
        let supported = device
            .default_output_config()
            .map_err(|e| AudioError::StreamBuildFailed(e.to_string()))?;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let sample_rate = config.sample_rate;
        let channels = config.channels;

        let shared = Arc::new(SharedAudioEngine {
            command_ring: SpscRingBuffer::with_capacity(1024),
            stream_ring: SpscRingBuffer::with_capacity(65_536),
            clock: Arc::new(AvClock::new(sample_rate)),
            active_voices: AtomicUsize::new(0),
            voice_telemetry: std::array::from_fn(|_| AtomicVoiceTelemetry::new()),
            rt_state: UnsafeCell::new(RtGraphState::new(sample_rate)),
        });

        let stream = build_cpal_stream(&device, &config, sample_format, Arc::clone(&shared))?;
        stream
            .play()
            .map_err(|e| AudioError::StreamPlayFailed(e.to_string()))?;

        Ok(Self {
            backend: AudioBackendKind::CpalHardware,
            sample_rate,
            channels,
            shared,
            retained_clips: Mutex::new(Vec::new()),
            clip_durations: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
            next_sfx_slot: AtomicUsize::new(0),
            next_voice_id: AtomicU64::new(1),
            _stream: Some(stream),
        })
    }

    /// Active backend kind (`CpalHardware` or `HeadlessVirtual`).
    #[inline]
    pub fn backend_kind(&self) -> AudioBackendKind {
        self.backend
    }

    /// Active output sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Active output channel count.
    #[inline]
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Borrow the master atomic [`AvClock`].
    #[inline]
    pub fn clock(&self) -> &Arc<AvClock> {
        &self.shared.clock
    }

    /// Number of currently active SFX voices in the audio graph.
    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.shared.active_voices.load(Ordering::Acquire)
    }

    /// Register a mono PCM sound effect clip for lock-free zero-alloc playback.
    ///
    /// Retains a reference on the control side so the real-time audio thread never
    /// performs heap deallocations.
    pub fn register_sfx(&self, mono_samples: Vec<f32>, sample_rate: u32) -> Option<SfxId> {
        let slot = self.next_sfx_slot.fetch_add(1, Ordering::AcqRel);
        if slot >= MAX_SFX_SLOTS {
            return None;
        }
        let sr = sample_rate.max(1);
        let dur_sec = mono_samples.len() as f32 / sr as f32;
        self.clip_durations[slot].store(dur_sec.to_bits(), Ordering::Release);
        let arc_samples: Arc<[f32]> = Arc::from(mono_samples);
        if let Ok(mut guard) = self.retained_clips.lock() {
            guard.push(Arc::clone(&arc_samples));
        }
        let clip = SfxClip {
            samples: arc_samples,
            sample_rate: sr,
        };
        let _ = self
            .shared
            .command_ring
            .try_push(AudioCommand::RegisterSfx { slot, clip });
        Some(SfxId(slot as u32))
    }

    /// Loads a WAV file from disk and registers it, returning `(SfxId, natural_duration_sec)`.
    pub fn register_wav_file(&self, path: impl AsRef<Path>) -> Result<(SfxId, f32), AudioError> {
        let decoded = load_wav_file(path)?;
        let dur = decoded.samples.len() as f32 / decoded.sample_rate.max(1) as f32;
        let id = self
            .register_sfx(decoded.samples, decoded.sample_rate)
            .ok_or_else(|| AudioError::InvalidWav(String::from("max SFX clip slots reached")))?;
        Ok((id, dur))
    }

    /// Synthesizes and registers a built-in UI SFX preset (`click`, `hover`, `whoosh`, `pop`, `chime`, `error`, `toggle`, `morph`).
    pub fn register_preset(&self, name: &str) -> Option<(SfxId, f32)> {
        let decoded = synthesize_ui_preset(name, self.sample_rate);
        let dur = decoded.samples.len() as f32 / decoded.sample_rate.max(1) as f32;
        let id = self.register_sfx(decoded.samples, decoded.sample_rate)?;
        Some((id, dur))
    }

    /// Returns the natural duration in seconds of a registered clip.
    pub fn clip_duration_sec(&self, id: SfxId) -> Option<f32> {
        let slot = id.0 as usize;
        if slot >= MAX_SFX_SLOTS {
            return None;
        }
        let dur = f32::from_bits(self.clip_durations[slot].load(Ordering::Acquire));
        if dur > 0.0 { Some(dur) } else { None }
    }

    /// Triggers an animation-synced SFX voice automatically scaled to `target_duration_sec`.
    pub fn play_sfx_synced(
        &self,
        sfx_id: SfxId,
        target_duration_sec: f32,
        preserve_pitch: bool,
        opts: SfxPlayOptions,
    ) -> Option<VoiceHandle> {
        let voice_id = self.next_voice_id.fetch_add(1, Ordering::Relaxed);
        let ok = self
            .shared
            .command_ring
            .try_push(AudioCommand::PlaySfxControlled {
                voice_id,
                slot: sfx_id.0 as usize,
                target_duration_sec: Some(target_duration_sec.max(0.01)),
                preserve_pitch,
                looping: false,
                opts,
            })
            .is_ok();
        if ok {
            if self.backend == AudioBackendKind::HeadlessVirtual {
                self.shared.drain_commands_only();
            }
            Some(VoiceHandle(voice_id))
        } else {
            None
        }
    }

    /// Triggers a standalone controllable media clip voice (supports pause/seek/loop/rate).
    pub fn play_media_clip(
        &self,
        sfx_id: SfxId,
        looping: bool,
        preserve_pitch: bool,
        opts: SfxPlayOptions,
    ) -> Option<VoiceHandle> {
        let voice_id = self.next_voice_id.fetch_add(1, Ordering::Relaxed);
        let ok = self
            .shared
            .command_ring
            .try_push(AudioCommand::PlaySfxControlled {
                voice_id,
                slot: sfx_id.0 as usize,
                target_duration_sec: None,
                preserve_pitch,
                looping,
                opts,
            })
            .is_ok();
        if ok {
            if self.backend == AudioBackendKind::HeadlessVirtual {
                self.shared.drain_commands_only();
            }
            Some(VoiceHandle(voice_id))
        } else {
            None
        }
    }

    /// Dynamically updates a live synced voice's remaining duration so it finishes in lockstep with an animation.
    pub fn update_voice_duration(&self, handle: VoiceHandle, remaining_duration_sec: f32) -> bool {
        let ok = self
            .shared
            .command_ring
            .try_push(AudioCommand::UpdateVoiceDuration {
                voice_id: handle.0,
                remaining_duration_sec,
            })
            .is_ok();
        if ok && self.backend == AudioBackendKind::HeadlessVirtual {
            self.shared.drain_commands_only();
        }
        ok
    }

    pub fn set_voice_paused(&self, handle: VoiceHandle, paused: bool) -> bool {
        let ok = self
            .shared
            .command_ring
            .try_push(AudioCommand::SetVoicePaused {
                voice_id: handle.0,
                paused,
            })
            .is_ok();
        if ok && self.backend == AudioBackendKind::HeadlessVirtual {
            self.shared.drain_commands_only();
        }
        ok
    }

    pub fn stop_voice(&self, handle: VoiceHandle) -> bool {
        let ok = self
            .shared
            .command_ring
            .try_push(AudioCommand::StopVoice { voice_id: handle.0 })
            .is_ok();
        if ok && self.backend == AudioBackendKind::HeadlessVirtual {
            self.shared.drain_commands_only();
        }
        ok
    }

    pub fn seek_voice(&self, handle: VoiceHandle, position_sec: f32) -> bool {
        let ok = self
            .shared
            .command_ring
            .try_push(AudioCommand::SeekVoice {
                voice_id: handle.0,
                position_sec,
            })
            .is_ok();
        if ok && self.backend == AudioBackendKind::HeadlessVirtual {
            self.shared.drain_commands_only();
        }
        ok
    }

    pub fn set_voice_params(
        &self,
        handle: VoiceHandle,
        gain: Option<f32>,
        pan: Option<f32>,
        rate: Option<f32>,
        looping: Option<bool>,
    ) -> bool {
        let ok = self
            .shared
            .command_ring
            .try_push(AudioCommand::SetVoiceParams {
                voice_id: handle.0,
                gain,
                pan,
                rate,
                looping,
            })
            .is_ok();
        if ok && self.backend == AudioBackendKind::HeadlessVirtual {
            self.shared.drain_commands_only();
        }
        ok
    }

    /// Reads back the live telemetry snapshot of `handle`, if present in the voice pool.
    pub fn voice_telemetry(&self, handle: VoiceHandle) -> Option<VoiceStateSnapshot> {
        if self.backend == AudioBackendKind::HeadlessVirtual {
            self.shared.drain_commands_only();
        }
        for slot in &self.shared.voice_telemetry {
            if slot.voice_id.load(Ordering::Acquire) == handle.0 {
                return Some(slot.snapshot());
            }
        }
        None
    }

    /// Trigger a previously registered SFX clip on the lock-free voice pool.
    pub fn play_sfx(&self, sfx_id: SfxId, opts: SfxPlayOptions) -> bool {
        self.shared
            .command_ring
            .try_push(AudioCommand::PlaySfx {
                slot: sfx_id.0 as usize,
                opts,
            })
            .is_ok()
    }

    /// Trigger a synthesized procedural UI SFX tone (zero heap allocations).
    pub fn play_sfx_tone(&self, freq_hz: f32, duration_ms: f32, opts: SfxPlayOptions) -> bool {
        self.shared
            .command_ring
            .try_push(AudioCommand::PlayTone {
                freq_hz,
                duration_ms,
                opts,
            })
            .is_ok()
    }

    /// Push interleaved stereo `[L, R, L, R, ...]` PCM frames into the lock-free streaming ring buffer.
    /// Returns the number of stereo frames pushed.
    pub fn push_stream_stereo(&self, interleaved_stereo: &[f32]) -> usize {
        let mut pushed = 0usize;
        for chunk in interleaved_stereo.as_chunks::<2>().0 {
            if self
                .shared
                .stream_ring
                .try_push([chunk[0], chunk[1]])
                .is_err()
            {
                break;
            }
            pushed += 1;
        }
        pushed
    }

    /// Set streaming playback gain with optional click-free ramp in milliseconds.
    pub fn set_stream_gain(&self, target: f32, ramp_ms: f32) -> bool {
        self.shared
            .command_ring
            .try_push(AudioCommand::SetStreamGain { target, ramp_ms })
            .is_ok()
    }

    /// Set streaming stereo equal-power pan in `[-1.0, 1.0]`.
    pub fn set_stream_pan(&self, pan: f32) -> bool {
        self.shared
            .command_ring
            .try_push(AudioCommand::SetStreamPan { pan })
            .is_ok()
    }

    /// Set streaming playback resampling rate (`1.0` nominal).
    pub fn set_stream_playback_rate(&self, rate: f32) -> bool {
        self.shared
            .command_ring
            .try_push(AudioCommand::SetStreamRate { rate })
            .is_ok()
    }

    /// Clear queued streaming audio samples.
    pub fn clear_stream(&self) -> bool {
        self.shared
            .command_ring
            .try_push(AudioCommand::ClearStream)
            .is_ok()
    }

    /// Synchronize against an incoming video PTS and apply smooth drift rate correction.
    pub fn sync_with_video_pts(&self, video_pts_us: i64, frame_duration_us: i64) -> AvSyncDecision {
        let decision = self
            .shared
            .clock
            .sync_step(video_pts_us, frame_duration_us);
        let _ = self.set_stream_playback_rate(decision.suggested_audio_rate);
        decision
    }

    /// Advance the headless virtual audio graph by `num_frames` and optionally capture
    /// the interleaved stereo output.
    ///
    /// Executes the exact same lock-free DSP graph and `AvClock` advancement as the
    /// `cpal` real-time callback.
    pub fn render_frames(&self, num_frames: usize, out_stereo: Option<&mut Vec<f32>>) {
        let ch = self.channels as usize;
        if let Some(buf) = out_stereo {
            buf.resize(num_frames * ch, 0.0);
            self.shared.render_interleaved(buf.as_mut_slice(), ch);
        } else {
            let mut scratch = [0.0f32; 512];
            let max_frames_per_chunk = scratch.len() / ch.max(1);
            let mut remaining = num_frames;
            while remaining > 0 {
                let batch = remaining.min(max_frames_per_chunk);
                self.shared
                    .render_interleaved(&mut scratch[..batch * ch], ch);
                remaining -= batch;
            }
        }
    }
}

fn build_cpal_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_format: SampleFormat,
    shared: Arc<SharedAudioEngine>,
) -> Result<Stream, AudioError> {
    let channels = config.channels as usize;
    let err_fn = |_err| {};

    match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            *config,
            move |data: &mut [f32], _| shared.render_interleaved(data, channels),
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            *config,
            move |data: &mut [i16], _| shared.render_interleaved(data, channels),
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            *config,
            move |data: &mut [u16], _| shared.render_interleaved(data, channels),
            err_fn,
            None,
        ),
        SampleFormat::I32 => device.build_output_stream(
            *config,
            move |data: &mut [i32], _| shared.render_interleaved(data, channels),
            err_fn,
            None,
        ),
        other => {
            return Err(AudioError::StreamBuildFailed(format!(
                "unsupported cpal sample format: {other}"
            )));
        }
    }
    .map_err(|e| AudioError::StreamBuildFailed(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_engine_sfx_mixing_panning_and_envelopes() {
        let engine = AudioEngine::new_headless(48_000, 2);
        assert_eq!(engine.backend_kind(), AudioBackendKind::HeadlessVirtual);

        // 1. Verify equal-power stereo panning math
        let (l_left, r_left) = equal_power_pan(-1.0);
        assert!((l_left - 1.0).abs() < 1e-5 && r_left.abs() < 1e-5);
        let (l_mid, r_mid) = equal_power_pan(0.0);
        assert!((l_mid - r_mid).abs() < 1e-5);
        assert!(((l_mid * l_mid + r_mid * r_mid) - 1.0).abs() < 1e-5);
        let (l_right, r_right) = equal_power_pan(1.0);
        assert!(l_right.abs() < 1e-5 && (r_right - 1.0).abs() < 1e-5);

        // 2. Register a constant +1.0 mono SFX clip and test hard-left vs hard-right mixing
        let clip_samples = vec![1.0f32; 4800];
        let sfx = engine.register_sfx(clip_samples, 48_000).expect("slot");

        let opts_left = SfxPlayOptions {
            gain: 0.5,
            pan: -1.0,
            pitch: 1.0,
            gain_envelope: AdsrEnvelope {
                attack_ms: 0.0,
                decay_ms: 0.0,
                sustain_level: 1.0,
                hold_ms: 100.0,
                release_ms: 10.0,
            },
            pitch_envelope: None,
        };
        assert!(engine.play_sfx(sfx, opts_left));

        let mut out = Vec::new();
        engine.render_frames(480, Some(&mut out));
        assert_eq!(engine.active_voice_count(), 1);
        assert!((out[0] - 0.5).abs() < 1e-4, "left channel expected 0.5, got {}", out[0]);
        assert!(out[1].abs() < 1e-4, "right channel expected 0.0, got {}", out[1]);

        // 3. Trigger a second voice panned hard right with pitch ramp + ADSR attack/release
        let opts_right = SfxPlayOptions {
            gain: 0.4,
            pan: 1.0,
            pitch: 1.0,
            gain_envelope: AdsrEnvelope {
                attack_ms: 5.0,
                decay_ms: 10.0,
                sustain_level: 0.5,
                hold_ms: 20.0,
                release_ms: 10.0,
            },
            pitch_envelope: Some(PitchEnvelope {
                start_ratio: 0.5,
                end_ratio: 2.0,
                ramp_ms: 20.0,
            }),
        };
        assert!(engine.play_sfx_tone(440.0, 45.0, opts_right));
        engine.render_frames(480, Some(&mut out));
        assert_eq!(engine.active_voice_count(), 2);

        // Right channel now has non-zero energy from second voice while left still holds ~0.5
        let max_right = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|f| f[1].abs())
            .fold(0.0f32, f32::max);
        assert!(max_right > 0.05, "expected mixed right voice energy, got {max_right}");

        // Render past envelope durations -> all voices release cleanly to zero
        engine.render_frames(8_000, Some(&mut out));
        assert_eq!(engine.active_voice_count(), 0);
        let tail = out.last().copied().unwrap_or(1.0);
        assert!(tail.abs() < 1e-5);
    }

    #[test]
    fn audio_streaming_and_av_clock_drift_under_5ms() {
        let engine = AudioEngine::new_headless(48_000, 2);

        // Push 1 second of stereo audio (48,000 frames)
        let mut stereo = vec![0.0f32; 48_000 * 2];
        for i in 0..48_000usize {
            let s = ((i as f32 / 48_000.0) * 220.0 * TAU).sin() * 0.25;
            stereo[i * 2] = s;
            stereo[i * 2 + 1] = s;
        }
        let pushed = engine.push_stream_stereo(&stereo);
        assert_eq!(pushed, 48_000);

        let mut out = Vec::new();
        // Simulate 60fps video frames (800 audio samples per 16.667ms frame at 48kHz)
        let frame_dur_us = 1_000_000i64 / 60;
        let mut max_abs_drift_us = 0i64;
        for frame_idx in 0..60i64 {
            let video_pts_us = (frame_idx + 1) * frame_dur_us;
            engine.render_frames(800, Some(&mut out));
            assert!(out.iter().any(|&v| v.abs() > 0.05));

            let decision = engine.sync_with_video_pts(video_pts_us, frame_dur_us);
            max_abs_drift_us = max_abs_drift_us.max(decision.drift_us.abs());
            assert!(
                engine.clock().is_in_sync(video_pts_us, MAX_AV_DRIFT_US),
                "frame {frame_idx}: drift {} us exceeded 5ms",
                decision.drift_us
            );
            assert_eq!(decision.action, AvSyncAction::PresentNow);
        }

        assert!(
            max_abs_drift_us < 5_000,
            "expected max |drift| < 5000 us, got {max_abs_drift_us}"
        );
    }

    #[test]
    fn audio_engine_default_init_with_cpal_or_headless_fallback() {
        let engine = AudioEngine::new().expect("AudioEngine::new must succeed or fall back");
        assert!(engine.sample_rate() >= 8_000);
        assert!(engine.channels() >= 1);
    }

    #[test]
    fn wav_decode_and_animation_synced_time_stretching() {
        // Build an in-memory 16-bit mono 48kHz WAV (0.40s sine tone)
        let sr = 48_000u32;
        let num_samples = 19_200usize; // 0.40s
        let data_bytes = (num_samples * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // Mono
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let v = ((i as f32 / sr as f32) * 440.0 * TAU).sin() * 0.5;
            wav.extend_from_slice(&((v * 32767.0) as i16).to_le_bytes());
        }

        let decoded = decode_wav_bytes(&wav).expect("decode wav");
        assert_eq!(decoded.sample_rate, sr);
        assert_eq!(decoded.samples.len(), num_samples);

        // 1. Stretch 0.40s clip to 0.80s (with pitch preservation)
        let engine = AudioEngine::new_headless(sr, 2);
        let clip_id = engine
            .register_sfx(decoded.samples.clone(), sr)
            .expect("register");
        let h = engine
            .play_sfx_synced(clip_id, 0.80, true, SfxPlayOptions::default())
            .expect("voice");
        let snap0 = engine.voice_telemetry(h).expect("telemetry");
        assert!(snap0.active);
        assert!((snap0.playback_rate - 0.5).abs() < 0.02);

        let mut buf = Vec::new();
        // After 0.60s (28,800 frames), voice must still be active and producing audio!
        engine.render_frames(28_800, Some(&mut buf));
        assert!(buf.iter().any(|&x| x.abs() > 0.02));
        assert!(engine.voice_telemetry(h).unwrap().active);

        // After +0.25s (total 0.85s > 0.80s), voice finishes cleanly
        engine.render_frames(12_000, Some(&mut buf));
        assert!(!engine.voice_telemetry(h).unwrap().active);

        // 2. Dynamic mid-playback retiming: start 0.40s @ 1.0x, advance 0.10s, then stretch remaining 0.30s -> 0.60s!
        let h2 = engine
            .play_sfx_synced(clip_id, 0.40, false, SfxPlayOptions::default())
            .expect("voice2");
        engine.render_frames(4_800, Some(&mut buf)); // 0.10s elapsed
        assert!(engine.update_voice_duration(h2, 0.60));
        let snap_mid = engine.voice_telemetry(h2).expect("mid telemetry");
        assert!(
            (snap_mid.playback_rate - 0.5).abs() < 0.03,
            "expected ~0.5x rate after stretching 0.30s->0.60s, got {}",
            snap_mid.playback_rate
        );
        // Should still be active after +0.45s, and finished after +0.25s more
        engine.render_frames(21_600, Some(&mut buf));
        assert!(engine.voice_telemetry(h2).unwrap().active);
        engine.render_frames(12_000, Some(&mut buf));
        assert!(!engine.voice_telemetry(h2).unwrap().active);
    }
}
