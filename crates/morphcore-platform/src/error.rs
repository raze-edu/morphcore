use std::fmt;

/// Unified error type for the MorphCore platform and compositor layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlatformError {
    /// Underlying Win32 API failure with formatted system message/code.
    Win32(String),
    /// The window handle is invalid or already destroyed.
    InvalidHandle,
    /// Invalid configuration parameter (e.g. non-positive refresh rate).
    InvalidConfig(String),
    /// Bounded compositor command channel is full; caller should retry or backpressure.
    QueueFull,
    /// Compositor thread has already stopped or failed to spawn.
    CompositorStopped(String),
}

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Win32(msg) => write!(f, "Win32 platform error: {msg}"),
            Self::InvalidHandle => write!(f, "invalid or destroyed window handle"),
            Self::InvalidConfig(msg) => write!(f, "invalid platform configuration: {msg}"),
            Self::QueueFull => write!(f, "compositor command queue is full"),
            Self::CompositorStopped(msg) => write!(f, "compositor thread stopped: {msg}"),
        }
    }
}

impl std::error::Error for PlatformError {}
