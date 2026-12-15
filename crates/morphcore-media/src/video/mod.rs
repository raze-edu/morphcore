//! Windows Media Foundation hardware-accelerated NV12/P010 video decoder & 4K synthetic NV12 stream.

use std::fmt;

/// 4K UHD standard width (3840 pixels).
pub const UHD_4K_WIDTH: u32 = 3840;
/// 4K UHD standard height (2160 pixels).
pub const UHD_4K_HEIGHT: u32 = 2160;
/// Standard 60 fps frame rate.
pub const DEFAULT_FPS: u32 = 60;

/// Errors returned by [`MfVideoDecoder`] and NV12 video operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoError {
    InvalidMediaPath(String),
    FileNotFound(String),
    MediaFoundationInit(String),
    DecoderUnavailable(String),
    FormatUnsupported(String),
    DecodeFailed { hresult: i32, context: String },
    UnsupportedPlatform,
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMediaPath(msg) => write!(f, "invalid media URL/path: {msg}"),
            Self::FileNotFound(path) => write!(f, "media file not found: {path}"),
            Self::MediaFoundationInit(msg) => {
                write!(f, "Media Foundation initialization failed: {msg}")
            }
            Self::DecoderUnavailable(msg) => write!(f, "hardware/NV12 decoder unavailable: {msg}"),
            Self::FormatUnsupported(msg) => write!(f, "unsupported video format: {msg}"),
            Self::DecodeFailed { hresult, context } => {
                write!(f, "video decode failed ({context}, HRESULT=0x{hresult:08x})")
            }
            Self::UnsupportedPlatform => {
                write!(f, "Media Foundation video decoding is only supported on Windows")
            }
        }
    }
}

impl std::error::Error for VideoError {}

/// Decoded or synthesized video frame in planar Y + interleaved UV (`NV12`) layout.
///
/// Follows the ITU-R BT.709 limited-range NV12 layout (`Y` in `[16..=235]`,
/// interleaved `Cb`/`Cr` pairs in `[16..=240]` at half horizontal & vertical resolution).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nv12Frame {
    pub width: u32,
    pub height: u32,
    pub y_stride: u32,
    pub uv_stride: u32,
    pub y_plane: Vec<u8>,
    pub uv_plane: Vec<u8>,
    pub pts_us: u64,
}

impl Nv12Frame {
    /// Allocate a tightly packed `NV12` frame filled with BT.709 studio black (`Y=16, UV=128`).
    pub fn new(width: u32, height: u32) -> Self {
        let width = width.max(2);
        let height = height.max(2);
        let y_stride = width;
        let uv_stride = width.div_ceil(2) * 2;
        let uv_height = height.div_ceil(2);
        let y_plane = vec![16u8; (y_stride as usize) * (height as usize)];
        let uv_plane = vec![128u8; (uv_stride as usize) * (uv_height as usize)];
        Self {
            width,
            height,
            y_stride,
            uv_stride,
            y_plane,
            uv_plane,
            pts_us: 0,
        }
    }

    /// Allocate a tightly packed 4K UHD (`3840x2160`) NV12 frame.
    #[inline]
    pub fn new_4k() -> Self {
        Self::new(UHD_4K_WIDTH, UHD_4K_HEIGHT)
    }

    /// Resize buffers in-place only if dimensions/strides do not match.
    pub fn ensure_layout(&mut self, width: u32, height: u32, y_stride: u32, uv_stride: u32) {
        let y_len = (y_stride as usize).saturating_mul(height as usize);
        let uv_rows = height.div_ceil(2) as usize;
        let uv_len = (uv_stride as usize).saturating_mul(uv_rows);

        self.width = width;
        self.height = height;
        self.y_stride = y_stride;
        self.uv_stride = uv_stride;

        if self.y_plane.len() != y_len {
            self.y_plane.resize(y_len, 16);
        }
        if self.uv_plane.len() != uv_len {
            self.uv_plane.resize(uv_len, 128);
        }
    }

    /// Returns `true` when plane byte lengths cover `(width, height)` at the configured strides.
    #[inline]
    pub fn is_valid(&self) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let y_needed = (self.y_stride as usize).saturating_mul(self.height as usize);
        let uv_rows = self.height.div_ceil(2) as usize;
        let uv_needed = (self.uv_stride as usize).saturating_mul(uv_rows);
        self.y_stride >= self.width
            && self.uv_stride >= self.width.div_ceil(2) * 2
            && self.y_plane.len() >= y_needed
            && self.uv_plane.len() >= uv_needed
    }

    /// Presentation timestamp in seconds.
    #[inline]
    pub fn pts_seconds(&self) -> f64 {
        (self.pts_us as f64) * 1e-6
    }

    /// Sample `(Y, U, V)` at pixel `(x, y)` clamped to frame bounds.
    #[inline]
    pub fn sample_yuv(&self, x: u32, y: u32) -> (u8, u8, u8) {
        let px = x.min(self.width.saturating_sub(1)) as usize;
        let py = y.min(self.height.saturating_sub(1)) as usize;
        let y_val = self.y_plane[py * (self.y_stride as usize) + px];
        let uv_idx = (py / 2) * (self.uv_stride as usize) + (px / 2) * 2;
        let u_val = self.uv_plane[uv_idx];
        let v_val = self.uv_plane[uv_idx + 1];
        (y_val, u_val, v_val)
    }
}

/// Convert sRGB `[0..=255]` to ITU-R BT.709 limited-range `(Y, U/Cb, V/Cr)`.
#[inline]
pub fn srgb_to_bt709_nv12(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;

    let y = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
    let cb = (bf - y) / 1.8556;
    let cr = (rf - y) / 1.5748;

    let y8 = (16.0 + 219.0 * y).round().clamp(16.0, 235.0) as u8;
    let u8_ = (128.0 + 224.0 * cb).round().clamp(16.0, 240.0) as u8;
    let v8 = (128.0 + 224.0 * cr).round().clamp(16.0, 240.0) as u8;
    (y8, u8_, v8)
}

/// Convert ITU-R BT.709 limited-range `(Y, U/Cb, V/Cr)` to gamma-encoded sRGB `[0..=255]`.
#[inline]
pub fn bt709_nv12_to_srgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let yf = ((y as f32 - 16.0) / 219.0).clamp(0.0, 1.0);
    let cb = (u as f32 - 128.0) / 224.0;
    let cr = (v as f32 - 128.0) / 224.0;

    let r = (yf + 1.5748 * cr).clamp(0.0, 1.0);
    let g = (yf - 0.18732427 * cb - 0.46812427 * cr).clamp(0.0, 1.0);
    let b = (yf + 1.8556 * cb).clamp(0.0, 1.0);

    [
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    ]
}

/// Deterministic **4K (3840x2160) 60fps** animated NV12 stream generator.
///
/// Pre-allocates the Y and UV planes once and updates them in-place on every frame
/// (zero steady-state allocations), producing smooth animated plasma + BT.709 color bars
/// and a deterministic binary timecode strip using the exact [`Nv12Frame`] contract.
pub struct Synthetic4kNv12Stream {
    frame: Nv12Frame,
    fps: u32,
    frame_index: u64,
    sin_lut: [i16; 256],
    row_y_lut: Vec<u8>,
}

impl Synthetic4kNv12Stream {
    /// Create a deterministic 4K (`3840x2160`) 60fps synthetic NV12 stream.
    pub fn new_4k_60fps() -> Self {
        Self::with_dimensions(UHD_4K_WIDTH, UHD_4K_HEIGHT, DEFAULT_FPS)
    }

    /// Create a synthetic NV12 stream at a custom even resolution and frame rate.
    pub fn with_dimensions(width: u32, height: u32, fps: u32) -> Self {
        let width = (width.max(2) / 2) * 2;
        let height = (height.max(2) / 2) * 2;
        let fps = fps.max(1);
        let mut sin_lut = [0i16; 256];
        for (i, slot) in sin_lut.iter_mut().enumerate() {
            let phase = (i as f32) * std::f32::consts::TAU / 256.0;
            *slot = (phase.sin() * 127.0).round() as i16;
        }
        let row_y_lut = vec![0u8; width as usize];
        Self {
            frame: Nv12Frame::new(width, height),
            fps,
            frame_index: 0,
            sin_lut,
            row_y_lut,
        }
    }

    /// Video width in pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.frame.width
    }

    /// Video height in pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.frame.height
    }

    /// Stream frame rate (frames per second).
    #[inline]
    pub fn fps(&self) -> u32 {
        self.fps
    }

    /// Current frame index that will be generated on the next [`Self::next_frame`] call.
    #[inline]
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Borrow the pre-allocated [`Nv12Frame`] buffer without advancing.
    #[inline]
    pub fn current_frame(&self) -> &Nv12Frame {
        &self.frame
    }

    /// Generate the next frame in-place (zero allocations) and advance `frame_index`.
    pub fn next_frame(&mut self) -> &Nv12Frame {
        let idx = self.frame_index;
        self.frame_index = self.frame_index.wrapping_add(1);
        self.render_frame_in_place(idx)
    }

    /// Deterministically generate frame `frame_index` in-place (zero allocations).
    pub fn generate_frame_at(&mut self, frame_index: u64) -> &Nv12Frame {
        self.frame_index = frame_index.saturating_add(1);
        self.render_frame_in_place(frame_index)
    }

    fn render_frame_in_place(&mut self, frame_index: u64) -> &Nv12Frame {
        let w = self.frame.width as usize;
        let h = self.frame.height as usize;
        let fps = self.fps as u64;
        self.frame.pts_us = (frame_index.saturating_mul(1_000_000)) / fps;

        // 7-bar BT.709 reference palette in the bottom color-bar band:
        // White, Yellow, Cyan, Green, Magenta, Red, Blue
        const BARS: [(u8, u8, u8); 7] = [
            srgb_to_bt709_nv12_const(235, 235, 235),
            srgb_to_bt709_nv12_const(235, 235, 16),
            srgb_to_bt709_nv12_const(16, 235, 235),
            srgb_to_bt709_nv12_const(16, 235, 16),
            srgb_to_bt709_nv12_const(235, 16, 235),
            srgb_to_bt709_nv12_const(235, 16, 16),
            srgb_to_bt709_nv12_const(16, 16, 235),
        ];

        let bar_start_y = (h * 3) / 4;
        let timecode_start_y = (h * 7) / 8;
        let t_x = ((frame_index * 3) & 0xff) as usize;
        let t_y = ((frame_index * 2) & 0xff) as usize;
        let t_diag = ((frame_index * 5) & 0xff) as usize;

        // Precompute horizontal plasma component into pre-allocated scratch row.
        for x in 0..w {
            let phase_x = ((x >> 3).wrapping_add(t_x)) & 0xff;
            let wave = self.sin_lut[phase_x]; // -127..127
            self.row_y_lut[x] = (128 + (wave >> 2)) as u8;
        }

        // Fill Y plane in-place (row by row, tightly packed since y_stride == width).
        let y_stride = self.frame.y_stride as usize;
        for y in 0..h {
            let row_offset = y * y_stride;
            let y_row = &mut self.frame.y_plane[row_offset..row_offset + w];

            if y < bar_start_y {
                // Smooth animated plasma field (BT.709 limited-range Y in 24..228).
                let y_wave = self.sin_lut[((y >> 3).wrapping_add(t_y)) & 0xff];
                let diag_shift = (y >> 4).wrapping_add(t_diag);
                let y_bias = (y_wave >> 2) as i32;
                for (x, dst) in y_row.iter_mut().enumerate() {
                    let base = self.row_y_lut[x] as i32;
                    let d_wave = self.sin_lut[((x >> 4).wrapping_add(diag_shift)) & 0xff] as i32;
                    let lum = (base + y_bias + (d_wave >> 2)).clamp(20, 230) as u8;
                    *dst = lum;
                }
            } else if y < timecode_start_y {
                // Crisp 7-bar BT.709 reference band.
                for (x, dst) in y_row.iter_mut().enumerate() {
                    let bar_idx = (x * BARS.len()) / w;
                    *dst = BARS[bar_idx].0;
                }
            } else {
                // Deterministic 64-bit binary timecode strip (bit 0..63 across width).
                for (x, dst) in y_row.iter_mut().enumerate() {
                    let bit = (x * 64) / w;
                    let is_one = ((frame_index >> bit) & 1) != 0;
                    *dst = if is_one { 235 } else { 16 };
                }
            }
        }

        // Fill UV plane in-place at half resolution (width/2 x height/2 pairs).
        let uv_stride = self.frame.uv_stride as usize;
        let uv_h = h / 2;
        let uv_w = w / 2;
        let bar_start_uv_y = bar_start_y / 2;
        let timecode_start_uv_y = timecode_start_y / 2;

        for uy in 0..uv_h {
            let row_offset = uy * uv_stride;
            let uv_row = &mut self.frame.uv_plane[row_offset..row_offset + uv_w * 2];

            if uy < bar_start_uv_y {
                let v_wave = self.sin_lut[((uy >> 2).wrapping_add(t_y)) & 0xff] as i32;
                let v_val = (128 + ((v_wave * 96) >> 7)).clamp(24, 232) as u8;
                for ux in 0..uv_w {
                    let u_wave = self.sin_lut[((ux >> 2).wrapping_add(t_x)) & 0xff] as i32;
                    let u_val = (128 + ((u_wave * 96) >> 7)).clamp(24, 232) as u8;
                    let p = ux * 2;
                    uv_row[p] = u_val;
                    uv_row[p + 1] = v_val;
                }
            } else if uy < timecode_start_uv_y {
                for ux in 0..uv_w {
                    let bar_idx = (ux * BARS.len()) / uv_w;
                    let (_, u_val, v_val) = BARS[bar_idx];
                    let p = ux * 2;
                    uv_row[p] = u_val;
                    uv_row[p + 1] = v_val;
                }
            } else {
                // Neutral chroma for monochrome timecode band.
                uv_row.fill(128);
            }
        }

        &self.frame
    }
}

const fn srgb_to_bt709_nv12_const(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;
    let y = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
    let cb = (bf - y) / 1.8556;
    let cr = (rf - y) / 1.5748;

    let y_i = (16.0 + 219.0 * y + 0.5) as i32;
    let u_i = (128.0 + 224.0 * cb + 0.5) as i32;
    let v_i = (128.0 + 224.0 * cr + 0.5) as i32;

    let y_c = if y_i < 16 { 16 } else if y_i > 235 { 235 } else { y_i } as u8;
    let u_c = if u_i < 16 { 16 } else if u_i > 240 { 240 } else { u_i } as u8;
    let v_c = if v_i < 16 { 16 } else if v_i > 240 { 240 } else { v_i } as u8;
    (y_c, u_c, v_c)
}

#[cfg(windows)]
mod mf_impl {
    use std::path::Path;

    use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND, S_FALSE, S_OK};
    use windows::Win32::Media::MediaFoundation::{
        IMF2DBuffer, IMFAttributes, IMFMediaBuffer, IMFSample, IMFSourceReader, MFCreateAttributes,
        MFCreateMediaType, MFCreateSourceReaderFromURL, MFMediaType_Video, MFShutdown, MFStartup,
        MFVideoFormat_NV12, MFSTARTUP_NOSOCKET, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_SIZE,
        MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS,
        MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED, MF_SOURCE_READERF_ENDOFSTREAM,
        MF_SOURCE_READERF_ERROR, MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING,
        MF_SOURCE_READER_FIRST_VIDEO_STREAM, MF_VERSION,
    };
    use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};
    use windows::core::{HSTRING, Interface};

    use super::{Nv12Frame, VideoError};

    struct MfLifetime {
        com_initialized: bool,
        mf_started: bool,
    }

    impl MfLifetime {
        fn init() -> Result<Self, VideoError> {
            // SAFETY: Standard thread-safe COM + MediaFoundation initialization.
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            let com_initialized = hr == S_OK || hr == S_FALSE;
            if hr.is_err() && hr.0 != -2147417850i32 /* RPC_E_CHANGED_MODE */ {
                return Err(VideoError::MediaFoundationInit(format!(
                    "CoInitializeEx failed (0x{:08x})",
                    hr.0
                )));
            }

            if let Err(err) = unsafe { MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET) } {
                if com_initialized {
                    unsafe { CoUninitialize() };
                }
                return Err(VideoError::MediaFoundationInit(format!(
                    "MFStartup failed: {err}"
                )));
            }

            Ok(Self {
                com_initialized,
                mf_started: true,
            })
        }
    }

    impl Drop for MfLifetime {
        fn drop(&mut self) {
            if self.mf_started {
                // SAFETY: Paired with MFStartup in MfLifetime::init.
                let _ = unsafe { MFShutdown() };
            }
            if self.com_initialized {
                // SAFETY: Paired with CoInitializeEx returning S_OK/S_FALSE.
                unsafe { CoUninitialize() };
            }
        }
    }

    struct BufferLock2dGuard<'a>(&'a IMF2DBuffer);
    impl Drop for BufferLock2dGuard<'_> {
        fn drop(&mut self) {
            // SAFETY: Paired with successful Lock2D.
            let _ = unsafe { self.0.Unlock2D() };
        }
    }

    struct BufferLock1dGuard<'a>(&'a IMFMediaBuffer);
    impl Drop for BufferLock1dGuard<'_> {
        fn drop(&mut self) {
            // SAFETY: Paired with successful Lock.
            let _ = unsafe { self.0.Unlock() };
        }
    }

    /// Hardware-accelerated Windows Media Foundation `IMFSourceReader` NV12 video decoder.
    pub struct MfVideoDecoder {
        reader: IMFSourceReader,
        width: u32,
        height: u32,
        default_stride: i32,
        hardware_transforms: bool,
        scratch_frame: Nv12Frame,
        _mf: MfLifetime,
    }

    impl MfVideoDecoder {
        /// Probe whether Media Foundation COM + `MFStartup` initializes cleanly on this host.
        pub fn probe_runtime() -> Result<(), VideoError> {
            let _mf = MfLifetime::init()?;
            let mut attrs: Option<IMFAttributes> = None;
            // SAFETY: Creating a small IMFAttributes store verifies mfplat.dll availability.
            unsafe { MFCreateAttributes(&mut attrs, 1) }.map_err(|e| {
                VideoError::MediaFoundationInit(format!("MFCreateAttributes failed: {e}"))
            })?;
            Ok(())
        }

        /// Open a media URL or local file path with hardware transforms and `NV12` output.
        pub fn open(url_or_path: impl AsRef<str>) -> Result<Self, VideoError> {
            let source = url_or_path.as_ref().trim();
            if source.is_empty() {
                return Err(VideoError::InvalidMediaPath("empty media path".to_string()));
            }

            let is_remote_url = source.contains("://");
            if !is_remote_url && !Path::new(source).exists() {
                return Err(VideoError::FileNotFound(source.to_string()));
            }

            let mf = MfLifetime::init()?;

            let mut attrs: Option<IMFAttributes> = None;
            unsafe { MFCreateAttributes(&mut attrs, 2) }.map_err(|e| {
                VideoError::MediaFoundationInit(format!("MFCreateAttributes failed: {e}"))
            })?;
            let attrs = attrs.ok_or_else(|| {
                VideoError::MediaFoundationInit("MFCreateAttributes returned null".to_string())
            })?;

            let hardware_transforms = unsafe {
                attrs.SetUINT32(&MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1).is_ok()
            };
            unsafe {
                attrs
                    .SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)
                    .map_err(|e| VideoError::DecodeFailed {
                        hresult: e.code().0,
                        context: format!("SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING): {e}"),
                    })?;
            }

            let wide_url = HSTRING::from(source);
            let reader = unsafe { MFCreateSourceReaderFromURL(&wide_url, &attrs) }.map_err(|e| {
                let code = e.code().0;
                let file_not_found_hr = ERROR_FILE_NOT_FOUND.to_hresult().0;
                let path_not_found_hr = ERROR_PATH_NOT_FOUND.to_hresult().0;
                if code == file_not_found_hr || code == path_not_found_hr {
                    VideoError::FileNotFound(source.to_string())
                } else {
                    VideoError::DecoderUnavailable(format!(
                        "MFCreateSourceReaderFromURL failed for '{source}': {e}"
                    ))
                }
            })?;

            let stream_idx = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
            let nv12_type = unsafe { MFCreateMediaType() }.map_err(|e| VideoError::DecodeFailed {
                hresult: e.code().0,
                context: format!("MFCreateMediaType: {e}"),
            })?;
            unsafe {
                nv12_type
                    .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
                    .map_err(|e| VideoError::FormatUnsupported(format!("SetGUID major type: {e}")))?;
                nv12_type
                    .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12)
                    .map_err(|e| VideoError::FormatUnsupported(format!("SetGUID NV12 subtype: {e}")))?;
                reader
                    .SetCurrentMediaType(stream_idx, None, &nv12_type)
                    .map_err(|e| {
                        VideoError::DecoderUnavailable(format!(
                            "SetCurrentMediaType(MFVideoFormat_NV12) failed: {e}"
                        ))
                    })?;
            }

            let current_type =
                unsafe { reader.GetCurrentMediaType(stream_idx) }.map_err(|e| {
                    VideoError::DecodeFailed {
                        hresult: e.code().0,
                        context: format!("GetCurrentMediaType: {e}"),
                    }
                })?;

            let frame_size =
                unsafe { current_type.GetUINT64(&MF_MT_FRAME_SIZE) }.map_err(|e| {
                    VideoError::FormatUnsupported(format!("GetUINT64(MF_MT_FRAME_SIZE): {e}"))
                })?;
            let width = ((frame_size >> 32) & 0xffff_ffff) as u32;
            let height = (frame_size & 0xffff_ffff) as u32;
            if width == 0 || height == 0 {
                return Err(VideoError::FormatUnsupported(format!(
                    "invalid video dimensions {width}x{height}"
                )));
            }

            let default_stride = unsafe { current_type.GetUINT32(&MF_MT_DEFAULT_STRIDE) }
                .map(|s| s as i32)
                .unwrap_or(width as i32);

            Ok(Self {
                reader,
                width,
                height,
                default_stride,
                hardware_transforms,
                scratch_frame: Nv12Frame::new(width, height),
                _mf: mf,
            })
        }

        /// Decoded video width in pixels.
        #[inline]
        pub fn width(&self) -> u32 {
            self.width
        }

        /// Decoded video height in pixels.
        #[inline]
        pub fn height(&self) -> u32 {
            self.height
        }

        /// Whether `MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS` was configured on the source reader.
        #[inline]
        pub fn hardware_transforms_enabled(&self) -> bool {
            self.hardware_transforms
        }

        /// Decode the next NV12 frame into `out`, returning `Ok(false)` at end-of-stream.
        pub fn read_next_frame_into(&mut self, out: &mut Nv12Frame) -> Result<bool, VideoError> {
            let stream_idx = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

            loop {
                let mut stream_flags: u32 = 0;
                let mut timestamp_100ns: i64 = 0;
                let mut sample: Option<IMFSample> = None;

                unsafe {
                    self.reader
                        .ReadSample(
                            stream_idx,
                            0,
                            None,
                            Some(&mut stream_flags),
                            Some(&mut timestamp_100ns),
                            Some(&mut sample),
                        )
                        .map_err(|e| VideoError::DecodeFailed {
                            hresult: e.code().0,
                            context: format!("IMFSourceReader::ReadSample: {e}"),
                        })?;
                }

                if (stream_flags & (MF_SOURCE_READERF_ERROR.0 as u32)) != 0 {
                    return Err(VideoError::DecodeFailed {
                        hresult: -1,
                        context: "MF_SOURCE_READERF_ERROR flagged by ReadSample".to_string(),
                    });
                }

                if (stream_flags & (MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32)) != 0 {
                    self.refresh_media_type(stream_idx)?;
                }

                if (stream_flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)) != 0 {
                    return Ok(false);
                }

                let Some(sample) = sample else {
                    continue;
                };

                self.copy_sample_to_nv12(&sample, timestamp_100ns, out)?;
                return Ok(true);
            }
        }

        /// Decode the next NV12 frame, reusing internal scratch buffers and returning a clone on frame ready.
        pub fn next_frame(&mut self) -> Result<Option<Nv12Frame>, VideoError> {
            let mut scratch = std::mem::replace(&mut self.scratch_frame, Nv12Frame::new(2, 2));
            let res = self.read_next_frame_into(&mut scratch);
            let frame_opt = match res {
                Ok(true) => Some(scratch.clone()),
                Ok(false) => None,
                Err(err) => {
                    self.scratch_frame = scratch;
                    return Err(err);
                }
            };
            self.scratch_frame = scratch;
            Ok(frame_opt)
        }

        fn refresh_media_type(&mut self, stream_idx: u32) -> Result<(), VideoError> {
            let current_type =
                unsafe { self.reader.GetCurrentMediaType(stream_idx) }.map_err(|e| {
                    VideoError::DecodeFailed {
                        hresult: e.code().0,
                        context: format!("GetCurrentMediaType on format change: {e}"),
                    }
                })?;
            let frame_size =
                unsafe { current_type.GetUINT64(&MF_MT_FRAME_SIZE) }.map_err(|e| {
                    VideoError::FormatUnsupported(format!("MF_MT_FRAME_SIZE: {e}"))
                })?;
            self.width = ((frame_size >> 32) & 0xffff_ffff) as u32;
            self.height = (frame_size & 0xffff_ffff) as u32;
            self.default_stride = unsafe { current_type.GetUINT32(&MF_MT_DEFAULT_STRIDE) }
                .map(|s| s as i32)
                .unwrap_or(self.width as i32);
            Ok(())
        }

        fn copy_sample_to_nv12(
            &self,
            sample: &IMFSample,
            timestamp_100ns: i64,
            out: &mut Nv12Frame,
        ) -> Result<(), VideoError> {
            let w = self.width;
            let h = self.height;
            let uv_stride = w.div_ceil(2) * 2;
            out.ensure_layout(w, h, w, uv_stride);
            out.pts_us = (timestamp_100ns.max(0) as u64) / 10;

            let buf = unsafe { sample.GetBufferByIndex(0) }.map_err(|e| VideoError::DecodeFailed {
                hresult: e.code().0,
                context: format!("IMFSample::GetBufferByIndex(0): {e}"),
            })?;

            if let Ok(buf2d) = buf.cast::<IMF2DBuffer>() {
                let mut scanline0: *mut u8 = std::ptr::null_mut();
                let mut pitch: i32 = 0;
                unsafe { buf2d.Lock2D(&mut scanline0, &mut pitch) }.map_err(|e| {
                    VideoError::DecodeFailed {
                        hresult: e.code().0,
                        context: format!("IMF2DBuffer::Lock2D: {e}"),
                    }
                })?;
                let _guard = BufferLock2dGuard(&buf2d);
                if scanline0.is_null() || pitch == 0 {
                    return Err(VideoError::DecodeFailed {
                        hresult: -1,
                        context: "IMF2DBuffer::Lock2D returned null scanline or zero pitch"
                            .to_string(),
                    });
                }

                // SAFETY: Media Foundation guarantees `h` Y rows followed by `h/2` UV rows spaced by `pitch`.
                unsafe {
                    copy_strided_nv12(
                        scanline0,
                        pitch as isize,
                        w as usize,
                        h as usize,
                        &mut out.y_plane,
                        &mut out.uv_plane,
                    );
                }
                return Ok(());
            }

            let contig = unsafe { sample.ConvertToContiguousBuffer() }.map_err(|e| {
                VideoError::DecodeFailed {
                    hresult: e.code().0,
                    context: format!("IMFSample::ConvertToContiguousBuffer: {e}"),
                }
            })?;
            let mut ptr: *mut u8 = std::ptr::null_mut();
            let mut cur_len: u32 = 0;
            unsafe { contig.Lock(&mut ptr, None, Some(&mut cur_len)) }.map_err(|e| {
                VideoError::DecodeFailed {
                    hresult: e.code().0,
                    context: format!("IMFMediaBuffer::Lock: {e}"),
                }
            })?;
            let _guard = BufferLock1dGuard(&contig);

            let stride = if self.default_stride != 0 {
                self.default_stride as isize
            } else {
                w as isize
            };
            let abs_stride = stride.unsigned_abs();
            let min_needed = abs_stride * (h as usize + (h as usize).div_ceil(2));
            if ptr.is_null() || (cur_len as usize) < min_needed {
                return Err(VideoError::DecodeFailed {
                    hresult: -1,
                    context: format!(
                        "contiguous NV12 buffer too small ({cur_len} < {min_needed})"
                    ),
                });
            }

            // SAFETY: Validated buffer length >= abs_stride * (h + h/2).
            unsafe {
                copy_strided_nv12(
                    ptr,
                    stride,
                    w as usize,
                    h as usize,
                    &mut out.y_plane,
                    &mut out.uv_plane,
                );
            }
            Ok(())
        }
    }

    unsafe fn copy_strided_nv12(
        base: *const u8,
        pitch: isize,
        width: usize,
        height: usize,
        y_out: &mut [u8],
        uv_out: &mut [u8],
    ) {
        let uv_rows = height.div_ceil(2);
        let uv_width = width.div_ceil(2) * 2;

        for row in 0..height {
            let src = unsafe { base.offset(pitch * (row as isize)) };
            let dst = &mut y_out[row * width..(row + 1) * width];
            unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), width) };
        }

        let uv_base = unsafe { base.offset(pitch * (height as isize)) };
        for row in 0..uv_rows {
            let src = unsafe { uv_base.offset(pitch * (row as isize)) };
            let dst = &mut uv_out[row * uv_width..(row + 1) * uv_width];
            unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), uv_width) };
        }
    }
}

#[cfg(not(windows))]
mod mf_impl {
    use super::{Nv12Frame, VideoError};

    /// Stub Media Foundation decoder on non-Windows hosts.
    pub struct MfVideoDecoder;

    impl MfVideoDecoder {
        pub fn probe_runtime() -> Result<(), VideoError> {
            Err(VideoError::UnsupportedPlatform)
        }

        pub fn open(_url_or_path: impl AsRef<str>) -> Result<Self, VideoError> {
            Err(VideoError::UnsupportedPlatform)
        }

        pub fn width(&self) -> u32 {
            0
        }

        pub fn height(&self) -> u32 {
            0
        }

        pub fn hardware_transforms_enabled(&self) -> bool {
            false
        }

        pub fn read_next_frame_into(&mut self, _out: &mut Nv12Frame) -> Result<bool, VideoError> {
            Err(VideoError::UnsupportedPlatform)
        }

        pub fn next_frame(&mut self) -> Result<Option<Nv12Frame>, VideoError> {
            Err(VideoError::UnsupportedPlatform)
        }
    }
}

pub use mf_impl::MfVideoDecoder;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nv12_frame_4k_generation_and_animation() {
        let mut stream = Synthetic4kNv12Stream::new_4k_60fps();
        assert_eq!(stream.width(), 3840);
        assert_eq!(stream.height(), 2160);
        assert_eq!(stream.fps(), 60);

        let f0 = stream.next_frame().clone();
        assert!(f0.is_valid());
        assert_eq!(f0.width, 3840);
        assert_eq!(f0.height, 2160);
        assert_eq!(f0.y_stride, 3840);
        assert_eq!(f0.uv_stride, 3840);
        assert_eq!(f0.y_plane.len(), 3840 * 2160);
        assert_eq!(f0.uv_plane.len(), 3840 * 1080);
        assert_eq!(f0.pts_us, 0);

        // Verify BT.709 color bar accuracy in the reference strip (y in [1620..1890]).
        // Bar 5 (of 7) is pure red (235, 16, 16).
        let red_bar_x = (3840 * 5) / 7 + 100;
        let (ry, ru, rv) = f0.sample_yuv(red_bar_x as u32, 1750);
        let red_srgb = bt709_nv12_to_srgb(ry, ru, rv);
        assert!(
            red_srgb[0] > 210 && red_srgb[1] < 35 && red_srgb[2] < 35,
            "expected BT.709 red bar, got RGB={red_srgb:?} from YUV=({ry},{ru},{rv})"
        );

        let f1 = stream.next_frame().clone();
        assert_eq!(f1.pts_us, 16_666);
        assert_ne!(f0.y_plane[0..256], f1.y_plane[0..256]);

        // Deterministic regeneration at frame_index = 0 matches f0 identically.
        let f0_again = stream.generate_frame_at(0);
        assert_eq!(f0_again.pts_us, f0.pts_us);
        assert_eq!(f0_again.y_plane, f0.y_plane);
        assert_eq!(f0_again.uv_plane, f0.uv_plane);
    }

    #[test]
    fn mf_video_decoder_runtime_and_missing_file_errors() {
        #[cfg(windows)]
        {
            MfVideoDecoder::probe_runtime().expect("Windows Media Foundation runtime available");

            let empty_err = MfVideoDecoder::open("   ").err().expect("empty path error");
            assert!(matches!(empty_err, VideoError::InvalidMediaPath(_)));

            let missing_err = MfVideoDecoder::open("P:\\MorphCore\\nonexistent_video_12345.mp4")
                .err()
                .expect("missing file must error");
            assert!(
                matches!(missing_err, VideoError::FileNotFound(_)),
                "expected FileNotFound, got {missing_err:?}"
            );
        }

        #[cfg(not(windows))]
        {
            let err = MfVideoDecoder::probe_runtime().err().unwrap();
            assert_eq!(err, VideoError::UnsupportedPlatform);
        }
    }
}
