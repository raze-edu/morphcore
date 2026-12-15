//! Thin Win32 windowing, High-DPI, transparency, drag-and-drop, and reduced-motion wrapper.

use std::ffi::{OsString, c_void};
use std::num::NonZeroIsize;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::Once;

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, Win32WindowHandle, WindowHandle,
};
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{
    DWM_BB_BLURREGION, DWM_BB_ENABLE, DWM_BLURBEHIND, DwmEnableBlurBehindWindow,
    DwmExtendFrameIntoClientArea,
};
use windows::Win32::Graphics::Gdi::{CreateRectRgn, DeleteObject, HBRUSH};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::MARGINS;
use windows::Win32::UI::HiDpi::{
    AreDpiAwarenessContextsEqual, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
    DPI_AWARENESS_PER_MONITOR_AWARE, DPI_AWARENESS_SYSTEM_AWARE, DPI_AWARENESS_UNAWARE,
    GetAwarenessFromDpiAwarenessContext, GetDpiForSystem, GetDpiForWindow,
    GetThreadDpiAwarenessContext, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{GetKeyState, ReleaseCapture, VK_SHIFT};
use windows::Win32::UI::Shell::{DragAcceptFiles, DragFinish, DragQueryFileW, HDROP};
use windows::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CREATESTRUCTW, CW_USEDEFAULT, CreateWindowExW, DefWindowProcW,
    DestroyWindow, DispatchMessageW, GWL_EXSTYLE, GWL_STYLE, GWLP_HINSTANCE, GWLP_USERDATA,
    GetClientRect, GetWindowLongPtrW, GetWindowRect, HTCAPTION, HTCLIENT, HWND_NOTOPMOST,
    HWND_TOPMOST, IDC_ARROW, IDC_HAND, IDC_IBEAM, IDC_SIZEALL, IDC_SIZENESW, IDC_SIZENS,
    IDC_SIZENWSE, IDC_SIZEWE, IsZoomed, LWA_ALPHA, LoadCursorW, MINMAXINFO, MSG, PM_REMOVE,
    PeekMessageW, RegisterClassExW, SPI_GETCLIENTAREAANIMATION, SW_HIDE, SW_MAXIMIZE, SW_MINIMIZE,
    SW_RESTORE, SW_SHOW, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
    SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, SendMessageW, SetCursor, SetLayeredWindowAttributes,
    SetWindowLongPtrW, SetWindowPos, SetWindowTextW, ShowWindow, SystemParametersInfoW,
    TranslateMessage, USER_DEFAULT_SCREEN_DPI, WINDOW_EX_STYLE, WM_CHAR, WM_CLOSE, WM_DESTROY,
    WM_DPICHANGED, WM_DROPFILES, WM_GETMINMAXINFO, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_MOVE, WM_NCCREATE, WM_NCDESTROY,
    WM_NCLBUTTONDOWN, WM_QUIT, WM_RBUTTONDOWN, WM_RBUTTONUP, WM_SETCURSOR, WM_SETTINGCHANGE,
    WM_SIZE, WNDCLASSEXW, WS_EX_APPWINDOW, WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT,
    WS_OVERLAPPEDWINDOW, WS_POPUP, WS_VISIBLE,
};
use windows::core::{PCWSTR, w};

use crate::chrome::{ResizeEdge, WindowControlRole, WindowCursor};
use crate::clickthrough::{WindowShapeEntry, apply_shaped_window_region, reset_window_region};
use crate::error::PlatformError;

const WINDOW_CLASS_NAME: PCWSTR = w!("MorphCoreWin32Window");
const ERROR_ACCESS_DENIED_HRESULT: i32 = 0x8007_0005_u32 as i32;

static REGISTER_CLASS_ONCE: Once = Once::new();
static mut REGISTER_CLASS_OK: bool = false;

/// Process/thread DPI awareness level reported by Windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpiAwareness {
    Unaware,
    SystemAware,
    PerMonitorAware,
    PerMonitorAwareV2,
    Unknown,
}

/// Transparency / compositing strategy for a Win32 window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransparencyMode {
    /// Standard opaque surface without DWM frame extension or layered alpha.
    Opaque,
    /// Layered window (`WS_EX_LAYERED` + `SetLayeredWindowAttributes`) with global alpha `[0..=255]`.
    Layered { alpha: u8 },
    /// Borderless DWM-extended glass/transparent client area compatible with `wgpu` swapchains.
    DwmTransparent,
}

impl Default for TransparencyMode {
    fn default() -> Self {
        Self::DwmTransparent
    }
}

/// Configuration for creating a [`Win32Window`].
#[derive(Debug, Clone)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub x: Option<i32>,
    pub y: Option<i32>,
    pub borderless: bool,
    pub transparency: TransparencyMode,
    pub accept_file_drop: bool,
    pub click_through: bool,
    pub skip_taskbar: bool,
    pub visible: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: String::from("MorphCore"),
            width: 1280,
            height: 720,
            x: None,
            y: None,
            borderless: true,
            transparency: TransparencyMode::DwmTransparent,
            accept_file_drop: true,
            click_through: false,
            skip_taskbar: false,
            visible: true,
        }
    }
}

/// Window lifecycle and OS integration events emitted by [`Win32Window::poll_events`].
#[derive(Debug, Clone, PartialEq)]
pub enum PlatformEvent {
    Resized { width: u32, height: u32 },
    Moved { x: i32, y: i32 },
    DpiChanged { dpi: u32, scale_factor: f32 },
    PointerMoved { x: f32, y: f32 },
    PointerDown { x: f32, y: f32, button: u8 },
    PointerUp { x: f32, y: f32, button: u8 },
    MouseWheel { delta: f32, x: f32, y: f32 },
    KeyDown { vk: u16, shift: bool },
    KeyUp { vk: u16 },
    CharInput(char),
    FilesDropped(Vec<PathBuf>),
    SettingChanged,
    CloseRequested,
    Destroyed,
}

#[derive(Debug)]
struct WindowState {
    events: Vec<PlatformEvent>,
    close_requested: bool,
    destroyed: bool,
    borderless: bool,
    always_on_top: bool,
    min_width: u32,
    min_height: u32,
    cursor: WindowCursor,
}

impl Default for WindowState {
    fn default() -> Self {
        Self {
            events: Vec::new(),
            close_requested: false,
            destroyed: false,
            borderless: false,
            always_on_top: false,
            min_width: 320,
            min_height: 240,
            cursor: WindowCursor::Arrow,
        }
    }
}

fn load_win32_cursor(cursor: WindowCursor) -> windows::Win32::UI::WindowsAndMessaging::HCURSOR {
    let id = match cursor {
        WindowCursor::Arrow => IDC_ARROW,
        WindowCursor::Hand => IDC_HAND,
        WindowCursor::IBeam => IDC_IBEAM,
        WindowCursor::SizeAll => IDC_SIZEALL,
        WindowCursor::SizeWE => IDC_SIZEWE,
        WindowCursor::SizeNS => IDC_SIZENS,
        WindowCursor::SizeNWSE => IDC_SIZENWSE,
        WindowCursor::SizeNESW => IDC_SIZENESW,
    };
    unsafe { LoadCursorW(None, id) }.unwrap_or_default()
}

/// Enables `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` for the current process.
///
/// Idempotent: if DPI awareness was already configured via application manifest or an
/// earlier call (`ERROR_ACCESS_DENIED`), this returns `Ok(())`.
pub fn enable_per_monitor_dpi_awareness() -> Result<(), PlatformError> {
    match unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) } {
        Ok(()) => Ok(()),
        Err(err) if err.code().0 == ERROR_ACCESS_DENIED_HRESULT => Ok(()),
        Err(err) => Err(PlatformError::Win32(err.to_string())),
    }
}

/// Queries the current thread's DPI awareness level from Windows.
pub fn query_dpi_awareness() -> DpiAwareness {
    let ctx = unsafe { GetThreadDpiAwarenessContext() };
    if unsafe { AreDpiAwarenessContextsEqual(ctx, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2).as_bool() } {
        return DpiAwareness::PerMonitorAwareV2;
    }
    match unsafe { GetAwarenessFromDpiAwarenessContext(ctx) } {
        DPI_AWARENESS_UNAWARE => DpiAwareness::Unaware,
        DPI_AWARENESS_SYSTEM_AWARE => DpiAwareness::SystemAware,
        DPI_AWARENESS_PER_MONITOR_AWARE => DpiAwareness::PerMonitorAware,
        _ => DpiAwareness::Unknown,
    }
}

/// Queries the system DPI (falling back to 96 if unavailable).
#[inline]
pub fn system_dpi() -> u32 {
    let dpi = unsafe { GetDpiForSystem() };
    if dpi == 0 {
        USER_DEFAULT_SCREEN_DPI
    } else {
        dpi
    }
}

/// Converts a Windows DPI value (96 = 100%) into a fractional scale factor.
#[inline]
pub fn dpi_to_scale_factor(dpi: u32) -> f32 {
    let effective = if dpi == 0 { USER_DEFAULT_SCREEN_DPI } else { dpi };
    effective as f32 / USER_DEFAULT_SCREEN_DPI as f32
}

/// Queries Windows OS `SPI_GETCLIENTAREAANIMATION` to determine if reduced motion is preferred.
///
/// Returns `true` when client-area animations are disabled in OS accessibility settings.
pub fn prefers_reduced_motion() -> bool {
    let mut animations_enabled: i32 = 1;
    let res = unsafe {
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            Some((&mut animations_enabled as *mut i32).cast()),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
    };
    match res {
        Ok(()) => animations_enabled == 0,
        Err(_) => false,
    }
}

/// Extracts dropped file paths from a Win32 `HDROP` handle and releases it via `DragFinish`.
///
/// # Safety
/// `hdrop` must be a valid `HDROP` provided by `WM_DROPFILES`.
pub unsafe fn extract_dropped_files(hdrop: HDROP) -> Vec<PathBuf> {
    if hdrop.0.is_null() {
        return Vec::new();
    }
    let count = unsafe { DragQueryFileW(hdrop, u32::MAX, None) };
    let mut paths = Vec::with_capacity(count as usize);
    let mut buf = Vec::<u16>::new();

    for idx in 0..count {
        let len = unsafe { DragQueryFileW(hdrop, idx, None) };
        if len == 0 {
            continue;
        }
        buf.resize(len as usize + 1, 0);
        let written = unsafe { DragQueryFileW(hdrop, idx, Some(&mut buf)) };
        if written > 0 {
            let os_str = OsString::from_wide(&buf[..written as usize]);
            paths.push(PathBuf::from(os_str));
        }
    }

    unsafe { DragFinish(hdrop) };
    paths
}

fn to_wide_null(s: &str) -> Vec<u16> {
    std::ffi::OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn ensure_window_class(hinstance: HINSTANCE) -> Result<(), PlatformError> {
    REGISTER_CLASS_ONCE.call_once(|| {
        let cursor = unsafe { LoadCursorW(None, IDC_ARROW) }.unwrap_or_default();
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinstance,
            hIcon: Default::default(),
            hCursor: cursor,
            hbrBackground: HBRUSH(null_mut()),
            lpszMenuName: PCWSTR::null(),
            lpszClassName: WINDOW_CLASS_NAME,
            hIconSm: Default::default(),
        };
        let atom = unsafe { RegisterClassExW(&wc) };
        unsafe {
            REGISTER_CLASS_OK = atom != 0;
        }
    });

    if unsafe { REGISTER_CLASS_OK } {
        Ok(())
    } else {
        Err(PlatformError::Win32(String::from("RegisterClassExW failed")))
    }
}

/// Thin RAII Win32 window wrapper compatible with `wgpu` via `raw-window-handle` 0.6.2.
pub struct Win32Window {
    hwnd: HWND,
    hinstance: HINSTANCE,
    state: Box<WindowState>,
}

impl Win32Window {
    /// Creates a new Win32 window with Per-Monitor V2 DPI awareness, optional borderless
    /// transparency, and native drag-and-drop registration.
    pub fn create(config: WindowConfig) -> Result<Self, PlatformError> {
        enable_per_monitor_dpi_awareness()?;

        let hmodule = unsafe { GetModuleHandleW(None) }
            .map_err(|e| PlatformError::Win32(e.to_string()))?;
        let hinstance = HINSTANCE(hmodule.0);

        ensure_window_class(hinstance)?;

        let mut style = if config.borderless {
            WS_POPUP
        } else {
            WS_OVERLAPPEDWINDOW
        };
        if config.visible {
            style |= WS_VISIBLE;
        }

        let mut ex_style = WINDOW_EX_STYLE(0);
        if matches!(config.transparency, TransparencyMode::Layered { .. }) || config.click_through {
            ex_style |= WS_EX_LAYERED;
        }
        if config.click_through {
            ex_style |= WS_EX_TRANSPARENT;
        }
        if config.skip_taskbar {
            ex_style |= WS_EX_TOOLWINDOW;
        } else {
            ex_style |= WS_EX_APPWINDOW;
        }

        let title_w = to_wide_null(&config.title);
        let x = config.x.unwrap_or(CW_USEDEFAULT);
        let y = config.y.unwrap_or(CW_USEDEFAULT);
        let width = i32::try_from(config.width.max(1))
            .map_err(|_| PlatformError::InvalidConfig(String::from("window width overflow")))?;
        let height = i32::try_from(config.height.max(1))
            .map_err(|_| PlatformError::InvalidConfig(String::from("window height overflow")))?;

        let mut state = Box::new(WindowState {
            borderless: config.borderless,
            ..Default::default()
        });
        let state_ptr: *mut WindowState = &mut *state;

        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                WINDOW_CLASS_NAME,
                PCWSTR(title_w.as_ptr()),
                style,
                x,
                y,
                width,
                height,
                None,
                None,
                Some(hinstance),
                Some(state_ptr.cast()),
            )
        }
        .map_err(|e| PlatformError::Win32(e.to_string()))?;

        match config.transparency {
            TransparencyMode::Opaque => {}
            TransparencyMode::Layered { alpha } => {
                unsafe { SetLayeredWindowAttributes(hwnd, COLORREF(0), alpha, LWA_ALPHA) }
                    .map_err(|e| PlatformError::Win32(e.to_string()))?;
            }
            TransparencyMode::DwmTransparent => {
                let margins = MARGINS {
                    cxLeftWidth: -1,
                    cxRightWidth: -1,
                    cyTopHeight: -1,
                    cyBottomHeight: -1,
                };
                // Best-effort: DWM composition can be unavailable in headless sessions.
                let _ = unsafe { DwmExtendFrameIntoClientArea(hwnd, &margins) };
                // Enable per-pixel alpha compositing with an offscreen 1x1 blur region (no blur).
                let empty_rgn = unsafe { CreateRectRgn(0, 0, -1, -1) };
                if !empty_rgn.is_invalid() {
                    let bb = DWM_BLURBEHIND {
                        dwFlags: DWM_BB_ENABLE | DWM_BB_BLURREGION,
                        fEnable: true.into(),
                        hRgnBlur: empty_rgn,
                        fTransitionOnMaximized: false.into(),
                    };
                    let _ = unsafe { DwmEnableBlurBehindWindow(hwnd, &bb) };
                    unsafe {
                        let _ = DeleteObject(empty_rgn.into());
                    }
                }
                if config.click_through {
                    let _ = unsafe { SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA) };
                }
            }
        }

        if config.accept_file_drop {
            unsafe { DragAcceptFiles(hwnd, true) };
        }

        Ok(Self {
            hwnd,
            hinstance,
            state,
        })
    }

    /// Returns the raw Win32 `HWND`.
    #[inline]
    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Returns the raw `HWND` value as `isize`.
    #[inline]
    pub fn hwnd_isize(&self) -> isize {
        self.hwnd.0 as isize
    }

    /// Queries the current monitor DPI for this window (`GetDpiForWindow`).
    pub fn dpi(&self) -> u32 {
        let dpi = unsafe { GetDpiForWindow(self.hwnd) };
        if dpi == 0 {
            system_dpi()
        } else {
            dpi
        }
    }

    /// Returns the fractional DPI scale factor for this window (e.g. `1.0`, `1.25`, `1.75`, `2.0`).
    #[inline]
    pub fn scale_factor(&self) -> f32 {
        dpi_to_scale_factor(self.dpi())
    }

    /// Returns the current client area `(width, height)` in physical pixels.
    pub fn client_size(&self) -> (u32, u32) {
        let mut rect = RECT::default();
        if unsafe { GetClientRect(self.hwnd, &mut rect) }.is_ok() {
            let w = (rect.right - rect.left).max(0) as u32;
            let h = (rect.bottom - rect.top).max(0) as u32;
            (w, h)
        } else {
            (0, 0)
        }
    }

    /// Shows or hides the window.
    pub fn set_visible(&self, visible: bool) {
        let cmd = if visible { SW_SHOW } else { SW_HIDE };
        let _ = unsafe { ShowWindow(self.hwnd, cmd) };
    }

    /// Updates the native OS window title bar text.
    pub fn set_title(&self, title: &str) {
        let wide: Vec<u16> = OsString::from(title)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let _ = unsafe { SetWindowTextW(self.hwnd, PCWSTR(wide.as_ptr())) };
    }

    /// Enables or disables OS drag-and-drop (`WM_DROPFILES`) on this window.
    pub fn set_accept_files(&self, accept: bool) {
        unsafe { DragAcceptFiles(self.hwnd, accept) };
    }

    /// Dynamically toggles `WS_EX_TRANSPARENT` (click-through) on the window.
    pub fn set_click_through(&self, enabled: bool) -> Result<(), PlatformError> {
        let current = unsafe { GetWindowLongPtrW(self.hwnd, GWL_EXSTYLE) } as u32;
        let updated = if enabled {
            current | WS_EX_LAYERED.0 | WS_EX_TRANSPARENT.0
        } else {
            current & !WS_EX_TRANSPARENT.0
        };
        unsafe { SetWindowLongPtrW(self.hwnd, GWL_EXSTYLE, updated as isize) };
        unsafe {
            SetWindowPos(
                self.hwnd,
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED,
            )
        }
        .map_err(|e| PlatformError::Win32(e.to_string()))
    }

    /// Returns whether the window is currently frameless (`WS_POPUP`).
    #[inline]
    pub fn is_borderless(&self) -> bool {
        self.state.borderless
    }

    /// Dynamically removes or restores the native OS window frame (`WS_POPUP` vs `WS_OVERLAPPEDWINDOW`).
    ///
    /// Preserves the window's screen bounds and clears any custom shaped `HRGN` when re-enabling
    /// the native OS frame.
    pub fn set_borderless(&mut self, borderless: bool) -> Result<(), PlatformError> {
        if self.state.borderless == borderless {
            return Ok(());
        }
        let mut rect = RECT::default();
        let has_rect = unsafe { GetWindowRect(self.hwnd, &mut rect) }.is_ok();

        let current = unsafe { GetWindowLongPtrW(self.hwnd, GWL_STYLE) } as u32;
        let visible_bit = current & WS_VISIBLE.0;
        let new_style = if borderless {
            WS_POPUP.0 | visible_bit
        } else {
            WS_OVERLAPPEDWINDOW.0 | visible_bit
        };
        unsafe { SetWindowLongPtrW(self.hwnd, GWL_STYLE, new_style as isize) };
        self.state.borderless = borderless;

        if !borderless {
            let _ = reset_window_region(self.hwnd);
        }

        let (x, y, w, h, flags) = if has_rect {
            (
                rect.left,
                rect.top,
                (rect.right - rect.left).max(1),
                (rect.bottom - rect.top).max(1),
                SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOACTIVATE,
            )
        } else {
            (
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOACTIVATE,
            )
        };
        unsafe { SetWindowPos(self.hwnd, None, x, y, w, h, flags) }
            .map_err(|e| PlatformError::Win32(e.to_string()))
    }

    /// Returns whether the window is pinned always-on-top (`HWND_TOPMOST`).
    #[inline]
    pub fn is_always_on_top(&self) -> bool {
        self.state.always_on_top
    }

    /// Pins or unpins the window above non-topmost OS windows.
    pub fn set_always_on_top(&mut self, enabled: bool) -> Result<(), PlatformError> {
        let insert_after = if enabled {
            HWND_TOPMOST
        } else {
            HWND_NOTOPMOST
        };
        unsafe {
            SetWindowPos(
                self.hwnd,
                Some(insert_after),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )
        }
        .map_err(|e| PlatformError::Win32(e.to_string()))?;
        self.state.always_on_top = enabled;
        Ok(())
    }

    /// Sets the minimum allowed tracking size `(min_w, min_h)` enforced during OS resizing.
    #[inline]
    pub fn set_min_size(&mut self, min_width: u32, min_height: u32) {
        self.state.min_width = min_width.max(64);
        self.state.min_height = min_height.max(64);
    }

    /// Returns the window's screen rectangle `[left, top, width, height]` in virtual desktop pixels.
    pub fn window_rect(&self) -> [i32; 4] {
        let mut rect = RECT::default();
        if unsafe { GetWindowRect(self.hwnd, &mut rect) }.is_ok() {
            [
                rect.left,
                rect.top,
                (rect.right - rect.left).max(0),
                (rect.bottom - rect.top).max(0),
            ]
        } else {
            [0, 0, 0, 0]
        }
    }

    /// Repositions the window to screen coordinates `(x, y)` without changing its size.
    pub fn set_position(&self, x: i32, y: i32) -> Result<(), PlatformError> {
        unsafe {
            SetWindowPos(
                self.hwnd,
                None,
                x,
                y,
                0,
                0,
                SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
            )
        }
        .map_err(|e| PlatformError::Win32(e.to_string()))
    }

    /// Resizes the window to `(width, height)` without changing its top-left position.
    pub fn set_size(&self, width: u32, height: u32) -> Result<(), PlatformError> {
        let w = i32::try_from(width.max(self.state.min_width))
            .map_err(|_| PlatformError::InvalidConfig(String::from("window width overflow")))?;
        let h = i32::try_from(height.max(self.state.min_height))
            .map_err(|_| PlatformError::InvalidConfig(String::from("window height overflow")))?;
        unsafe {
            SetWindowPos(
                self.hwnd,
                None,
                0,
                0,
                w,
                h,
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
            )
        }
        .map_err(|e| PlatformError::Win32(e.to_string()))
    }

    /// Minimizes the window to the taskbar.
    pub fn minimize(&self) {
        let _ = unsafe { ShowWindow(self.hwnd, SW_MINIMIZE) };
    }

    /// Returns `true` if the window is currently maximized.
    #[inline]
    pub fn is_maximized(&self) -> bool {
        unsafe { IsZoomed(self.hwnd) }.as_bool()
    }

    /// Toggles between maximized and restored window states.
    pub fn toggle_maximize(&self) {
        let cmd = if self.is_maximized() {
            SW_RESTORE
        } else {
            SW_MAXIMIZE
        };
        let _ = unsafe { ShowWindow(self.hwnd, cmd) };
    }

    /// Signals a clean application close request on the next poll iteration.
    #[inline]
    pub fn request_close(&mut self) {
        self.state.close_requested = true;
        self.state.events.push(PlatformEvent::CloseRequested);
    }

    /// Initiates a native OS window drag-move (supports multi-monitor DPI & Windows Aero Snap).
    ///
    /// Invoke on left-button press over any custom UI drag handle (`WindowControlRole::DragMove`).
    pub fn begin_drag_move(&self) {
        unsafe {
            let _ = ReleaseCapture();
            let _ = SendMessageW(
                self.hwnd,
                WM_NCLBUTTONDOWN,
                Some(WPARAM(HTCAPTION as usize)),
                Some(LPARAM(0)),
            );
        }
    }

    /// Initiates a native OS window resize along `edge`.
    ///
    /// Invoke on left-button press over any custom resize handle (`WindowControlRole::Resize`).
    pub fn begin_resize(&self, edge: ResizeEdge) {
        unsafe {
            let _ = ReleaseCapture();
            let _ = SendMessageW(
                self.hwnd,
                WM_NCLBUTTONDOWN,
                Some(WPARAM(edge.to_win32_ht())),
                Some(LPARAM(0)),
            );
        }
    }

    /// Updates the active OS hover cursor (persisted across `WM_SETCURSOR` messages).
    pub fn set_cursor(&mut self, cursor: WindowCursor) {
        if self.state.cursor == cursor {
            return;
        }
        self.state.cursor = cursor;
        let hcur = load_win32_cursor(cursor);
        if !hcur.is_invalid() {
            unsafe {
                let _ = SetCursor(Some(hcur));
            }
        }
    }

    /// Applies an arbitrary shaped non-rectangular window region (unions & click-through cutouts).
    pub fn apply_shaped_region(&self, entries: &[WindowShapeEntry<'_>]) -> Result<(), PlatformError> {
        apply_shaped_window_region(self.hwnd, entries)
    }

    /// Clears any custom shaped region so the full rectangular window receives input again.
    pub fn reset_shape_region(&self) -> Result<(), PlatformError> {
        reset_window_region(self.hwnd)
    }

    /// Executes a composable [`WindowControlRole`] action natively on this window.
    pub fn execute_control_role(&mut self, role: WindowControlRole) -> Result<(), PlatformError> {
        match role {
            WindowControlRole::DragMove => self.begin_drag_move(),
            WindowControlRole::Resize(edge) => self.begin_resize(edge),
            WindowControlRole::Close => self.request_close(),
            WindowControlRole::Minimize => self.minimize(),
            WindowControlRole::MaximizeToggle => self.toggle_maximize(),
            WindowControlRole::ToggleFrameless => self.set_borderless(!self.state.borderless)?,
            WindowControlRole::ToggleAlwaysOnTop => {
                self.set_always_on_top(!self.state.always_on_top)?
            }
        }
        Ok(())
    }

    /// Pumps pending Win32 messages for this window without blocking, draining events into `out`.
    ///
    /// Returns `false` if a close/quit/destroy request has been received.
    pub fn poll_events(&mut self, out: &mut Vec<PlatformEvent>) -> bool {
        let mut msg = MSG::default();
        let mut running = !self.state.close_requested && !self.state.destroyed;

        while unsafe { PeekMessageW(&mut msg, Some(self.hwnd), 0, 0, PM_REMOVE) }.as_bool() {
            if msg.message == WM_QUIT {
                running = false;
                self.state.close_requested = true;
                break;
            }
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        if !self.state.events.is_empty() {
            out.append(&mut self.state.events);
        }

        running && !self.state.close_requested && !self.state.destroyed
    }

    /// Returns a `raw_window_handle::RawWindowHandle` (v0.6.2) suitable for `wgpu`.
    pub fn raw_window_handle(&self) -> Result<RawWindowHandle, HandleError> {
        Ok(self.window_handle()?.as_raw())
    }

    /// Returns a `raw_window_handle::RawDisplayHandle` (v0.6.2) suitable for `wgpu`.
    pub fn raw_display_handle(&self) -> Result<RawDisplayHandle, HandleError> {
        Ok(self.display_handle()?.as_raw())
    }
}

impl HasWindowHandle for Win32Window {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        if self.state.destroyed {
            return Err(HandleError::Unavailable);
        }
        let hwnd_nz = NonZeroIsize::new(self.hwnd.0 as isize).ok_or(HandleError::Unavailable)?;
        let mut handle = Win32WindowHandle::new(hwnd_nz);
        let hinst_raw = unsafe { GetWindowLongPtrW(self.hwnd, GWLP_HINSTANCE) };
        let hinst = NonZeroIsize::new(hinst_raw).or_else(|| NonZeroIsize::new(self.hinstance.0 as isize));
        handle.hinstance = hinst;
        // SAFETY: `self` owns the `HWND` and keeps it alive for the borrow lifetime.
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Win32(handle)) })
    }
}

impl HasDisplayHandle for Win32Window {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::windows())
    }
}

impl Drop for Win32Window {
    fn drop(&mut self) {
        if !self.state.destroyed && !self.hwnd.0.is_null() {
            let _ = unsafe { DestroyWindow(self.hwnd) };
        }
        self.hwnd = HWND(null_mut());
    }
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCCREATE {
        let cs = unsafe { &*(lparam.0 as *const CREATESTRUCTW) };
        if !cs.lpCreateParams.is_null() {
            unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, cs.lpCreateParams as isize) };
        }
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }

    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut WindowState;
    if state_ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }

    let state = unsafe { &mut *state_ptr };
    match msg {
        WM_SIZE => {
            let width = (lparam.0 & 0xFFFF) as u32;
            let height = ((lparam.0 >> 16) & 0xFFFF) as u32;
            state.events.push(PlatformEvent::Resized { width, height });
            LRESULT(0)
        }
        WM_MOVE => {
            let x = (lparam.0 & 0xFFFF) as i16 as i32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as i32;
            state.events.push(PlatformEvent::Moved { x, y });
            LRESULT(0)
        }
        WM_GETMINMAXINFO => {
            let mmi = unsafe { &mut *(lparam.0 as *mut MINMAXINFO) };
            mmi.ptMinTrackSize.x = state.min_width as i32;
            mmi.ptMinTrackSize.y = state.min_height as i32;
            LRESULT(0)
        }
        WM_SETCURSOR => {
            let hit = (lparam.0 & 0xFFFF) as u32;
            if hit == HTCLIENT {
                let hcur = load_win32_cursor(state.cursor);
                if !hcur.is_invalid() {
                    unsafe {
                        let _ = SetCursor(Some(hcur));
                    }
                    return LRESULT(1);
                }
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_DPICHANGED => {
            let dpi = (wparam.0 & 0xFFFF) as u32;
            let scale_factor = dpi_to_scale_factor(dpi);
            state
                .events
                .push(PlatformEvent::DpiChanged { dpi, scale_factor });
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            state.events.push(PlatformEvent::PointerMoved { x, y });
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            state.events.push(PlatformEvent::PointerDown { x, y, button: 0 });
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            state.events.push(PlatformEvent::PointerUp { x, y, button: 0 });
            LRESULT(0)
        }
        WM_RBUTTONDOWN => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            state.events.push(PlatformEvent::PointerDown { x, y, button: 1 });
            LRESULT(0)
        }
        WM_RBUTTONUP => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            state.events.push(PlatformEvent::PointerUp { x, y, button: 1 });
            LRESULT(0)
        }
        WM_MOUSEWHEEL => {
            let wheel_delta = ((wparam.0 >> 16) & 0xFFFF) as i16 as f32 / 120.0;
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            state.events.push(PlatformEvent::MouseWheel {
                delta: wheel_delta,
                x,
                y,
            });
            LRESULT(0)
        }
        WM_KEYDOWN => {
            let vk = (wparam.0 & 0xFFFF) as u16;
            let shift = (unsafe { GetKeyState(VK_SHIFT.0 as i32) } & (1i16 << 15)) != 0;
            state.events.push(PlatformEvent::KeyDown { vk, shift });
            LRESULT(0)
        }
        WM_KEYUP => {
            let vk = (wparam.0 & 0xFFFF) as u16;
            state.events.push(PlatformEvent::KeyUp { vk });
            LRESULT(0)
        }
        WM_CHAR => {
            let code = (wparam.0 & 0xFFFF) as u32;
            if let Some(ch) = char::from_u32(code)
                && !ch.is_control()
            {
                state.events.push(PlatformEvent::CharInput(ch));
            }
            LRESULT(0)
        }
        WM_DROPFILES => {
            let hdrop = HDROP(wparam.0 as *mut c_void);
            let paths = unsafe { extract_dropped_files(hdrop) };
            state.events.push(PlatformEvent::FilesDropped(paths));
            LRESULT(0)
        }
        WM_SETTINGCHANGE => {
            state.events.push(PlatformEvent::SettingChanged);
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_CLOSE => {
            state.close_requested = true;
            state.events.push(PlatformEvent::CloseRequested);
            LRESULT(0)
        }
        WM_DESTROY => {
            state.destroyed = true;
            state.events.push(PlatformEvent::Destroyed);
            LRESULT(0)
        }
        WM_NCDESTROY => {
            unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0) };
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}
