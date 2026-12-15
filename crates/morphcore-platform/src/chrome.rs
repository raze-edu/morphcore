//! Composable OS window control elements for frameless and non-rectangular interfaces.
//!
//! Any MorphCore UI element (a floating pill, drag bar, corner grip, edge rail, or action button)
//! can be assigned a [`WindowControlRole`] and registered into [`WindowChromeRegistry`] to drive
//! native OS window moving, 8-directional resizing, minimizing, maximizing, closing, pinning,
//! and frameless mode toggling — complete with matching OS hover cursors.

/// Directional edge or corner for native OS window resizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResizeEdge {
    North,
    South,
    East,
    West,
    NorthWest,
    NorthEast,
    SouthWest,
    SouthEast,
}

impl ResizeEdge {
    /// Returns the matching hover cursor for this resize direction.
    #[inline]
    pub const fn cursor(self) -> WindowCursor {
        match self {
            Self::North | Self::South => WindowCursor::SizeNS,
            Self::East | Self::West => WindowCursor::SizeWE,
            Self::NorthWest | Self::SouthEast => WindowCursor::SizeNWSE,
            Self::NorthEast | Self::SouthWest => WindowCursor::SizeNESW,
        }
    }

    /// Maps this edge to the Win32 `WM_NCHITTEST` / `WM_NCLBUTTONDOWN` hit-test constant.
    #[cfg(windows)]
    #[inline]
    pub const fn to_win32_ht(self) -> usize {
        use windows::Win32::UI::WindowsAndMessaging::{
            HTBOTTOM, HTBOTTOMLEFT, HTBOTTOMRIGHT, HTLEFT, HTRIGHT, HTTOP, HTTOPLEFT, HTTOPRIGHT,
        };
        match self {
            Self::North => HTTOP as usize,
            Self::South => HTBOTTOM as usize,
            Self::East => HTRIGHT as usize,
            Self::West => HTLEFT as usize,
            Self::NorthWest => HTTOPLEFT as usize,
            Self::NorthEast => HTTOPRIGHT as usize,
            Self::SouthWest => HTBOTTOMLEFT as usize,
            Self::SouthEast => HTBOTTOMRIGHT as usize,
        }
    }
}

/// System mouse cursor shape requested by UI or window control elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WindowCursor {
    #[default]
    Arrow,
    Hand,
    IBeam,
    SizeAll,
    SizeWE,
    SizeNS,
    SizeNWSE,
    SizeNESW,
}

/// Composable window-manipulation role that can be attached to any MorphCore UI element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowControlRole {
    /// Dragging this element repositions the OS window natively (supports Aero Snap).
    DragMove,
    /// Dragging this element resizes the OS window along the specified edge or corner.
    Resize(ResizeEdge),
    /// Requests closing the window.
    Close,
    /// Minimizes the window to the taskbar.
    Minimize,
    /// Toggles maximized vs. restored window state.
    MaximizeToggle,
    /// Dynamically toggles frameless (`WS_POPUP`) vs. native framed (`WS_OVERLAPPEDWINDOW`).
    ToggleFrameless,
    /// Toggles always-on-top (`HWND_TOPMOST`) pinning.
    ToggleAlwaysOnTop,
}

impl WindowControlRole {
    /// Returns the appropriate system hover cursor for this control role.
    #[inline]
    pub const fn cursor(self) -> WindowCursor {
        match self {
            Self::DragMove => WindowCursor::SizeAll,
            Self::Resize(edge) => edge.cursor(),
            Self::Close
            | Self::Minimize
            | Self::MaximizeToggle
            | Self::ToggleFrameless
            | Self::ToggleAlwaysOnTop => WindowCursor::Hand,
        }
    }
}

/// Interactive window-control zone bound to a logical rectangle `[x, y, width, height]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowControlElement {
    pub id: u32,
    /// `[x, y, width, height]` in client logical/pixel coordinates.
    pub rect: [f32; 4],
    pub role: WindowControlRole,
    /// Higher priority wins when control elements overlap (e.g. close button above drag bar).
    pub priority: i32,
}

impl WindowControlElement {
    #[inline]
    pub const fn new(id: u32, rect: [f32; 4], role: WindowControlRole) -> Self {
        Self {
            id,
            rect,
            role,
            priority: 0,
        }
    }

    #[inline]
    pub const fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    #[inline]
    pub fn contains(&self, px: f32, py: f32) -> bool {
        let [x, y, w, h] = self.rect;
        w > 0.0 && h > 0.0 && px >= x && px <= x + w && py >= y && py <= y + h
    }
}

/// Per-frame registry of composable window chrome elements (drag handles, resize grips, window actions).
#[derive(Debug, Default, Clone)]
pub struct WindowChromeRegistry {
    elements: Vec<WindowControlElement>,
}

impl WindowChromeRegistry {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            elements: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.elements.clear();
    }

    #[inline]
    pub fn register(&mut self, element: WindowControlElement) {
        self.elements.push(element);
    }

    #[inline]
    pub fn elements(&self) -> &[WindowControlElement] {
        &self.elements
    }

    /// Convenience helper registering 8 standard perimeter resize zones around `[x, y, w, h]`.
    ///
    /// Corner handles receive `priority + 1` so diagonal corner grips take precedence over edges.
    pub fn register_perimeter_resize_handles(
        &mut self,
        bounds: [f32; 4],
        edge_thickness: f32,
        corner_size: f32,
        base_id: u32,
        priority: i32,
    ) {
        let [x, y, w, h] = bounds;
        if w <= 2.0 || h <= 2.0 {
            return;
        }
        let e = edge_thickness.max(2.0).min(w * 0.25).min(h * 0.25);
        let c = corner_size.max(e).min(w * 0.35).min(h * 0.35);

        // 4 edges
        self.register(
            WindowControlElement::new(
                base_id,
                [x + c, y, (w - 2.0 * c).max(0.0), e],
                WindowControlRole::Resize(ResizeEdge::North),
            )
            .with_priority(priority),
        );
        self.register(
            WindowControlElement::new(
                base_id + 1,
                [x + c, y + h - e, (w - 2.0 * c).max(0.0), e],
                WindowControlRole::Resize(ResizeEdge::South),
            )
            .with_priority(priority),
        );
        self.register(
            WindowControlElement::new(
                base_id + 2,
                [x, y + c, e, (h - 2.0 * c).max(0.0)],
                WindowControlRole::Resize(ResizeEdge::West),
            )
            .with_priority(priority),
        );
        self.register(
            WindowControlElement::new(
                base_id + 3,
                [x + w - e, y + c, e, (h - 2.0 * c).max(0.0)],
                WindowControlRole::Resize(ResizeEdge::East),
            )
            .with_priority(priority),
        );

        // 4 corners (higher priority)
        let cp = priority + 1;
        self.register(
            WindowControlElement::new(
                base_id + 4,
                [x, y, c, c],
                WindowControlRole::Resize(ResizeEdge::NorthWest),
            )
            .with_priority(cp),
        );
        self.register(
            WindowControlElement::new(
                base_id + 5,
                [x + w - c, y, c, c],
                WindowControlRole::Resize(ResizeEdge::NorthEast),
            )
            .with_priority(cp),
        );
        self.register(
            WindowControlElement::new(
                base_id + 6,
                [x, y + h - c, c, c],
                WindowControlRole::Resize(ResizeEdge::SouthWest),
            )
            .with_priority(cp),
        );
        self.register(
            WindowControlElement::new(
                base_id + 7,
                [x + w - c, y + h - c, c, c],
                WindowControlRole::Resize(ResizeEdge::SouthEast),
            )
            .with_priority(cp),
        );
    }

    /// Resolves the highest-priority registered window control element containing `(px, py)`.
    ///
    /// On equal priority, the later-registered element wins (matching painter's order).
    pub fn hit_test(&self, px: f32, py: f32) -> Option<WindowControlElement> {
        let mut best: Option<WindowControlElement> = None;
        for &el in &self.elements {
            if el.contains(px, py) {
                match best {
                    None => best = Some(el),
                    Some(prev) if el.priority >= prev.priority => best = Some(el),
                    _ => {}
                }
            }
        }
        best
    }

    /// Returns the recommended hover cursor at `(px, py)`, or `None` if no control element is hit.
    #[inline]
    pub fn cursor_at(&self, px: f32, py: f32) -> Option<WindowCursor> {
        self.hit_test(px, py).map(|el| el.role.cursor())
    }
}
