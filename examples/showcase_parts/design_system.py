"""Shared /ui-ux-engineering design tokens, themes, 7-state FSM button, and latency tiers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import morphcore as mc
from morphcore import Audio, Element, Event, Shape, State, Style, Theme, Token, Widget

# 8pt soft grid spacing tokens satisfying the proximity inequality:
# intra_element_pad (12) < intra_group_gap (16) < inter_group_gap (24) < outer_margin (32)
SPACE_XS = 8
SPACE_PAD = 12
SPACE_SM = 16
SPACE_MD = 24
SPACE_LG = 32

# Parity-compliant & 4pt-grid-exact typography scale (even font_size <-> even line_height px)
# Body >= 16px (1.5x = 24px), dense desktop >= 14px (20px), headings 1.2-1.3x
TYPOGRAPHY_SCALE: dict[str, tuple[int, int]] = {
    "h1": (28, 36),       # ratio 1.286 (even/even, 4pt exact)
    "h2": (20, 24),       # ratio 1.200 (even/even, 4pt exact)
    "body": (16, 24),     # ratio 1.500 (even/even, 4pt exact)
    "caption": (14, 20),  # ratio 1.429 (even/even, 4pt exact)
}

# Verified WCAG 2.2 AA/AAA palettes (hex values audited by ui_audit.py)
DARK_LAB_HEX: dict[str, str] = {
    "surface_primary": "#11161F",
    "surface_secondary": "#18202C",
    "surface_elevated": "#202A3A",
    "surface_sunken": "#0C1017",
    "text_primary": "#F1F5F9",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
    "accent_primary": "#38BDF8",
    "accent_hover": "#7DD3FC",
    "accent_pressed": "#0EA5E9",
    "accent_subtle": "#1E3A5F",
    "text_on_accent": "#082F49",
    "success": "#34D399",
    "warning": "#FBBF24",
    "danger": "#FB7185",
    "info": "#60A5FA",
    "border_subtle": "#334155",
    "border_strong": "#64748B",
    "focus_ring": "#FDE047",
}

LIGHT_EDITORIAL_HEX: dict[str, str] = {
    "surface_primary": "#F8FAFC",
    "surface_secondary": "#FFFFFF",
    "surface_elevated": "#EEF2F6",
    "surface_sunken": "#E2E8F0",
    "text_primary": "#0F172A",
    "text_secondary": "#334155",
    "text_muted": "#475569",
    "accent_primary": "#1D4ED8",
    "accent_hover": "#1E40AF",
    "accent_pressed": "#1E3A8A",
    "accent_subtle": "#DBEAFE",
    "text_on_accent": "#FFFFFF",
    "success": "#047857",
    "warning": "#B45309",
    "danger": "#BE123C",
    "info": "#0369A1",
    "border_subtle": "#CBD5E1",
    "border_strong": "#64748B",
    "focus_ring": "#0369A1",
}

HIGH_CONTRAST_HEX: dict[str, str] = {
    "surface_primary": "#000000",
    "surface_secondary": "#121212",
    "surface_elevated": "#1C1C1C",
    "surface_sunken": "#000000",
    "text_primary": "#FFFFFF",
    "text_secondary": "#E5E7EB",
    "text_muted": "#D1D5DB",
    "accent_primary": "#FFD60A",
    "accent_hover": "#FFE55C",
    "accent_pressed": "#EAB308",
    "accent_subtle": "#332B00",
    "text_on_accent": "#000000",
    "success": "#4ADE80",
    "warning": "#FACC15",
    "danger": "#FF6B6B",
    "info": "#38BDF8",
    "border_subtle": "#9CA3AF",
    "border_strong": "#FFFFFF",
    "focus_ring": "#00F5D4",
}

AUDIT_PALETTES: dict[str, dict[str, str]] = {
    "dark_lab": DARK_LAB_HEX,
    "light_editorial": LIGHT_EDITORIAL_HEX,
    "high_contrast": HIGH_CONTRAST_HEX,
}


def _build_theme(name: str, theme_id: int, palette: dict[str, str], *, reduced_motion: bool = False) -> Theme:
    theme = mc.DARK_OKLCH.clone(name=name, new_id=theme_id)
    mapping = {
        Token.SURFACE_PRIMARY: palette["surface_primary"],
        Token.SURFACE_SECONDARY: palette["surface_secondary"],
        Token.SURFACE_ELEVATED: palette["surface_elevated"],
        Token.SURFACE_SUNKEN: palette["surface_sunken"],
        Token.TEXT_PRIMARY: palette["text_primary"],
        Token.TEXT_SECONDARY: palette["text_secondary"],
        Token.TEXT_MUTED: palette["text_muted"],
        Token.ACCENT_PRIMARY: palette["accent_primary"],
        Token.ACCENT_HOVER: palette["accent_hover"],
        Token.ACCENT_PRESSED: palette["accent_pressed"],
        Token.ACCENT_SUBTLE: palette["accent_subtle"],
        Token.TEXT_ON_ACCENT: palette["text_on_accent"],
        Token.SUCCESS: palette["success"],
        Token.WARNING: palette["warning"],
        Token.DANGER: palette["danger"],
        Token.INFO: palette["info"],
        Token.BORDER_SUBTLE: palette["border_subtle"],
        Token.BORDER_STRONG: palette["border_strong"],
        Token.FOCUS_RING: palette["focus_ring"],
    }
    for tok, hx in mapping.items():
        theme.set_hex(tok, hx)
    theme.style = Style(
        font_family="Segoe UI",
        font_size=float(TYPOGRAPHY_SCALE["body"][0]),
        line_height=TYPOGRAPHY_SCALE["body"][1] / TYPOGRAPHY_SCALE["body"][0],
        corner_radius=10.0,
        padding=float(SPACE_PAD),
        gap=float(SPACE_SM),
        border_width=1.0,
        spring_duration_ms=0.0 if reduced_motion else 180.0,
        spring_damping_ratio=1.0,
    )
    return theme


def make_dark_lab_theme(*, reduced_motion: bool = False) -> Theme:
    return _build_theme("dark_lab", 101, DARK_LAB_HEX, reduced_motion=reduced_motion)


def make_light_editorial_theme(*, reduced_motion: bool = False) -> Theme:
    return _build_theme("light_editorial", 102, LIGHT_EDITORIAL_HEX, reduced_motion=reduced_motion)


def make_high_contrast_theme(*, reduced_motion: bool = False) -> Theme:
    return _build_theme("high_contrast", 103, HIGH_CONTRAST_HEX, reduced_motion=reduced_motion)


class ControlState(str, Enum):
    """Canonical 7-state UI control FSM from /ui-ux-engineering."""

    DEFAULT = "default"
    HOVER = "hover"
    FOCUS = "focus"
    ACTIVE = "active"
    DISABLED = "disabled"
    ERROR = "error"
    BUSY = "busy"


class ControlFsmButton(Widget):
    """Button implementing the 7-state FSM + WCAG 2.5.2 pointer-up cancellation."""

    def __init__(
        self,
        label: str,
        *,
        pos: tuple[float, float],
        size: tuple[float, float] = (184.0, 44.0),
        variant: str = "primary",  # "primary" | "secondary" | "danger"
        selected: bool = False,
        sound: Audio | str | None = "click",
        tab_index: int = 0,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.label_state: State[str] = State(label, name="fsm_btn_label")
        self.fsm_state: State[ControlState] = State(ControlState.DEFAULT, name="fsm_btn_state")
        self.selected_state: State[bool] = State(bool(selected), name="fsm_btn_selected")
        self.variant = variant
        self.sound = sound
        self._pointer_armed = False
        self._base_size = (float(size[0]), float(size[1]))

        fill_tok, text_tok = self._tokens_for(ControlState.DEFAULT)
        root = Element(
            shape=Shape.rect(radius=10.0),
            size=size,
            pos=pos,
            fill=fill_tok,
            aria_label=label,
            role="button",
            interactive=True,
            focusable=True,
            tab_index=tab_index,
            z_index=4,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._text_color: Token = text_tok

        # Visible focus ring (>= 2px, >= 3:1 contrast) rendered behind button when focused
        self._focus_ring = Element(
            shape=Shape.rect(radius=12.0),
            size=(size[0] + 6.0, size[1] + 6.0),
            pos=pos,
            fill=Token.FOCUS_RING,
            interactive=False,
            focusable=False,
            visible=False,
            z_index=3,
        )
        root.add(self._focus_ring)

        root.on("focus", lambda _ev: self.set_focus_visual(True))
        root.on("blur", lambda _ev: self.set_focus_visual(False))
        root.on("click", self._on_click)
        root.on("activate", self._on_click)

    def _tokens_for(self, st: ControlState) -> tuple[Token, Token]:
        if st == ControlState.DISABLED:
            return (Token.SURFACE_ELEVATED, Token.TEXT_MUTED)
        if st == ControlState.ERROR:
            return (Token.DANGER, Token.TEXT_ON_ACCENT)
        if st == ControlState.BUSY:
            return (Token.ACCENT_SUBTLE, Token.TEXT_PRIMARY)
        if self.selected_state.value:
            if st == ControlState.HOVER:
                return (Token.ACCENT_HOVER, Token.TEXT_ON_ACCENT)
            if st == ControlState.ACTIVE:
                return (Token.ACCENT_PRESSED, Token.TEXT_ON_ACCENT)
            return (Token.ACCENT_PRIMARY, Token.TEXT_ON_ACCENT)
        if self.variant == "danger":
            if st == ControlState.ACTIVE:
                return (Token.DANGER, Token.TEXT_ON_ACCENT)
            return (Token.SURFACE_ELEVATED, Token.DANGER)
        if self.variant == "secondary":
            if st == ControlState.HOVER:
                return (Token.ACCENT_SUBTLE, Token.TEXT_PRIMARY)
            if st == ControlState.ACTIVE:
                return (Token.ACCENT_SUBTLE, Token.TEXT_PRIMARY)
            return (Token.SURFACE_ELEVATED, Token.TEXT_PRIMARY)
        # primary
        if st == ControlState.HOVER:
            return (Token.ACCENT_HOVER, Token.TEXT_ON_ACCENT)
        if st == ControlState.ACTIVE:
            return (Token.ACCENT_PRESSED, Token.TEXT_ON_ACCENT)
        return (Token.ACCENT_PRIMARY, Token.TEXT_ON_ACCENT)

    def set_selected(self, selected: bool) -> None:
        self.selected_state.set(bool(selected))
        self.transition(self.fsm_state.value)

    def contains_point(self, app: mc.App, x: float, y: float) -> bool:
        cx, cy, hw, hh = self._root_box(app)
        return (cx - hw) <= x <= (cx + hw) and (cy - hh) <= y <= (cy + hh)

    def transition(self, new_state: ControlState) -> ControlState:
        self.fsm_state.set(new_state)
        fill_tok, text_tok = self._tokens_for(new_state)
        self._text_color = text_tok
        self._focus_ring.set_visible(new_state == ControlState.FOCUS)
        dur = 0.0 if (self._app and self._app.theme.style.spring_duration_ms <= 0.0) else 110.0
        scale = 0.97 if new_state == ControlState.ACTIVE else 1.0
        self.root.animate(
            fill=fill_tok,
            size=(self._base_size[0] * scale, self._base_size[1] * scale),
            duration_ms=dur,
        )
        return new_state

    def set_disabled(self, disabled: bool) -> None:
        self.transition(ControlState.DISABLED if disabled else ControlState.DEFAULT)

    def set_busy(self, busy: bool, busy_label: str | None = None) -> None:
        if busy:
            if busy_label:
                self.label_state.set(busy_label)
            self.transition(ControlState.BUSY)
        else:
            self.transition(ControlState.DEFAULT)

    def set_error(self, is_error: bool) -> None:
        self.transition(ControlState.ERROR if is_error else ControlState.DEFAULT)

    def set_focus_visual(self, focused: bool) -> None:
        if self.fsm_state.value in (ControlState.DISABLED, ControlState.BUSY):
            self._focus_ring.set_visible(False)
            return
        if focused:
            self.transition(ControlState.FOCUS)
        elif self.fsm_state.value == ControlState.FOCUS:
            self.transition(ControlState.DEFAULT)

    def pointer_enter(self) -> None:
        if self.fsm_state.value == ControlState.DEFAULT:
            self.transition(ControlState.HOVER)

    def pointer_leave(self) -> None:
        if self.fsm_state.value in (ControlState.HOVER, ControlState.ACTIVE):
            self.transition(ControlState.DEFAULT)

    def pointer_down(self) -> None:
        """Arm button on pointer-down without triggering action (WCAG 2.5.2)."""
        if self.fsm_state.value in (ControlState.DISABLED, ControlState.BUSY):
            return
        self._pointer_armed = True
        self.transition(ControlState.ACTIVE)

    def pointer_up(self, *, inside: bool) -> bool:
        """Fire action ONLY if released inside bounds; otherwise cancel cleanly (WCAG 2.5.2)."""
        was_armed = self._pointer_armed
        self._pointer_armed = False
        if self.fsm_state.value in (ControlState.DISABLED, ControlState.BUSY):
            return False
        if was_armed and inside:
            self.transition(ControlState.HOVER)
            self._fire_action()
            return True
        self.transition(ControlState.DEFAULT)
        self.emit("cancel", self.label_state.value)
        return False

    def _on_click(self, _ev: Event) -> None:
        if self.fsm_state.value in (ControlState.DISABLED, ControlState.BUSY):
            return
        self._fire_action()

    def _fire_action(self) -> None:
        if self.sound and self._app is not None:
            self._app.play_audio(self.sound)
        self.emit("click", self.label_state.value)

    def collect_text_overlays(self, app: mc.App) -> None:
        txt = self.label_state.value
        if self.fsm_state.value == ControlState.BUSY and not txt.startswith("[...]"):
            txt = f"[...] {txt}"
        elif self.fsm_state.value == ControlState.ERROR and not txt.startswith("[!]"):
            txt = f"[!] {txt}"
        st = self.root.effective_style()
        cx, cy, _, _ = self._root_box(app)
        tw, _th, _ = app.measure_paragraph(
            txt,
            font_family=st.font_family,
            font_size=st.font_size,
            bold=True,
            line_height=1.0,
        )
        col = self._resolve_color(app, self._text_color, Token.TEXT_ON_ACCENT)
        app._engine.add_text_overlay(
            txt,
            x=cx - tw * 0.5,
            y=cy - st.font_size * 0.32,
            font_family=st.font_family,
            font_size=st.font_size,
            bold=True,
            color_oklab=col,
            align="left",
            layer=self.root.z_index + 3,
        )


class LatencyTier(str, Enum):
    """4-tier latency feedback thresholds from /ui-ux-engineering."""

    IMMEDIATE = "immediate_ack"           # <= 100 ms
    SUBTLE_BUSY = "subtle_busy"           # 250 ms hysteresis - 1.0 s
    DETERMINATE_PROGRESS = "determinate"  # 1.0 s - 10.0 s
    ASYNC_CANCELABLE = "async_cancelable" # > 10.0 s


@dataclass(slots=True)
class LatencySnapshot:
    elapsed_ms: float
    tier: LatencyTier
    show_spinner: bool
    progress_fraction: float | None
    cancelable: bool
    status_text: str


class LatencyController:
    """Evaluates elapsed operation time against /ui-ux-engineering latency budgets."""

    def __init__(self, estimated_total_ms: float = 3200.0) -> None:
        self.estimated_total_ms = max(float(estimated_total_ms), 100.0)
        self.cancelled = False

    def evaluate(self, elapsed_ms: float) -> LatencySnapshot:
        e = max(float(elapsed_ms), 0.0)
        if e <= 100.0:
            return LatencySnapshot(
                elapsed_ms=e,
                tier=LatencyTier.IMMEDIATE,
                show_spinner=False,
                progress_fraction=None,
                cancelable=False,
                status_text="Request accepted (<=100ms)",
            )
        if e < 250.0:
            # Hysteresis window: suppress spinner flicker for fast responses
            return LatencySnapshot(
                elapsed_ms=e,
                tier=LatencyTier.IMMEDIATE,
                show_spinner=False,
                progress_fraction=None,
                cancelable=False,
                status_text="Validating credentials...",
            )
        if e <= 1000.0:
            return LatencySnapshot(
                elapsed_ms=e,
                tier=LatencyTier.SUBTLE_BUSY,
                show_spinner=True,
                progress_fraction=None,
                cancelable=False,
                status_text=f"Authenticating ({e:.0f}ms)...",
            )
        if e <= 10000.0:
            frac = min(max(e / max(self.estimated_total_ms, 1001.0), 0.05), 0.99)
            return LatencySnapshot(
                elapsed_ms=e,
                tier=LatencyTier.DETERMINATE_PROGRESS,
                show_spinner=False,
                progress_fraction=frac,
                cancelable=True,
                status_text=f"Provisioning workspace... {int(frac * 100)}%",
            )
        return LatencySnapshot(
            elapsed_ms=e,
            tier=LatencyTier.ASYNC_CANCELABLE,
            show_spinner=False,
            progress_fraction=0.95,
            cancelable=True,
            status_text="Running in background (Cancel or Undo available)",
        )
