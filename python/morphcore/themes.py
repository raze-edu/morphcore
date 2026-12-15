"""Semantic color tokens and calibrated OKLCH themes matching `morphcore-theme`."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum
import math
from typing import Any, Callable

from .types import Oklab, Oklch, hex_to_oklab


class Token(IntEnum):
    SURFACE_PRIMARY = 0
    SURFACE_SECONDARY = 1
    ACCENT_PRIMARY = 2
    ACCENT_HOVER = 3
    TEXT_PRIMARY = 4
    TEXT_SECONDARY = 5
    DANGER = 6
    SUCCESS = 7
    SURFACE_ELEVATED = 8
    ACCENT_PRESSED = 9
    TEXT_ON_ACCENT = 10
    BORDER_SUBTLE = 11
    BORDER_STRONG = 12
    FOCUS_RING = 13
    WARNING = 14
    INFO = 15
    SHADOW = 16
    OVERLAY_SCRIM = 17
    SURFACE_SUNKEN = 18
    ACCENT_SUBTLE = 19
    TEXT_MUTED = 20
    SELECTION_BG = 21
    SELECTION_TEXT = 22


def _oklch(l: float, c: float, h_deg: float, alpha: float = 1.0) -> Oklab:
    rad = math.radians(h_deg)
    return Oklab(l=l, a=c * math.cos(rad), b=c * math.sin(rad), alpha=alpha)


@dataclass(slots=True)
class Style:
    """Editable typography, spacing, shape radius, elevation, and motion defaults."""

    font_family: str = "Segoe UI"
    font_size: float = 16.0
    bold: bool = False
    italic: bool = False
    line_height: float = 1.35
    corner_radius: float = 10.0
    padding: float = 12.0
    gap: float = 8.0
    border_width: float = 1.0
    elevation_blur: float = 0.0
    elevation_spread: float = 0.0
    spring_duration_ms: float = 220.0
    spring_damping_ratio: float = 1.0

    def clone(self) -> Style:
        return replace(self)

    def with_overrides(self, **kwargs: Any) -> Style:
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "font_family": self.font_family,
            "font_size": self.font_size,
            "bold": self.bold,
            "italic": self.italic,
            "line_height": self.line_height,
            "corner_radius": self.corner_radius,
            "padding": self.padding,
            "gap": self.gap,
            "border_width": self.border_width,
            "elevation_blur": self.elevation_blur,
            "elevation_spread": self.elevation_spread,
            "spring_duration_ms": self.spring_duration_ms,
            "spring_damping_ratio": self.spring_damping_ratio,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Style:
        valid = {f: data[f] for f in cls.__dataclass_fields__ if f in data}
        return cls(**valid)


def _coerce_oklab(color: Oklab | Oklch | str | tuple[float, float, float, float]) -> Oklab:
    if isinstance(color, Oklab):
        return color
    if isinstance(color, Oklch):
        return color.to_oklab()
    if isinstance(color, str):
        return hex_to_oklab(color)
    if isinstance(color, tuple) and len(color) == 4:
        return Oklab(float(color[0]), float(color[1]), float(color[2]), float(color[3]))
    raise TypeError(f"unsupported color value: {color!r}")


@dataclass(slots=True)
class Theme:
    id: int
    name: str
    tokens: dict[Token, Oklab]
    fallback: Oklab = Oklab(0.55, 0.0, 0.0, 1.0)
    style: Style = field(default_factory=Style)
    _listeners: list[Callable[[Theme], Any]] = field(default_factory=list, repr=False, compare=False)

    def get(self, token: Token | int) -> Oklab:
        return self.tokens.get(Token(int(token)), self.fallback)

    def clone(self, name: str | None = None, new_id: int | None = None) -> Theme:
        return Theme(
            id=self.id if new_id is None else int(new_id),
            name=f"{self.name}_custom" if name is None else name,
            tokens=dict(self.tokens),
            fallback=self.fallback,
            style=self.style.clone(),
        )

    def _notify(self) -> None:
        for cb in list(self._listeners):
            cb(self)

    def set(
        self,
        token: Token | int,
        color: Oklab | Oklch | str | tuple[float, float, float, float],
    ) -> Theme:
        self.tokens[Token(int(token))] = _coerce_oklab(color)
        self._notify()
        return self

    def set_oklch(
        self,
        token: Token | int,
        l: float,
        c: float,
        h_deg: float,
        alpha: float = 1.0,
    ) -> Theme:
        self.tokens[Token(int(token))] = _oklch(float(l), float(c), float(h_deg), float(alpha))
        self._notify()
        return self

    def set_hex(self, token: Token | int, hex_str: str) -> Theme:
        self.tokens[Token(int(token))] = hex_to_oklab(hex_str)
        self._notify()
        return self

    def set_style(self, **kwargs: Any) -> Theme:
        for k, v in kwargs.items():
            if not hasattr(self.style, k):
                raise AttributeError(f"Style has no attribute {k!r}")
            setattr(self.style, k, v)
        self._notify()
        return self

    def to_oklab_list(self) -> list[tuple[float, float, float, float]]:
        return [self.get(Token(i)).to_tuple() for i in range(len(Token))]

    def enforce_auto_contrast(self, engine: Any = None) -> Theme:
        if engine is not None:
            fixed = engine.enforce_theme_contrast(self.to_oklab_list())
            for i, tup in enumerate(fixed[: len(Token)]):
                self.tokens[Token(i)] = Oklab(tup[0], tup[1], tup[2], tup[3])
        else:
            bg = self.get(Token.SURFACE_PRIMARY)
            fg = self.get(Token.TEXT_PRIMARY)
            if abs(fg.l - bg.l) < 0.45:
                new_l = 0.96 if bg.l < 0.5 else 0.14
                self.tokens[Token.TEXT_PRIMARY] = Oklab(new_l, fg.a * 0.25, fg.b * 0.25, fg.alpha)
            acc = self.get(Token.ACCENT_PRIMARY)
            on_acc = self.get(Token.TEXT_ON_ACCENT)
            if abs(on_acc.l - acc.l) < 0.42:
                new_l = 0.99 if acc.l < 0.55 else 0.08
                self.tokens[Token.TEXT_ON_ACCENT] = Oklab(new_l, 0.0, 0.0, on_acc.alpha)
        self._notify()
        return self

    def subscribe(self, callback: Callable[[Theme], Any]) -> Callable[[], None]:
        if callback not in self._listeners:
            self._listeners.append(callback)

        def _unsub() -> None:
            self.unsubscribe(callback)

        return _unsub

    def unsubscribe(self, callback: Callable[[Theme], Any]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "tokens": {tok.name: list(col.to_tuple()) for tok, col in self.tokens.items()},
            "fallback": list(self.fallback.to_tuple()),
            "style": self.style.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Theme:
        tokens: dict[Token, Oklab] = {}
        for k, vals in data.get("tokens", {}).items():
            tok = Token[k] if isinstance(k, str) else Token(int(k))
            tokens[tok] = Oklab(float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))
        fb = data.get("fallback", [0.55, 0.0, 0.0, 1.0])
        return cls(
            id=int(data.get("id", 0)),
            name=str(data.get("name", "Custom")),
            tokens=tokens,
            fallback=Oklab(float(fb[0]), float(fb[1]), float(fb[2]), float(fb[3])),
            style=Style.from_dict(data.get("style", {})),
        )


DARK_OKLCH = Theme(
    id=0,
    name="DARK_OKLCH",
    tokens={
        Token.SURFACE_PRIMARY: _oklch(0.18, 0.012, 260.0),
        Token.SURFACE_SECONDARY: _oklch(0.24, 0.014, 260.0),
        Token.SURFACE_ELEVATED: _oklch(0.29, 0.015, 260.0),
        Token.SURFACE_SUNKEN: _oklch(0.14, 0.010, 260.0),
        Token.ACCENT_PRIMARY: _oklch(0.52, 0.185, 255.0),
        Token.ACCENT_HOVER: _oklch(0.58, 0.175, 255.0),
        Token.ACCENT_PRESSED: _oklch(0.46, 0.190, 255.0),
        Token.ACCENT_SUBTLE: _oklch(0.28, 0.065, 255.0),
        Token.TEXT_PRIMARY: _oklch(0.96, 0.005, 260.0),
        Token.TEXT_SECONDARY: _oklch(0.78, 0.012, 260.0),
        Token.TEXT_MUTED: _oklch(0.66, 0.012, 260.0),
        Token.TEXT_ON_ACCENT: _oklch(0.99, 0.000, 0.0),
        Token.DANGER: _oklch(0.80, 0.135, 25.0),
        Token.SUCCESS: _oklch(0.78, 0.160, 150.0),
        Token.WARNING: _oklch(0.84, 0.155, 80.0),
        Token.INFO: _oklch(0.76, 0.140, 235.0),
        Token.BORDER_SUBTLE: _oklch(0.32, 0.012, 260.0),
        Token.BORDER_STRONG: _oklch(0.56, 0.015, 260.0),
        Token.FOCUS_RING: _oklch(0.80, 0.150, 240.0),
        Token.SHADOW: _oklch(0.05, 0.005, 260.0, 0.60),
        Token.OVERLAY_SCRIM: _oklch(0.08, 0.008, 260.0, 0.72),
        Token.SELECTION_BG: _oklch(0.42, 0.140, 255.0),
        Token.SELECTION_TEXT: _oklch(0.98, 0.004, 260.0),
    },
)

LIGHT_OKLCH = Theme(
    id=1,
    name="LIGHT_OKLCH",
    tokens={
        Token.SURFACE_PRIMARY: _oklch(0.98, 0.004, 260.0),
        Token.SURFACE_SECONDARY: _oklch(0.94, 0.006, 260.0),
        Token.SURFACE_ELEVATED: _oklch(1.00, 0.000, 0.0),
        Token.SURFACE_SUNKEN: _oklch(0.91, 0.008, 260.0),
        Token.ACCENT_PRIMARY: _oklch(0.50, 0.190, 255.0),
        Token.ACCENT_HOVER: _oklch(0.44, 0.200, 255.0),
        Token.ACCENT_PRESSED: _oklch(0.38, 0.190, 255.0),
        Token.ACCENT_SUBTLE: _oklch(0.92, 0.035, 255.0),
        Token.TEXT_PRIMARY: _oklch(0.20, 0.012, 260.0),
        Token.TEXT_SECONDARY: _oklch(0.46, 0.015, 260.0),
        Token.TEXT_MUTED: _oklch(0.56, 0.012, 260.0),
        Token.TEXT_ON_ACCENT: _oklch(0.99, 0.000, 0.0),
        Token.DANGER: _oklch(0.50, 0.200, 25.0),
        Token.SUCCESS: _oklch(0.47, 0.155, 150.0),
        Token.WARNING: _oklch(0.52, 0.150, 70.0),
        Token.INFO: _oklch(0.49, 0.165, 245.0),
        Token.BORDER_SUBTLE: _oklch(0.87, 0.008, 260.0),
        Token.BORDER_STRONG: _oklch(0.64, 0.014, 260.0),
        Token.FOCUS_RING: _oklch(0.48, 0.200, 255.0),
        Token.SHADOW: _oklch(0.20, 0.010, 260.0, 0.18),
        Token.OVERLAY_SCRIM: _oklch(0.15, 0.010, 260.0, 0.45),
        Token.SELECTION_BG: _oklch(0.84, 0.080, 255.0),
        Token.SELECTION_TEXT: _oklch(0.18, 0.015, 260.0),
    },
)

HIGH_CONTRAST = Theme(
    id=2,
    name="HIGH_CONTRAST",
    tokens={
        Token.SURFACE_PRIMARY: _oklch(0.04, 0.000, 0.0),
        Token.SURFACE_SECONDARY: _oklch(0.10, 0.000, 0.0),
        Token.SURFACE_ELEVATED: _oklch(0.14, 0.000, 0.0),
        Token.SURFACE_SUNKEN: _oklch(0.00, 0.000, 0.0),
        Token.ACCENT_PRIMARY: _oklch(0.91, 0.155, 195.0),
        Token.ACCENT_HOVER: _oklch(0.95, 0.120, 195.0),
        Token.ACCENT_PRESSED: _oklch(0.85, 0.160, 195.0),
        Token.ACCENT_SUBTLE: _oklch(0.22, 0.060, 195.0),
        Token.TEXT_PRIMARY: _oklch(1.00, 0.000, 0.0),
        Token.TEXT_SECONDARY: _oklch(0.94, 0.000, 0.0),
        Token.TEXT_MUTED: _oklch(0.86, 0.000, 0.0),
        Token.TEXT_ON_ACCENT: _oklch(0.00, 0.000, 0.0),
        Token.DANGER: _oklch(0.82, 0.175, 25.0),
        Token.SUCCESS: _oklch(0.90, 0.175, 145.0),
        Token.WARNING: _oklch(0.95, 0.165, 95.0),
        Token.INFO: _oklch(0.90, 0.145, 210.0),
        Token.BORDER_SUBTLE: _oklch(0.75, 0.000, 0.0),
        Token.BORDER_STRONG: _oklch(1.00, 0.000, 0.0),
        Token.FOCUS_RING: _oklch(0.96, 0.165, 95.0),
        Token.SHADOW: _oklch(0.00, 0.000, 0.0, 0.90),
        Token.OVERLAY_SCRIM: _oklch(0.00, 0.000, 0.0, 0.88),
        Token.SELECTION_BG: _oklch(0.95, 0.175, 95.0),
        Token.SELECTION_TEXT: _oklch(0.00, 0.000, 0.0),
    },
    fallback=_oklch(0.90, 0.0, 0.0),
)


class _ThemesNamespace:
    DARK_OKLCH = DARK_OKLCH
    LIGHT_OKLCH = LIGHT_OKLCH
    HIGH_CONTRAST = HIGH_CONTRAST


themes = _ThemesNamespace()
