"""Core data types, shapes, springs, fills, colors, and relative unit resolution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag
import math
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._morphcore import Engine


class ShapeKind(IntEnum):
    CIRCLE = 0
    ROUNDED_RECT = 1
    SQUIRCLE = 2
    REGULAR_POLYGON = 3
    STAR = 4
    CAPSULE = 5
    VECTOR_PATH = 6


class CsgOp(IntEnum):
    NONE = 0
    UNION = 1
    SUBTRACT = 2
    INTERSECT = 3
    SMOOTH_MIN = 4


class FillKind(IntEnum):
    SOLID = 0
    LINEAR_GRADIENT = 1
    RADIAL_GRADIENT = 2
    CONIC_GRADIENT = 3
    MESH_GRADIENT = 4
    PROCEDURAL = 5
    TEXTURE_RGBA = 6
    VIDEO_NV12 = 7
    MSDF_TEXT = 8


class SpringProperty(IntEnum):
    POS_X = 0
    POS_Y = 1
    HALF_WIDTH = 2
    HALF_HEIGHT = 3
    ROTATION_RAD = 4
    OPACITY = 5
    MORPH_T = 6


class CmdOpcode(IntEnum):
    CREATE_NODE = 1
    DESTROY_NODE = 2
    SET_TRANSFORM = 3
    SET_SHAPE = 4
    SET_FILL = 5
    START_MORPH = 6
    START_SPRING = 7
    SET_THEME = 8
    SET_LAYOUT = 9
    SET_ARIA_LABEL = 10
    SET_VISIBILITY = 11
    SET_PARENT = 12
    SET_NODE_TOKENS = 13


class NodeFlags(IntFlag):
    NONE = 0
    VISIBLE = 1 << 0
    FOCUSED = 1 << 1
    USE_TOKEN_A = 1 << 2
    USE_TOKEN_B = 1 << 3
    REDUCED_MOTION = 1 << 4


@dataclass(frozen=True, slots=True)
class Oklab:
    l: float
    a: float
    b: float
    alpha: float = 1.0

    def to_tuple(self) -> tuple[float, float, float, float]:
        return (self.l, self.a, self.b, self.alpha)


@dataclass(frozen=True, slots=True)
class Oklch:
    l: float
    c: float
    h: float
    alpha: float = 1.0

    def to_oklab(self) -> Oklab:
        rad = math.radians(self.h)
        return Oklab(
            l=self.l,
            a=self.c * math.cos(rad),
            b=self.c * math.sin(rad),
            alpha=self.alpha,
        )


def hex_to_oklab(hex_str: str) -> Oklab:
    s = hex_str.strip().lstrip("#")
    if len(s) == 6:
        r, g, b, a = int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0, 1.0
    elif len(s) == 8:
        r, g, b, a = (
            int(s[0:2], 16) / 255.0,
            int(s[2:4], 16) / 255.0,
            int(s[4:6], 16) / 255.0,
            int(s[6:8], 16) / 255.0,
        )
    else:
        raise ValueError(f"invalid hex color: {hex_str!r}")

    def to_lin(u: float) -> float:
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

    lr, lg, lb = to_lin(r), to_lin(g), to_lin(b)
    l_ = math.cbrt(0.41222147 * lr + 0.53633254 * lg + 0.05144599 * lb)
    m_ = math.cbrt(0.21190350 * lr + 0.68069955 * lg + 0.10739696 * lb)
    s_ = math.cbrt(0.08830246 * lr + 0.28171884 * lg + 0.62997870 * lb)
    return Oklab(
        l=0.21045426 * l_ + 0.79361779 * m_ - 0.00407205 * s_,
        a=1.97799850 * l_ - 2.42859221 * m_ + 0.45059371 * s_,
        b=0.02590404 * l_ + 0.78277177 * m_ - 0.80867577 * s_,
        alpha=a,
    )


@dataclass(frozen=True, slots=True)
class Shape:
    kind: ShapeKind
    param0: float | str = 0.0
    param1: float = 0.0
    svg_d: str | None = None
    radius: float | str | None = None
    csg_op: CsgOp = CsgOp.NONE
    smooth_k: float = 0.0

    @classmethod
    def circle(cls, radius: float | str = 0.0) -> Shape:
        return cls(kind=ShapeKind.CIRCLE, param0=radius, radius=radius)

    @classmethod
    def squircle(cls, radius: float | str = "2vmin", exponent: float = 4.0) -> Shape:
        return cls(kind=ShapeKind.SQUIRCLE, param0=float(exponent), radius=radius)

    @classmethod
    def rect(cls, radius: float | str = 0.0) -> Shape:
        return cls(kind=ShapeKind.ROUNDED_RECT, param0=radius, radius=radius)

    @classmethod
    def polygon(cls, sides: int = 6) -> Shape:
        return cls(kind=ShapeKind.REGULAR_POLYGON, param0=float(sides))

    @classmethod
    def star(cls, points: int = 5, inner: float = 0.45) -> Shape:
        return cls(kind=ShapeKind.STAR, param0=float(points), param1=float(inner))

    @classmethod
    def capsule(cls) -> Shape:
        return cls(kind=ShapeKind.CAPSULE)

    @classmethod
    def path(cls, svg_d: str) -> Shape:
        return cls(kind=ShapeKind.VECTOR_PATH, svg_d=svg_d)

    @classmethod
    def csg(cls, base: Shape, op: CsgOp = CsgOp.SMOOTH_MIN, smooth_k: float = 16.0) -> Shape:
        return cls(
            kind=base.kind,
            param0=base.param0,
            param1=base.param1,
            svg_d=base.svg_d,
            radius=base.radius,
            csg_op=op,
            smooth_k=float(smooth_k),
        )

    def with_csg(self, op: CsgOp, smooth_k: float = 0.0) -> Shape:
        return Shape(
            kind=self.kind,
            param0=self.param0,
            param1=self.param1,
            svg_d=self.svg_d,
            radius=self.radius,
            csg_op=op,
            smooth_k=float(smooth_k),
        )

    def resolve_params(
        self,
        parent_size: float,
        vw: float,
        vh: float,
        engine: Engine | None = None,
    ) -> tuple[float, float]:
        if self.kind == ShapeKind.SQUIRCLE:
            p0 = float(self.param0) if isinstance(self.param0, (int, float)) else 4.0
            return (p0, self.param1)
        if isinstance(self.param0, str):
            return (resolve_length(self.param0, parent_size, vw, vh, engine), self.param1)
        return (float(self.param0), self.param1)


@dataclass(frozen=True, slots=True)
class Spring:
    stiffness: float = 280.0
    damping: float = 24.0
    mass: float = 1.0

    @classmethod
    def from_duration(
        cls,
        duration_ms: float,
        damping_ratio: float = 1.0,
        mass: float = 1.0,
    ) -> Spring:
        dur_s = max(float(duration_ms), 1.0) / 1000.0
        zeta = max(float(damping_ratio), 0.05)
        m = max(float(mass), 1e-4)
        omega = 6.0 / (zeta * dur_s)
        stiffness = m * omega * omega
        damping = 2.0 * zeta * math.sqrt(stiffness * m)
        return cls(stiffness=stiffness, damping=damping, mass=m)

    @property
    def estimated_duration_sec(self) -> float:
        m = max(self.mass, 1e-4)
        k = max(self.stiffness, 1e-4)
        omega = math.sqrt(k / m)
        zeta = self.damping / (2.0 * math.sqrt(k * m))
        decay = max(zeta * omega, 0.25)
        return min(max(6.0 / decay, 0.01), 30.0)


@dataclass(frozen=True, slots=True)
class Image:
    path: str | None = None
    rgba: bytes | None = None
    width: int = 0
    height: int = 0
    fit: str = "cover"
    opacity: float = 1.0
    tint: Oklab | Oklch | str | None = None

    @classmethod
    def from_file(
        cls,
        path: str,
        fit: str = "cover",
        opacity: float = 1.0,
        tint: Oklab | Oklch | str | None = None,
    ) -> Image:
        return cls(path=path, fit=fit, opacity=float(opacity), tint=tint)

    @classmethod
    def from_rgba(
        cls,
        width: int,
        height: int,
        rgba: bytes,
        fit: str = "cover",
        opacity: float = 1.0,
        tint: Oklab | Oklch | str | None = None,
    ) -> Image:
        return cls(
            rgba=rgba,
            width=int(width),
            height=int(height),
            fit=fit,
            opacity=float(opacity),
            tint=tint,
        )


@dataclass(frozen=True, slots=True)
class Video:
    path: str
    autoplay: bool = True
    loop: bool = True
    fit: str = "cover"
    opacity: float = 1.0
    width: int = 640
    height: int = 360


@dataclass(frozen=True, slots=True)
class Audio:
    path: str | None = None
    preset: str | None = None
    volume: float = 1.0
    pan: float = 0.0
    rate: float = 1.0
    loop: bool = False
    preserve_pitch: bool = True

    @classmethod
    def from_file(
        cls,
        path: str,
        *,
        volume: float = 1.0,
        pan: float = 0.0,
        rate: float = 1.0,
        loop: bool = False,
        preserve_pitch: bool = True,
    ) -> Audio:
        return cls(
            path=path,
            volume=float(volume),
            pan=float(pan),
            rate=float(rate),
            loop=bool(loop),
            preserve_pitch=bool(preserve_pitch),
        )

    @classmethod
    def from_preset(
        cls,
        name: str,
        *,
        volume: float = 1.0,
        pan: float = 0.0,
        rate: float = 1.0,
        loop: bool = False,
        preserve_pitch: bool = True,
    ) -> Audio:
        return cls(
            preset=name,
            volume=float(volume),
            pan=float(pan),
            rate=float(rate),
            loop=bool(loop),
            preserve_pitch=bool(preserve_pitch),
        )


class ResizeEdge(IntEnum):
    NORTH = 0
    SOUTH = 1
    EAST = 2
    WEST = 3
    NORTH_WEST = 4
    NORTH_EAST = 5
    SOUTH_WEST = 6
    SOUTH_EAST = 7


class WindowRole(IntEnum):
    """Composable window-chrome role attachable to any MorphCore Element."""

    NONE = 0
    DRAG_MOVE = 1
    RESIZE_N = 2
    RESIZE_S = 3
    RESIZE_E = 4
    RESIZE_W = 5
    RESIZE_NW = 6
    RESIZE_NE = 7
    RESIZE_SW = 8
    RESIZE_SE = 9
    CLOSE = 10
    MINIMIZE = 11
    MAXIMIZE_TOGGLE = 12
    TOGGLE_FRAMELESS = 13
    TOGGLE_ALWAYS_ON_TOP = 14


@dataclass(frozen=True, slots=True)
class Event:
    type: str
    target: Any
    node_id: int
    x: float = 0.0
    y: float = 0.0
    data: Any = None


_LEN_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z%]*)\s*$")


def resolve_length(
    val: float | int | str,
    parent_size: float,
    viewport_width: float,
    viewport_height: float,
    engine: Engine | None = None,
    element_font_px: float = 16.0,
    root_font_px: float = 16.0,
) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = val.strip()
    m = _LEN_RE.match(s)
    if m:
        num = float(m.group(1))
        unit = m.group(2).lower()
        if unit in ("", "dp", "px"):
            return num
        if unit == "%":
            return num * 0.01 * parent_size
        if unit == "vw":
            return num * 0.01 * viewport_width
        if unit == "vh":
            return num * 0.01 * viewport_height
        if unit == "vmin":
            return num * 0.01 * min(viewport_width, viewport_height)
        if unit == "vmax":
            return num * 0.01 * max(viewport_width, viewport_height)
        if unit == "em":
            return num * element_font_px
        if unit == "rem":
            return num * root_font_px

    if engine is not None:
        return engine.resolve_length(s, parent_size, element_font_px, root_font_px)
    raise ValueError(f"unsupported length expression without engine: {val!r}")
