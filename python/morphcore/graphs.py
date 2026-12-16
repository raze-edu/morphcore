"""Dynamic morphable data & network Graph widget (`bar`, `line`, `scatter`, `network`)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

from .element import Element, FillLike, LenLike
from .themes import Style, Theme, Token
from .types import Event, Oklab, Oklch, Shape
from .widgets import Widget

if TYPE_CHECKING:
    from .app import App


@dataclass(slots=True)
class DataSeries:
    name: str
    values: list[float] | list[tuple[float, float]]
    color: Token | Oklab | Oklch | str = Token.ACCENT_PRIMARY


@dataclass(slots=True)
class GraphNode:
    id: str
    label: str
    x: float
    y: float
    value: float = 1.0
    color: Token | Oklab | Oklch | str = Token.ACCENT_PRIMARY


@dataclass(slots=True)
class GraphEdge:
    source: str
    target: str
    weight: float = 1.0
    color: Token | Oklab | Oklch | str = Token.BORDER_STRONG


_SERIES_TOKENS = [
    Token.ACCENT_PRIMARY,
    Token.SUCCESS,
    Token.INFO,
    Token.WARNING,
    Token.DANGER,
]


class Graph(Widget):
    """Dynamic morphable graph/chart widget supporting `bar`, `line`, `scatter`, and `network`."""

    def __init__(
        self,
        *,
        kind: str = "bar",
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        series: list[DataSeries] | None = None,
        nodes: list[GraphNode] | None = None,
        edges: list[GraphEdge] | None = None,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (480.0, 300.0),
        anchor: str = "center",
        fill: FillLike = Token.SURFACE_ELEVATED,
        shape: Shape | None = None,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.kind = kind.lower()
        self.title = title
        self.x_label = x_label
        self.y_label = y_label
        self.series: list[DataSeries] = list(series) if series else []
        self.nodes: list[GraphNode] = list(nodes) if nodes else []
        self.edges: list[GraphEdge] = list(edges) if edges else []

        root = Element(
            shape=shape or Shape.squircle(radius="1.5vmin"),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=fill,
            role="figure",
            aria_label=title or f"{self.kind} graph",
            interactive=False,
            focusable=False,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._mark_pool: list[Element] = []
        self._edge_pool: list[Element] = []
        self._axis_pool: list[Element] = []
        self._label_positions: list[tuple[str, float, float]] = []

    def on_mount(self, app: App) -> None:
        self._sync_marks()

    def set_kind(self, kind: str) -> Graph:
        self.kind = kind.lower()
        self._sync_marks()
        return self

    def set_series(self, series: list[DataSeries]) -> Graph:
        self.series = list(series)
        self._sync_marks()
        return self

    def update_point(self, series_idx: int, index: int, value: float | tuple[float, float]) -> Graph:
        vals = list(self.series[series_idx].values)
        vals[index] = value
        self.series[series_idx].values = vals
        self._sync_marks()
        return self

    def set_network(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> Graph:
        self.kind = "network"
        self.nodes = list(nodes)
        self.edges = list(edges)
        self._sync_marks()
        return self

    def _ensure_mark_pool(self, count: int) -> None:
        cx, cy, _, _ = self._root_box(self._app)  # type: ignore[arg-type]
        while len(self._mark_pool) < count:
            idx = len(self._mark_pool)
            el = Element(
                shape=Shape.rect(radius=4.0),
                size=(16.0, 16.0),
                pos=(cx, cy),
                fill=Token.ACCENT_PRIMARY,
                interactive=True,
                focusable=True,
                visible=False,
                z_index=self.root.z_index + 3,
                aria_label=f"Graph item {idx}",
            )
            self.root.add(el)
            self._mark_pool.append(el)

    def _ensure_edge_pool(self, count: int) -> None:
        cx, cy, _, _ = self._root_box(self._app)  # type: ignore[arg-type]
        while len(self._edge_pool) < count:
            el = Element(
                shape=Shape.capsule(),
                size=(20.0, 3.0),
                pos=(cx, cy),
                fill=Token.BORDER_STRONG,
                interactive=False,
                focusable=False,
                visible=False,
                z_index=self.root.z_index + 2,
            )
            self.root.add(el)
            self._edge_pool.append(el)

    def _ensure_axis_pool(self, count: int) -> None:
        cx, cy, _, _ = self._root_box(self._app)  # type: ignore[arg-type]
        while len(self._axis_pool) < count:
            el = Element(
                shape=Shape.rect(),
                size=(10.0, 1.5),
                pos=(cx, cy),
                fill=Token.BORDER_SUBTLE,
                interactive=False,
                focusable=False,
                visible=False,
                z_index=self.root.z_index + 1,
            )
            self.root.add(el)
            self._axis_pool.append(el)

    def _sync_marks(self) -> None:
        if self._app is None:
            return
        cx, cy, hw, hh = self._root_box(self._app)
        pad_l = 48.0
        pad_r = 24.0
        pad_t = 44.0 if self.title else 24.0
        pad_b = 40.0
        plot_l = cx - hw + pad_l
        plot_r = cx + hw - pad_r
        plot_t = cy - hh + pad_t
        plot_b = cy + hh - pad_b
        plot_w = max(plot_r - plot_l, 20.0)
        plot_h = max(plot_b - plot_t, 20.0)

        self._label_positions.clear()
        mark_idx = 0
        edge_idx = 0
        axis_idx = 0

        if self.kind == "network":
            node_coords: dict[str, tuple[float, float]] = {}
            for nd in self.nodes:
                nx = plot_l + min(max(nd.x, 0.0), 1.0) * plot_w
                ny = plot_t + min(max(nd.y, 0.0), 1.0) * plot_h
                node_coords[nd.id] = (nx, ny)

            self._ensure_edge_pool(len(self.edges))
            for edge in self.edges:
                if edge.source in node_coords and edge.target in node_coords:
                    x1, y1 = node_coords[edge.source]
                    x2, y2 = node_coords[edge.target]
                    dx, dy = x2 - x1, y2 - y1
                    dist = max(math.hypot(dx, dy), 2.0)
                    angle = math.atan2(dy, dx)
                    el = self._edge_pool[edge_idx]
                    el.set_visible(True)
                    el.animate(
                        pos=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                        size=(dist, max(2.0 * edge.weight, 2.0)),
                        rotation=angle,
                        fill=edge.color,
                        duration_ms=180.0,
                    )
                    edge_idx += 1

            self._ensure_mark_pool(len(self.nodes))
            for nd in self.nodes:
                nx, ny = node_coords[nd.id]
                d = max(18.0, 26.0 * max(nd.value, 0.5))
                el = self._mark_pool[mark_idx]
                el.set_visible(True)
                el.set_aria_label(nd.label)
                el._handlers["click"] = [
                    lambda ev, node=nd: self.emit(
                        "node_click",
                        node,
                        x=ev.x,
                        y=ev.y,
                    )
                ]
                if el._node_id == 0:
                    el.shape, el.pos, el.size, el.fill = Shape.circle(), (nx, ny), (d, d), nd.color
                else:
                    el.animate(
                        shape=Shape.circle(),
                        pos=(nx, ny),
                        size=(d, d),
                        fill=nd.color,
                        duration_ms=200.0,
                    )
                self._label_positions.append((nd.label, nx, ny + d * 0.5 + 14.0))
                mark_idx += 1
        else:
            # Tabulate (x, y) series
            parsed: list[tuple[int, DataSeries, list[tuple[float, float]]]] = []
            xs: list[float] = []
            ys: list[float] = []
            for s_idx, ser in enumerate(self.series):
                pts: list[tuple[float, float]] = []
                for p_idx, item in enumerate(ser.values):
                    if isinstance(item, tuple):
                        px, py = float(item[0]), float(item[1])
                    else:
                        px, py = float(p_idx), float(item)
                    pts.append((px, py))
                    xs.append(px)
                    ys.append(py)
                parsed.append((s_idx, ser, pts))

            min_x = min(xs) if xs else 0.0
            max_x = max(xs) if xs else 1.0
            if math.isclose(min_x, max_x):
                max_x = min_x + 1.0
            min_y = min(0.0, min(ys)) if self.kind == "bar" and ys else (min(ys) if ys else 0.0)
            max_y = max(ys) if ys else 1.0
            if math.isclose(min_y, max_y):
                max_y = min_y + 1.0

            total_marks = sum(len(pts) for _, _, pts in parsed)
            total_edges = sum(max(len(pts) - 1, 0) for _, _, pts in parsed) if self.kind == "line" else 0
            self._ensure_mark_pool(total_marks)
            self._ensure_edge_pool(total_edges)
            self._ensure_axis_pool(7)  # 5 horizontal gridlines + Y-axis + X-axis

            # Draw 5 horizontal scale gridlines + Y-axis tick labels
            for step in range(5):
                frac = step / 4.0
                val = min_y + frac * (max_y - min_y)
                gy = plot_b - frac * plot_h
                g_el = self._axis_pool[axis_idx]
                g_el.set_visible(True)
                if g_el._node_id == 0:
                    g_el.pos, g_el.size, g_el.fill = (plot_l + plot_w * 0.5, gy), (plot_w, 1.0), Token.BORDER_SUBTLE
                else:
                    g_el.animate(pos=(plot_l + plot_w * 0.5, gy), size=(plot_w, 1.0), fill=Token.BORDER_SUBTLE, duration_ms=120.0)
                axis_idx += 1
                self._label_positions.append((f"{val:.1f}", plot_l - 22.0, gy + 4.0))

            # Left Y-axis & Bottom X-axis lines
            y_ax = self._axis_pool[axis_idx]
            y_ax.set_visible(True)
            if y_ax._node_id == 0:
                y_ax.pos, y_ax.size, y_ax.fill = (plot_l, plot_t + plot_h * 0.5), (1.8, plot_h), Token.BORDER_STRONG
            else:
                y_ax.animate(pos=(plot_l, plot_t + plot_h * 0.5), size=(1.8, plot_h), fill=Token.BORDER_STRONG, duration_ms=120.0)
            axis_idx += 1

            x_ax = self._axis_pool[axis_idx]
            x_ax.set_visible(True)
            if x_ax._node_id == 0:
                x_ax.pos, x_ax.size, x_ax.fill = (plot_l + plot_w * 0.5, plot_b), (plot_w, 1.8), Token.BORDER_STRONG
            else:
                x_ax.animate(pos=(plot_l + plot_w * 0.5, plot_b), size=(plot_w, 1.8), fill=Token.BORDER_STRONG, duration_ms=120.0)
            axis_idx += 1

            n_series = max(len(parsed), 1)
            for s_idx, ser, pts in parsed:
                col = ser.color if ser.color is not None else _SERIES_TOKENS[s_idx % len(_SERIES_TOKENS)]
                mapped: list[tuple[float, float]] = []
                n_pts = max(len(pts), 1)
                slot_w = plot_w / n_pts
                bar_w = max((slot_w * 0.72) / n_series, 6.0)

                for p_idx, (px, py) in enumerate(pts):
                    if self.kind == "bar":
                        bx = plot_l + (p_idx + 0.5) * slot_w + (s_idx - (n_series - 1) * 0.5) * (bar_w + 2.0)
                    else:
                        bx = plot_l + ((px - min_x) / (max_x - min_x)) * plot_w
                    by = plot_b - ((py - min_y) / (max_y - min_y)) * plot_h
                    mapped.append((bx, by))
                    if s_idx == 0:
                        self._label_positions.append((f"{px:g}", bx, plot_b + 16.0))

                    el = self._mark_pool[mark_idx]
                    el.set_visible(True)
                    el.set_aria_label(f"{ser.name} [{p_idx}]: {py:.2f}")
                    el._handlers["click"] = [
                        lambda ev, sn=ser.name, pi=p_idx, vx=px, vy=py: self.emit(
                            "point_click",
                            {"series": sn, "index": pi, "x": vx, "y": vy},
                            x=ev.x,
                            y=ev.y,
                        )
                    ]
                    if self.kind == "bar":
                        zero_y = plot_b - ((0.0 - min_y) / (max_y - min_y)) * plot_h
                        bh = max(abs(zero_y - by), 4.0)
                        t_shape, t_pos, t_size = Shape.rect(radius=4.0), (bx, (zero_y + by) * 0.5), (bar_w, bh)
                    else:
                        t_shape, t_pos, t_size = Shape.circle(), (bx, by), (12.0, 12.0)
                    if el._node_id == 0:
                        el.shape, el.pos, el.size, el.fill, el.rotation = t_shape, t_pos, t_size, col, 0.0
                    else:
                        el.animate(
                            shape=t_shape,
                            pos=t_pos,
                            size=t_size,
                            fill=col,
                            rotation=0.0,
                            duration_ms=200.0,
                        )
                    mark_idx += 1

                if self.kind == "line":
                    for i in range(len(mapped) - 1):
                        x1, y1 = mapped[i]
                        x2, y2 = mapped[i + 1]
                        dx, dy = x2 - x1, y2 - y1
                        dist = max(math.hypot(dx, dy), 2.0)
                        ang = math.atan2(dy, dx)
                        edge_el = self._edge_pool[edge_idx]
                        edge_el.set_visible(True)
                        if edge_el._node_id == 0:
                            edge_el.pos = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
                            edge_el.size = (dist, 3.0)
                            edge_el.rotation = ang
                            edge_el.fill = col
                        else:
                            edge_el.animate(
                                pos=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                                size=(dist, 3.0),
                                rotation=ang,
                                fill=col,
                                duration_ms=200.0,
                            )
                        edge_idx += 1

        for idx in range(mark_idx, len(self._mark_pool)):
            self._mark_pool[idx].set_visible(False)
        for idx in range(edge_idx, len(self._edge_pool)):
            self._edge_pool[idx].set_visible(False)
        for idx in range(axis_idx, len(self._axis_pool)):
            self._axis_pool[idx].set_visible(False)

    def collect_text_overlays(self, app: App) -> None:
        st = self.root.effective_style()
        cx, cy, _, hh = self._root_box(app)
        fg = self._resolve_color(app, Token.TEXT_PRIMARY)
        muted = self._resolve_color(app, Token.TEXT_SECONDARY)
        if self.title:
            app._engine.add_text_overlay(
                self.title,
                x=cx,
                y=cy - hh + 22.0,
                font_family=st.font_family,
                font_size=max(st.font_size, 15.0),
                bold=True,
                color_oklab=fg,
                align="center",
                layer=self.root.z_index + 5,
            )
        if self.x_label:
            app._engine.add_text_overlay(
                self.x_label,
                x=cx,
                y=cy + hh - 10.0,
                font_family=st.font_family,
                font_size=max(st.font_size * 0.8, 11.0),
                color_oklab=muted,
                align="center",
                layer=self.root.z_index + 5,
            )
        for txt, lx, ly in self._label_positions:
            app._engine.add_text_overlay(
                txt,
                x=lx,
                y=ly,
                font_family=st.font_family,
                font_size=11.5,
                color_oklab=muted,
                align="center",
                layer=self.root.z_index + 5,
            )
