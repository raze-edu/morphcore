"""Dynamic, sortable, filterable & inline-editable Table widget (`EditableTable`)."""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass
import io
from typing import TYPE_CHECKING, Any

from .element import Element, FillLike, LenLike
from .themes import Style, Theme, Token
from .types import Event, Shape
from .widgets import Widget

if TYPE_CHECKING:
    from .app import App


@dataclass(slots=True)
class Column:
    key: str
    title: str | None = None
    width: float = 140.0
    editable: bool = True
    formatter: Callable[[Any], str] | None = None
    validator: Callable[[str], Any] | None = None

    @property
    def header(self) -> str:
        return self.title if self.title is not None else self.key


class EditableTable(Widget):
    """Dynamic morphable table with sort, filter, add/remove rows/columns & inline editing."""

    def __init__(
        self,
        columns: list[Column | str],
        rows: list[dict[str, Any]] | None = None,
        *,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] | None = None,
        row_height: float = 38.0,
        header_height: float = 42.0,
        max_visible_rows: int = 12,
        fill: FillLike = Token.SURFACE_ELEVATED,
        shape: Shape | None = None,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.columns: list[Column] = [
            col if isinstance(col, Column) else Column(key=col, title=col) for col in columns
        ]
        self._all_rows: list[dict[str, Any]] = [dict(r) for r in (rows or [])]
        self._view_indices: list[int] = list(range(len(self._all_rows)))
        self._filter_fn: Callable[[dict[str, Any]], bool] | None = None
        self._sort_key: str | None = None
        self._sort_desc: bool = False

        self.row_height = float(row_height)
        self.header_height = float(header_height)
        self.max_visible_rows = int(max_visible_rows)
        self.selected_row: int | None = None

        self.editing_cell: tuple[int, str] | None = None  # (source_row_idx, col_key)
        self.edit_buffer: str = ""
        self.edit_cursor: int = 0

        total_w = sum(c.width for c in self.columns) if self.columns else 300.0
        auto_h = self.header_height + max(len(self._all_rows), 2) * self.row_height + 16.0
        root = Element(
            shape=shape or Shape.squircle(radius="1.2vmin"),
            size=size if size is not None else (total_w + 16.0, auto_h),
            pos=pos,
            fill=fill,
            role="grid",
            aria_label="Editable Table",
            interactive=False,
            focusable=False,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._header_cells: list[Element] = []
        self._cell_grid: list[list[Element]] = []
        self._active_cell_target: tuple[int, int] | None = None  # (view_row_idx, col_idx)

    @property
    def rows(self) -> list[dict[str, Any]]:
        return [self._all_rows[i] for i in self._view_indices]

    def on_mount(self, app: App) -> None:
        self._rebuild_cells()

    def _recompute_view(self) -> None:
        indices = [
            i
            for i, row in enumerate(self._all_rows)
            if self._filter_fn is None or self._filter_fn(row)
        ]
        if self._sort_key is not None:
            k = self._sort_key

            def _sort_val(i: int) -> tuple[int, Any]:
                v = self._all_rows[i].get(k)
                if v is None:
                    return (2, "")
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return (0, float(v))
                return (1, str(v).lower())

            indices.sort(key=_sort_val, reverse=self._sort_desc)
        self._view_indices = indices
        self._rebuild_cells()

    def set_rows(self, rows: list[dict[str, Any]]) -> EditableTable:
        self._all_rows = [dict(r) for r in rows]
        self._recompute_view()
        return self

    def add_row(self, row: dict[str, Any]) -> int:
        idx = len(self._all_rows)
        self._all_rows.append(dict(row))
        self._recompute_view()
        self.emit("row_add", {"index": idx, "row": dict(row)})
        return idx

    def remove_row(self, row_idx: int) -> dict[str, Any]:
        removed = self._all_rows.pop(row_idx)
        if self.editing_cell and self.editing_cell[0] == row_idx:
            self.cancel_edit()
        self._recompute_view()
        self.emit("row_remove", {"index": row_idx, "row": removed})
        return removed

    def add_column(self, col: Column | str, default: Any = "") -> EditableTable:
        c = col if isinstance(col, Column) else Column(key=col, title=col)
        self.columns.append(c)
        for row in self._all_rows:
            row.setdefault(c.key, default)
        self._recompute_view()
        return self

    def remove_column(self, key: str) -> EditableTable:
        self.columns = [c for c in self.columns if c.key != key]
        for row in self._all_rows:
            row.pop(key, None)
        if self.editing_cell and self.editing_cell[1] == key:
            self.cancel_edit()
        self._recompute_view()
        return self

    def get_cell(self, row_idx: int, col_key: str) -> Any:
        return self._all_rows[row_idx].get(col_key)

    def set_cell(self, row_idx: int, col_key: str, value: Any) -> EditableTable:
        old = self._all_rows[row_idx].get(col_key)
        self._all_rows[row_idx][col_key] = value
        self._recompute_view()
        self.emit("cell_edit", {"row": row_idx, "column": col_key, "old": old, "value": value})
        return self

    def sort_by(self, col_key: str, descending: bool | None = None) -> EditableTable:
        if descending is None:
            if self._sort_key == col_key:
                self._sort_desc = not self._sort_desc
            else:
                self._sort_key = col_key
                self._sort_desc = False
        else:
            self._sort_key = col_key
            self._sort_desc = bool(descending)
        self._recompute_view()
        self.emit("sort_change", {"column": col_key, "descending": self._sort_desc})
        return self

    def filter_rows(self, predicate: Callable[[dict[str, Any]], bool] | None) -> EditableTable:
        self._filter_fn = predicate
        self._recompute_view()
        return self

    def begin_edit(self, view_or_src_row: int, col_key: str) -> bool:
        col = next((c for c in self.columns if c.key == col_key), None)
        if col is None or not col.editable or view_or_src_row >= len(self._all_rows):
            return False
        self.editing_cell = (view_or_src_row, col_key)
        cur = self._all_rows[view_or_src_row].get(col_key, "")
        self.edit_buffer = "" if cur is None else str(cur)
        self.edit_cursor = len(self.edit_buffer)
        # Focus the visible cell matching (view_or_src_row, col_key) if mounted
        if self._app is not None and view_or_src_row in self._view_indices:
            vr = self._view_indices.index(view_or_src_row)
            ci = self.columns.index(col)
            if vr < len(self._cell_grid) and ci < len(self._cell_grid[vr]):
                self._app.set_focus(self._cell_grid[vr][ci])
        return True

    def commit_edit(self) -> Any:
        if self.editing_cell is None:
            return None
        row_idx, col_key = self.editing_cell
        col = next((c for c in self.columns if c.key == col_key), None)
        raw = self.edit_buffer
        val: Any = col.validator(raw) if (col is not None and col.validator is not None) else raw
        self.editing_cell = None
        self.set_cell(row_idx, col_key, val)
        return val

    def cancel_edit(self) -> None:
        self.editing_cell = None
        self.edit_buffer = ""
        self.edit_cursor = 0

    def _on_cell_click(self, view_row_idx: int, col_idx: int, ev: Event) -> None:
        if view_row_idx >= len(self._view_indices) or col_idx >= len(self.columns):
            return
        src_row = self._view_indices[view_row_idx]
        col = self.columns[col_idx]
        self.selected_row = src_row
        self._update_row_selection_fills()
        self.emit("row_select", {"row": src_row, "data": dict(self._all_rows[src_row])})
        self.emit("cell_click", {"row": src_row, "column": col.key}, x=ev.x, y=ev.y)
        if col.editable:
            self.begin_edit(src_row, col.key)

    def _update_row_selection_fills(self) -> None:
        for vr, row_cells in enumerate(self._cell_grid):
            if vr >= len(self._view_indices):
                break
            src_row = self._view_indices[vr]
            is_sel = self.selected_row == src_row
            fill_tok = Token.ACCENT_SUBTLE if is_sel else (
                Token.SURFACE_SUNKEN if vr % 2 == 0 else Token.SURFACE_PRIMARY
            )
            for cell in row_cells:
                cell.animate(fill=fill_tok, duration_ms=60.0)

    def _on_cell_char(self, view_row_idx: int, col_idx: int, ev: Event) -> None:
        if view_row_idx >= len(self._view_indices) or col_idx >= len(self.columns):
            return
        src_row = self._view_indices[view_row_idx]
        col = self.columns[col_idx]
        if self.editing_cell != (src_row, col.key):
            if not self.begin_edit(src_row, col.key):
                return
        ch = str(ev.data or "")
        if ch == "\n":
            self.commit_edit()
            return
        c = self.edit_cursor
        self.edit_buffer = self.edit_buffer[:c] + ch + self.edit_buffer[c:]
        self.edit_cursor = c + len(ch)

    def _on_cell_key(self, view_row_idx: int, col_idx: int, ev: Event) -> None:
        key = str(ev.data or "")
        if key == "Enter":
            self.commit_edit()
        elif key == "Escape":
            self.cancel_edit()
        elif key == "Backspace" and self.editing_cell is not None:
            if self.edit_cursor > 0:
                c = self.edit_cursor
                self.edit_buffer = self.edit_buffer[: c - 1] + self.edit_buffer[c:]
                self.edit_cursor = c - 1
        elif key == "Delete" and self.editing_cell is not None:
            c = self.edit_cursor
            if c < len(self.edit_buffer):
                self.edit_buffer = self.edit_buffer[:c] + self.edit_buffer[c + 1 :]
        elif key == "ArrowLeft" and self.editing_cell is not None:
            self.edit_cursor = max(0, self.edit_cursor - 1)
        elif key == "ArrowRight" and self.editing_cell is not None:
            self.edit_cursor = min(len(self.edit_buffer), self.edit_cursor + 1)
        elif key == "Home" and self.editing_cell is not None:
            self.edit_cursor = 0
        elif key == "End" and self.editing_cell is not None:
            self.edit_cursor = len(self.edit_buffer)

    def _rebuild_cells(self) -> None:
        if self._app is None:
            return
        cx, cy, hw, hh = self._root_box(self._app)
        pad = 8.0
        left = cx - hw + pad
        top = cy - hh + pad
        usable_w = max(hw * 2.0 - pad * 2.0, 40.0)
        sum_w = sum(c.width for c in self.columns) or usable_w
        scale_x = usable_w / sum_w

        # Ensure header pool
        while len(self._header_cells) < len(self.columns):
            ci = len(self._header_cells)
            h_el = Element(
                shape=Shape.rect(radius=4.0),
                size=(100.0, self.header_height - 2.0),
                pos=(cx, top + self.header_height * 0.5),
                fill=Token.SURFACE_SECONDARY,
                interactive=True,
                focusable=True,
                visible=False,
                z_index=self.root.z_index + 2,
                aria_label=f"Header {ci}",
            )
            self.root.add(h_el)
            self._header_cells.append(h_el)

        x_cur = left
        col_x_centers: list[tuple[float, float]] = []
        for ci, col in enumerate(self.columns):
            cw = max(col.width * scale_x, 24.0)
            col_cx = x_cur + cw * 0.5
            col_x_centers.append((col_cx, cw))
            h_el = self._header_cells[ci]
            h_el.set_visible(True)
            h_el.set_aria_label(col.header)
            h_el._handlers["click"] = [lambda _ev, k=col.key: self.sort_by(k)]
            if h_el._node_id == 0:
                h_el.pos = (col_cx, top + self.header_height * 0.5)
                h_el.size = (cw - 2.0, self.header_height - 2.0)
            else:
                h_el.animate(
                    pos=(col_cx, top + self.header_height * 0.5),
                    size=(cw - 2.0, self.header_height - 2.0),
                    duration_ms=100.0,
                )
            x_cur += cw
        for ci in range(len(self.columns), len(self._header_cells)):
            self._header_cells[ci].set_visible(False)

        vis_rows = self._view_indices[: self.max_visible_rows]
        while len(self._cell_grid) < len(vis_rows):
            self._cell_grid.append([])

        for vr_idx, src_idx in enumerate(vis_rows):
            row_els = self._cell_grid[vr_idx]
            while len(row_els) < len(self.columns):
                ci = len(row_els)
                cel = Element(
                    shape=Shape.rect(radius=3.0),
                    size=(100.0, self.row_height - 2.0),
                    pos=(cx, cy),
                    fill=Token.SURFACE_PRIMARY if vr_idx % 2 == 0 else Token.SURFACE_SUNKEN,
                    role="textbox",
                    interactive=True,
                    focusable=True,
                    visible=False,
                    z_index=self.root.z_index + 2,
                )
                cel.on("click", lambda ev, r=vr_idx, c=ci: self._on_cell_click(r, c, ev))
                cel.on("char", lambda ev, r=vr_idx, c=ci: self._on_cell_char(r, c, ev))
                cel.on("key", lambda ev, r=vr_idx, c=ci: self._on_cell_key(r, c, ev))
                self.root.add(cel)
                row_els.append(cel)

            ry = top + self.header_height + (vr_idx + 0.5) * self.row_height
            for ci, col in enumerate(self.columns):
                col_cx, cw = col_x_centers[ci]
                cel = row_els[ci]
                is_editing = self.editing_cell == (src_idx, col.key)
                cell_fill = (
                    Token.ACCENT_SUBTLE
                    if is_editing
                    else (Token.SURFACE_PRIMARY if vr_idx % 2 == 0 else Token.SURFACE_SUNKEN)
                )
                cel.set_visible(True)
                if cel._node_id == 0:
                    cel.pos = (col_cx, ry)
                    cel.size = (cw - 2.0, self.row_height - 2.0)
                    cel.fill = cell_fill
                else:
                    cel.animate(
                        pos=(col_cx, ry),
                        size=(cw - 2.0, self.row_height - 2.0),
                        fill=cell_fill,
                        duration_ms=90.0,
                    )
            for ci in range(len(self.columns), len(row_els)):
                row_els[ci].set_visible(False)

        for vr_idx in range(len(vis_rows), len(self._cell_grid)):
            for cel in self._cell_grid[vr_idx]:
                cel.set_visible(False)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all_rows]

    def to_csv(self) -> str:
        buf = io.StringIO()
        keys = [c.key for c in self.columns]
        writer = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in self._all_rows:
            writer.writerow(r)
        return buf.getvalue()

    def collect_text_overlays(self, app: App) -> None:
        st = self.root.effective_style()
        cx, cy, hw, hh = self._root_box(app)
        pad = 8.0
        left = cx - hw + pad
        top = cy - hh + pad
        usable_w = max(hw * 2.0 - pad * 2.0, 40.0)
        sum_w = sum(c.width for c in self.columns) or usable_w
        scale_x = usable_w / sum_w

        fg = self._resolve_color(app, Token.TEXT_PRIMARY)
        muted = self._resolve_color(app, Token.TEXT_SECONDARY)

        x_cur = left
        col_lefts: list[float] = []
        for col in self.columns:
            cw = max(col.width * scale_x, 24.0)
            col_lefts.append(x_cur + 8.0)
            sort_mark = ""
            if self._sort_key == col.key:
                sort_mark = " v" if self._sort_desc else " ^"
            app._engine.add_text_overlay(
                f"{col.header}{sort_mark}",
                x=x_cur + 8.0,
                y=top + self.header_height * 0.5 + 5.0,
                font_family=st.font_family,
                font_size=max(st.font_size * 0.9, 12.0),
                bold=True,
                color_oklab=fg,
                layer=self.root.z_index + 4,
            )
            x_cur += cw

        for vr_idx, src_idx in enumerate(self._view_indices[: self.max_visible_rows]):
            ry = top + self.header_height + (vr_idx + 0.5) * self.row_height + 5.0
            row = self._all_rows[src_idx]
            for ci, col in enumerate(self.columns):
                if self.editing_cell == (src_idx, col.key):
                    c = min(max(self.edit_cursor, 0), len(self.edit_buffer))
                    txt = self.edit_buffer[:c] + "|" + self.edit_buffer[c:]
                else:
                    raw = row.get(col.key, "")
                    txt = col.formatter(raw) if col.formatter is not None else str(raw)
                app._engine.add_text_overlay(
                    txt,
                    x=col_lefts[ci],
                    y=ry,
                    font_family=st.font_family,
                    font_size=max(st.font_size * 0.85, 11.0),
                    color_oklab=fg if col.editable else muted,
                    layer=self.root.z_index + 4,
                )
