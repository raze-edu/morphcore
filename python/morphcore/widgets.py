"""Composable Python Widgets (`Block`s), input controls, media players & theme editor."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .element import AnimationHandle, Element, FillLike, LenLike, _coerce_tint
from .state import Computed, State
from .themes import Style, Theme, Token
from .types import Audio, Event, Image, Oklab, Oklch, Shape, Spring, Video, resolve_length

if TYPE_CHECKING:
    from .app import App, AudioVoice, VoiceState


class Widget:
    """Base class for composable MorphCore Python widget blocks with lifecycle, state, and events."""

    def __init__(self, root: Element) -> None:
        self.root = root
        self._app: App | None = None
        self._mounted: bool = False
        self._handlers: dict[str, list[Callable[[Event], Any]]] = {}
        self._cleanup: list[Callable[[], None]] = []
        self._child_widgets: list[Widget] = []

    @property
    def node_id(self) -> int:
        return self.root.node_id

    @property
    def pos(self) -> tuple[LenLike, LenLike]:
        return self.root.pos

    @property
    def size(self) -> tuple[LenLike, LenLike]:
        return self.root.size

    @property
    def visible(self) -> bool:
        return self.root.visible

    def set_visible(self, visible: bool) -> Widget:
        self.root.set_visible(visible)
        return self

    def add(self, child: Element | Widget) -> Any:
        if isinstance(child, Widget):
            self._child_widgets.append(child)
        return self.root.add(child)

    def _on_mount(self, app: App) -> None:
        self._app = app
        if not self._mounted:
            self._mounted = True
            self.on_mount(app)
        for cw in self._child_widgets:
            app._register_widget(cw)

    def on_mount(self, app: App) -> None:
        """Override in subclasses to run logic once attached to an `App`."""

    def unmount(self) -> None:
        for unsub in self._cleanup:
            unsub()
        self._cleanup.clear()
        for cw in self._child_widgets:
            cw.unmount()
        if self._app is not None:
            self._app._unregister_widget(self)
        self._mounted = False

    def on(self, event_type: str, callback: Callable[[Event], Any]) -> Widget:
        self._handlers.setdefault(event_type, []).append(callback)
        return self

    def emit(self, event_type: str, data: Any = None, *, x: float = 0.0, y: float = 0.0) -> None:
        ev = Event(type=event_type, target=self, node_id=self.root._node_id, x=x, y=y, data=data)
        for cb in list(self._handlers.get(event_type, ())):
            cb(ev)

    def bind_state(
        self,
        state: State[Any] | Computed[Any],
        callback: Callable[[Any], Any],
        immediate: bool = True,
    ) -> Widget:
        unsub = state.subscribe(callback, immediate=immediate)
        self._cleanup.append(unsub)
        return self

    def set_theme(self, theme: Theme | None) -> Widget:
        self.root.set_theme(theme)
        return self

    def set_style(self, style: Style | None) -> Widget:
        self.root.set_style(style)
        return self

    def animate(self, **kwargs: Any) -> AnimationHandle:
        return self.root.animate(**kwargs)

    def morph_to(self, shape: Shape, **kwargs: Any) -> AnimationHandle:
        return self.root.morph_to(shape, **kwargs)

    def on_sound(self, event_type: str, audio: Audio | str, **kwargs: Any) -> Widget:
        self.root.on_sound(event_type, audio, **kwargs)
        return self

    def collect_text_overlays(self, app: App) -> None:
        """Override in subclasses to emit MSDF text overlays for rendering."""

    def _resolve_color(
        self,
        app: App,
        color: Token | Oklab | Oklch | str | None,
        fallback: Token = Token.TEXT_PRIMARY,
    ) -> tuple[float, float, float, float]:
        theme = self.root.effective_theme() or app.theme
        if color is None:
            return theme.get(fallback).to_tuple()
        if isinstance(color, Token):
            return theme.get(color).to_tuple()
        return _coerce_tint(color, self.root.opacity).to_tuple()

    def _root_box(self, app: App) -> tuple[float, float, float, float]:
        """Returns `(cx, cy, hw, hh)` in logical pixels for `self.root`."""
        nid = self.root._node_id
        if nid != 0:
            st = app._engine.node_state(nid)
            if st is not None:
                return (st[0], st[1], st[2], st[3])
        return self.root._resolve_geometry()


Block = Widget


class Paragraph(Widget):
    """Multiline wrapped text block using system/custom fonts and MSDF rendering."""

    def __init__(
        self,
        text: str | State[str] | Computed[str] = "",
        *,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (320.0, 120.0),
        anchor: str = "center",
        font_family: str | None = None,
        font_size: float | None = None,
        bold: bool | None = None,
        italic: bool | None = None,
        line_height: float | None = None,
        align: str = "left",
        max_width: float | None = None,
        color: Token | Oklab | Oklch | str | None = Token.TEXT_PRIMARY,
        fill: FillLike = None,
        shape: Shape | None = None,
        padding: float | None = None,
        z_index: int = 0,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        if isinstance(text, State):
            self.value_state = text
            computed_src = None
        elif isinstance(text, Computed):
            self.value_state = State(str(text.value), name="paragraph_computed")
            computed_src = text
        else:
            self.value_state = State(str(text), name="paragraph_text")
            computed_src = None
        root = Element(
            shape=shape or Shape.rect(radius=8.0),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=fill if fill is not None else Oklab(0.0, 0.0, 0.0, 0.0),
            interactive=False,
            focusable=False,
            role="text",
            z_index=z_index,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        if computed_src is not None:
            self.bind_state(computed_src, lambda v: self.value_state.set(str(v)), immediate=False)
        self.font_family = font_family
        self.font_size = font_size
        self.bold = bold
        self.italic = italic
        self.line_height = line_height
        self.align = align
        self.max_width = max_width
        self.color = color
        self.padding = padding

    @property
    def text(self) -> str:
        return self.value_state.value

    def set_text(self, value: str) -> Paragraph:
        self.value_state.set(str(value))
        return self

    def _font_params(self) -> tuple[str, float, bool, bool, float, float]:
        st = self.root.effective_style()
        return (
            self.font_family if self.font_family is not None else st.font_family,
            self.font_size if self.font_size is not None else st.font_size,
            self.bold if self.bold is not None else st.bold,
            self.italic if self.italic is not None else st.italic,
            self.line_height if self.line_height is not None else st.line_height,
            self.padding if self.padding is not None else st.padding,
        )

    def measure(self, app: App) -> tuple[float, float, list[tuple[str, float, float]]]:
        family, fsize, bold, italic, lh, pad = self._font_params()
        _, _, hw, _ = self._root_box(app)
        mw = self.max_width if self.max_width is not None else max(hw * 2.0 - pad * 2.0, 20.0)
        return app.measure_paragraph(
            self.text,
            font_family=family,
            font_size=fsize,
            bold=bold,
            italic=italic,
            max_width=mw,
            line_height=lh,
            align=self.align,
        )

    def collect_text_overlays(self, app: App) -> None:
        if not self.text:
            return
        cx, cy, hw, hh = self._root_box(app)
        family, fsize, bold, italic, lh, pad = self._font_params()
        mw = self.max_width if self.max_width is not None else max(hw * 2.0 - pad * 2.0, 20.0)
        col = self._resolve_color(app, self.color, Token.TEXT_PRIMARY)
        if self.align.lower() == "center":
            x = cx
        elif self.align.lower() == "right":
            x = cx + hw - pad
        else:
            x = cx - hw + pad
        y = cy - hh + pad + fsize * 0.85
        app._engine.add_text_overlay(
            self.text,
            x=x,
            y=y,
            font_family=family,
            font_size=fsize,
            bold=bold,
            italic=italic,
            color_oklab=col,
            max_width=mw,
            line_height=lh,
            align=self.align,
            layer=self.root.z_index + 1,
        )


class TextField(Widget):
    """Interactive morphable text input (`role='textbox'`) with cursor, selection & reactive state."""

    def __init__(
        self,
        value: str | State[str] = "",
        *,
        placeholder: str = "",
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (260.0, 44.0),
        anchor: str = "center",
        font_family: str | None = None,
        font_size: float | None = None,
        multiline: bool = False,
        password: bool = False,
        max_length: int | None = None,
        read_only: bool = False,
        fill: FillLike = Token.SURFACE_SUNKEN,
        shape: Shape | None = None,
        tab_index: int = 0,
        aria_label: str | None = None,
        sound: Audio | str | None = None,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.value_state: State[str] = (
            value if isinstance(value, State) else State(str(value), name="textfield_value")
        )
        self.placeholder = placeholder
        self.font_family = font_family
        self.font_size = font_size
        self.multiline = multiline
        self.password = password
        self.max_length = max_length
        self.read_only = read_only
        self.cursor: int = len(self.value_state.value)
        self.selection: tuple[int, int] | None = None
        self.focused: bool = False
        self.sound = sound

        root = Element(
            shape=shape or Shape.squircle(radius="1.2vmin"),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=fill,
            aria_label=aria_label or placeholder or "TextField",
            role="textbox",
            interactive=True,
            focusable=True,
            tab_index=tab_index,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        root.on("focus", self._on_focus)
        root.on("blur", self._on_blur)
        root.on("char", self._on_char)
        root.on("key", self._on_key)

    @property
    def text(self) -> str:
        return self.value_state.value

    def set_text(self, value: str) -> TextField:
        txt = str(value)
        if self.max_length is not None:
            txt = txt[: self.max_length]
        self.value_state.set(txt)
        self.cursor = min(self.cursor, len(txt))
        self.selection = None
        return self

    def display_text(self) -> str:
        txt = self.value_state.value
        return "*" * len(txt) if self.password else txt

    def select_all(self) -> None:
        n = len(self.value_state.value)
        if n > 0:
            self.selection = (0, n)
            self.cursor = n

    def _delete_selection(self) -> bool:
        if self.selection is None:
            return False
        a, b = min(self.selection), max(self.selection)
        self.selection = None
        if a == b:
            return False
        cur = self.value_state.value
        self.value_state.set(cur[:a] + cur[b:])
        self.cursor = a
        return True

    def insert(self, s: str) -> None:
        if self.read_only:
            return
        self._delete_selection()
        cur = self.value_state.value
        new_val = cur[: self.cursor] + s + cur[self.cursor :]
        if self.max_length is not None and len(new_val) > self.max_length:
            avail = max(self.max_length - len(cur), 0)
            s = s[:avail]
            new_val = cur[: self.cursor] + s + cur[self.cursor :]
        if new_val != cur:
            self.value_state.set(new_val)
            self.cursor += len(s)
            self.emit("change", new_val)

    def backspace(self) -> None:
        if self.read_only:
            return
        if self._delete_selection():
            self.emit("change", self.value_state.value)
            return
        if self.cursor > 0:
            cur = self.value_state.value
            new_val = cur[: self.cursor - 1] + cur[self.cursor :]
            self.cursor -= 1
            self.value_state.set(new_val)
            self.emit("change", new_val)

    def delete_forward(self) -> None:
        if self.read_only:
            return
        if self._delete_selection():
            self.emit("change", self.value_state.value)
            return
        cur = self.value_state.value
        if self.cursor < len(cur):
            new_val = cur[: self.cursor] + cur[self.cursor + 1 :]
            self.value_state.set(new_val)
            self.emit("change", new_val)

    def _on_focus(self, ev: Event) -> None:
        self.focused = True
        self.emit("focus", ev.data)

    def _on_blur(self, ev: Event) -> None:
        self.focused = False
        self.emit("blur", ev.data)

    def _on_char(self, ev: Event) -> None:
        ch = str(ev.data or "")
        if ch == "\n" and not self.multiline:
            self.emit("submit", self.value_state.value)
            return
        self.insert(ch)
        if self.sound and self._app is not None:
            self._app.play_audio(self.sound)

    def _on_key(self, ev: Event) -> None:
        key = str(ev.data or "")
        n = len(self.value_state.value)
        if key == "Backspace":
            self.backspace()
        elif key == "Delete":
            self.delete_forward()
        elif key == "ArrowLeft":
            self.selection = None
            self.cursor = max(0, self.cursor - 1)
        elif key == "ArrowRight":
            self.selection = None
            self.cursor = min(n, self.cursor + 1)
        elif key == "Home":
            self.selection = None
            self.cursor = 0
        elif key == "End":
            self.selection = None
            self.cursor = n
        elif key == "Enter":
            if self.multiline:
                self.insert("\n")
            else:
                self.emit("submit", self.value_state.value)
        elif key == "Escape":
            self.emit("cancel", self.value_state.value)

    def collect_text_overlays(self, app: App) -> None:
        st = self.root.effective_style()
        family = self.font_family if self.font_family is not None else st.font_family
        fsize = self.font_size if self.font_size is not None else st.font_size
        cx, cy, hw, hh = self._root_box(app)

        disp = self.display_text()
        is_placeholder = len(disp) == 0 and len(self.placeholder) > 0
        shown = self.placeholder if is_placeholder else disp
        if self.focused and not is_placeholder:
            c = min(max(self.cursor, 0), len(shown))
            shown = shown[:c] + "|" + shown[c:]
        elif self.focused and is_placeholder:
            shown = "| " + self.placeholder

        if not shown:
            return
        col = self._resolve_color(
            app,
            Token.TEXT_MUTED if is_placeholder else Token.TEXT_PRIMARY,
        )
        y = (cy - hh + st.padding + fsize * 0.85) if self.multiline else (cy + fsize * 0.35)
        app._engine.add_text_overlay(
            shown,
            x=cx - hw + st.padding,
            y=y,
            font_family=family,
            font_size=fsize,
            color_oklab=col,
            max_width=max(hw * 2.0 - st.padding * 2.0, 20.0) if self.multiline else None,
            line_height=st.line_height,
            align="left",
            layer=self.root.z_index + 2,
        )


class Button(Widget):
    """Interactive morphable button block with MSDF label, click event & optional SFX."""

    def __init__(
        self,
        label: str | State[str] = "Button",
        *,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (140.0, 44.0),
        anchor: str = "center",
        shape: Shape | None = None,
        fill: FillLike = Token.ACCENT_PRIMARY,
        text_color: Token | Oklab | Oklch | str = Token.TEXT_ON_ACCENT,
        sound: Audio | str | None = None,
        tab_index: int = 0,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.label_state: State[str] = (
            label if isinstance(label, State) else State(str(label), name="button_label")
        )
        self.text_color = text_color
        self.sound = sound
        root = Element(
            shape=shape or Shape.squircle(radius="1.5vmin"),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=fill,
            aria_label=self.label_state.value,
            role="button",
            interactive=True,
            focusable=True,
            tab_index=tab_index,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        root.on("click", self._handle_click)
        root.on("activate", self._handle_click)

    def _handle_click(self, ev: Event) -> None:
        if self.sound and self._app is not None:
            self._app.play_audio(self.sound)
        self.emit("click", self.label_state.value, x=ev.x, y=ev.y)

    def collect_text_overlays(self, app: App) -> None:
        txt = self.label_state.value
        if not txt:
            return
        st = self.root.effective_style()
        cx, cy, _, _ = self._root_box(app)
        col = self._resolve_color(app, self.text_color, Token.TEXT_ON_ACCENT)
        app._engine.add_text_overlay(
            txt,
            x=cx,
            y=cy + st.font_size * 0.35,
            font_family=st.font_family,
            font_size=st.font_size,
            bold=True,
            color_oklab=col,
            align="center",
            layer=self.root.z_index + 2,
        )


class Toggle(Widget):
    """Reactive boolean switch block with morphing thumb and optional SFX."""

    def __init__(
        self,
        value: bool | State[bool] = False,
        *,
        label: str = "",
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (64.0, 34.0),
        anchor: str = "center",
        sound: Audio | str | None = None,
        tab_index: int = 0,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.value_state: State[bool] = (
            value if isinstance(value, State) else State(bool(value), name="toggle")
        )
        self.label = label
        self.sound = sound
        root = Element(
            shape=Shape.capsule(),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=Token.ACCENT_PRIMARY if self.value_state.value else Token.SURFACE_SUNKEN,
            aria_label=label or "Toggle",
            role="switch",
            interactive=True,
            focusable=True,
            tab_index=tab_index,
            z_index=3,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._thumb = Element(
            shape=Shape.circle(),
            size=(26.0, 26.0),
            pos=self._thumb_pos(self.value_state.value),
            fill=Token.TEXT_ON_ACCENT if self.value_state.value else Token.TEXT_SECONDARY,
            interactive=False,
            focusable=False,
            z_index=root.z_index + 1,
        )
        root.add(self._thumb)
        root.on("click", self._on_click)
        root.on("activate", self._on_click)
        self.bind_state(self.value_state, self._sync_visuals, immediate=False)

    def _thumb_pos(self, on: bool) -> tuple[float, float]:
        # Position only updates cleanly when resolved in float coordinates
        px, py = self.root.pos
        w = self.root.size[0]
        if isinstance(px, (int, float)) and isinstance(py, (int, float)) and isinstance(w, (int, float)):
            offset = (w * 0.5 - 17.0) * (1.0 if on else -1.0)
            return (float(px) + offset, float(py))
        return (px, py)

    def _sync_visuals(self, on: bool) -> None:
        self.root.animate(
            fill=Token.ACCENT_PRIMARY if on else Token.SURFACE_SUNKEN,
            duration_ms=160.0,
            sound=self.sound,
        )
        self._thumb.animate(
            pos=self._thumb_pos(on),
            fill=Token.TEXT_ON_ACCENT if on else Token.TEXT_SECONDARY,
            duration_ms=160.0,
        )

    def _on_click(self, _ev: Event) -> None:
        self.toggle()

    def toggle(self) -> bool:
        new_val = not self.value_state.value
        self.value_state.set(new_val)
        self.emit("change", new_val)
        return new_val


class Slider(Widget):
    """Reactive numeric slider block with click scrubbing and arrow-key adjustments."""

    def __init__(
        self,
        value: float | State[float] = 0.5,
        *,
        min_val: float = 0.0,
        max_val: float = 1.0,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (240.0, 28.0),
        anchor: str = "center",
        tab_index: int = 0,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.value_state: State[float] = (
            value if isinstance(value, State) else State(float(value), name="slider")
        )
        root = Element(
            shape=Shape.capsule(),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=Token.SURFACE_SUNKEN,
            role="slider",
            interactive=True,
            focusable=True,
            tab_index=tab_index,
            aria_label="Slider",
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._knob = Element(
            shape=Shape.circle(),
            size=(22.0, 22.0),
            pos=pos,
            fill=Token.ACCENT_PRIMARY,
            interactive=False,
            focusable=False,
            z_index=root.z_index + 1,
        )
        root.add(self._knob)
        root.on("click", self._on_click)
        root.on("key", self._on_key)

    @property
    def fraction(self) -> float:
        span = max(self.max_val - self.min_val, 1e-6)
        return min(max((self.value_state.value - self.min_val) / span, 0.0), 1.0)

    def set_value(self, val: float) -> float:
        clamped = min(max(float(val), self.min_val), self.max_val)
        self.value_state.set(clamped)
        if self._app is not None and self.root._node_id != 0:
            cx, cy, hw, _ = self._root_box(self._app)
            usable = max(hw - 12.0, 1.0)
            kx = (cx - usable) + self.fraction * (2.0 * usable)
            self._knob.animate(pos=(kx, cy), duration_ms=40.0)
        self.emit("change", clamped)
        return clamped

    def scrub_to_x(self, x: float) -> float:
        """Update slider value directly from a logical screen X coordinate (click or drag)."""
        if self._app is None:
            return self.value_state.value
        cx, _, hw, _ = self._root_box(self._app)
        if hw <= 1e-3:
            return self.value_state.value
        usable = max(hw - 12.0, 1.0)
        t = min(max((float(x) - (cx - usable)) / (2.0 * usable), 0.0), 1.0)
        return self.set_value(self.min_val + t * (self.max_val - self.min_val))

    def _on_click(self, ev: Event) -> None:
        self.scrub_to_x(ev.x)

    def _on_key(self, ev: Event) -> None:
        step = (self.max_val - self.min_val) * 0.05
        if ev.data in ("ArrowRight", "ArrowUp"):
            self.set_value(self.value_state.value + step)
        elif ev.data in ("ArrowLeft", "ArrowDown"):
            self.set_value(self.value_state.value - step)


class Dropdown(Widget):
    """Morphable dropdown menu block with reactive `selected_state` and option overlays."""

    def __init__(
        self,
        options: list[str],
        selected: str | State[str | None] | None = None,
        *,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (200.0, 40.0),
        anchor: str = "center",
        fill: FillLike = Token.SURFACE_SUNKEN,
        shape: Shape | None = None,
        z_index: int = 8,
        tab_index: int = 0,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.options = list(options)
        init_sel = selected if not isinstance(selected, State) else selected.value
        if init_sel is None and self.options:
            init_sel = self.options[0]
        self.selected_state: State[str | None] = (
            selected if isinstance(selected, State) else State(init_sel, name="dropdown_selected")
        )
        self.is_open: bool = False
        root = Element(
            shape=shape or Shape.rect(radius=8.0),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=fill,
            role="combobox",
            interactive=True,
            focusable=True,
            tab_index=tab_index,
            z_index=z_index,
            aria_label="Dropdown",
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._option_elements: list[Element] = []
        root.on("click", lambda _ev: self.toggle())
        root.on("activate", lambda _ev: self.toggle())

    def on_mount(self, app: App) -> None:
        self._rebuild_options(app)

    def _rebuild_options(self, app: App) -> None:
        cx, cy, hw, hh = self._root_box(app)
        row_h = max(hh * 2.0 - 4.0, 32.0)
        for idx, opt in enumerate(self.options):
            oy = cy + hh + row_h * (0.5 + idx) + 4.0
            el = Element(
                shape=Shape.rect(radius=6.0),
                size=(hw * 2.0, row_h),
                pos=(cx, oy),
                fill=Token.SURFACE_SECONDARY,
                interactive=True,
                focusable=True,
                visible=self.is_open,
                z_index=self.root.z_index + 5,
                aria_label=opt,
            )
            el.on("click", lambda _ev, i=idx: self.select(i))
            el.on("activate", lambda _ev, i=idx: self.select(i))
            self.root.add(el)
            self._option_elements.append(el)

    def open(self) -> None:
        self.is_open = True
        cur = self.selected_state.value
        for opt, el in zip(self.options, self._option_elements):
            el.set_visible(True)
            el.animate(
                fill=Token.ACCENT_SUBTLE if opt == cur else Token.SURFACE_ELEVATED,
                duration_ms=40.0,
            )
        self.emit("open", True)

    def close(self) -> None:
        self.is_open = False
        for el in self._option_elements:
            el.set_visible(False)
        self.emit("open", False)

    def toggle(self) -> bool:
        if self.is_open:
            self.close()
        else:
            self.open()
        return self.is_open

    def select(self, index_or_value: int | str) -> str:
        if isinstance(index_or_value, int):
            val = self.options[index_or_value]
        else:
            val = str(index_or_value)
            if val not in self.options:
                raise ValueError(f"{val!r} not in options {self.options!r}")
        self.selected_state.set(val)
        self.close()
        self.emit("select", val)
        self.emit("change", val)
        return val

    def collect_text_overlays(self, app: App) -> None:
        st = self.root.effective_style()
        cx, cy, hw, _ = self._root_box(app)
        col = self._resolve_color(app, Token.TEXT_PRIMARY)
        label = f"{self.selected_state.value or ''}  v"
        app._engine.add_text_overlay(
            label,
            x=cx - hw + st.padding,
            y=cy + st.font_size * 0.35,
            font_family=st.font_family,
            font_size=st.font_size,
            color_oklab=col,
            layer=self.root.z_index + 6,
        )
        if self.is_open:
            cur = self.selected_state.value
            for opt, el in zip(self.options, self._option_elements):
                ox, oy, ohw, _ = el._resolve_geometry()
                prefix = "[*] " if opt == cur else "    "
                app._engine.add_text_overlay(
                    f"{prefix}{opt}",
                    x=ox - ohw + st.padding,
                    y=oy + st.font_size * 0.35,
                    font_family=st.font_family,
                    font_size=st.font_size,
                    bold=(opt == cur),
                    color_oklab=col,
                    layer=el.z_index + 1,
                )


class MediaSurface(Widget):
    """Morphable object projecting an `Image` or `Video` fill onto any SDF/SVG/CSG shape."""

    def __init__(
        self,
        media: Image | Video,
        *,
        shape: Shape | None = None,
        size: tuple[LenLike, LenLike] = (320.0, 200.0),
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        anchor: str = "center",
        z_index: int = 0,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.media = media
        root = Element(
            shape=shape or Shape.squircle(radius="2vmin"),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=media,
            role="img",
            interactive=True,
            focusable=False,
            z_index=z_index,
            theme=theme,
            style=style,
        )
        super().__init__(root)

    def set_media(self, media: Image | Video, *, duration_ms: float = 160.0) -> AnimationHandle:
        self.media = media
        return self.root.animate(fill=media, duration_ms=duration_ms)


class AudioPlayer(Widget):
    """Standalone media player widget for WAV files or presets with reactive playback telemetry."""

    def __init__(
        self,
        source: Audio | str,
        *,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (280.0, 56.0),
        autoplay: bool = False,
        loop: bool = False,
        volume: float = 1.0,
        rate: float = 1.0,
        preserve_pitch: bool = True,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.source: Audio = (
            source
            if isinstance(source, Audio)
            else (
                Audio.from_preset(source, volume=volume, rate=rate, loop=loop, preserve_pitch=preserve_pitch)
                if source in ("click", "hover", "whoosh", "pop", "chime", "error", "toggle", "morph")
                else Audio.from_file(source, volume=volume, rate=rate, loop=loop, preserve_pitch=preserve_pitch)
            )
        )
        self.playing_state: State[bool] = State(False, name="audio_playing")
        self.voice: AudioVoice | None = None
        self.autoplay = autoplay
        self._volume = float(volume)
        self._pan = self.source.pan
        self._rate = float(rate)
        self._loop = bool(loop)

        root = Element(
            shape=Shape.squircle(radius="1.5vmin"),
            size=size,
            pos=pos,
            fill=Token.SURFACE_ELEVATED,
            role="region",
            aria_label="Audio Player",
            interactive=True,
            focusable=True,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        root.on("click", lambda _ev: self.toggle())

    def on_mount(self, app: App) -> None:
        if self.autoplay:
            self.play()

    def play(self) -> AudioVoice | None:
        if self._app is None:
            return None
        if self.voice is not None and self.voice.state is not None and self.voice.state.paused:
            self.voice.resume()
            self.playing_state.set(True)
            return self.voice
        self.voice = self._app.play_audio(
            self.source,
            volume=self._volume,
            pan=self._pan,
            rate=self._rate,
            loop=self._loop,
            preserve_pitch=self.source.preserve_pitch,
        )
        self.playing_state.set(True)
        self.emit("play", self.voice)
        return self.voice

    def pause(self) -> bool:
        if self.voice is None:
            return False
        ok = self.voice.pause()
        self.playing_state.set(False)
        self.emit("pause", False)
        return ok

    def resume(self) -> bool:
        if self.voice is None:
            return False
        ok = self.voice.resume()
        self.playing_state.set(True)
        self.emit("play", self.voice)
        return ok

    def toggle(self) -> bool:
        if self.playing_state.value:
            self.pause()
            return False
        self.play()
        return True

    def stop(self) -> bool:
        if self.voice is None:
            return False
        ok = self.voice.stop()
        self.playing_state.set(False)
        self.emit("stop", True)
        return ok

    def seek(self, position_sec: float) -> bool:
        return False if self.voice is None else self.voice.seek(position_sec)

    def set_volume(self, volume: float) -> None:
        self._volume = float(volume)
        if self.voice is not None:
            self.voice.set_volume(self._volume)

    def set_pan(self, pan: float) -> None:
        self._pan = float(pan)
        if self.voice is not None:
            self.voice.set_pan(self._pan)

    def set_rate(self, rate: float) -> None:
        self._rate = float(rate)
        if self.voice is not None:
            self.voice.set_rate(self._rate)

    def set_loop(self, looping: bool) -> None:
        self._loop = bool(looping)
        if self.voice is not None:
            self.voice.set_loop(self._loop)

    @property
    def voice_state(self) -> VoiceState | None:
        return None if self.voice is None else self.voice.state

    def collect_text_overlays(self, app: App) -> None:
        st = self.root.effective_style()
        cx, cy, hw, _ = self._root_box(app)
        icon = "|| Playing" if self.playing_state.value else "> Play Audio"
        col = self._resolve_color(app, Token.TEXT_PRIMARY)
        app._engine.add_text_overlay(
            icon,
            x=cx - hw + st.padding,
            y=cy + st.font_size * 0.35,
            font_family=st.font_family,
            font_size=st.font_size,
            color_oklab=col,
            layer=self.root.z_index + 2,
        )


class ThemeEditor(Widget):
    """Live theme & style controller bound to global `App` or a scoped `Element` / `Widget`."""

    def __init__(
        self,
        theme: Theme,
        *,
        target: Any = None,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (300.0, 120.0),
    ) -> None:
        self.theme = theme
        self.target = target
        root = Element(
            shape=Shape.squircle(radius="1.5vmin"),
            size=size,
            pos=pos,
            fill=Token.SURFACE_ELEVATED,
            role="group",
            aria_label="Theme Editor",
            interactive=False,
            focusable=False,
            theme=theme,
        )
        super().__init__(root)
        if target is not None:
            self.apply_to(target)

    def apply_to(self, target: Any) -> ThemeEditor:
        self.target = target
        if hasattr(target, "set_theme"):
            target.set_theme(self.theme)
        elif hasattr(target, "root") and hasattr(target.root, "set_theme"):
            target.root.set_theme(self.theme)
        return self

    def set_token(self, token: Token | int, color: Any) -> ThemeEditor:
        self.theme.set(token, color)
        self.emit("change", token)
        return self

    def set_hex(self, token: Token | int, hex_str: str) -> ThemeEditor:
        self.theme.set_hex(token, hex_str)
        self.emit("change", token)
        return self

    def set_oklch(
        self,
        token: Token | int,
        l: float,
        c: float,
        h_deg: float,
        alpha: float = 1.0,
    ) -> ThemeEditor:
        self.theme.set_oklch(token, l, c, h_deg, alpha)
        self.emit("change", token)
        return self

    def set_style(self, **kwargs: Any) -> ThemeEditor:
        self.theme.set_style(**kwargs)
        self.emit("change", kwargs)
        return self

    def auto_contrast(self, app: App | None = None) -> ThemeEditor:
        eng = app._engine if app is not None else (self._app._engine if self._app is not None else None)
        self.theme.enforce_auto_contrast(eng)
        self.emit("change", "auto_contrast")
        return self

    def export_dict(self) -> dict[str, Any]:
        return self.theme.to_dict()

    def import_dict(self, data: dict[str, Any]) -> ThemeEditor:
        loaded = Theme.from_dict(data)
        self.theme.tokens = loaded.tokens
        self.theme.style = loaded.style
        self.theme._notify()
        self.emit("change", "import")
        return self

    def collect_text_overlays(self, app: App) -> None:
        st = self.theme.style
        cx, cy, hw, _ = self._root_box(app)
        col = self.theme.get(Token.TEXT_PRIMARY).to_tuple()
        app._engine.add_text_overlay(
            f"Theme: {self.theme.name} ({st.font_family}, {st.font_size:.0f}px)",
            x=cx - hw + st.padding,
            y=cy + st.font_size * 0.35,
            font_family=st.font_family,
            font_size=st.font_size,
            color_oklab=col,
            layer=self.root.z_index + 2,
        )


class ResponsiveContainer(Widget):
    """Orientation-aware container enforcing minimum content size, scrollbar overflow, or reflow.

    `overflow` modes:
      - `"reflow"` (default): adapts column count between `columns_landscape` and
        `columns_portrait` when narrow (`width < breakpoint_width`) or portrait (`height > width`),
        and enables a vertical scrollbar if stacked content still exceeds container height.
      - `"scroll"`: preserves child dimensions and enables vertical scrolling whenever content
        exceeds the container height.
      - `"min_size"`: prevents the container from shrinking below its content's required bounds.
    """

    def __init__(
        self,
        *,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (800.0, 480.0),
        overflow: str = "reflow",
        columns_landscape: int = 2,
        columns_portrait: int = 1,
        breakpoint_width: float = 720.0,
        item_min_height: float = 160.0,
        padding: float = 16.0,
        gap: float = 14.0,
        fill: FillLike = Token.SURFACE_SECONDARY,
        shape: Shape | None = None,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.overflow = overflow.lower()
        self.columns_landscape = max(int(columns_landscape), 1)
        self.columns_portrait = max(int(columns_portrait), 1)
        self.breakpoint_width = float(breakpoint_width)
        self.item_min_height = float(item_min_height)
        self.padding = float(padding)
        self.gap = float(gap)
        self.scroll_y: float = 0.0
        self.max_scroll_y: float = 0.0
        self.items: list[Element | Widget] = []

        root = Element(
            shape=shape or Shape.squircle(radius="1.5vmin"),
            size=size,
            pos=pos,
            fill=fill,
            role="region",
            aria_label="Responsive Container",
            interactive=False,
            focusable=False,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._scroll_track = Element(
            shape=Shape.capsule(),
            size=(6.0, 100.0),
            pos=pos,
            fill=Token.SURFACE_SUNKEN,
            interactive=False,
            focusable=False,
            visible=False,
            z_index=root.z_index + 5,
        )
        self._scroll_thumb = Element(
            shape=Shape.capsule(),
            size=(6.0, 40.0),
            pos=pos,
            fill=Token.ACCENT_PRIMARY,
            interactive=False,
            focusable=False,
            visible=False,
            z_index=root.z_index + 6,
        )
        root.add(self._scroll_track)
        root.add(self._scroll_thumb)

    def add_item(self, item: Element | Widget) -> ResponsiveContainer:
        self.items.append(item)
        self.add(item)
        if self._app is not None:
            self.reflow()
        return self

    def orientation(self, width: float, height: float) -> str:
        return "portrait" if height > width else "landscape"

    def active_columns(self, width: float, height: float) -> int:
        if self.overflow != "reflow":
            return self.columns_landscape
        if width < self.breakpoint_width or height > width:
            return self.columns_portrait
        return self.columns_landscape

    def min_content_size(self, width: float | None = None, height: float | None = None) -> tuple[float, float]:
        w = float(width) if width is not None else float(self.root.size[0])
        h = float(height) if height is not None else float(self.root.size[1])
        cols = self.active_columns(w, h)
        rows = max((len(self.items) + cols - 1) // cols, 1) if self.items else 1
        min_w = self.padding * 2.0 + cols * 180.0 + max(cols - 1, 0) * self.gap
        min_h = self.padding * 2.0 + rows * self.item_min_height + max(rows - 1, 0) * self.gap
        return (min_w, min_h)

    def resize(self, width: float, height: float) -> tuple[float, float]:
        w, h = float(width), float(height)
        if self.overflow == "min_size":
            mw, mh = self.min_content_size(w, h)
            w = max(w, mw)
            h = max(h, mh)
        self.root.size = (w, h)
        if self._app is not None and self.root._node_id != 0:
            self.root.animate(size=(w, h), duration_ms=100.0)
        self.reflow(w, h)
        return (w, h)

    def scroll_by(self, dy: float) -> float:
        self.scroll_y = min(max(self.scroll_y + float(dy), 0.0), self.max_scroll_y)
        self.reflow()
        return self.scroll_y

    def on_mount(self, app: App) -> None:
        self.reflow()

    def reflow(self, width: float | None = None, height: float | None = None) -> int:
        if self._app is not None:
            cx, cy, hw, hh = self._root_box(self._app)
            sz_w = float(self.root.size[0]) if isinstance(self.root.size[0], (int, float)) else hw * 2.0
            sz_h = float(self.root.size[1]) if isinstance(self.root.size[1], (int, float)) else hh * 2.0
            w = float(width) if width is not None else sz_w
            h = float(height) if height is not None else sz_h
        else:
            cx = float(self.root.pos[0]) if isinstance(self.root.pos[0], (int, float)) else 0.0
            cy = float(self.root.pos[1]) if isinstance(self.root.pos[1], (int, float)) else 0.0
            w = float(width) if width is not None else float(self.root.size[0])
            h = float(height) if height is not None else float(self.root.size[1])

        cols = self.active_columns(w, h)
        n = len(self.items)
        rows = max((n + cols - 1) // cols, 1) if n else 1
        needed_h = self.padding * 2.0 + rows * self.item_min_height + max(rows - 1, 0) * self.gap
        self.max_scroll_y = max(needed_h - h, 0.0) if self.overflow in ("scroll", "reflow") else 0.0
        self.scroll_y = min(max(self.scroll_y, 0.0), self.max_scroll_y)

        sb_pad = 14.0 if self.max_scroll_y > 0.5 else 0.0
        usable_w = max(w - self.padding * 2.0 - sb_pad, 40.0)
        cell_w = (usable_w - max(cols - 1, 0) * self.gap) / cols
        cell_h = (
            self.item_min_height
            if self.max_scroll_y > 0.5
            else max((h - self.padding * 2.0 - max(rows - 1, 0) * self.gap) / rows, self.item_min_height)
        )

        left = cx - w * 0.5 + self.padding
        top = cy - h * 0.5 + self.padding - self.scroll_y
        for idx, item in enumerate(self.items):
            r = idx // cols
            c = idx % cols
            ix = left + c * (cell_w + self.gap) + cell_w * 0.5
            iy = top + r * (cell_h + self.gap) + cell_h * 0.5
            el = item.root if isinstance(item, Widget) else item
            if el._node_id == 0:
                el.pos = (ix, iy)
                el.size = (cell_w, cell_h)
            else:
                el.animate(pos=(ix, iy), size=(cell_w, cell_h), duration_ms=140.0)

        if self.max_scroll_y > 0.5:
            track_h = max(h - 24.0, 32.0)
            tx = cx + w * 0.5 - 10.0
            thumb_h = max(track_h * (h / needed_h), 24.0)
            frac = self.scroll_y / self.max_scroll_y
            ty = (cy - track_h * 0.5) + thumb_h * 0.5 + frac * (track_h - thumb_h)
            self._scroll_track.set_visible(True)
            self._scroll_thumb.set_visible(True)
            self._scroll_track.pos, self._scroll_track.size = (tx, cy), (6.0, track_h)
            self._scroll_thumb.pos, self._scroll_thumb.size = (tx, ty), (6.0, thumb_h)
        else:
            self._scroll_track.set_visible(False)
            self._scroll_thumb.set_visible(False)
        return cols
