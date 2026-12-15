"""Declarative Element API appending mutations into a batched binary CommandBuffer."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from .themes import Style, Theme, Token
from .types import (
    Audio,
    Event,
    FillKind,
    Image,
    Oklab,
    Oklch,
    Shape,
    Spring,
    SpringProperty,
    Video,
    WindowRole,
    hex_to_oklab,
    resolve_length,
)

if TYPE_CHECKING:
    from .app import App
    from .cmd import CommandBuffer

FillLike = Token | Oklab | Oklch | Video | Image | tuple[float, float, float, float] | str | None
LenLike = float | int | str


def _coerce_tint(tint: Oklab | Oklch | str | None, opacity: float) -> Oklab:
    if tint is None:
        return Oklab(1.0, 0.0, 0.0, opacity)
    if isinstance(tint, Oklab):
        return Oklab(tint.l, tint.a, tint.b, tint.alpha * opacity)
    if isinstance(tint, Oklch):
        lab = tint.to_oklab()
        return Oklab(lab.l, lab.a, lab.b, lab.alpha * opacity)
    if isinstance(tint, str):
        lab = hex_to_oklab(tint)
        return Oklab(lab.l, lab.a, lab.b, lab.alpha * opacity)
    return Oklab(1.0, 0.0, 0.0, opacity)


def _resolve_fill(
    fill: FillLike,
    app: App | None,
    scoped_theme: Theme | None = None,
    box_w: float = 0.0,
    box_h: float = 0.0,
) -> tuple[FillKind, Oklab, int | None, tuple[float, float, float, float]]:
    default_uv = (0.0, 0.0, 1.0, 1.0)
    active_theme = scoped_theme if scoped_theme is not None else (app.theme if app is not None else None)
    is_custom_scoped = scoped_theme is not None and (app is None or scoped_theme is not app.theme)

    if fill is None:
        col = active_theme.get(Token.SURFACE_SECONDARY) if active_theme is not None else Oklab(0.24, 0.0, 0.0, 1.0)
        return (FillKind.SOLID, col, None, default_uv)
    if isinstance(fill, Token):
        col = active_theme.get(fill) if active_theme is not None else Oklab(0.52, 0.0, 0.0, 1.0)
        token_id = None if is_custom_scoped else int(fill)
        return (FillKind.SOLID, col, token_id, default_uv)
    if isinstance(fill, Image):
        tint_col = _coerce_tint(fill.tint, fill.opacity)
        uv_rect = app._resolve_image_uv(fill, box_w, box_h) if app is not None else default_uv
        return (FillKind.TEXTURE_RGBA, tint_col, None, uv_rect)
    if isinstance(fill, Video):
        if app is not None:
            app._ensure_video(fill)
        return (FillKind.VIDEO_NV12, Oklab(1.0, 0.0, 0.0, fill.opacity), None, default_uv)
    if isinstance(fill, Oklab):
        return (FillKind.SOLID, fill, None, default_uv)
    if isinstance(fill, Oklch):
        return (FillKind.SOLID, fill.to_oklab(), None, default_uv)
    if isinstance(fill, str):
        return (FillKind.SOLID, hex_to_oklab(fill), None, default_uv)
    if isinstance(fill, tuple) and len(fill) == 4:
        return (FillKind.SOLID, Oklab(float(fill[0]), float(fill[1]), float(fill[2]), float(fill[3])), None, default_uv)
    raise TypeError(f"unsupported fill value: {fill!r}")


class AnimationHandle:
    """Handle for a running element animation with live duration & synced audio control."""

    def __init__(
        self,
        element: Element,
        duration_ms: float,
        damping_ratio: float,
        mass: float,
        voice_id: int | None = None,
        sync_sound_duration: bool = True,
        preserve_pitch: bool = True,
        targets: dict[str, Any] | None = None,
    ) -> None:
        self.element = element
        self.duration_ms = max(float(duration_ms), 1.0)
        self.damping_ratio = float(damping_ratio)
        self.mass = float(mass)
        self.voice_id = voice_id
        self.sync_sound_duration = sync_sound_duration
        self.preserve_pitch = preserve_pitch
        self._targets = targets or {}
        self._elapsed_sec = 0.0
        self._finished = False

    @property
    def finished(self) -> bool:
        return self._finished

    def _advance(self, anim_dt: float) -> None:
        if self._finished:
            return
        self._elapsed_sec += anim_dt
        if self._elapsed_sec >= self.duration_ms / 1000.0:
            self._finished = True

    def set_duration(self, new_duration_ms: float) -> AnimationHandle:
        """Dynamically change the target duration of both this animation and its synced SFX."""
        new_ms = max(float(new_duration_ms), 10.0)
        elapsed_ms = self._elapsed_sec * 1000.0
        remaining_ms = max(new_ms - elapsed_ms, 15.0)
        self.duration_ms = new_ms
        self._finished = False

        app = self.element._app
        if app is not None and self.element._node_id != 0:
            sp = Spring.from_duration(remaining_ms, damping_ratio=self.damping_ratio, mass=self.mass)
            cmd = app._cmd
            nid = self.element._node_id
            if "hw" in self._targets:
                cmd.start_spring(nid, SpringProperty.HALF_WIDTH, self._targets["hw"], sp.stiffness, sp.damping, sp.mass)
            if "hh" in self._targets:
                cmd.start_spring(nid, SpringProperty.HALF_HEIGHT, self._targets["hh"], sp.stiffness, sp.damping, sp.mass)
            if "cx" in self._targets:
                cmd.start_spring(nid, SpringProperty.POS_X, self._targets["cx"], sp.stiffness, sp.damping, sp.mass)
            if "cy" in self._targets:
                cmd.start_spring(nid, SpringProperty.POS_Y, self._targets["cy"], sp.stiffness, sp.damping, sp.mass)
            if "opacity" in self._targets:
                cmd.start_spring(nid, SpringProperty.OPACITY, self._targets["opacity"], sp.stiffness, sp.damping, sp.mass)
            if "rotation" in self._targets:
                cmd.start_spring(nid, SpringProperty.ROTATION_RAD, self._targets["rotation"], sp.stiffness, sp.damping, sp.mass)
            if "shape" in self._targets:
                t_shape, p0, col_tup = self._targets["shape"]
                cmd.start_morph(nid, t_shape.kind, p0, col_tup, sp.stiffness, sp.damping, sp.mass)

            if self.voice_id is not None and self.sync_sound_duration:
                wall_remaining_sec = (remaining_ms / 1000.0) / max(app.time_scale, 0.05)
                app._engine.update_voice_duration(self.voice_id, wall_remaining_sec)
        return self

    def rescale_for_time_scale(self, time_scale: float) -> None:
        """Called when `app.set_time_scale` changes so synced audio speeds up/slows down immediately."""
        app = self.element._app
        if app is None or self.voice_id is None or not self.sync_sound_duration or self._finished:
            return
        remaining_anim_sec = max((self.duration_ms / 1000.0) - self._elapsed_sec, 0.01)
        wall_remaining_sec = remaining_anim_sec / max(time_scale, 0.05)
        app._engine.update_voice_duration(self.voice_id, wall_remaining_sec)

    def stop_sound(self) -> bool:
        if self.voice_id is None or self.element._app is None:
            return False
        return self.element._app._engine.stop_voice(self.voice_id)

    def on(self, event_type: str, callback: Callable[[Event], Any]) -> Element:
        return self.element.on(event_type, callback)

    def animate(self, **kwargs: Any) -> AnimationHandle:
        return self.element.animate(**kwargs)

    def morph_to(self, shape: Shape, **kwargs: Any) -> AnimationHandle:
        return self.element.morph_to(shape, **kwargs)


def _anchor_center(px: float, py: float, hw: float, hh: float, anchor: str) -> tuple[float, float]:
    a = anchor.lower().replace("_", "-")
    if a == "center":
        return (px, py)
    if a in ("top-left", "nw"):
        return (px + hw, py + hh)
    if a in ("top", "n"):
        return (px, py + hh)
    if a in ("top-right", "ne"):
        return (px - hw, py + hh)
    if a in ("left", "w"):
        return (px + hw, py)
    if a in ("right", "e"):
        return (px - hw, py)
    if a in ("bottom-left", "sw"):
        return (px + hw, py - hh)
    if a in ("bottom", "s"):
        return (px, py - hh)
    if a in ("bottom-right", "se"):
        return (px - hw, py - hh)
    return (px, py)


class Element:
    """UI element backed by a generational `NodeId` and batched `CommandBuffer` mutations."""

    def __init__(
        self,
        shape: Shape | None = None,
        size: tuple[LenLike, LenLike] = (64.0, 64.0),
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        anchor: str = "center",
        fill: FillLike = None,
        aria_label: str | None = None,
        role: str | None = None,
        interactive: bool = True,
        focusable: bool = True,
        tab_index: int = 0,
        z_index: int = 0,
        visible: bool = True,
        modal_scope: bool = False,
        opacity: float = 1.0,
        rotation: float = 0.0,
        window_role: WindowRole = WindowRole.NONE,
        window_role_priority: int = 0,
        click_through_cutout: bool = False,
        theme: Theme | None = None,
        style: Style | None = None,
        text: str | None = None,
        text_color: Token | Oklab | Oklch | str | None = None,
    ) -> None:
        self.shape = shape if shape is not None else Shape.rect()
        self.size = size
        self.pos = pos
        self.anchor = anchor
        self.fill = fill
        self.aria_label = aria_label
        self.role = role if role is not None else ("button" if interactive else "generic")
        self.interactive = interactive
        self.focusable = focusable
        self.tab_index = tab_index
        self.z_index = z_index
        self.visible = visible
        self.modal_scope = modal_scope
        self.opacity = opacity
        self.rotation = rotation
        self.window_role = window_role
        self.window_role_priority = window_role_priority
        self.click_through_cutout = click_through_cutout
        self.theme: Theme | None = theme
        self.style: Style | None = style
        self.text: str | None = text
        self.text_color = text_color

        self._node_id: int = 0
        self._app: App | None = None
        self._parent: Element | None = None
        self._children: list[Element] = []
        self._handlers: dict[str, list[Callable[[Event], Any]]] = {}
        self._pending_animations: list[dict[str, Any]] = []
        self._theme_unsub: Callable[[], None] | None = None

        if self.theme is not None:
            self._subscribe_theme(self.theme)

    @property
    def children(self) -> list[Element]:
        return self._children

    @property
    def node_id(self) -> int:
        if self._node_id == 0 and self._app is not None:
            self._app.flush()
        return self._node_id

    @property
    def state(self) -> tuple[float, float, float, float, int, float] | None:
        if self._app is None:
            return None
        nid = self.node_id
        return self._app._engine.node_state(nid)

    def effective_theme(self) -> Theme | None:
        cur: Element | None = self
        while cur is not None:
            if cur.theme is not None:
                return cur.theme
            cur = cur._parent
        return self._app.theme if self._app is not None else None

    def effective_style(self) -> Style:
        cur: Element | None = self
        while cur is not None:
            if cur.style is not None:
                return cur.style
            if cur.theme is not None:
                return cur.theme.style
            cur = cur._parent
        if self._app is not None:
            return self._app.theme.style
        return Style()

    def _subscribe_theme(self, theme: Theme) -> None:
        if self._theme_unsub is not None:
            self._theme_unsub()
            self._theme_unsub = None
        self._theme_unsub = theme.subscribe(lambda _t: self._on_scoped_theme_changed())

    def _on_scoped_theme_changed(self) -> None:
        self._refresh_subtree_fill()

    def _refresh_subtree_fill(self) -> None:
        if self._app is not None and self._node_id != 0 and isinstance(self.fill, Token):
            scoped = self.effective_theme()
            cx, cy, hw, hh = self._resolve_geometry()
            fill_kind, color_a, token_id, uv_rect = _resolve_fill(
                self.fill, self._app, scoped, hw * 2.0, hh * 2.0
            )
            if token_id is not None:
                self._app._cmd.set_node_tokens(self._node_id, token_id, token_id, True, True)
            else:
                self._app._cmd.set_node_tokens(self._node_id, 0, 0, False, False)
            self._app._cmd.set_fill(
                self._node_id,
                fill_kind,
                color_a.to_tuple(),
                color_a.to_tuple(),
                uv_rect=uv_rect,
                opacity=self.opacity,
            )
        for child in self._children:
            if child.theme is None:
                child._refresh_subtree_fill()

    def set_theme(self, theme: Theme | None) -> Element:
        """Apply (or clear) a scoped color & style Theme for this object and its subtree."""
        if self._theme_unsub is not None:
            self._theme_unsub()
            self._theme_unsub = None
        self.theme = theme
        if theme is not None:
            self._subscribe_theme(theme)
        self._refresh_subtree_fill()
        return self

    def set_style(self, style: Style | None) -> Element:
        """Apply (or clear) a scoped Style override for this object and its subtree."""
        self.style = style
        return self

    def add(self, child: Any) -> Any:
        """Attach a child `Element` or `Widget` (`Block`) to this element."""
        if hasattr(child, "root") and hasattr(child, "_on_mount") and not isinstance(child, Element):
            el = child.root
            el._parent = self
            self._children.append(el)
            if self._app is not None:
                self._app._attach_subtree(el)
                self._app._register_widget(child)
            return child
        child._parent = self
        self._children.append(child)
        if self._app is not None:
            self._app._attach_subtree(child)
        return child

    def add_many(self, children: Iterable[Any]) -> None:
        for child in children:
            self.add(child)

    def on(self, event_type: str, callback: Callable[[Event], Any]) -> Element:
        self._handlers.setdefault(event_type, []).append(callback)
        return self

    def _emit_event(self, event: Event) -> None:
        handlers = self._handlers.get(event.type)
        if handlers:
            for cb in handlers:
                cb(event)
        elif event.type == "activate":
            click_handlers = self._handlers.get("click")
            if click_handlers:
                for cb in click_handlers:
                    cb(event)

    def _resolve_geometry(
        self,
        size: tuple[LenLike, LenLike] | None = None,
        pos: tuple[LenLike, LenLike] | None = None,
    ) -> tuple[float, float, float, float]:
        assert self._app is not None
        vw, vh = float(self._app.width), float(self._app.height)
        sz = size if size is not None else self.size
        ps = pos if pos is not None else self.pos
        w = resolve_length(sz[0], vw, vw, vh, self._app._engine)
        h = resolve_length(sz[1], vh, vw, vh, self._app._engine)
        hw = w * 0.5
        hh = h * 0.5
        px = resolve_length(ps[0], vw, vw, vh, self._app._engine)
        py = resolve_length(ps[1], vh, vw, vh, self._app._engine)
        cx, cy = _anchor_center(px, py, hw, hh, self.anchor)
        return (cx, cy, hw, hh)

    def _encode_initial(self, cmd: CommandBuffer) -> None:
        assert self._app is not None
        nid = self._node_id
        vw, vh = float(self._app.width), float(self._app.height)
        cx, cy, hw, hh = self._resolve_geometry()
        cmd.set_transform(nid, cx, cy, hw, hh, self.rotation, self.z_index)

        st = self.effective_style()
        p0, p1 = self.shape.resolve_params(min(vw, vh), vw, vh, self._app._engine)
        cmd.set_shape(
            nid,
            self.shape.kind,
            p0,
            p1,
            csg_op=self.shape.csg_op,
            smooth_k=self.shape.smooth_k,
            elevation_blur=st.elevation_blur,
            elevation_spread=st.elevation_spread,
        )

        scoped_theme = self.effective_theme()
        fill_kind, color_a, token_id, uv_rect = _resolve_fill(
            self.fill,
            self._app,
            scoped_theme,
            hw * 2.0,
            hh * 2.0,
        )
        if token_id is not None:
            cmd.set_node_tokens(nid, token_id, token_id, True, True)
        else:
            cmd.set_node_tokens(nid, 0, 0, False, False)
        cmd.set_fill(
            nid,
            fill_kind,
            color_a.to_tuple(),
            color_a.to_tuple(),
            uv_rect=uv_rect,
            opacity=self.opacity,
        )

        if self.aria_label is not None:
            cmd.set_aria_label(nid, self.aria_label)
        if not self.visible:
            cmd.set_visibility(nid, False)
        if self._parent is not None and self._parent._node_id != 0:
            cmd.set_parent(nid, self._parent._node_id)

        if (
            not self.interactive
            or self.focusable
            or self.modal_scope
            or self.tab_index != 0
            or self.role != "generic"
        ):
            self._app._engine.set_node_meta(
                nid,
                self.interactive,
                self.focusable,
                self.role,
                None,
                self.modal_scope,
                self.tab_index,
            )

        if self._pending_animations:
            pending = list(self._pending_animations)
            self._pending_animations.clear()
            for anim in pending:
                self.animate(**anim)

    def animate(
        self,
        *,
        shape: Shape | None = None,
        size: tuple[LenLike, LenLike] | None = None,
        pos: tuple[LenLike, LenLike] | None = None,
        fill: FillLike = None,
        spring: Spring | None = None,
        duration_ms: float | None = None,
        damping_ratio: float = 1.0,
        mass: float = 1.0,
        opacity: float | None = None,
        rotation: float | None = None,
        sound: Audio | str | None = None,
        sync_sound_duration: bool = True,
        preserve_pitch: bool = True,
    ) -> AnimationHandle:
        if duration_ms is not None:
            sp = Spring.from_duration(duration_ms, damping_ratio=damping_ratio, mass=mass)
            eff_dur_ms = float(duration_ms)
        elif spring is not None:
            sp = spring
            eff_dur_ms = spring.estimated_duration_sec * 1000.0
        else:
            st = self.effective_style()
            eff_dur_ms = st.spring_duration_ms
            sp = Spring.from_duration(eff_dur_ms, damping_ratio=damping_ratio, mass=mass)

        if self._app is None or self._node_id == 0:
            self._pending_animations.append(
                {
                    "shape": shape,
                    "size": size,
                    "pos": pos,
                    "fill": fill,
                    "spring": spring,
                    "duration_ms": duration_ms,
                    "damping_ratio": damping_ratio,
                    "mass": mass,
                    "opacity": opacity,
                    "rotation": rotation,
                    "sound": sound,
                    "sync_sound_duration": sync_sound_duration,
                    "preserve_pitch": preserve_pitch,
                }
            )
            return AnimationHandle(
                self,
                eff_dur_ms,
                damping_ratio,
                mass,
                sync_sound_duration=sync_sound_duration,
                preserve_pitch=preserve_pitch,
            )

        cmd = self._app._cmd
        nid = self._node_id
        vw, vh = float(self._app.width), float(self._app.height)
        scoped_theme = self.effective_theme()
        targets: dict[str, Any] = {}

        cur_cx, cur_cy, cur_hw, cur_hh = self._resolve_geometry(size=size, pos=pos)
        target_color: Oklab | None = None
        if fill is not None:
            fill_kind, color_a, token_id, uv_rect = _resolve_fill(
                fill,
                self._app,
                scoped_theme,
                cur_hw * 2.0,
                cur_hh * 2.0,
            )
            self.fill = fill
            target_color = color_a
            if token_id is not None:
                cmd.set_node_tokens(nid, token_id, token_id, True, True)
            else:
                cmd.set_node_tokens(nid, 0, 0, False, False)
            cmd.set_fill(
                nid,
                fill_kind,
                color_a.to_tuple(),
                color_a.to_tuple(),
                uv_rect=uv_rect,
                opacity=self.opacity,
            )

        if shape is not None:
            p0, p1 = shape.resolve_params(min(vw, vh), vw, vh, self._app._engine)
            self.shape = shape
            if shape.csg_op != 0 or shape.smooth_k != 0.0:
                cmd.set_shape(
                    nid,
                    shape.kind,
                    p0,
                    p1,
                    csg_op=shape.csg_op,
                    smooth_k=shape.smooth_k,
                )
            if target_color is None:
                _, cur_col, _, _ = _resolve_fill(self.fill, self._app, scoped_theme, cur_hw * 2.0, cur_hh * 2.0)
                target_color = cur_col
            targets["shape"] = (shape, p0, target_color.to_tuple())
            cmd.start_morph(
                nid,
                shape.kind,
                p0,
                target_color.to_tuple(),
                sp.stiffness,
                sp.damping,
                sp.mass,
            )

        if size is not None or pos is not None:
            cx, cy, hw, hh = cur_cx, cur_cy, cur_hw, cur_hh
            if size is not None:
                self.size = size
                targets["hw"] = hw
                targets["hh"] = hh
                cmd.start_spring(nid, SpringProperty.HALF_WIDTH, hw, sp.stiffness, sp.damping, sp.mass)
                cmd.start_spring(nid, SpringProperty.HALF_HEIGHT, hh, sp.stiffness, sp.damping, sp.mass)
            if pos is not None or self.anchor.lower() != "center":
                if pos is not None:
                    self.pos = pos
                targets["cx"] = cx
                targets["cy"] = cy
                cmd.start_spring(nid, SpringProperty.POS_X, cx, sp.stiffness, sp.damping, sp.mass)
                cmd.start_spring(nid, SpringProperty.POS_Y, cy, sp.stiffness, sp.damping, sp.mass)

        if opacity is not None:
            self.opacity = opacity
            targets["opacity"] = opacity
            cmd.start_spring(nid, SpringProperty.OPACITY, opacity, sp.stiffness, sp.damping, sp.mass)
        if rotation is not None:
            self.rotation = rotation
            targets["rotation"] = rotation
            cmd.start_spring(nid, SpringProperty.ROTATION_RAD, rotation, sp.stiffness, sp.damping, sp.mass)

        voice_id: int | None = None
        if sound is not None:
            if sync_sound_duration:
                wall_sec = (eff_dur_ms / 1000.0) / max(self._app.time_scale, 0.05)
                voice_id = self._app._play_synced_audio(sound, wall_sec, preserve_pitch=preserve_pitch)
            else:
                voice_id = self._app.play_audio(sound).voice_id

        handle = AnimationHandle(
            self,
            eff_dur_ms,
            damping_ratio,
            sp.mass,
            voice_id=voice_id,
            sync_sound_duration=sync_sound_duration,
            preserve_pitch=preserve_pitch,
            targets=targets,
        )
        self._app._active_animations.append(handle)
        return handle

    def morph_to(
        self,
        shape: Shape,
        *,
        size: tuple[LenLike, LenLike] | None = None,
        pos: tuple[LenLike, LenLike] | None = None,
        fill: FillLike = None,
        duration_ms: float | None = None,
        damping_ratio: float = 1.0,
        spring: Spring | None = None,
        opacity: float | None = None,
        rotation: float | None = None,
        sound: Audio | str | None = None,
        sync_sound_duration: bool = True,
        preserve_pitch: bool = True,
    ) -> AnimationHandle:
        """Convenience wrapper to morph this object into any target shape, size, fill, and synced sound."""
        return self.animate(
            shape=shape,
            size=size,
            pos=pos,
            fill=fill,
            duration_ms=duration_ms,
            damping_ratio=damping_ratio,
            spring=spring,
            opacity=opacity,
            rotation=rotation,
            sound=sound,
            sync_sound_duration=sync_sound_duration,
            preserve_pitch=preserve_pitch,
        )

    def on_sound(
        self,
        event_type: str,
        audio: Audio | str,
        *,
        duration_ms: float | None = None,
        preserve_pitch: bool = True,
    ) -> Element:
        """Attach an audio effect triggered automatically whenever `event_type` fires on this element."""

        def _play_hook(_ev: Event) -> None:
            if self._app is None:
                return
            if duration_ms is not None:
                wall_sec = (float(duration_ms) / 1000.0) / max(self._app.time_scale, 0.05)
                self._app._play_synced_audio(audio, wall_sec, preserve_pitch=preserve_pitch)
            else:
                self._app.play_audio(audio)

        return self.on(event_type, _play_hook)

    def set_aria_label(self, label: str) -> Element:
        self.aria_label = label
        if self._app is not None and self._node_id != 0:
            self._app._cmd.set_aria_label(self._node_id, label)
        return self

    def set_visible(self, visible: bool) -> Element:
        self.visible = visible
        if self._app is not None and self._node_id != 0:
            self._app._cmd.set_visibility(self._node_id, visible)
        return self
