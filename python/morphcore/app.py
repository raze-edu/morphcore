"""High-level MorphCore application runtime with batched flush, media, audio & asyncio."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from ._morphcore import Engine
from .cmd import CommandBuffer
from .element import AnimationHandle, Element, _coerce_tint
from .themes import DARK_OKLCH, Theme, Token
from .types import Audio, Event, Image, Oklab, Oklch, Shape, Video, WindowRole, hex_to_oklab


@dataclass(frozen=True, slots=True)
class VoiceState:
    """Live telemetry snapshot for an active or recently completed audio voice."""

    active: bool
    paused: bool
    looping: bool
    position_sec: float
    natural_duration_sec: float
    target_duration_sec: float
    playback_rate: float
    preserve_pitch: bool


class AudioVoice:
    """High-level handle for controlling a playing or paused audio voice."""

    __slots__ = ("_engine", "voice_id", "clip_id", "natural_duration_sec")

    def __init__(
        self,
        engine: Engine,
        voice_id: int | None,
        clip_id: int,
        natural_duration_sec: float,
    ) -> None:
        self._engine = engine
        self.voice_id = voice_id
        self.clip_id = clip_id
        self.natural_duration_sec = float(natural_duration_sec)

    @property
    def active(self) -> bool:
        st = self.state
        return st.active if st is not None else False

    @property
    def state(self) -> VoiceState | None:
        if self.voice_id is None:
            return None
        tup = self._engine.voice_state(self.voice_id)
        if tup is None:
            return None
        return VoiceState(*tup)

    def pause(self) -> bool:
        return False if self.voice_id is None else self._engine.set_voice_paused(self.voice_id, True)

    def resume(self) -> bool:
        return False if self.voice_id is None else self._engine.set_voice_paused(self.voice_id, False)

    def stop(self) -> bool:
        return False if self.voice_id is None else self._engine.stop_voice(self.voice_id)

    def seek(self, position_sec: float) -> bool:
        return False if self.voice_id is None else self._engine.seek_voice(self.voice_id, float(position_sec))

    def set_volume(self, volume: float) -> bool:
        return (
            False
            if self.voice_id is None
            else self._engine.set_voice_params(self.voice_id, volume=float(volume))
        )

    def set_pan(self, pan: float) -> bool:
        return (
            False
            if self.voice_id is None
            else self._engine.set_voice_params(self.voice_id, pan=float(pan))
        )

    def set_rate(self, rate: float) -> bool:
        return (
            False
            if self.voice_id is None
            else self._engine.set_voice_params(self.voice_id, rate=float(rate))
        )

    def set_loop(self, looping: bool) -> bool:
        return (
            False
            if self.voice_id is None
            else self._engine.set_voice_params(self.voice_id, looping=bool(looping))
        )

    def set_duration(self, duration_sec: float) -> bool:
        return (
            False
            if self.voice_id is None
            else self._engine.update_voice_duration(self.voice_id, float(duration_sec))
        )


class _RootContainer:
    """Root container node (`app.root`) accepting `add(el_or_widget)` / `add_many(...)`."""

    def __init__(self, app: App) -> None:
        self._app = app
        self._children: list[Element] = []
        self._node_id: int = 0

    @property
    def children(self) -> list[Element]:
        return self._children

    def add(self, item: Any) -> Any:
        if hasattr(item, "root") and hasattr(item, "_on_mount") and not isinstance(item, Element):
            el = item.root
            el._parent = None
            self._children.append(el)
            self._app._attach_subtree(el)
            self._app._register_widget(item)
            return item
        item._parent = None
        self._children.append(item)
        self._app._attach_subtree(item)
        return item

    def add_many(self, items: Iterable[Any]) -> None:
        for item in items:
            self.add(item)


class App:
    """MorphCore Python application driver with batched CommandBuffer, rich media, themes & audio."""

    def __init__(
        self,
        theme: Theme | str | int = DARK_OKLCH,
        width: int = 1280,
        height: int = 720,
        headless: bool = True,
        frameless: bool = False,
        transparent: bool = False,
        window_shape: Shape | None = None,
        always_on_top: bool = False,
        background: Image | Video | Token | Oklab | Oklch | str | None = None,
        time_scale: float = 1.0,
        live_audio: bool = False,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.headless = bool(headless)
        self.frameless = bool(frameless)
        self.transparent = bool(transparent)
        self.window_shape: Shape | None = window_shape
        self.always_on_top = bool(always_on_top)
        self.time_scale: float = max(float(time_scale), 0.05)
        self.theme: Theme = theme if isinstance(theme, Theme) else DARK_OKLCH
        self.background = background

        self._engine = Engine(
            width=self.width,
            height=self.height,
            headless=self.headless,
            live_audio=bool(live_audio),
        )
        self._cmd_buf = bytearray()
        self._cmd = CommandBuffer(self._cmd_buf)
        self._elements_by_id: dict[int, Element] = {}
        self._pending_attach: list[Element] = []
        self._widgets: list[Any] = []
        self._active_animations: list[AnimationHandle] = []
        self._image_cache: dict[tuple[str | None, int], tuple[int, int, int]] = {}
        self._audio_cache: dict[tuple[str | None, str | None], tuple[int, float]] = {}
        self._video_active_key: tuple[str, int, int] | None = None
        self._theme_unsub: Callable[[], None] | None = None
        self._running = False
        self.root = _RootContainer(self)

        if isinstance(theme, Theme):
            self._push_theme_to_engine(theme, 0.0)
            self._subscribe_active_theme(theme)
        else:
            self._engine.set_theme(theme, 0.0)

        if background is not None:
            self.set_background(background)

    def _subscribe_active_theme(self, theme: Theme) -> None:
        if self._theme_unsub is not None:
            self._theme_unsub()
            self._theme_unsub = None
        self._theme_unsub = theme.subscribe(
            lambda t: self._push_theme_to_engine(t, 40.0),
        )

    def _push_theme_to_engine(self, theme: Theme, duration_ms: float) -> None:
        self._engine.set_custom_theme(theme.to_oklab_list(), float(duration_ms))

    def _attach_subtree(self, el: Element) -> None:
        el._app = self
        if el._node_id == 0:
            self._pending_attach.append(el)
        for child in el._children:
            child._parent = el
            self._attach_subtree(child)

    def _register_widget(self, widget: Any) -> None:
        if widget not in self._widgets:
            self._widgets.append(widget)
            widget._on_mount(self)

    def _unregister_widget(self, widget: Any) -> None:
        if widget in self._widgets:
            self._widgets.remove(widget)

    def _resolve_image_id(self, img: Image) -> int:
        if img.path is not None:
            key = (img.path, 0)
            if key not in self._image_cache:
                img_id, w, h, _uv = self._engine.load_image(img.path)
                self._image_cache[key] = (img_id, w, h)
            return self._image_cache[key][0]
        if img.rgba is not None:
            key = (None, id(img.rgba))
            if key not in self._image_cache:
                img_id, _uv = self._engine.load_image_rgba(img.width, img.height, img.rgba)
                self._image_cache[key] = (img_id, img.width, img.height)
            return self._image_cache[key][0]
        raise ValueError("Image must specify either `path` or `rgba` bytes")

    def _resolve_image_uv(
        self,
        img: Image,
        target_w: float,
        target_h: float,
    ) -> tuple[float, float, float, float]:
        img_id = self._resolve_image_id(img)
        return self._engine.compute_image_uv(img_id, max(target_w, 1.0), max(target_h, 1.0), img.fit)

    def _ensure_video(self, video: Video) -> tuple[int, int]:
        key = (video.path, int(video.width), int(video.height))
        if self._video_active_key != key:
            w, h = self._engine.set_video_source(video.path, video.width, video.height)
            self._video_active_key = key
            return (w, h)
        return (video.width, video.height)

    def load_image(self, image_or_path: Image | str) -> int:
        img = Image.from_file(image_or_path) if isinstance(image_or_path, str) else image_or_path
        return self._resolve_image_id(img)

    def set_background(
        self,
        background: Image | Video | Token | Oklab | Oklch | str | None,
    ) -> None:
        """Project an `Image`, `Video`, color, or `None` onto the full viewport background."""
        self.background = background
        if background is None:
            self._engine.set_background_media("none")
            return
        if isinstance(background, Image):
            img_id = self._resolve_image_id(background)
            self._engine.set_background_media(
                "image",
                media_id=img_id,
                fit=background.fit,
                opacity=background.opacity,
            )
            return
        if isinstance(background, Video):
            self._ensure_video(background)
            self._engine.set_background_media(
                "video",
                media_id=0,
                path=background.path,
                fit=background.fit,
                opacity=background.opacity,
            )
            return
        self._engine.set_background_media("none")
        if isinstance(background, Token):
            self._push_theme_to_engine(self.theme, 80.0)
        elif isinstance(background, Oklab):
            self.theme.set(Token.SURFACE_PRIMARY, background)
        elif isinstance(background, Oklch):
            self.theme.set(Token.SURFACE_PRIMARY, background.to_oklab())
        elif isinstance(background, str):
            self.theme.set_hex(Token.SURFACE_PRIMARY, background)

    def set_theme(self, theme: Theme | str | int, duration_ms: float = 200.0) -> None:
        if isinstance(theme, Theme):
            self.theme = theme
            self._subscribe_active_theme(theme)
            self._push_theme_to_engine(theme, duration_ms)
        else:
            self._engine.set_theme(theme, duration_ms)

    def set_time_scale(self, time_scale: float) -> float:
        """Change global animation & synced-SFX playback speed multiplier (1.0 = normal)."""
        self.time_scale = max(float(time_scale), 0.05)
        for handle in list(self._active_animations):
            handle.rescale_for_time_scale(self.time_scale)
        return self.time_scale

    def list_fonts(self) -> list[str]:
        return self._engine.list_fonts()

    def register_font(self, path: str) -> int:
        return self._engine.register_font_file(path)

    def measure_paragraph(
        self,
        text: str,
        font_family: str = "Segoe UI",
        font_size: float = 16.0,
        bold: bool = False,
        italic: bool = False,
        max_width: float | None = None,
        line_height: float = 1.35,
        align: str = "left",
    ) -> tuple[float, float, list[tuple[str, float, float]]]:
        return self._engine.measure_paragraph(
            text,
            font_family=font_family,
            font_size=font_size,
            bold=bold,
            italic=italic,
            max_width=max_width,
            line_height=line_height,
            align=align,
        )

    def load_audio(self, audio_or_path: Audio | str) -> tuple[int, float]:
        if isinstance(audio_or_path, str):
            if audio_or_path.startswith("preset:"):
                audio = Audio.from_preset(audio_or_path.split(":", 1)[1])
            elif audio_or_path in ("click", "hover", "whoosh", "pop", "chime", "error", "toggle", "morph"):
                audio = Audio.from_preset(audio_or_path)
            else:
                audio = Audio.from_file(audio_or_path)
        else:
            audio = audio_or_path

        key = (audio.path, audio.preset)
        if key not in self._audio_cache:
            if audio.path is not None:
                clip_id, dur = self._engine.load_audio_wav(audio.path)
            else:
                preset = audio.preset or "click"
                clip_id, dur = self._engine.register_audio_preset(preset)
            self._audio_cache[key] = (clip_id, dur)
        return self._audio_cache[key]

    def play_audio(
        self,
        audio_or_path: Audio | str,
        *,
        volume: float | None = None,
        pan: float | None = None,
        rate: float | None = None,
        loop: bool | None = None,
        preserve_pitch: bool | None = None,
    ) -> AudioVoice:
        audio = (
            audio_or_path
            if isinstance(audio_or_path, Audio)
            else (
                Audio.from_preset(audio_or_path)
                if audio_or_path in ("click", "hover", "whoosh", "pop", "chime", "error", "toggle", "morph")
                else Audio.from_file(audio_or_path)
            )
        )
        clip_id, dur = self.load_audio(audio)
        vid = self._engine.play_audio_clip(
            clip_id,
            volume=audio.volume if volume is None else float(volume),
            pan=audio.pan if pan is None else float(pan),
            rate=audio.rate if rate is None else float(rate),
            looping=audio.loop if loop is None else bool(loop),
            preserve_pitch=audio.preserve_pitch if preserve_pitch is None else bool(preserve_pitch),
        )
        return AudioVoice(self._engine, vid, clip_id, dur)

    def _play_synced_audio(
        self,
        audio_or_path: Audio | str,
        duration_sec: float,
        preserve_pitch: bool = True,
    ) -> int | None:
        audio = (
            audio_or_path
            if isinstance(audio_or_path, Audio)
            else (
                Audio.from_preset(audio_or_path)
                if audio_or_path in ("click", "hover", "whoosh", "pop", "chime", "error", "toggle", "morph")
                else Audio.from_file(audio_or_path)
            )
        )
        clip_id, _dur = self.load_audio(audio)
        return self._engine.play_animation_sfx(
            clip_id,
            duration_sec=max(float(duration_sec), 0.01),
            volume=audio.volume,
            pan=audio.pan,
            preserve_pitch=preserve_pitch,
        )

    def render_audio_frames(self, frame_count: int = 1024) -> list[float]:
        """Step the headless audio mixer and return interleaved stereo f32 PCM samples."""
        return self._engine.render_audio_frames(int(frame_count))

    def flush(self) -> int:
        total = 0
        if self._pending_attach:
            pending = self._pending_attach
            self._pending_attach = []
            ids = self._engine.create_node_batch(len(pending), 0)
            for el, nid in zip(pending, ids):
                el._node_id = nid
                self._elements_by_id[nid] = el
            for el in pending:
                el._encode_initial(self._cmd)
        if self._cmd_buf:
            total = self._engine.submit_commands(self._cmd_buf)
            self._cmd_buf.clear()
        return total

    def _dispatch_events(
        self,
        pointer_pos: tuple[float, float] | None = None,
    ) -> list[tuple[int, str]]:
        events = self._engine.poll_events()
        px, py = pointer_pos if pointer_pos is not None else (0.0, 0.0)
        for nid, raw_ev in events:
            el = self._elements_by_id.get(nid)
            if el is None:
                continue
            if raw_ev.startswith("char:"):
                el._emit_event(Event(type="char", target=el, node_id=nid, x=px, y=py, data=raw_ev[5:]))
            elif raw_ev.startswith("key:"):
                el._emit_event(Event(type="key", target=el, node_id=nid, x=px, y=py, data=raw_ev[4:]))
            else:
                el._emit_event(Event(type=raw_ev, target=el, node_id=nid, x=px, y=py))
        return events

    def tick(self, dt: float = 1.0 / 120.0) -> int:
        self.flush()
        eff_dt = float(dt) * self.time_scale
        active = self._engine.step_frame(eff_dt)
        still_running: list[AnimationHandle] = []
        for h in self._active_animations:
            h._advance(eff_dt)
            if not h.finished:
                still_running.append(h)
        self._active_animations = still_running
        self._dispatch_events()
        if self._cmd_buf or self._pending_attach:
            self.flush()
        return active

    def stop(self) -> None:
        self._running = False

    def set_frameless(self, frameless: bool) -> None:
        self.frameless = bool(frameless)

    def set_window_shape(self, shape: Shape | None) -> None:
        self.window_shape = shape

    def window_control_elements(self) -> list[Element]:
        """Returns all attached elements carrying a composable WindowRole."""
        return [
            el
            for el in self._elements_by_id.values()
            if el.visible and el.window_role != WindowRole.NONE
        ]

    def run(self, max_frames: int | None = None, dt: float = 1.0 / 120.0) -> int:
        self._running = True
        frames = 0
        while self._running and (max_frames is None or frames < max_frames):
            self.tick(dt)
            frames += 1
        self._running = False
        return frames

    async def run_async(
        self,
        max_frames: int | None = None,
        dt: float = 1.0 / 120.0,
        sleep_dt: float = 0.0,
    ) -> int:
        self._running = True
        frames = 0
        while self._running and (max_frames is None or frames < max_frames):
            self.tick(dt)
            frames += 1
            await asyncio.sleep(sleep_dt)
        self._running = False
        return frames

    def _queue_text_overlays(self) -> None:
        self._engine.clear_text_overlays()
        for el in self._elements_by_id.values():
            if not el.visible or not el.text:
                continue
            st_tuple = self._engine.node_state(el._node_id)
            if st_tuple is None:
                continue
            cx, cy, hw, hh, _s, _m = st_tuple
            style = el.effective_style()
            theme = el.effective_theme() or self.theme
            if isinstance(el.text_color, Token):
                col = theme.get(el.text_color).to_tuple()
            elif el.text_color is not None:
                col = _coerce_tint(el.text_color, el.opacity).to_tuple()
            else:
                col = theme.get(Token.TEXT_PRIMARY).to_tuple()
            self._engine.add_text_overlay(
                el.text,
                x=cx - hw + style.padding,
                y=cy - style.font_size * 0.5,
                font_family=style.font_family,
                font_size=style.font_size,
                bold=style.bold,
                italic=style.italic,
                color_oklab=col,
                max_width=max(hw * 2.0 - style.padding * 2.0, 20.0),
                line_height=style.line_height,
                align="left",
                layer=el.z_index,
            )
        for widget in self._widgets:
            if getattr(widget.root, "visible", True):
                widget.collect_text_overlays(self)

    def render_frame(self) -> None:
        self.flush()
        self._queue_text_overlays()
        self._engine.render_frame()

    def save_png(self, path: str) -> None:
        self._engine.save_png(path)

    def render_to_png(self, path: str) -> None:
        self.render_frame()
        self.save_png(path)

    def render_to_rgba(self) -> bytes:
        """Render the current frame and return raw tight RGBA bytes in memory (no disk I/O)."""
        self.render_frame()
        return self._engine.read_rgba_bytes()

    def hit_test(self, x: float, y: float) -> int | None:
        self.flush()
        return self._engine.hit_test(x, y)

    def inject_click(self, x: float, y: float) -> int | None:
        self.flush()
        hit = self._engine.inject_click(x, y)
        self._dispatch_events(pointer_pos=(float(x), float(y)))
        if self._cmd_buf or self._pending_attach:
            self.flush()
        return hit

    def inject_char(self, ch: str) -> int | None:
        self.flush()
        target = self._engine.inject_char(ch)
        self._dispatch_events()
        if self._cmd_buf or self._pending_attach:
            self.flush()
        return target

    def type_text(self, text: str) -> int | None:
        """Type a string character-by-character into the currently focused TextField or table cell."""
        last: int | None = None
        for ch in text:
            last = self.inject_char(ch)
        return last

    def inject_key(self, key: str, shift: bool = False) -> int | None:
        self.flush()
        target = self._engine.inject_key(key, shift)
        self._dispatch_events()
        if self._cmd_buf or self._pending_attach:
            self.flush()
        return target

    def set_focus_trap(self, root: Element | int | None = None) -> bool:
        self.flush()
        if root is None:
            return self._engine.set_focus_trap(None)
        nid = root.node_id if isinstance(root, Element) else int(root)
        return self._engine.set_focus_trap(nid)

    def set_focus(self, target: Element | int | None = None) -> bool:
        self.flush()
        if target is None:
            return self._engine.set_focus(None)
        nid = target.node_id if isinstance(target, Element) else int(target)
        return self._engine.set_focus(nid)

    def focused_node(self) -> int | None:
        return self._engine.focused_node()

    def a11y_snapshot(self) -> list[tuple[int, str, str, bool, list[float]]]:
        self.flush()
        return self._engine.a11y_snapshot()

    def node_count(self) -> int:
        self.flush()
        return self._engine.node_count()

    def node_state(self, target: Element | int) -> tuple[float, float, float, float, int, float] | None:
        self.flush()
        nid = target.node_id if isinstance(target, Element) else int(target)
        return self._engine.node_state(nid)
