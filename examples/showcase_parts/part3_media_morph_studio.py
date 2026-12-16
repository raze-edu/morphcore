"""Part 3: Rich Media & Audio Morphing Studio (Hybrid, Action -> Object, Frameless Shaped Window)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import morphcore as mc
from morphcore import (
    Audio,
    AudioPlayer,
    CsgOp,
    Element,
    Image,
    MediaSurface,
    Paragraph,
    Shape,
    Slider,
    State,
    Token,
    Video,
    WindowRole,
)

from .design_system import (
    ControlFsmButton,
    TYPOGRAPHY_SCALE,
    make_dark_lab_theme,
)


def _make_procedural_studio_rgba(width: int = 256, height: int = 256) -> bytes:
    """Generate a high-contrast geometric OKLCH-inspired procedural gradient texture (no external file deps)."""
    buf = bytearray(width * height * 4)
    idx = 0
    for y in range(height):
        ny = (y / max(height - 1, 1)) * 2.0 - 1.0
        for x in range(width):
            nx = (x / max(width - 1, 1)) * 2.0 - 1.0
            r = math.hypot(nx, ny)
            ring = 0.5 + 0.5 * math.sin(r * 14.0 - math.atan2(ny, nx) * 2.0)
            red = int(min(max(24 + 90 * (1.0 - r * 0.5) + 80 * ring, 0), 255))
            grn = int(min(max(68 + 130 * ring + 30 * (nx * 0.5 + 0.5), 0), 255))
            blu = int(min(max(135 + 100 * (ny * 0.5 + 0.5) + 20 * ring, 0), 255))
            buf[idx] = red
            buf[idx + 1] = grn
            buf[idx + 2] = blu
            buf[idx + 3] = 255
            idx += 4
    return bytes(buf)


_STAR_SVG = "M 0 -1 L 0.28 -0.32 L 1 -0.25 L 0.45 0.22 L 0.62 0.95 L 0 0.55 L -0.62 0.95 L -0.45 0.22 L -1 -0.25 L -0.28 -0.32 Z"


@dataclass
class MediaMorphStudioHandle:
    app: mc.App
    stage_surface: MediaSurface
    pip_video: MediaSurface
    audio_player: AudioPlayer
    time_scale_slider: Slider
    preset_buttons: dict[str, ControlFsmButton]
    reset_button: ControlFsmButton
    active_preset: State[str]
    telemetry_text: State[str]
    audit_rects: list[tuple[float, float, float, float]]
    live_audio: bool = False

    def apply_morph_preset(self, preset: str) -> None:
        self.active_preset.set(preset)
        for k, btn in self.preset_buttons.items():
            btn.set_selected(k == preset)
        if preset == "circle":
            target_shape = Shape.circle()
        elif preset == "csg":
            target_shape = Shape.csg(Shape.polygon(sides=6), CsgOp.SMOOTH_MIN, smooth_k=14.0)
        elif preset == "svg":
            target_shape = Shape.path(_STAR_SVG)
        else:
            target_shape = Shape.squircle(radius="2.5vmin")

        # Morph with animation-synced pitch-preserving time-stretched audio
        self.stage_surface.root.morph_to(
            target_shape,
            duration_ms=420.0,
            sound=Audio.from_preset("whoosh", preserve_pitch=True),
            sync_sound_duration=True,
        )
        for _ in range(18):
            self.app.tick()
        self.refresh_telemetry()

    def set_time_scale(self, scale: float) -> float:
        actual = self.app.set_time_scale(scale)
        self.refresh_telemetry()
        return actual

    def reset_stage(self) -> None:
        self.app.set_time_scale(1.0)
        self.time_scale_slider.set_value(1.0)
        self.apply_morph_preset("squircle")

    def refresh_telemetry(self) -> float:
        if self.live_audio:
            rms = 0.0
            audio_line = f"Audio Output: LIVE (cpal) | {'PLAYING' if self.audio_player.playing_state.value else 'READY'}"
        else:
            pcm = self.app.render_audio_frames(512)
            rms = math.sqrt(sum(s * s for s in pcm) / max(len(pcm), 1)) if pcm else 0.0
            audio_line = f"Audio Mixer RMS: {rms:.4f}"
        chrome_count = len(self.app.window_control_elements())
        self.telemetry_text.set(
            f"Active Morph: {self.active_preset.value.upper()}\n"
            f"Time Scale: {self.app.time_scale:.2f}x (Pitch-Preserving)\n"
            f"Window Chrome Roles: {chrome_count} (Frameless)\n"
            f"{audio_line}"
        )
        return rms


def build_media_morph_studio(*, headless: bool = True, live_audio: bool = False) -> MediaMorphStudioHandle:
    """Build Part 3: Frameless shaped creative studio with AAA 44x44 targets & synced audio."""
    theme = make_dark_lab_theme()
    app = mc.App(
        theme=theme,
        width=1280,
        height=720,
        headless=headless,
        frameless=True,
        transparent=True,
        window_shape=Shape.squircle(radius="3vmin"),
        live_audio=live_audio,
    )

    h2_sz, h2_lh = TYPOGRAPHY_SCALE["h2"]
    cap_sz, cap_lh = TYPOGRAPHY_SCALE["caption"]

    # Composable Frameless Window Chrome (distinct chrome strip)
    chrome_bar = Element(
        shape=Shape.rect(radius=12.0),
        size=(1232.0, 56.0),
        pos=(640.0, 48.0),
        fill=Token.SURFACE_ELEVATED,
        window_role=WindowRole.DRAG_MOVE,
        role="banner",
        aria_label="Window Drag Bar",
        interactive=True,
    )
    chrome_title = Paragraph(
        "Part 3: Media & Audio Morph Studio  |  Action -> Object  |  Frameless Shaped Window",
        pos=(476.0, 48.0),
        size=(840.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=3,
    )
    # AAA 44x44 window control buttons with WindowRole
    min_btn = Element(
        shape=Shape.squircle(radius="1vmin"),
        size=(44.0, 44.0),
        pos=(1172.0, 48.0),
        fill=Token.SURFACE_SECONDARY,
        text="_",
        text_color=Token.TEXT_PRIMARY,
        window_role=WindowRole.MINIMIZE,
        role="button",
        aria_label="Minimize Window",
        interactive=True,
        focusable=True,
        tab_index=1,
        z_index=4,
    )
    close_btn = Element(
        shape=Shape.squircle(radius="1vmin"),
        size=(44.0, 44.0),
        pos=(1224.0, 48.0),
        fill=Token.DANGER,
        text="X",
        text_color=Token.TEXT_ON_ACCENT,
        window_role=WindowRole.CLOSE,
        role="button",
        aria_label="Close Window",
        interactive=True,
        focusable=True,
        tab_index=2,
        z_index=4,
    )
    app.root.add_many([chrome_bar, chrome_title, min_btn, close_btn])

    # Left Action Rail (x=32..256, width=224, cx=144) — AAA >= 44x44 targets
    rail_bg = Element(
        shape=Shape.rect(radius=14.0),
        size=(224.0, 584.0),
        pos=(144.0, 396.0),
        fill=Token.SURFACE_SECONDARY,
        role="navigation",
        aria_label="Morph Tools",
        interactive=False,
        z_index=-2,
    )
    rail_hdr = Paragraph(
        "Morph Presets",
        pos=(144.0, 134.0),
        size=(192.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    app.root.add_many([rail_bg, rail_hdr])

    preset_defs = [
        ("circle", "Circle Portal"),
        ("csg", "CSG Smooth Union"),
        ("svg", "SVG Star Path"),
    ]
    preset_buttons: dict[str, ControlFsmButton] = {}
    for idx, (key, label) in enumerate(preset_defs):
        btn = ControlFsmButton(
            label,
            pos=(144.0, 196.0 + idx * 64.0),
            size=(192.0, 48.0),  # AAA >= 44x44
            variant="secondary",
            selected=False,
            sound="morph",
            tab_index=3 + idx,
        )
        preset_buttons[key] = btn
        app.root.add(btn)

    # Spatially separated destructive reset action at bottom of rail (>= 200px away)
    reset_btn = ControlFsmButton(
        "Reset Stage",
        pos=(144.0, 640.0),
        size=(192.0, 44.0),
        variant="danger",
        sound="pop",
        tab_index=6,
    )
    app.root.add(reset_btn)

    # Center Stage (x=280..864, width=584, cx=572, cy=396, height=584)
    stage_bg = Element(
        shape=Shape.rect(radius=16.0),
        size=(584.0, 584.0),
        pos=(572.0, 396.0),
        fill=Token.SURFACE_SUNKEN,
        role="region",
        aria_label="Media Morphing Stage",
        interactive=False,
    )
    studio_img = Image.from_rgba(256, 256, _make_procedural_studio_rgba(256, 256), fit="cover")
    stage_surface = MediaSurface(
        studio_img,
        shape=Shape.squircle(radius="2.5vmin"),
        size=(360.0, 360.0),
        pos=(572.0, 360.0),
        z_index=2,
    )
    # Secondary Picture-in-Picture Video projection badge
    pip_video = MediaSurface(
        Video(path="synthetic://demo_stream", width=160, height=96, fit="cover"),
        shape=Shape.capsule(),
        size=(168.0, 72.0),
        pos=(740.0, 616.0),
        z_index=3,
    )
    pip_lbl = Paragraph(
        "Live NV12 Video Projection",
        pos=(444.0, 624.0),
        size=(260.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
        z_index=3,
    )
    app.root.add_many([stage_bg, stage_surface, pip_video, pip_lbl])

    # Right Audio & Time-Stretch Panel (x=888..1248, width=360, cx=1068, cy=396)
    audio_panel = Element(
        shape=Shape.rect(radius=14.0),
        size=(360.0, 584.0),
        pos=(1068.0, 396.0),
        fill=Token.SURFACE_SECONDARY,
        role="region",
        aria_label="Audio and Time Stretch Controls",
        interactive=False,
        z_index=-2,
    )
    audio_hdr = Paragraph(
        "Audio & Synced SFX",
        pos=(1068.0, 134.0),
        size=(312.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    audio_player = AudioPlayer(
        Audio.from_preset("chime", volume=0.75, preserve_pitch=True),
        pos=(1068.0, 200.0),
        size=(312.0, 56.0),
    )

    ts_state = State(1.0, name="studio_time_scale")
    ts_lbl = Paragraph(
        "Animation & SFX Time Scale (0.25x - 2.0x)",
        pos=(1068.0, 276.0),
        size=(312.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
        z_index=2,
    )
    time_scale_slider = Slider(
        ts_state,
        min_val=0.25,
        max_val=2.0,
        pos=(1068.0, 312.0),
        size=(312.0, 28.0),
        tab_index=7,
    )

    active_preset = State("squircle", name="studio_active_preset")
    telemetry_text = State("", name="studio_telemetry")
    telemetry_card = Paragraph(
        telemetry_text,
        pos=(1068.0, 488.0),
        size=(312.0, 176.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_PRIMARY,
        fill=Token.SURFACE_SUNKEN,
        padding=16.0,
        z_index=2,
    )

    app.root.add_many([audio_panel, audio_hdr, audio_player, ts_lbl, time_scale_slider, telemetry_card])

    handle = MediaMorphStudioHandle(
        app=app,
        stage_surface=stage_surface,
        pip_video=pip_video,
        audio_player=audio_player,
        time_scale_slider=time_scale_slider,
        preset_buttons=preset_buttons,
        reset_button=reset_btn,
        active_preset=active_preset,
        telemetry_text=telemetry_text,
        live_audio=live_audio,
        audit_rects=[
            (24, 20, 1232, 56),    # window chrome bar
            (48, 120, 192, 240),   # preset rail controls
            (48, 618, 192, 44),    # reset button
            (392, 180, 360, 360),  # active morph surface
            (912, 120, 312, 456),  # audio & telemetry panel
        ],
    )

    for key, btn in preset_buttons.items():
        btn.on("click", lambda _ev, p=key: handle.apply_morph_preset(p))
    reset_btn.on("click", lambda _ev: handle.reset_stage())
    time_scale_slider.on("change", lambda ev: handle.set_time_scale(float(ev.data)))

    app.flush()
    time_scale_slider.set_value(1.0)
    handle.refresh_telemetry()
    for _ in range(12):
        app.tick()
    return handle
