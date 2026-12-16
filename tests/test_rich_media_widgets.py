"""End-to-end tests for fonts, paragraphs, textfields, universal morphing, media/video,
time-stretched synced audio, math equations, graphs, editable tables, themes & custom blocks."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from PIL import Image as PilImage

import morphcore as mc
from morphcore.types import CsgOp, ShapeKind


def _write_test_png(path: Path, w: int = 64, h: int = 64) -> Path:
    img = PilImage.new("RGBA", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = ((x * 4) % 256, (y * 4) % 256, 210, 255)
    img.save(path)
    return path


def _write_sine_wav(path: Path, duration_sec: float = 0.5, sample_rate: int = 48_000) -> Path:
    frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        buf = bytearray()
        for i in range(frames):
            val = int(16000.0 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            buf.extend(struct.pack("<h", val))
        wf.writeframes(bytes(buf))
    return path


def test_fonts_and_multiline_paragraph(tmp_path) -> None:
    app = mc.App(width=640, height=400, headless=True)
    fonts = app.list_fonts()
    assert isinstance(fonts, list) and len(fonts) > 0

    w, h, lines = app.measure_paragraph(
        "MorphCore supports wrapped multiline paragraphs and system fonts.\nSecond explicit line.",
        font_family=fonts[0],
        font_size=16.0,
        max_width=240.0,
        line_height=1.35,
        align="left",
    )
    assert w > 0.0 and h > 20.0
    assert len(lines) >= 2

    para = mc.Paragraph(
        "First wrapped paragraph block with rich MSDF glyph typography.\nSecond line.",
        pos=(320, 200),
        size=(320, 140),
        font_family=fonts[0],
        font_size=18.0,
        fill=mc.Token.SURFACE_ELEVATED,
    )
    app.root.add(para)
    out = tmp_path / "paragraph.png"
    app.render_to_png(str(out))
    assert out.exists() and out.stat().st_size > 0


def test_textfield_typing_cursor_password_and_events(tmp_path) -> None:
    app = mc.App(width=640, height=400, headless=True)
    val_state = mc.State("")
    changes: list[str] = []
    submitted: list[str] = []

    tf = mc.TextField(
        val_state,
        placeholder="Enter token...",
        pos=(320, 180),
        size=(280, 44),
        password=False,
    )
    tf.on("change", lambda ev: changes.append(ev.data))
    tf.on("submit", lambda ev: submitted.append(ev.data))
    app.root.add(tf)
    app.tick()

    # Click inside TextField -> focuses and accepts typed chars + editing keys
    assert app.inject_click(320, 180) == tf.node_id
    assert tf.focused is True

    app.type_text("morph")
    assert val_state.value == "morph"
    assert tf.cursor == 5

    app.inject_key("ArrowLeft")
    app.inject_key("ArrowLeft")
    app.type_text("_")
    assert val_state.value == "mor_ph"

    app.inject_key("Backspace")
    assert val_state.value == "morph"

    app.inject_key("Home")
    app.inject_key("Delete")
    assert val_state.value == "orph"

    app.inject_key("End")
    app.inject_key("Enter")
    assert submitted == ["orph"]
    assert len(changes) >= 4

    tf.password = True
    assert tf.display_text() == "****"

    out = tmp_path / "textfield.png"
    app.render_to_png(str(out))
    assert out.exists()


def test_universal_morphing_sdf_svg_csg_and_widgets() -> None:
    app = mc.App(width=800, height=600, headless=True)
    el = mc.Element(
        shape=mc.Shape.circle(),
        size=(100, 100),
        pos=(200, 200),
        fill=mc.Token.ACCENT_PRIMARY,
    )
    btn = mc.Button("Morph Me", pos=(500, 200), size=(140, 48))
    app.root.add_many([el, btn])
    app.tick()

    # Circle -> Star -> SVG Path -> Smooth CSG
    el.morph_to(mc.Shape.star(points=6, inner=0.45), size=(180, 180), duration_ms=120.0)
    app.run(max_frames=30)
    _, s_b, _ = app._engine.node_morph_state(el.node_id)
    assert s_b == ShapeKind.STAR

    el.morph_to(
        mc.Shape.path("M -40 -40 L 40 0 L -40 40 Z").with_csg(CsgOp.SMOOTH_MIN, 12.0),
        duration_ms=120.0,
    )
    app.run(max_frames=30)
    _, s_b2, _ = app._engine.node_morph_state(el.node_id)
    assert s_b2 == ShapeKind.VECTOR_PATH

    btn.morph_to(mc.Shape.capsule(), size=(220, 60), pos=(520, 260), duration_ms=120.0)
    app.run(max_frames=35)
    cx, cy, hw, hh, _, _ = app.node_state(btn.root)
    assert math.isclose(cx, 520.0, abs_tol=2.0)
    assert math.isclose(cy, 260.0, abs_tol=2.0)
    assert math.isclose(hw, 110.0, abs_tol=2.0)
    assert math.isclose(hh, 30.0, abs_tol=2.0)


def test_image_and_video_projection_on_objects_and_background(tmp_path) -> None:
    png_path = _write_test_png(tmp_path / "texture.png", 64, 64)
    raw_rgba = bytes([255, 64, 32, 255] * (16 * 16))

    # 1) Image background + Image & Video morphable objects rendered simultaneously
    app = mc.App(
        width=640,
        height=360,
        headless=True,
        background=mc.Image.from_file(str(png_path), fit="cover", opacity=0.9),
    )
    img_card = mc.MediaSurface(
        mc.Image.from_rgba(16, 16, raw_rgba, fit="fill"),
        shape=mc.Shape.circle(),
        size=(120, 120),
        pos=(180, 180),
    )
    vid_card = mc.Element(
        shape=mc.Shape.star(points=5, inner=0.5),
        size=(150, 150),
        pos=(460, 180),
        fill=mc.Video("synthetic.mp4", fit="cover", opacity=1.0, width=320, height=180),
    )
    app.root.add_many([img_card, vid_card])
    app.tick()

    out_img_bg = tmp_path / "bg_img_and_objects.png"
    app.render_to_png(str(out_img_bg))
    assert out_img_bg.exists()
    im1 = PilImage.open(out_img_bg).convert("RGB")
    # Background vs orange RGBA card vs procedural NV12 star should have distinct colors
    bg_px = im1.getpixel((10, 10))
    card_px = im1.getpixel((180, 180))
    vid_px = im1.getpixel((460, 180))
    assert bg_px != card_px
    assert vid_px != bg_px

    # 2) Switch full viewport background to Video too!
    app.set_background(mc.Video("bg_video.mp4", fit="cover", opacity=0.7, width=320, height=180))
    out_vid_bg = tmp_path / "bg_video_and_objects.png"
    app.render_to_png(str(out_vid_bg))
    assert out_vid_bg.exists() and out_vid_bg.stat().st_size > 0


def test_standalone_audio_and_animation_synced_time_stretch(tmp_path) -> None:
    wav_path = _write_sine_wav(tmp_path / "tone.wav", duration_sec=0.5)
    app = mc.App(width=640, height=360, headless=True)

    # 1) Standalone AudioPlayer
    player = mc.AudioPlayer(str(wav_path), pos=(180, 280), volume=0.7, loop=True)
    app.root.add(player)
    app.tick()

    voice = player.play()
    assert voice is not None and voice.voice_id is not None
    pcm = app.render_audio_frames(512)
    assert len(pcm) == 1024
    assert any(abs(s) > 1e-4 for s in pcm)

    player.pause()
    assert player.voice_state is not None and player.voice_state.paused is True
    player.resume()
    player.seek(0.1)
    player.set_volume(0.5)
    player.set_pan(-0.5)
    player.set_rate(1.25)
    player.stop()
    st_after = player.voice_state
    assert st_after is not None and st_after.active is False

    # 2) Animation-synced SFX whose duration stretches dynamically with animation & time_scale
    box = mc.Element(shape=mc.Shape.rect(), size=(80, 80), pos=(320, 160), fill=mc.Token.ACCENT_PRIMARY)
    app.root.add(box)
    app.tick()

    handle = box.animate(
        shape=mc.Shape.squircle(radius="2vmin"),
        size=(240, 140),
        duration_ms=250.0,
        sound=mc.Audio.from_file(str(wav_path)),
        sync_sound_duration=True,
        preserve_pitch=True,
    )
    assert handle.voice_id is not None
    s1 = app._engine.voice_state(handle.voice_id)
    assert s1 is not None
    nat_dur = s1[4]
    assert math.isclose(nat_dur, 0.5, rel_tol=0.02)
    assert math.isclose(s1[5], 0.25, rel_tol=0.05)  # target_duration_sec == 0.25s
    assert math.isclose(s1[6], nat_dur / 0.25, rel_tol=0.05)  # rate ~ 2.0x

    # Render synced audio samples
    pcm_synced = app.render_audio_frames(512)
    assert any(abs(s) > 1e-4 for s in pcm_synced)

    # Stretch live animation to 1000ms -> audio target_duration_sec widens to ~1.0s & rate drops ~0.5x!
    handle.set_duration(1000.0)
    s2 = app._engine.voice_state(handle.voice_id)
    assert s2 is not None
    assert s2[5] > 0.85
    assert s2[6] < 0.7

    # Double app.time_scale -> remaining wall-clock duration halves & playback rate doubles!
    app.set_time_scale(2.0)
    s3 = app._engine.voice_state(handle.voice_id)
    assert s3 is not None
    assert math.isclose(s3[5], s2[5] * 0.5, rel_tol=0.1)
    assert math.isclose(s3[6], s2[6] * 2.0, rel_tol=0.1)


def test_math_equation_layout_and_render(tmp_path) -> None:
    expr = r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a} + \int_0^\infty e^{-\alpha t} dt"
    layout = mc.layout_math(expr, font_size=22.0)
    assert layout.width > 80.0 and layout.height > 20.0
    assert len(layout.rules) >= 2  # frac bar + sqrt bar
    assert any("\u221a" in r.text or "\u222b" in r.text for r in layout.runs)

    app = mc.App(width=640, height=300, headless=True)
    latex_state = mc.State(expr)
    eq = mc.MathEquation(latex_state, pos=(320, 150), size=(540, 120), font_size=22.0)
    app.root.add(eq)
    app.tick()
    assert len(eq._rule_pool) >= 2

    latex_state.set(r"\begin{pmatrix} 1 & 0 \\ 0 & \theta \end{pmatrix}")
    app.tick()
    out = tmp_path / "math_eq.png"
    app.render_to_png(str(out))
    assert out.exists() and out.stat().st_size > 0


def test_dynamic_graphs_and_network_events(tmp_path) -> None:
    app = mc.App(width=700, height=440, headless=True)
    clicks: list[dict] = []

    graph = mc.Graph(
        kind="bar",
        title="Latency",
        series=[mc.DataSeries("P99", [10.0, 25.0, 18.0, 40.0])],
        pos=(350, 220),
        size=(520, 300),
    )
    graph.on("point_click", lambda ev: clicks.append(ev.data))
    app.root.add(graph)
    app.tick()

    # Click the tallest bar mark directly via its computed position
    bar_el = graph._mark_pool[3]
    cx, cy, _, _, _, _ = app.node_state(bar_el)
    assert app.inject_click(cx, cy) == bar_el.node_id
    assert len(clicks) == 1 and clicks[0]["index"] == 3 and clicks[0]["y"] == 40.0

    # Dynamic point update & kind switch -> line
    graph.update_point(0, 1, 55.0)
    graph.set_kind("line")
    app.run(max_frames=30)
    assert any(el.visible for el in graph._edge_pool)

    # Switch to interactive network graph
    node_clicks = []
    graph.on("node_click", lambda ev: node_clicks.append(ev.data.id))
    graph.set_network(
        nodes=[
            mc.GraphNode("a", "API", 0.2, 0.5, value=1.2),
            mc.GraphNode("b", "GPU", 0.8, 0.5, value=1.5),
        ],
        edges=[mc.GraphEdge("a", "b", weight=1.4)],
    )
    app.run(max_frames=30)
    n0_cx, n0_cy, _, _, _, _ = app.node_state(graph._mark_pool[0])
    app.inject_click(n0_cx, n0_cy)
    assert node_clicks == ["a"]

    out = tmp_path / "graph_network.png"
    app.render_to_png(str(out))
    assert out.exists()


def test_dynamic_editable_table(tmp_path) -> None:
    app = mc.App(width=760, height=480, headless=True)
    edits: list[dict] = []

    table = mc.EditableTable(
        columns=[
            mc.Column("item", "Item", width=180, editable=True),
            mc.Column("qty", "Qty", width=100, editable=True, validator=int),
        ],
        rows=[
            {"item": "Alpha", "qty": 10},
            {"item": "Beta", "qty": 5},
        ],
        pos=(380, 240),
        size=(440, 260),
    )
    table.on("cell_edit", lambda ev: edits.append(ev.data))
    app.root.add(table)
    app.tick()

    # Dynamic add/remove row & column
    idx = table.add_row({"item": "Gamma", "qty": 25})
    assert idx == 2
    assert len(table.to_dicts()) == 3
    table.add_column(mc.Column("note", "Note", width=120), default="ok")
    assert "note" in table.to_dicts()[0]

    # Sort descending by qty -> Gamma (25) first, Alpha (10), Beta (5)
    table.sort_by("qty", descending=True)
    assert table.rows[0]["item"] == "Gamma"

    # Inline cell edit via keyboard on row 0 ("Alpha" original idx 0)
    app.tick()
    assert table.begin_edit(0, "qty") is True
    app.inject_key("End")
    app.inject_key("Backspace")
    app.inject_key("Backspace")
    app.type_text("99")
    app.inject_key("Enter")
    assert table.get_cell(0, "qty") == 99
    assert any(e["column"] == "qty" and e["value"] == 99 for e in edits)

    # Filter & CSV export
    table.filter_rows(lambda r: r["item"] != "Beta")
    assert len(table.rows) == 2
    assert "Gamma" in table.to_csv()
    table.remove_column("note")
    table.remove_row(1)
    assert len(table.to_dicts()) == 2

    out = tmp_path / "table.png"
    app.render_to_png(str(out))
    assert out.exists()


def test_editable_global_and_scoped_themes() -> None:
    global_theme = mc.DARK_OKLCH.clone("CustomGlobal")
    app = mc.App(theme=global_theme, width=640, height=400, headless=True)

    global_card = mc.Element(pos=(180, 200), size=(140, 140), fill=mc.Token.ACCENT_PRIMARY)

    # Scoped theme independently overrides a subtree
    scoped_theme = mc.LIGHT_OKLCH.clone("ScopedCard")
    scoped_theme.set_hex(mc.Token.ACCENT_PRIMARY, "#FF5500")
    scoped_parent = mc.Element(
        pos=(460, 200),
        size=(200, 200),
        fill=mc.Token.SURFACE_ELEVATED,
        theme=scoped_theme,
        style=mc.Style(font_family="Consolas", font_size=18.0),
    )
    scoped_child = mc.Element(pos=(460, 200), size=(100, 100), fill=mc.Token.ACCENT_PRIMARY)
    scoped_parent.add(scoped_child)

    editor = mc.ThemeEditor(scoped_theme, target=scoped_parent, pos=(460, 350))
    app.root.add_many([global_card, scoped_parent, editor])
    app.tick()

    assert scoped_child.effective_theme() is scoped_theme
    assert scoped_child.effective_style().font_family == "Consolas"
    assert global_card.effective_theme() is global_theme

    # Mutate global theme & auto-contrast
    global_theme.set_hex(mc.Token.SURFACE_PRIMARY, "#0B1020")
    global_theme.enforce_auto_contrast(app._engine)
    app.tick()

    # Mutate scoped theme via ThemeEditor + export/import roundtrip
    editor.set_hex(mc.Token.ACCENT_PRIMARY, "#00CC88")
    app.tick()
    exported = editor.export_dict()
    assert exported["name"] == "ScopedCard"
    editor.import_dict(exported)


def test_custom_widget_block_with_reactive_store_and_computed() -> None:
    class CounterBlock(mc.Block):
        def __init__(self, store: mc.Store, *, pos=(320, 200)) -> None:
            self.store = store
            self.count_state = store.field("count")
            self.summary = mc.Computed(
                lambda: f"Total={self.count_state.value}",
                self.count_state,
            )
            root = mc.Element(
                shape=mc.Shape.squircle(radius="1.5vmin"),
                size=(240, 140),
                pos=pos,
                fill=mc.Token.SURFACE_ELEVATED,
            )
            super().__init__(root)
            self.label = mc.Paragraph(self.summary, pos=(pos[0], pos[1] - 25), size=(200, 36))
            self.button = mc.Button("Increment", pos=(pos[0], pos[1] + 25), size=(140, 40))
            self.button.on("click", lambda _ev: self._on_inc())
            self.add(self.label)
            self.add(self.button)

        def _on_inc(self) -> None:
            self.store.count += 1
            self.emit("updated", self.store.count)

    app = mc.App(width=640, height=400, headless=True)
    store = mc.Store(count=0)
    block = CounterBlock(store)
    events: list[int] = []
    block.on("updated", lambda ev: events.append(ev.data))

    app.root.add(block)
    app.tick()

    assert block.label.text == "Total=0"
    app.inject_click(320, 225)
    app.inject_click(320, 225)

    assert store.count == 2
    assert block.label.text == "Total=2"
    assert events == [1, 2]


def test_responsive_container_reflow_scroll_and_min_size() -> None:
    app = mc.App(width=1000, height=700, headless=True)
    container = mc.ResponsiveContainer(
        pos=(500, 350),
        size=(900, 500),
        overflow="reflow",
        columns_landscape=2,
        columns_portrait=1,
        breakpoint_width=700.0,
        item_min_height=180.0,
    )
    for i in range(4):
        container.add_item(mc.Element(size=(200, 140), fill=mc.Token.SURFACE_ELEVATED, aria_label=f"Card {i}"))
    app.root.add(container)
    app.tick()

    # Landscape wide -> 2 columns, no vertical scroll needed (2 rows * 180 + gaps < 500)
    assert container.active_columns(900, 500) == 2
    assert container.max_scroll_y == 0.0

    # Shrink to narrow/portrait -> automatically reflows to 1 column & enables scrollbar!
    container.resize(480, 520)
    app.tick()
    assert container.active_columns(480, 520) == 1
    assert container.max_scroll_y > 0.0
    assert container._scroll_track.visible is True
    assert container.scroll_by(120.0) == 120.0

    # Strict `min_size` overflow prevents shrinking below required content bounds
    strict = mc.ResponsiveContainer(
        pos=(300, 300),
        size=(500, 400),
        overflow="min_size",
        columns_landscape=2,
        item_min_height=180.0,
    )
    for i in range(4):
        strict.add_item(mc.Element(size=(180, 140), fill=mc.Token.SURFACE_ELEVATED))
    app.root.add(strict)
    app.tick()
    clamped_w, clamped_h = strict.resize(150, 150)
    req_w, req_h = strict.min_content_size(150, 150)
    assert clamped_w >= req_w and clamped_h >= req_h

