"""Phase 5 test suite for MorphCore Python bindings (`_morphcore` + `morphcore`)."""

from __future__ import annotations

import asyncio
import math
import time

import morphcore as mc
from morphcore.types import ShapeKind


def test_specs_9_2_circle_to_video_morph(tmp_path) -> None:
    """Runs the exact specs.md §9.2 snippet and verifies batched CommandBuffer, hit-test, and morph progression."""
    app = mc.App(theme=mc.themes.DARK_OKLCH)

    btn = mc.Element(
        shape=mc.Shape.circle(),
        size=("12vmin", "12vmin"),
        pos=("50vw", "50vh"),
        anchor="center",
        fill=mc.Token.ACCENT_PRIMARY,
        aria_label="Play Video",
    )

    clicks: list[mc.Event] = []

    def on_click(event: mc.Event) -> None:
        clicks.append(event)
        btn.animate(
            shape=mc.Shape.squircle(radius="2vmin"),
            size=("60vw", "33.75vw"),
            fill=mc.Video("intro.mp4", autoplay=True, loop=True),
            spring=mc.Spring(stiffness=280, damping=24),
        )

    btn.on("click", on_click)
    app.root.add(btn)
    app.run(max_frames=1)

    # 12vmin of 720p = 86.4 -> half_size = 43.2 at center (640, 360)
    cx, cy, hw, hh, shape_a, morph_t = app.node_state(btn)
    assert math.isclose(cx, 640.0, rel_tol=1e-4)
    assert math.isclose(cy, 360.0, rel_tol=1e-4)
    assert math.isclose(hw, 43.2, rel_tol=1e-4)
    assert math.isclose(hh, 43.2, rel_tol=1e-4)
    assert shape_a == ShapeKind.CIRCLE
    assert morph_t == 0.0

    # Exact narrow-phase SDF circle hit-test: AABB corner (640+40, 360+40) is outside radius 43.2 -> miss
    assert app.hit_test(680.0, 400.0) is None
    assert app.hit_test(640.0, 360.0) == btn.node_id

    # Click center -> triggers on_click -> queues StartMorph + StartSpring + Video fill
    hit_id = app.inject_click(640.0, 360.0)
    assert hit_id == btn.node_id
    assert len(clicks) == 1
    assert clicks[0].type == "click"
    assert clicks[0].target is btn

    # Mid-morph progression after 12 frames (100ms at 120Hz)
    app.run(max_frames=12)
    _, _, mid_hw, mid_hh, _, mid_t = app.node_state(btn)
    assert 0.05 < mid_t < 0.99
    assert 43.2 < mid_hw < 384.0
    assert 43.2 < mid_hh < 216.0

    # Target shape recorded as Squircle
    s_a, s_b, _ = app._engine.node_morph_state(btn.node_id)
    assert s_a == ShapeKind.CIRCLE
    assert s_b == ShapeKind.SQUIRCLE

    # Settle morph & springs (60vw=768 -> hw=384, 33.75vw=432 -> hh=216)
    app.run(max_frames=180)
    _, _, end_hw, end_hh, _, end_t = app.node_state(btn)
    assert end_t >= 0.99
    assert math.isclose(end_hw, 384.0, abs_tol=0.5)
    assert math.isclose(end_hh, 216.0, abs_tol=0.5)

    # Verify headless GPU render to PNG works cleanly
    out_png = tmp_path / "specs_9_2_morph.png"
    app.render_to_png(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 0


def test_accesskit_semantic_tree_and_a11y() -> None:
    """Verifies aria_label, bounds, role, and focus updates in app.a11y_snapshot()."""
    app = mc.App(theme=mc.themes.LIGHT_OKLCH, width=1280, height=720, headless=True)

    btn = mc.Element(
        shape=mc.Shape.circle(),
        size=("12vmin", "12vmin"),
        pos=("50vw", "50vh"),
        anchor="center",
        fill=mc.Token.ACCENT_PRIMARY,
        aria_label="Play Video",
    )
    app.root.add(btn)
    app.tick()

    snap = app.a11y_snapshot()
    assert len(snap) == 1
    nid, role, label, is_focused, bounds = snap[0]
    assert nid == btn.node_id
    assert role == "button"
    assert label == "Play Video"
    assert is_focused is False
    # Bounds: [x, y, width, height]
    assert math.isclose(bounds[0], 640.0 - 43.2, abs_tol=1e-3)
    assert math.isclose(bounds[1], 360.0 - 43.2, abs_tol=1e-3)

    tree_json = app._engine.a11y_tree_json()
    assert '"Play Video"' in tree_json
    assert '"Button"' in tree_json
    assert math.isclose(bounds[2], 86.4, abs_tol=1e-3)
    assert math.isclose(bounds[3], 86.4, abs_tol=1e-3)

    # Focusing updates is_focused in snapshot
    assert app.inject_key("Tab") == btn.node_id
    snap_focused = app.a11y_snapshot()
    assert snap_focused[0][3] is True


def test_keyboard_navigation_and_modal_focus_trap() -> None:
    """Verifies Tab, Shift+Tab, 2D Arrow navigation, Enter activation, and modal focus trap containment."""
    app = mc.App(width=1280, height=720, headless=True)

    # 2x2 grid of background buttons
    b1 = mc.Element(pos=(100, 100), size=(80, 40), aria_label="B1", tab_index=0)
    b2 = mc.Element(pos=(250, 100), size=(80, 40), aria_label="B2", tab_index=1)
    b3 = mc.Element(pos=(100, 200), size=(80, 40), aria_label="B3", tab_index=2)
    b4 = mc.Element(pos=(250, 200), size=(80, 40), aria_label="B4", tab_index=3)

    activated: list[str] = []
    b4.on("activate", lambda ev: activated.append("b4_activate"))
    b2.on("click", lambda ev: activated.append("b2_click"))

    app.root.add_many([b1, b2, b3, b4])
    app.tick()

    # Logical Tab & Shift+Tab
    assert app.inject_key("Tab") == b1.node_id
    assert app.inject_key("Tab") == b2.node_id
    assert app.inject_key("Tab", shift=True) == b1.node_id

    # Spatial 2D Arrow navigation: b1 -> Right -> b2 -> Down -> b4 -> Left -> b3
    assert app.inject_key("ArrowRight") == b2.node_id
    assert app.inject_key("ArrowDown") == b4.node_id
    assert app.inject_key("Enter") == b4.node_id
    assert activated == ["b4_activate"]

    assert app.inject_key("ArrowLeft") == b3.node_id
    assert app.inject_key("ArrowUp") == b1.node_id
    assert app.inject_key("ArrowRight") == b2.node_id
    # Enter falls back to click handler when no separate activate handler is registered
    assert app.inject_key("Enter") == b2.node_id
    assert activated == ["b4_activate", "b2_click"]

    # Modal focus trap: non-focusable modal container with 2 focusable children
    modal = mc.Element(
        pos=(640, 360),
        size=(400, 300),
        interactive=False,
        focusable=False,
        role="dialog",
        modal_scope=True,
    )
    m1 = mc.Element(pos=(560, 360), size=(100, 40), aria_label="Confirm", tab_index=0)
    m2 = mc.Element(pos=(720, 360), size=(100, 40), aria_label="Cancel", tab_index=1)
    modal.add_many([m1, m2])
    app.root.add(modal)
    app.tick()

    assert app.set_focus_trap(modal)
    assert app.focused_node() == m1.node_id

    # Tab & Shift+Tab stay strictly trapped inside modal
    assert app.inject_key("Tab") == m2.node_id
    assert app.inject_key("Tab") == m1.node_id
    assert app.inject_key("Tab", shift=True) == m2.node_id
    assert app.inject_key("ArrowLeft") == m1.node_id
    assert app.inject_key("ArrowUp") is None
    assert app.focused_node() == m1.node_id

    # Popping focus trap restores focus back to b2
    assert app.set_focus_trap(None)
    assert app.focused_node() == b2.node_id


def test_python_10k_elements_120fps_stress() -> None:
    """Creates 10,000 animated morphing elements via batched CommandBuffer and asserts >= 120 FPS."""
    engine = mc._morphcore.Engine(1280, 720, headless=True)
    count = 10_000
    node_ids = engine.create_node_batch(count, 0)
    assert len(node_ids) == count

    cmd = mc.CommandBuffer()
    for i, nid in enumerate(node_ids):
        col = i % 100
        row = i // 100
        cx = 16.0 + col * 12.4
        cy = 16.0 + row * 6.8
        cmd.set_transform(nid, cx, cy, 5.0, 5.0, 0.0, i)
        cmd.set_shape(nid, ShapeKind.CIRCLE, 0.0, 0.0)
        cmd.start_morph(
            nid,
            ShapeKind.SQUIRCLE,
            4.0,
            (0.75, 0.12, -0.08, 1.0),
            280.0,
            24.0,
            1.0,
        )

    applied = engine.submit_commands(cmd.buf)
    assert applied == count * 3
    assert engine.node_count() == count

    # Warmup 1 frame
    engine.step_frame(1.0 / 120.0)

    frames = 120
    t0 = time.perf_counter()
    for _ in range(frames):
        active = engine.step_frame(1.0 / 120.0)
        assert active == count
    elapsed = time.perf_counter() - t0
    fps = frames / elapsed
    assert fps >= 120.0, f"expected >= 120 FPS for 10k morphing elements, got {fps:.1f} FPS"

    # Verify morph progressed cleanly
    _, _, _, _, shape_a, morph_t = engine.node_state(node_ids[0])
    assert shape_a == ShapeKind.CIRCLE
    assert morph_t > 0.9


def test_asyncio_run_async() -> None:
    """Runs `await app.run_async(max_frames=10)` cleanly inside `asyncio.run(...)`."""
    app = mc.App(theme=mc.themes.DARK_OKLCH, width=640, height=480, headless=True)
    el = mc.Element(
        shape=mc.Shape.star(points=5, inner=0.45),
        size=("20vmin", "20vmin"),
        pos=("50vw", "50vh"),
        fill=mc.Token.ACCENT_PRIMARY,
        aria_label="Async Star",
    )
    app.root.add(el)

    async def main() -> int:
        bg_ticks = 0

        async def background_observer() -> None:
            nonlocal bg_ticks
            for _ in range(3):
                await asyncio.sleep(0)
                bg_ticks += 1

        task = asyncio.create_task(background_observer())
        ran = await app.run_async(max_frames=10, dt=1.0 / 120.0)
        await task
        assert bg_ticks == 3
        return ran

    frames = asyncio.run(main())
    assert frames == 10
    assert app.node_count() == 1
