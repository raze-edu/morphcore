"""End-to-end automated tests for the 4-part MorphCore /ui-ux-engineering showcase."""

from __future__ import annotations

from pathlib import Path

from PIL import Image as PilImage

from examples.showcase_parts import (
    TYPOGRAPHY_SCALE,
    build_a11y_theme_inspector,
    build_auth_onboarding,
    build_media_morph_studio,
    build_telemetry_lab,
)
from examples.showcase_parts.design_system import ControlState, LatencyTier
from examples.showcase_parts.part2_auth_onboarding import GENERIC_AUTH_ERROR


def test_typography_parity_and_grid_invariants() -> None:
    """Every typography token satisfies even/even parity and 4pt soft-grid alignment."""
    for role, (font_sz, line_h) in TYPOGRAPHY_SCALE.items():
        assert font_sz % 2 == line_h % 2, f"{role}: parity mismatch {font_sz}/{line_h}"
        assert line_h % 4 == 0, f"{role}: line height {line_h} not 4pt-aligned"
        ratio = line_h / font_sz
        if role in ("h1", "h2"):
            assert 1.1 <= ratio <= 1.35
        else:
            assert 1.4 <= ratio <= 1.65


def test_part1_telemetry_lab_workflow_and_render(tmp_path: Path) -> None:
    lab = build_telemetry_lab(headless=True)
    initial_rows = len(lab.table.rows)
    assert initial_rows == 3

    # Slider updates reactive equation and summary
    lab.damping_slider.set_value(0.45)
    assert "0.45" in lab.equation.latex
    assert "Underdamped" in lab.summary_text.value

    # Chart mode switches inline (bar -> line -> scatter)
    lab.set_chart_mode("scatter")
    assert lab.graph.kind == "scatter"

    # Reduced motion toggle instantly sets spring_duration_ms to 0
    lab.reduced_motion_toggle.toggle()
    assert lab.app.theme.style.spring_duration_ms == 0.0

    # Primary action runs sweep and appends a row with non-color status prefix
    lab.run_sweep()
    assert len(lab.table.rows) == initial_rows + 1
    assert lab.table.rows[-1]["status"].startswith("[OK]")

    out_png = tmp_path / "part1.png"
    lab.app.render_to_png(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 1024
    with PilImage.open(out_png) as im:
        assert im.size == (1280, 720)


def test_part2_auth_fsm_validation_latency_and_undo(tmp_path: Path) -> None:
    auth = build_auth_onboarding(headless=True)

    # 1. WCAG 2.5.2 pointer-up cancellation: press inside, release outside -> does NOT fire
    clicks: list[str] = []
    auth.submit_btn.on("click", lambda ev: clicks.append(str(ev.data)))
    auth.submit_btn.pointer_down()
    assert auth.submit_btn.fsm_state.value == ControlState.ACTIVE
    fired = auth.submit_btn.pointer_up(inside=False)
    assert fired is False
    assert clicks == []
    assert auth.cancelled_drag_count.value == 1

    # 2. Inline-on-blur validation preserves input and clears immediately on fix
    auth.email_field.set_text("not-an-email")
    assert auth.validate_email_on_blur() is False
    assert auth.email_error.value.startswith("[!]")
    assert auth.email_field.text == "not-an-email"  # input preserved

    auth.email_field.set_text("engineer@morphcore.dev")
    auth.email_field.emit("change", auth.email_field.text)
    assert auth.email_error.value == ""  # immediate clearance on fix

    # 3. Password paste support + generic auth error (no account enumeration)
    auth.password_field.set_text("")
    auth.password_field.insert("super-secure-pasted-passphrase")
    assert auth.validate_password_on_blur() is True
    assert auth.attempt_sign_in(valid_credentials=False) is False
    assert auth.auth_banner.value == GENERIC_AUTH_ERROR
    assert auth.email_field.text == "engineer@morphcore.dev"

    # 4. 4-tier latency feedback thresholds
    assert auth.update_latency(80.0).tier == LatencyTier.IMMEDIATE
    assert auth.update_latency(180.0).show_spinner is False  # <250ms hysteresis
    assert auth.update_latency(600.0).tier == LatencyTier.SUBTLE_BUSY
    assert auth.update_latency(2400.0).tier == LatencyTier.DETERMINATE_PROGRESS
    assert auth.update_latency(12500.0).tier == LatencyTier.ASYNC_CANCELABLE

    # 5. Reversible Undo over destructive Clear Draft
    auth.clear_draft_with_undo()
    assert auth.email_field.text == ""
    assert auth.undo_clear() is True
    assert auth.email_field.text == "engineer@morphcore.dev"

    out_png = tmp_path / "part2.png"
    auth.app.render_to_png(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 1024


def test_part3_media_morph_studio_frameless_and_audio(tmp_path: Path) -> None:
    studio = build_media_morph_studio(headless=True)
    assert studio.app.frameless is True
    assert len(studio.app.window_control_elements()) == 3

    # Action -> Object morph presets with synced pitch-preserving audio + time_scale
    studio.set_time_scale(0.5)
    assert studio.app.time_scale == 0.5
    studio.audio_player.play()
    studio.apply_morph_preset("svg")
    assert studio.active_preset.value == "svg"
    rms = studio.refresh_telemetry()
    assert rms > 0.0

    # Reset stage restores 1.0x time scale and squircle preset
    studio.reset_stage()
    assert studio.app.time_scale == 1.0
    assert studio.active_preset.value == "squircle"

    out_png = tmp_path / "part3.png"
    studio.app.render_to_png(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 1024


def test_part4_a11y_theme_crossfade_scoped_and_modal_trap(tmp_path: Path) -> None:
    insp = build_a11y_theme_inspector(headless=True)
    assert insp.app.theme.name == "dark_lab"
    assert insp.scoped_theme.name == "scoped_card_editorial"

    # Global theme switches while scoped subtree keeps its own Theme
    insp.switch_global_theme("high_contrast")
    assert insp.app.theme.name == "high_contrast"
    assert insp.scoped_card.effective_theme() is insp.scoped_theme

    # Keyboard Tab moves focus and AccessKit snapshot reports semantic roles
    before_focus = insp.app.focused_node()
    insp.app.inject_key("Tab")
    after_focus = insp.app.focused_node()
    assert after_focus is not None and after_focus != before_focus

    snap = insp.refresh_inspector()
    roles = {role for _nid, role, _lbl, _foc, _b in snap}
    assert {"button", "navigation", "switch", "region"}.issubset(roles)

    # Modal focus trap activates and restores focus on close
    insp.open_modal()
    assert insp.modal_open.value is True
    assert insp.app.focused_node() == insp.modal_close_btn.node_id
    insp.close_modal()
    assert insp.modal_open.value is False
    assert insp.app.focused_node() == after_focus

    out_png = tmp_path / "part4.png"
    insp.app.render_to_png(str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 1024


def test_live_interactions_slider_click_blur_selection_and_rgba() -> None:
    """Regression test for real pointer clicks, slider scrubbing, blur events, selection, and RGBA readback."""
    # 1. Slider click at different X positions updates value (not stuck at min_val!)
    lab = build_telemetry_lab(headless=True)
    cx, cy, hw, _ = lab.damping_slider._root_box(lab.app)
    lab.app.inject_click(cx + hw * 0.6, cy)
    val_right = lab.store.damping
    lab.app.inject_click(cx - hw * 0.6, cy)
    val_left = lab.store.damping
    assert val_right > val_left + 0.3, f"Slider click failed: left={val_left}, right={val_right}"

    # Slider keyboard arrow adjustment when focused
    lab.app.set_focus(lab.damping_slider.root)
    before = lab.store.damping
    lab.app.inject_key("ArrowRight")
    assert lab.store.damping > before

    # Mode selection highlight moves cleanly
    lab.set_chart_mode("scatter")
    assert lab.mode_buttons["scatter"].selected_state.value is True
    assert lab.mode_buttons["bar"].selected_state.value is False

    # Direct in-memory RGBA readback returns exact 1280*720*4 bytes
    rgba = lab.app.render_to_rgba()
    assert len(rgba) == 1280 * 720 * 4

    # 2. Focus blur fires cleanly so ONLY ONE focus ring is active at a time
    insp = build_a11y_theme_inspector(headless=True)
    assert insp.theme_buttons["dark"]._focus_ring.visible is True
    insp.app.inject_key("Tab")
    assert insp.theme_buttons["dark"]._focus_ring.visible is False
    assert insp.theme_buttons["light"]._focus_ring.visible is True

    # Switching theme moves selection highlight cleanly
    insp.switch_global_theme("light")
    assert insp.theme_buttons["light"].selected_state.value is True
    assert insp.theme_buttons["dark"].selected_state.value is False

    # 3. Part 2 TextField blur fires inline validation when clicking another field
    auth = build_auth_onboarding(headless=True)
    auth.app.set_focus(auth.email_field.root)
    auth.email_field.set_text("bad-email")
    pw_cx, pw_cy, _, _ = auth.password_field._root_box(auth.app)
    auth.app.inject_click(pw_cx, pw_cy)
    assert auth.email_field.focused is False
    assert auth.password_field.focused is True
    assert auth.email_error.value.startswith("[!]")

    # 4. Part 3 preset selection & live_audio init work cleanly
    studio = build_media_morph_studio(headless=True, live_audio=True)
    studio.apply_morph_preset("csg")
    assert studio.preset_buttons["csg"].selected_state.value is True
    assert studio.preset_buttons["circle"].selected_state.value is False
    assert "LIVE (cpal)" in studio.telemetry_text.value

