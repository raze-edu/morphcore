"""MorphCore Multi-Part UI/UX Engineering Showcase (Live Window & Headless Export).

Builds and runs 4 distinct MorphCore workspaces, each designed to meet different
product requirements while enforcing the rules of `/ui-ux-engineering`:

  Part 1 - Scientific Telemetry & Simulation Lab (Application/Task, Object -> Action)
  Part 2 - Validated Onboarding & Secure Auth Flow (Form Ergonomics, 7-State FSM, 4-Tier Latency)
  Part 3 - Rich Media & Audio Morphing Studio (Hybrid, Action -> Object, Frameless Shaped Window)
  Part 4 - Accessible Multi-Theme & Scoped Inspector (Content/Nav + Modeless Inspector, AccessKit)

Usage:
  # Open live interactive desktop window (default):
  .venv\\Scripts\\python.exe examples/ui_ux_showcase.py

  # Export headless 1280x720 PNG screenshots for all 4 parts:
  .venv\\Scripts\\python.exe examples/ui_ux_showcase.py --headless --out-dir artifacts/showcase
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

# Ensure repo root and `python/` package directory are importable when invoked directly
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = _REPO_ROOT / "python"
for _p in (_PYTHON_DIR, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from examples.showcase_parts import (  # noqa: E402
    AUDIT_PALETTES,
    TYPOGRAPHY_SCALE,
    build_a11y_theme_inspector,
    build_auth_onboarding,
    build_media_morph_studio,
    build_telemetry_lab,
)

_PART_META: dict[int, tuple[str, Any]] = {
    1: ("Part 1: Telemetry Lab", build_telemetry_lab),
    2: ("Part 2: Auth & Provisioning", build_auth_onboarding),
    3: ("Part 3: Media Morph Studio", build_media_morph_studio),
    4: ("Part 4: A11y Theme Inspector", build_a11y_theme_inspector),
}


def run_part1(out_dir: Path) -> dict[str, Any]:
    lab = build_telemetry_lab(headless=True)
    lab.damping_slider.set_value(0.35)
    lab.set_chart_mode("line")
    lab.run_sweep()
    for _ in range(15):
        lab.app.tick()

    png_path = out_dir / "part1_telemetry_lab.png"
    lab.app.render_to_png(str(png_path))
    return {
        "part": 1,
        "name": "Scientific Telemetry & Simulation Lab",
        "model": "Application/Task (Object -> Action)",
        "png": str(png_path),
        "node_count": lab.app.node_count(),
        "table_rows": len(lab.table.rows),
        "chart_kind": lab.graph.kind,
        "equation": lab.equation.latex,
        "audit_rects": lab.audit_rects,
    }


def run_part2(out_dir: Path) -> dict[str, Any]:
    auth = build_auth_onboarding(headless=True)
    auth.submit_btn.pointer_down()
    cancelled = not auth.submit_btn.pointer_up(inside=False)
    auth.attempt_sign_in(valid_credentials=False)
    auth.attempt_sign_in(valid_credentials=True)
    snap = auth.update_latency(2100.0)
    for _ in range(15):
        auth.app.tick()

    png_path = out_dir / "part2_auth_onboarding.png"
    auth.app.render_to_png(str(png_path))
    return {
        "part": 2,
        "name": "Validated Onboarding & Secure Auth Flow",
        "model": "Application/Task (Form Ergonomics + 7-State FSM)",
        "png": str(png_path),
        "node_count": auth.app.node_count(),
        "pointer_up_cancelled": cancelled,
        "latency_tier": snap.tier.value,
        "email_preserved": auth.email_field.text,
        "audit_rects": auth.audit_rects,
    }


def run_part3(out_dir: Path) -> dict[str, Any]:
    studio = build_media_morph_studio(headless=True)
    studio.set_time_scale(0.65)
    studio.audio_player.play()
    studio.apply_morph_preset("csg")
    rms = studio.refresh_telemetry()
    for _ in range(15):
        studio.app.tick()

    png_path = out_dir / "part3_media_morph_studio.png"
    studio.app.render_to_png(str(png_path))
    return {
        "part": 3,
        "name": "Rich Media & Audio Morphing Studio",
        "model": "Hybrid (Action -> Object, Frameless Shaped Window)",
        "png": str(png_path),
        "node_count": studio.app.node_count(),
        "window_roles": len(studio.app.window_control_elements()),
        "active_preset": studio.active_preset.value,
        "time_scale": studio.app.time_scale,
        "audio_rms": round(rms, 5),
        "audit_rects": studio.audit_rects,
    }


def run_part4(out_dir: Path) -> dict[str, Any]:
    insp = build_a11y_theme_inspector(headless=True)
    insp.switch_global_theme("high_contrast")
    insp.app.inject_key("Tab")
    snap = insp.refresh_inspector()
    for _ in range(15):
        insp.app.tick()

    png_path = out_dir / "part4_a11y_theme_inspector.png"
    insp.app.render_to_png(str(png_path))
    return {
        "part": 4,
        "name": "Accessible Multi-Theme & Scoped Inspector",
        "model": "Content/Navigation + Modeless Inspector (WCAG 2.2 AA/AAA)",
        "png": str(png_path),
        "node_count": insp.app.node_count(),
        "global_theme": insp.app.theme.name,
        "scoped_theme": insp.scoped_theme.name,
        "a11y_nodes": len(snap),
        "focused_node": insp.app.focused_node(),
        "audit_rects": insp.audit_rects,
    }


def run_live_window(initial_part: int = 1, smoke_frames: int | None = None) -> int:
    """Open an interactive desktop window hosting all 4 live MorphCore GPU showcase parts."""
    import tkinter as tk
    from PIL import Image as PilImage, ImageTk
    from morphcore import Slider
    from examples.showcase_parts.design_system import ControlFsmButton

    root = tk.Tk()
    root.title("MorphCore — 4-Part UI/UX Engineering Showcase")
    root.geometry("1280x768")
    root.configure(bg="#0C1017")
    root.resizable(False, False)

    # Top switcher bar (keys 1-4 or click to switch parts live)
    bar = tk.Frame(root, bg="#18202C", height=48)
    bar.pack(side=tk.TOP, fill=tk.X)

    handles: dict[int, Any] = {}
    active_part = [initial_part]
    nav_buttons: dict[int, tk.Button] = {}

    # Live pointer interaction state (slider drag, WCAG 2.5.2 button arming, hover)
    dragging_slider: list[Slider | None] = [None]
    armed_button: list[ControlFsmButton | None] = [None]
    hovered_button: list[ControlFsmButton | None] = [None]

    status_var = tk.StringVar(
        value="Click/Drag Sliders | Click Buttons/Dropdowns/Tables | Drag off button = WCAG 2.5.2 Cancel | Live Audio ON"
    )

    def _get_handle(part_num: int) -> Any:
        if part_num not in handles:
            _, builder = _PART_META[part_num]
            # Enable real cpal speaker output in live interactive mode!
            handles[part_num] = builder(headless=True, live_audio=(smoke_frames is None))
        return handles[part_num]

    def _find_slider_at(app: Any, x: float, y: float) -> Slider | None:
        for w in app._widgets:
            if isinstance(w, Slider) and w.visible:
                cx, cy, hw, hh = w._root_box(app)
                # Generous vertical hit-slop (+/- 10px) for effortless slider grabbing
                if (cx - hw - 12.0) <= x <= (cx + hw + 12.0) and (cy - hh - 10.0) <= y <= (cy + hh + 10.0):
                    return w
        return None

    def _find_fsm_button_at(app: Any, x: float, y: float) -> ControlFsmButton | None:
        for w in reversed(app._widgets):
            if isinstance(w, ControlFsmButton) and w.visible and w.contains_point(app, x, y):
                return w
        return None

    def _select_part(part_num: int) -> None:
        dragging_slider[0] = None
        armed_button[0] = None
        hovered_button[0] = None
        active_part[0] = part_num
        _get_handle(part_num)
        for p, btn in nav_buttons.items():
            if p == part_num:
                btn.configure(bg="#38BDF8", fg="#082F49", font=("Segoe UI", 10, "bold"))
            else:
                btn.configure(bg="#202A3A", fg="#F1F5F9", font=("Segoe UI", 10))
        _render_now()

    for p, (label, _builder) in _PART_META.items():
        b = tk.Button(
            bar,
            text=f"[{p}] {label}",
            command=lambda num=p: _select_part(num),
            relief=tk.FLAT,
            padx=14,
            pady=8,
            cursor="hand2",
        )
        b.pack(side=tk.LEFT, padx=6, pady=6)
        nav_buttons[p] = b

    tk.Label(
        bar,
        textvariable=status_var,
        bg="#18202C",
        fg="#CBD5E1",
        font=("Segoe UI", 9),
    ).pack(side=tk.RIGHT, padx=12)

    canvas = tk.Canvas(root, width=1280, height=720, bg="#11161F", highlightthickness=0)
    canvas.pack(side=tk.TOP)
    canvas_img_id = canvas.create_image(0, 0, anchor=tk.NW)
    photo_ref: list[Any] = [None]

    def _render_now() -> None:
        h = _get_handle(active_part[0])
        h.app.tick(1.0 / 60.0)
        if hasattr(h, "refresh_inspector"):
            h.refresh_inspector()
        # Zero disk I/O: direct GPU RGBA readback -> PhotoImage
        rgba = h.app.render_to_rgba()
        im = PilImage.frombytes("RGBA", (h.app.width, h.app.height), rgba)
        photo = ImageTk.PhotoImage(im)
        photo_ref[0] = photo
        canvas.itemconfigure(canvas_img_id, image=photo)

    def _on_press(ev: tk.Event[Any]) -> None:
        h = _get_handle(active_part[0])
        x, y = float(ev.x), float(ev.y)

        # 1. Slider grab & immediate scrub
        sl = _find_slider_at(h.app, x, y)
        if sl is not None:
            dragging_slider[0] = sl
            h.app.set_focus(sl.root)
            sl.scrub_to_x(x)
            h.app.tick(1.0 / 60.0)
            _render_now()
            return

        # 2. ControlFsmButton WCAG 2.5.2 pointer-down arming
        btn = _find_fsm_button_at(h.app, x, y)
        if btn is not None:
            armed_button[0] = btn
            btn.pointer_down()
            h.app.tick(1.0 / 60.0)
            _render_now()
            return

        # 3. Any other MorphCore interactive widget (TextField, Dropdown, Toggle, Table, AudioPlayer)
        h.app.inject_click(x, y)
        if hasattr(h, "refresh_telemetry"):
            h.refresh_telemetry()
        for _ in range(3):
            h.app.tick(1.0 / 60.0)
        _render_now()

    def _on_drag(ev: tk.Event[Any]) -> None:
        sl = dragging_slider[0]
        if sl is None:
            return
        h = _get_handle(active_part[0])
        sl.scrub_to_x(float(ev.x))
        h.app.tick(1.0 / 60.0)
        _render_now()

    def _on_release(ev: tk.Event[Any]) -> None:
        h = _get_handle(active_part[0])
        x, y = float(ev.x), float(ev.y)
        if dragging_slider[0] is not None:
            dragging_slider[0].scrub_to_x(x)
            dragging_slider[0] = None
            h.app.tick(1.0 / 60.0)
            _render_now()
            return

        btn = armed_button[0]
        if btn is not None:
            armed_button[0] = None
            inside = btn.contains_point(h.app, x, y)
            btn.pointer_up(inside=inside)
            if inside:
                h.app.set_focus(btn.root)
            for _ in range(3):
                h.app.tick(1.0 / 60.0)
            _render_now()

    def _on_motion(ev: tk.Event[Any]) -> None:
        if dragging_slider[0] is not None or armed_button[0] is not None:
            return
        h = _get_handle(active_part[0])
        btn = _find_fsm_button_at(h.app, float(ev.x), float(ev.y))
        prev = hovered_button[0]
        if btn is not prev:
            if prev is not None:
                prev.pointer_leave()
            if btn is not None:
                btn.pointer_enter()
            hovered_button[0] = btn

    def _on_key(ev: tk.Event[Any]) -> None:
        if ev.keysym in ("1", "2", "3", "4") and (ev.state & 0x4):
            _select_part(int(ev.keysym))
            return
        h = _get_handle(active_part[0])
        key_map = {
            "Tab": "Tab",
            "ISO_Left_Tab": "Tab",
            "Return": "Enter",
            "Escape": "Escape",
            "BackSpace": "Backspace",
            "Delete": "Delete",
            "Left": "ArrowLeft",
            "Right": "ArrowRight",
            "Up": "ArrowUp",
            "Down": "ArrowDown",
            "Home": "Home",
            "End": "End",
        }
        shift = bool(ev.state & 0x1)
        if ev.keysym in key_map:
            h.app.inject_key(key_map[ev.keysym], shift=shift)
        elif ev.char and len(ev.char) == 1 and ord(ev.char) >= 32:
            if ev.char in ("1", "2", "3", "4") and active_part[0] != 2:
                _select_part(int(ev.char))
                return
            h.app.inject_char(ev.char)
        for _ in range(3):
            h.app.tick(1.0 / 60.0)
        _render_now()

    canvas.bind("<ButtonPress-1>", _on_press)
    canvas.bind("<B1-Motion>", _on_drag)
    canvas.bind("<ButtonRelease-1>", _on_release)
    canvas.bind("<Motion>", _on_motion)
    root.bind("<Key>", _on_key)

    frames_rendered = [0]

    def _pump() -> None:
        _render_now()
        frames_rendered[0] += 1
        if smoke_frames is not None and frames_rendered[0] >= smoke_frames:
            root.destroy()
            return
        root.after(24, _pump)

    _select_part(initial_part)
    root.after(24, _pump)
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MorphCore Multi-Part UI/UX Engineering Showcase")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless scripted walkthrough and export 1280x720 PNG screenshots",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/showcase"),
        help="Directory to save rendered 1280x720 PNG screenshots (headless mode)",
    )
    parser.add_argument(
        "--part",
        type=int,
        choices=[1, 2, 3, 4],
        default=None,
        help="Start on or run only a specific part (1-4)",
    )
    parser.add_argument(
        "--smoke-frames",
        type=int,
        default=None,
        help="Render N frames in the live window and exit (for automated verification)",
    )
    parser.add_argument(
        "--dump-audit-json",
        type=Path,
        default=None,
        help="Optional path to dump palette/type/density audit manifest JSON (headless mode)",
    )
    args = parser.parse_args()

    if not args.headless and args.dump_audit_json is None:
        return run_live_window(initial_part=args.part or 1, smoke_frames=args.smoke_frames)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runners = {1: run_part1, 2: run_part2, 3: run_part3, 4: run_part4}
    selected = [args.part] if args.part is not None else [1, 2, 3, 4]
    results = [runners[p](args.out_dir) for p in selected]

    print("=== MorphCore UI/UX Engineering Showcase Report ===")
    for r in results:
        print(f"Part {r['part']}: {r['name']}")
        print(f"  Model : {r['model']}")
        print(f"  Nodes : {r['node_count']}  |  PNG: {r['png']}")

    if args.dump_audit_json is not None:
        manifest = {
            "palettes": AUDIT_PALETTES,
            "typography": TYPOGRAPHY_SCALE,
            "parts": results,
        }
        args.dump_audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.dump_audit_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Audit manifest written to {args.dump_audit_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
