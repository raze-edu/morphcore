"""Part 4: Accessible Multi-Theme & Scoped Inspector (Content/Navigation, WCAG 2.2 AA/AAA, AccessKit)."""

from __future__ import annotations

from dataclasses import dataclass

import morphcore as mc
from morphcore import (
    Button,
    Element,
    Paragraph,
    Shape,
    State,
    Style,
    Theme,
    ThemeEditor,
    Toggle,
    Token,
)

from .design_system import (
    ControlFsmButton,
    SPACE_LG,
    TYPOGRAPHY_SCALE,
    make_dark_lab_theme,
    make_high_contrast_theme,
    make_light_editorial_theme,
)


@dataclass
class A11yThemeInspectorHandle:
    app: mc.App
    themes: dict[str, Theme]
    scoped_theme: Theme
    theme_editor: ThemeEditor
    theme_buttons: dict[str, ControlFsmButton]
    reduced_motion_toggle: Toggle
    open_modal_btn: ControlFsmButton
    modal_root: Element
    modal_close_btn: ControlFsmButton
    scoped_card: Element
    scoped_button: Button
    a11y_report: State[str]
    focus_status: State[str]
    modal_open: State[bool]
    audit_rects: list[tuple[float, float, float, float]]
    _pre_modal_focus: int | None = None

    def switch_global_theme(self, key: str) -> None:
        target = self.themes[key]
        dur = 0.0 if self.reduced_motion_toggle.value_state.value else 220.0
        self.app.set_theme(target, duration_ms=dur)
        self.theme_editor.theme = target
        for k, btn in self.theme_buttons.items():
            btn.set_selected(k == key)
        for _ in range(10):
            self.app.tick()
        self.refresh_inspector()

    def open_modal(self) -> None:
        self._pre_modal_focus = self.app.focused_node()
        self.modal_open.set(True)
        self.modal_root.set_visible(True)
        self.modal_close_btn.set_visible(True)
        self.app.set_focus_trap(self.modal_root)
        self.app.set_focus(self.modal_close_btn.root)
        self.app.tick()
        self.refresh_inspector()

    def close_modal(self) -> None:
        self.modal_open.set(False)
        self.app.set_focus_trap(None)
        self.modal_root.set_visible(False)
        self.modal_close_btn.set_visible(False)
        if self._pre_modal_focus is not None:
            self.app.set_focus(self._pre_modal_focus)
        self.app.tick()
        self.refresh_inspector()

    def refresh_inspector(self) -> list[tuple[int, str, str, bool, list[float]]]:
        snap = self.app.a11y_snapshot()
        focused_id = self.app.focused_node()
        lines = [
            f"AccessKit Nodes: {len(snap)}",
            f"Focused Node ID: {focused_id}",
            f"Modal Focus Trap: {'ACTIVE' if self.modal_open.value else 'OFF'}",
            "--- Top Semantic Nodes ---",
        ]
        shown = 0
        for nid, role, label, is_foc, _bounds in snap:
            if not label:
                continue
            mark = "*" if is_foc else " "
            lines.append(f"{mark}[{role}] {label[:26]}")
            shown += 1
            if shown >= 9:
                break
        self.a11y_report.set("\n".join(lines))
        self.focus_status.set(
            f"Global Theme: {self.app.theme.name} | Scoped Subtree: {self.scoped_theme.name}\n"
            f"Keyboard: Tab / Shift+Tab / Enter / Esc | Focused ID: {focused_id}"
        )
        return snap


def build_a11y_theme_inspector(*, headless: bool = True, live_audio: bool = False) -> A11yThemeInspectorHandle:
    """Build Part 4: Accessible shell with global theme crossfade, scoped subtree, and AccessKit inspector."""
    dark_t = make_dark_lab_theme()
    light_t = make_light_editorial_theme()
    hc_t = make_high_contrast_theme()
    themes = {"dark": dark_t, "light": light_t, "high_contrast": hc_t}

    app = mc.App(theme=dark_t, width=1280, height=720, headless=headless, live_audio=live_audio)

    h1_sz, h1_lh = TYPOGRAPHY_SCALE["h1"]
    h2_sz, h2_lh = TYPOGRAPHY_SCALE["h2"]
    cap_sz, cap_lh = TYPOGRAPHY_SCALE["caption"]

    title = Paragraph(
        "Part 4: Accessible Multi-Theme & Inspector",
        pos=(SPACE_LG + 380.0, 50.0),
        size=(760.0, 40.0),
        font_size=float(h1_sz),
        line_height=h1_lh / h1_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
    )
    subtitle = Paragraph(
        "Model: Content/Navigation + Modeless Inspector | WCAG 2.2 AA/AAA | AccessKit Tree",
        pos=(SPACE_LG + 390.0, 82.0),
        size=(780.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
    )
    app.root.add_many([title, subtitle])

    # Left Navigation Rail (x=32..248, width=216, cx=140)
    nav_bg = Element(
        shape=Shape.rect(radius=14.0),
        size=(216.0, 568.0),
        pos=(140.0, 404.0),
        fill=Token.SURFACE_SECONDARY,
        role="navigation",
        aria_label="Theme and Accessibility Navigation",
        interactive=False,
        z_index=-2,
    )
    nav_hdr = Paragraph(
        "Global Theme",
        pos=(140.0, 148.0),
        size=(184.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    app.root.add_many([nav_bg, nav_hdr])

    theme_buttons: dict[str, ControlFsmButton] = {}
    t_specs = [
        ("dark", "Dark Lab"),
        ("light", "Light Editorial"),
        ("high_contrast", "High Contrast AAA"),
    ]
    for idx, (k, label) in enumerate(t_specs):
        btn = ControlFsmButton(
            label,
            pos=(140.0, 206.0 + idx * 60.0),
            size=(184.0, 44.0),
            variant="secondary",
            selected=(k == "dark"),
            sound="click",
            tab_index=1 + idx,
        )
        theme_buttons[k] = btn
        app.root.add(btn)

    open_modal_btn = ControlFsmButton(
        "Open Focus Trap",
        pos=(140.0, 424.0),
        size=(184.0, 44.0),
        variant="secondary",
        sound="pop",
        tab_index=4,
    )
    rm_lbl = Paragraph(
        "Reduced Motion",
        pos=(140.0, 500.0),
        size=(184.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
        z_index=2,
    )
    rm_toggle = Toggle(
        False,
        label="Reduced Motion",
        pos=(108.0, 538.0),
        size=(64.0, 34.0),
        sound="toggle",
        tab_index=5,
    )
    app.root.add_many([open_modal_btn, rm_lbl, rm_toggle])

    # Center Column (x=272..808, width=536, cx=540)
    theme_editor = ThemeEditor(
        dark_t,
        target=app,
        pos=(540.0, 168.0),
        size=(536.0, 96.0),
    )
    app.root.add(theme_editor)

    # Scoped Theme Subtree (stays High-Contrast Editorial even when global theme switches!)
    scoped_theme = light_t.clone(name="scoped_card_editorial", new_id=205)
    scoped_theme.set_hex(Token.SURFACE_ELEVATED, "#EEF2F6")
    scoped_theme.set_hex(Token.ACCENT_PRIMARY, "#047857")
    scoped_theme.set_hex(Token.TEXT_ON_ACCENT, "#FFFFFF")
    scoped_theme.enforce_auto_contrast(app._engine)
    scoped_style = Style(
        font_family="Segoe UI",
        font_size=16.0,
        line_height=1.5,
        padding=16.0,
        corner_radius=12.0,
    )

    scoped_card = Element(
        shape=Shape.rect(radius=14.0),
        size=(536.0, 276.0),
        pos=(540.0, 378.0),
        fill=Token.SURFACE_ELEVATED,
        role="region",
        aria_label="Scoped Theme Isolation Card",
        theme=scoped_theme,
        style=scoped_style,
        interactive=False,
        z_index=-2,
    )
    scoped_title = Paragraph(
        "Per-Subtree Scoped Theme & Auto-Contrast",
        pos=(540.0, 278.0),
        size=(488.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        theme=scoped_theme,
        padding=0.0,
        z_index=2,
    )
    scoped_body = Paragraph(
        "This card owns an isolated Theme & Style tree. Switching global themes crossfades the rest of the app while preserving this card's verified contrast.",
        pos=(540.0, 356.0),
        size=(488.0, 88.0),
        font_size=16.0,
        line_height=1.5,
        color=Token.TEXT_SECONDARY,
        theme=scoped_theme,
        padding=0.0,
        z_index=2,
    )
    scoped_button = ControlFsmButton(
        "Verify Auto-Contrast",
        pos=(420.0, 464.0),
        size=(224.0, 44.0),
        variant="primary",
        theme=scoped_theme,
        sound="chime",
        tab_index=6,
    )
    app.root.add_many([scoped_card, scoped_title, scoped_body, scoped_button])

    focus_status = State("Keyboard focus ready", name="focus_status")
    focus_card = Paragraph(
        focus_status,
        pos=(540.0, 608.0),
        size=(536.0, 128.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_PRIMARY,
        fill=Token.SURFACE_SUNKEN,
        padding=16.0,
    )
    app.root.add(focus_card)

    # Right Live AccessKit Inspector (x=832..1248, width=416, cx=1040)
    a11y_report = State("Loading AccessKit snapshot...", name="a11y_report")
    a11y_card = Paragraph(
        a11y_report,
        pos=(1040.0, 404.0),
        size=(416.0, 568.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_PRIMARY,
        fill=Token.SURFACE_ELEVATED,
        padding=20.0,
    )
    app.root.add(a11y_card)

    # Modal Dialog with Focus Trap (hidden until opened)
    modal_root = Element(
        shape=Shape.squircle(radius="2vmin"),
        size=(440.0, 220.0),
        pos=(640.0, 360.0),
        fill=Token.SURFACE_ELEVATED,
        role="dialog",
        aria_label="Keyboard Focus Trap Dialog",
        visible=False,
        z_index=20,
    )
    modal_close_btn = ControlFsmButton(
        "Close Modal (Esc)",
        pos=(640.0, 404.0),
        size=(200.0, 44.0),
        variant="primary",
        tab_index=10,
    )
    modal_close_btn.set_visible(False)
    modal_root.add(modal_close_btn)
    app.root.add(modal_root)

    modal_open = State(False, name="modal_open")

    handle = A11yThemeInspectorHandle(
        app=app,
        themes=themes,
        scoped_theme=scoped_theme,
        theme_editor=theme_editor,
        theme_buttons=theme_buttons,
        reduced_motion_toggle=rm_toggle,
        open_modal_btn=open_modal_btn,
        modal_root=modal_root,
        modal_close_btn=modal_close_btn,
        scoped_card=scoped_card,
        scoped_button=scoped_button,
        a11y_report=a11y_report,
        focus_status=focus_status,
        modal_open=modal_open,
        audit_rects=[
            (32, 32, 780, 64),     # header
            (48, 136, 184, 424),   # nav rail
            (288, 128, 504, 80),   # theme editor
            (288, 256, 504, 244),  # scoped subtree card
            (288, 560, 504, 96),   # focus status
            (852, 140, 376, 480),  # accesskit inspector
        ],
    )

    for k, btn in theme_buttons.items():
        btn.on("click", lambda _ev, key=k: handle.switch_global_theme(key))
    scoped_button.on(
        "click",
        lambda _ev: (
            scoped_theme.enforce_auto_contrast(app._engine),
            focus_status.set(
                f"[OK] Scoped Auto-Contrast Verified (WCAG AAA) | Global: {app.theme.name}\n"
                f"Scoped Subtree: {scoped_theme.name} | Focused ID: {app.focused_node()}"
            ),
        ),
    )
    open_modal_btn.on("click", lambda _ev: handle.open_modal())
    modal_close_btn.on("click", lambda _ev: handle.close_modal())
    modal_close_btn.root.on("key", lambda ev: handle.close_modal() if ev.data == "Escape" else None)

    app.flush()
    app.set_focus(theme_buttons["dark"].root)
    handle.refresh_inspector()
    for _ in range(12):
        app.tick()
    return handle
