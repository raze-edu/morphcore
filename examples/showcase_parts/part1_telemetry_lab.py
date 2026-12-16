"""Part 1: Scientific Telemetry & Simulation Lab (Application/Task, Object -> Action)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import morphcore as mc
from morphcore import (
    Button,
    Column,
    Computed,
    DataSeries,
    EditableTable,
    Element,
    Graph,
    MathEquation,
    Paragraph,
    Shape,
    Slider,
    State,
    Store,
    Style,
    Toggle,
    Token,
)

from .design_system import (
    ControlFsmButton,
    SPACE_LG,
    SPACE_MD,
    SPACE_SM,
    TYPOGRAPHY_SCALE,
    make_dark_lab_theme,
)


@dataclass
class TelemetryLabHandle:
    app: mc.App
    store: Store
    graph: Graph
    equation: MathEquation
    table: EditableTable
    damping_slider: Slider
    freq_slider: Slider
    reduced_motion_toggle: Toggle
    auto_scale_toggle: Toggle
    run_button: ControlFsmButton
    mode_buttons: dict[str, ControlFsmButton]
    summary_text: Computed[str]
    audit_rects: list[tuple[float, float, float, float]]

    def set_chart_mode(self, kind: str) -> None:
        self.store.field("chart_kind").set(kind)
        self.graph.set_kind(kind)
        for k, btn in self.mode_buttons.items():
            btn.set_selected(k == kind)

    def run_sweep(self) -> None:
        zeta = float(self.store.damping)
        w0 = float(self.store.omega0)
        samples = _simulate_oscillator(zeta, w0)
        self.graph.set_series([DataSeries("Response x(t)", samples, Token.ACCENT_PRIMARY)])
        peak = max(abs(v) for v in samples)
        status = "[OK] Underdamped" if zeta < 0.7 else ("[WARN] Overdamped" if zeta > 1.0 else "[OK] Critical")
        idx = len(self.table.rows) + 1
        self.table.add_row(
            {
                "trial": f"T-{idx:02d}",
                "damping": round(zeta, 2),
                "omega0": round(w0, 1),
                "peak": round(peak, 3),
                "status": status,
            }
        )
        self.app.tick()


def _simulate_oscillator(zeta: float, w0: float, n: int = 8) -> list[float]:
    wd = w0 * math.sqrt(max(1.0 - zeta * zeta, 0.04))
    out: list[float] = []
    for i in range(n):
        t = i * 0.35
        val = math.exp(-zeta * w0 * t) * math.cos(wd * t)
        # Map [-1, 1] into positive telemetry magnitude [10, 100] for crisp bar/line/scatter visibility
        out.append(round(55.0 + 45.0 * val, 2))
    return out


def build_telemetry_lab(*, headless: bool = True, live_audio: bool = False) -> TelemetryLabHandle:
    """Build Part 1: Dense desktop telemetry lab enforcing /ui-ux-engineering rules."""
    theme = make_dark_lab_theme()
    app = mc.App(theme=theme, width=1280, height=720, headless=headless, live_audio=live_audio)

    store = Store(
        damping=0.25,
        omega0=4.0,
        chart_kind="bar",
        reduced_motion=False,
        auto_scale=True,
    )

    h1_sz, h1_lh = TYPOGRAPHY_SCALE["h1"]
    h2_sz, h2_lh = TYPOGRAPHY_SCALE["h2"]
    cap_sz, cap_lh = TYPOGRAPHY_SCALE["caption"]

    # Header (outer margin 32px, alignment axis x=32)
    title = Paragraph(
        "Part 1: Scientific Telemetry Lab",
        pos=(SPACE_LG + 310.0, 50.0),
        size=(620.0, 40.0),
        font_size=float(h1_sz),
        line_height=h1_lh / h1_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
    )
    subtitle = Paragraph(
        "Model: Application/Task | Grammar: Object -> Action | Dark OKLCH (WCAG AA)",
        pos=(SPACE_LG + 360.0, 82.0),
        size=(720.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
    )

    # Single primary action in scope (top-right, 44px height)
    run_btn = ControlFsmButton(
        "Run Sweep",
        pos=(1164.0, 60.0),
        size=(168.0, 44.0),
        variant="primary",
        sound="chime",
        tab_index=1,
    )
    app.root.add_many([title, subtitle, run_btn])

    # Left Column (x=32..752, width=720, cx=392)
    # Inline mode switcher (cardinality = 3 -> inline choices, lowest friction)
    mode_buttons: dict[str, ControlFsmButton] = {}
    modes = [("bar", "Bar"), ("line", "Line"), ("scatter", "Scatter")]
    for i, (key, label) in enumerate(modes):
        btn = ControlFsmButton(
            label,
            pos=(84.0 + i * 104.0, 128.0),
            size=(92.0, 36.0),
            variant="secondary",
            selected=(key == "bar"),
            sound="click",
            tab_index=2 + i,
        )
        mode_buttons[key] = btn
        app.root.add(btn)

    init_samples = _simulate_oscillator(0.25, 4.0)
    graph = Graph(
        kind="bar",
        title="Damped Oscillator Response x(t)",
        x_label="Sample Index",
        y_label="Amplitude",
        series=[DataSeries("Response x(t)", init_samples, Token.ACCENT_PRIMARY)],
        pos=(392.0, 296.0),
        size=(720.0, 280.0),
        shape=Shape.rect(radius=12.0),
    )
    app.root.add(graph)

    # Editable numeric table with validator & non-color status badges
    def _validate_damping(raw: str) -> float:
        val = float(raw)
        if not (0.01 <= val <= 2.0):
            raise ValueError("Damping must be in [0.01, 2.0]")
        return round(val, 2)

    table = EditableTable(
        columns=[
            Column("trial", "Trial", width=96.0, editable=False),
            Column("damping", "Zeta", width=116.0, editable=True, validator=_validate_damping),
            Column("omega0", "Freq (rad/s)", width=136.0, editable=False),
            Column("peak", "Peak Amp", width=124.0, editable=False),
            Column("status", "Regime (Non-Color)", width=216.0, editable=False),
        ],
        rows=[
            {"trial": "T-01", "damping": 0.15, "omega0": 4.0, "peak": 100.0, "status": "[WARN] High Ring"},
            {"trial": "T-02", "damping": 0.25, "omega0": 4.0, "peak": 100.0, "status": "[OK] Underdamped"},
            {"trial": "T-03", "damping": 0.70, "omega0": 4.0, "peak": 100.0, "status": "[OK] Critical"},
        ],
        pos=(392.0, 568.0),
        size=(720.0, 224.0),
        row_height=36.0,
        header_height=40.0,
        max_visible_rows=4,
        shape=Shape.rect(radius=12.0),
    )
    app.root.add(table)

    # Right Column (x=776..1248, width=472, cx=1012, inter-group gap=24px)
    equation = MathEquation(
        r"x(t) = A e^{-0.25 \cdot 4.0 t} \cos(\omega_d t)",
        pos=(1012.0, 176.0),
        size=(472.0, 112.0),
        font_size=22.0,
        color=Token.TEXT_PRIMARY,
        fill=Token.SURFACE_ELEVATED,
        shape=Shape.rect(radius=12.0),
    )
    app.root.add(equation)

    # Control panel card (read/write distinct surface)
    ctrl_card = Element(
        shape=Shape.rect(radius=12.0),
        size=(472.0, 272.0),
        pos=(1012.0, 392.0),
        fill=Token.SURFACE_SECONDARY,
        role="region",
        aria_label="Simulation Parameters",
        interactive=False,
    )
    app.root.add(ctrl_card)

    ctrl_hdr = Paragraph(
        "Simulation Parameters",
        pos=(1012.0, 282.0),
        size=(424.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )

    damping_label_state = Computed(
        lambda: f"Damping Ratio (zeta): {store.damping:.2f}",
        store.field("damping"),
    )
    damping_lbl = Paragraph(
        damping_label_state,
        pos=(1012.0, 318.0),
        size=(424.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
        z_index=2,
    )
    damping_slider = Slider(
        store.field("damping"),
        min_val=0.05,
        max_val=1.20,
        pos=(1012.0, 348.0),
        size=(424.0, 28.0),
        tab_index=5,
    )

    freq_label_state = Computed(
        lambda: f"Natural Frequency (w0): {store.omega0:.1f} rad/s",
        store.field("omega0"),
    )
    freq_lbl = Paragraph(
        freq_label_state,
        pos=(1012.0, 386.0),
        size=(424.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
        z_index=2,
    )
    freq_slider = Slider(
        store.field("omega0"),
        min_val=1.0,
        max_val=10.0,
        pos=(1012.0, 416.0),
        size=(424.0, 28.0),
        tab_index=6,
    )

    # Instant-apply Toggles ONLY (reduced motion & auto-scale)
    rm_lbl = Paragraph(
        "Reduced Motion (Instant)",
        pos=(920.0, 464.0),
        size=(240.0, 26.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    rm_toggle = Toggle(
        store.field("reduced_motion"),
        label="Reduced Motion",
        pos=(1184.0, 464.0),
        size=(64.0, 34.0),
        sound="toggle",
        tab_index=7,
    )

    as_lbl = Paragraph(
        "Live Auto-Scale (Instant)",
        pos=(920.0, 504.0),
        size=(240.0, 26.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    as_toggle = Toggle(
        store.field("auto_scale"),
        label="Live Auto-Scale",
        pos=(1184.0, 504.0),
        size=(64.0, 34.0),
        sound="toggle",
        tab_index=8,
    )
    app.root.add_many([ctrl_hdr, damping_lbl, damping_slider, freq_lbl, freq_slider, rm_lbl, rm_toggle, as_lbl, as_toggle])

    # Read-only Telemetry Summary card (distinct sunken surface)
    summary_text = Computed(
        lambda: (
            f"Regime: {'[OK] Underdamped' if store.damping < 0.7 else '[WARN] Heavily Damped'}\n"
            f"Mode: {store.chart_kind.upper()}  |  Motion: {'OFF' if store.reduced_motion else '120Hz Spring'}\n"
            f"Settling Est.: {4.0 / max(store.damping * store.omega0, 0.1):.2f} s"
        ),
        store.field("damping"),
        store.field("omega0"),
        store.field("chart_kind"),
        store.field("reduced_motion"),
    )
    summary_card = Paragraph(
        summary_text,
        pos=(1012.0, 616.0),
        size=(472.0, 128.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_PRIMARY,
        fill=Token.SURFACE_SUNKEN,
        padding=16.0,
    )
    app.root.add(summary_card)

    def _sync_equation(_v: Any = None) -> None:
        z = store.damping
        w = store.omega0
        equation.set_latex(rf"x(t) = A e^{{-{z:.2f} \cdot {w:.1f} t}} \cos(\omega_d t)")
        if store.auto_scale:
            graph.set_series([DataSeries("Response x(t)", _simulate_oscillator(z, w), Token.ACCENT_PRIMARY)])

    store.field("damping").subscribe(_sync_equation, immediate=False)
    store.field("omega0").subscribe(_sync_equation, immediate=False)
    store.field("reduced_motion").subscribe(
        lambda rm: setattr(app.theme.style, "spring_duration_ms", 0.0 if rm else 180.0),
        immediate=False,
    )

    handle = TelemetryLabHandle(
        app=app,
        store=store,
        graph=graph,
        equation=equation,
        table=table,
        damping_slider=damping_slider,
        freq_slider=freq_slider,
        reduced_motion_toggle=rm_toggle,
        auto_scale_toggle=as_toggle,
        run_button=run_btn,
        mode_buttons=mode_buttons,
        summary_text=summary_text,
        # Active content/ink rects for density audit (excluding whitespace margins)
        audit_rects=[
            (32, 32, 620, 64),     # header text
            (1080, 38, 168, 44),   # primary button
            (38, 110, 300, 36),    # mode switcher
            (56, 176, 672, 224),   # graph plot area
            (56, 476, 672, 180),   # table data area
            (796, 136, 432, 80),   # equation
            (796, 276, 432, 232),  # controls
            (796, 568, 432, 96),   # summary
        ],
    )

    for k, btn in mode_buttons.items():
        btn.on("click", lambda _ev, mode=k: handle.set_chart_mode(mode))
    run_btn.on("click", lambda _ev: handle.run_sweep())

    app.flush()
    damping_slider.set_value(0.25)
    freq_slider.set_value(4.0)
    for _ in range(15):
        app.tick()
    return handle
