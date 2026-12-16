"""Part 2: Validated Onboarding & Secure Auth Flow (Form Ergonomics, 7-State FSM & Latency Tiers)."""

from __future__ import annotations

from dataclasses import dataclass
import re

import morphcore as mc
from morphcore import Dropdown, Element, Paragraph, Shape, State, TextField, Token

from .design_system import (
    ControlFsmButton,
    ControlState,
    LatencyController,
    LatencySnapshot,
    SPACE_LG,
    TYPOGRAPHY_SCALE,
    make_light_editorial_theme,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
GENERIC_AUTH_ERROR = "[!] Email or password was not recognized. Please verify your credentials."


@dataclass
class AuthOnboardingHandle:
    app: mc.App
    email_field: TextField
    password_field: TextField
    region_dropdown: Dropdown
    email_error: State[str]
    password_error: State[str]
    auth_banner: State[str]
    submit_btn: ControlFsmButton
    clear_btn: ControlFsmButton
    cancel_btn: ControlFsmButton
    undo_btn: ControlFsmButton
    latency: LatencyController
    fsm_status: State[str]
    latency_status: State[str]
    undo_status: State[str]
    progress_fill: Element
    cancelled_drag_count: State[int]
    audit_rects: list[tuple[float, float, float, float]]
    _draft_backup: dict[str, str] | None = None

    def validate_email_on_blur(self) -> bool:
        val = self.email_field.text.strip()
        if not val or not _EMAIL_RE.match(val):
            self.email_error.set("[!] Enter a valid work email (e.g. name@company.com)")
            return False
        self.email_error.set("")
        return True

    def validate_password_on_blur(self) -> bool:
        val = self.password_field.text
        if len(val) < 12:
            self.password_error.set("[!] Password must be at least 12 characters (paste supported)")
            return False
        self.password_error.set("")
        return True

    def attempt_sign_in(self, *, valid_credentials: bool = True) -> bool:
        ok_email = self.validate_email_on_blur()
        ok_pw = self.validate_password_on_blur()
        if not (ok_email and ok_pw):
            # Preserve all user inputs; show inline error without wiping fields
            self.submit_btn.set_error(True)
            self.fsm_status.set("FSM: ERROR (Inputs preserved; fix inline fields)")
            self.app.play_audio("error")
            return False
        if not valid_credentials:
            # Generic auth error: never enumerate whether email exists
            self.auth_banner.set(GENERIC_AUTH_ERROR)
            self.submit_btn.set_error(True)
            self.fsm_status.set("FSM: ERROR (Generic auth message; no enumeration)")
            self.app.play_audio("error")
            return False
        self.auth_banner.set("")
        self.submit_btn.set_busy(True, "Provisioning...")
        self.fsm_status.set("FSM: BUSY (Provisioning workspace)")
        self.update_latency(1800.0)
        return True

    def update_latency(self, elapsed_ms: float) -> LatencySnapshot:
        snap = self.latency.evaluate(elapsed_ms)
        self.latency_status.set(f"Tier: {snap.tier.value.upper()}\n{snap.status_text}")
        frac = snap.progress_fraction if snap.progress_fraction is not None else (0.15 if snap.show_spinner else 0.04)
        bar_w = max(448.0 * frac, 16.0)
        self.progress_fill.animate(
            pos=(736.0 + bar_w * 0.5, 424.0),
            size=(bar_w, 16.0),
            duration_ms=140.0,
        )
        self.cancel_btn.set_disabled(not snap.cancelable)
        self.app.tick()
        return snap

    def clear_draft_with_undo(self) -> None:
        self._draft_backup = {
            "email": self.email_field.text,
            "region": str(self.region_dropdown.selected_state.value or "us-west-2"),
        }
        self.email_field.set_text("")
        self.password_field.set_text("")
        self.email_error.set("")
        self.password_error.set("")
        self.auth_banner.set("")
        self.undo_btn.set_disabled(False)
        self.undo_status.set("Draft cleared. Click 'Undo Clear' to restore your form.")
        self.app.tick()

    def undo_clear(self) -> bool:
        if not self._draft_backup:
            return False
        self.email_field.set_text(self._draft_backup["email"])
        self.region_dropdown.select(self._draft_backup["region"])
        self._draft_backup = None
        self.undo_btn.set_disabled(True)
        self.undo_status.set("[OK] Draft restored safely via Undo (no modal interrupt).")
        self.app.tick()
        return True


def build_auth_onboarding(*, headless: bool = True, live_audio: bool = False) -> AuthOnboardingHandle:
    """Build Part 2: Light Editorial auth/onboarding form following /ui-ux-engineering."""
    theme = make_light_editorial_theme()
    app = mc.App(theme=theme, width=1280, height=720, headless=headless, live_audio=live_audio)

    h1_sz, h1_lh = TYPOGRAPHY_SCALE["h1"]
    h2_sz, h2_lh = TYPOGRAPHY_SCALE["h2"]
    cap_sz, cap_lh = TYPOGRAPHY_SCALE["caption"]

    title = Paragraph(
        "Part 2: Validated Auth & Provisioning",
        pos=(SPACE_LG + 340.0, 50.0),
        size=(680.0, 40.0),
        font_size=float(h1_sz),
        line_height=h1_lh / h1_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
    )
    subtitle = Paragraph(
        "Light Editorial | Persistent Labels | Inline-on-Blur | 7-State FSM | 4-Tier Latency",
        pos=(SPACE_LG + 380.0, 82.0),
        size=(760.0, 24.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
    )
    app.root.add_many([title, subtitle])

    # Left Form Card (x=48..664, width=616, cx=356, cy=404, height=560)
    form_card = Element(
        shape=Shape.rect(radius=14.0),
        size=(616.0, 560.0),
        pos=(356.0, 404.0),
        fill=Token.SURFACE_SECONDARY,
        role="form",
        aria_label="Workspace Sign In Form",
        interactive=False,
        z_index=-2,
    )
    app.root.add(form_card)

    form_hdr = Paragraph(
        "Workspace Credentials",
        pos=(356.0, 158.0),
        size=(552.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )

    # Persistent top-aligned label (NO placeholder-as-label!)
    email_lbl = Paragraph(
        "Work Email (required)",
        pos=(356.0, 200.0),
        size=(552.0, 22.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    email_field = TextField(
        "alex.rivera@morphcore.dev",
        placeholder="name@company.com",
        pos=(356.0, 236.0),
        size=(552.0, 44.0),
        shape=Shape.rect(radius=8.0),
        fill=Token.SURFACE_SUNKEN,
        aria_label="Work Email",
        tab_index=1,
    )
    email_error = State("", name="email_error")
    email_err_p = Paragraph(
        email_error,
        pos=(356.0, 272.0),
        size=(552.0, 22.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.DANGER,
        padding=0.0,
        z_index=2,
    )

    pw_lbl = Paragraph(
        "Password (min 12 chars, paste allowed)",
        pos=(356.0, 312.0),
        size=(552.0, 22.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    password_field = TextField(
        "correct-horse-battery",
        placeholder="Enter 12+ character passphrase",
        password=True,
        pos=(356.0, 348.0),
        size=(552.0, 44.0),
        shape=Shape.rect(radius=8.0),
        fill=Token.SURFACE_SUNKEN,
        aria_label="Password",
        tab_index=2,
    )
    password_error = State("", name="password_error")
    pw_err_p = Paragraph(
        password_error,
        pos=(356.0, 384.0),
        size=(552.0, 22.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.DANGER,
        padding=0.0,
        z_index=2,
    )

    region_lbl = Paragraph(
        "Deployment Region",
        pos=(356.0, 424.0),
        size=(552.0, 22.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    region_dropdown = Dropdown(
        ["us-west-2 (Oregon)", "eu-central-1 (Frankfurt)", "ap-northeast-1 (Tokyo)"],
        selected="eu-central-1 (Frankfurt)",
        pos=(356.0, 460.0),
        size=(552.0, 44.0),
        fill=Token.SURFACE_SUNKEN,
        shape=Shape.rect(radius=8.0),
        z_index=10,
        tab_index=3,
    )

    auth_banner = State("", name="auth_banner")
    auth_banner_p = Paragraph(
        auth_banner,
        pos=(356.0, 524.0),
        size=(552.0, 44.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        bold=True,
        color=Token.DANGER,
        padding=0.0,
        z_index=2,
    )

    # Action row: destructive action spatially separated on left, single primary on right
    clear_btn = ControlFsmButton(
        "Clear Draft",
        pos=(160.0, 620.0),
        size=(160.0, 44.0),
        variant="danger",
        sound="click",
        tab_index=4,
    )
    submit_btn = ControlFsmButton(
        "Sign In & Provision",
        pos=(516.0, 620.0),
        size=(232.0, 44.0),
        variant="primary",
        sound="chime",
        tab_index=5,
    )

    app.root.add_many(
        [
            form_hdr,
            email_lbl,
            email_field,
            email_err_p,
            pw_lbl,
            password_field,
            pw_err_p,
            region_lbl,
            region_dropdown,
            auth_banner_p,
            clear_btn,
            submit_btn,
        ]
    )

    # Right Status & Recovery Card (x=704..1232, width=528, cx=968, cy=404, height=560)
    status_card = Element(
        shape=Shape.rect(radius=14.0),
        size=(528.0, 560.0),
        pos=(968.0, 404.0),
        fill=Token.SURFACE_ELEVATED,
        role="region",
        aria_label="FSM and Latency Feedback",
        interactive=False,
        z_index=-2,
    )
    app.root.add(status_card)

    fsm_hdr = Paragraph(
        "1. 7-State FSM & Pointer-Up Cancel",
        pos=(968.0, 158.0),
        size=(464.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    fsm_status = State("FSM: DEFAULT (Ready | WCAG 2.5.2 armed)", name="fsm_status")
    cancelled_drag_count = State(0, name="cancelled_drags")
    fsm_p = Paragraph(
        fsm_status,
        pos=(968.0, 206.0),
        size=(464.0, 52.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        fill=Token.SURFACE_SECONDARY,
        padding=12.0,
        z_index=2,
    )

    lat_hdr = Paragraph(
        "2. 4-Tier Latency Feedback Budget",
        pos=(968.0, 286.0),
        size=(464.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    latency = LatencyController(estimated_total_ms=3200.0)
    latency_status = State("Tier: IMMEDIATE_ACK\nReady for submission (<=100ms ack)", name="latency_status")
    lat_p = Paragraph(
        latency_status,
        pos=(968.0, 344.0),
        size=(464.0, 68.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_PRIMARY,
        fill=Token.SURFACE_SECONDARY,
        padding=12.0,
        z_index=2,
    )

    progress_track = Element(
        shape=Shape.capsule(),
        size=(448.0, 16.0),
        pos=(960.0, 424.0),
        fill=Token.SURFACE_SUNKEN,
        interactive=False,
        z_index=2,
    )
    progress_fill = Element(
        shape=Shape.capsule(),
        size=(32.0, 16.0),
        pos=(752.0, 424.0),
        fill=Token.ACCENT_PRIMARY,
        interactive=False,
        z_index=3,
    )
    cancel_btn = ControlFsmButton(
        "Cancel Job",
        pos=(816.0, 472.0),
        size=(160.0, 44.0),
        variant="secondary",
        sound="click",
        tab_index=6,
    )
    cancel_btn.set_disabled(True)

    undo_hdr = Paragraph(
        "3. Reversible Undo (Over Confirm Dialog)",
        pos=(968.0, 536.0),
        size=(464.0, 28.0),
        font_size=float(h2_sz),
        line_height=h2_lh / h2_sz,
        bold=True,
        color=Token.TEXT_PRIMARY,
        padding=0.0,
        z_index=2,
    )
    undo_status = State("Undo buffer empty. Destructive clears are reversible.", name="undo_status")
    undo_p = Paragraph(
        undo_status,
        pos=(968.0, 578.0),
        size=(464.0, 40.0),
        font_size=float(cap_sz),
        line_height=cap_lh / cap_sz,
        color=Token.TEXT_SECONDARY,
        padding=0.0,
        z_index=2,
    )
    undo_btn = ControlFsmButton(
        "Undo Clear",
        pos=(816.0, 628.0),
        size=(160.0, 44.0),
        variant="secondary",
        sound="pop",
        tab_index=7,
    )
    undo_btn.set_disabled(True)

    app.root.add_many(
        [
            fsm_hdr,
            fsm_p,
            lat_hdr,
            lat_p,
            progress_track,
            progress_fill,
            cancel_btn,
            undo_hdr,
            undo_p,
            undo_btn,
        ]
    )

    handle = AuthOnboardingHandle(
        app=app,
        email_field=email_field,
        password_field=password_field,
        region_dropdown=region_dropdown,
        email_error=email_error,
        password_error=password_error,
        auth_banner=auth_banner,
        submit_btn=submit_btn,
        clear_btn=clear_btn,
        cancel_btn=cancel_btn,
        undo_btn=undo_btn,
        latency=latency,
        fsm_status=fsm_status,
        latency_status=latency_status,
        undo_status=undo_status,
        progress_fill=progress_fill,
        cancelled_drag_count=cancelled_drag_count,
        audit_rects=[
            (32, 32, 760, 64),     # header
            (80, 144, 552, 480),   # form controls
            (736, 144, 464, 496),  # status & recovery
        ],
    )

    # Inline-on-blur validation + immediate clearance on fix
    email_field.on("blur", lambda _ev: handle.validate_email_on_blur())
    email_field.on(
        "change",
        lambda _ev: email_error.set("") if _EMAIL_RE.match(email_field.text.strip()) else None,
    )
    password_field.on("blur", lambda _ev: handle.validate_password_on_blur())
    password_field.on(
        "change",
        lambda _ev: password_error.set("") if len(password_field.text) >= 12 else None,
    )

    submit_btn.on("click", lambda _ev: handle.attempt_sign_in(valid_credentials=True))
    submit_btn.on(
        "cancel",
        lambda _ev: (
            cancelled_drag_count.set(cancelled_drag_count.value + 1),
            fsm_status.set(
                f"FSM: DEFAULT (WCAG 2.5.2 pointer-up cancel #{cancelled_drag_count.value})"
            ),
        ),
    )
    clear_btn.on("click", lambda _ev: handle.clear_draft_with_undo())
    undo_btn.on("click", lambda _ev: handle.undo_clear())
    cancel_btn.on(
        "click",
        lambda _ev: (
            submit_btn.set_busy(False),
            submit_btn.label_state.set("Sign In & Provision"),
            latency_status.set("Tier: CANCELLED\nProvisioning cancelled safely by user."),
            cancel_btn.set_disabled(True),
        ),
    )

    app.flush()
    for _ in range(12):
        app.tick()
    return handle
