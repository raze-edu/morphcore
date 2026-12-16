"""Multi-part MorphCore UI/UX Engineering Showcase package."""

from .design_system import (
    AUDIT_PALETTES,
    ControlFsmButton,
    LatencyController,
    LatencyTier,
    SPACE_LG,
    SPACE_MD,
    SPACE_SM,
    SPACE_XS,
    TYPOGRAPHY_SCALE,
    make_dark_lab_theme,
    make_high_contrast_theme,
    make_light_editorial_theme,
)
from .part1_telemetry_lab import build_telemetry_lab
from .part2_auth_onboarding import build_auth_onboarding
from .part3_media_morph_studio import build_media_morph_studio
from .part4_a11y_theme_inspector import build_a11y_theme_inspector

__all__ = [
    "AUDIT_PALETTES",
    "ControlFsmButton",
    "LatencyController",
    "LatencyTier",
    "SPACE_XS",
    "SPACE_SM",
    "SPACE_MD",
    "SPACE_LG",
    "TYPOGRAPHY_SCALE",
    "make_dark_lab_theme",
    "make_light_editorial_theme",
    "make_high_contrast_theme",
    "build_telemetry_lab",
    "build_auth_onboarding",
    "build_media_morph_studio",
    "build_a11y_theme_inspector",
]
