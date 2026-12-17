# -*- coding: utf-8 -*-
"""CinemaCore Standalone 3-Axis Hardware & Strategy Adapter."""
from .cinemacore_adapter import (
    HardwareProbe,
    AdaptationPlan,
    detect_hardware,
    infer_compute_capability,
    select_adaptation_plan,
    write_engine_yaml,
    render_html_report,
)

__all__ = [
    "HardwareProbe",
    "AdaptationPlan",
    "detect_hardware",
    "infer_compute_capability",
    "select_adaptation_plan",
    "write_engine_yaml",
    "render_html_report",
]
