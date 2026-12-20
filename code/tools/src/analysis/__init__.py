"""Post-run diagnostics and portable interactive reports."""

from .diagnostics import analyze_trajectory
from .report import demo_recordings, write_report

__all__ = ["analyze_trajectory", "demo_recordings", "write_report"]
