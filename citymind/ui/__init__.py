"""PyQt6 user interface package for CityMind."""

from citymind.ui.models import EventRecord, ReplayFrame, SimulationSnapshot
from citymind.ui.simulation_builder import build_event_replay_frames, build_simulation_snapshots


def launch_eoc_app() -> int:
    """Lazy import to avoid requiring PyQt6 for non-UI usage."""
    from citymind.ui.eoc_pyqt6 import launch_eoc_app as _launch_eoc_app

    return _launch_eoc_app()


__all__ = [
    "EventRecord",
    "SimulationSnapshot",
    "ReplayFrame",
    "build_simulation_snapshots",
    "build_event_replay_frames",
    "launch_eoc_app",
]
