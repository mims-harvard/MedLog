"""Figures of the paper: the registry of panels and source data, and helpers shared by the pilots.

The declarations (``Figure``, ``Step``, ``Panel``, ``SourceDataUnavailableError``) load eagerly. The
registry names load on first use, because the registry imports every pilot manifest and a manifest
must be importable on its own.
"""

from typing import Any

from src.figures.spec import Figure, Panel, SourceDataUnavailableError, Step

_REGISTRY_NAMES = {
    "FIGURES",
    "PANELS",
    "ensure_source_data",
    "panel_name",
    "pilot_dirs",
    "read_table",
    "render",
    "resolve",
    "run_step",
    "select_panels",
}


def __getattr__(name: str) -> Any:
    if name in _REGISTRY_NAMES:
        from src.figures import registry

        return getattr(registry, name)
    raise AttributeError(f"module 'src.figures' has no attribute {name!r}")  # noqa: TRY003


__all__ = ["Figure", "Panel", "SourceDataUnavailableError", "Step", *sorted(_REGISTRY_NAMES)]
