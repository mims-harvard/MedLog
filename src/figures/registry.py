"""Which source-data tables feed which panel of the paper, and how to rebuild them.

Every data panel is drawn from source-data tables in ``data/<pilot>/source/``. Drawing a figure
therefore has two stages:

1. **Analysis**: a :class:`Step` reads the pilot data and writes its source-data tables. It runs only
   when a table that the requested panels need is missing, or when ``recompute`` is set.
2. **Plot**: every :class:`Panel` is drawn from its source-data tables alone, read back from disk even
   right after the analysis ran.

The panels are declared per pilot in ``src/<pilot>/manifest.py`` (with the classes of
``src/figures/spec.py``). Functions are referenced by ``"module:function"`` strings and imported only
when they run, so listing the panels never imports the analysis dependencies.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from src.figures.spec import Figure, Panel, SourceDataUnavailableError, Step

logger = logging.getLogger(__name__)

__all__ = [
    "FIGURES",
    "PANELS",
    "Figure",
    "Panel",
    "SourceDataUnavailableError",
    "Step",
    "ensure_source_data",
    "panel_name",
    "pilot_dirs",
    "read_table",
    "render",
    "resolve",
    "run_step",
    "select_panels",
]

PILOTS = ("beacon", "vietnam", "ucsdh", "mssm")


def resolve(target: str) -> Callable[..., Any]:
    """Import ``"package.module:function"`` and return the function."""
    module_name, _, attr = target.partition(":")
    return getattr(importlib.import_module(module_name), attr)


def _paper_order(key: str) -> tuple[int, int]:
    """Main figures, then Extended Data, then Supplementary ("fig2" < "fig5" < "edfig1" < "sfig3")."""
    kind = next(
        i for i, prefix in enumerate(("fig", "edfig", "sfig")) if key.startswith(prefix) and key[len(prefix)].isdigit()
    )
    return kind, int(key.lstrip("edsfig"))


def _manifests() -> tuple[dict[str, Figure], list[Panel]]:
    figures: dict[str, Figure] = {}
    panels: list[Panel] = []
    for pilot in PILOTS:
        manifest = importlib.import_module(f"src.{pilot}.manifest")
        figures.update({f.key: f for f in manifest.FIGURES})
        panels.extend(manifest.PANELS)
    figures = {key: figures[key] for key in sorted(figures, key=_paper_order)}
    for panel in panels:
        if panel.figure not in figures or not set(panel.sources) <= set(panel.step.files):
            raise ValueError(f"inconsistent manifest entry: {panel.figure} {panel.label}")  # noqa: TRY003
    return figures, panels


FIGURES, PANELS = _manifests()


def pilot_dirs(pilot: str) -> tuple[Path, Path]:
    """(source_dir, figures_dir) of a pilot, from conf/default.config.yaml."""
    from src.config import conf

    pilot_conf = getattr(conf, pilot)
    return Path(pilot_conf.source_dir), Path(pilot_conf.figures_dir)


def panel_name(panel: Panel) -> str:
    """A panel as cited in the paper, e.g. "Fig. 2b" or "Supplementary Fig. 4"."""
    return f"{FIGURES[panel.figure].name.replace('Figure ', 'Fig. ')}{panel.label}"


def select_panels(figure: str, letters: Iterable[str] | None = None) -> list[Panel]:
    """Panels of ``figure`` in the order of the paper, optionally restricted to some panel letters."""
    if figure not in FIGURES:
        raise KeyError(f"unknown figure {figure!r}; choose from {', '.join(FIGURES)}")  # noqa: TRY003
    panels = [p for p in PANELS if p.figure == figure]
    if letters:
        wanted = {letter.strip().lower() for letter in letters if letter.strip()}
        unknown = wanted - set().union(*(p.letters for p in panels))
        if unknown:
            raise KeyError(f"{FIGURES[figure].name} has no panel {', '.join(sorted(unknown))}")  # noqa: TRY003
        panels = [p for p in panels if p.letters & wanted]
    return panels


def read_table(path: Path) -> pd.DataFrame:
    """Read a source-data CSV exactly as it was written (round-trip float parsing)."""
    return pd.read_csv(path, float_precision="round_trip")


def run_step(step: Step) -> list[Path]:
    """Run an analysis step and write its tables to the pilot's source directory."""
    source_dir, _ = pilot_dirs(step.pilot)
    tables = resolve(step.compute)()
    if set(tables) != set(step.files):
        raise RuntimeError(  # noqa: TRY003
            f"{step.key} returned {sorted(tables)}, but the manifest declares {sorted(step.files)}"
        )
    source_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in step.files:
        path = source_dir / name
        tables[name].to_csv(path, index=False)
        written.append(path)
        logger.info("  wrote %s (%d rows)", path, len(tables[name]))
    return written


def ensure_source_data(panels: list[Panel], recompute: bool = False) -> None:
    """Run each analysis step whose tables these panels need, if a table is missing or on request."""
    steps: dict[str, Step] = {}
    needed: dict[str, set[str]] = {}
    for panel in panels:
        steps.setdefault(panel.step.key, panel.step)
        needed.setdefault(panel.step.key, set()).update(panel.sources)

    for key, step in steps.items():
        source_dir, _ = pilot_dirs(step.pilot)
        missing = sorted(f for f in needed[key] if not (source_dir / f).exists())
        if not recompute and not missing:
            logger.info(
                "%s: source data found in %s; skipping the analysis and plotting from source data "
                "(pass --recompute to rerun it)",
                key,
                source_dir,
            )
            continue
        reason = "--recompute was passed" if recompute else f"missing source data: {', '.join(missing)}"
        logger.info("%s: running the analysis on %s (%s)", key, step.inputs, reason)
        run_step(step)


def render(figure: str, *, recompute: bool = False, letters: Iterable[str] | None = None) -> list[Panel]:
    """Draw a figure's panels, running the analysis first only where source data are missing."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from src.figures.style import EDITABLE_TEXT_RC

    fig_info = FIGURES[figure]
    panels = select_panels(figure, letters)
    logger.info("%s (%s): %d panel(s)", fig_info.name, fig_info.description, len(panels))
    ensure_source_data(panels, recompute=recompute)

    source_dir, figures_dir = pilot_dirs(fig_info.pilot)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        tables = {name: read_table(source_dir / name) for name in panel.sources}
        # Each pilot sets its own plot style; the context keeps it from leaking into the next panel.
        with mpl.rc_context(EDITABLE_TEXT_RC):
            resolve(panel.plot)(tables, figures_dir)
        plt.close("all")
        logger.info(
            "%s (%s) -> %s",
            panel_name(panel),
            panel.title,
            ", ".join(str(figures_dir / f"{stem}.*") for stem in panel.outputs),
        )
    return panels
