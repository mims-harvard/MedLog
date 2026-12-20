"""Plot style of the BEACON panels (Fig. 2, Extended Data Fig. 1, Supplementary Figs. 3-4).

``font_path()`` takes the environment variable MEDLOG_FONT_PATH, or the installed Arial.
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

logger = logging.getLogger(__name__)


def font_path() -> Path | None:
    """Arial TTF used for every panel: MEDLOG_FONT_PATH if set, else the installed Arial, else None."""
    import matplotlib.font_manager as fm

    env = os.environ.get("MEDLOG_FONT_PATH")
    if env and Path(env).exists():
        return Path(env)
    try:
        found = Path(fm.findfont(fm.FontProperties(family="Arial"), fallback_to_default=False))
    except ValueError:
        return None
    return found if found.name.lower() in {"arial.ttf", "arial.ttc"} else None


def use_font(sans_math: bool = True) -> Path | None:
    """Register Arial from its font file and use it for all text, optionally also for math."""
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    path = font_path()
    if path is None:
        warnings.warn("Arial not found; figures fall back to the matplotlib default font", stacklevel=2)
        return None
    fm.fontManager.addfont(str(path))
    plt.rcParams["font.family"] = fm.FontProperties(fname=str(path)).get_name()
    if sans_math:
        use_sans_math(path)
    return path


def use_sans_math(font_path):
    """Italic math (e.g. $n$, $p$) in the panel font: register the italic and bold faces
    that sit next to the configured font file, if present, and point mathtext at them."""
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    faces = (
        ("Arial Italic.ttf", "ariali.ttf", "Arial-Italic.ttf"),  # italic (math)
        ("Arial Bold.ttf", "arialbd.ttf", "Arial-Bold.ttf"),  # bold (panel letters)
        ("Arial Bold Italic.ttf", "arialbi.ttf", "Arial-BoldItalic.ttf"),
    )
    for names in faces:
        for name in names:
            candidate = Path(font_path).with_name(name)
            if candidate.exists():
                fm.fontManager.addfont(str(candidate))
                break
    family = plt.rcParams["font.family"][0]
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": f"{family}:italic"})


def save_all(fig, path_stem, formats=("svg", "png", "pdf"), dpi=300):
    """Save a panel in every export format (bbox tight)."""
    for ext in formats:
        fig.savefig(f"{path_stem}.{ext}", dpi=dpi, bbox_inches="tight")
