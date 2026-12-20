"""Small plotting helpers shared by the pilots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.figure import Figure

# Keep text as text in the vector exports, so labels stay editable in Illustrator and Inkscape.
# Matplotlib's defaults draw every SVG glyph as an outline (svg.fonttype "path") and embed Type 3
# fonts in PDFs (pdf.fonttype 3), which Illustrator converts to outlines when it opens the file.
EDITABLE_TEXT_RC = {"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42}


def use_arial(size: float | None = 10) -> bool:
    """Use Arial for text and math (italic n, p) when it is installed. Returns whether it was found."""
    found = any("Arial" in f.name for f in fm.fontManager.ttflist)
    if found:
        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["mathtext.fontset"] = "custom"
        plt.rcParams["mathtext.rm"] = "Arial"
        plt.rcParams["mathtext.it"] = "Arial:italic"
        plt.rcParams["mathtext.bf"] = "Arial:bold"
    if size is not None:
        plt.rcParams["font.size"] = size
    return found


def save_pdf_svg_png(fig: Figure, stem: Path, png_dpi: int = 600, extra_artists: list | None = None) -> None:
    """Save ``stem``.pdf, .svg and .png (bbox tight).

    The tight box leaves out how far an axis label runs along its axis, so a label longer than its plot
    is cut off; pass such labels as ``extra_artists`` to keep them whole.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    # bbox_extra_artists replaces the default artists, so add the labels to them
    extra = {"bbox_extra_artists": fig.get_default_bbox_extra_artists() + list(extra_artists)} if extra_artists else {}
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", **extra)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", **extra)
    fig.savefig(stem.with_suffix(".png"), dpi=png_dpi, bbox_inches="tight", **extra)
    plt.close(fig)
