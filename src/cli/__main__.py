"""Command line interface: one command per figure of the paper, plus per-pilot commands.

uv run cli fig2                 # draw Figure 2 from its source data (analysis only if data are missing)
uv run cli fig2 --recompute     # rerun the analysis first, then draw
uv run cli fig2 --panels b,c    # only some panels
uv run cli all                  # every figure
uv run cli sources              # which source-data file feeds which panel, and whether it exists
uv run cli workbook             # Source Data workbooks (one figure: `cli workbook fig3`)
"""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from src.cli.beacon import app as beacon_app
from src.cli.mssm import app as mssm_app
from src.cli.ucsdh import app as ucsdh_app
from src.cli.vietnam import app as vietnam_app
from src.figures.registry import FIGURES

logger = logging.getLogger(__name__)
cli = typer.Typer(
    help="Reproduce the figures and summary statistics of the MedLog paper.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

RECOMPUTE_OPTION = typer.Option(
    False, "--recompute", help="Rerun the analysis and overwrite the source data, even if they exist."
)
PANELS_OPTION = typer.Option(
    None, "--panels", "-p", help="Comma-separated panel letters to draw, e.g. 'b,c' (default: every panel)."
)
WORKBOOK_OUT_DIR_OPTION = typer.Option(
    None, "--out-dir", help="Write the workbooks here instead of next to the source CSVs."
)


@cli.callback()
def callback() -> None:
    """Inject the logging configuration into the logging system."""
    import logging.config

    from src.config import conf

    logging.config.dictConfig(conf.logging.model_dump())


def _render(figure: str, recompute: bool, panels: str | None) -> None:
    from src.figures.registry import SourceDataUnavailableError, render

    letters = panels.split(",") if panels else None
    try:
        render(figure, recompute=recompute, letters=letters)
    except (SourceDataUnavailableError, KeyError) as err:
        logger.error(str(err.args[0]) if err.args else str(err))  # noqa: TRY400
        raise typer.Exit(code=1) from None


def _figure_command(figure: str):
    def command(recompute: bool = RECOMPUTE_OPTION, panels: str | None = PANELS_OPTION) -> None:
        _render(figure, recompute, panels)

    return command


for _key, _figure in FIGURES.items():
    cli.command(name=_key, help=f"Draw {_figure.name} ({_figure.description}).")(_figure_command(_key))


@cli.command(name="all")
def all_figures(recompute: bool = RECOMPUTE_OPTION) -> None:
    """Draw every figure, running an analysis only where its source data are missing."""
    for key in FIGURES:
        _render(key, recompute, None)


def _markdown_sources(figure: str | None) -> str:
    """The table of panels and their source data as Markdown (for the README)."""
    from src.figures.registry import PANELS, panel_name, pilot_dirs

    lines = ["| Panel | Content | Source data | Analysis step | Outputs |", "|---|---|---|---|---|"]
    for key, fig_info in FIGURES.items():
        if figure and key != figure:
            continue
        source_dir, figures_dir = pilot_dirs(fig_info.pilot)
        for panel in (p for p in PANELS if p.figure == key):
            files = "<br>".join(f"`{source_dir / f}`" for f in panel.sources)
            outputs = "<br>".join(f"`{figures_dir / stem}`" for stem in panel.outputs)
            lines.append(f"| {panel_name(panel)} | {panel.title} | {files} | `{panel.step.key}` | {outputs} |")
    return "\n".join(lines)


@cli.command()
def sources(
    figure: str | None = typer.Argument(None, help="Limit to one figure, e.g. fig2."),
    markdown: bool = typer.Option(False, "--markdown", help="Print a Markdown table instead (for the README)."),
) -> None:
    """List every panel with its source-data files (and whether they exist), analysis step and outputs."""
    from rich.console import Console
    from rich.table import Table

    from src.figures.registry import PANELS, panel_name, pilot_dirs

    if markdown:
        print(_markdown_sources(figure))
        return

    table = Table(title="Panels of the MedLog paper and their source data", show_lines=True)
    for column in ("Panel", "Content", "Source data", "Analysis step", "Plot", "Outputs"):
        table.add_column(column, overflow="fold")
    for key, fig_info in FIGURES.items():
        if figure and key != figure:
            continue
        source_dir, figures_dir = pilot_dirs(fig_info.pilot)
        for panel in (p for p in PANELS if p.figure == key):
            files = "\n".join(
                f"{'[green]ok[/green]' if (source_dir / f).exists() else '[red]missing[/red]'} {source_dir / f}"
                for f in panel.sources
            )
            outputs = "\n".join(str(figures_dir / f"{stem}.pdf") for stem in panel.outputs)
            table.add_row(
                panel_name(panel), panel.title, files, f"{panel.step.key}\n({panel.step.inputs})", panel.plot, outputs
            )
    Console().print(table)


@cli.command()
def workbook(
    figure: str | None = typer.Argument(None, help="fig2, fig3, fig4, fig5 or edfig1 (default: all five)."),
    out_dir: Path | None = WORKBOOK_OUT_DIR_OPTION,
) -> None:
    """Build the Source Data workbooks from the source CSVs, one sheet per panel and table.

    Writes MedLog_Source_Data_<Figure>.xlsx next to the CSVs in data/<pilot>/source (draw the figure
    first if a CSV is missing).
    """
    from src.figures.workbook import WORKBOOKS, build_workbook

    if figure is not None and figure not in WORKBOOKS:
        logger.error("no Source Data workbook for %s; choose from %s", figure, ", ".join(WORKBOOKS))
        raise typer.Exit(code=1)
    for key in [figure] if figure else list(WORKBOOKS):
        try:
            build_workbook(key, out_dir=out_dir)
        except (FileNotFoundError, ValueError) as err:
            logger.error(str(err))  # noqa: TRY400
            raise typer.Exit(code=1) from None


cli.add_typer(beacon_app, name="beacon")
cli.add_typer(vietnam_app, name="vietnam")
cli.add_typer(ucsdh_app, name="ucsdh")
cli.add_typer(mssm_app, name="mssm")

if __name__ == "__main__":
    cli()
