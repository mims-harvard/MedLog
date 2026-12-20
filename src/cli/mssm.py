"""New York pilot commands. The figure is `cli fig5`."""

from __future__ import annotations

import logging

import typer

logger = logging.getLogger(__name__)

app = typer.Typer(help="New York pilot (Mount Sinai) commands. Draw the figure with `cli fig5`.")


@app.command()
def stats() -> None:
    """Print the numbers quoted in the New York results (AUROC, calibration gaps, evening service mix, weather)."""
    from src.figures import SourceDataUnavailableError
    from src.mssm.stats import main_stats

    try:
        main_stats()
    except SourceDataUnavailableError as err:
        logger.error(str(err))  # noqa: TRY400
        raise typer.Exit(code=1) from None
