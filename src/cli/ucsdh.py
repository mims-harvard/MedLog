"""San Diego pilot (UCSDH) commands. The figure is `cli fig4`."""

from __future__ import annotations

import logging

import typer

logger = logging.getLogger(__name__)

app = typer.Typer(help="San Diego pilot (UC San Diego Health) commands. Draw the figure with `cli fig4`.")


@app.command()
def stats() -> None:
    """Print the numbers quoted in the San Diego results (records per patient, agreement overall and per prompt)."""
    from src.figures import SourceDataUnavailableError
    from src.ucsdh.stats import main_stats

    try:
        main_stats()
    except SourceDataUnavailableError as err:
        logger.error(str(err))  # noqa: TRY400
        raise typer.Exit(code=1) from None
