"""Bern pilot (BEACON) commands. The figures are `cli fig2`, `cli edfig1`, `cli sfig3` and `cli sfig4`."""

from __future__ import annotations

import logging

import typer

logger = logging.getLogger(__name__)

app = typer.Typer(help="Bern pilot (BEACON) commands. Draw the figures with `cli fig2`, `edfig1`, `sfig3`, `sfig4`.")


@app.command()
def stats() -> None:
    """Print the Bern row of Extended Data Table 1 (patients, sex, age, MedLog records, duration)."""
    from src.beacon.cohort import cohort_statistics
    from src.figures import SourceDataUnavailableError

    try:
        cohort_statistics()
    except SourceDataUnavailableError as err:
        logger.error(str(err))  # noqa: TRY400
        raise typer.Exit(code=1) from None
