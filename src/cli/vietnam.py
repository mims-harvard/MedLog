"""Vietnam pilot commands. The figure is `cli fig3`."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

logger = logging.getLogger(__name__)

app = typer.Typer(help="Vietnam pilot (tetanus, wearable PPG) commands. Draw the figure with `cli fig3`.")


@app.command()
def prepare(
    yes: bool = typer.Option(False, "--yes", "-y", help="Replace existing MedLog records without asking."),
) -> None:
    """Clean the raw alert and notes exports into cleaned CSVs and one MedLog JSON record per alert.

    MedLog event IDs are random, so a rerun replaces every record file and the eid column of the cleaned
    alert records with new IDs.
    """
    from src.config import conf
    from src.figures import SourceDataUnavailableError
    from src.vietnam.prepare import main_prepare

    json_dir = Path(conf.vietnam.medlog_alerts_dir)
    n_existing = sum(1 for p in json_dir.iterdir() if p.is_file()) if json_dir.is_dir() else 0
    if n_existing and not yes:
        typer.confirm(
            f"{json_dir} holds {n_existing} files; delete them and write new MedLog records with new event IDs?",
            abort=True,
        )
    try:
        main_prepare()
    except SourceDataUnavailableError as err:
        logger.error(str(err))  # noqa: TRY400
        raise typer.Exit(code=1) from None


@app.command()
def stats() -> None:
    """Print the Vietnam row of Extended Data Table 1 (duration, patients, sex, age, MedLog records)."""
    from src.figures import SourceDataUnavailableError
    from src.vietnam.stats import main_stats

    try:
        main_stats()
    except SourceDataUnavailableError as err:
        logger.error(str(err))  # noqa: TRY400
        raise typer.Exit(code=1) from None
