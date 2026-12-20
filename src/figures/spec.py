"""The declarations the pilot manifests are written in: figures, analysis steps and panels.

This module has no side effects, so a manifest can import it without loading the registry (which
imports every manifest).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Figure:
    """A figure of the paper; all of its data panels come from one pilot."""

    key: str  # CLI command, e.g. "fig2"
    name: str  # as cited in the paper, e.g. "Figure 2"
    description: str
    pilot: str


@dataclass(frozen=True)
class Step:
    """An analysis step that reads a pilot's data and returns its source-data tables.

    ``compute`` names a callable taking no arguments and returning ``{file name: DataFrame}`` with
    exactly the tables in ``files``. The registry writes them to the pilot's source directory.
    """

    key: str  # unique, e.g. "mssm.no_show"
    pilot: str
    compute: str  # "module:function"
    inputs: str  # what the analysis reads, for log messages and the panel listing
    files: tuple[str, ...]


@dataclass(frozen=True)
class Panel:
    """One panel (or a group of panels drawn together) and the tables it is drawn from.

    ``plot`` names a callable ``plot(tables, out_dir)`` that draws the panel from ``tables``
    (``{file name: DataFrame}`` read from the source directory) and saves every file in ``outputs``
    (stems relative to ``out_dir``, the pilot's figures directory).
    """

    figure: str  # Figure.key
    label: str  # panel letters, e.g. "a", "e-f"; empty for a figure with a single panel
    title: str
    step: Step
    sources: tuple[str, ...]
    plot: str  # "module:function"
    outputs: tuple[str, ...]

    @property
    def letters(self) -> set[str]:
        """Panel letters covered by the label ("e-f" -> {"e", "f"})."""
        if not self.label:
            return set()
        if "-" in self.label:
            first, last = self.label.split("-")
            return {chr(c) for c in range(ord(first), ord(last) + 1)}
        return {self.label}


class SourceDataUnavailableError(RuntimeError):
    """Raised when source data are missing and the analysis cannot run here."""
