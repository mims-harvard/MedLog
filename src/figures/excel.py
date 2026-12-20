"""Layout of the Source Data workbooks (Figs. 2-5 and Extended Data Fig. 1).

Every sheet holds one table: its header in row 1, in bold, and its rows below, formatted as an Excel table
in the style "Blue, Table Style Medium 16". The whole workbook is in Arial (also the cells left empty), and
each column is as wide as its widest value. A note, if any, goes in bold one empty row below the table.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.styles.colors import Color
from openpyxl.utils import get_column_letter
from openpyxl.utils.indexed_list import IndexedList
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.worksheet.worksheet import Worksheet

EXCEL_MAX_SHEET_NAME = 31  # characters; Excel refuses longer sheet names
TABLE_STYLE = "TableStyleMedium16"  # "Blue, Table Style Medium 16" in Excel's gallery

# Same family, size and theme text colour as openpyxl's default Calibri, so the header differs from the
# workbook's default font in being bold only (and an Excel table can still colour its header text).
FONT = Font(name="Arial", size=11, family=2, color=Color(theme=1))
BOLD = Font(name="Arial", size=11, family=2, color=Color(theme=1), bold=True)

# Character widths in units of Arial's digit width, which is Excel's column-width unit when Arial is the
# workbook's default font (Arial's metrics: digits 556/1000 em, "i" and "l" 222, "m" 833, capitals ~690).
NARROW = frozenset(" !'(),-./:;I[]fijlrt|")
WIDE = frozenset("%@MWmw")
GENERAL_MAX_CHARACTERS = 11  # Excel's General format shows a number in at most 11 characters
BOLD_FACTOR = 1.1  # bold Arial is about 10% wider
PADDING = 1.5  # around the text of a cell
FILTER_BUTTON = 2.5  # the filter arrow in each header cell of an Excel table
MAX_WIDTH = 80


def text_width(text: str) -> float:
    """Estimated width of ``text`` in Arial, in digit widths."""
    return sum(0.5 if c in NARROW else 1.5 if c in WIDE else 1.2 if c.isupper() else 1.0 for c in text)


def general_text(value: object) -> str:
    """``value`` as Excel's General format shows it in a column wide enough (approximately)."""
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer() and abs(value) < 10**GENERAL_MAX_CHARACTERS:
            return str(int(value))
        for digits in range(GENERAL_MAX_CHARACTERS - 1, 0, -1):
            text = f"{value:.{digits}g}".replace("e", "E")
            if len(text) <= GENERAL_MAX_CHARACTERS:
                return text
    return str(value)


def column_width(header: str, values: pd.Series) -> float:
    """Width that fits the bold header (with its filter arrow) and every value of the column."""
    widths = [BOLD_FACTOR * text_width(header) + FILTER_BUTTON]
    widths += [text_width(general_text(v)) + PADDING for v in values.dropna().unique()]
    return round(min(max(widths), MAX_WIDTH), 2)


def table_name(sheet_name: str) -> str:
    """Excel table name of a sheet ("Figure 3C-D (Model Probability)" -> "Figure_3C_D_Model_Probability")."""
    return re.sub(r"[^0-9A-Za-z]+", "_", sheet_name).strip("_")


def use_arial(book: Workbook) -> None:
    """Make Arial the default font of ``book``: font 0, which every cell without a font of its own uses."""
    book._fonts = IndexedList([FONT])
    book._named_styles["Normal"].font = FONT


def format_sheet(sheet: Worksheet, table: pd.DataFrame, note: str | None = None) -> None:
    """Lay out a sheet that holds ``table`` (at least one row) from cell A1: bold header, Excel table, column
    widths, note."""
    for j, column in enumerate(table.columns, start=1):
        sheet.cell(row=1, column=j, value=str(column)).font = BOLD
        sheet.column_dimensions[get_column_letter(j)].width = column_width(str(column), table[column])
    ref = f"A1:{get_column_letter(table.shape[1])}{len(table) + 1}"
    style = TableStyleInfo(name=TABLE_STYLE, showRowStripes=True, showColumnStripes=False)
    sheet.add_table(Table(displayName=table_name(sheet.title), ref=ref, tableStyleInfo=style))
    if note:
        sheet.cell(row=len(table) + 3, column=1, value=note).font = BOLD


def write_workbook(out: Path, tables: Mapping[str, pd.DataFrame], notes: Mapping[str, str] | None = None) -> Path:
    """Write one sheet per table (sheet name -> table), each laid out by ``format_sheet``."""
    notes = notes or {}
    too_long = [name for name in tables if len(name) > EXCEL_MAX_SHEET_NAME]
    if too_long:
        raise ValueError(f"sheet names longer than {EXCEL_MAX_SHEET_NAME} characters: {too_long}")  # noqa: TRY003
    empty = [name for name, table in tables.items() if table.empty]
    if empty:
        raise ValueError(f"tables without rows (an Excel table needs at least one): {empty}")  # noqa: TRY003
    # Excel compares sheet and table names without regard to case.
    names = [table_name(name).lower() for name in tables]
    if len(set(names)) != len(names):
        raise ValueError(f"two sheets would get the same Excel table name: {list(tables)}")  # noqa: TRY003
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        use_arial(xl.book)
        for name, table in tables.items():
            # The header is written by format_sheet, without pandas' centred and bordered header style.
            table.to_excel(xl, sheet_name=name, index=False, header=False, startrow=1)
            format_sheet(xl.sheets[name], table, notes.get(name))
    return out
