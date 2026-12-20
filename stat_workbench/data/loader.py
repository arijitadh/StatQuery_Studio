# loader.py
"""Input helpers for manual values, grid data and Excel workbooks."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Iterable

import pandas as pd


class DataInputError(ValueError):
    """Raised when user-provided data cannot be interpreted safely."""


def parse_number_series(raw_text: str, column_name: str = "Value") -> pd.DataFrame:
    """Parse comma, semicolon, tab or newline-separated numeric values."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise DataInputError("Enter at least one number.")

    tokens = [token.strip() for token in cleaned.replace(";", ",").replace("\t", ",").replace("\n", ",").split(",")]
    tokens = [token for token in tokens if token]
    values: list[float] = []
    invalid: list[str] = []
    for token in tokens:
        try:
            values.append(float(token))
        except ValueError:
            invalid.append(token)
    if invalid:
        preview = ", ".join(invalid[:5])
        raise DataInputError(f"Some entries are not numeric: {preview}")
    if not values:
        raise DataInputError("No numeric values were found.")
    return pd.DataFrame({column_name: values})


def dataframe_from_grid(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> pd.DataFrame:
    """Build a data frame from editable grid headers and rows, omitting empty rows."""
    names = [str(name).strip() for name in headers]
    if not names or all(not name for name in names):
        raise DataInputError("Provide at least one column heading.")
    names = [name or f"Column_{index + 1}" for index, name in enumerate(names)]
    if len(set(names)) != len(names):
        raise DataInputError("Column names must be unique.")

    records = []
    for row in rows:
        values = list(row)
        if not any(value is not None and str(value).strip() for value in values):
            continue
        records.append(values[: len(names)])
    if not records:
        raise DataInputError("Enter at least one populated data row.")
    return pd.DataFrame(records, columns=names)


def load_excel_sheet(path: str | Path, sheet_name: str | None = None) -> tuple[list[str], pd.DataFrame]:
    """Load one worksheet from an .xlsx workbook."""
    file_path = Path(path)
    if file_path.suffix.lower() != ".xlsx":
        raise DataInputError("The pilot currently supports .xlsx files only.")
    try:
        workbook = pd.ExcelFile(file_path, engine="openpyxl")
        sheets = workbook.sheet_names
        selected = sheet_name or sheets[0]
        if selected not in sheets:
            raise DataInputError(f"Worksheet '{selected}' was not found.")
        frame = pd.read_excel(workbook, sheet_name=selected, engine="openpyxl")
    except DataInputError:
        raise
    except Exception as exc:  # pragma: no cover - depends on external workbook
        raise DataInputError(f"Could not read workbook: {exc}") from exc
    if frame.empty:
        raise DataInputError("The selected worksheet contains no data.")
    frame.columns = [str(column).strip() or f"Column_{i + 1}" for i, column in enumerate(frame.columns)]
    return sheets, frame


def validate_and_prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create a safe analysis copy and return visible validation messages.

    The source DataFrame is not modified. Numeric-looking text is normalised to
    numbers; missing or non-numeric cells remain missing and are not deleted.
    """
    if frame is None or frame.empty:
        raise DataInputError("The dataset is empty.")

    prepared = frame.copy(deep=True)
    messages: list[str] = []
    duplicate_count = int(prepared.duplicated().sum())
    if duplicate_count:
        messages.append(f"{duplicate_count} duplicate row(s) detected. They have been retained.")

    for column in prepared.columns:
        original = prepared[column]
        if pd.api.types.is_object_dtype(original) or pd.api.types.is_string_dtype(original):
            stripped = original.map(lambda value: value.strip() if isinstance(value, str) else value)
            stripped = stripped.replace("", pd.NA)
            numeric = pd.to_numeric(stripped, errors="coerce")
            nonempty = stripped.notna() & (stripped.astype(str).str.strip() != "")
            if int((numeric.notna() & nonempty).sum()) > 0 and int((numeric.isna() & nonempty).sum()) == 0:
                prepared[column] = numeric
                messages.append(f"Column '{column}': numeric text was converted in the analysis copy.")
            else:
                prepared[column] = stripped
        missing = int(prepared[column].isna().sum())
        if missing:
            messages.append(f"Column '{column}': {missing} missing value(s). These rows are not automatically removed.")

    if not messages:
        messages.append("No basic data-quality issues detected.")
    return prepared, messages
