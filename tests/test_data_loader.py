# test_data_loader.py
import pandas as pd
import pytest

from stat_workbench.data.loader import DataInputError, parse_number_series, validate_and_prepare


def test_parse_number_series():
    frame = parse_number_series("1, 2, 3\n4")
    assert frame["Value"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_parse_number_series_rejects_text():
    with pytest.raises(DataInputError):
        parse_number_series("1, two, 3")


def test_validate_normalises_numeric_text_without_mutating_source():
    source = pd.DataFrame({"Value": [" 1 ", "2", "3"]})
    prepared, messages = validate_and_prepare(source)
    assert pd.api.types.is_numeric_dtype(prepared["Value"])
    assert source["Value"].tolist() == [" 1 ", "2", "3"]
    assert any("converted" in message for message in messages)


def test_sample_workbook_can_be_loaded():
    from pathlib import Path
    from stat_workbench.data.loader import load_excel_sheet

    workbook = Path(__file__).resolve().parents[1] / "sample_data" / "pilot_demo_data.xlsx"
    sheets, frame = load_excel_sheet(workbook, "Sales_OLS")
    assert "Student_Logit" in sheets
    assert len(frame) == 120
    assert {"Sales", "Advertising", "Price"}.issubset(frame.columns)
