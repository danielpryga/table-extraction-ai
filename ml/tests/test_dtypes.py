from datetime import date

import pytest

from ml.reconstruction.dtypes import annotate_types, classify_value, parse_number
from ml.tests.helpers import make_table
from ml.types import DataType


@pytest.mark.parametrize(
    ("text", "lang", "dtype", "value"),
    [
        ("1234", None, DataType.INTEGER, 1234),
        ("1,234", "en", DataType.INTEGER, 1234),
        ("1 234,56", "pl", DataType.DECIMAL, 1234.56),
        ("1,234.56", "en", DataType.DECIMAL, 1234.56),
        ("1.234,56", "pl", DataType.DECIMAL, 1234.56),
        ("12,5", "pl", DataType.DECIMAL, 12.5),
        ("(45.10)", "en", DataType.DECIMAL, -45.10),
        ("−7", None, DataType.INTEGER, -7),
        ("12,5%", "pl", DataType.PERCENTAGE, 0.125),
        ("$1,299.00", "en", DataType.CURRENCY, 1299.0),
        ("1 299,00 zł", "pl", DataType.CURRENCY, 1299.0),
        ("€ 10.50", "en", DataType.CURRENCY, 10.5),
        ("2024-03-15", None, DataType.DATE, date(2024, 3, 15)),
        ("15.03.2024", "pl", DataType.DATE, date(2024, 3, 15)),
        ("25/12/2024", None, DataType.DATE, date(2024, 12, 25)),
        ("12/25/2024", None, DataType.DATE, date(2024, 12, 25)),
        ("15 marca 2024", "pl", DataType.DATE, date(2024, 3, 15)),
        ("March 15, 2024", "en", DataType.DATE, date(2024, 3, 15)),
        ("", None, DataType.EMPTY, None),
        ("Revenue", None, DataType.TEXT, "Revenue"),
    ],
)
def test_classify_value(text, lang, dtype, value):
    p = classify_value(text, lang)
    assert p.dtype is dtype
    assert p.value == pytest.approx(value) if isinstance(value, float) else p.value == value


def test_ambiguous_date_is_flagged_not_guessed():
    p = classify_value("03/04/2024")
    assert p.dtype is DataType.DATE and p.ambiguous and p.value is None


@pytest.mark.parametrize("text", ["00123", "1-2", "12 34", "1,2,3", "abc1", "2024-13-45"])
def test_non_numbers_stay_text(text):
    assert classify_value(text).dtype is DataType.TEXT


def test_currency_code_is_reported():
    assert classify_value("1 000,00 PLN", "pl").currency == "PLN"
    assert classify_value("$5").currency == "USD"


def test_parse_number_rejects_garbage():
    assert parse_number("1.2.3") is None
    assert parse_number("12,34,56") is None


def test_column_type_inference_flags_outliers():
    t = make_table(
        [["Item", "Qty"], ["a", "10"], ["b", "20"], ["c", "30"], ["d", "40"], ["e", "n/a"]]
    )
    types = annotate_types(t)
    # 4/5 numeric = 0.8 share -> column is integer and 'n/a' is flagged, never coerced
    assert types[1] is DataType.INTEGER
    bad = next(c for c in t.cells if c.text == "n/a")
    assert bad.needs_review and "does not match column type" in bad.review_reasons[0]


def test_ambiguous_date_cell_gets_review_flag():
    t = make_table([["Date"], ["03/04/2024"]])
    annotate_types(t)
    assert t.cells[1].needs_review
