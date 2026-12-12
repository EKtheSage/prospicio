"""Occurrence identifiers must survive input without rounding or truncation."""

from decimal import Decimal

import pytest

from prospicio.aggregate import read_ylt


@pytest.mark.parametrize("value", ["9007199254740990.5", "7.0000000000000001", "1e-999", "inf", "NaN"])
def test_fractional_or_nonfinite_id_is_rejected_before_rounding(tmp_path, value):
    path = tmp_path / "losses.csv"
    path.write_text(f"year,event,value\n1,7,60\n1,{value},40\n")
    with pytest.raises(ValueError, match="row 2: event"):
        read_ylt(path, slot=None, occurrence="event")


def test_whole_decimal_ids_remain_exact(tmp_path):
    path = tmp_path / "losses.csv"
    path.write_text("year,event,value\n1,9007199254740990.0,60\n1,9007199254740991,40\n1,7e1,4\n1,,1\n")
    events = read_ylt(path, slot=None, occurrence="event")
    assert events.occurrence_ids(0) == [2**53 - 2, 2**53 - 1, 70, None]


def test_parquet_decimals_are_not_truncated_to_the_same_event(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "losses.parquet"
    pq.write_table(pa.table({"year": [1, 1], "event": [Decimal("7.1"), Decimal("7.5")],
                             "value": [60, 40]}), path)
    with pytest.raises(ValueError, match="row 1: event"):
        read_ylt(path, slot=None, occurrence="event")
