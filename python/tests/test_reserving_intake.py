"""The intake report of a triangle (#1386, docs/design/triangle.md decision 7):
``Triangle.validate``, ``from_long_report`` and ``from_frame_report``."""

import pytest

from prospicio.reserving import Triangle

YEARS = [2020, 2020, 2020, 2021, 2021, 2022]
AGES = [12, 24, 36, 12, 24, 12]


def rows(table):
    """The findings table as a list of dicts, from a DataFrame or a dict;
    pandas holds a missing age as nan and the ages as floats."""
    if hasattr(table, "to_dict"):
        table = table.to_dict(orient="list")
    n = len(table["kind"])
    out = [{k: v[i] for k, v in table.items()} for i in range(n)]
    for f in out:
        age = f["age"]
        f["age"] = None if age is None or age != age else int(age)
    return out


def test_a_clean_triangle_has_no_findings():
    paid = [100.0, 150.0, 170.0, 110.0, 160.0, 120.0]
    incurred = [200.0, 210.0, 215.0, 190.0, 200.0, 220.0]
    tri, findings = Triangle.from_long_report(
        YEARS, AGES, {"paid": paid, "incurred": incurred}
    )
    assert rows(findings) == []
    assert rows(tri.validate()) == []
    assert tri == Triangle.from_long(YEARS, AGES, {"paid": paid, "incurred": incurred})


def test_summed_rows_and_their_columns():
    years = [2020, 2020, 2020, 2021]
    ages = [12, 24, 24, 12]
    tri, findings = Triangle.from_long_report(
        years, ages, {"paid": [100.0, 60.0, 90.0, 110.0]}
    )
    assert tri.values[0][0][0] == [100.0, 150.0]
    (f,) = rows(findings)
    assert f["column"] == "paid"
    assert f["origin"] == "2020"
    assert f["age"] == 24
    assert f["severity"] == "note"
    assert f["kind"] == "duplicate_rows"
    assert f["message"] == "2 rows summed into one cell"
    # A built triangle no longer knows its rows.
    assert rows(tri.validate()) == []


def test_each_warning_kind():
    # Auto: 2020 drops at 24 and has a hole at 36 before 48; 2021 is empty.
    # Home: paid above incurred in 2020 at 12; 2021 valued a year late.
    frame = {
        "lob": ["Auto"] * 4 + ["Auto"] + ["Home"] * 4,
        "year": [2020, 2020, 2020, 2022, 2023, 2020, 2021, 2021, 2023],
        "age": [12, 24, 48, 24, 12, 48, 36, 48, 12],
        "paid": [100.0, 90.0, 120.0, 50.0, 30.0, 40.0, 20.0, 25.0, 5.0],
        "incurred": [100.0, 100.0, 130.0, 60.0, 35.0, 30.0, 30.0, 30.0, 6.0],
    }
    tri, findings = Triangle.from_frame_report(
        frame, "year", "age", ["paid", "incurred"], keys="lob"
    )
    got = [(f["lob"], f["column"], f["origin"], f["age"], f["kind"]) for f in rows(findings)]
    assert ("Auto", "paid", "2020", 24, "negative_increment") in got
    assert ("Auto", "paid", "2020", 36, "interior_missing") in got
    assert ("Auto", "paid", "2021", None, "empty_origin") in got
    assert ("Home", "paid", "2020", 48, "paid_above_incurred") in got
    assert ("Home", "paid", "2021", 48, "valuation_after_diagonal") in got
    assert all(f["severity"] == "warning" for f in rows(findings))
    assert rows(tri.validate()) == rows(findings)


def test_named_paid_and_incurred():
    values = {"cum_paid": [10.0, 30.0], "reported": [20.0, 20.0]}
    tri = Triangle.from_long([2020, 2020], [12, 24], values)
    assert rows(tri.validate()) == []
    (f,) = rows(tri.validate(paid="cum_paid", incurred="reported"))
    assert f["kind"] == "paid_above_incurred"
    assert f["message"] == "cumulative cum_paid 30 above reported 20"
    with pytest.raises(ValueError, match="both"):
        tri.validate(paid="cum_paid")
    with pytest.raises(ValueError):
        tri.validate(paid="paid", incurred="reported")


def test_a_key_named_as_a_findings_column_is_refused():
    tri = Triangle.from_long([2020], [12], {"paid": [1.0]}, keys={"kind": ["a"]})
    with pytest.raises(ValueError, match="clashes"):
        tri.validate()


def test_incremental_report_finds_a_late_row():
    # Valued at 2021, and one row of origin 2021 at age 24, valued at 2022.
    years = [2019, 2019, 2019, 2020, 2020, 2021, 2021]
    ages = [12, 24, 36, 12, 24, 12, 24]
    paid = [90.0, 50.0, 25.0, 100.0, 50.0, 110.0, 50.0]
    tri, findings = Triangle.from_long_report(years, ages, {"paid": paid}, cumulative=False)
    got = [(f["origin"], f["age"], f["kind"]) for f in rows(findings)]
    assert got == [("2021", 24, "valuation_after_diagonal")]
    assert rows(tri.validate()) == []
