"""Short-rate cancellations and audit adjustments in the earned exposure
table (#1219): the hand-computed numbers of the library crate's validation
tests, through the Python binding."""

import datetime as dt
import math

import pytest

from prospicio.pricing import (
    ShortRate,
    ShortRateTable,
    calendar_windows,
    earned_exposure,
    in_force,
)

YEARS_2023_24 = calendar_windows(2023, 2024)


def annual(**kwargs):
    """3,650 for 2023, cancelled on 1 July: 181 days elapsed, 184 unearned,
    so 1,810 earned pro rata and 1,840 unearned pro rata."""
    return earned_exposure(
        ["2023-01-01"], ["2024-01-01"], [3650.0], YEARS_2023_24, cancellation=["2023-07-01"], **kwargs
    )


def test_a_short_rate_table_reads_its_knots():
    table = ShortRateTable([(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)])
    assert table.knots == [(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)]
    assert table.earned_share(0.25) == pytest.approx(0.35, abs=1e-15)
    assert table.earned_share(0.0) == 0.1 and table.earned_share(1.0) == 1.0
    # Clamped to the term.
    assert table.earned_share(-3.0) == 0.1 and table.earned_share(7.0) == 1.0
    assert "ShortRateTable" in repr(table)


def test_the_share_kept_by_a_penalty_and_by_a_table():
    assert ShortRate.penalty(0.1).retained_share(0.3) == 0.1
    assert ShortRate.penalty(0.0).retained_share(0.9) == 0.0
    # 40% earned when 25% of the term has run keeps a fifth of the 75% unearned.
    table = ShortRateTable([(0.0, 0.1), (0.25, 0.4), (1.0, 1.0)])
    rate = ShortRate.table(table)
    assert rate.retained_share(0.25) == pytest.approx(0.2, abs=1e-15)
    assert rate.retained_share(1.0) == 0.0
    # A table at or under pro rata keeps nothing.
    flat = ShortRate.table(ShortRateTable([(0.0, 0.0), (1.0, 1.0)]))
    assert flat.retained_share(0.4) == 0.0
    with pytest.raises(ValueError, match="finite"):
        rate.retained_share(math.nan)


def test_a_short_rate_says_what_it_is():
    penalty = ShortRate.penalty(0.25)
    assert (penalty.kind, penalty.value) == ("penalty", 0.25)
    table = ShortRateTable([(0.0, 0.1), (1.0, 1.0)])
    rate = ShortRate.table(table)
    assert rate.kind == "table" and rate.value.knots == table.knots
    assert "penalty(0.25)" in repr(penalty) and "ShortRate.table" in repr(rate)


@pytest.mark.parametrize("share", [-0.1, 1.5, math.nan, math.inf])
def test_a_penalty_outside_zero_to_one_is_refused(share):
    with pytest.raises(ValueError, match="penalty"):
        ShortRate.penalty(share)
    with pytest.raises(ValueError, match="penalty"):
        annual(short_rate=[share])


@pytest.mark.parametrize(
    "knots, message",
    [
        ([(0.0, 0.5), (0.5, 0.4), (1.0, 1.0)], "decrease"),
        ([(0.0, 0.0), (0.5, 0.3), (1.0, 1.0)], "less than pro rata"),
        ([(0.0, 0.1)], "at least two knots"),
        ([(0.1, 0.2), (1.0, 1.0)], "not 0"),
        ([(0.0, 0.0), (1.0, 0.9)], r"not \(1, 1\)"),
        ([(0.0, 0.1), (0.5, 0.6), (0.5, 0.7), (1.0, 1.0)], "do not increase"),
        ([(0.0, 0.1), (0.5, 1.2), (1.0, 1.0)], "outside"),
        ([(0.0, math.nan), (1.0, 1.0)], "outside"),
    ],
)
def test_an_invalid_short_rate_table_is_refused(knots, message):
    with pytest.raises(ValueError, match=message):
        ShortRateTable(knots)


def test_a_ten_percent_penalty_keeps_a_tenth_of_the_unearned():
    t = annual(short_rate=[0.1])
    # Written 3,650 less a return of 90% of 1,840; earned 1,810 plus 184 kept.
    assert t["written"][0] == pytest.approx(1994.0, abs=1e-12)
    assert t["earned"][0] == pytest.approx(1994.0, abs=1e-12)
    assert t["unearned"][0] == pytest.approx(0.0, abs=1e-9)
    assert t["in_force"] == [0.0, 0.0]
    assert (t["written"][1], t["earned"][1]) == (0.0, 0.0)
    # The same short rate as an object.
    same = annual(short_rate=[ShortRate.penalty(0.1)])
    assert same == t
    by_policy = earned_exposure(
        ["2023-01-01"],
        ["2024-01-01"],
        [3650.0],
        YEARS_2023_24,
        kind="policy",
        cancellation=["2023-07-01"],
        short_rate=[0.1],
    )
    assert by_policy["written"][0] == pytest.approx(1994.0, abs=1e-12)
    assert by_policy["earned"][0] == pytest.approx(1994.0, abs=1e-12)


def test_a_penalty_of_one_returns_nothing():
    t = annual(short_rate=[1.0])
    assert t["written"][0] == pytest.approx(3650.0, abs=1e-12)
    assert t["earned"][0] == pytest.approx(3650.0, abs=1e-12)
    assert t["unearned"][0] == pytest.approx(0.0, abs=1e-9)


def test_a_penalty_of_zero_is_the_pro_rata_cancellation_bit_for_bit():
    pro_rata = annual()
    assert pro_rata["written"][0] == pytest.approx(1810.0, abs=1e-12)
    for rate in [[0.0], [ShortRate.penalty(0.0)], [None]]:
        for method in ["daily", "half_month", "twenty_fourths"]:
            expected = earned_exposure(
                ["2023-01-01"],
                ["2024-01-01"],
                [3650.0],
                YEARS_2023_24,
                method=method,
                cancellation=["2023-07-01"],
            )
            got = annual(method=method, short_rate=rate)
            assert got == expected, (rate, method)


def test_a_custom_table_reads_the_short_rate_share_of_the_term():
    # Earned share 0.1 + t up to half the term: at t = 181/365 the insurer
    # earns 3,650 * (t + 0.1), the pro-rata 1,810 plus 365.
    table = ShortRateTable([(0.0, 0.1), (0.5, 0.6), (1.0, 1.0)])
    for rate in [table, ShortRate.table(table)]:
        t = annual(short_rate=[rate])
        assert t["written"][0] == pytest.approx(2175.0, abs=1e-9)
        assert t["earned"][0] == pytest.approx(2175.0, abs=1e-9)
        assert t["unearned"][0] == pytest.approx(0.0, abs=1e-9)
    # A table that never earns more than pro rata is the pro-rata cancellation.
    flat = ShortRateTable([(0.0, 0.0), (1.0, 1.0)])
    assert annual(short_rate=[flat]) == annual()


def test_an_endorsed_policy_cancelled_short_rate_in_the_next_year():
    # 400 for the year from 1 July 2023 (366 days, over 29 February 2024),
    # 800 from 1 October, cancelled on 1 March 2024 with a 10% penalty.
    t = earned_exposure(
        ["2023-07-01"],
        ["2024-07-01"],
        [400.0],
        YEARS_2023_24,
        changes=[(0, "2023-10-01", 800.0)],
        cancellation=["2024-03-01"],
        short_rate=[0.1],
    )
    unearned = 800.0 * 122.0 / 366.0  # 1 March to 1 July
    written_2023 = 400.0 + 400.0 * 274.0 / 366.0
    earned_2023 = (400.0 * 92.0 + 800.0 * 92.0) / 366.0
    assert t["written"][0] == pytest.approx(written_2023, abs=1e-10)
    assert t["earned"][0] == pytest.approx(earned_2023, abs=1e-10)
    assert t["unearned"][0] == pytest.approx(written_2023 - earned_2023, abs=1e-10)
    # 2024 writes the short-rate return, negative, on 29 February, and earns
    # January and February pro rata plus the penalty.
    assert t["written"][1] == pytest.approx(-0.9 * unearned, abs=1e-10)
    assert t["earned"][1] == pytest.approx(800.0 * 60.0 / 366.0 + 0.1 * unearned, abs=1e-10)
    assert t["unearned"][1] == pytest.approx(0.0, abs=1e-9)
    assert t["in_force"][1] == 0.0


def test_a_book_mixes_short_rate_and_pro_rata_cancellations():
    effective = ["2023-01-01", "2023-01-01", "2023-01-01"]
    expiration = ["2024-01-01"] * 3
    t = earned_exposure(
        effective,
        expiration,
        [3650.0] * 3,
        YEARS_2023_24,
        label=["pro rata", "penalty", "never"],
        cancellation=["2023-07-01", "2023-07-01", None],
        short_rate=[None, 0.1, None],
    )
    rows = dict(zip(zip(t["label"], t["from"]), t["written"]))
    assert rows[("pro rata", "2023-01-01")] == pytest.approx(1810.0, abs=1e-12)
    assert rows[("penalty", "2023-01-01")] == pytest.approx(1994.0, abs=1e-12)
    assert rows[("never", "2023-01-01")] == pytest.approx(3650.0, abs=1e-12)


def test_short_rate_errors_name_the_policy():
    args = (["2023-01-01", "2023-01-01"], ["2024-01-01"] * 2, [10.0, 10.0], YEARS_2023_24)
    with pytest.raises(ValueError, match="policy 2: a short rate needs a cancellation date"):
        earned_exposure(*args, cancellation=["2023-07-01", None], short_rate=[None, 0.1])
    with pytest.raises(ValueError, match="short_rate has 1 entries for 2 policies"):
        earned_exposure(*args, cancellation=["2023-07-01", "2023-07-01"], short_rate=[0.1])
    with pytest.raises(ValueError, match="policy 2"):
        # A cancellation after the expiration.
        earned_exposure(*args, cancellation=["2023-07-01", "2024-02-01"], short_rate=[0.1, 0.1])
    with pytest.raises(ValueError, match="a short rate must be"):
        earned_exposure(*args, cancellation=["2023-07-01", None], short_rate=["ten percent", None])


def test_in_force_is_unchanged_by_the_kind_of_cancellation():
    assert in_force(["2023-01-01"], ["2024-01-01"], [3650.0], "2023-06-30", cancellation=["2023-07-01"]) == 3650.0
    assert in_force(["2023-01-01"], ["2024-01-01"], [3650.0], "2023-07-01", cancellation=["2023-07-01"]) == 0.0


def audited_book():
    """A deposit premium of 1,000 for 2023 audited twice, +150 on 15 March
    2024 and -80 on 31 January 2024."""
    return dict(
        effective=["2023-01-01"],
        expiration=["2024-01-01"],
        amount=[1000.0],
        windows=calendar_windows(2023, 2025),
        audits=[(0, "2024-03-15", 150.0), (0, "2024-01-31", -80.0)],
    )


def run(book, **kwargs):
    return earned_exposure(
        book["effective"], book["expiration"], book["amount"], book["windows"], audits=book["audits"], **kwargs
    )


@pytest.mark.parametrize("method", ["daily", "half_month"])
def test_audits_are_written_and_earned_on_their_dates(method):
    book = audited_book()
    t = run(book, method=method)
    assert t["written"][0] == pytest.approx(1000.0, abs=1e-12)
    assert t["earned"][0] == pytest.approx(1000.0, abs=1e-9)
    assert t["unearned"][0] == pytest.approx(0.0, abs=1e-9)
    # Both audits fall in 2024: never unearned, never in force.
    assert t["written"][1] == pytest.approx(70.0, abs=1e-12)
    assert t["earned"][1] == pytest.approx(70.0, abs=1e-12)
    assert t["unearned"][1] == pytest.approx(0.0, abs=1e-9)
    assert t["in_force"][1] == 0.0
    assert (t["written"][2], t["earned"][2]) == (0.0, 0.0)


def test_audits_on_both_sides_of_the_valuation_date():
    book = audited_book()
    # As of 1 March 2024 only the January audit is known.
    t = run(book, valuation="2024-03-01")
    assert t["written"][1] == pytest.approx(-80.0, abs=1e-12)
    assert t["earned"][1] == pytest.approx(-80.0, abs=1e-12)
    # A policy period holds every audit once booked, and with the valuation
    # date before them, only those booked by then.
    assert run(book, kind="policy")["written"][0] == pytest.approx(1070.0, abs=1e-12)
    assert run(book, kind="policy")["earned"][0] == pytest.approx(1070.0, abs=1e-9)
    by = run(book, kind="policy", valuation="2024-03-01")
    assert by["written"][0] == pytest.approx(920.0, abs=1e-12)
    assert by["earned"][0] == pytest.approx(920.0, abs=1e-9)
    assert by["unearned"][0] == pytest.approx(0.0, abs=1e-9)
    # Before every audit, and partway through the term.
    before = run(book, kind="policy", valuation="2023-07-01")
    assert before["written"][0] == pytest.approx(1000.0, abs=1e-12)
    assert before["earned"][0] == pytest.approx(1000.0 * 181.0 / 365.0, abs=1e-9)
    assert before["unearned"][0] == pytest.approx(1000.0 * 184.0 / 365.0, abs=1e-9)
    # Audits are the same date objects as the other dates take.
    book["audits"] = [(0, dt.date(2024, 3, 15), 150.0), (0, dt.datetime(2024, 1, 31, 9, 30), -80.0)]
    assert run(book, kind="policy")["written"][0] == pytest.approx(1070.0, abs=1e-12)


def test_an_audit_of_a_short_rate_cancelled_policy():
    # 2,000 for the year from 1 April 2023, cancelled on 1 October with a 10%
    # penalty, audited by +40 on 31 December.
    t = earned_exposure(
        ["2023-04-01"],
        ["2024-04-01"],
        [2000.0],
        YEARS_2023_24,
        kind="policy",
        cancellation=["2023-10-01"],
        short_rate=[0.1],
        audits=[(0, "2023-12-31", 40.0)],
    )
    elapsed, unearned = 183.0, 366.0 - 183.0  # days to 1 October, and after it
    pro_rata_unearned = 2000.0 * unearned / 366.0
    kept = 2000.0 - 0.9 * pro_rata_unearned
    assert t["written"][0] == pytest.approx(kept + 40.0, abs=1e-9)
    assert t["earned"][0] == pytest.approx(kept + 40.0, abs=1e-9)
    assert elapsed + unearned == 366.0


def test_bad_audits_are_refused():
    book = audited_book()
    with pytest.raises(ValueError, match="before the effective date"):
        run({**book, "audits": [(0, "2022-12-31", 10.0)]})
    with pytest.raises(ValueError, match="finite"):
        run({**book, "audits": [(0, "2024-03-15", math.nan)]})
    with pytest.raises(ValueError, match="finite"):
        run({**book, "audits": [(0, "2024-03-15", math.inf)]})
    # The index counts from 0, as Python's do, and the message repeats it.
    with pytest.raises(ValueError, match=r"an audit names policy 1 \(counting from 0\), and there are 1"):
        run({**book, "audits": [(1, "2024-03-15", 10.0)]})
    big = 2**64 - 1
    with pytest.raises(ValueError, match=f"an audit names policy {big} "):
        run({**book, "audits": [(big, "2024-03-15", 10.0)]})
    with pytest.raises(ValueError, match="date"):
        run({**book, "audits": [(0, "not a date", 10.0)]})
