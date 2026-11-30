"""Reinsurer panels in JSON and on the P&L ledger (#1220): Panel.to_json and
Panel.from_json, Tower.to_json_with_panel and Tower.from_json_with_panel,
bit for bit on awkward floats and a driver, with and without a panel, and
the errors; and Book(panel=...) booking the reinsurance bad debt row on the
consolidated, walk and peel faces, reconciled with the panel's expected
credit loss and with Panel.apply on simulated years."""

import json
import math
import pickle
import struct

import pytest

from prospicio.aggregate import Book, Expense
from prospicio.reinsurance import Layer, Panel, Reinsurer, Tower

BAD_DEBT = "reinsurance bad debt"
FACES = ["consolidated", "walk", "peel-top-down", "peel-bottom-up"]

# Floats whose shortest decimal form is long, or that sit at the edges of
# the doubles: they come back bit for bit or not at all.
AWKWARD = {
    "probability": 0.1 + 0.2,
    "recovery": 1.0 / 3.0,
    "collateral": 5e-324,
    "correlation": 2.0 / 7.0,
}
DRIVER = [0.1 + 0.2, 1e308, -2.5e-310, 1.0 / 3.0, -0.0]


def bits(x):
    return struct.pack("<d", x)


def awkward_panel():
    a = Reinsurer("Re A", **AWKWARD)
    b = Reinsurer("Re B", 1e-300, 0.4, collateral=1.0 / 7.0)
    return (
        Panel([a, b])
        .with_line("Re A", "5x5", 1.0 / 3.0)
        .with_line("Re B", "5x5", 2.0 / 3.0)
        .with_line("Re A", "10x10", 0.1 + 0.7)
        .with_line("Re B", "10x10", 1.0 - (0.1 + 0.7))
    )


def tower():
    return Tower(
        [
            Layer("5x5", 5.0, 5.0).with_deposit_premium(2.0).with_ceding_commission(0.1),
            Layer("10x10", 10.0, 10.0).with_deposit_premium(1.0),
        ]
    )


# --- JSON -------------------------------------------------------------------


def test_panel_round_trips_bit_for_bit():
    panel = awkward_panel()
    text = panel.to_json()
    doc = json.loads(text)
    assert (doc["format"], doc["format_version"]) == ("risk_rs.panel", 1)
    assert "driver" not in doc
    first = doc["reinsurers"][0]
    for name, value in AWKWARD.items():
        assert bits(first[name]) == bits(value), name
    assert [bits(line["line"]) for line in doc["lines"]] == [
        bits(x) for x in [1.0 / 3.0, 2.0 / 3.0, 0.1 + 0.7, 1.0 - (0.1 + 0.7)]
    ]
    back = Panel.from_json(text)
    assert back.to_json() == text
    for got, want in zip(back.reinsurers, panel.reinsurers):
        for name in ["name", "probability", "recovery", "collateral", "correlation"]:
            assert getattr(got, name) == getattr(want, name), name
        assert bits(got.collateral) == bits(want.collateral)


def test_a_driver_round_trips_bit_for_bit():
    panel = awkward_panel().with_driver(DRIVER)
    text = panel.to_json()
    driver = json.loads(text)["driver"]
    assert [bits(x) for x in driver] == [bits(x) for x in DRIVER]
    assert Panel.from_json(text).to_json() == text
    # And inside a tower's document.
    doc = tower().to_json_with_panel(panel)
    _, read = Tower.from_json_with_panel(doc)
    assert read.to_json() == text


def test_panels_pickle():
    panel = awkward_panel().with_driver(DRIVER)
    back = pickle.loads(pickle.dumps(panel))
    assert isinstance(back, Panel)
    assert back.to_json() == panel.to_json()


def test_the_panel_read_back_applies_identically():
    years = tower().apply_annual([3.0, 8.0, 12.0, 17.0, 26.0, 40.0])
    panel = awkward_panel()
    back = Panel.from_json(panel.to_json())
    a, b = panel.apply(years, seed=11), back.apply(years, seed=11)
    assert a.components() == b.components()
    for key in a.components():
        assert list(a.marginal(list(key)).draws) == list(b.marginal(list(key)).draws)


def test_tower_with_panel_round_trips():
    tw, panel = tower(), awkward_panel()
    text = tw.to_json_with_panel(panel)
    doc = json.loads(text)
    assert doc["format_version"] == 11
    # The panel key holds the panel document less its format fields.
    alone = json.loads(panel.to_json())
    del alone["format"], alone["format_version"]
    assert doc["panel"] == alone
    back, read = Tower.from_json_with_panel(text)
    assert back.to_json() == tw.to_json()
    assert read is not None and read.to_json() == panel.to_json()
    # The plain reader takes the tower and skips the panel.
    assert Tower.from_json(text).to_json() == tw.to_json()
    # Writing the pair again gives the same document.
    assert back.to_json_with_panel(read) == text


def test_tower_without_panel():
    tw = tower()
    text = tw.to_json()
    doc = json.loads(text)
    assert "panel" not in doc and doc["format_version"] < 11
    back, read = Tower.from_json_with_panel(text)
    assert read is None
    assert back.to_json() == text
    # A null panel reads as none.
    doc["panel"] = None
    back, read = Tower.from_json_with_panel(json.dumps(doc))
    assert read is None and back.to_json() == text


def test_malformed_documents_are_refused():
    panel_text = awkward_panel().to_json()
    tower_text = tower().to_json()
    with pytest.raises(ValueError, match="not a JSON document"):
        Panel.from_json("{not json")
    with pytest.raises(ValueError, match="not a panel document"):
        Panel.from_json(tower_text)
    newer = json.loads(panel_text)
    newer["format_version"] = 2
    with pytest.raises(ValueError):
        Panel.from_json(json.dumps(newer))
    bad = json.loads(panel_text)
    bad["reinsurers"][0]["probability"] = 1.5
    with pytest.raises(ValueError):
        Panel.from_json(json.dumps(bad))
    unknown = json.loads(panel_text)
    unknown["lines"][0]["reinsurer"] = "Re Z"
    with pytest.raises(ValueError):
        Panel.from_json(json.dumps(unknown))
    with pytest.raises(ValueError):
        Tower.from_json_with_panel("[1, 2")
    not_object = json.loads(tower_text)
    not_object["panel"] = 3
    with pytest.raises(ValueError, match="panel must be a JSON object"):
        Tower.from_json_with_panel(json.dumps(not_object))
    broken = json.loads(tower().to_json_with_panel(awkward_panel()))
    broken["panel"]["reinsurers"][1]["recovery"] = -1.0
    with pytest.raises(ValueError):
        Tower.from_json_with_panel(json.dumps(broken))
    # The plain reader skips the panel, malformed or not.
    assert Tower.from_json(json.dumps(broken)).to_json() == tower().to_json()


# --- The P&L ledger ---------------------------------------------------------


def gross_source(n=40):
    """Equal-probability atoms of a gross annual loss reaching both layers."""
    values = [1.0 + 39.0 * (i + 0.5) / n + (i % 3) * 0.25 for i in range(n)]
    return values, [1.0 / n] * n


def placed_panel(correlation=0.0):
    return (
        Panel(
            [
                Reinsurer("Re A", 0.04, 0.4, correlation=correlation),
                Reinsurer("Re B", 0.1, 0.25, collateral=1.5, correlation=correlation),
            ]
        )
        .with_line("Re A", "5x5", 0.6)
        .with_line("Re B", "5x5", 0.4)
        .with_line("Re A", "10x10", 1.0)
    )


def book(panel=None):
    return Book("Book", 40.0, [Expense("premium", 0.1), Expense("loss", 0.05)], panel=panel)


def bad_debt_mean(ledger):
    row = ledger.row(BAD_DEBT)
    assert all(v <= 0.0 for v in row.values), "the bad debt is booked negative"
    return -row.mean()


def test_every_face_books_the_bad_debt():
    source, tw = gross_source(), tower()
    with_panel, plain = book(placed_panel(0.3)), book()
    means = []
    for face in FACES:
        got = with_panel.ledger(source, tw, face)
        without = plain.ledger(source, tw, face)
        assert BAD_DEBT in got.rows, face
        assert BAD_DEBT not in without.rows, face
        debt = bad_debt_mean(got)
        assert debt > 0.0
        means.append(debt)
        # The margin is the plain one less the bad debt.
        assert got.result.mean() == pytest.approx(without.result.mean() - debt, rel=1e-12, abs=1e-12)
    assert max(means) - min(means) <= 1e-12 * max(means)


def test_the_bad_debt_is_the_expected_credit_loss_without_a_factor():
    # Without the factor each reinsurer defaults with its own probability
    # in every year, so the row's mean is sum (1 - R) p E[(E - C)^+], the
    # exposure after collateral (E - C)^+ read from Panel.by_reinsurer on
    # the atoms' years.
    source, tw = gross_source(), tower()
    panel = placed_panel(0.0)
    by = panel.by_reinsurer(tw.apply_annual(source[0]), seed=1)
    want = 0.0
    for r in panel.reinsurers:
        exposure = list(by.marginal(["exposure", r.name]).draws)
        assert any(e > 0.0 for e in exposure)
        want += (1.0 - r.recovery) * r.probability * sum(exposure) / len(exposure)
    got = bad_debt_mean(book(panel).ledger(source, tw, "walk"))
    assert got == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("correlation", [0.0, 0.3])
def test_the_bad_debt_matches_simulated_credit_loss(correlation):
    # Panel.apply on many simulated years drawn evenly from the atoms: its
    # mean credit loss is the row's mean within a few standard errors.
    source, tw = gross_source(), tower()
    panel = placed_panel(correlation)
    reps = 4000
    years = tw.apply_annual(source[0] * reps)
    after = panel.apply(years, seed=2026)
    total = [0.0] * len(source[0]) * reps
    for layer in ["5x5", "10x10"]:
        for i, x in enumerate(after.marginal(["credit_loss", layer]).draws):
            total[i] += x
    n = len(total)
    mean = sum(total) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in total) / (n - 1) / n)
    got = bad_debt_mean(book(panel).ledger(source, tw, "consolidated"))
    assert abs(mean - got) <= 4.0 * se, (mean, got, se)


def test_panels_the_ledger_refuses():
    source, tw = gross_source(), tower()
    with pytest.raises(ValueError, match="panel needs a tower"):
        book(placed_panel()).ledger(source, None, "consolidated")
    driven = placed_panel().with_driver([float(i) for i in range(len(source[0]))])
    with pytest.raises(ValueError, match="driver"):
        book(driven).ledger(source, tw, "walk")
    stray = placed_panel().with_line("Re B", "20x20", 1.0)
    with pytest.raises(ValueError):
        book(stray).ledger(source, tw, "walk")
    occurrence = Tower([Layer("occ 2 xs 2", 2.0, 2.0).with_deposit_premium(2.0)])
    joint = ([1.0, 3.0, 6.0], [0.0, 1.0, 2.0], [0.5, 0.3, 0.2])
    with pytest.raises(ValueError, match="occurrence"):
        book(placed_panel()).occurrence_ledger(joint, occurrence)


def test_a_panel_read_from_json_books_the_same_bad_debt():
    source, tw = gross_source(), tower()
    panel = placed_panel(0.3)
    back_tower, back_panel = Tower.from_json_with_panel(tw.to_json_with_panel(panel))
    want = book(panel).ledger(source, tw, "walk")
    got = book(back_panel).ledger(source, back_tower, "walk")
    assert got.row(BAD_DEBT).values == want.row(BAD_DEBT).values
    assert got.result.mean() == want.result.mean()
