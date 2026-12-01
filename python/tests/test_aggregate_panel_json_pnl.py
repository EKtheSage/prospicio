"""Reinsurer panels in JSON and on the P&L ledger (#1220): Panel.to_json and
Panel.from_json, Tower.to_json_with_panel and Tower.from_json_with_panel,
bit for bit on awkward floats and a driver, with and without a panel (a
"panel": null reading as none), and the errors; and Book(panel=...) booking
its bad debt as Rust does since #1226: one reinsurance bad debt row on the
consolidated face and a <cover> bad debt leg per placed cover on a walk or a
peel, the legs summing to the row atom by atom, reconciled with the panel's
expected credit loss and with Panel.apply on simulated years; and the
occurrence ledger and the stitched occurrence peel with a panel, what they
take and what they refuse."""

import json
import math
import pickle
import struct

import pytest

from prospicio.aggregate import Book, Expense, occurrence_source
from prospicio.distributions import Grid, Poisson
from prospicio.reinsurance import Layer, LossSensitivePremium, Panel, Reinsurer, Tower

BAD_DEBT = "reinsurance bad debt"
FACES = ["consolidated", "walk", "peel-top-down", "peel-bottom-up"]
COVERS = ["5x5", "10x10"]


def face_covers(face):
    """The covers a face books a bad debt leg for: a walk walks the tower's
    one stage as one cover named after its first layer, a peel peels each
    layer."""
    return COVERS[:1] if face == "walk" else COVERS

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


def test_a_null_panel_reads_as_none():
    # "panel": null in a document of format version 11 is no panel; a
    # "panel" that is neither an object nor null is refused.
    tw = tower()
    doc = json.loads(tw.to_json_with_panel(awkward_panel()))
    doc["panel"] = None
    back, read = Tower.from_json_with_panel(json.dumps(doc))
    assert read is None
    assert back.to_json() == tw.to_json()
    for value in [3, "panel", [1, 2], True]:
        doc["panel"] = value
        with pytest.raises(ValueError, match="panel must be a JSON object, or null for none"):
            Tower.from_json_with_panel(json.dumps(doc))


def test_malformed_documents_are_refused():
    panel_text = awkward_panel().to_json()
    tower_text = tower().to_json()
    with pytest.raises(ValueError, match="not a JSON document"):
        Panel.from_json("{not json")
    with pytest.raises(ValueError, match="not a panel document"):
        Panel.from_json(tower_text)
    newer = json.loads(panel_text)
    newer["format_version"] = 4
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


def book(panel=None, **kw):
    return Book("Book", 40.0, [Expense("premium", 0.1), Expense("loss", 0.05)], panel=panel, **kw)


def debt_rows(ledger):
    """The ledger's bad debt rows, in sheet order."""
    return [r for r in ledger.rows if r.endswith(" bad debt")]


def bad_debt_mean(ledger):
    """The total bad debt, positive: the sum of the rows booked negative."""
    total = 0.0
    for label in debt_rows(ledger):
        row = ledger.row(label)
        assert all(v <= 0.0 for v in row.values), f"{label} is booked negative"
        total -= row.mean()
    return total


def scenario_columns(sheet):
    return [k for k in sheet if k[0] == "k" and k[1:].isdigit()]


def test_every_face_books_the_bad_debt():
    # One reinsurance bad debt row on the consolidated face; on a walk or a
    # peel a <cover> bad debt leg in each placed cover's own group: the
    # walk's one stage, each layer on a peel.
    source, tw = gross_source(), tower()
    with_panel, plain = book(placed_panel(0.3)), book()
    means = []
    for face in FACES:
        got = with_panel.ledger(source, tw, face)
        without = plain.ledger(source, tw, face)
        if face == "consolidated":
            assert debt_rows(got) == [BAD_DEBT]
        else:
            covers = face_covers(face)
            assert sorted(debt_rows(got)) == sorted(f"{c} bad debt" for c in covers), face
            legs = got.legs()
            for cover in covers:
                at = legs["label"].index(f"{cover} bad debt")
                assert legs["step"][at] == cover, (face, cover)
        assert debt_rows(without) == [], face
        debt = bad_debt_mean(got)
        assert debt > 0.0
        means.append(debt)
        # The margin is the plain one less the bad debt.
        assert got.result.mean() == pytest.approx(without.result.mean() - debt, rel=1e-12, abs=1e-12)
    assert max(means) - min(means) <= 1e-12 * max(means)


@pytest.mark.parametrize("correlation", [0.0, 0.3])
def test_the_legs_sum_to_the_consolidated_row_atom_by_atom(correlation):
    # Each scenario column is the rows' values at the atoms where the result
    # sits at a quantile: there the legs of a walk or a peel sum to the
    # consolidated row.
    source, tw = gross_source(), tower()
    with_panel = book(placed_panel(correlation))
    consolidated = with_panel.ledger(source, tw, "consolidated").sheet()
    want = consolidated["row"].index(BAD_DEBT)
    columns = scenario_columns(consolidated)
    assert len(columns) == 9
    for face in FACES[1:]:
        sheet = with_panel.ledger(source, tw, face).sheet()
        at = [sheet["row"].index(f"{c} bad debt") for c in face_covers(face)]
        for k in columns:
            total = sum(sheet[k][i] for i in at)
            assert total == pytest.approx(consolidated[k][want], rel=1e-12, abs=1e-12), (face, k)
    # And on each atom alone.
    for x in source[0]:
        one = ([x], [1.0])
        want = with_panel.ledger(one, tw, "consolidated").row(BAD_DEBT).mean()
        for face in FACES[1:]:
            got = with_panel.ledger(one, tw, face)
            total = sum(got.row(leg).mean() for leg in debt_rows(got))
            assert total == pytest.approx(want, rel=1e-12, abs=1e-14), (face, x)


def test_the_bad_debt_is_the_expected_credit_loss_without_a_factor():
    # Without the factor each reinsurer defaults with its own probability
    # in every year, so the bad debt's mean is sum (1 - R) p E[(E - C)^+],
    # the exposure after collateral (E - C)^+ read from Panel.by_reinsurer
    # on the atoms' years.
    source, tw = gross_source(), tower()
    panel = placed_panel(0.0)
    by = panel.by_reinsurer(tw.apply_annual(source[0]), seed=1)
    want = 0.0
    for r in panel.reinsurers:
        exposure = list(by.marginal(["exposure", r.name]).draws)
        assert any(e > 0.0 for e in exposure)
        want += (1.0 - r.recovery) * r.probability * sum(exposure) / len(exposure)
    for face in FACES:
        got = bad_debt_mean(book(panel).ledger(source, tw, face))
        assert got == pytest.approx(want, rel=1e-12), face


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
    for layer in COVERS:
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
    with pytest.raises(ValueError, match="20x20"):
        book(stray).ledger(source, tw, "walk")


def test_a_panel_read_from_json_books_the_same_bad_debt():
    source, tw = gross_source(), tower()
    panel = placed_panel(0.3)
    back_tower, back_panel = Tower.from_json_with_panel(tw.to_json_with_panel(panel))
    for face in FACES:
        want = book(panel).ledger(source, tw, face)
        got = book(back_panel).ledger(source, back_tower, face)
        assert debt_rows(got) == debt_rows(want)
        for label in debt_rows(want):
            assert got.row(label).values == want.row(label).values, (face, label)
        assert got.result.mean() == want.result.mean()


# --- Occurrence covers ------------------------------------------------------


def excess_tier():
    """Two excess occurrence layers, each bought for a premium."""
    return Tower(
        [
            Layer("O1", 5.0, 5.0).with_deposit_premium(1.0),
            Layer("O2", 10.0, 10.0).with_deposit_premium(0.5),
        ]
    )


def share_tier():
    """Two quota-share occurrence layers: each cedes a fixed share of a claim."""
    return Tower(
        [
            Layer.quota_share("O1", 0.3).with_deposit_premium(1.0),
            Layer.quota_share("O2", 0.2).with_deposit_premium(0.5),
        ]
    )


def tier_panel(s1, s2, probability=0.1, recovery=0.4):
    """R writes s1 of O1 and s2 of O2; S, which never defaults, the rest."""
    return (
        Panel([Reinsurer("R", probability, recovery), Reinsurer("S", 0.0, 0.0)])
        .with_line("R", "O1", s1)
        .with_line("R", "O2", s2)
        .with_line("S", "O1", 1.0 - s1)
        .with_line("S", "O2", 1.0 - s2)
    )


def claim_severity():
    probs = [0.0] + [0.85**k for k in range(1, 31)]
    total = sum(probs)
    return Grid(1.0, [p / total for p in probs])


POINTS = 512


def test_the_occurrence_ledger_takes_the_same_line_on_every_layer():
    # The joint source carries the tier's total cession c: R writes half of
    # each layer, so half of c, and its bad debt is p (1 - R) c / 2 at each
    # atom.
    joint = ([10.0, 40.0], [0.0, 20.0], [0.5, 0.5])
    tier = excess_tier()
    even = book(tier_panel(0.5, 0.5))
    want = 0.1 * (1.0 - 0.4) * 0.5 * (0.5 * 0.0 + 0.5 * 20.0)
    consolidated = even.occurrence_ledger(joint, tier)
    assert debt_rows(consolidated) == [BAD_DEBT]
    assert bad_debt_mean(consolidated) == pytest.approx(want, rel=1e-12)
    walk = even.occurrence_ledger(joint, tier, face="walk")
    # The tier is one group, named after its first layer.
    assert debt_rows(walk) == ["O1 bad debt"]
    assert bad_debt_mean(walk) == pytest.approx(want, rel=1e-12)
    plain = book().occurrence_ledger(joint, tier, face="walk")
    assert walk.result.mean() == pytest.approx(plain.result.mean() - want, rel=1e-12)
    assert consolidated.result.mean() == pytest.approx(walk.result.mean(), rel=1e-12)
    # Lines that differ across the tier are refused, on every face.
    uneven = book(tier_panel(0.5, 0.3))
    for face in ["consolidated", "walk"]:
        with pytest.raises(ValueError, match="same on every occurrence layer"):
            uneven.occurrence_ledger(joint, tier, face=face)


def test_the_occurrence_ledger_refuses_a_retro_book_with_a_panel():
    joint = ([10.0, 40.0], [0.0, 20.0], [0.5, 0.5])
    retro = book(tier_panel(0.5, 0.5), retro=LossSensitivePremium(2.0, 1.1, minimum=3.0, maximum=60.0))
    with pytest.raises(ValueError, match="retrospectively rated"):
        retro.occurrence_ledger(joint, excess_tier(), face="walk")


def test_the_stitched_peel_books_a_linear_bad_debt():
    frequency, severity, tier = Poisson(2.0), claim_severity(), share_tier()
    panel = tier_panel(0.6, 0.3, probability=0.2)
    without = book().occurrence_peel(frequency, severity, tier, points=POINTS)
    for face in ["peel-top-down", "peel-bottom-up"]:
        got = book(panel).occurrence_peel(frequency, severity, tier, face=face, points=POINTS)
        assert got.is_stitched
        assert sorted(debt_rows(got)) == ["O1 bad debt", "O2 bad debt"], face
        debt = 0.0
        for layer, line in [("O1", 0.6), ("O2", 0.3)]:
            # Each leg is beta = s p (1 - R) times its layer's recovery.
            beta = line * 0.2 * (1.0 - 0.4)
            recovery = got.row(f"{layer} recovery").mean()
            leg = got.row(f"{layer} bad debt").mean()
            assert recovery > 0.0
            assert leg == pytest.approx(-beta * recovery, rel=1e-12, abs=1e-12), (face, layer)
            debt -= leg
        assert got.result.mean() == pytest.approx(without.result.mean() - debt, rel=1e-9)
    # Even lines: the occurrence ledger over the joint source books the same
    # mean.
    even = tier_panel(0.5, 0.5, probability=0.2)
    peel = book(even).occurrence_peel(frequency, severity, tier, points=POINTS)
    stitched = bad_debt_mean(peel)
    joint, _ = occurrence_source(frequency, severity, tier, (POINTS, POINTS))
    walk = book(even).occurrence_ledger(joint, tier, face="walk")
    assert bad_debt_mean(walk) == pytest.approx(stitched, rel=1e-6)


def test_the_stitched_peel_books_an_aggregate_layer_behind_an_excess_tier():
    frequency, severity = Poisson(2.0), claim_severity()
    aggregate = Tower([Layer("A", 15.0, 10.0).with_deposit_premium(1.0)])
    on_a = Panel([Reinsurer("R", 0.2, 0.4)]).with_line("R", "A", 1.0)
    got = book(on_a).occurrence_peel(frequency, severity, excess_tier(), aggregate, points=POINTS)
    assert debt_rows(got) == ["A bad debt"]
    recovery = got.row("A recovery").mean()
    assert recovery > 0.0
    assert got.row("A bad debt").mean() == pytest.approx(-0.2 * 0.6 * recovery, rel=1e-12, abs=1e-12)


def test_the_stitched_peel_refuses_a_bad_debt_it_cannot_book_exactly():
    frequency, severity = Poisson(2.0), claim_severity()

    def on_o1(collateral=0.0, correlation=0.0):
        r = Reinsurer("R", 0.2, 0.4, collateral=collateral, correlation=correlation)
        return Panel([r]).with_line("R", "O1", 1.0)

    def peel(panel, tier, aggregate=None, **kw):
        return book(panel, **kw).occurrence_peel(frequency, severity, tier, aggregate, points=POINTS)

    assert peel(on_o1(), share_tier()).is_stitched
    for nonlinear in [on_o1(collateral=1.0), on_o1(correlation=0.3)]:
        with pytest.raises(ValueError, match="collateral or a correlation.*occurrence_ledger"):
            peel(nonlinear, share_tier())
    # Bad debt on an excess occurrence layer.
    with pytest.raises(ValueError, match="fixed share of each claim.*occurrence_ledger"):
        peel(on_o1(), excess_tier())
    # Occurrence lines in front of an aggregate tower.
    aggregate = Tower([Layer("A", 15.0, 10.0).with_deposit_premium(1.0)])
    with pytest.raises(ValueError, match="running nets.*occurrence_ledger"):
        peel(on_o1(), share_tier(), aggregate)
    # A retro book buys no cover, with a panel or without.
    retro = LossSensitivePremium(2.0, 1.1, minimum=3.0, maximum=60.0)
    with pytest.raises(ValueError, match="retrospectively rated"):
        peel(on_o1(), share_tier(), retro=retro)
