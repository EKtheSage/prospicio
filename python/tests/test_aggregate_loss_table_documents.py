"""Saved documents of event loss tables and year loss tables (#1319):
``EventLossTable.to_json``, ``UnitEventLossTables.to_json`` and
``ylt_to_json``, each read back to an equal table, numbers bit for bit, the
twin of R/prospicio/tests/test-aggregate-loss-table-documents.R."""

import json
import struct

import pytest

from prospicio.aggregate import (
    EventLossTable,
    EventSet,
    UnitEventLossTables,
    ylt_from_json,
    ylt_to_json,
)


def bits(xs):
    return [struct.pack("<d", x) for x in xs]


def elt():
    return EventLossTable(
        [0.1 + 0.2, 0.05], [800.0 / 3.0, 200.0], [200.0 / 7.0, 0.0], [100.0, 0.0], [2000.0, 500.0]
    )


def test_an_event_loss_table_round_trips_bit_for_bit():
    t = elt()
    text = t.to_json()
    doc = json.loads(text)
    assert doc["format"] == "risk_rs.event_loss_table"
    assert doc["format_version"] == 1
    assert bits(doc["rates"]) == bits([0.1 + 0.2, 0.05])
    assert bits(doc["sd_independent"]) == bits([200.0 / 7.0, 0.0])
    back = EventLossTable.from_json(text)
    assert back.to_json() == text
    assert back.expected_annual_loss == t.expected_annual_loss
    assert back.oep(150.0) == t.oep(150.0)


def test_unit_tables_round_trip_with_their_events():
    t = UnitEventLossTables(
        ["1", "2", "1", "3"],
        ["A", "A", "B", "B"],
        [0.01, 0.05, 0.01, 0.02],
        [800.0, 200.0, 300.0, 100.0],
        [200.0, 0.0, 50.0, 30.0],
        [100.0, 0.0, 40.0, 0.0],
        [2000.0, 500.0, 1000.0, 400.0],
    )
    back = UnitEventLossTables.from_json(t.to_json())
    assert back.to_json() == t.to_json()
    assert (back.units, back.events, back.shared_events) == (["A", "B"], ["1", "2", "3"], 1)
    assert back.rolled().to_json() == t.rolled().to_json()


def test_a_year_loss_table_round_trips_with_every_part():
    labels = {"peril": ["wind", "quake", "wind"], "class": ["a", "b", "a"]}
    text = ylt_to_json(
        [2, 1, 2],
        [5.0, 0.1 + 0.2, 7.0],
        slots=[9, 1, 2**53 + 1],
        times=[0.5, 0.25, 1.0 / 3.0],
        labels=labels,
        n_years=10,
        source_hash="blake3:abc",
    )
    ylt = ylt_from_json(text)
    assert ylt["years"] == [2, 1, 2]
    assert bits(ylt["losses"]) == bits([5.0, 0.1 + 0.2, 7.0])
    assert ylt["slots"] == [9, 1, 2**53 + 1]
    assert bits(ylt["times"]) == bits([0.5, 0.25, 1.0 / 3.0])
    assert list(ylt["labels"]) == ["peril", "class"]
    assert ylt["labels"] == labels
    assert (ylt["n_years"], ylt["source_hash"]) == (10, "blake3:abc")
    assert ylt_to_json(**ylt) == text
    # The arguments expand as EventSet.from_ylt's, the source hash with them.
    events = EventSet.from_ylt(**ylt, n_sims=10)
    assert events == EventSet.from_ylt(
        [2, 1, 2],
        [5.0, 0.1 + 0.2, 7.0],
        slots=[9, 1, 2**53 + 1],
        times=[0.5, 0.25, 1.0 / 3.0],
        labels=labels,
        n_years=10,
        source_hash="blake3:abc",
        n_sims=10,
    )


def test_a_year_loss_table_without_optional_parts():
    text = ylt_to_json([3, 1], [2.5, 4.0])
    for key in ("slots", "times", "labels", "source_hash"):
        assert key not in json.loads(text)
    ylt = ylt_from_json(text)
    assert ylt == {
        "years": [3, 1],
        "losses": [2.5, 4.0],
        "slots": None,
        "times": None,
        "labels": None,
        "n_years": 3,
        "source_hash": None,
        "occurrence_ids": None,
    }
    flipped = ylt_to_json([3, 1], [-2.5, -4.0], losses_negative=True)
    assert flipped == text


def test_a_table_the_constructor_refuses_is_refused_with_its_message():
    doc = json.loads(elt().to_json())
    doc["sd_independent"][0] = 1500.0
    with pytest.raises(ValueError, match="event row 0"):
        EventLossTable.from_json(json.dumps(doc))
    doc = json.loads(ylt_to_json([1, 2], [5.0, 7.0], times=[0.5, 0.5]))
    doc["times"][1] = 1.5
    with pytest.raises(ValueError, match="not a fraction of the year"):
        ylt_from_json(json.dumps(doc))


def test_a_newer_version_or_another_format_is_refused():
    newer = elt().to_json().replace('"format_version":1', '"format_version":2')
    with pytest.raises(ValueError, match="format_version 2"):
        EventLossTable.from_json(newer)
    with pytest.raises(ValueError, match="risk_rs.unit_event_loss_tables"):
        UnitEventLossTables.from_json(elt().to_json())
    with pytest.raises(ValueError, match="risk_rs.year_loss_table"):
        ylt_from_json(elt().to_json())
