"""One catastrophe occurrence across several classes (#1383): losses of a
year with the same occurrence id are one occurrence to every layer on the
loss basis, whose recovery is split back to the losses pro rata."""

import json
import pickle

import pytest

from prospicio.aggregate import (
    EventSet,
    UnitEventLossTables,
    read_ylt,
    ylt_from_json,
    ylt_to_json,
)
from prospicio.reinsurance import Layer, Tower, per_risk_inuring_events


def two_classes():
    """A storm of property 60 and marine 40, then a property 20 of its own;
    then two storms, 80 + 70 and 90 + 30."""
    return (
        EventSet.from_years([[60.0, 40.0, 20.0], [80.0, 70.0, 90.0, 30.0]], seed=3)
        .with_labels({"class": ["property", "marine", "property", "property", "marine", "property", "marine"]})
        .with_occurrence_ids([1, 1, None, 5, 5, 6, 6])
    )


def cat():
    return Layer("cat", 50.0, 50.0, aggregate_limit=80.0)


def at(result, *key):
    return list(result.marginal(tuple(key)).draws)


def test_two_classes_hit_by_one_storm_cede_the_rolled_up_total_split_pro_rata():
    events = two_classes()
    assert events.has_occurrence_ids
    assert events.occurrence_counts() == [2, 2]
    assert events.occurrence_losses(1) == [150.0, 120.0]
    result = Tower([cat()]).apply(events)
    property_, marine = at(result, "ceded", "cat", "property"), at(result, "ceded", "cat", "marine")
    # Year 1: 50 of the storm's 100, 30 and 20.
    assert property_[0] == pytest.approx(30.0, rel=1e-15)
    assert marine[0] == pytest.approx(20.0, rel=1e-15)
    # Year 2: 50 of the first storm, then the annual limit leaves 30 of the
    # second, split 90 to 30.
    assert property_[1] == pytest.approx(50 * 80 / 150 + 30 * 90 / 120, rel=1e-15)
    assert marine[1] == pytest.approx(50 * 70 / 150 + 30 * 30 / 120, rel=1e-15)
    # The rolled-up set cedes the same totals.
    rolled = EventSet.from_years([[100.0, 20.0], [150.0, 120.0]], seed=3)
    total = at(Tower([cat()]).apply(rolled), "ceded", "cat")
    assert total == [50.0, 80.0]
    for y in range(2):
        assert property_[y] + marine[y] == pytest.approx(total[y], rel=1e-15)


def test_without_a_shared_id_the_result_is_as_before_bit_for_bit():
    plain = EventSet.from_years([[60.0, 40.0, 20.0], [80.0, 70.0]], seed=3)
    unique = plain.with_occurrence_ids([1, 2, 3, 1, 2])
    tower = Tower([cat(), Layer.quota_share("QS", 0.3)])
    a, b = tower.apply(plain), tower.apply(unique)
    for layer in ["cat", "QS"]:
        assert at(a, "ceded", layer) == at(b, "ceded", layer)
    assert plain.without_occurrence_ids().occurrence_ids(0) is None


def test_ids_are_checked():
    e = EventSet.from_years([[1.0, 2.0]])
    with pytest.raises(ValueError, match="occurrence ids for 2 losses"):
        e.with_occurrence_ids([1])
    with pytest.raises(ValueError, match="2\\^53"):
        e.with_occurrence_ids([None, 2**53])


def test_the_event_set_document_and_pickle_keep_the_ids():
    e = two_classes()
    assert json.loads(e.to_json())["format_version"] == 3
    back = EventSet.from_json(e.to_json())
    assert back.occurrence_ids(0) == [1, 1, None]
    assert pickle.loads(pickle.dumps(e)).occurrence_losses(1) == [150.0, 120.0]
    plain = e.without_occurrence_ids()
    assert json.loads(plain.to_json())["format_version"] == 2


def test_a_year_loss_table_reads_an_occurrence_column(tmp_path):
    path = tmp_path / "ylt.csv"
    path.write_text(
        "year,slot,class,event,value\n1,1,property,77,60\n1,1,marine,77,40\n1,2,property,,5\n2,4,marine,9,9\n"
    )
    e = read_ylt(path, labels=["class"], unique_by=["class"], occurrence="event")
    assert e.occurrence_ids(0) == [77, 77, None]
    assert e.occurrence_losses(0) == [100.0, 5.0]
    result = Tower([Layer("cat", 50.0, 50.0)]).apply(e)
    assert at(result, "ceded", "cat", "property")[0] == pytest.approx(30.0, rel=1e-15)
    # A fractional id is refused, naming the row.
    path.write_text("year,event,value\n1,2.5,1\n")
    with pytest.raises(ValueError, match="row 1"):
        read_ylt(path, slot=None, occurrence="event")
    # The document holds the ids at version 2, and reads back to them.
    text = ylt_to_json([1, 1, 2], [60.0, 40.0, 9.0], occurrence_ids=[3, 3, None])
    assert json.loads(text)["format_version"] == 2
    ylt = ylt_from_json(text)
    assert ylt["occurrence_ids"] == [3, 3, None]
    assert EventSet.from_ylt(**ylt).occurrence_losses(0) == [100.0]
    assert ylt_from_json(ylt_to_json([1], [5.0]))["occurrence_ids"] is None


def test_unit_tables_simulate_the_rolled_draws_split_by_unit():
    t = UnitEventLossTables(
        ["1", "2", "1", "3"],
        ["A", "A", "B", "B"],
        [0.4, 0.5, 0.4, 0.3],
        [800.0, 200.0, 300.0, 100.0],
        [200.0, 0.0, 50.0, 30.0],
        [100.0, 0.0, 40.0, 0.0],
        [2000.0, 500.0, 1000.0, 400.0],
    )
    events, rows = t.simulate(500, seed=5)
    rolled, rolled_rows = t.rolled().simulate(500, seed=5)
    assert rows == rolled_rows
    assert events.occurrence_counts() == rolled.counts()
    for i in range(500):
        assert events.occurrence_losses(i) == pytest.approx(rolled.events(i), rel=1e-14)
    assert events.label_combinations == [["A"], ["B"]]


def test_a_per_risk_layer_on_events_caps_each_occurrence_across_classes():
    events = (
        EventSet.from_years([[12.0, 8.0, 15.0]])
        .with_labels({"class": ["property", "marine", "property"]})
        .with_occurrence_ids([1, 1, 1])
    )
    r = per_risk_inuring_events(Layer("PR", 5.0, 5.0), events, event_limit=10.0)
    assert r["ceded"] == [10.0]
    # Recoveries 5, 3 and 5, capped at 10 and split 5:3:5.
    assert r["ceded_events"].events(0) == pytest.approx([50 / 13, 30 / 13, 50 / 13], rel=1e-15)
    assert r["net"].occurrence_losses(0) == pytest.approx([25.0], rel=1e-15)
    assert r["net"].labels(0) == {"class": ["property", "marine", "property"]}
