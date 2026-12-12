"""All original stream records survive repeated merges and saving."""

from prospicio.aggregate import EventSet
from prospicio.distributions import provenance_from_json


def test_merge_records_both_streams_and_preserves_duplicate_sources():
    a = EventSet.from_years([[1.0], []], seed=2**64 - 1)
    b = EventSet.from_years([[], [3.0]], seed=2**53 + 1)
    assert "sources" not in a.totals().provenance()
    draws = a.merge(b).merge(a).totals()
    record = draws.provenance()
    assert record["seed"] is None
    assert [p["seed"] for p in record["sources"]] == [2**64 - 1, 2**53 + 1, 2**64 - 1]
    assert all(p["stream_scheme"] is None for p in record["sources"])
    assert provenance_from_json(draws.provenance_to_json()) == record


def test_interchange_retains_streams_for_a_shared_occurrence(tmp_path):
    first = EventSet.from_years([[10.0], []], seed=2**64 - 1).with_occurrence_ids([7])
    second = EventSet.from_years([[12.0], []], seed=2**53 + 1).with_occurrence_ids([7])
    both = first.merge(second)
    draws = both.totals()
    original = draws.provenance()
    assert [p["seed"] for p in original["sources"]] == [2**64 - 1, 2**53 + 1]
    for data in (both, draws):
        path = tmp_path / "simulation.arrow"
        data.write_ipc(path)
        for copy in (type(data).read_ipc(path), type(data).from_json(data.to_json())):
            assert copy.to_json() == data.to_json()
            totals = copy.totals() if isinstance(copy, EventSet) else copy
            assert totals.provenance() == original
