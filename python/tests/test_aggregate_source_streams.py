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
