"""``count_to_json`` and ``count_from_json``: a claim count as a saved document."""

import json
import pickle

import pytest
from prospicio.distributions import (
    Binomial,
    Count,
    NegativeBinomial,
    Poisson,
    count_from_json,
    count_to_json,
)


def counts():
    return [
        Poisson(2.5),
        NegativeBinomial(2.0, 3.0),
        Binomial(10, 0.3),
        Count.logarithmic(0.4),
        Count.zero_truncated(Poisson(2.0)),
        Count.zero_modified(NegativeBinomial(2.0, 3.0), 0.25),
        Count.mixed_poisson(10.0, 0.5, mixing="inverse_gaussian", shift=0.25),
        Count.mixed_poisson(10.0, 0.4, mixing="sichel_gamma", f=0.2),
        Count.mixed_poisson(10.0, 0.3, mixing="beta", max=40.0),
        Count.compound_poisson(2.0, Poisson(3.0)),
        Count.zero_modified(
            Count.compound_poisson(1.5, NegativeBinomial(2.0, 3.0)), 0.1
        ),
        Count.empirical([0.3, 0.3, 0.3, 0.1]),
        Count.fixed(3),
    ]


@pytest.mark.parametrize("n", counts(), ids=lambda n: type(n).__name__ + repr(n)[:30])
def test_every_count_reloads_exactly(n):
    text = count_to_json(n)
    back = count_from_json(text)
    assert count_to_json(back) == text
    for k in [0, 1, 2, 10]:
        assert back.pmf(k).hex() == n.pmf(k).hex()
    assert back.mean().hex() == n.mean().hex()
    assert type(back) is type(n)


def test_the_document_names_its_format_and_family():
    doc = json.loads(count_to_json(Binomial(10, 0.3)))
    assert doc == {
        "format": "risk_rs.count_distribution",
        "format_version": 1,
        "family": "binomial",
        "n": 10,
        "p": 0.3,
    }
    assert json.loads(count_to_json(Count.zero_truncated(Poisson(2.0))))["base"] == {
        "family": "poisson",
        "lambda": 2.0,
    }


def test_the_classes_a_user_would_have_built():
    assert isinstance(count_from_json(count_to_json(Poisson(2.0))), Poisson)
    assert isinstance(count_from_json(count_to_json(Count.bernoulli(0.3))), Binomial)
    assert isinstance(count_from_json(count_to_json(Count.fixed(2))), Count)


def test_a_count_pickles_through_the_document():
    for n in counts():
        back = pickle.loads(pickle.dumps(n))
        assert count_to_json(back) == count_to_json(n)


def chain(counts, innermost):
    """`counts` counts on a chain: `innermost` under zero-modified counts."""
    n = innermost
    for _ in range(counts - 1):
        n = Count.zero_modified(n, 0.3)
    return n


@pytest.mark.parametrize(
    ("innermost", "longest"),
    [
        (Poisson(2.0), 127),
        (Count.empirical([0.5, 0.25, 0.25]), 126),
        (Count.mixed_poisson(10.0, 0.5), 126),
    ],
    ids=["poisson", "empirical", "mixed_poisson"],
)
def test_a_chain_deeper_than_the_reader_takes_is_not_written(innermost, longest):
    n = chain(longest, innermost)
    text = count_to_json(n)
    back = count_from_json(text)
    assert count_to_json(back) == text
    assert back.pmf(2).hex() == n.pmf(2).hex()
    assert count_to_json(pickle.loads(pickle.dumps(n))) == text
    deep = chain(longest + 1, innermost)
    with pytest.raises(ValueError, match="128 levels deep.*at most 127"):
        count_to_json(deep)
    with pytest.raises(ValueError, match="at most 127"):
        pickle.dumps(deep)


def test_refuses_what_it_cannot_read():
    good = json.loads(count_to_json(Poisson(2.0)))
    bad = [
        "not json",
        json.dumps({**good, "format": "risk_rs.distribution"}),
        json.dumps({**good, "format_version": 0}),
        json.dumps({**good, "format_version": 2}),
        json.dumps({k: v for k, v in good.items() if k != "format_version"}),
        json.dumps({**good, "family": "geometric"}),
        json.dumps({**good, "lambda": -1}),
        json.dumps({**good, "lambda": "two"}),
    ]
    for text in bad:
        with pytest.raises(ValueError):
            count_from_json(text)
    with pytest.raises(TypeError):
        count_to_json("not a count")
