"""Link ratios left out by name (``exclude``, decision 40 of
docs/design/reserving-v02.md, issue #1387): the argument on ChainLadder,
Mack and both bootstraps, its getter and repr, ``ChainLadder.kept_links``,
the RAA numbers of the issue and R's Mack standard error under the same
exclusion, and the errors."""

import datetime

import pytest

from prospicio.reserving import ChainLadder, Mack, MackBootstrap, OdpBootstrap

from helpers import dataset, reference

LINK_1982 = [("link", 1982, 12)]


@pytest.fixture(scope="module")
def raa():
    return dataset("raa")


def r_value(quantity, arg=""):
    return float(
        reference(
            "reserving_link_exclusions_r.csv",
            dataset="raa",
            method="link=1:12",
            quantity=quantity,
            arg=arg,
        )
    )


def test_the_issue_numbers_and_rs_mack(raa):
    plain = Mack().fit(raa, "values")
    fit = Mack(exclude=LINK_1982).fit(raa, "values")
    assert round(plain.ldf[0], 4) == 2.9994
    assert round(fit.ldf[0], 4) == 2.8167
    assert round(plain.total_reserve, 1) == 52135.2
    assert round(fit.total_reserve, 1) == 51014.8
    assert fit.n_links[0] == 8 and fit.excluded
    assert fit.total_standard_error == pytest.approx(r_value("total_standard_error"), rel=1e-9)
    assert fit.standard_error[-1] == pytest.approx(r_value("se", "1990"), rel=1e-9)


def test_getter_repr_and_defaults(raa):
    cl = ChainLadder(exclude=LINK_1982 + [("origin", datetime.date(1985, 6, 30))])
    assert cl.exclude == [
        ("link", datetime.date(1982, 1, 1), 12),
        ("origin", datetime.date(1985, 6, 1)),
    ]
    assert "exclude=[('link', datetime.date(1982, 1, 1), 12)" in repr(cl)
    # No exclusion: the same fit and repr as before.
    assert ChainLadder().exclude == []
    assert "exclude" not in repr(ChainLadder())
    assert ChainLadder(exclude=[]).fit(raa, "values").ldf == ChainLadder().fit(raa, "values").ldf
    for cls in (Mack, MackBootstrap, OdpBootstrap):
        assert cls(exclude=LINK_1982).exclude == [("link", datetime.date(1982, 1, 1), 12)]
        assert "exclude=" in repr(cls(exclude=LINK_1982))
        assert "exclude" not in repr(cls())


def test_a_valuation_is_a_date(raa):
    fit = ChainLadder(exclude=[("valuation", datetime.date(1988, 12, 31))]).fit(raa, "values")
    # chainladder-python 0.10.1's Development(drop_valuation='1988').
    assert round(fit.ldf[0], 6) == 2.857994
    with pytest.raises(TypeError, match="as a date"):
        ChainLadder(exclude=[("valuation", 1988)])


def test_kept_links(raa):
    kept = ChainLadder(exclude=LINK_1982).kept_links(raa, "values")
    assert len(kept) == 10 and len(kept[0]) == 9
    assert kept[1][0] is False and kept[0][0] is True
    assert kept[9] == [False] * 9


def test_the_bootstraps_follow_the_exclusion(raa):
    for cls in (MackBootstrap, OdpBootstrap):
        plain = cls(n_sims=500, seed=1).fit(raa, "values")
        fit = cls(n_sims=500, seed=1, exclude=LINK_1982).fit(raa, "values")
        assert fit.reserves.variance() < plain.reserves.variance()


def test_errors(raa):
    with pytest.raises(ValueError, match="names no observed link ratio"):
        ChainLadder(exclude=[("origin", 1975)]).fit(raa, "values")
    with pytest.raises(ValueError, match="every link ratio at this age is excluded"):
        ChainLadder(exclude=[("origin", 1981)]).fit(raa, "values")
    # kept_links refuses what the fit refuses.
    with pytest.raises(ValueError, match="every link ratio at this age is excluded"):
        ChainLadder(exclude=[("origin", 1981)]).kept_links(raa, "values")
    with pytest.raises(ValueError, match="unknown kind"):
        ChainLadder(exclude=[("diagonal", 1988)])
    with pytest.raises(ValueError, match="wrong number of parts"):
        ChainLadder(exclude=[("link", 1982)])
    with pytest.raises(TypeError, match="exclude must be a list"):
        ChainLadder(exclude="link")
