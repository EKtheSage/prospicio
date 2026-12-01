"""The completed triangle of a compartmental fit (reserving-v02.md decision
38 item 13, #1247): paid and the second response from the observed cells and
the posterior predictive cells the fit keeps, alone and over segments, on
company 337 workers' compensation with its 1997 origin from the population.
"""

import math
import warnings

import pytest

from prospicio.reserving import Compartmental, CompartmentalPriors, CompletedTriangle
from test_reserving_compartmental_segments import lines

GM = CompartmentalPriors.gesmann_morris()


def quick():
    return Compartmental(GM, chains=2, tune=200, draws=200, n_sims=500, seed=3)


@pytest.fixture(scope="module")
def two():
    return lines(["a", "b"])


@pytest.fixture(scope="module")
def one(two):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a short run's diagnostics
        return quick().fit(two.select(lob="a"), "paid", "premium", incurred="incurred")


def test_paid_completes_to_the_last_age_of_the_square(one):
    paid = one.completed()
    assert isinstance(paid, CompletedTriangle)
    assert paid.column == "paid"
    assert paid.development == [12 * a for a in range(1, 11)]
    assert paid.levels == [0.05, 0.5, 0.95]
    # 1988 is observed to age 9; 1997 has no observed cell.
    assert paid.status[0][8] == "observed"
    assert paid.status[0][9] == "projected"
    assert paid.latest_position[9] == 0
    assert all(s == "projected" for s in paid.status[9])
    # Each row's reserve is the fit's mean reserve.
    means = [sum(row) / len(row) for row in zip(*one.reserves.draw_matrix())]
    for got, want in zip(paid.reserves, means):
        assert math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-6)


def test_the_second_response_reads_any_level(one):
    os = one.completed("outstanding", levels=[0.25, 0.75])
    assert os.column == "outstanding"
    assert os.levels == [0.25, 0.75]
    assert one.completed("second").column == "outstanding"
    with pytest.raises(ValueError, match="second response is outstanding"):
        one.completed("incurred")
    with pytest.raises(ValueError, match="none of"):
        one.completed("premium")


def test_over_segments_each_segment_completes_from_its_part(two):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = quick().fit_segments(two, "paid", "premium", incurred="incurred")
    a = fits.completed(lob="a")
    b = fits.completed("outstanding", lob="b")
    assert a.column == "paid" and b.column == "outstanding"
    assert len(a.origins) == 10
    with pytest.raises(ValueError):
        fits.completed(lob="c")
