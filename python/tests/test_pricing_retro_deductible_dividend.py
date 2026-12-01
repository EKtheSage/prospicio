"""Large deductible and participating dividend plans from the insurance
charge and savings (#1219): the numbers the library crate's unit and
validation tests assert, through the Python binding."""

import math
import sys

import pytest

from prospicio.pricing import (
    DeductiblePlan,
    DeductibleQuote,
    DividendPlan,
    DividendResult,
    InsuranceCharge,
    RetroPlan,
)

YEARS = [0.0, 10.0, 30.0, 50.0, 70.0, 90.0, 120.0, 150.0, 200.0, 280.0]
E = 100.0  # the mean of YEARS

# Each year's claims, held to 40 per occurrence (the validation test's sample).
CLAIMS = [
    [],
    [5.0],
    [12.0, 60.0],
    [30.0, 30.0, 95.0],
    [150.0],
    [8.0, 9.0, 10.0, 41.0],
    [200.0, 3.0],
    [25.0, 39.0],
]


def mean(xs):
    return sum(xs) / len(xs)


def test_the_classes_and_their_fields():
    table = InsuranceCharge.from_sample(YEARS)
    plan = DeductiblePlan(E, 120.0, 30.0, loss_conversion=1.1, tax_multiplier=1.03, uncollectible=0.02)
    quote = plan.quote(table)
    assert isinstance(quote, DeductibleQuote)
    for name in [
        "entry_ratio",
        "per_occurrence_excess",
        "aggregate_excess",
        "insurer_loss",
        "reimbursement",
        "billed",
        "uncollectible",
        "premium",
        "insured_cost",
    ]:
        assert isinstance(getattr(quote, name), float), name
    assert "DeductibleQuote(" in repr(quote) and "DeductiblePlan(" in repr(plan)
    dividend = DividendPlan(150.0, 0.5, flat=0.04, maximum=30.0)
    assert dividend.premium == 150.0
    result = dividend.evaluate(table, 60.0)
    assert isinstance(result, DividendResult)
    for name in [
        "threshold",
        "entry_ratio",
        "entry_ratio_cap",
        "expected_dividend",
        "net_premium",
        "dividend_ratio",
    ]:
        assert isinstance(getattr(result, name), float), name
    assert "DividendResult(" in repr(result) and "DividendPlan(" in repr(dividend)
    with pytest.raises(AttributeError):
        quote.premium = 1.0


def test_an_aggregate_limit_of_zero_is_the_guaranteed_cost_premium():
    table = InsuranceCharge.from_sample(YEARS)
    plan = DeductiblePlan(E, 0.0, 30.0, loss_conversion=1.1, tax_multiplier=1.03)
    q = plan.quote(table)
    assert plan.guaranteed_cost() == pytest.approx(1.03 * 130.0, abs=1e-12)
    assert q.premium == pytest.approx(plan.guaranteed_cost(), rel=1e-14)
    assert (q.reimbursement, q.billed) == (0.0, 0.0)
    assert q.insurer_loss == pytest.approx(E, rel=1e-15)
    assert q.entry_ratio == 0.0


def test_no_aggregate_limit_and_no_deductible_never_binds():
    table = InsuranceCharge.from_sample(YEARS)
    q = DeductiblePlan(E, math.inf, 30.0, loss_conversion=1.1).quote(table)
    # The basic premium of the plan that never binds, e - (c - 1) E.
    assert q.premium == pytest.approx(30.0 - 0.1 * E, rel=1e-13)
    assert q.insurer_loss == 0.0
    assert q.entry_ratio == math.inf
    assert q.reimbursement == pytest.approx(E, rel=1e-13)


@pytest.mark.parametrize("limit", [0.0, 25.0, 60.0, 120.0, 300.0, math.inf])
def test_a_table_m_quote_matches_the_direct_expectation(limit):
    table = InsuranceCharge.from_sample(YEARS)
    e, c, t, u = 30.0, 1.1, 1.03, 0.0
    q = DeductiblePlan(E, limit, e, c, t, u).quote(table)
    reimbursement = mean([min(x, limit) for x in YEARS])
    aggregate_excess = mean([max(x - limit, 0.0) for x in YEARS])
    assert q.reimbursement == pytest.approx(reimbursement, rel=1e-12, abs=1e-12)
    assert q.aggregate_excess == pytest.approx(aggregate_excess, rel=1e-12, abs=1e-12)
    assert q.per_occurrence_excess == 0.0
    assert q.insurer_loss == pytest.approx(E - reimbursement, rel=1e-12, abs=1e-12)
    assert q.billed == pytest.approx(c * reimbursement, rel=1e-12, abs=1e-12)
    assert q.premium == pytest.approx(t * (e + E - c * reimbursement), rel=1e-12)
    assert q.insured_cost == pytest.approx(q.premium + q.billed, rel=1e-14)


@pytest.mark.parametrize("limit", [0.0, 25.0, 60.0, 100.0, math.inf])
def test_a_table_l_quote_matches_the_direct_expectation_with_uncollectible(limit):
    ground_up = [sum(y) for y in CLAIMS]
    limited = [sum(min(x, 40.0) for x in y) for y in CLAIMS]
    big_e = mean(ground_up)
    table_l = InsuranceCharge.from_sample(limited).table_l(big_e)
    e, c, t, u = 20.0, 1.06, 1.04, 0.03
    plan = DeductiblePlan(big_e, limit, e, c, t, u)
    q = plan.quote(table_l)
    reimbursement = mean([min(x, limit) for x in limited])
    assert q.reimbursement == pytest.approx(reimbursement, rel=1e-12, abs=1e-12)
    assert q.insurer_loss == pytest.approx(big_e - reimbursement, rel=1e-12, abs=1e-12)
    assert q.per_occurrence_excess == pytest.approx(big_e - mean(limited), rel=1e-12)
    assert q.aggregate_excess == pytest.approx(mean([max(x - limit, 0.0) for x in limited]), rel=1e-12, abs=1e-12)
    # The loading for credit risk: u of what is billed.
    assert q.uncollectible == pytest.approx(u * c * reimbursement, rel=1e-12, abs=1e-12)
    assert q.premium == pytest.approx(t * (e + big_e - (1.0 - u) * c * reimbursement), rel=1e-12)
    # The guaranteed cost, less the tax the reimbursements do not bear, plus
    # the credit loading.
    cost = plan.guaranteed_cost() - (t - 1.0) * c * reimbursement + t * u * c * reimbursement
    assert q.insured_cost == pytest.approx(cost, rel=1e-12)


def test_an_uncollectible_share_loads_the_premium():
    table = InsuranceCharge.from_sample(YEARS)
    base = DeductiblePlan(E, 120.0, 30.0, loss_conversion=1.1).quote(table)
    loaded = DeductiblePlan(E, 120.0, 30.0, loss_conversion=1.1, uncollectible=0.1).quote(table)
    assert base.uncollectible == 0.0
    assert loaded.uncollectible == pytest.approx(0.1 * base.billed, rel=1e-14)
    assert loaded.premium == pytest.approx(base.premium + 0.1 * base.billed, rel=1e-13)


def test_a_deductible_plan_is_the_retro_plan_with_minimum_p_and_maximum_p_plus_c_m():
    # c = 1.1, T = 1, no per-occurrence deductible (the library's unit test).
    table = InsuranceCharge.from_sample(YEARS)
    plan = DeductiblePlan(E, 120.0, 30.0, 1.1, 1.0)
    quote = plan.quote(table)
    retro = RetroPlan(E, 30.0, 1.1, 1.0, minimum=quote.premium, maximum=quote.premium + 1.1 * 120.0)
    balanced = retro.balance(table)
    assert balanced["basic"] == pytest.approx(quote.premium, abs=1e-9)
    assert abs(balanced["entry_ratio_minimum"]) < 1e-12
    terms = retro.loss_sensitive_premium(quote.premium)
    assert mean(terms.premium(YEARS)) == pytest.approx(quote.insured_cost, abs=1e-9)
    assert quote.insured_cost == pytest.approx(plan.guaranteed_cost(), abs=1e-9)


def test_a_limited_table_m_is_refused_and_so_is_another_mean():
    limited = [min(x, 150.0) for x in YEARS]
    plan = DeductiblePlan(E, 60.0, 15.0)
    with pytest.raises(ValueError, match="Table L"):
        plan.quote(InsuranceCharge.from_sample(limited))
    assert plan.quote(InsuranceCharge.from_sample(limited).table_l(E)).premium > 0.0
    with pytest.raises(ValueError):
        plan.quote(InsuranceCharge.from_sample([1.0, 3.0]))


def test_bad_deductible_plans_are_refused():
    for args in [
        (0.0, 10.0, 0.0),
        (-1.0, 10.0, 0.0),
        (E, -1.0, 0.0),
        (E, math.nan, 0.0),
        (E, 10.0, -1.0),
        (E, 10.0, math.inf),
    ]:
        with pytest.raises(ValueError):
            DeductiblePlan(*args)
    for kwargs in [{"loss_conversion": 0.0}, {"tax_multiplier": math.nan}, {"tax_multiplier": math.inf}]:
        with pytest.raises(ValueError):
            DeductiblePlan(E, 10.0, 0.0, **kwargs)
    for u in [-0.1, 1.5, math.nan]:
        with pytest.raises(ValueError, match="between 0 and 1"):
            DeductiblePlan(E, math.inf, 0.0, uncollectible=u)


def test_a_negative_premium_and_an_overflow_are_refused():
    table = InsuranceCharge.from_sample(YEARS)
    rich = DeductiblePlan(E, math.inf, 10.0, loss_conversion=5.0)
    with pytest.raises(ValueError, match="negative"):
        rich.quote(table)
    one = InsuranceCharge.from_sample([2.0])
    for u in [0.0, 1.0]:
        plan = DeductiblePlan(2.0, math.inf, 0.0, loss_conversion=sys.float_info.max, uncollectible=u)
        with pytest.raises(ValueError, match="not finite"):
            plan.quote(one)


def test_a_loss_far_above_the_limit_keeps_the_whole_limit():
    big = 2.0**54
    q = DeductiblePlan(big, 1.0, 0.0).quote(InsuranceCharge.from_sample([big]))
    assert q.reimbursement == 1.0
    assert q.billed == 1.0


def test_a_dividend_on_a_sample_matches_its_direct_expectation():
    table = InsuranceCharge.from_sample(YEARS)
    for share, flat, maximum in [(0.7, 0.0, math.inf), (0.5, 0.03, 15.0), (1.0, 0.1, 40.0)]:
        plan = DividendPlan(120.0, share, flat, maximum)
        for threshold in [0.0, 30.0, 75.0, 110.0, 400.0]:
            r = plan.evaluate(table, threshold)
            direct = mean([plan.dividend(threshold, x) for x in YEARS])
            assert r.expected_dividend == pytest.approx(direct, rel=1e-12, abs=1e-12), threshold
            assert r.net_premium == pytest.approx(120.0 - direct, rel=1e-12)
            assert r.dividend_ratio == pytest.approx(direct / 120.0, rel=1e-12)
            assert r.threshold == threshold
            assert r.entry_ratio == pytest.approx(threshold / E, rel=1e-15, abs=1e-15)
            cap = max(threshold - maximum / share, 0.0)
            assert r.entry_ratio_cap == pytest.approx(cap / E, rel=1e-15, abs=1e-15)


def test_a_dividend_with_a_table_l_reads_the_limited_losses():
    limited = [min(x, 150.0) for x in YEARS]
    table_l = InsuranceCharge.from_sample(limited).table_l(E)
    plan = DividendPlan(120.0, 0.6, 0.0, 25.0)
    for threshold in [20.0, 60.0, 100.0]:
        r = plan.evaluate(table_l, threshold)
        direct = mean([plan.dividend(threshold, x) for x in limited])
        assert r.expected_dividend == pytest.approx(direct, rel=1e-12), threshold


def test_the_dividend_doctest_numbers():
    table = InsuranceCharge.from_sample([60.0])
    plan = DividendPlan(100.0, 0.5)
    assert plan.evaluate(table, 70.0).expected_dividend == 5.0
    assert plan.balance(table, 95.0).threshold == pytest.approx(70.0, abs=1e-9)
    assert plan.dividend(70.0, 60.0) == 5.0 and plan.dividend(70.0, 80.0) == 0.0


def test_balancing_recovers_the_net_premium():
    table = InsuranceCharge.from_sample(YEARS)
    for share, flat, maximum, target in [
        (0.5, 0.0, math.inf, 130.0),
        (0.8, 0.02, 30.0, 135.0),
        (1.0, 0.05, 60.0, 100.0),
    ]:
        plan = DividendPlan(150.0, share, flat, maximum)
        r = plan.balance(table, target)
        assert r.net_premium == pytest.approx(target, rel=1e-12)
        again = plan.evaluate(table, r.threshold)
        assert again.net_premium == pytest.approx(target, rel=1e-12)
    # A target of the premium less the flat dividend: threshold 0.
    plan = DividendPlan(150.0, 0.5, 0.04, 30.0)
    r = plan.balance(table, 144.0)
    assert r.threshold == 0.0 and r.net_premium == pytest.approx(144.0, rel=1e-14)


def test_a_plan_with_no_sliding_dividend_balances_at_its_flat_dividend():
    table = InsuranceCharge.from_sample(YEARS)
    plan = DividendPlan(100.0, 0.5, 0.1, 0.0)
    r = plan.balance(table, 90.0)
    assert (r.threshold, r.expected_dividend) == (0.0, 10.0)
    with pytest.raises(ValueError, match="no threshold balances"):
        plan.balance(table, 89.0)


def test_a_capped_dividend_that_is_attained_balances():
    # Every outcome of [10] pays the whole cap of 5 once the threshold is 15.
    table = InsuranceCharge.from_sample([10.0])
    plan = DividendPlan(100.0, 1.0, 0.0, 5.0)
    assert plan.evaluate(table, 15.0).net_premium == 95.0
    balanced = plan.balance(table, 95.0)
    assert balanced.threshold == pytest.approx(15.0, rel=1e-9)
    assert balanced.net_premium == pytest.approx(95.0, rel=1e-12)
    # The cap binds at and below 10: the entry ratio of the cap is 10 / 10.
    assert plan.evaluate(table, 15.0).entry_ratio_cap == pytest.approx(1.0, rel=1e-15)
    # Below the most the plan pays is still refused.
    with pytest.raises(ValueError):
        plan.balance(table, 94.9)


def test_a_tiny_share_balances_at_a_huge_threshold():
    table = InsuranceCharge.from_sample([1.0])
    plan = DividendPlan(10.0, 1e-13)
    balanced = plan.balance(table, 9.0)
    assert balanced.threshold == pytest.approx(1.0 + 1e13, rel=1e-9)
    assert balanced.net_premium == pytest.approx(9.0, rel=1e-9)


def test_a_threshold_far_above_the_cap_pays_the_whole_cap():
    table = InsuranceCharge.from_sample([1.0])
    plan = DividendPlan(10.0, 1.0, 0.0, 1.0)
    assert plan.evaluate(table, 2.0**54).expected_dividend == 1.0


def test_bad_dividend_inputs_are_refused():
    for args in [
        (0.0, 0.5),
        (-1.0, 0.5),
        (math.nan, 0.5),
        (math.inf, 0.5),
        (100.0, 0.0),
        (100.0, 1.5),
        (100.0, math.nan),
    ]:
        with pytest.raises(ValueError):
            DividendPlan(*args)
    for kwargs in [{"flat": 1.0}, {"flat": -0.1}, {"maximum": -1.0}, {"maximum": math.nan}]:
        with pytest.raises(ValueError):
            DividendPlan(100.0, 0.5, **kwargs)
    table = InsuranceCharge.from_sample(YEARS)
    plan = DividendPlan(150.0, 0.5, 0.04, 30.0)
    # Above the premium less the flat dividend, below the floor.
    for net in [145.0, 113.9, math.nan, math.inf]:
        with pytest.raises(ValueError):
            plan.balance(table, net)
    for threshold in [-1.0, math.nan, math.inf]:
        with pytest.raises(ValueError):
            plan.evaluate(table, threshold)


def test_a_target_written_at_a_bound_balances():
    # 100 (1 - 0.07) is 93, an ulp above 100 - 0.07 * 100.
    table = InsuranceCharge.from_sample([1.0])
    plan = DividendPlan(100.0, 0.5, 0.07)
    balanced = plan.balance(table, 93.0)
    assert balanced.threshold == 0.0
    assert balanced.net_premium == pytest.approx(93.0, abs=1e-12)
    with pytest.raises(ValueError, match="no threshold balances"):
        plan.balance(table, 93.000001)
    # 100 - 98.8 is a few ulps above the most the plan pays, 0.01 * 100 + 0.2.
    capped = DividendPlan(100.0, 1.0, 0.01, 0.2)
    balanced = capped.balance(InsuranceCharge.from_sample([10.0]), 98.8)
    assert balanced.threshold == pytest.approx(10.2, abs=1e-9)


def test_a_missing_loss_or_threshold_is_refused():
    plan = DividendPlan(100.0, 0.5, 0.1)
    assert plan.dividend(60.0, 40.0) == 20.0
    for bad in [math.nan, math.inf, -math.inf]:
        with pytest.raises(ValueError, match="loss must be finite"):
            plan.dividend(60.0, bad)
        with pytest.raises(ValueError, match="threshold must be finite"):
            plan.dividend(bad, 40.0)
