"""Structural reinsurer default (prospicio.reinsurance.StructuralPanel and
StructuralReinsurer, #1242): a reinsurer fails when its share of the
industry's loss exceeds its capital. The expected values are worked by hand
from docs/design/reinsurer-default-structural.md or copied from the Rust
doc example, not from the binding: who defaults, the fixed and pro-rata
recoveries, collateral, a labelled result, a term's final default, the
strict inequality at the boundary, and the errors."""

import pickle
import sys

import pytest

from prospicio.aggregate import EventSet
from prospicio.reinsurance import Layer, StructuralPanel, StructuralReinsurer, Tower


def draws(pd, *key):
    return list(pd.marginal(list(key)).draws)


def one_layer(losses):
    """A 10 xs 10 layer's result on one loss a year."""
    return Tower([Layer("10x10", 10.0, 10.0)]).apply_annual(losses)


def panel_of(*reinsurers, lines):
    panel = StructuralPanel(list(reinsurers))
    for name, line in lines:
        panel = panel.with_line(name, "10x10", line)
    return panel


def test_the_rust_doc_example():
    # crates/prospicio-aggregate/src/structural.rs: Re A owes 0.1 * 800 > 50
    # in the third year alone and recovers a quarter of the ceded 10.
    years = Tower([Layer("10 xs 10", 10.0, 10.0)]).apply_annual([5.0, 25.0, 25.0])
    panel = StructuralPanel([StructuralReinsurer("Re A", 0.1, 50.0, 0.25)]).with_line(
        "Re A", "10 xs 10", 1.0
    )
    after = panel.apply(years, [100.0, 100.0, 800.0])
    assert draws(after, "credit_loss", "10 xs 10") == [0.0, 0.0, 7.5]
    assert draws(after, "recovered", "10 xs 10") == [0.0, 10.0, 2.5]
    assert draws(after, "net_after_default", "retained") == [5.0, 15.0, 22.5]
    # The input's components are kept bit for bit, in front.
    assert after.components()[: len(years.components())] == years.components()
    assert draws(after, "ceded", "10 xs 10") == draws(years, "ceded", "10 xs 10")


def test_fixed_and_pro_rata_recoveries_with_collateral():
    years = one_layer([25.0, 25.0])  # each year cedes 10
    industry = [400.0, 1000.0]  # Re A owes 40 (solvent), then 100 > 50
    fixed = panel_of(
        StructuralReinsurer("Re A", 0.1, 50.0, 0.25, collateral=4.0), lines=[("Re A", 1.0)]
    )
    # (1 - 0.25) (10 - 4) = 4.5 in year 2.
    assert draws(fixed.apply(years, industry), "credit_loss", "10x10") == [0.0, 4.5]
    pro_rata = panel_of(
        StructuralReinsurer("Re A", 0.1, 50.0, 0.8, pro_rata_estate=True), lines=[("Re A", 1.0)]
    )
    # Recovery min(0.8 * 50 / 100, 1) = 0.4, so (1 - 0.4) * 10 = 6.
    got = draws(pro_rata.apply(years, industry), "credit_loss", "10x10")
    assert got[0] == 0.0
    assert got[1] == pytest.approx(6.0, abs=1e-12)


def test_split_lines_and_by_reinsurer():
    years = one_layer([25.0, 25.0])
    panel = panel_of(
        StructuralReinsurer("Re A", 0.1, 50.0, 0.5),
        StructuralReinsurer("Re B", 0.2, 500.0, 0.5, collateral=1.0),
        lines=[("Re A", 0.6), ("Re B", 0.4)],
    )
    industry = [400.0, 1000.0]  # A fails in year 2 only; B never (200 <= 500)
    after = panel.apply(years, industry)
    assert draws(after, "credit_loss", "10x10") == pytest.approx([0.0, 0.5 * 6.0])
    by = panel.by_reinsurer(years, industry)
    assert by.dims == ["kind", "reinsurer"]
    assert by.components() == [
        ("credit_loss", "Re A"),
        ("credit_loss", "Re B"),
        ("exposure", "Re A"),
        ("exposure", "Re B"),
        ("default", "Re A"),
        ("default", "Re B"),
    ]
    assert draws(by, "default", "Re A") == [0.0, 1.0]
    assert draws(by, "default", "Re B") == [0.0, 0.0]
    assert draws(by, "exposure", "Re A") == pytest.approx([6.0, 6.0])
    assert draws(by, "exposure", "Re B") == pytest.approx([3.0, 3.0])
    assert draws(by, "credit_loss", "Re A") == pytest.approx([0.0, 3.0])


def test_default_is_strict_and_needs_a_share_and_a_loss():
    years = one_layer([25.0, 25.0, 25.0])
    # 0.5 * 100 is exactly 50: not above the capital, so no default; one
    # ulp more of industry loss is.
    exact = panel_of(StructuralReinsurer("Re A", 0.5, 50.0, 0.0), lines=[("Re A", 1.0)])
    above = 100.0 + 2.0**-46
    by = exact.by_reinsurer(years, [100.0, above, 0.0])
    assert draws(by, "default", "Re A") == [0.0, 1.0, 0.0]
    # No capital: any positive loss fails it, none does not.
    broke = panel_of(StructuralReinsurer("Re A", 0.5, 0.0, 0.0), lines=[("Re A", 1.0)])
    assert draws(broke.by_reinsurer(years, [0.0, 1e-300, 5.0]), "default", "Re A") == [
        0.0,
        1.0,
        1.0,
    ]
    # No market share: never fails.
    none = panel_of(StructuralReinsurer("Re A", 0.0, 0.0, 0.0), lines=[("Re A", 1.0)])
    assert draws(none.by_reinsurer(years, [1e300, 5.0, 0.0]), "default", "Re A") == [0.0] * 3


def test_a_labelled_result_gets_an_empty_label():
    events = EventSet.from_years([[15.0, 12.0], [25.0]]).with_labels(
        {"peril": ["wind", "flood", "wind"]}
    )
    labelled = Tower([Layer("10x10", 10.0, 10.0)]).apply(events)
    panel = panel_of(StructuralReinsurer("Re A", 0.1, 50.0, 0.0), lines=[("Re A", 1.0)])
    after = panel.apply(labelled, [600.0, 0.0])
    assert after.dims == labelled.dims == ["kind", "layer", "peril"]
    # Year 1 cedes 5 (wind) + 2 (flood), summed across the labels.
    assert draws(after, "credit_loss", "10x10", "") == [7.0, 0.0]
    assert draws(after, "net_after_default", "retained", "") == pytest.approx([27.0 - 0.0, 15.0])


def two_path_term():
    """Two paths of two years: path 0 cedes 5 then 10, path 1 cedes 10 then 5."""
    years = [
        EventSet.from_years([[15.0], [25.0]]),
        EventSet.from_years([[25.0], [15.0]]),
    ]
    return Tower([Layer("10x10", 10.0, 10.0)]).apply_term(years)


def test_a_term_default_is_final_and_path_major():
    term = two_path_term()
    panel = panel_of(StructuralReinsurer("Re A", 0.1, 50.0, 0.0, collateral=3.0), lines=[("Re A", 1.0)])
    # Path-major: path 0 fails in year 1, path 1 in year 2.
    industry = [600.0, 0.0, 0.0, 600.0]
    after = panel.apply_term(term, 2, industry)
    # Path 0: year 1 owes 5, collateral 3 covers 3; year 2 owes 10, no
    # collateral left. Path 1: year 2 owes 5, collateral covers 3.
    assert draws(after, "credit_loss", "10x10", 1) == [2.0, 0.0]
    assert draws(after, "credit_loss", "10x10", 2) == [10.0, 2.0]
    by = panel.by_reinsurer_term(term, 2, industry)
    assert by.dims == ["kind", "reinsurer", "year"]
    assert draws(by, "default", "Re A", 1) == [1.0, 0.0]
    assert draws(by, "default", "Re A", 2) == [1.0, 1.0]
    # A loss only at index 2, path 1's first year, fails path 1 in year 1
    # (year-major it would be path 0's second year).
    moved = panel.by_reinsurer_term(term, 2, [0.0, 0.0, 600.0, 0.0])
    assert draws(moved, "default", "Re A", 1) == [0.0, 1.0]


def test_a_term_of_one_year_is_apply():
    years = [EventSet.from_years([[15.0], [25.0], [40.0]])]
    term = Tower([Layer("10x10", 10.0, 10.0)]).apply_term(years)
    one = one_layer([15.0, 25.0, 40.0])
    panel = panel_of(StructuralReinsurer("Re A", 0.1, 50.0, 0.3, collateral=1.0), lines=[("Re A", 1.0)])
    industry = [100.0, 700.0, 900.0]
    assert draws(panel.apply_term(term, 1, industry), "credit_loss", "10x10", 1) == draws(
        panel.apply(one, industry), "credit_loss", "10x10"
    )


def test_getters_repr_and_reinsurers():
    r = StructuralReinsurer("Re A", 0.1, 50, 0.8, collateral=2, pro_rata_estate=True)
    assert (r.name, r.market_share, r.capital, r.recovery, r.collateral, r.pro_rata_estate) == (
        "Re A",
        0.1,
        50.0,
        0.8,
        2.0,
        True,
    )
    assert repr(r) == (
        'StructuralReinsurer("Re A", market_share=0.1, capital=50, recovery=0.8, '
        "collateral=2, pro_rata_estate=True)"
    )
    assert StructuralReinsurer("Re B", 0.1, 50, 0.8).pro_rata_estate is False
    panel = StructuralPanel([r, StructuralReinsurer("Re B", 0.2, 10, 0.5)])
    assert [x.name for x in panel.reinsurers] == ["Re A", "Re B"]
    assert panel.reinsurers[0].collateral == 2.0
    assert repr(panel) == 'StructuralPanel(["Re A", "Re B"])'


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        (("", 0.1, 50.0, 0.2), {}, "needs a name"),
        (("Re A", 1.5, 50.0, 0.2), {}, "market_share"),
        (("Re A", -0.1, 50.0, 0.2), {}, "market_share"),
        (("Re A", float("nan"), 50.0, 0.2), {}, "market_share"),
        (("Re A", 0.1, -1.0, 0.2), {}, "capital"),
        (("Re A", 0.1, float("inf"), 0.2), {}, "capital"),
        (("Re A", 0.1, 50.0, 1.1), {}, "recovery"),
        (("Re A", 0.1, 50.0, 0.2), {"collateral": -1.0}, "collateral"),
        (("Re A", 0.1, 50.0, 0.2), {"collateral": float("inf")}, "collateral"),
    ],
)
def test_the_reinsurer_refuses_bad_terms(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        StructuralReinsurer(*args, **kwargs)


def test_the_reinsurer_takes_the_boundaries():
    StructuralReinsurer("Re A", 0.0, 0.0, 0.0)
    StructuralReinsurer("Re A", 1.0, 1e300, 1.0, collateral=0.0)


def test_the_panel_refuses_bad_lines():
    a = StructuralReinsurer("Re A", 0.1, 50.0, 0.2)
    with pytest.raises(ValueError, match="at least one reinsurer"):
        StructuralPanel([])
    with pytest.raises(ValueError, match="names must be unique"):
        StructuralPanel([a, StructuralReinsurer("Re A", 0.2, 5.0, 0.1)])
    with pytest.raises(TypeError):
        StructuralPanel(["Re A"])
    panel = StructuralPanel([a])
    with pytest.raises(ValueError, match="no reinsurer"):
        panel.with_line("Re Z", "10x10", 1.0)
    with pytest.raises(ValueError, match="layer name"):
        panel.with_line("Re A", "", 1.0)
    for bad in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="line"):
            panel.with_line("Re A", "10x10", bad)
    with pytest.raises(ValueError, match="already has a line"):
        panel.with_line("Re A", "10x10", 0.5).with_line("Re A", "10x10", 0.5)


def test_apply_refuses_bad_industry_losses_and_results():
    years = one_layer([25.0, 25.0])
    panel = panel_of(StructuralReinsurer("Re A", 0.1, 50.0, 0.2), lines=[("Re A", 1.0)])
    with pytest.raises(ValueError, match="2 simulated years"):
        panel.apply(years, [1.0])
    with pytest.raises(ValueError, match="finite and non-negative"):
        panel.apply(years, [1.0, -1.0])
    with pytest.raises(ValueError, match="finite and non-negative"):
        panel.by_reinsurer(years, [float("nan"), 1.0])
    with pytest.raises(TypeError):
        panel.apply(years, "12")
    # Lines that do not sum to 1, and a line on a layer the result lacks.
    half = panel_of(StructuralReinsurer("Re A", 0.1, 50.0, 0.2), lines=[("Re A", 0.5)])
    with pytest.raises(ValueError, match="sum"):
        half.apply(years, [1.0, 1.0])
    other = StructuralPanel([StructuralReinsurer("Re A", 0.1, 50.0, 0.2)]).with_line(
        "Re A", "other", 1.0
    )
    with pytest.raises(ValueError, match="other"):
        other.apply(years, [1.0, 1.0])
    # A one-year result is no term, and a term no one-year result.
    term = two_path_term()
    with pytest.raises(ValueError, match="apply_term"):
        panel.apply(term, [1.0] * 4)
    with pytest.raises(ValueError, match="apply_term takes a term"):
        panel.apply_term(years, 1, [1.0, 1.0])
    with pytest.raises(ValueError, match="at least one year"):
        panel.apply_term(term, 0, [])
    with pytest.raises(ValueError, match="path-year"):
        panel.by_reinsurer_term(term, 2, [1.0] * 3)
    with pytest.raises(OverflowError):
        panel.apply_term(term, -1, [1.0] * 4)


def test_a_panel_is_frozen_and_not_pickled_silently():
    panel = panel_of(StructuralReinsurer("Re A", 0.1, 50.0, 0.2), lines=[("Re A", 1.0)])
    with pytest.raises(AttributeError):
        panel.reinsurers = []
    # A structural panel has no JSON document, so it is not picklable
    # rather than pickled without its lines.
    with pytest.raises(TypeError):
        pickle.dumps(panel)


def names_argument(raised, name):
    """pyo3 names the failed argument in a note, which exceptions carry from
    Python 3.11 (PEP 678); before that only the type and message are
    checked."""
    if sys.version_info >= (3, 11):
        assert f"while processing '{name}'" in raised.value.__notes__


def strict_panel():
    """Re A owes 0.1 x the industry loss against a capital of 0.05: any
    industry loss above 0.5 fails it, so reading b"01" as [48, 49], or
    {0: 1, 1: 0} as its keys, would change who defaults."""
    return panel_of(StructuralReinsurer("Re A", 0.1, 0.05, 0.0), lines=[("Re A", 1.0)])


def test_numbers_are_ints_floats_and_numeric_arrays():
    np = pytest.importorskip("numpy")
    years = one_layer([25.0, 25.0])
    panel = strict_panel()
    assert draws(panel.apply(years, [0, 1]), "credit_loss", "10x10") == [0.0, 10.0]
    assert draws(panel.apply(years, [1, 0]), "credit_loss", "10x10") == [10.0, 0.0]
    for given in (
        (0.0, 1.0),
        range(2),
        np.array([0, 1]),
        np.array([0, 1], dtype=np.uint8),
        np.array([0.0, 1.0], dtype=np.float32),
        [np.int64(0), np.float64(1.0)],
        [0, np.float16(1.0)],
    ):
        assert draws(panel.apply(years, given), "credit_loss", "10x10") == [0.0, 10.0]
        assert draws(panel.by_reinsurer(years, given), "default", "Re A") == [0.0, 1.0]
    term = two_path_term()
    want = draws(panel.apply_term(term, 2, [0.0, 0.0, 0.0, 1.0]), "credit_loss", "10x10", 2)
    assert want[1] > 0.0
    assert draws(panel.apply_term(term, 2, np.array([0, 0, 0, 1])), "credit_loss", "10x10", 2) == want
    for n in (2, np.int64(2), np.uint8(2)):
        by = panel.by_reinsurer_term(term, n, (0, 0, 0, 1))
        assert draws(by, "default", "Re A", 2) == [0.0, 1.0]
    # Ints and NumPy scalars as the reinsurer's numbers and the line.
    r = StructuralReinsurer("Re A", np.float64(0.1), 50, np.int32(0), collateral=np.float32(2.0))
    assert (r.market_share, r.capital, r.recovery, r.collateral) == (0.1, 50.0, 0.0, 2.0)
    assert StructuralPanel([r]).with_line("Re A", "10x10", np.float64(0.5)).reinsurers[0].name == "Re A"
    assert StructuralPanel([r]).with_line("Re A", "10x10", 1).reinsurers[0].name == "Re A"


def test_the_default_collateral_is_zero_in_the_stub():
    import pathlib

    import prospicio

    stub = pathlib.Path(prospicio.__file__).with_name("prospicio_native.pyi").read_text(encoding="utf-8")
    assert 'collateral: "float" = 0.0, pro_rata_estate: bool = False) -> StructuralReinsurer' in stub


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="an abi3 class has no text signature before Python 3.10",
)
def test_the_default_collateral_is_zero_in_the_signature():
    import inspect

    sig = inspect.signature(StructuralReinsurer)
    assert sig.parameters["collateral"].default == 0.0
    assert sig.parameters["pro_rata_estate"].default is False
    bound = sig.bind("Re A", 0.1, 50.0, 0.25)
    bound.apply_defaults()
    r = StructuralReinsurer(*bound.args, **bound.kwargs)
    assert repr(r) == repr(StructuralReinsurer("Re A", 0.1, 50.0, 0.25))
    assert r.collateral == 0.0


BAD_LOSSES = [
    (b"01", "not bytes"),
    (bytearray(b"01"), "not bytearray"),
    (memoryview(b"01"), "not memoryview"),
    ("01", "not str"),
    ({0: 1, 1: 0}, "not dict"),
    ({0.0, 1.0}, "not set"),
    (frozenset({0.0, 1.0}), "not frozenset"),
    ({0: 1, 1: 0}.keys(), "not dict_keys"),
    (5.0, "not float"),
    ({0: 1, 1: 0}.values(), "not dict_values"),
    (iter([0.0, 1.0]), "not list_iterator"),
    ((x for x in [0.0, 1.0]), "not generator"),
    ([True, False], "element 0: expected an int or a float, not bool"),
    ([0, "1"], "element 1: expected an int or a float, not str"),
    ([0, b"1"], "element 1: expected an int or a float, not bytes"),
    ([0, 1 + 0j], "element 1: expected an int or a float, not complex"),
]


@pytest.mark.parametrize(("bad", "match"), BAD_LOSSES)
def test_industry_losses_must_be_ordered_sequences_of_numbers(bad, match):
    years = one_layer([25.0, 25.0])
    panel = strict_panel()
    for call in (
        lambda: panel.apply(years, bad),
        lambda: panel.by_reinsurer(years, bad),
        lambda: panel.apply_term(two_path_term(), 2, bad),
        lambda: panel.by_reinsurer_term(two_path_term(), 2, bad),
    ):
        with pytest.raises(TypeError, match=match) as raised:
            call()
        names_argument(raised, "industry_loss")


def test_one_shot_iterators_are_refused_before_they_are_read():
    years = one_layer([25.0, 25.0])
    for make in (lambda: iter([0.0, 1.0]), lambda: (x for x in [0.0, 1.0])):
        given = make()
        with pytest.raises(TypeError, match="expected an ordered sequence"):
            strict_panel().apply(years, given)
        assert list(given) == [0.0, 1.0]


def test_numpy_losses_must_be_one_dimensional_real_numbers():
    np = pytest.importorskip("numpy")
    years = one_layer([25.0, 25.0])
    panel = strict_panel()
    for bad, match in (
        (np.array([True, False]), "1-D array of bool"),
        (np.array(["0", "1"]), "1-D array of <U1"),
        (np.array([0, 1], dtype=np.complex64), "1-D array of complex64"),
        (np.zeros((2, 1)), "2-D array of float64"),
        (np.float64(1.0), "not float64"),
        ([np.True_, 0], "element 0: expected an int or a float, not bool"),
        ([np.array(True), 0], "element 0: expected an int or a float, not ndarray"),
        ([np.array(1.0), 0], "element 0: expected an int or a float, not ndarray"),
        ([0, np.complex64(1 + 4j)], "element 1: expected an int or a float, not complex64"),
    ):
        for call in (
            lambda: panel.apply(years, bad),
            lambda: panel.by_reinsurer(years, bad),
            lambda: panel.apply_term(two_path_term(), 2, bad),
            lambda: panel.by_reinsurer_term(two_path_term(), 2, bad),
        ):
            with pytest.raises(TypeError, match=match):
                call()


def scalar_calls(bad):
    panel = StructuralPanel([StructuralReinsurer("Re A", 0.1, 50.0, 0.0)])
    return [
        (lambda: StructuralReinsurer("Re A", bad, 50.0, 0.0), "market_share"),
        (lambda: StructuralReinsurer("Re A", 0.1, bad, 0.0), "capital"),
        (lambda: StructuralReinsurer("Re A", 0.1, 50.0, bad), "recovery"),
        (lambda: StructuralReinsurer("Re A", 0.1, 50.0, 0.0, collateral=bad), "collateral"),
        (lambda: panel.with_line("Re A", "10x10", bad), "line"),
    ]


@pytest.mark.parametrize("bad", [True, False, "0.1", b"0.1", bytearray(b"1"), None, 1 + 0j, [0.1]])
def test_scalars_refuse_booleans_text_bytes_and_complex(bad):
    for call, name in scalar_calls(bad):
        with pytest.raises(TypeError, match="expected an int or a float") as raised:
            call()
        names_argument(raised, name)


def test_scalars_refuse_numpy_booleans_complex_and_zero_dimensional_arrays():
    np = pytest.importorskip("numpy")
    for bad in (
        np.True_,
        np.array(True),
        np.array("1"),
        np.array(b"1"),
        np.array(0.5),
        np.complex64(1 + 4j),
    ):
        for call, _ in scalar_calls(bad):
            with pytest.raises(TypeError, match="expected an int or a float"):
                call()


def test_a_number_too_large_is_an_overflow_not_a_type_error():
    with pytest.raises(OverflowError):
        StructuralReinsurer("Re A", 0.1, 10**400, 0.0)
    with pytest.raises(OverflowError):
        strict_panel().apply(one_layer([25.0, 25.0]), [0, 10**400])


def test_a_count_of_years_is_an_int_not_a_bool():
    np = pytest.importorskip("numpy")
    term = two_path_term()
    for bad in (True, False, np.True_, np.bool_(False), 2.0, np.float64(2.0), "2", None):
        for call in (
            lambda: strict_panel().apply_term(term, bad, [0.0] * 4),
            lambda: strict_panel().by_reinsurer_term(term, bad, [0.0] * 4),
        ):
            with pytest.raises(TypeError, match="expected an int") as raised:
                call()
            names_argument(raised, "n_years")
    for bad in (-1, np.int64(-1), 2**70):
        with pytest.raises(OverflowError):
            strict_panel().apply_term(term, bad, [0.0] * 4)


def every_loss_method(panel, years, term, loss, term_loss):
    """The four loss methods' draws, as lists, for one-year losses `loss`
    and a two-path term's path-major `term_loss`."""
    return [
        draws(panel.apply(years, loss), "credit_loss", "10x10"),
        draws(panel.by_reinsurer(years, loss), "default", "Re A"),
        draws(panel.apply_term(term, 2, term_loss), "credit_loss", "10x10", 2),
        draws(panel.by_reinsurer_term(term, 2, term_loss), "default", "Re A", 2),
    ]


def test_ordered_sequences_give_what_a_list_gives():
    import array
    import collections

    years = one_layer([25.0, 25.0])
    term = two_path_term()
    panel = strict_panel()
    want = every_loss_method(panel, years, term, [0.0, 1.0], [0.0, 0.0, 0.0, 1.0])
    assert want[0] == [0.0, 10.0] and want[3] == [0.0, 1.0]
    for make in (
        tuple,
        collections.deque,
        collections.UserList,
        lambda xs: array.array("d", xs),
        lambda xs: array.array("i", [int(x) for x in xs]),
    ):
        got = every_loss_method(panel, years, term, make([0.0, 1.0]), make([0.0, 0.0, 0.0, 1.0]))
        assert got == want, make
    # Reversed, the defaults move: the order is read, not the keys or a set.
    flipped = every_loss_method(panel, years, term, collections.deque([1.0, 0.0]), [0.0, 0.0, 1.0, 0.0])
    assert flipped[0] == [10.0, 0.0]


def test_numpy_timedelta_is_not_a_number():
    np = pytest.importorskip("numpy")
    duration = np.timedelta64(50, "ns")
    for call, name in scalar_calls(duration):
        with pytest.raises(TypeError, match="expected an int or a float, not timedelta64") as raised:
            call()
        names_argument(raised, name)
    years = one_layer([25.0, 25.0])
    term = two_path_term()
    panel = strict_panel()
    for bad, match in (
        ([0.0, np.timedelta64(1, "ns")], "element 1: expected an int or a float, not timedelta64"),
        (np.array([0, 1], dtype="timedelta64[ns]"), "1-D array of timedelta64"),
    ):
        for call in (
            lambda: panel.apply(years, bad),
            lambda: panel.by_reinsurer(years, bad),
            lambda: panel.apply_term(term, 2, bad),
            lambda: panel.by_reinsurer_term(term, 2, bad),
        ):
            with pytest.raises(TypeError, match=match):
                call()
    for call in (
        lambda: panel.apply_term(term, np.timedelta64(2, "ns"), [0.0] * 4),
        lambda: panel.by_reinsurer_term(term, np.timedelta64(2, "ns"), [0.0] * 4),
    ):
        with pytest.raises(TypeError, match="expected an int, not timedelta64"):
            call()
    # A NumPy float is not a count, nor an unsigned integer out of range.
    with pytest.raises(TypeError, match="expected an int"):
        panel.apply_term(term, np.float32(2.0), [0.0] * 4)


def test_masked_losses_are_refused_before_their_values_are_read():
    np = pytest.importorskip("numpy")
    years = one_layer([25.0, 25.0])
    term = two_path_term()
    panel = strict_panel()
    # Both display [0.0 --]; only the hidden value differs, so reading it
    # would give credit losses [0, 0] for one and [0, 10] for the other.
    hidden_low = np.ma.masked_array([0.0, 0.0], mask=[False, True])
    hidden_high = np.ma.masked_array([0.0, 1.0], mask=[False, True])
    assert str(hidden_low) == str(hidden_high)
    nothing_masked = np.ma.masked_array([0.0, 1.0])
    for bad in (hidden_low, hidden_high, nothing_masked):
        for call in (
            lambda: panel.apply(years, bad),
            lambda: panel.by_reinsurer(years, bad),
        ):
            with pytest.raises(TypeError, match="not a masked array") as raised:
                call()
            names_argument(raised, "industry_loss")
    term_masked = np.ma.masked_array([0.0, 0.0, 0.0, 1.0], mask=[False, False, False, True])
    for call in (
        lambda: panel.apply_term(term, 2, term_masked),
        lambda: panel.by_reinsurer_term(term, 2, term_masked),
    ):
        with pytest.raises(TypeError, match="not a masked array"):
            call()
    # A masked element in a list, and the masked constant as a number.
    with pytest.raises(TypeError, match="element 1: expected an int or a float, not MaskedConstant"):
        panel.apply(years, [0.0, np.ma.masked])
    for call, _ in scalar_calls(np.ma.masked):
        with pytest.raises(TypeError, match="expected an int or a float, not MaskedConstant"):
            call()
    # Unmasked, the same values are read as an ordinary array.
    assert draws(panel.apply(years, np.asarray(nothing_masked)), "credit_loss", "10x10") == [0.0, 10.0]
    assert draws(panel.apply(years, hidden_low.filled(1.0)), "credit_loss", "10x10") == [0.0, 10.0]


def test_a_mapping_set_or_iterator_is_refused_whatever_else_it_claims():
    import collections
    from collections.abc import Iterator, Mapping, Sequence, Set

    class IndexedMapping(dict, Sequence):
        pass

    class Cursor(collections.UserList, Iterator):
        def __init__(self, values):
            super().__init__(values)
            self.cursor = iter(values)

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.cursor)

    class OrderedSet(collections.UserList, Set):
        pass

    years = one_layer([25.0, 25.0])
    term = two_path_term()
    panel = strict_panel()
    # Read by its keys, {0: 1, 1: 0} would give [0, 10], reversing [10, 0].
    indexed = IndexedMapping({0: 1.0, 1: 0.0})
    assert isinstance(indexed, Mapping) and isinstance(indexed, Sequence)
    cursor = Cursor([0.0, 1.0])
    assert isinstance(cursor, Sequence) and iter(cursor) is cursor
    ordered_set = OrderedSet([0.0, 1.0])
    assert isinstance(ordered_set, Sequence) and isinstance(ordered_set, Set)
    for bad, name in ((indexed, "IndexedMapping"), (cursor, "Cursor"), (ordered_set, "OrderedSet")):
        for call in (
            lambda: panel.apply(years, bad),
            lambda: panel.by_reinsurer(years, bad),
            lambda: panel.apply_term(term, 2, bad),
            lambda: panel.by_reinsurer_term(term, 2, bad),
        ):
            with pytest.raises(TypeError, match=f"expected an ordered sequence.*not {name}"):
                call()
    # Nothing was read from the cursor.
    assert list(cursor) == [0.0, 1.0]
    # The plain sequences of the same values are still taken.
    assert draws(panel.apply(years, list(indexed.values())), "credit_loss", "10x10") == [10.0, 0.0]
    assert draws(panel.apply(years, collections.UserList([0.0, 1.0])), "credit_loss", "10x10") == [0.0, 10.0]


def test_an_array_that_is_also_a_mapping_set_or_iterator_is_refused():
    np = pytest.importorskip("numpy")
    from collections.abc import Iterator, Mapping, Sequence, Set

    class ArrayCursor(np.ndarray, Sequence, Iterator):
        def __iter__(self):
            return self

        def __next__(self):
            return next(self.cursor)

    class ArrayMapping(np.ndarray, Mapping, Sequence):
        def __iter__(self):
            return iter(range(len(self)))

    class ArraySet(np.ndarray, Set, Sequence):
        pass

    years = one_layer([25.0, 25.0])
    term = two_path_term()
    panel = strict_panel()
    for values, term_values in (([0.0, 1.0], [0.0, 0.0, 0.0, 1.0]),):
        # Stored order gives [0, 10]; iterating the cursor would give [10, 0].
        cursor = np.array(values).view(ArrayCursor)
        cursor.cursor = iter(values[::-1])
        term_cursor = np.array(term_values).view(ArrayCursor)
        term_cursor.cursor = iter(term_values[::-1])
        cases = [
            (cursor, term_cursor, "ArrayCursor"),
            (np.array(values).view(ArrayMapping), np.array(term_values).view(ArrayMapping), "ArrayMapping"),
            (np.array(values).view(ArraySet), np.array(term_values).view(ArraySet), "ArraySet"),
        ]
        for bad, bad_term, name in cases:
            for call in (
                lambda: panel.apply(years, bad),
                lambda: panel.by_reinsurer(years, bad),
                lambda: panel.apply_term(term, 2, bad_term),
                lambda: panel.by_reinsurer_term(term, 2, bad_term),
            ):
                with pytest.raises(TypeError, match=f"not {name}, which is a mapping, a set or an iterator"):
                    call()
        # Neither cursor was advanced.
        assert list(cursor) == values[::-1]
        assert list(term_cursor) == term_values[::-1]
    # A plain 1-D array and a list are still read in stored order.
    assert draws(panel.apply(years, np.array([0.0, 1.0])), "credit_loss", "10x10") == [0.0, 10.0]
    assert draws(panel.apply(years, [0.0, 1.0]), "credit_loss", "10x10") == [0.0, 10.0]
