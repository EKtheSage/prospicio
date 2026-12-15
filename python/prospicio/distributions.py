"""Distributions: parametric, discretized and sampled representations, claim
counts, and the joint predictive distribution every model returns."""

from .prospicio_native import (
    Affine,
    Beta,
    Binomial,
    Burr,
    ChfDistribution,
    Count,
    Custom,
    Discrete,
    DiscretizationReport,
    Gamma,
    GeneralizedPareto,
    Grid,
    GroupedFit,
    InverseGamma,
    InverseGaussian,
    Kappa,
    Kumaraswamy,
    LevDistanceFit,
    LogAffinePareto,
    Loglogistic,
    Exponential,
    Lognormal,
    Mixture,
    NegativeBinomial,
    NormalInverseGaussian,
    Normal,
    Ogive,
    Pareto,
    PiecewisePareto,
    Poisson,
    PolicyLimits,
    PredictiveDistribution,
    Sampled,
    SeverityFit,
    SizeOfLoss,
    Stable,
    TargetFit,
    TemperedStable,
    Truncated,
    Tweedie,
    TweediePower,
    VarianceGamma,
    Weibull,
    claim_count,
    fit_curves,
    ks_bootstrap,
    fit_grouped,
    fit_lev_distance,
    fit_severity,
    fit_targets,
    count_from_json,
    count_to_json,
    from_json,
    goodness_of_fit,
    invert_chf,
    grouped_goodness_of_fit,
    local_pareto_to_piecewise,
    product_limit,
    provenance_from_json,
    to_json,
)

__all__ = [
    "Lognormal",
    "Gamma",
    "Tweedie",
    "Weibull",
    "Loglogistic",
    "Exponential",
    "InverseGamma",
    "InverseGaussian",
    "Burr",
    "Beta",
    "Kumaraswamy",
    "Kappa",
    "PolicyLimits",
    "Truncated",
    "Affine",
    "SizeOfLoss",
    "Mixture",
    "Custom",
    "from_scipy",
    "Pareto",
    "PiecewisePareto",
    "LogAffinePareto",
    "GeneralizedPareto",
    "Poisson",
    "NegativeBinomial",
    "Binomial",
    "Count",
    "claim_count",
    "SeverityFit",
    "fit_severity",
    "product_limit",
    "goodness_of_fit",
    "fit_curves",
    "ks_bootstrap",
    "GroupedFit",
    "fit_grouped",
    "grouped_goodness_of_fit",
    "LevDistanceFit",
    "fit_lev_distance",
    "TargetFit",
    "fit_targets",
    "local_pareto_to_piecewise",
    "Grid",
    "DiscretizationReport",
    "Discrete",
    "Normal",
    "Ogive",
    "ChfDistribution",
    "invert_chf",
    "Stable",
    "NormalInverseGaussian",
    "TemperedStable",
    "TweediePower",
    "VarianceGamma",
    "Sampled",
    "PredictiveDistribution",
    "provenance_from_json",
    "count_to_json",
    "count_from_json",
    "to_json",
    "from_json",
]


def from_scipy(frozen) -> Custom:
    """Use a frozen continuous SciPy distribution as a severity.

    Parameters
    ----------
    frozen : scipy.stats frozen continuous distribution
        One scalar law on the real line, such as
        ``scipy.stats.invweibull(5, scale=100)``.
        Supply the distribution after fixing its parameters, including any
        location and scale. Discrete laws and arrays of parameters are
        unsupported. Use ``vonmises_line`` for the circular von Mises law.

    Returns
    -------
    Custom
        A single-threaded severity backed by the law's ``cdf``, ``sf`` and
        ``ppf``. Its support runs from ``lower_bound`` to ``upper``, including
        infinite endpoints. A layer attaches at zero or above and pays only
        positive excess. For signed losses, pass a positive ``zero_index`` to
        ``Grid.rounding`` to leave room below zero. A grid starting at zero
        rejects a negative lower bound. For an annual FFT, choose the
        annual ``zero_index`` separately to allow for several negative claims.

    Notes
    -----
    SciPy is needed only when calling this function. The law supplies its
    statistics, including infinite moments and undefined shape statistics
    (``nan``). The adapter checks known moment boundaries and fills missing
    ``kappa4`` statistics from ``Kappa``. Accuracy otherwise depends on SciPy,
    which computes some statistics by numerical integration.
    Layer moments integrate the survival function
    over the layer, so a finite cap works even under an infinite mean.
    Each evaluation calls Python. Prefer a native family when speed matters.

    Raises
    ------
    ImportError
        If SciPy is missing.
    TypeError
        If the argument is not a frozen continuous SciPy law.
    ValueError
        If the parameters do not give one valid scalar distribution.

    Examples
    --------
    >>> from scipy import stats
    >>> from prospicio.distributions import from_scipy, Grid, Poisson
    >>> from prospicio.aggregate import fft
    >>> severity = from_scipy(stats.betaprime(3, 6, scale=100))
    >>> round(severity.mean(), 6)
    60.0
    >>> grid, _ = Grid.rounding(severity, 5.0, 1024)
    >>> annual, _ = fft(Poisson(2.0), grid, 1024)
    >>> signed, _ = Grid.rounding(from_scipy(stats.norm()), 0.5, 33, zero_index=16)
    >>> signed.origin
    -8.0
    >>> annual, _ = fft(Poisson(2.0), signed, 129, zero_index=64)
    >>> annual.origin
    -32.0
    """
    import numpy as np

    try:
        from scipy import stats
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
        raise ImportError("from_scipy requires SciPy. Install it with pip install scipy.") from exc

    # SciPy exports rv_continuous but keeps its frozen class private.
    if not isinstance(frozen, type(stats.norm())) or not isinstance(
        frozen.dist, stats.rv_continuous
    ):
        raise TypeError("expected a frozen continuous scipy.stats law, e.g. scipy.stats.gamma(2)")
    if frozen.dist.name == "vonmises":
        raise ValueError("the circular vonmises cdf can exceed 1. Use scipy.stats.vonmises_line.")
    lo, hi = frozen.support()
    if np.ndim(lo) or np.ndim(hi):
        raise ValueError("expected one scalar SciPy distribution, not an array of parameters")
    if np.isnan(lo) or np.isnan(hi) or lo >= hi:
        raise ValueError(f"invalid support [{lo}, {hi}]. Check the shape, location and scale.")

    return Custom._from_scipy(frozen, (lo, hi), _scipy_statistics(frozen, lo, hi))


def _scipy_statistics(frozen, lo, hi):
    """Use the law's statistics, accounting for known moment domains."""
    import numpy as np

    def arg(i, name, default=None):
        value = frozen.args[i] if i < len(frozen.args) else frozen.kwds.get(name, default)
        return float(value)

    # SciPy's raw moment() can integrate a divergent tail to a finite
    # number. Use its mean, variance and standardized moments together.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mean, variance, skew, kurt = map(float, frozen.stats(moments="mvsk"))
    family = frozen.dist.name
    if family == "kappa4" and np.isnan([mean, variance, skew, kurt]).any():
        # SciPy 1.18 can omit even finite moments when h is negative.
        # Its shape order is h, k. Hosking's is k, h.
        kappa = Kappa(arg(2, "loc", 0), arg(3, "scale", 1), arg(1, "k"), arg(0, "h"))
        if np.isnan(mean):
            mean = kappa.mean()
        if np.isnan(variance):
            variance = kappa.variance()
        if np.isnan(skew):
            skew = kappa.skewness()
        if np.isnan(kurt):
            kurt = kappa.excess_kurtosis()

    # An inverse power of a gamma variate has moments only below its
    # tail index. SciPy can continue the gamma function past that point.
    # The t and Tukey laws have two power tails. A symmetric distribution
    # can have neither a mean nor a third moment despite reported zeros.
    index = np.inf
    if family == "invweibull":
        index = arg(0, "c")
    elif family == "gengamma" and (c := arg(1, "c")) < 0:
        index = -arg(0, "a") * c
    elif family in ("t", "nct"):
        index = arg(0, "df")
    elif family == "tukeylambda" and (lam := arg(0, "lam")) < 0:
        index = -1 / lam
    if index <= 1:
        mean = np.inf if np.isfinite(lo) else np.nan
    if index <= 2:
        variance = np.nan if np.isnan(mean) else np.inf
    if index <= 3:
        skew = np.nan
    if index <= 4:
        kurt = np.nan

    if np.isfinite(lo) and np.isposinf(hi):
        # Some one-sided families (e.g. burr12) use NaN for divergence.
        if np.isnan(mean):
            mean = np.inf
        if np.isnan(variance) or np.isinf(mean):
            variance = np.inf
    # The sign of an infinite mean determines which side a cap can fix.
    if np.isinf(mean) and family in ("levy_l", "crystalball"):
        mean = -np.inf
    if family == "landau":
        mean = variance = np.inf
    if family == "levy_stable" and arg(0, "alpha") <= 1 and abs(arg(1, "beta")) == 1:
        mean = np.copysign(np.inf, arg(1, "beta"))
    if not np.isfinite(variance) or not np.isfinite(skew):
        skew = kurt = np.nan
    if not np.isfinite(kurt):
        kurt = np.nan
    return [mean, variance, skew, kurt]
