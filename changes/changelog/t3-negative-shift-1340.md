### Distributions and probability

- `Affine` takes a negative shift, so a severity may have its origin below
  zero (a lognormal or a gamma with three parameters): Python
  `Affine(x, shift=-100.0)`, R `affine_distribution(x, shift = -100)`. Its
  mean, variance, raw moments, distribution function, quantiles and draws
  are those of the loss as it is, and so are `lev` and `stop_loss` at any
  argument (`lev(l)` is `l` at or below the lower end of the support, and
  `lev(l) + stop_loss(l)` is the mean), so `tvar` holds where the quantile
  is negative. A layer attaches at zero or above: a negative attachment is
  read as zero, as an `Affine` always read it, and the layer from zero
  pays the positive part of the loss. The saved document reads a negative shift
  back, and `fit_targets_wrapped` takes a fixed one in `Wrapper::Affine`
  (the shift itself is not estimated, and a mean or a quantile target
  stays positive). A shift that is not negative gives what it did (#1340).
- `Distribution::lower_bound()` gives the lower end of a distribution's
  support and `Distribution::require_non_negative(name)` fails for one
  that can be negative, with an error that names the argument and gives
  the lower end. Policy limits start at their lowest limit when it lies
  below the base severity's lower end. Breaking: `Truncated::new`,
  `PolicyLimits::new`, `Affine::new` (for its inner severity),
  `Grid::local_moment`,
  `Grid::rounding` and `Grid::lower` now refuse a distribution that can be
  negative, which is an `Affine` with a negative shift, a generalised
  Pareto from a negative location, a mixture that holds one, and for the
  two grid builders that take any distribution a normal or draws with a
  negative value. Until now the two wrappers and the grids took a
  generalised Pareto from a negative location and gave the results of a
  loss from zero. A saved document that holds `truncated`,
  `policy_limits` or `affine` over a `generalized_pareto` with a negative
  location, which a build before this one could write, is refused when
  read (#1340).
- Breaking: the `lev` and `stop_loss` of a generalised Pareto from a
  negative location are those of the loss as it is. `lev` was the limited
  value of the positive part, so `lev(l) + stop_loss(l)` was not the mean
  (a unit exponential from -1 gave `exp(-1)` at `l = 1`, with a mean of
  0). Its layers are unchanged, and its skewness and excess kurtosis are
  now those of the same law from zero; those of a mixture that holds a
  component which can be negative are NaN (#1340).

### Aggregate and reinsurance

- The functions that read a loss from zero up refuse a severity that can
  be negative, with the lower end of its support in the error:
  `recommend_grid`, `fft_auto`, `recommend_portfolio_grid`, `audit_grid`,
  `validate_grid`, `audit_portfolio_grid`, `AttritionalClass::new`,
  `program_occurrence_exceedance` and the ceded and net views of
  `program_occurrence_pml`. `CollectiveModel::mean` and `variance` are of
  the losses as they are under such a severity (#1340).

### Pricing

- `SeverityCurve::new`, `TabulatedCurve::from_severity`, `ilf`,
  `loss_elimination_ratio` and `InsuranceCharge::from_severity` refuse a
  severity that can be negative, with the lower end of its support in the
  error (#1340).
