# Design note: risk measures, dependence and allocation

Status: **In progress** · v0.4 · Depends on: `distributions.md`, `predictive-distribution.md` · Lane: Probability

## Goal

Measure the risk of any result (reserve, aggregate loss, tower net),
combine results under a dependence structure, and split a portfolio's risk
back to its parts. All of it works on the representations `prospicio-prob`
already has: sampled draws, grids, and the joint `PredictiveDistribution`.

| Piece | Module | Works on |
|---|---|---|
| VaR, TVaR | `risk` | sorted draws (done) |
| Distortion risk measures | `distortion` | sorted draws, discrete distributions, grids |
| Allocation (co-measures) | `PredictiveDistribution::allocate` | `PredictiveDistribution` |
| Copulas | `copula` | uniforms per simulation, then marginals |
| Iman-Conover | `copula` | reorders existing draws |
| EVT tails | `evt` | sorted draws (peaks over threshold) |

## What exists

- `prospicio_prob::risk::{var_sorted, tvar_sorted}`.
- The excess of a quantile and of a TVaR over the mean (#1343), the
  capital measure "the 99.5th percentile less the expected loss".
  `Empirical::var_excess(p)` is `var(p) - mean` and `tvar_excess(p)` is
  `tvar(p) - mean`, with `var_excess_with` and `tvar_excess_with` under a
  `QuantileMethod` or a `TvarMethod`; each fails as the measure it is built
  on does. The word is the one `TailRow::excess` already uses for a
  quantile less the mean. On a `PredictiveDistribution` they read the
  total, as `var` and `tvar` do. `StatisticsGrid::var_excess_levels` and
  `tvar_excess_levels` (levels in percent, none by default, and not
  required to be among the percentiles or the TVaR levels) add the cells
  `"Percentile <q> - Mean"` after the percentiles and `"TVaR <q> - Mean"`
  after the TVaRs, before mean ± k SD, with `<q>` written as the other
  cells write it. A grid without them gives the table it gave, name for
  name and bit for bit. One rule holds on every path that computes the
  cells: an excess cell is that table's reading of the measure less that
  table's `"Mean"`. So `of` and the bootstrap (`bootstrap_se`, each
  resample's own quantile less its own mean) read the grid's quantile and
  TVaR methods less the mean of the draws, equal to the `Empirical`
  methods; `co_statistics` reads the item at the driver's rank less the
  item at the driver's mean (its `"Mean"`), since its cells are selections
  by rank and not the grid's methods; and the book's distribution
  (`time-value.md`, decisions 26 and 27) reads each deal less the deal's
  own mean and turns the cell back with the others on the lower tail. Not
  built: a variant of `LevelMeasure`, an allocation by these measures and
  closed forms on `Distribution`, where a caller has `quantile(p) -
  mean()`. Python `Sampled.var_excess(p, method)` and `tvar_excess(p,
  method)`, the same without `method` on `PredictiveDistribution`, and
  the keywords `var_excess_levels` and `tvar_excess_levels` of
  `statistics`, `co_statistics`, `bootstrap_se` and
  `DealBook.distribution`. R `var_excess()` and `tvar_excess()`, generics
  with methods for a `sampled` and a `predictive_distribution`, and the
  same two arguments, last so that calls by position still work, on
  `statistics()`, `co_statistics()`, `bootstrap_se()` and
  `book_distribution()`.
- `prospicio_prob::Distortion`: `Tvar(p)`, `Wang(λ)`, `ProportionalHazard(ρ)`,
  `DualPower(β)`, `Exponential(k)`, and the families of Mildenhall and
  Major (*Pricing Insurance Risk*, 2022) and CAS Monograph 15: `Ccoc(r)`
  (constant cost of capital), `BiTvar`, `WeightedTvar`, `CappedLinear`,
  `CappedLogLinear`, `Lep`, `LinearYield`, `Beta`, `Mixture`, `Minimum`
  and `Convex` (the concave hull of `(s, g)` points, for distortions read
  off cat bond or credit spreads). Methods `g`, `g_inv`, `g_dual` (the
  bid), `mass` (`g(0+)`), `weights(n)`, `apply_sorted`, `apply_discrete`,
  `apply_discrete_dual`, `family()` (the constructor's name) and
  `parameters()` (the scalar parameters by name, empty for the composite
  families; #205); `Empirical::distortion` and `Grid::distortion`. Python
  `Distortion.family` and `Distortion.parameters`, R `d@kind` and
  `d@parameters`.
- `distortion::calibrate(Family, values, probs, premium)`: the member of a
  one-parameter family (`Family::STANDARD` is CCoC, PH, Wang, dual and
  TVaR) whose price is the premium. Python `prospicio.risk.calibrate`, R
  `calibrate_distortion()`; both cap the loss at `assets` when given.
- `PredictiveDistribution::allocate(&Distortion)`: co-measure allocation
  of the total's risk measure to the components (CoTVaR for `Tvar`).
- `PredictiveDistribution::capital(&Distortion, AllocationMethod)` in
  `prospicio_prob::capital`: the total's measure, each component's stand-alone
  measure and an allocation by `Euler`, `Covariance`, `CovarianceMargin`,
  `Proportional`, `Marginal` (Merton–Perold) or `Shapley`, with the
  diversification benefit overall and per component.
  `PredictiveDistribution::shapley_with(cost)` is the Shapley value of any
  cost of a sub-portfolio's draws (#369). `haircut(total, measure, level)`
  and `equal_risk(total, measure)` allocate an exogenous total by
  stand-alone VaR, TVaR or EPD at one level (`LevelMeasure`,
  `LevelAllocation`; #369).
- `prospicio_prob::copula`: the `Copula` trait, `GaussianCopula`,
  `StudentTCopula`, and `copula::simulate` to join marginals into a
  `PredictiveDistribution`. `prospicio_math` gained `linalg::cholesky`,
  `special::beta_inc` and `special::student_t_cdf` for them.
- `copula::iman_conover(&pd, correlation, seed)`: reorders each
  component's draws to a target correlation.
- `ArchimedeanCopula` (Clayton, Gumbel, Frank, Joe), exchangeable in any
  dimension.
- `NestedArchimedeanCopula` (decided 2026-10-14): a tree of `NestedNode`s,
  each with its `θ`, its leaves (0-based dimensions) and its children, so
  groups of lines can depend more strongly within than across. One family
  throughout, Clayton or Gumbel; each child's `θ` at least its parent's
  (the sufficient nesting condition, McNeil 2008), so Kendall's tau between
  two dimensions is that of the node where they first meet. The cdf
  recurses, `ψ(Σ_leaves ψ⁻¹(u_j) + Σ_children ψ⁻¹(C_child))`. Python
  `NestedArchimedeanCopula(family, (theta, [members]))` with members
  dimensions or nodes; R `nested_archimedean_copula(family, nac_node(theta,
  leaves, children))` with 1-based leaves.
- The copulas' saved document (#1317, `prospicio_prob::copula_serial`).
  `format: "risk_rs.copula"`, `format_version: 1` (checked as the severity
  and count documents are) and a `family`: `gaussian` (`dim`, `factor`),
  `student_t` (`dim`, `factor`, `nu`), `archimedean` (`generator`, `theta`,
  `dim`) and `nested_archimedean` (`generator` and a `root` node of `theta`,
  `leaves` and `children`, nested to at most 63 levels, the nodes on the
  path from the root to the deepest node: `serde_json` reads 127 levels of
  nesting and each level of the tree takes two, so `to_json` refuses a
  deeper tree, which `NestedArchimedeanCopula::new` still builds, rather
  than write a document `from_json` cannot read). The elliptical copulas
  save the Cholesky factor, row-major, and not the correlation matrix: only
  the factor is stored, and `L Lᵀ` followed by a new factorisation gave a
  different factor in 288 of 600 random matrices tried
  (`knowledge/findings/cholesky-factor-round-trip.md`), so only the factor
  reloads bit for bit, through `from_factor`. A document with `correlation`
  (row-major) and no `factor`, for one written by hand or by another
  program, is read through `new` with its validation; both keys, or
  neither, is an error, and either key counts as given when it is
  present, whatever it holds; any other key a family does not use is
  ignored. A reader does not know the family in advance, so
  the module adds `AnyCopula`, a `#[non_exhaustive]` enum over the four
  types (six with the vines, below) with `From` for each, the `Copula`
  trait by dispatch, `to_json` and `from_json`; each type also has its own
  `to_json`, which returns a `Result` for the enum and the nested type (the
  depth) and a `String` for the others. Every object is
  rebuilt through its validated constructor. Python `to_json()` on each
  class and `risk.copula_from_json(text)`, which returns the class of the
  document's family. R `copula_to_json(copula)` and
  `copula_from_json(text)` (#1325), which returns the package's one
  `copula` class; the R crate's own enum over its copulas also holds the
  vines, so it converts to and from `AnyCopula`.
  The `Copula` trait has a provided method `document() -> Option<String>`
  (#1344) for code that holds a `&dyn Copula` and records what it
  simulated: the six types and `AnyCopula` return their document (`None`
  for a nested tree too deep to save), and any other copula keeps the
  default `None`. `prospicio_aggregate::attritional_losses` writes it to
  its provenance and its input hash.
- The vines' saved document (#1318): two more families of the same
  document at format version 1. A new family is a new `family` string and
  not a new version, as for the severity document (`distributions.md`): a
  reader that does not know it refuses it by name. `vine`, a C- or D-vine
  (`VineCopula`): `kind` (`canonical` or `drawable`, as `VineKind`, not
  Python's `"c"` and `"d"`), `order` (0-based, as `VineCopula::new` takes
  it), `trunc_level` and `pairs`. `r_vine` (`RVineCopula`): `matrix`, a
  list of `d` rows of `d` integers in vinecopulib's convention, 1-based,
  as `RVineCopula::matrix()` gives it and `RVineCopula::new` takes it, 0
  in the rows of the trees not kept, so a matrix pasted from pyvinecopulib
  reads as it is; `trunc_level` and `pairs`. The reader does not read the
  rows of the trees not kept or the entries below the antidiagonal, so a
  full matrix with a lower `trunc_level` is accepted and written back with
  0 there. Each takes the index base of
  its constructor rather than one convention for both. `pairs` is a list
  per tree of pair objects `{"family", "parameter", "rotation"}` with
  `family` as `PairFamily::name` and `nu` added for `student`; every pair
  writes all three keys (independence parameter 0 and rotation 0).
  `trunc_level` is the number of trees in `pairs`, redundant but checked:
  a document where the two differ is refused, so a hand-edited one that
  drops a tree fails loudly. No `dim` key: the order or the matrix gives
  it. Every object is rebuilt through its validated constructor
  (`PairCopula::new`, `PairCopula::student(parameter, nu)` for the
  Student t, whose `nu` is required and whose rotation must be 0, then
  `VineCopula::new` or `RVineCopula::new`); integers are non-negative
  whole numbers, rotations fit 16 bits, and anything else is an error
  that names the key. A C- or D-vine reloads as a `VineCopula`; the reader
  converts nothing between the two families. A vine is at most four levels
  of JSON deep, so both types' `to_json` return a `String`. Both implement
  `Copula::document`, which changes recorded output and not draws:
  `attritional_losses` with a vine copula records the vine's document in
  its provenance and its input hash, where it recorded `dimension d`.
  Python `to_json()` on `VineCopula` and `RVineCopula`, and
  `copula_from_json` returns the class of the family; R `copula_to_json()`
  writes a vine and `copula_from_json()` reads one into the package's
  `copula` class. A fitted vine (`VineFit`) has no document.
- The nearest correlation matrix (#1341, `prospicio_prob::correlation`).
  `nearest_correlation(matrix, dim)` and `nearest_correlation_with(matrix,
  dim, min_eigenvalue, tolerance, max_iterations)` return a
  `NearestCorrelation`: the nearest matrix in the Frobenius norm that is
  symmetric, has a unit diagonal and has every eigenvalue at or above a
  floor, with its distance from the matrix given (the Frobenius norm of
  the change), the largest change of an entry, the smallest eigenvalue
  before and after, the sweeps run and whether they converged. Nothing
  repairs a matrix silently: `GaussianCopula::new` and
  `StudentTCopula::new` keep refusing an invalid one, so a repair is a step
  the caller takes and can inspect. The method is Higham's alternating
  projections with Dykstra's correction (Higham 2002, "Computing the
  nearest correlation matrix: a problem from finance", IMA Journal of
  Numerical Analysis 22, algorithm 3.3). One projection sets the diagonal
  to 1; the other raises the eigenvalues below `min_eigenvalue` to it,
  through `linalg::symmetric_eigen`. With a floor of zero that is Higham's
  projection onto the positive semi-definite matrices, whose result is
  singular whenever the matrix given, made symmetric and with its diagonal
  set to 1, is not positive semi-definite, so the constructors' Cholesky
  factorisation refuses it or accepts it only by rounding. The matrices
  with eigenvalues at or above a positive floor are a convex set too, so
  the same iteration converges to the nearest of them, which is positive
  definite: the default floor is `1e-8` (with a tolerance of `1e-10` and at
  most 1000 sweeps), and a floor must be below 1, where only the identity
  is left. The iteration stops when two Frobenius norms are each at most
  the tolerance times the norm of the unit-diagonal iterate: its change
  over a sweep, and its distance from the clipped iterate, as in Higham's
  test. The change alone is not enough: where the iteration is slow, as
  with entries far outside `[-1, 1]`, it is small long before the two
  iterates meet (on a 4 by 4 matrix with entries of about 20, at a
  tolerance of `1e-6`, it stops after 51 sweeps `2.5e-5` from the answer,
  where both stop after 205, `1.4e-7` away). The tolerance is relative, so
  it must be below 1: at 1 or more it asks for no digit of the result
  (the 0.9, 0.9, -0.9 matrix stopped on its first sweep). Reaching the
  sweep limit is reported by `converged()` and is not an error. The matrix
  given need not be symmetric or have a unit diagonal: the iteration starts
  from `(A + Aᵀ) / 2` with its diagonal set to 1. The diagonal given cannot
  change the answer, since it adds the same constant to the squared
  distance of every matrix with a unit diagonal, and started from it the
  iteration took about as many sweeps as the diagonal was below zero. The
  eigenvalue before is that of `(A + Aᵀ) / 2`, and the distance and the
  largest change are from the matrix as given. The result is the last
  clipped iterate scaled to a unit diagonal, `x_ij / sqrt(x_ii x_jj)`, and
  not the unit-diagonal iterate: the scaling is a congruence, which leaves
  the smallest eigenvalue below the floor by a share of the floor of at
  most the tolerance times the norm, where the unit-diagonal iterate ended
  0.5% to 28% below a floor of `1e-8` on the matrices tried
  (`knowledge/findings/nearest-correlation-floor.md`). What is left
  (`4e-11` under a floor of 0.5 on Higham's matrix, and the whole floor
  where entries of `1e8` round it away) is closed by mixing in the
  identity: `(1 − t) C + t I` keeps the unit diagonal and has the
  eigenvalues `(1 − t) λ + t`, and `t` is the smallest that takes them to
  the floor. So the result is at the floor to rounding under any floor and
  tolerance, also at the sweep limit. It is exactly symmetric with a
  diagonal of exactly 1 and entries in `[-1, 1]`, which the constructors
  test exactly, and the smallest eigenvalue reported is computed from the
  matrix returned. Its entries are right to about the tolerance, or to
  about `1e-15` times the largest absolute entry given where that is more,
  since Dykstra's correction grows to the size of the entries. A matrix
  that passes already (symmetric, a diagonal of exactly 1, entries in
  `[-1, 1]`, the smallest eigenvalue at or above the floor) is returned bit
  for bit with no sweep and `changed()` false. That test is against the
  floor and not against the constructors: a positive definite matrix
  whose smallest eigenvalue is `1e-9` is moved under the default. It is
  made to the accuracy of the eigenvalue routine (64 ulps times the
  dimension), so a result given back with its floor is not moved again,
  and a valid singular matrix passes under a floor of zero. Refused: a
  `dim` of zero, a length other than `dim × dim`, an entry that is not
  finite or entries whose squares overflow, a floor outside `[0, 1)`, a
  tolerance outside `(0, 1)`, and a sweep limit of zero. Weights and fixed
  entries (Higham's weighted norm) are out of scope. Python
  `risk.nearest_correlation(matrix, *, min_eigenvalue, tolerance,
  max_iterations)` returns a dict with `matrix` as a 2-d array; R
  `nearest_correlation()` returns a list with `matrix` as a matrix under
  the dimension names of the one given.
- A correlation matrix between classes, expanded to their members (#1342,
  `prospicio_prob::correlation`). `expand_correlation(classes, n_classes,
  class_of, within)` returns an `ExpandedCorrelation`: the matrix between
  the members, with 1 on the diagonal, `within[c]` between two different
  members of the same class `c` and `classes[c][d]` between members of the
  different classes `c` and `d`. `class_of` holds the class index of each
  member, in member order, and `within` one value per class. A class may
  have no member, and the value of `within` for a class with fewer than two
  members is not used. The eigenvalues of the member matrix follow from its
  blocks: a vector that is zero outside one class and sums to zero is an
  eigenvector with the eigenvalue `1 − within[c]`, `n_c − 1` times for a
  class of `n_c` members, and on the vectors that are constant on each
  class the matrix acts as the reduced matrix `B` over the classes that
  have members, with `B[c][c] = 1 + (n_c − 1) within[c]` and
  `B[c][d] = sqrt(n_c n_d) classes[c][d]`. So the member matrix is
  positive definite exactly when `within[c] < 1` for every class with two
  or more members and `B` is positive definite, which is what
  `is_positive_definite()` reports, from a Cholesky factorisation of `B`
  and not of the member matrix: within rounding of the boundary a copula's
  own factorisation can decide the other way. A grid test over classes of
  1, 2 and 4 members confirms the eigenvalues to `1e-12` and the flag
  against `linalg::cholesky` on the member matrix
  (`knowledge/findings/block-correlation-eigenvalues.md`). Definiteness is
  reported and not refused, so that a caller can pass the matrix to
  `nearest_correlation` on purpose; nothing repairs it for the caller.
  `defect()` is `None` for a positive definite matrix and else the first
  reason that applies, in words, for the first class it applies to: a
  within-class correlation of 1 in a class of two or more members; a
  within-class correlation too low for its class, at or below
  `−1 / (n_c − 1)`, where `B[c][c]` is zero or less (the matrix is singular
  at the bound); or a reduced matrix that is not positive definite, which
  is to say correlations between classes that are too strong for those
  within them, or for one another. The reasons name the size of the class
  and its value and not its index, which counts from zero in Rust and
  Python and from one in R. Refused, as bad input: a class matrix that is
  empty or of the wrong length, has an entry that is not finite or outside
  `[-1, 1]`, a diagonal that is not exactly 1 or is not exactly symmetric
  (the tests of the copula constructors short of the factorisation, with
  the finite test first so that a NaN is not reported as asymmetry);
  `within` not one value in `[-1, 1]` per class, the classes without
  members included; `class_of` empty or with an index at or above
  `n_classes`. The class matrix itself need not be positive definite, and
  its diagonal is tested and not used. Python `risk.expand_correlation(
  classes, class_of, within)` takes zero-based class indices and `within`
  as one float for every class or a sequence with one per class, and
  returns a dict with `matrix` as a 2-d array, `is_positive_definite` and
  `defect` (`None` when there is none). R `expand_correlation(classes,
  class_of, within)` takes one-based indices, or a factor or character
  vector matched against the dimension names of `classes` (a factor by its
  labels, never by its codes, since the order of its levels need not be the
  matrix's), and returns a list with `matrix` under the names of `class_of`
  when it has them, `is_positive_definite` and `defect` (`NA` when there is
  none). A `within` of one value per class that has names is matched by
  them against the same dimension names, and refused when `classes` has
  none or a class has no name among them: read by position, values named
  in another order than the matrix would go to the wrong classes and give
  a plausible matrix.
- `prospicio_prob::vine` (decided 2026-10-14): `PairCopula` (independence,
  Gaussian, Student t (#568), Clayton, Gumbel, Frank, Joe; Clayton, Gumbel
  and Joe rotated by 90, 180 or 270 degrees) with its cdf, density, `h₂(u | v) = ∂C/∂v`,
  `h₁(v | u) = ∂C/∂u` and their inverses, and `VineCopula`, a C- or D-vine
  over an order with `pairs[t]` per tree. Each edge's first argument is its
  earlier variable in the order; fewer trees truncate the vine. It
  implements `Copula`, so `simulate` and the two-line coupling take it.
  Python `PairCopula`, `VineCopula` (`log_density`, `inverse_rosenblatt`);
  R `pair_copula()`, `vine_copula()`, `copula_log_density()`.
- `prospicio_prob::rvine` (#568): `RVineCopula`, any regular vine from
  its R-vine matrix in vinecopulib's convention (1-based, the order on the
  antidiagonal, 0 below it and in a truncated vine's missing rows) and its
  pair copulas by tree and column, with `log_density`,
  `inverse_rosenblatt` (uniforms by variable, as pyvinecopulib's),
  `matrix`, `edge(t, j)` and `n_parameters`; it implements `Copula`, and
  a C- or D-vine converts to it (`From<&VineCopula>`). Python
  `RVineCopula`, `VineCopula.to_rvine()`; R `rvine_copula()`,
  `rvine_structure()`.
- `prospicio_prob::vine_fit` (#568): `pseudo_observations`, `kendall_tau`
  (tau-b, Knight's `O(n log n)`), `fit_pair` (one family and rotation by
  maximum likelihood, a `PairFit` with its log-likelihood, AIC and BIC),
  `independence_p_value` and `select_pair` (`PairSelect`: the families,
  AIC or BIC and an optional independence test). Python `fit_pair`,
  `select_pair`, `kendall_tau`, `pseudo_observations`, `PairFit`; R
  `fit_pair_copula()`, `select_pair_copula()`, `kendall_tau()`,
  `pseudo_obs()`. `fit_vine` fits a vine on a given matrix tree by tree
  and `select_vine` chooses its structure too (`VineSelect`: the pair
  choice and a truncation level; `VineFit` with the log-likelihood, AIC
  and BIC). Python `fit_vine`, `select_vine`, `VineFit`; R
  `fit_vine_copula()`.
- `Copula::cdf(&u)`, the copula's distribution function: the Archimedean
  copulas' `ψ(Σ ψ⁻¹(u_j))` in any dimension (with
  `ArchimedeanCopula::inverse_generator`), the Gaussian copula's
  `Φ₂(Φ⁻¹u, Φ⁻¹v; ρ)` in two, and an error elsewhere (the t copula, a
  Gaussian in more dimensions). `prospicio_math::special::
  bivariate_norm_cdf` is Genz's BVND. Python `cdf` on the copula classes,
  R `copula_cdf()`. The two-line aggregate's copula coupling builds on it.
- `prospicio_prob::evt`: `Gpd` (generalized Pareto, with a maximum likelihood
  `Gpd::fit`, an optional location, and closed-form layer moments as a
  `Severity`; see `pareto.md`) and `PotTail`, a peaks-over-threshold tail fitted to the
  draws above an empirical quantile, with VaR and TVaR beyond the draws.
- Python `prospicio.risk` (`Distortion`, `allocate`, the three copula
  classes, `simulate`, `iman_conover`) and R (`distortion`,
  `risk_measure`, `allocate`, `gaussian_copula`, `t_copula`,
  `archimedean_copula`, `copula_sample`, `copula_simulate`,
  `iman_conover`), and for EVT, Python `Gpd` and `PotTail` and R
  `gpd_fit` and `pot_tail` (with `VaR` and `TVaR` methods).

- Spectral measures with exponential risk aversion,
  `Distortion::Exponential(k)`: `g(s) = (1 - e^(-ks)) / (1 - e^(-k))`.
- Exponential-utility measures, which are not distortions:
  `risk::entropic` (`(1/θ) log E e^(θX)`, convex but not positively
  homogeneous) and `risk::esscher` (the Esscher premium).
- Systemic measures on a `PredictiveDistribution`:
  `marginal_expected_shortfall(p)` (the CoTVaRs, `allocate` with `Tvar`),
  `covar(component, p, q)` (the total's VaR at `q` given the component at
  or above its VaR at `p`, as Girardi and Ergün) and
  `esscher_allocation(h)` (adds up to the total's Esscher premium).
  Python `Distortion.exponential`, `entropic`, `esscher`,
  `marginal_expected_shortfall`, `covar`, `esscher_allocation`; R
  `distortion("exponential", k)`, `entropic_risk`, `esscher_premium`,
  `marginal_expected_shortfall`, `covar`, `esscher_allocation`.

- EVT diagnostics: `evt::mean_excess` (the empirical mean-excess function
  with counts above each threshold, linear above a threshold where a GPD
  fits) and `evt::hill` (Hill estimates of the tail index for a range of
  `k`), the usual aids to choosing a threshold before `PotTail::fit`.
  `evt::threshold_diagnostics` gives, at each threshold, the mean excess
  with its standard error (as `ismev::mrl.plot`'s bands) and the GPD
  fitted to the exceedances with the shape `ξ`, the modified scale
  `β - ξ u` and their standard errors (as `ismev::gpd.fitrange`): above a
  threshold where a GPD fits, the mean excess is linear and both
  parameters are constant. `Gpd::fit_with_covariance` returns the fit with
  the covariance of `(ξ, β)`. Python `threshold_diagnostics` (a dict of
  columns), R `threshold_diagnostics()` (a data frame).

- `prospicio_pricing::natural`: the pricing and natural allocation of
  Mildenhall and Major (*Pricing Insurance Risk*, 2022) and CAS Monograph
  15. A `Portfolio` holds the total's distinct values with their
  probabilities and each unit's `κᵢ(x) = E[Xᵢ | X = x]`, from scenarios
  (`from_rows`, `from_predictive`) or from independent units' grids by FFT
  (`from_independent`). `price(g, a, Allocation)` prices `X ∧ a` and
  allocates loss (equal priority in default), margin, premium, capital
  and assets to units, linear or lifted; `bodoff(a)` is Bodoff's
  percentile layer of capital; `epd(a)` and `assets_for_epd`; `assets(p)`
  the capital standard; `calibrate(Family, a, Target)` to a premium,
  return or loss ratio. `Pentagon` holds `L, M, P, Q, a` and
  `Pentagon::solve` fills it from any three determining amounts or ratios.
  `premium_bounds(premium, a)` gives each unit's range over every
  distortion with that total price. `allocation_set(g, a)` gives each
  unit's range over the natural allocation set (every order of the
  outcomes whose capped totals tie; rows only), and `bodoff_price(g, a)`
  prices Bodoff's percentile layers by `g`. Python
  `prospicio.pricing.Portfolio`, `NaturalPrice`, `Pentagon`; R
  `capital_portfolio()`, `natural_price()`, `calibrate_portfolio()`,
  `bodoff_allocation()`, `epd_ratio()`, `assets_for_epd()`, `pentagon()`,
  `premium_bounds()`, `allocation_set()`, `bodoff_price()`.
- `prospicio_pricing::classical`: the classical premium principles that
  *Pricing Insurance Risk* compares against (expected value, variance,
  standard deviation, semi-variance, exponential, Esscher, Dutch, Fischer,
  VaR), each with `calibrate` for its loading. Python
  `classical_premium`, `calibrate_classical`; R the same names.

## Decisions

- **A distortion is a closed enum** of concave distortions of the
  survival function, so every measure offered is coherent; it is `Clone`,
  not `Copy`, because mixtures and weighted TVaRs hold vectors. Custom
  distortions wait for a use. `Beta` needs `a <= 1 <= b` and
  `CappedLogLinear` `b <= 1` to be concave. aggregate's Wang-t and power
  distortions are left out: Wang-t is not concave for every parameter,
  and the power distortion is defined through a severity.
- **A distortion can put mass on the largest outcome.** `Ccoc`, and
  `CappedLinear`, `Lep` and `LinearYield` with `r0 > 0`, jump at `s = 0`;
  `apply_discrete` handles the jump without a special case, because the
  top value's weight is `g(P(X = max))`, which includes the mass. That is
  how `Ccoc(r)` prices `ν E[X] + δ max X`.
- **Calibration solves on the discrete distribution, by bisection.** Every
  family's price is monotone in its parameter, so bisection (on a log
  scale for an open-ended parameter, after doubling past the target)
  reaches full precision; `Ccoc` is closed form,
  `r = (P - E[X]) / (max X - P)`. The caller caps the loss at the assets
  (`min(X, a)`) to price a limited-liability portfolio, as Mildenhall and
  Major do; the premium must lie strictly between the capped mean and
  maximum. LEP's price is bounded below the maximum (its `g` tends to
  `min(1, s + √(s (1 - s)))`), so a high premium can have no LEP.
- **The measure is a weighted sum by rank.** For `n` equally likely draws
  sorted ascending, draw `i` (0-based) gets
  `g((n - i) / n) - g((n - i - 1) / n)`. On a discrete distribution the
  value `x_k` gets `g(P(X >= x_k)) - g(P(X > x_k))`, with survival summed
  from the top so small tail probabilities keep their precision. Ties
  need no special case: tied draws share the weight of one atom.
- **TVaR is one of the distortions**, `g(s) = min(s / (1 - p), 1)`, and
  agrees with `tvar_sorted` (including the fractional weight at the VaR),
  so allocation of TVaR and of any other distortion is one code path.
- **Allocation is by co-measure (Euler).** For a joint distribution with
  total `S = Σ X_j`, sort the simulations by `S`, take the distortion's
  weights by rank, and give component `j` the weighted sum of its own
  values in that order. The contributions sum to `ρ(S)` exactly (up to
  rounding), and for `Tvar(p)` they are the CoTVaRs,
  `E[X_j | S in its top 1 - p]`. Simulations tied on `S` share their
  weights equally, so the result does not depend on how ties are sorted.
- **Several allocation methods, one report.** Euler is the default
  because it is the only method consistent with marginal changes to the
  portfolio. The others answer different questions: `Covariance` looks at
  the whole distribution, not the tail. `Proportional` ignores dependence.
  `Marginal` (`ρ(S) − ρ(S − X_j)`) does not add up, and the shortfall is
  capital no single component causes. `Shapley` averages marginal
  contributions over every joining order. Every method returns the
  stand-alone measures too, so the diversification benefit
  `Σ ρ(X_j) − ρ(S)` and its split come with the allocation.
- **Two covariance allocations.** `Covariance` scales the variance's
  Euler allocation to `ρ(S)`, `ρ(S) Cov(X_j, S) / Var(S)`, so the expected
  loss is spread by covariance too and a unit nearly independent of the
  total gets less than its mean (1.09 against 4.5 on *Pricing Insurance
  Risk*'s Simple Discrete Example). `CovarianceMargin` is Kalkbrener's
  allocation with the standard deviation as auxiliary measure, the one the
  book uses (Exercise 217): `E[X_j] + (ρ(S) − E[S]) Cov(X_j, S) / Var(S)`,
  the mean plus a share of the margin. Both are kept: the first is the
  existing behaviour and the one a variance-based capital model expects;
  the second is the pricing one. They use the same shares and agree when
  `E[S] = 0`.
- **Shapley of any cost.** `shapley_with` takes a closure of the
  sub-portfolio's draws instead of a distortion, so a standard deviation
  premium or an expected utility gets the same exact Shapley value; the
  bindings pass a Python callable or an R function. A cost that is not
  finite, or a callback that raises, fails the allocation.
- **Haircut and equal risk take a level, not a distortion.** They
  allocate a total given from outside (a premium, a capital amount) by
  each unit's stand-alone VaR, TVaR or EPD at one level, so they are their
  own functions with their own result (`LevelAllocation`, which carries the
  level) rather than `AllocationMethod`s of `ρ(S)`. The EPD level is the
  ratio `r` of the expected policyholder deficit to the mean, and the
  assets at `r` are found exactly, the stop loss of draws being piecewise
  linear. Equal risk bisects the level (the EPD ratio on a log scale);
  since a VaR of draws moves in steps, the level found is the lowest at
  which the sum reaches the total and the VaRs there are scaled to it.
- **The Rearrangement Algorithm takes its start as input.** It is a
  heuristic whose answer depends on the starting arrangement, so
  `rearrangement::rearrange` takes a `Start` (as given, column `j` rotated
  by `shift × j`, or shuffled from a seed) and a result is reproducible by
  it, the same in Rust, Python and R. `worst_var` builds the
  Embrechts–Puccetti–Rüschendorf lower matrix, `n` quantiles from `p` up
  without the infinite top one, which converges to the worst VaR from below
  (#366).
- **Shapley is exact and capped at 12 components.** It evaluates `ρ` on
  all `2^m` sub-portfolios, each a sort of `n` draws. Beyond 12 components
  that cost grows too fast, and a sampled Shapley value would add noise
  the other methods do not have.
- **Copulas generate uniforms; marginals stay where they are.** A copula
  draws one vector of uniforms per simulation from
  `StreamRng::new(seed, sim)` (the `chacha20/sim-index/v1` scheme), and
  marginals are applied by inverse transform, so any simulation replays
  alone and results do not depend on thread count.
- **Normals by inverse transform, chi-square by Marsaglia–Tsang.** A
  copula draw takes its `d` normals first, as `Φ⁻¹(U)`, then (t copula)
  one chi-square from the same stream. Rejection sampling keeps each draw
  a pure function of `(seed, sim)`.
- **Archimedean copulas by frailty** (Marshall–Olkin): one frailty `V`
  per draw (gamma, positive stable by Kanter's representation,
  logarithmic by Kemp's LK, Sibuya by inverting its distribution
  function), then `d` unit exponentials, `u_j = ψ(E_j / V)`. This is exact
  in every dimension, uses a fixed number of uniforms except for the gamma
  rejection step, and gives exchangeable dependence only.
- **Nested copulas by McNeil's recursion.** The root frailty as above;
  at each node one exponential per leaf, in order, then each child with an
  inner frailty whose Laplace transform is `exp(−V ψ⁻¹(ψ_child(t)))`. For
  Gumbel that is `V^(1/α) S(α)`, `α = θ/θ_child`, with `S` the same
  positive stable. For Clayton it is the exponentially tilted stable
  `exp(−V((1 + t)^α − 1))`; plain rejection from `V^(1/α) S(α)` accepts
  with probability `e^−V`, which collapses for a small root `θ` (a large
  gamma frailty), so the frailty is split into `m = ⌈V⌉` parts of size
  `V/m`, each accepted with probability at least `e^−1`, at a cost of
  `O(V)` per draw. Frank and Joe nesting (Hofert 2011) and mixed families
  are refused until needed. Tested without an external reference (R's
  `copula` package is not installed here): a one-node tree gives the
  exchangeable copula's draws exactly, Kendall's tau within and across
  groups and the cdf against the draws, and the Clayton inner frailty's
  Laplace transform by Monte Carlo.
- **Vines by the Rosenblatt transform** (Aas et al. 2009). The density
  multiplies the pair densities along the trees, carrying both conditional
  values of each edge forward (`h₂` for the earlier variable, `h₁` for the
  later), so rotated, asymmetric pairs are right in either position. A draw
  takes `d` uniforms in vine order and inverts one variable at a time: in a
  C-vine the `t`-th variable given those before is the `t`-th uniform
  itself; in a D-vine each new variable walks down the trees, keeping the
  earlier variables' conditional values. Gumbel's and Joe's `h` are
  inverted by bisection to a relative `1e-15`, the others in closed form.
  The Student t pair's `h` and its inverse are closed forms in the t
  quantile. Any regular vine is an `RVineCopula` (#568, below). Tested: against pyvinecopulib
  1.0.1, every family and rotation's cdf, density, `h₁`, `h₂` and inverses,
  and three-dimensional C- and D-vines' log-density and inverse Rosenblatt
  transform with rotated pairs (512 values, `1e-9` relative); Gaussian C-
  and D-vines with partial correlations equal the Gaussian copula's
  density to `1e-10`; and draws against the density's integral over a box.
  pyvinecopulib's C-vine order puts the root last, and its D-vine inverse
  Rosenblatt runs backwards (`knowledge/references/pyvinecopulib.md`).
- **Pair copulas fitted to data, and the Student t pair** (#568, first
  part; items (a) to (f) proposed by the Probability lane and accepted by
  the user on 2026-10-29 as built). (a) *The Student t pair's cdf is a one-dimensional
  integral*, `C(u, v) = ∫₀^v h₂(u | s) ds`, taken on `s = v w²` (which
  removes the endpoint singularity) by adaptive 16-point Gauss–Legendre on
  eight starting panels to `1e-15`, since the bivariate t has no closed
  form at a non-integer `ν`; within `1e-9` of pyvinecopulib at whole `ν`
  and `1e-12` of SciPy's adaptive quadrature at `ν` 2.5 and 30. (b) *Parameters are searched within
  pyvinecopulib's bounds* (the module docs list them), so a fit near a
  bound is the same model in both. (c) *The Student t is fitted by its
  profile likelihood*: for each `ν` the data's t quantiles are taken once
  and `ρ` maximised by Brent's method, and `ln ν` is searched by a
  nine-point scan and Brent's method; a joint search took 30 times as
  long for the same optimum. (d) *Selection is by AIC by default over the
  six families*, Clayton, Gumbel and Joe in the two rotations that match
  the sign of Kendall's tau, independence always a candidate, as
  pyvinecopulib's `Bicop.select`. (e) *The independence test is Kendall's
  normal approximation* and off by default (pyvinecopulib's
  `select_threshold` off). (f) *The t quantile takes Newton steps from a
  Cornish–Fisher start* inside its bracket before the bracketing search,
  which the profile fit calls `n` times per `ν`; values are unchanged to
  `4 ε`.
- **R-vines and fitting vines** (#568, second part; items (g) to (k)
  proposed by the Probability lane and accepted by the user on 2026-10-29
  as built). The density
  and the inverse Rosenblatt transform run Dißmann et al.'s (2013)
  natural-order recursions on the matrix, so a vine needs no tree objects.
  (g) *The matrix is vinecopulib's*, 1-based, as pyvinecopulib and
  rvinecopulib print it, so a user moves a structure between them by
  copying it; R's VineCopula package flips it. (h) *Fitting is sequential
  maximum likelihood*: each edge chosen by `select_pair` on the trees
  below at their estimates, as vinecopulib's `select`; a joint refit of
  all parameters is not done. (i) *Structure selection is Dißmann's*, the
  maximum spanning tree of `|τ|` by Prim's algorithm over the edges the
  proximity condition allows, tree after tree, and the matrix is peeled
  off the trees as vinecopulib does (each column's antidiagonal the first
  leaf of the highest tree still holding edges), so the matrix may differ
  from pyvinecopulib's for the same vine. (j) *Independence is always a
  candidate* for each edge, as in pyvinecopulib's default family set;
  family preselection (`preselect_families`) is not done, so every family
  is fitted on every edge. (k) *Conditional values passed up the trees are
  kept within `1e-10` of 0 and 1*, as vinecopulib keeps them.
- **Uniforms stay inside `(0, 1)`.** Far in a tail, `Φ` or a generator
  rounds to 0 or 1, where marginal quantiles are infinite, so every copula
  clamps to `[f64::MIN_POSITIVE, 1 - 2^-53]`.
- **EVT tails are peaks over threshold.** `PotTail::fit(draws, level)`
  takes the threshold `u` at the empirical `level` quantile and fits a GPD
  to the exceedances; `P(X > x) = p_u S_GPD(x - u)`, so VaR and TVaR at
  levels above `level` have closed forms and extend past the largest
  draw. Choosing the threshold stays the caller's job.
- **Threshold diagnostics report standard errors from the observed
  information**, the inverse negative Hessian of the log-likelihood at the
  estimate, as `ismev::gpd.fit` does from a numerical Hessian, not the
  expected information (`Var ξ = (1 + ξ)² / n`), which ignores how the
  sample departs from the model. The second derivatives are analytic;
  `ℓ_ξξ` cancels near `ξ = 0`, so there a series in `ξ y / β` takes over.
  The normal approximation needs `ξ > -1/2` (Smith 1985); below it the
  standard errors are NaN. The modified scale's comes by the delta method,
  `Var β - 2 u Cov(ξ, β) + u² Var ξ`. A threshold with too few values
  above it gives NaN in the fields it cannot estimate, not an error, so a
  scan over many thresholds never stops at its top end.
- **The GPD fit maximizes the profile likelihood in `θ = ξ / β`**
  (Grimshaw): a log-spaced scan over `θ` in `(-1/max, ∞)` finds the
  maximum, then bisection on the analytic score refines it, since a search
  on the likelihood value pins a maximum only to about `sqrt(eps)`. The
  estimate is restricted to `ξ > -1`, where the maximum likelihood
  estimator exists.
- **Iman-Conover reorders draws**: it imposes a target correlation on
  existing marginals (for example, reserve and premium-risk results
  simulated separately) by permuting them, so every marginal keeps its
  exact draws. The target is the correlation of normal scores (van der
  Waerden), which is what the method controls; Spearman's rho is then
  close to `(6 / π) asin(ρ / 2)`, as for a Gaussian copula with
  correlation `ρ`. Score columns are shuffled by `StreamRng::new(seed, j)`.

- **Natural allocation follows `aggregate` 1.0.1.** The premium of unit
  `i` is `Σ_{x_k ≤ a} κᵢ(x_k) Δg_k` plus `a g(S(a))` times its share of
  the totals above `a`: the expected share `αᵢ(a) = E[Xᵢ / X | X > a]`
  (linear) or the distorted share `βᵢ(a)` (lifted). Capital goes layer by
  layer: unit `i`'s margin over a layer, `mᵢ(top) - mᵢ(bottom)` with
  `mᵢ` its premium less its expected loss at that asset level, times the
  layer's capital per unit of margin, `(1 - g) / (g - S)`. In layers the
  loss always reaches (`S = g = 1`) that ratio is the limit
  `g'(1) / (1 - g'(1))` (`Distortion::slope_at_one`). The ratio is
  computed as `G / ((1 - S) - G)` with `G = 1 - g(S)` from `1 - S`
  (`Distortion::complement`): from `g(S)` both differences cancel near
  `S = 1`, and the capital by unit moved with the last bit of the
  distortion's parameter (#330); under the CCoC the ratio is exactly
  `1 / r`, so each unit's capital is its margin over `r`. Under the linear
  allocation `mᵢ` jumps at each total, and the jump belongs to the layer
  below it, as on `aggregate`'s unit grid. `aggregate` 1.2.0 gives the
  same values as 1.0.1 on every row of `natural_aggregate.csv`, so these
  stay the defaults (#379).
- **The natural allocation set and PLC under a distortion** (#368). A
  distortion sees only `X ∧ a`, so the outcomes whose capped totals tie may
  take its weight in any order, and each order is a natural allocation of
  the same total. Because `g` is concave, a unit's premium is largest when
  in every tie the outcomes that pay it most rank highest (the
  rearrangement inequality) and smallest in the reverse order, so
  `allocation_set` sorts each tie twice and needs no search; it needs the
  scenarios, so a portfolio built from grids is an error (*Pricing
  Insurance Risk*'s Example 259 and Exercise 260 exact). `bodoff_price`
  shares each layer `[x, x + dx)`, its cost `g(S(x)) dx` and its capital,
  in Bodoff's proportions `E[Xᵢ / X | X > x]`, so every layer earns its
  own return; the premiums add up to the price of `X ∧ a`, and under the
  CCoC each is the loss plus `r / (1 + r)` of the unit's shared liability
  (Table 15.24 exact). The book's PH and Wang PLC values (Tables 15.32 and
  15.33) are not checked against print: only their totals and the CCoC
  case are.
- **The book's two conventions are settings** (`PriceSettings`, #379 and
  #368). `AtomAtAssets::Lumped` puts an outcome whose total is exactly the
  assets with the defaults in the linear allocation, as *Pricing Insurance
  Risk* conditions on `X ∧ a` (Example 235's 4.3 and 5.7, Table 15.20,
  Bodoff's Thought Experiment 1); the default `Separate` pays it in full,
  as `aggregate` does. `BottomLayer::Zero` gives the layer the loss always
  reaches no capital, Monograph 15's equation 8.5 as printed; the default
  `Limit` converts its margins at `g'(1) / (1 - g'(1))`. The margins of
  that layer add to zero, so neither setting moves the premiums or the
  total capital, only the capital by unit, and only for a distortion with
  a finite slope at 1 (CCoC, PH). The monograph's Tables 8.11 and 9.8, from
  an earlier `aggregate`, follow neither and are not reproduced (the
  user's decision on #379). Python `price(..., bottom_layer="none",
  atom="lumped")`, R `natural_price(..., bottom_layer = "none", atom =
  "lumped")`.
- **The portfolio works on the distinct totals, not a grid.** Layers run
  between consecutive totals, so any asset level works and no bucket is
  chosen. `S` is summed from the top and is exactly 0 at the largest
  total, which a distortion with a mass needs: a rounding residue there
  would add `mass × max` to the price.
- **Pricing bounds enumerate BiTVaRs exactly.** The distortions with a
  given price of `X ∧ a` form a convex set whose extreme points are
  BiTVaRs, and a unit's premium is linear in the distortion. On a discrete
  total, `TVaR_p` and each unit's share are linear in `p` between the
  cumulative probabilities of `X ∧ a`, so it is enough to pair those
  knots (and `p*`, where `TVaR_p* = P`) across `p*`: no grid. Each
  knot's prices come from prefix sums (O(m) a knot), and the best pair
  for a unit is the edge of the upper or lower convex hull of the points
  `(TVaR_k, unit premium_k)` that spans `P`, since a BiTVaR's unit premium
  is the chord between its two knots at `P`: O(K log K) a unit instead of
  K pricings and K² pairs (#368; 0.05 s on Cat/Non-Cat's 71,795 totals). As in
  `aggregate`, levels inside the atom at `a` are not knots; under the
  linear allocation, which uses `P(X > a)`, they would split units
  differently though they price the total the same. The price range of
  another risk, and the envelope of the distortions, are
  `prospicio_pricing::bounds` (`docs/design/aggregate.md`).
- **Tied totals take the probability-weighted mean of the units.**
  `aggregate` takes the unweighted mean of tied scenarios, which differs
  when scenarios have unequal probabilities.

- **A copula cdf is a trait method with a failing default.** Adding a
  required method would break every implementation outside the crate;
  the default says the copula has no closed form, and the families that
  have one override it. Boundaries are exact: a coordinate at 0 gives 0,
  coordinates at 1 drop out.
- **The bivariate normal is Genz's BVND**, Drezner and Wesolowsky's method
  with Gauss–Legendre on 6, 12 or 20 points as `|ρ|` grows past 0.3 and
  0.75, and the series for `|ρ| ≥ 0.925`: about `1e-15` absolute. The
  bivariate t is not carried.
- **Sobol points and the multivariate normal in any dimension** (#565;
  items (a) to (e) proposed by the Probability lane and accepted by the
  user on 2026-10-29 as built). `prospicio_math::qmc::Sobol` gives Joe and Kuo's Sobol
  sequence at 32 bits in Gray-code order, unscrambled equal to SciPy's
  `stats.qmc.Sobol(d, scramble=False, bits=32)`.
  `prospicio_math::mvn::mvn_probability` (and `mvn_cdf` for no lower
  limits) is Genz's integral after a Cholesky separation of the
  variables, reordered as Genz and Bretz (2009, section 4.1.3) do, exact
  in one and two dimensions (BVND). `GaussianCopula::cdf` uses it in more
  than two dimensions, `cdf_with` takes the settings and returns the error
  estimate, and `sample_qmc` draws the copula on scrambled Sobol points.
  Both modules are re-exported as `prospicio_prob::{mvn, qmc}`, so the
  bindings need no new dependency. (a) *1,111 dimensions are carried*, the
  first rows of SciPy's 21,201-dimension table (74 KB of source; all of
  them would be about 1.5 MB). (b) *The scramble is Matoušek's linear
  matrix scramble with a digital shift*, as SciPy's, drawn by SplitMix64
  from a seed, so scrambled points are reproducible but not SciPy's; Owen's
  nested scramble, which the issue named, costs a tree per dimension for
  no gain at these point counts. (c) *The error is three standard errors
  of the mean over ten independent scrambles* that see the same doubling
  number of points; with 9 degrees of freedom the true error exceeds it in
  about 1.5% of calls, which the docs say (`knowledge/findings/mvn-qmc-error.md`).
  (d) *The copula's `cdf` runs at the default settings*, an absolute error
  of `1e-5`, at most `2^22` evaluations and seed 0, so the same call gives
  the same value. (e) *Quasi-Monte Carlo draws are on the Gaussian copula
  alone* (`sample_qmc`), and `sobol` points are given to the bindings, so
  a user takes a severity's quantile of a column themselves; the random
  draw paths of the other copulas and of the severities are unchanged.

### The Tsallis distortion, the Gini index and the extended calibration set (#769, #770, #771)

`aggregate` 2.1.0 added these three; prospicio follows its definitions and
parameterisation, checked against it in
`validation/reference/distortion_gini_aggregate.csv`
(`validation/scripts/aggregate_distortion_gini.py`, 113 rows).

- `Distortion::Tsallis(α)`, `g(s) = (α s − s^α) / (α − 1)` and `s (1 − ln
  s)` at `α = 1`, the Beta(α, 1) mixture of TVaRs: its price is the mean
  plus the cumulative residual Tsallis entropy of order `α`. `g` is
  evaluated as `aggregate`'s `_g_alpha` (`s − s·expm1(β ln s)/β`, no
  cancellation at `α → 1`), and `1 − g` near `s = 1` by its series in
  `t = 1 − s`, which keeps the capital per unit of margin accurate there.
- `Distortion::gini`, `2 ∫ g − 1`, in closed form for every family but
  `Lep`, `LinearYield` and `Minimum`, which are integrated by adaptive
  Gauss–Legendre on dyadic panels toward 0 (about 1e-14). The exponential
  family's is `coth(k/2) − 2/k`, a series for small `k`.
- `Distortion::from_gini(family, G)` for the one-parameter families:
  aggregate's six (`ccoc`, `ph`, `wang`, `tsallis`, `dual`, `tvar`) in
  closed form, and the exponential by bisection.
- `Family::Tsallis` calibrates through the Gini index, `G = 1/(α + 1)` in
  `(0, 1)`, since its price falls as `α` grows without bound.
  `Family::EXTENDED` is `aggregate`'s `EXTENDED_CALIBRATION_DISTORTIONS`
  (the standard five with Tsallis between Wang and dual), and
  `distortion::calibrate_all` calibrates a set, `calibrate_distortions` in
  Python and R, `"extended"` in `PRO.CAP.DISTORTION.CALIBRATE`.

Proposed for the user's acceptance: (a) *the exponential family has a
`from_gini`*, which `aggregate` (with no exponential family) lacks; (b)
*the families with `r0` are refused*, as `aggregate` refuses them, since
each index has a curve of members; (c) *`ccoc`'s parameter is the return
`r`* (`r = G / (1 − G)`), where `aggregate`'s `from_gini` sets its discount
`d = G`; (d) *no JSON form* for distortions is added, since none exists
for the other families.

## Validation

`validation/tests/distributions.rs` checks distortions against
`validation/reference/distortion_mpmath.csv`
(`validation/scripts/mpmath_distortion.py`, 30 digits):

- an exact discrete distribution with a `1e-10` tail atom, at `1e-14`;
- the continuous integral `∫ g(S(x)) dx` for two lognormals, evaluated on
  a local-moment grid. The tolerance is `2e-4` for discretization plus the
  integral of `g(S)` above the last grid point, computed by the script, so
  each row states where its error comes from. The Wang rows also equal the
  closed form `exp(μ + λσ + σ²/2)` to 16 digits.

`sobol_points_match_scipy` checks 36 coordinates of the first 256
unscrambled points in 1, 2, 7, 40 and 1,111 dimensions against SciPy
1.14.1 exactly (`validation/reference/sobol_scipy.csv`,
`validation/scripts/sobol_scipy.py`; the direction numbers come from
SciPy's own table through `validation/scripts/sobol_table.py`).
`mvn_probabilities_match_mvtnorm` checks 32 rectangle and orthant
probabilities in 3 to 10 dimensions on seeded correlation matrices against
R mvtnorm 1.2.4's `pmvnorm` (GenzBretz, `abseps = 1e-8`;
`validation/reference/mvn_mvtnorm.csv`, `validation/scripts/r_mvn.R`)
within twice the sum of both error estimates at `abs_tol = 1e-6`. Unit
tests check the closed forms: an equicorrelated orthant at `ρ = ½` is
`1 / (d + 1)`, independence gives the product, a coordinate at 1 drops out
of the copula's cdf, and QMC draws' share below a point is its cdf.

`validation/reference/distortion_aggregate.csv`
(`validation/scripts/aggregate_distortions.py`, Mildenhall's `aggregate`
1.0.1) checks `g` of every family the two share at twelve levels, at
`1e-12`, and the Monograph 15 InsCo example: ten equally likely totals,
assets 100, priced at a 15% cost of capital, `P = 53.565`. The price at
aggregate's calibrated CCoC, PH, Wang, dual and TVaR parameters matches at
`1e-12`, and `calibrate` recovers each parameter within aggregate's own
tolerance: aggregate stops at a premium error (up to `7.6e-6` for TVaR),
so the script turns that error into a parameter tolerance through the
price's slope.

`validation/reference/natural_aggregate.csv`
(`validation/scripts/aggregate_natural.py`) checks the natural allocation
against `aggregate` 1.0.1 at `1e-10`, 1,060 values: InsCo and the
*Pricing Insurance Risk* Discrete case (two independent units, built by
FFT), each priced under the CCoC, PH, Wang, dual and TVaR distortions
calibrated to it, linear and lifted, at three asset levels including two
with default; the loss, margin, premium, capital and assets of each unit
and the total, and Bodoff's allocation; also the pricing bounds on InsCo
at two asset levels (`AllocationBounds`) and the classical principles'
calibrated loadings (`ClassicalPremium`, whose Fischer power the script
sets to 2 because aggregate reads one it never sets). Unit tests check that every
allocation adds up, `from_independent` against brute-force enumeration,
EPD, and that 46 of the 56 triples of pentagon quantities solve.

Unit tests check that `Tvar(p)` matches `tvar_sorted` for 101 levels, that
weights are a non-decreasing probability vector, and coherence: translation
and scale equivariance, bounds between the mean and the maximum, and
monotonicity in each parameter. Every family is checked to be
non-decreasing, above the diagonal and concave on a 1,000-point grid,
with its mass the limit at 0; `g_inv` against `g`; the bid below the mean
below the ask; `Ccoc` against the equivalent `BiTvar` and its closed-form
price; the convex hull dropping interior points and keeping a jump at 0;
and calibration of every family to three premiums.

`validation/reference/vine_fit_pyvinecopulib.csv`
(`validation/scripts/pyvinecopulib_fit.py`) checks the Student t pair's
cdf, log density, `h₂` and its inverse at four `(ρ, ν)` (96 values), and
14 fits on seeded draws: each family's own fit within `1e-4` of
pyvinecopulib's log-likelihood (never below it by more than `1e-6`), the
parameter within `1e-3` relative and `ν` within 1%, and `select_pair`
choosing pyvinecopulib's family and rotation. pyvinecopulib rounds a
non-integer `ν` in its pair functions, so the references use whole `ν`.
`validation/reference/vine_rvine_pyvinecopulib.csv`
(`validation/scripts/pyvinecopulib_rvine.py`, data in
`vine_rvine_data.csv`) checks a five-dimensional R-vine that is neither a
C- nor a D-vine, in full and truncated after two trees, with rotated and
Student t pairs: the log-density and the inverse Rosenblatt transform at
four points to `1e-9`, and on two samples of 800 the fit on the vine's own
matrix (every edge's family, rotation and parameter, the log-likelihood
within `1e-3`) and the selected structure (the same edges as
pyvinecopulib's, each with the same pair copula, and the log-likelihood
within `1e-3`). C- and D-vines as R-vines have the same density, and the
inverse Rosenblatt transform's Jacobian is the density's inverse.

`validation/reference/special_scipy.csv` checks `beta_inc` and
`student_t_cdf` against SciPy at `1e-12`. Copula tests check Kendall's
tau against `(2 / π) asin(ρ)` for the Gaussian and t copulas (including
`nu < 1`), uniform margins by a Kolmogorov–Smirnov test, the t copula's
joint extremes against its tail-dependence coefficient, the gamma
sampler's moments, and that any simulation replays alone. Archimedean
copulas are checked against their Kendall's tau (closed forms for Clayton
and Gumbel; Frank's Debye integral and Joe's series computed in the
test), uniform margins, and tail dependence: Clayton's lower tail
`2^(-1/θ)` and Gumbel's upper tail `2 - 2^(1/θ)`. Each frailty sampler has
a moment or probability check. Iman-Conover
is checked on three lognormal lines: marginals unchanged draw for draw,
normal-score correlations within 0.01 of the target, and Spearman's rho
within 0.01 of `(6 / π) asin(ρ / 2)`.

`validation/reference/gpd_mpmath.csv` checks GPD fits against the exact
maximum likelihood estimate at 30 digits (`validation/scripts/mpmath_gpd.py`,
the score root by the Illinois method) on four data sets with
`ξ` from -0.2 to 1.1, at `1e-8`. Unit tests check that fits recover
known parameters from 50,000 draws, the GPD's closed forms, and that a
`PotTail` built from known parts gives `P(X > VaR(p)) = 1 - p`.
`validation/reference/evt_thresholds_r.csv` checks `threshold_diagnostics`
on a Burr and a Weibull sample (`validation/scripts/r_evt_thresholds.R`):
the mean excess and its standard error against `ismev::mrl.plot`'s
arithmetic at `1e-12`; the estimates and standard errors against
`ismev::gpd.fit` (Nelder-Mead and a numerical Hessian) at `2e-3` and
`2e-2`, and against the exact estimate (the root of the profile score by
`uniroot`) with the observed information from R's symbolic `deriv()` at
`1e-9` and `1e-8`. A unit test checks the covariance against central
differences of the log-likelihood, at `ξ` from -0.2 to 1.1 and within
`1e-7` of 0.

Allocation tests check, on simulated dependent lines, that contributions
sum to the measure of the total for every distortion, that the mean
allocates to component means, and that CoTVaR equals the conditional tail
mean computed directly. Two exact cases: comonotonic lines (`X_2 = 2 X_1`)
each receive their own risk measure, and two simulations tied on the
total but split differently give the same allocation in either order.

`validation/reference/allocation_numpy.csv`
(`validation/scripts/numpy_allocation.py`) checks every method against
numpy, using four integer-valued components over 400 simulations with
many tied totals. The cases are TVaR at 75% and 90%, proportional hazard
and dual power, at `1e-12`. The script writes each method from its
definition: the measure over distinct values, Euler with tied weights
shared, and Shapley over all 24 joining orders rather than the subset
formula. Unit tests check that full allocations add up, that marginal
allocations fall short, the two-component Shapley closed form, and that
comonotonic lines have no diversification benefit.

Copula cdfs are checked against `validation/reference/copula_mpmath.csv`
(`validation/scripts/mpmath_copula.py`, 30 digits, 81 values): the
bivariate normal by Plackett's identity at seven correlations from −0.95 to
0.99 and the Gaussian copula at three, at `1e-14` absolute; the four
Archimedean families at five points and one three-dimensional point, at
`1e-13` relative. Unit tests check the edges (`ρ = ±1`, infinite
arguments), symmetry, `Φ₂(x, y; ρ) + Φ₂(x, −y; −ρ) = Φ(x)`, the
Fréchet–Hoeffding bounds and the errors.

## Next

1. Done: nested Archimedean and vine copulas; threshold diagnostics for
   EVT (`evt::threshold_diagnostics`); the covariance allocation of the
   margin, the Shapley value of any cost, and the haircut and equal risk
   allocations of an exogenous total at a VaR, TVaR or EPD level (#369).
