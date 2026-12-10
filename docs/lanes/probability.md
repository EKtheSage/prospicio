# Probability lane

**Session:** Cloud. **Owns:** `crates/prospicio-prob/`, `crates/prospicio-math/`, `validation/tests/distributions.rs`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/probability.md](done/probability.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next
- [vine-copula-document] #1318 a saved document for vine copulas (`VineCopula`, `RVineCopula`), after the copula document
- #1321 a public JSON export of the provenance record (`Provenance::to_json` and `from_json`), with exact values in R
- #1323 `prospicio.__version__` in Python and a build identity finer than the release number in recorded versions (shared: `prospicio-core` and the Python package)
- #1324 random number sub-streams (`StreamRng::substream`, proposed in `rng.md`), so that a change in one part of a simulation leaves the other parts' draws as they were
- [r-bindings-target-fit-documents] #1325 R bindings for the target fit and for the count and copula documents
- #1326 a capped distribution (`PolicyLimits`) reloads bit for bit: its weights are not normalised again by the reader
- #1337 the Kumaraswamy distribution
- #1338 the kappa distribution (the note chooses between Hosking's four-parameter and Mielke's three-parameter form)
- #1339 target fits for truncated, shifted and capped severities, with a fourth moment, skewness and excess kurtosis for any severity
- #1340 a negative shift in `Affine` (the note decides what it means for a severity)
- #1341 the nearest correlation matrix for one that is not positive definite (Higham 2002), never applied silently
- #1342 expand a correlation matrix between classes to one between the members of each class
- #1343 the excess of a quantile over the mean as a risk measure
- #1331 the predictive distribution reader refuses `format_version` 0 (the other readers are in the Aggregate and Reserving lanes)
- #1333 `docs/design/predictive-distribution.md` line 186 describes `input_hash` as the code computes it (the other stale statements are in the JavaScript and Models lanes)
- [kumaraswamy-fits] the Kumaraswamy as a family of the maximum likelihood fits and of `fit_targets`, its upper bound fixed or estimated (`docs/design/distributions.md`)
- [survival-moment-sharp-fall] the quadrature of the survival function behind `layer_third_moment` and the narrow layers (`severity::survival_moment`) does not resolve a fall within a small part of the range or a fractional power at the top of a bounded support: `1.4 / a` off for a Kumaraswamy or a beta with a large first shape `a`, `1e-5` at the top with a second shape below 1; with it, a closed third layer moment for the Kumaraswamy (`docs/design/distributions.md`)
- [kappa-fits] the kappa distribution as a family of the fits: an L-moment fit (Hosking's `pelkap`) with its L-moments as a public method, and whether the maximum likelihood fits and `fit_targets` take a family whose location and shapes are real numbers (`docs/design/distributions.md`)
- [kappa-zero-origin] a constructor of the kappa distribution from Mielke's parameters that pins the lower end at zero, which the mapping to Hosking's parameters puts there only to rounding (below zero, and refused, for about one parameter set in ten), so that the guards for a loss from zero up take it; and whether `Kappa::new` should refuse the parameters outside the range the tests cover, where every function now returns NaN (`docs/design/distributions.md`)
- [kappa-severity-shapes] the kappa distribution as a severity with a shape above 1, where its survival function ends, or its distribution function starts, in a power below 1 that `severity::survival_moment` does not resolve (`1.8e-6` off in the expected excess at `k = 5`): with [survival-moment-sharp-fall], or by limited moments in incomplete beta functions (`docs/design/distributions.md`)
- [kappa-closed-tail] the kappa distribution's moments without a limit where they are now NaN (the expected excess, the tail value at risk and a layer with an infinite limit of an order close to the last that exists, `j k < -0.952`, or from a retention far up the tail): a quadrature up to the point where the survival function is `(1 - k x)^(1/k)` to rounding and the closed tail `S(a) (1 - k a)^j j! / Π (1 + i k)` from there, in place of the power law that the shared quadrature carries on beyond its cut, which is lost for some arguments (`docs/design/distributions.md`)
- [kappa-limited-fourth] the limited fourth moment behind policy limits under a heavy tail, for the kappa distribution and the generalised Pareto alike: through the shared quadrature (`severity::limited_fourth`) it is up to 51% low where the tail index is below about 4.4 (`4k < -0.9`, `4 xi > 0.9`) and the survival function has underflowed at the limit (limits of `1e100` scales and more), and infinite where the cube of the limit leaves the floats' range; a closed tail in that quadrature, or a method of `Severity` that defaults to it with a family's own NaN rules (`docs/design/distributions.md`)
- [substream-use] sub-streams in the simulations where a random count of draws comes before other draws (Hawkes event sets), with a sampler id and a stability-log entry (`docs/design/rng.md`)
