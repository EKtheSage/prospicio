# Changelog

What each release of prospicio contains. Every crate, the Python package
`prospicio` and the R package share one version (`docs/release.md`). A
release PR adds its section here; work merged since the last release goes
under "Unreleased" until then.

## Unreleased

## 0.8.0 (2026-12-26)

### Breaking changes

- Rust callers that list every field of `Development` or `OdpBootstrap`
  must add `exclude: Vec::new()` to keep all links eligible. Exhaustive
  matches on `prospicio_reserving::Error` need a `LinkExclusion(_)`
  arm (#1387, #1410).
- Building from source needs Rust 1.101 or later, up from 1.92: the Rust
  crates, the Python source distribution, a checkout and the R package.
  Run `rustup update stable`. The published wheels and the npm package
  need no Rust (#1473).
- Handle `prospicio_core::Error::Cancelled` in exhaustive Rust matches
  (#1385, #1412).
- In Rust, use `..` in grid report patterns or include the new fields
  in struct literals. `DiscretizationReport` and `CompoundReport` add
  `lower_tail_mass`. `GridSize` and `GridCell` add `zero_index`.
  `GridCell` and `CompoundReport` add `validation`. `TowerGrids` adds
  `net_report`, `stage_ceded_reports` and `total_ceded_report`
  (#1367, #1368, PRs #1458, #1460 and #1462).
- Replace Rust `Tower` literals with `Tower::new`, `Tower::inuring` or
  `Tower::inuring_graph`. A tower now stores its inuring graph privately
  (#1401, PR #1463).
- Upgrade readers before sharing `signed_grid` distributions or loading
  version 15 towers with named inuring pairs. Zero-origin grids and
  staged towers keep their existing formats (#1368, #1401, PRs #1458
  and #1463).
- Leave one extra row for validation below the Excel functions
  `PRO.CAP.AGG.STATS` and `PRO.CAP.ELT.AGG`. With the default
  probabilities they spill 16 and 21 rows respectively (#1367, PR #1460).
- A diagonal backtest can now succeed when some fits fail. Check
  `Backtest::failures()` before comparing scores. A failed split has
  `NaN` scores. The run still fails if no forecast succeeds (#1392, #1425).
- Independent portfolio joins check the simulation streams of the
  components, including reinsurer defaults. A join that reuses draws
  can now fail even when the outer runs have distinct keys
  (#1395, #1433, #1434, #1436).
- Upgrade readers before sharing new Bayesian or neural network fits
  with a 0.7 installation. The writers now use format version 2 for
  `risk_rs.posterior_draws`, `risk_rs.bayes_glm_fit`,
  `risk_rs.bayes_glmm_fit`, `risk_rs.cann_fit`,
  `risk_rs.attention_cann_fit` and `risk_rs.tabular_net_fit`. Decimal
  strings keep random number keys above 2^53 exact in JavaScript. The
  new readers also accept version 1 (#1322, #1404).
- A non-null `occurrence_ids` field now raises an error in event set
  versions 1 and 2 and year loss table version 1. Omit the field for
  separate losses. To group losses, use event set version 3 or year
  loss table version 2 (#1383, #1406, #1449).
- When a year loss table has no occurrence ids, `ylt_from_json` now
  returns an eighth field, `occurrence_ids`, with `None` in Python or
  `NULL` in R. Read fields by name if you also support 0.7.1. The
  version 1 JSON still omits the field (#1383, #1406, #1449).
- `per_risk_inuring` now calculates each event's recovery directly.
  Subtracting rounded cumulative amounts could overpay a small event
  or miss it entirely. This can change net losses on the same inputs
  (#1383, #1415, #1449).

### Reserving

- Exclude one link ratio, an origin or a valuation diagonal before
  applying recent-period and high or low drops. Mack and bootstrap
  uncertainty reflect the remaining observations. Use `kept_links` in
  Rust, Python or R to see the links used, including ages covered by
  a fully selected factor (#1387, #1410, #1427).
- Choose averages, recent periods and high or low drops by development
  age with `fit_by_age` in Rust and `by_age` in Python and R. Mack and
  the ultimate bootstraps retain estimation risk. A saved Mack fit with
  mixed variance exponents requires a version 2 reader (#1399, #1430).
- Use age-specific estimates for ODP and Mack one-year and multi-year
  results. Each booking uses the claims available at that date. R also
  accepts named link exclusions in these calls (#1399, #1439).
- Use `OneYearMethod` in Rust diagonal backtests for chain ladder,
  expected loss, Bornhuetter-Ferguson, Benktander or Cape Cod. Exposure
  is cut to the training date. For point forecasts, CRPS is absolute
  error and distribution-only scores are unavailable (#1392, #1425).
- The Munich bootstrap reference checks now cover all 40 published
  ratios in Liu and Verrall's example. Three paid chain ladder controls
  fall outside the rounding intervals. Reproducing the Munich prediction
  errors in Table 9 remains open (#1275, PR #1456).

### Simulation and reproducibility

- Observe progress and cancel supported bootstraps, diagonal backtests,
  event and tower simulations, cash flows and portfolio returns between
  blocks. Rust accepts a `RunObserver`, Python checks for Ctrl+C and R
  accepts a function in `options(prospicio.progress = ...)` (#1385, #1416).
- Inspect the input streams of merged events, multi-year terms, blends
  and joins after saving and reopening them. Use `Provenance::derive_seed`
  in Rust to give each component a reproducible random number key
  (#1395, #1433).
- Deal and book results retain the simulation streams behind tower
  amounts and calendar years. In Rust, `DealRun::from_outwards` records
  the buyer's inputs. Panels retain the default draws separately from
  loss draws (#1395, #1434, #1436).

### Distributions and probability

- Python's `distributions.from_scipy` turns a frozen continuous SciPy law
  into a `Custom` severity for layers, pricing and compound loss. It keeps
  the law's signed or non-negative support. SciPy is optional (#1369, PR #1464).
- A grid can start below zero. Rust, Python and R preserve its origin when
  rounding, transforming or saving a distribution. Tail averages and
  ledger inputs use the signed amounts. Joint grids keep both marginal
  origins (#1368, PR #1458).

### Aggregate and reinsurance

- Compound calculations and portfolio grid audits report the moment
  checks on the grids already built. Python, R, Excel and JavaScript show
  the verdict with the result. A failed check keeps the distribution
  available for inspection (#1367, PR #1460).
- Check floating-point probabilities on a bounded integer lattice with Rust's
  `ExactCompound`. It gives integer numerators, a common denominator, log
  probabilities and per-point relative errors (#1370, PR #1457).
- Describe which layers inure to each other by name in Rust, Python and
  R. Towers built from pairs save the graph in format 15. Upgrade the
  reader before loading them. Towers built by stages keep their existing
  document versions (#1401, PR #1463).
- For one reinsurance layer, Rust, Python and R return the joint annual
  distributions of gross and ceded, gross and net, and ceded and net
  losses. Each pair gives both marginals, correlation and conditional
  means (#1372, PR #1461).
- Compound signed amounts on a two-sided FFT window in Rust, Python
  and R. Size and audit the window and inspect both tails. Panjer
  recursion also handles nonpositive claims by reflection (#1368, PR #1462).

### Bindings

- R grid reports keep the 0.7.1 field positions. Python and R grid
  audits keep the original 16 columns first (#1367, #1368, PR #1466).
- Smaller Linux and macOS Python wheels with the same supported Python
  versions. Windows retains its existing build settings (#1371, PR #1455).

### Excel

- The add-in's panic messages no longer hold the folder paths of the
  machine that built it (#1473).
- The add-in built off Windows is linked with the linker that comes with
  Rust. Rust 1.101 with an older MinGW linker gave an add-in that
  crashed at the first bootstrap (#1473).

### Packaging

- On Windows the R package is linked with the linker that comes with
  Rust, because the one in Rtools45 breaks libraries built with Rust
  1.101 (#1473).
- The R reference manual now builds with pdfLaTeX. The triangle help
  pages show how to call `aggregate()`, `subset()`, `as.matrix()`,
  `summary()`, `format()` and `print()` (#1276, #1469).

### Guides

- Plot cumulative triangles and compare ultimate loss ratios with reported
  losses in Python and R. The examples keep the chart data and show how
  to check premium trends, held-out predictions and Bayesian fits (#1306, PR #1459).
- Follow links between Python guides, their R versions and supporting
  files on GitHub. Links from both sites to numbered Python sections
  now use the headings on the rendered page (#1465).

## 0.7.2 (2026-12-15)

### Packaging

- The R reference manual now builds with pdfLaTeX. The triangle help
  pages show how to call `aggregate()`, `subset()`, `as.matrix()`,
  `summary()`, `format()` and `print()` (#1276, #1468).

## 0.7.1 (2026-12-13)

### Aggregate and reinsurance

- Group losses from the same storm across classes with
  `EventSet::with_occurrence_ids`. A loss-basis tower applies each layer
  to the occurrence total and splits the recovery pro rata by label.
  Surplus cover still works per risk. The same grouping applies to
  `maxima`, `Layer::trial_statistics`, occurrence frontiers,
  `CatBond::apply_events` and the term, timeline and `ceded_events`
  calculations. Without shared IDs, results match 0.7.0 bit for bit
  (#1383, #1406, #1449).
- Occurrence IDs survive permutation, slicing, filtering and `term_years`.
  Merging joins the IDs, `contract_years` renumbers them and an hours
  clause replaces the grouping. `YearLossTable::with_occurrence_ids`
  accepts the same IDs. With IDs, `risk_rs.event_set` uses version 3
  and `risk_rs.year_loss_table` uses version 2. Without IDs the writers
  keep versions 2 and 1. Older documents still load (#1406, #1449).
- `UnitEventLossTables::simulate` allocates the combined table's draws to
  units in proportion to their means. `per_risk_inuring_events` applies
  a per-risk layer with an event limit and keeps labels for the catastrophe
  cover. Recoveries stay bounded even when losses differ greatly in size
  (#1383, #1415, #1449).
- Weight written and earned schedules by class premium with
  `MonthlyPatterns::from_classes` or `premium_patterns_by_class` in Python
  and R. Written, earned and paid class schedules also accept monthly
  increments (#1394, #1420, #1449).
- Calculate the investor's position after outwards cover in each simulation.
  `Tower::investor_columns` deducts deposits and paid reinstatements,
  keeps the retained loss and credits commissions. `CashflowTerms::run_deal`
  uses each simulation's premium for collateral and monthly flows.
  Use `DealRun.from_outwards` in Python, `deal_run_from_outwards()` in R
  or `PRO.CAP.TOWER.INVESTOR` in Excel (#1384, #1424, #1449).
- Discount deal and portfolio cash flows with a market curve or an
  individual monthly path for each simulation. Python and R accept
  monthly ESG scenarios directly (#1396, #1428, #1449).

### Bindings and data exchange

- Rust, Python and R can read and write event sets and predictive
  distributions as Arrow IPC files. R also reads and writes both as
  JSON. Event sets retain empty years, losses, labels, occurrence IDs,
  aggregate amounts and the original run record (#1389, #1431, #1449).
- R preserves large integer keys in JSON and Arrow IPC. For an imported
  event set, the random number key `x@seed` is a decimal string from
  2^53 upwards and remains numeric for smaller values (#1389, #1442, #1449).
- In Python, use `EventSet.with_occurrence_ids`, `occurrence_ids`,
  `occurrence_counts` and `occurrence_losses`. Pass `occurrence_ids=` to
  `EventSet.from_long`, `EventSet.from_ylt` and `ylt_to_json`, or
  `occurrence=` to `read_ylt`. The result of `ylt_from_json` includes IDs
  only when present. Python also exposes `UnitEventLossTables.simulate`
  and `reinsurance.per_risk_inuring_events` (#1383, #1449).
- In R, use `with_occurrence_ids()`, `occurrence_ids()`, `occurrence_counts()`
  and `occurrence_losses()`. Pass `occurrence_ids` to `event_set_from_long()`,
  `event_set_from_ylt()` and `ylt_to_json()`, or `occurrence` to `read_ylt()`.
  R also supports `simulate_elt()` on unit tables and
  `per_risk_inuring_events()`. R uses factor labels as IDs. Python and R
  check decimal IDs before rounding (#1383, #1415, #1449).
- In JavaScript, `EventSet.withOccurrenceIds(ids)` groups losses by ID
  within each year. Use whole numbers up to `Number.MAX_SAFE_INTEGER`
  starting at zero. A `null` or `undefined` entry gives that loss its own
  occurrence. Inspect the result with `hasOccurrenceIds`,
  `occurrenceIds(year)` and `occurrenceCounts()` (#1383, #1407, #1449).

### Excel

- `PRO.CAP.YLT.STATS`, `PRO.CAP.YLT.OEP` and `PRO.CAP.TOWER.APPLY` accept
  an optional final `occurrence_ids` column. Give losses from one occurrence
  the same whole number below 2^53 in the same year. A blank cell leaves
  the loss separate. IDs cannot be combined with an hours clause. Excel
  formulas and direct Rust calls to `ylt_stats`, `ylt_oep` and `tower_apply`
  with omitted trailing arguments keep their previous results
  (#1383, #1408, #1443, #1449).

### Reserving

- `Triangle::validate` reports negative increments, interior gaps, empty
  origins, paid above incurred and cells beyond the latest diagonal. Each
  finding includes its severity, kind, segment, column, origin and age.
  `Triangle::from_long_report` also reports the duplicate rows it sums.
  Python exposes `Triangle.validate`, `Triangle.from_long_report` and
  `Triangle.from_frame_report`. R provides `validate_triangle()` and
  `triangle_report()` (#1386, #1409, #1450).
- `CompletedTriangle::diagonal_outcome` compares the opening and refitted
  triangles by origin and in total. It reports expected and actual
  increments, actual less expected, opening and closing ultimates and
  the claims development result (opening ultimate less closing ultimate).
  A negative result is adverse. Use
  `CompletedTriangle.diagonal_outcome(closing)` in Python or
  `diagonal_outcome(opening, closing)` in R (#1388, #1411, #1450).
- Cut a triangle at a valuation month with `as_at` in Rust, Python or R.
  The result keeps cumulative or incremental amounts as supplied and
  drops empty origins and ages (#1391, #1421, #1450).
- Add or subtract triangle measures with `with_linear_column` in Rust,
  Python or R. A missing input leaves the new cell missing (#1397, #1422, #1450).
- Read a triangle from typed rows or Excel bytes with
  `Triangle::from_table` and `Triangle::from_excel` in Rust. Both use
  the same `FileLayout` as the CSV and workbook readers (#1398, #1423, #1450).
- Simulate annual and cumulative claims development results by origin
  with the ODP and Mack bootstraps. Each path refits the booking method
  at successive year ends and reproduces the existing one-year draws
  for the first year. R accepts independent and synchronized draws for
  this single-segment path (#1393, #1426, #1448, #1450).
- An overflowing gamma shape returns a simulation error from the ODP
  bootstrap at every horizon (#1439, #1450).
- Supply the final paid and incurred sigmas in the Munich chain ladder
  and its bootstrap in Rust, Python and R. The fit and each resample
  use the same pair. Supply `terminal_sigmas` by its full name in R.
  The default still interpolates (#1275, #1432, #1448, #1450).

### Models and reproducibility

- Score backtests with `weighted_rmse` in Rust, Python and R. Recoveries
  count by their absolute amount. Zero weights contribute nothing
  (#1390, #1429, #1450).
- Each published Rust crate exposes its own `VERSION`, including
  `prospicio_core::VERSION`. Record the engine versions for deterministic
  fits with `ReserveFit::versions()` or `prospicio_reserving::versions()` in
  Rust, `prospicio.reserving.versions()` in Python and
  `reserving_versions()` in R (#1400, #1414, #1419, #1445, #1450).

### Packaging and guides

- The R source package includes more standalone tests and checks the
  test helper paths before packaging. The CRAN rehearsal also checks
  development R on Linux (#1276, #1446).
- Python reference links now open the matching class or method. A short
  parameter name without a local section stays as code. The reference
  shows both `pricing.price()` and `pricing.Price` on case-insensitive
  filesystems. Source links open the Python modules and type declarations
  on GitHub (#1383, #1386, #1452).

## 0.7.0 (2026-12-11)

### Breaking changes

- Rust: `Dist` has two new variants, `Dist::Kumaraswamy` (#1337) and
  `Dist::Kappa` (#1338), so a `match` on `Dist` without a wildcard arm
  needs arms for them (`cargo semver-checks` on the 0.7.0 dry run).
- Rust: `Provenance` has a new public field, `build: Option<String>`, so a
  struct literal of it needs `build: None` (or a value). `Provenance`'s
  `==` now compares every field but `build` (#1323).
- R: `provenance()` returns the random number seed as a character string
  (`"42"`, or `NULL` without one), exact for every 64-bit value where a
  double was exact only below 2^53, and `parameters`, `samplers` and
  `versions` as data frames with character columns `name` and `value`,
  one row per pair, where they were named lists, so two parameters of the
  same name are both kept. Read a parameter with
  `p$parameters$value[p$parameters$name == "copula"]` (#1321).
- Rust, Python and R: `Truncated::new`, `PolicyLimits::new`, `Affine::new`
  (for its inner severity), `Grid::local_moment`, `Grid::rounding`,
  `Grid::lower`, the grid recommenders and audits, `AttritionalClass::new`,
  the occurrence exceedance views and the pricing curves refuse a severity
  that can be negative (an `Affine` with a negative shift, a generalised
  Pareto from a negative location, or a mixture that holds one), where they
  used to give the results of a loss from zero. A saved document that wraps
  a generalised Pareto from a negative location is refused when read. The
  `lev` and `stop_loss` of a generalised Pareto from a negative location are
  those of the loss as it is, so `lev(l) + stop_loss(l)` is the mean (#1340,
  #1359). Details under "Distributions and probability".
- Rust: `DealRun::patterns` returns `Result<DealRun>` and refuses patterns
  that `MonthlyPatterns::new` would refuse (empty, of different lengths,
  or holding a value that is not finite), so a run built from a
  `MonthlyPatterns` struct literal can no longer write a document that
  `DealRun::from_json` refuses (#1328). Python and R are unchanged.
- Every loss of a Hawkes event set changes at a fixed random number seed
  (Rust `Hawkes::event_set`, Python `Hawkes.event_set`, R
  `hawkes_event_set()`): the losses are drawn from a sub-stream of the
  year's stream of their own, so a change of the process's parameters
  leaves the losses two runs share as they were. The times and counts,
  and `annual_counts`, do not change. The draw order is recorded as the
  sampler id `hawkes_event_set = substreams/2026-12`, and every seeded
  result now lists it in `Provenance::samplers`, so
  `replays_same_draws` no longer matches a record saved by an earlier
  build, for any model. The stream scheme stays
  `chacha20/sim-index/v1` (#1324).

### Guides

- Revised 71 of the 93 actuarial guide and example files for clarity. The
  Python and R guides now explain how to add IFRS 17 contracts to an open
  group, interpret reserve error and coverage, and read the midpoint PIT
  when losses tie. The worked calculations and recorded outputs are preserved
  (#1304, #1307).
- Documentation fixes for 0.6.1: corrected release installation minimums
  (Rust 1.92, Python >= 3.9 wheels vs source builds, R >= 4.2.0 and S7 >=
  1.0.0) and default Python/R neural-network (`nn`/CANN) binding coverage;
  added a compact P&C task map across `README.md`, `python/README.md` and
  `R/prospicio/pkgdown/index.md` and updated `choosing-a-method.md`;
  clarified paid vs reported reserves, case outstanding/IBNR reconciliation,
  and BF vs Cape Cod ELR sources in both reserving-methods guides; and
  aligned ratemaking scope and the Werner-Modlin guides with the shipped
  policy-earning API (`earned_exposure`) (#1299, #1300, #1301, #1302).
- Worked Python (`docs/guides/logistic-credibility.md`) and R
  (`docs/guides/logistic-credibility.qmd`) guides for the logistic credibility
  with temporal decay models shipped in 0.6.0 (Morris 2026), covering response
  and family choice, fitting on earlier periods, renewal pricing without
  future-outcome leakage (including a missing policy year and an unseen
  account), a hand-checked renewal blend, out-of-time scoring, and Bayesian
  conservative rate quantiles versus future-outcome quantiles (#1305).

### Aggregate and reinsurance

- Attritional losses by class of business: `attritional_losses(classes,
  copula, n_sims, seed)` in the new `prospicio_aggregate::attritional`
  simulates one labelled column per class, each class (`AttritionalClass`)
  a name, a premium and the distribution of its loss ratio, the classes
  joined by an optional copula. The draws are those of `copula::simulate`
  on the loss ratios scaled by the premiums, bit for bit; without a copula
  the classes are independent. The result is an event set's aggregate part
  (`EventSet::with_aggregate_part`), with the classes, the copula's
  document (the new provided method `Copula::document`, `None` for a
  copula without one, which is recorded by its dimension), the random
  number seed and an input hash in its provenance.
  Python `aggregate.attritional_losses(names, premiums, loss_ratios,
  n_sims, seed, copula=None)` and R `attritional_losses()` (#1344).
- The functions that read a loss from zero up refuse a severity that can
  be negative, with the lower end of its support in the error:
  `recommend_grid`, `fft_auto`, `recommend_portfolio_grid`, `audit_grid`,
  `validate_grid`, `audit_portfolio_grid`, `AttritionalClass::new`,
  `program_occurrence_exceedance` and the ceded and net views of
  `program_occurrence_pml`. `CollectiveModel::mean` and `variance` are of
  the losses as they are under such a severity (#1340).
- The event set document (`EventSet::to_json`, `risk_rs.event_set`) is at
  format version 2: it records the stream scheme and the crate versions
  that drew the years (`stream_scheme`, `versions`, as a predictive
  distribution's provenance writes them), and writes the random number
  seed as a string of its decimal digits, so a seed above 2^53 stays exact
  in a JavaScript `JSON.parse`. `EventSet::stream_scheme` and
  `EventSet::versions` return them: set by `simulate_events`,
  `simulate_events_weighted` and a risk profile's simulation, and by the
  new `EventSet::drawn_by_this_build` for years a simulation in this build
  draws by hand; `None` for years from elsewhere and for a version 1
  document, which still reads. A build older than this one
  refuses a version 2 document (#1322).
- Event loss tables and year loss tables save and reload as versioned JSON
  documents, every number bit for bit: `EventLossTable::to_json` and
  `from_json` (`risk_rs.event_loss_table`), `UnitEventLossTables::to_json`
  and `from_json` (`risk_rs.unit_event_loss_tables`, the long table) and
  `YearLossTable::to_json` and `from_json` (`risk_rs.year_loss_table`, with
  the slots, times, labels and source hash when set), each at format
  version 1. A loaded table is rebuilt through its constructor, so a
  document it refuses is refused with its message. `EventLossTable` now
  keeps the independent and correlated standard deviations as given, so
  two tables with the same sums split differently are no longer equal.
  Python `EventLossTable.to_json` and `from_json`, the same on
  `UnitEventLossTables`, and `aggregate.ylt_to_json` and `ylt_from_json`
  (the arguments of `EventSet.from_ylt`); R `elt_to_json()`,
  `elt_from_json()`, `ylt_to_json()` and `ylt_from_json()`, and
  `unit_event_loss_tables()` now keeps its long table as `columns` (#1319).
- A Hawkes event set records the build's samplers in its provenance
  (it recorded none) (#1324).
- A tower document reads `null` as absent for every optional key, as it
  already did for most: the layer keys `pro_rata_time`, `allocation`,
  `ceding_commission` and `brokerage`, and a deduction's `inside_nmbf`,
  refused it, so a document written with unset options as `null` (as
  JavaScript's `JSON.stringify` writes them) now reads (#1332).
- A tower whose layer allocates its limit pro rata (`"allocation":
  "pro_rata"`) is saved at the new tower format version 14, with or
  without a panel, so that an older build refuses the document rather
  than apply the limit in event order without an error. A build that
  reads up to version 13 refuses a document stamped 14; documents
  written before keep reading (#1329).
- A deal scale's flat commission (`DealScale::commission` set to
  `Commission::Flat`) is saved in the tower document as the deal key
  `"ceding_commission"`, at tower format version 14; it was dropped, so
  the reloaded deal had no commission. A deal with both
  `"ceding_commission"` and `"sliding_scale"` is refused (#1330).

### Pricing

- A paid pattern by class of business for the cash-flow engine:
  `PatternDraws::from_classes(losses, dim, patterns, fallback_weights)`
  gives each simulation the average of the class patterns weighted by its
  class losses, which is exact because payments are linear in the losses,
  for `CashflowTerms::run_with_patterns`; a simulation with no loss takes
  the fallback weights. Only the ratios of the losses and of the weights
  count, so a total too large for a number still blends, and each month
  of a blend lies between the class patterns it averages. Python
  `pricing.paid_patterns_by_class` and R `paid_patterns_by_class()` return
  the rows for `paid_patterns` (#1344).
- `SeverityCurve::new`, `TabulatedCurve::from_severity`, `ilf`,
  `loss_elimination_ratio` and `InsuranceCharge::from_severity` refuse a
  severity that can be negative, with the lower end of its support in the
  error (#1340).
- Saved documents for the inputs of a deal, each with `to_json` and
  `from_json` (format version 1, numbers bit for bit, rebuilt through the
  validated constructor): `risk_rs.payment_pattern` (`PaymentPattern`),
  `risk_rs.monthly_patterns` (`MonthlyPatterns`, the object a deal run
  nests), `risk_rs.cashflow_terms` (`CashflowTerms` with its requirements,
  funding and every other rule) and `risk_rs.cat_bond` (`CatBond`).
  `CatBond::principal_amount` and `CatBond::term_length` read the principal
  and the term. Python: `to_json` and `from_json` on `PaymentPattern`,
  `CashflowTerms` and `CatBond` (which also gains `principal` and
  `term_years`), and `monthly_patterns_to_json` and
  `monthly_patterns_from_json`. R: `payment_pattern_to_json()`,
  `cashflow_patterns_to_json()`, `cashflow_terms_to_json()` and
  `cat_bond_to_json()`, each with a `_from_json()` twin (#1320).
- `PaymentPattern::new` keeps shares that already sum to 1 within `1e-12`
  as given, so a pattern rebuilt from its own `times()` and `shares()`
  equals it bit for bit; other shares are still divided by their sum
  (#1327).

### Distributions and probability

- `prospicio.__version__` in Python, the installed package's version
  (`importlib.metadata.version("prospicio")`); R has
  `packageVersion("prospicio")` (#1323).
- Provenance records name the build that made them when the release
  number does not: `build` is `"git:"` and the commit a Python or R
  library was built from, and none for a release build or a build without
  git. It is in Python's `provenance()` dict (`None` when absent), R's
  `provenance()` list (`NULL` when absent) and the saved documents, as the
  key `build` written only when known; no format version changes. Records
  that differ only in `build` compare equal in Rust and share streams. A
  Rust program can set its own with `provenance::set_build` (#1323).
- A copula saves and reloads as a versioned JSON document,
  `risk_rs.copula`: `AnyCopula::to_json` and `AnyCopula::from_json` in
  `prospicio_prob::copula_serial` (and a `to_json` on each of
  `GaussianCopula`, `StudentTCopula`, `ArchimedeanCopula` and
  `NestedArchimedeanCopula`). The Gaussian and Student t copulas save their
  Cholesky factor, so the reload draws the same numbers bit for bit; a
  hand-written document may give a `correlation` matrix instead. A nested
  tree is saved to 63 levels (the nodes from the root to the deepest
  node), the depth the JSON reader takes; `to_json` refuses a deeper one. Python
  `to_json()` on each copula class and `risk.copula_from_json`; the R
  binding is #1325 and vine copulas are #1318 (#1317).
- A claim count saves and reloads as a versioned JSON document,
  `risk_rs.count_distribution`: `CountDist::to_json` and `CountDist::from_json`
  in `prospicio_prob::count_serial` for every count family (Poisson, negative
  binomial, binomial, logarithmic, zero-modified, mixed Poisson, compound
  Poisson and empirical, the zero-modified and compound ones nesting their
  inner count), numbers bit for bit and each count rebuilt through its
  validated constructor. A document nests at most 127 levels of JSON, the
  depth the reader takes (a chain of 127 nested counts, the innermost
  included, or of 126 when the innermost is a mixed Poisson or empirical
  count); `to_json` returns a `Result` and refuses a longer chain. Python
  `distributions.count_to_json` and `count_from_json`, and a `Count` now
  pickles; the R binding is #1325 (#1316).
- The excess of a quantile and of a tail value at risk over the mean, the
  capital measure "the 99.5th percentile less the expected loss":
  `Empirical::var_excess(p)` and `tvar_excess(p)` on a `Sampled` and on the
  total of a `PredictiveDistribution`, with `var_excess_with` and
  `tvar_excess_with` under a quantile or a TVaR method. A statistics table
  reports them as the cells `"Percentile <q> - Mean"` and
  `"TVaR <q> - Mean"`, chosen with `StatisticsGrid::var_excess_levels` and
  `tvar_excess_levels` and placed after the percentiles and after the
  TVaRs; a table without them is unchanged. The bootstrap's standard
  errors, the items read at a driver's ranks (the reading less the table's
  own mean) and a deal book's distribution (each deal less its own mean, so
  the deals add up to the book read at the same ranks less its mean, which
  is the book's own cell where the grid's method selects the same
  simulations) carry the cells too. Python
  `Sampled.var_excess`, `Sampled.tvar_excess`, the same on
  `PredictiveDistribution`, and the keywords `var_excess_levels` and
  `tvar_excess_levels` of `risk.statistics`, `risk.co_statistics`,
  `risk.bootstrap_se` and `DealBook.distribution`. R `var_excess()` and
  `tvar_excess()`, and the same two arguments on `statistics()`,
  `co_statistics()`, `bootstrap_se()` and `book_distribution()` (#1343).
- A correlation matrix between classes, expanded to the members of each
  class: `expand_correlation` in `prospicio_prob::correlation` takes the
  class matrix, the class of each member and the correlation between two
  members of one class (one value per class), and returns the matrix
  between the members with a unit diagonal. Whether it is positive
  definite is reported and is not an error, with the reason in words when
  it is not (a within-class correlation of 1, one too low for the size of
  its class, or correlations between classes too strong for those within
  them), so that `nearest_correlation` can repair it when the caller
  chooses. Python `risk.expand_correlation` (class indices from zero) and R
  `expand_correlation()` (class indices from one, or class names matched
  against the dimension names of the class matrix) (#1342).
- Hosking's four-parameter kappa distribution (Hosking 1994):
  `Kappa::new(xi, alpha, k, h)`, with
  `P(X <= x) = (1 - h (1 - k z)^(1/k))^(1/h)` at `z = (x - xi) / alpha` and
  a closed quantile, so it samples by inverse transform. It holds the
  generalised Pareto (`h = 1`), the generalised extreme value (`h = 0`) and
  the generalised logistic (`h = -1`) distributions with the same `xi`,
  `alpha` and `k`, and Mielke's kappa distribution (`h < 0`, `k < 0`, a
  lower end at zero); `k` is minus the shape of `Gpd`. It has the ends of
  its support (`lower_bound()`, `upper_bound()`), a quantile from the
  probability above (`quantile_upper`), a log density (`ln_pdf`), a mean
  and a standard deviation that keep their digits as `k` tends to zero,
  and a skewness and an excess kurtosis; a moment that does not exist is
  infinite (the mean with the sign of the heavy tail) or NaN. These
  functions are tested for shapes that are zero or between `1e-300` and 50
  in size, a scale from `1e-300` to `1e300` and a location up to `1e300`
  in size, and every function returns NaN outside that range. It is a variant of `Dist`
  and the family `kappa` of the saved distribution document, at format
  version 1. Where its lower end is finite and neither shape is above 1 it
  is a severity, with limited expected values and layers by quadrature of
  its distribution function below the median and of its survival function
  above it, under the rule for a severity that can be
  negative when that end is below zero; these return NaN where an
  argument divided by the scale leaves the floats' range, for a limit
  at which a heavy tail (`j k < -0.9` for the moment of order `j`) has
  underflowed, and for the expected excess, the tail value at risk and a
  layer without a limit where the moment only just exists
  (`j k < -0.952`) or the retention lies so far up the tail that the
  survival function is below `1e-260` there (zero where the value is
  below the smallest float); where its support has no lower
  end (`h <= 0` with `k >= 0`) or a shape is above 1 it is a distribution
  and not a severity, and is refused by name where a severity is asked
  for. Python `distributions.Kappa(xi, alpha, k, h)`, R
  `kappa_distribution(xi, alpha, k, h)`. The maximum likelihood fits and
  `fit_targets` do not fit it, and there is no L-moment fit yet (#1338).
- Fixed: the expected excess (`stop_loss`) of a bounded generalised
  Pareto (`Gpd` with `xi < 0`), and its layers from an attachment above
  the location that reach the end of the support, were NaN from many
  retentions inside the support (`Gpd::new(-0.7, 1.0)` at
  `0.0035714285714285718`, for one), where the width left to the end of the support rounded one unit short
  of the end of the excess's own support (#1360).
- The Kumaraswamy distribution, a second family on a bounded interval
  beside the beta: `Kumaraswamy::new(a, b, scale)` on `[0, scale]`, with
  `P(X <= x) = 1 - (1 - (x / scale)^a)^b` and a closed quantile, so it
  samples by inverse transform. It has the limited expected values, layers
  and moments of the other severities in closed form
  (`E[X^k] = scale^k b B(1 + k/a, b)`), a skewness and an excess kurtosis,
  and a log density, `Kumaraswamy::ln_pdf`; `a = 1` is the beta with shapes
  1 and `b`, and `b = 1` the power distribution. It is a variant of `Dist`
  and the family `kumaraswamy` of the saved distribution document, at
  format version 1: a new family is a new `family` string, so a build from
  before it refuses the document with "unknown family". Python
  `distributions.Kumaraswamy(a, b, scale=1.0)`, R
  `kumaraswamy_distribution(a, b, scale = 1)`. The maximum likelihood fits
  and `fit_targets` do not fit it yet (#1337).
- `prospicio_math::special::beta_fraction(a, b, x, y)`, the continued
  fraction of the incomplete beta function without its front factor
  (DiDonato and Morris 1992), for a product in which the beta function
  cancels: built from `x` and `y = 1 - x`, it keeps its digits at a shape
  of `1e13` away from the end of its domain. Just below that end it
  takes about `5.5 a^(1/3)` terms at equal shapes `a` and is NaN past its
  10,000, from shapes of about `7e9` each (#1337).
- `Dist::skewness()` and `Dist::excess_kurtosis()` are NaN, for every
  family that takes them from its moments, where the power of the
  variance they divide by is below the smallest normal number (a
  standard deviation below about `1e-103` and `1e-77`): a subnormal
  divisor gave an excess kurtosis of -1.286 for the uniform on
  `[0, 1e-80]`, where it is -1.2 (#1337).
- `fit_targets` fits a lognormal, gamma, Weibull, Burr, Lomax, loglogistic or
  exponential severity to target statistics, for when there are summary
  figures and no data: a mean, standard deviation, coefficient of variation,
  skewness, excess kurtosis or quantiles, each with a weight. The fit
  minimises the weighted squared relative error and reports each statistic's
  fitted value and error; a statistic that rounding would spoil is NaN.
  Python `distributions.fit_targets` and `TargetFit`;
  the R binding is #1325 (#1315).
- The nearest correlation matrix, for a matrix that is not positive
  definite: `nearest_correlation` and `nearest_correlation_with` in the new
  `prospicio_prob::correlation`, by Higham's alternating projections with
  Dykstra's correction and a floor on the eigenvalues (`1e-8` by default),
  so that `GaussianCopula::new` and `StudentTCopula::new` accept the
  result. It reports the Frobenius distance and the largest change of an
  entry from the matrix given, the smallest eigenvalue before and after,
  the sweeps run and whether they converged; a matrix that is valid already
  comes back unchanged. The copula constructors still refuse an invalid
  matrix: a repair is a step the caller takes. Python
  `risk.nearest_correlation` and R `nearest_correlation()` (#1341).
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
- Fixed: a saved `PolicyLimits` distribution reloads with its weights bit
  for bit. The reader no longer divides weights that already sum to 1 by
  their sum again, which could move the last bit of a weight (for example
  weights of 3, 3, 3 and 1).
- `Provenance::to_json` and `Provenance::from_json` save the provenance
  record as a JSON document of its own (`risk_rs.provenance`, version 1),
  to keep apart from the draws: the object the predictive distribution
  document nests, with `format` and `format_version` added. Python:
  `PredictiveDistribution.provenance_to_json()` and
  `provenance_from_json()`, which returns the dict `provenance()` returns;
  R: `provenance_to_json()` and `provenance_from_json()` (#1321).
- R bindings for the fit to target statistics and for the saved documents of
  claim counts and copulas: `target_fit()` fits a lognormal, gamma, Weibull,
  Burr, Lomax, loglogistic or exponential severity to a mean, standard
  deviation, coefficient of variation, skewness, excess kurtosis or
  quantiles, each with a weight, and returns the distribution, a table of
  each target's fitted value and relative error, and the fitted
  distribution's statistics; `count_to_json()` and `count_from_json()` save
  and reload any claim count, and `copula_to_json()` and
  `copula_from_json()` a Gaussian, Student t, Archimedean or nested
  Archimedean copula, numbers bit for bit (#1325).
- Fixed: `SizeOfLoss::layer_second_moment` and `layer_third_moment` return 0
  for a limit below zero, as `layer` does, where they panicked.
- `StreamRng::substream(k)` in `prospicio_core` returns sub-stream `k` of a
  random number stream, which starts at ChaCha block `k * 2^32`: 2^32
  sub-streams of 2^32 blocks each, so each piece of a simulation can draw
  from its own range and adding draws to one piece never shifts another.
  Sub-stream 0 is the stream itself. No draw changes (#1324).
- `fit_targets_wrapped` fits a lognormal, gamma, Weibull, Burr, Lomax,
  loglogistic or exponential severity under a fixed truncation, scale and
  shift or policy limits to statistics of the wrapped loss (the mean and a
  percentile of losses above a deductible and capped at a limit, say): the
  wrappers' terms are given and the family's parameters are fitted, and
  the fit reports the wrapped distribution, the fitted member of the family
  and the wrappers. Python `fit_targets(..., wrappers=[...])` with
  `TargetFit.inner` and `TargetFit.wrappers`; R
  `target_fit(..., wrappers = list(...))` with `inner` and `wrappers` in
  its result. A candidate under which a truncation's window holds less
  than about 1e-8 of the probability on its side of the median is not a
  fit, since the window then keeps too few digits (#1339).
- Every severity reports a skewness and an excess kurtosis:
  `Dist::skewness()` and `Dist::excess_kurtosis()`, Python `skewness()` and
  `excess_kurtosis()` on the distribution classes, R `skewness()` and
  `excess_kurtosis()`. The lognormal, gamma, Weibull, exponential, Burr and
  loglogistic use closed forms; a truncated or capped severity, a mixture
  and the other families go by their first four moments, with a quadrature
  of the survival function where a moment has no closed form. The value is
  NaN (`NA` in R) where the moment does not exist or cannot be given to
  1e-6. `Severity::fourth_moment()` joins `third_moment()`, and `Truncated`
  and `PolicyLimits` now have both, so `compound_moments` takes a truncated
  or a capped severity (#1339).
- `Severity::breaks()` lists the points inside a severity's support where
  its survival function jumps or bends (policy limits, the band averages
  of a size-of-loss table, the ends of a mixture's components, piecewise
  Pareto thresholds, an ogive's boundaries, and a wrapped severity's own
  points), empty by default, and
  the quadratures of a survival function are split there.
  `layer_third_moment` was wrong where its range held such a point: by
  2.6e-4 for a mixture of two Paretos from different thresholds, and by up
  to 4e-3 for a steep Pareto taken from below its threshold. So were the
  mean and the variance of a `Truncated` on a window narrower than its
  lower end over policy limits with a limit inside the window, by up to
  8e-4 (#1339).
- `Affine::third_moment()` is infinite, not NaN, when the inner third
  moment diverges and the shift is zero, and the third moment of a
  truncated Pareto keeps its digits as `alpha` nears 3 (#1339).
- The mean and the variance of a `Truncated` on a window that holds little
  of the inner probability no longer spend their quadrature on the
  rounding of the distribution function: one evaluation that took 50 to
  90 ms takes about 0.1 ms, to the same digits (#1339).
- `Severity::survival_rounding()` states the rounding error of a
  severity's survival function: zero by default, and for a `Truncated`
  four units in the last place of `S(lower)` over the window's
  probability, passed on by `Affine`, `PolicyLimits` and `Mixture`.
  `layer_third_moment` and the other moment quadratures stop at it, and
  the skewness and the excess kurtosis count it under any wrapper
  (#1339).
- `Truncated::quantile` above 50% on a window below the inner severity's
  median is bisected on the distribution function. It used the survival
  function, a difference of two values near 1 there: the 90% quantile of
  a lognormal(7, 1.2) truncated to (0, 0.1] was 5e-4 off (#1339).
- One rule for the random number seed in saved documents, written down in
  `docs/architecture.md`: writers write a string of its decimal digits,
  readers take that string (no sign, no leading zeros) or a JSON number
  that fits a `u64`. The provenance
  reader (`Provenance::from_json` and the predictive distribution
  document) now takes a JSON number too (#1322).
- Vine copulas save and reload in the copula document, `risk_rs.copula`
  version 1, as two new families: `vine` for a C- or D-vine
  (`VineCopula`: `kind`, a 0-based `order`, `trunc_level` and the pair
  copulas by tree) and `r_vine` for an R-vine (`RVineCopula`: its 1-based
  R-vine `matrix` as vinecopulib writes it, `trunc_level` and the pair
  copulas). `AnyCopula` gains `Vine` and `RVine`, both types have
  `to_json`, and the reload draws the same numbers bit for bit. Python
  `to_json()` on `VineCopula` and `RVineCopula` and `copula_from_json`
  returning them; R `copula_to_json()` and `copula_from_json()` for vines.
  Recorded output changes: `attritional_losses` with a vine copula now
  records the vine's document in its provenance parameter `copula` and in
  its input hash, where it recorded `dimension d`, so such a run's input
  hash differs from before; its draws do not change (#1318).

### Fixes

- The readers of event sets, triangles, predictive distributions and
  reserving fits (and so of the IFRS 17 group states, which read through
  them) now refuse a document stamped `format_version` 0, as the other
  readers already did; no writer ever wrote one. They share the other
  readers' check, so a missing, 0 or newer version is refused with the
  same message, `format_version 0; this build reads 1 to 1` (#1331).

## 0.6.0 (2026-12-05)

### Breaking changes

- R: the package requires S7 1.0.0 or later (`Imports: S7 (>= 1.0.0)`);
  update S7 before installing it (#1261, #1280).
- Callers of the Tweedie distribution should handle `NaN` for an interior
  CDF or survival probability and an error for an interior quantile when
  its mixture sum exceeds the supported numerical range; Rust callers can
  inspect `Tweedie::unresolved()` for that mixture limit. Separately, a
  pointwise density or log density can return `NaN` where its terms are
  not determined in double precision; that check is made at each point
  and `Tweedie::unresolved()` does not report it. The quantile at
  probability 1 is now positive infinity even when the zero atom rounds
  to 1 (#1286).
- Users of development snapshots between #1284 and #1288 should update
  their logistic credibility fits. The type first ships in 0.6.0.
  `LogisticCredibilityPriors` gained a public field
  `log_shape_gamma`, and the `listing_2` logistic credibility priors now put brms's
  default `Gamma(0.01, 0.01)` prior on the shape `exp(log_shape)`, as the
  paper's Listing 2 does, so MAP fits with that preset move slightly (on
  Commercial Auto the log shape by -0.0015, `b_Z` by 0.0001) and their
  `log_prior` includes the term. To reproduce the earlier Listing 2 MAP fit,
  call `set_log_shape_gamma(None)` on the Rust preset, pass
  `priors={"preset": "listing_2", "log_shape_gamma": None}` in Python, or use
  `priors = list(preset = "listing_2", log_shape_gamma = NULL)` in R. An
  explicit normal prior on `log_shape` replaces the preset. Requesting both
  shape priors raises an error (#1236, #1288).

### Reserving

- The Munich chain ladder bootstrapped after Liu and Verrall (2010):
  `MunichBootstrap` resamples each link's paid, incurred and ratio
  residuals together and gives the predictive distributions of the paid and
  incurred reserves (`reserves_paid`, `reserves_incurred`), their
  correlation, and completed paid and incurred triangles with each
  projected cell's simulated mean, standard deviation and percentiles;
  Python `MunichBootstrap(...).fit(triangle, "paid", "incurred")`, R
  `munich_bootstrap()` (#1275, #1283).
  On the Lloyd's example the default bootstrap gives larger total paid
  and incurred prediction errors than Liu and Verrall's Table 9. The
  discrepancy remains open (#1287, #1293, #1297).
- JavaScript: the completed triangle of a fit, `completedChainLadder`,
  `completedMack` (with each projected cell's prediction error),
  `completedBornhuetterFerguson` and `completedOdpBootstrap` (each cell's
  standard deviation and percentiles at `levels`): a row-major grid per
  segment with each cell's status and the tail's age, and the same cells as
  one long table, from the Rust core (#1274, #1279).
- JavaScript: a key or measure column named `__proto__` is kept in the
  tables of every reserving fit, where it used to vanish (#1279).

### Models

- Bayesian logistic credibility (Morris 2026): `BayesLogisticCredibility`
  samples the posterior of a logistic credibility model with NUTS, every
  chain starting at the MAP mode of the same unbounded model, with the
  paper's Listing 2 and sampler as a preset. Every sampled parameter needs
  a prior except the gamma's and Tweedie's log shape; a free negative
  binomial size needs a proper prior, and the MAP fit the chains start from
  must converge. A fit gives sampler diagnostics, parameter
  and decay-rate intervals, each account's posterior of `Z`, the decay rate
  and the rate, the conservative rate `R*(q)`, the joint posterior
  predictive, posterior predictive intervals and held-out coverage, PSIS-LOO
  on the weighted pointwise log-likelihood and the ELPD comparison of two
  fits. Rust `prospicio_bayes::credibility::BayesLogisticCredibility`
  (and `prospicio_glm::logistic_credibility::LogisticCredibilityPosterior`,
  `LogisticCredibility::posterior`), Python
  `prospicio.credibility.BayesLogisticCredibility`, R
  `bayes_logistic_credibility()`, `bayes_logistic_credibility_paper()` and
  the `bayes_logistic_credibility_*()` functions (#1236, #1288).
- Logistic credibility with temporal decay, the joint gamma fit (Morris
  2026): `LogisticCredibility` fits the credibility weight, the decay of the
  account's experience and the complement in one exposure-weighted gamma
  likelihood, by maximum likelihood or MAP with the paper's prior presets,
  with arithmetic or geometric blends, scalar, continuous or banded decay,
  account-clustered sandwich errors, likelihood-ratio tests, exact rolling
  Bühlmann–Straub nesting, per-account components, effective lookback and
  new-account prediction. Rust `prospicio_glm::logistic_credibility`, Python
  `prospicio.credibility.LogisticCredibility`, R `logistic_credibility()`
  (#1234, #1284).
- Logistic credibility likelihoods and predictive intervals (Morris 2026):
  `LogisticCredibility` now takes a family, the gamma (the default,
  unchanged), the Tweedie with a given power for loss ratios with zero
  years, or the Poisson or negative binomial on a count panel, with
  exposure as an offset and unit weights; dispersion constant or linear in
  log exposure; and a fit gives each row's plug-in predictive distribution,
  quantiles and interval, held-out coverage overall and by exposure band,
  and profile-likelihood intervals for any free parameter, with open
  infinite ends where the likelihood does not bound it. The
  likelihood-ratio test refuses count fits on different counts or
  calendar offsets and a free dispersion slope that no exposure
  identifies. Rust
  `prospicio_glm::logistic_credibility`, Python
  `prospicio.credibility.LogisticCredibility`, R `logistic_credibility()`,
  `logistic_credibility_predictive()`, `logistic_credibility_quantiles()`,
  `logistic_credibility_coverage()` and `logistic_credibility_profile()`
  (#1235, #1286).
- Logistic credibility experience panel, held-out scoring, account-level
  bootstrap intervals and pre-modelling signal diagnostics in
  `prospicio_glm::logistic_credibility` (`ExperiencePanel`,
  `PanelStandardization`, `weighted_mse` on ratio and log scales,
  `calibration_slope`, `score_predictions`, `signal_check`), bound in Python
  (`prospicio.credibility`) and R (`experience_panel()`,
  `experience_panel_new()`, `ewma_experience()`, `weighted_mse()`,
  `calibration_slope()`, `score_predictions()`, `signal_check()`) (#1233, #1282).

### Excel

- Simulated-year reinsurance towers and counterparty `Panel` default on
  the sheet (#1223, #1281): `PRO.CAP.TOWER.APPLY` (annual gross losses or a YLT
  through `Tower::apply_annual` / `Tower::apply`), `PRO.CAP.TOWER.SIM`
  (asynchronous `simulate_events` + `Tower::apply` with explicit `seed`),
  `PRO.CAP.PANEL.APPLY` (`Panel::apply`: credit loss, net recovery and net
  after default by layer) and `PRO.CAP.PANEL.REINSURERS`
  (`Panel::by_reinsurer`: per-reinsurer credit loss, exposure after
  collateral and default indicator). Results spill as a year-by-year table
  (`Year`, `Gross`, `ceded:<layer>`, `Net`, ...) that chains directly into
  the panel functions with no handles, or as a component summary exhibit
  (mean, SD, CV, min, max, VaR and TVaR). Both worksheet tables and
  `Tower`/`Panel` JSON documents are supported, along with optional
  wrong-way drivers and `gaussian`, `student_t` and `clayton` default
  factors. Existing grid tower formulas (`PRO.PRC.TOWER.PRICE`,
  `PRO.PRC.LAYER.TERMS`) are unchanged.

### Bindings

- R: the package uses S7 1.0's hooks (`S7_on_load()`, `S7_on_unload()`
  and `S7_on_build()` in `R/zzz.R`), so its namespace no longer holds
  copies of `print`, `predict` and the other generics it adds methods to.
  `S7_on_unload()` unregisters methods on S7 generics of other packages;
  the S3 methods on base and stats generics stay registered after
  `unloadNamespace()` until the next load replaces them. Rust errors raised in methods of S7 generics take their
  call from `S7::S7_generic_call()` (#1261, #1280).

### Packaging

- The R package's CRAN source tarball: `validation/scripts/cran_tarball.py`
  builds it with the third-party crates vendored in
  `src/rust/vendor.tar.xz` and their authors in `inst/AUTHORS`. The Release
  workflow checks the tarball on Linux, Windows and macOS. Cargo builds
  offline on all three platforms with two jobs. Linux also runs the R check
  with networking disabled. The package's `configure` checks for Cargo,
  requires rustc 1.92 or later and prints both tool versions. Under
  `R CMD check` the Rust code uses two threads. The submission to CRAN stays the
  maintainer's (#1276, #1285).

### Fixes

- A logistic credibility fit now selects a converged optimizer start when its objective ties the best one within numerical precision. This allows the Bayesian fit to use that converged MAP solution (#1236, #1288).
- Excel triangle imports use Calamine 0.39.0, which fixes denial-of-service issues in the XLS, XLSB and ODS readers. [RUSTSEC-2026-0628](https://rustsec.org/advisories/RUSTSEC-2026-0628.html) (#1235, #1286).
- The Tweedie distribution with power near 2 (a Poisson mean above
  10 million expected claims, as at mean 1, dispersion 0.05 and power
  1.999999) gave a distribution and survival function of 0 and a quantile
  that never returned. Above a Poisson mean of 1,000 the mixture is now
  summed from its mode with saddle-point Poisson weights, above 1e6 by a
  quadrature over real claim counts (so the largest power below 2 works),
  and the quantile is a root search from a bounded bracket, in log scale
  for lower quantiles near 0 (the 2.5% quantile at mean 1, dispersion 20,
  power 1.99999 is 1.04e-31, not 2.9e-16); smaller means are unchanged.
  The density keeps its value at subnormal totals (y = 1e-310 at mean 1,
  dispersion 20, power 1.99999) and with severity shapes near 1e9 (power
  1 + 1e-9), where it had been NaN and +inf. Every mean, dispersion and
  power in range still constructs, with its moments, provided the derived
  gamma scale and shape are positive finite doubles; where the sums are
  not computed (an infinite Poisson mean, a Poisson mean beyond about
  1e30, or more than the chosen budget of ten million terms for nearly
  degenerate severities, a cost limit and not an impossibility), the
  distribution function, survival function and layer moments are now NaN
  and the quantile an error, with the reason from the new
  `Tweedie::unresolved()`. Before, they returned wrong values or did not
  return. The boundary values stay exact everywhere: the distribution and
  survival functions at +inf are 1 and 0, an empty layer (limit 0 or
  attachment +inf) is 0, and an unlimited layer from 0 or below returns
  the mean, second moment, variance and third moment analytically
  rather than by the sums (the variance as the variance, not as the
  difference of two rounded moments); a shifted
  distribution's unlimited third moment still pays only positive losses.
  Extreme means and dispersions retain representable compound parameters
  and moments. The 100th percentile is infinite even when the probability
  of zero rounds to one.
  The density is checked on its own at each point: near power 1 it is now
  NaN where the gamma shapes are so large that the double parameters do
  not determine it (mean 1, dispersion 1e-18, power 1 + 1e-13 returned a
  log density of -1621.8 against +19.80 from a 90-digit sum), where it
  had fallen back on Laplace's approximation; with it the logistic
  credibility Tweedie fit's log-likelihood and score are NaN, and a fit
  with no finite start is an error. The fit's Tweedie dispersion score no
  longer loses precision near power 1: it comes from the new
  `Tweedie::ln_pdf_with_dispersion_score`, formed about the series'
  central count with the rounding remainders of y / theta, alpha and
  theta, and matches 90-digit sums at the exact parameters to 1e-14
  (1e-8 at power 1 + 1e-7, dispersion 1e-9, where the posterior spans
  about ten counts; it
  had been 4 against 2.857 at mean 1, dispersion 0.7, power 1 + 2^-52,
  y = 3.5, and 4.25 against 4.50 at power 1 + 1e-7, dispersion 1e-9).
  Near power 1 the score is ill-conditioned in its inputs: y one unit in
  the last place lower or higher gives 0 or 5.71 there. The density and
  score take y / theta at the exact parameters, not from the stored gamma
  scale, which when subnormal is rounded far beyond double precision
  (mean and dispersion 2^-1022 or 1e-300 at power 1 + 2^-52 gave scores of
  -707 and 37,233,230.5 against 1.396 and 691.78). A gamma scale or Poisson
  mean near the subnormal range is now rounded once, to nearest with ties
  to even, deciding a value at or near a rounding midpoint by an exact
  integer comparison where every power has a small binary denominator
  (as p - 1 = 0.5 or 0.25), stepping past further midpoints where the
  computed value is more than one away (mean bits 0x49384f03e93ff9f5,
  dispersion 9 smallest subnormals, power 1.515625 now gives scale bits
  0x01bc999d82c41fe7, one unit higher than before); the same rounding
  applies to the variance and third moment, and a product far below the
  smallest subnormal is zero. A variance close to a power of two uses the
  spacing on each side. This also preserves the largest finite variance
  at the overflow threshold. A scale of exactly half the smallest subnormal
  is refused, one just above it is the smallest subnormal, and at
  dispersion 2^-1074, power 1.5, mean 225 the scale of 7.5 units rounds to
  8. Rust
  `prospicio_prob::Tweedie` (and `Tweedie::ln_pdf_with_claim_excess`,
  `Tweedie::ln_pdf_with_dispersion_score`, `Tweedie::unresolved`), Python
  `prospicio.distributions.Tweedie`, R `tweedie()` (#1235, #1286).
- The regularised incomplete gamma function summed its power series and
  continued fraction for at most 1e5 terms without checking convergence,
  so above shapes of about 1e8 it returned a truncated sum: at power 1.5
  and dispersion 1e-12 the Tweedie's distribution function at its mean
  was 0.386 against 0.5000000997, and its 95% interval held 88.7%. Above
  shape 1e4 it now uses Temme's uniform asymptotic expansion, and a series
  that does not converge gives NaN. Every gamma-based distribution function
  is affected at those shapes (gamma, inverse gamma, Weibull and
  exponential layers, Tweedie, chi-square p-values): Rust
  `prospicio_math::special::gamma_inc`, through every binding (#1235, #1286).
- Mack's sigma (`Development`, `Mack` and the methods built on them) is
  exactly 0 at an age whose link ratios are all equal and make up the
  factor alone (an origin moving from 0 to a positive value adds to the
  volume factor and keeps the formula), instead of the
  round-off of `y - f x` near 1e-15, and the Munich chain ladder's `rho` is
  exactly 0 at an age whose paid-to-incurred ratios are all equal; ratios
  that differ, by however little, are unchanged. Incurred proportional to
  paid on non-integer values now gives the Munich chain ladder its chain
  ladders instead of failing with a non-finite projection. Where ratios
  differ but a residual `y - f x` rounds to 0, it is taken with a single
  rounding, so their small sigma is no longer 0 (#1283).
- R: a Rust error raised in `predict()`, `residuals()`, `hatvalues()`,
  `rstandard()`, `cooks.distance()` or `vcov()` on a fitted model, or in
  `vuong_test()`, `count_log_likelihoods()`, `quantreg_fit()` or
  `expectreg_fit()`, names the call that reached it: the generic's or
  function's name with the arguments as written (an S3 method shows the
  bare generic name, so `stats::predict(...)` reads `predict(...)`). It
  used to name `s7_call()`, or the function the call was made from
  (#1261, #1280).

## 0.5.0 (2026-12-02)

### Breaking changes

- Reserving (Rust): `prospicio_reserving::Error` has a new variant,
  `Completed`, for the completed triangle (breaking for an exhaustive
  match) (#1245, #1254).
- Reserving (Rust): `BayesOdp`, `BayesBf` and `Meyers` have a new public
  field, `cell_levels`, the percentile levels each projected cell keeps
  for its completed triangle, so a struct literal of one needs it (or
  `..Default::default()`) (#1247).
- `prospicio_pricing::earned::Date::plus_days` returns `Result<Date>` and
  fails when the date would fall outside 0001-01-01 to 9999-12-31, the
  years `Date::new` accepts; it used to wrap through `i32` and make dates
  whose `year_fraction` panicked (#1208).
- ESG (Rust, Python, R): `Svensson::spot`, `forward` and `discount` return
  NaN at a negative or NaN maturity instead of clamping it to 0, which gave
  the short rate for NaN and a discount factor above 1 for a negative
  maturity (#1209).
- Models: the scoring metrics refuse inputs they used to score silently.
  `metrics::deviance` and `Family::unit_deviance` treat a missing or
  infinite response, or one outside the family's range, as undefined
  (an inverse Gaussian response of -1 used to score 0, a negative Poisson
  response at a zero mean minus infinity), and refuse negative or
  non-finite weights; `ks_uniform`, `pit_histogram` and `pit_from_draws`
  refuse values outside [0, 1]; `roc` and `confusion_matrix` refuse a NaN
  or infinite score (so `roc`'s first threshold, +inf, given to
  `confusion_matrix`, predicts nothing positive, as its point on the curve
  does) and `confusion_matrix` a NaN threshold, while an infinite
  threshold is kept; and the other metrics refuse NaN or infinite losses,
  predictions, draws, exposures, premiums and weights. `Glm::fit` and
  `Gam::fit` refuse a tolerance that is not finite and positive,
  `max_iterations` of 0 and a fixed dispersion that is not finite and
  positive, and so do `NegativeBinomialGlm`, `DoubleGlm`, `Glmm` and
  `ElasticNet` for their tolerance and `max_iterations` (the elastic net
  used to accept an infinite tolerance) (#1212).
- Reserving: `ifrs17::Group::recognise` and
  `ifrs17::reinsurance::ReinsuranceHeld::recognise` refuse coverage units
  whose length differs from the cash flows' periods with
  `Error::LengthMismatch`, as `Group::add_contracts` already did (#1210).
- Aggregate: `Hawkes::event_set` asks `Sync` of its severity, as
  `simulate_events` does, since its years now run in parallel; every
  distribution of `prospicio-prob` is `Sync`, and an R function as the
  severity still runs the years in order (#1218).
- R: `book_occurrence_ledger()` refuses a retrospectively rated
  `pnl_book(retro = )` with "a retrospectively rated book buys no cover
  here", as `book_occurrence_peel()` and Rust do; it used to drop the
  retro and book the occurrence covers on a fixed premium (#1229).
- Aggregate (Rust): on a walk or a peel, a book with a `Panel` no longer
  has the single `reinsurance bad debt` group of #1215 after the covers;
  each cover's group carries its own `<cover> bad debt` leg instead, so a
  lookup of the `reinsurance bad debt` row, or of the group, on those
  faces finds nothing (the consolidated face keeps the row). A book with a
  panel whose premium, loss or expense is labelled `reinsurance bad debt`
  or `<layer> bad debt` is refused on every face (#1226).
- R `earned_exposure()` and `in_force_amount()` refuse a `changes` (or
  `audits`) argument that is not a data frame with exactly the columns
  `policy`, `date` and `amount`, or whose `policy` is a factor, text or NA:
  a factor's level codes booked a change to the wrong policy, and a
  misnamed column was ignored (#1230).
- Aggregate (JavaScript): a seed given as a number (`EventSet.fromYears`,
  `Panel.apply`, `byReinsurer` and the new term methods) must be a safe
  integer, 0 to `Number.MAX_SAFE_INTEGER`; 2^53, which was accepted, now
  throws, since 2^53 + 1 reads as the same number (#1222).
- Aggregate (JavaScript): a seed or a count of years (`nYears`) that is not
  a number, such as `"2"`, `true`, `false`, `null`, an object or a
  `BigInt`, throws a `TypeError` instead of being converted to a number
  (`"2"` was read as 2, `true` as 1 and `null` as 0); an omitted seed is
  still 0, and `nYears` must be at least 1 (#1228).

### Reserving

- `Triangle::grain` marks a coarsened cell observed only if every sub-origin
  that has reported by its valuation is observed at that valuation, so a
  missing diagonal, an unobserved coarsened period or one sub-origin's
  missing cell stays missing instead of repeating the last cumulative value
  or counting as nil (a Chain Ladder reserve of 240 had become 80); a
  sub-origin with no rows or no cell yet still adds nothing (#1210).
- `ifrs17::Group::add_contracts` adds the new contracts' own measurement to
  the allocated present value, so the accumulated OCI does not jump when
  they join, and from then on accretes it at the averaged locked-in curve's
  rates times a constant: under the OCI option the finance expense in profit
  or loss stays a smooth accretion, the gap between the two measurements
  runs off over the group's life, and the periods' OCI sums to nil (B130(b))
  (#1210).
- `Separation` and `ApcGlm` check that every consecutive age and origin is one
  origin period apart, not only the first two ages (#1210).
- The completed triangle of a fit, in Rust: `completed(triangle, column)` on
  `ChainLadderFit`, `MackFit`, `ExpectedLossFit` and `CapeCodFit` returns a
  `CompletedTriangle`, the observed cumulative cells and the projected ones
  below the diagonal, each row ending at the fit's ultimate (with a tail at
  one more age); on an `OdpBootstrapFit` or `MackBootstrapFit` from
  `fit_with_cells`, `completed(triangle, column, levels)` also gives each
  projected cell's standard deviation and percentiles (5%, 50% and 95% by
  default). chainladder-python's `full_triangle_` is matched on GenIns and
  the CAS workers' compensation triangle. `Error` gains the variant
  `Completed` (breaking for an exhaustive match) (#1245, #1254).
- The completed triangle in Python and R: `CompletedTriangle` from
  `fit.completed(triangle, column)` (and `levels=` on the bootstraps), and
  R's `completed(fit, triangle)` returning a `completed_triangle`; each
  needs a fit of one segment. In Rust, `OdpBootstrapFits::completed` and
  `MackBootstrapFits::completed` (#1253, #1254).
- The ODP and Mack bootstraps keep each projected cell's mean, standard
  deviation and percentiles by default, without the draws, so
  `completed(triangle, column)` works on a plain `fit`: `cell_levels` on
  `OdpBootstrap` and `MackBootstrap` (Rust, Python and R's
  `odp_bootstrap()` and `mack_bootstrap()`) sets the levels, 5%, 50% and
  95% by default, and an empty list turns the summaries off. The reserves
  are the same, bit for bit; a fit takes longer and holds the cells while
  it runs (on a 40 x 40 quarterly triangle at 10,000 simulations, about
  0.25 s and 60 MB more). The summaries are saved in the fit's JSON. The
  new public fields `cell_levels`, `cell_summary` and `cell_summaries` break
  a struct literal without `..Default::default()` (#1246).
- `BayesOdp` gives a completed triangle: `completed(triangle, column,
  levels)` on `BayesOdpFit` and `BayesOdpFits` (one segment), each
  projected cell's mean, standard deviation and percentiles over the
  posterior predictive simulations, kept at `cell_levels` (5%, 50% and 95%
  by default) without the draws. `fit_with_cells` and
  `fit_segments_with_cells` keep every future cell's draws in `cells`;
  Python's `fit(..., cells=True)` and R's `bayes_odp(cells = TRUE)`. The
  reserves are the same, bit for bit. New public fields `cell_levels`,
  `cells`, `cell_summary` and `cell_summaries` break a struct literal
  without `..Default::default()` (#1247).
- `BayesBf` gives a completed triangle as `BayesOdp` does: `cell_levels`,
  `fit_with_cells` and `completed` on `BayesBfFit`; Python's
  `BayesBf(cell_levels=...)` and `fit(..., cells=True)`, R's
  `bayes_bf(cells = TRUE, cell_levels = ...)`. New public fields
  `cell_levels`, `cells` and `cell_summary` (#1247).
- `BayesBfNormalised` gives a completed triangle as `BayesOdp` does:
  `cell_levels`, `fit_with_cells` (with an optional pattern prior) and
  `completed` on `BayesBfNormalisedFit`; Python's `fit(..., cells=True)`
  and R's `bayes_bf_normalised(cells = TRUE)`. New public fields
  `cell_levels`, `cells` and `cell_summary` (#1247).
- `HierarchicalBf` gives a completed triangle per program:
  `cell_levels`, `fit_with_cells`, `cell_summary` on each program, `cells`
  and `completed` on `HierarchicalBfFit`, a thin program's rows running to
  the panel's last age. Python's `HierarchicalBf(cell_levels=...)`,
  `fit(..., cells=True)` and `completed(triangle, column, program=...)`;
  R's `bayes_hierarchical_bf(cells = TRUE, cell_levels = ...)` and
  `completed(fit, triangle, column, program = ...)`. New public fields
  `cell_levels`, `cells` and `cell_summary` (#1247).
- Meyers' CRC, CSR and CAY give a completed triangle: the models draw
  only each origin's ultimate, so a simulation's reserve is spread over
  the origin's future ages along its posterior draw's pattern.
  `cell_levels`, `fit_with_cells`, `fit_segments_with_cells` and
  `completed` on `MeyersFit` and `MeyersFits`; Python's
  `Meyers(cell_levels=...)` and `fit(..., cells=True)`; R's
  `meyers(cells = TRUE, cell_levels = ...)` and `meyers_segments()`. New
  public fields `cell_levels`, `cells`, `cell_summary` and
  `cell_summaries` (#1247).
- The compartmental model gives a completed triangle of paid and of its
  second response (the outstanding, or the incurred as fitted) from its
  observed cells and the posterior predictive cells it always keeps, on
  the square's ages, at any percentile levels: `completed(response,
  levels)` on `CompartmentalFit` and `CompartmentalFits` (one segment by
  its keys); Python's `fit.completed("paid")` and
  `fits.completed("outstanding", lob="a")`; R's
  `completed(fit, response = "paid")`. An origin with no observed cell is
  projected from its first age. New public type `CompartmentalResponse`
  (#1247).
- The ODP GLM and the APC GLM give a completed triangle: the latest plus
  the fitted future increments, each projected cell with its analytic
  prediction error (the new `CompletedTriangle::prediction_error` and the
  long table's `rmsep` column), and with `completed_simulated` (Python's
  and R's `levels` or `n_sims`) each cell's standard deviation and
  percentiles from `predict_distribution`, the draws not kept. New public
  field `CompletedTriangle::prediction_error` (#1248).
- Mack's completed triangle gives each projected cell its Mack standard
  error in `prediction_error` (Rust, Python and R), the recursions of the
  origin's standard error stopped at the cell's age, each row's last cell
  the origin's `standard_error`; it matches R ChainLadder's `Mack.S.E`
  (#1249).
- Clark's LDF and Cape Cod methods give a completed triangle:
  `completed(triangle, column)` on `ClarkFit` (Python's
  `fit.completed(triangle, column)`, R's `completed(fit, triangle)`), each
  reserve emerging by the fitted growth curve, an age past the oldest for
  the ultimate unless `max_age` is the last age, and each projected cell's
  standard error in `prediction_error`, the last cell's the origin's
  (#1249).
- The Munich chain ladder gives a completed triangle of paid and of
  incurred: `completed_paid(triangle, column)` and
  `completed_incurred(triangle, column)` on `MunichFit` (Python's
  `fit.completed(triangle, response="incurred")`, R's
  `completed(fit, triangle, response = "incurred")`), both columns
  developed together by the Munich projection, each row ending at the
  Munich ultimate; it matches R ChainLadder's `MCLPaid` and `MCLIncurred`
  (#1249).
- The paid-incurred chain gives a completed paid triangle:
  `completed(triangle, paid)` on `PicFit` (Python's
  `PaidIncurredFit.completed(triangle, "paid")`, R's
  `completed(fit, triangle, "paid")`), each future paid cell its posterior
  mean given the latest paid and incurred, with its prediction error in
  `prediction_error`, each row ending at the fit's ultimate and `std_err`
  (#1249).
- The disposal rate method and case outstanding development give a
  completed triangle: `completed(triangle, column)` on `DisposalFit` and
  `CaseOutstandingFit` (paid), `DisposalFit::completed_counts` (closed
  counts) and `CaseOutstandingFit::completed_incurred` (incurred), each
  with the method's step to ultimate as one more age; Python's methods of
  the same names, and R's `completed(fit, response = "paid")` on a
  `disposal_fit` or `case_outstanding_fit`, which now keep their completed
  triangles (new properties `completed_paid`, `completed_counts`,
  `completed_incurred`). Frequency-severity projects ultimates only (#1249).
- The paid-incurred chain also completes its incurred triangle:
  `PicFit::completed_incurred(triangle, incurred)` (Python's
  `fit.completed(triangle, response="incurred")`, R's
  `completed(fit, triangle, response = "incurred")`), each future incurred
  cell its posterior mean given the latest paid and incurred, with its
  prediction error, each row ending at the fit's ultimate and `std_err`.
  Python's `completed` now takes `column` (default the response's name) in
  place of `paid` (#1249).
- Completed triangles over segments and of latest diagonals: in Rust,
  `completed_segments` on every fit over segments (the chain ladder, Mack,
  Clark, the expected-loss methods, Cape Cod, the ODP and Mack bootstraps,
  `BayesOdpFits`, `MeyersFits`, `CompartmentalFits`; Munich's
  `completed_paid_segments` and `completed_incurred_segments`) returns a
  `SegmentFits<CompletedTriangle>`, whose `to_long` is one long table with
  the key columns; `completed_diagonal(&diagonal)` on `ChainLadderFit`,
  `ExpectedLossFit` and `CapeCodFit` completes a fit of a latest diagonal
  on its pattern's grid, the latest value its only observed cell
  (`completed_diagonal_segments` over segments). Python's `completed` takes
  the segment's keys (`lob="a"`) and `completed_frame` gives every
  segment's table, with `completed_diagonal` and `completed_diagonal_frame`
  for latest diagonals; R's `completed()` takes the keys in `...`, the new
  `completed_frame()` gives the data frame, and a `latest_valuation` in
  `triangle` completes a fit of it (#1250).

### Excel

- Completed triangles on the sheet (#1251, #1272): `PRO.RES.CL.COMPLETED`,
  `PRO.RES.MACK.COMPLETED`, `PRO.RES.EL.COMPLETED`, `PRO.RES.BF.COMPLETED`,
  `PRO.RES.BENKTANDER.COMPLETED`, `PRO.RES.CAPECOD.COMPLETED`,
  `PRO.RES.ODP.COMPLETED`, `PRO.RES.MACK.BOOT.COMPLETED`,
  `PRO.RES.BAYES.ODP.COMPLETED` and `PRO.RES.BAYES.BF.COMPLETED`. Each
  takes its model function's arguments in the same order and returns the
  fit's grid of observed and projected cells, one statistic at a time:
  the value (the mean for the simulated models), the increments, each
  cell's status, Mack's standard error per cell, and for the bootstraps
  and the Bayesian fits each projected cell's SD and its percentiles at
  the `levels` asked for (5%, 50% and 95% if omitted), one grid per level.
- The Excel add-in's percentile headings tell apart levels that agree to
  four decimals: `PRO.RES.ODP`, `PRO.RES.MACK.BOOT`, the CDR exhibits, the
  Bayesian functions and the completed triangles head 0.5 and 0.5000001 as
  `P50` and `P50.00001`, where both were `P50` (#1272). Other headings are
  unchanged.

### Guides

- The completed triangle in the reserving guides (#1252):
  `reserving-methods` shows the chain ladder's completed triangle, each
  cell's status, and the Mack bootstrap's mean, standard deviation and 5%,
  50% and 95% of each projected cell; `reserving-friedland` completes XYZ
  Insurer's paid triangle by the development and Bornhuetter-Ferguson
  techniques; `reserving-meyers` checks CRC's completed triangle against the
  known lower triangle of group 353. Each has its R twin.
- `reserving-methods.qmd`, the R twin of `reserving-methods.md`, with the
  same sections, data and numbers (#1252).

### Aggregate and reinsurance

- `ProjectionPaths::breach` fails on a required capital that is not
  finite (a NaN or infinite `Fixed` amount, `ByYear` value, `PremiumRatio`
  or `ReserveRatio`), which used to report a breach probability of 0 for
  NaN; `Projection::new` and `Projection::run` check their dimension
  products for overflow instead of wrapping (#1208).
- `Projection::run` and `run_without_economy` fail when a simulated value
  is not finite, as when the cycle's rate adequacy `exp(x_t)` overflows
  (a NaN premium on a zero base premium used to count every path as
  solvent), and `ProjectionPaths::breach` fails when a `PremiumRatio` or
  `ReserveRatio` times a year's premium or reserves overflows, or the
  mean shortfall does, instead of reporting an infinite shortfall (#1208).
- Hull-White bond prices, its shift and the simulated paths stay accurate
  as the mean reversion goes to 0: the integrated factor's variance tends
  to Ho-Lee's `sigma^2 t^3 / 3` instead of cancelling (a five-year bond in
  five years at `a = 1e-8` was priced at its forward ratio, the convexity
  lost), and the step covariances of correlated factors and their
  integrals no longer cancel at small speeds or short steps; seeded
  Vasicek, Hull-White, CIR and inflation paths change in their last digits
  (#1209).
- The integrated factor's variance (Hull-White bonds and paths) and
  inflation's `log_index_variance` no longer overflow at long horizons
  (`a = 1`, `t = 1e160` gave NaN, though the variance is about `1e160`),
  and inflation's log index variance tends to `sigma^2 t^3 / 3` as `kappa`
  goes to 0 instead of cancelling (#1209).
- ESG (Rust, Python, R): `Svensson::forward` gives `beta0` at an infinite
  maturity, or where `m / tau` overflows, instead of NaN, and
  `Svensson::discount` its limit there (0, infinity, or
  `exp(-(beta1 + beta2) tau1 - beta3 tau2)` when `beta0` is 0) instead of
  NaN; finite discount factors move in their last digits (#1209).
- `prospicio_math::linalg::semidefinite_cholesky`, the Cholesky factor of
  a positive semidefinite matrix that gives a zero column for a pivot that
  rounding takes to zero (moved from the ESG); its input must be
  semidefinite, a negative pivot being taken for rounding noise (#1209).
- Python: `Svensson.fit` releases the GIL while it fits (#1209).
- `simulate_events`, `simulate_events_weighted`, `EventLossTable::simulate`,
  `Hawkes::annual_counts` and `Hawkes::event_set` simulate their years in
  parallel blocks, each block into one buffer instead of a vector per year,
  and `prospicio-pricing`'s `frontier_events`, `frontier_annual` and
  `frontier_grid` evaluate their structures in parallel; every result is
  the same bits as before and on any number of threads (#970, #1218).
- A reinsurer panel saves to JSON: `Panel::to_json` and `Panel::from_json`
  (`"format": "risk_rs.panel"`, version 1), and in the tower's document
  with `Tower::to_json_with_panel` and `Tower::from_json_with_panel`, which
  write and read a `"panel"` key beside the stages at tower format version
  11. `Tower::to_json` writes what it wrote before, and `Tower::from_json`
  reads a version 11 document and leaves the panel out. Builds older than
  this one refuse a version 11 document. A loaded panel equals the saved
  one bit for bit and draws the same defaults (#1217).
- JavaScript: `Tower.fromJson` keeps the panel a tower's document carries
  (`tower.panel`, `withPanel`, `withoutPanel`, written back by `toJson`),
  and a new `Panel` class has `fromJson`, `toJson`, `reinsurers`, `apply`
  and `byReinsurer`, with the core's draws for the same seed (#1217).
- `Book::panel` places a book's annual covers with a reinsurer `Panel`, and
  `Book::ledger` with a tower then books a `reinsurance bad debt` row: the
  panel's expected credit loss at each atom of the gross source,
  `(1 - R) (E - C)^+` times each reinsurer's probability of default given
  the atom's gross-loss rank (the one-factor model averaged exactly over
  the rank interval), so the row's mean is the expected credit loss that
  `Panel::apply` simulates. On a walk or a peel it is a buy group of its
  own after the covers; on the consolidated face an obligation of the net
  position. A ledger without a panel is unchanged. (#1215)
- Python and R: a reinsurer panel saves to JSON and books its bad debt on
  the P&L ledger. Python `Panel.to_json` and `Panel.from_json` (panels
  also pickle), `Tower.to_json_with_panel` and `Tower.from_json_with_panel`
  (a `(Tower, Panel or None)` pair), and `Book(..., panel=)`; R
  `panel_to_json()`, `panel_from_json()`, `tower_to_json_with_panel()`,
  `tower_from_json_with_panel()` (`list(tower, panel)`, the panel `NULL`
  when the document has none) and `pnl_book(panel = )`; in both, a
  `"panel": null` reads as no panel. A book with a panel books its bad
  debt as Rust does (#1226): one `reinsurance bad debt` row on the
  consolidated face, and a `<cover> bad debt` leg in each placed cover's
  group on a walk or a peel, the legs summing to the consolidated row.
  `occurrence_ledger` (R `book_occurrence_ledger()`) takes a panel whose
  lines are the same on every occurrence layer, and the stitched
  `occurrence_peel` (R `book_occurrence_peel()`) one whose bad debt is a
  fixed multiple of each layer's recovery; a panel with a driver or
  without a tower is refused (#1220, #1229).
- A book placed with a `Panel` now splits its reinsurance bad debt by
  cover on a walk or a peel: each cover the panel places gets a
  `<cover> bad debt` leg in its own group, its share of each reinsurer's
  expected credit loss in proportion to its exposure on the cover, the
  collateral netted across the whole tower, so a layer's share is the
  same on both peels and the legs sum to the consolidated face's
  `reinsurance bad debt` row. `Book::occurrence_ledger` takes a panel
  whose lines are exactly the same across the occurrence tier, and
  refuses a negative or non-finite annual cession. `Book::occurrence_peel`
  takes one whose bad debt is a fixed multiple of each layer's recovery
  (no collateral, no correlation on a reinsurer that can lose anything)
  where each row stays exact: bad debt on an occurrence layer needs every
  occurrence layer to cede a fixed share of each claim, and bad debt on
  an aggregate layer books its rows at the occurrence net's own atoms, so
  each row's mean foots on a grid that loses tail mass. (#1226)
- `Panel::apply_payout` and `Panel::by_reinsurer_payout` apply reinsurer
  default part way through a long payout: a `Payout` gives each layer's
  ceded loss a settlement pattern (`Payout::new` for every layer,
  `Payout::layer` for one layer's own), and a reinsurer that first
  defaults in period `k` loses `(1 - R) (E_k - C)^+` on what it has not
  yet paid. Period 1 draws as `Panel::apply` does, with the wrong-way
  factor from the year's rank; each later period draws a fresh factor, so
  a reinsurer is in default by period `K` with probability
  `1 - (1 - p)^K`. A one-period payout gives `apply`'s result bit for
  bit. Python and R bindings to follow (#1227).
- JavaScript: `Panel` gains `withDriver`, `applyTerm` and
  `byReinsurerTerm`, and `Tower` gains `applyTerm(events, nYears)`, which
  splits one event set into a term's years; they draw what the core draws
  for the same seed (#1222).
- `Tower::from_json_with_panel` and JavaScript's `Tower.fromJson` document
  that a `"panel"` that is `null` reads as no panel, as a missing key does,
  and that any other value that is not an object is refused; the error now
  says "the panel must be a JSON object, or null for none" (#1222).
- Python and R bindings for reinsurer default over a long payout (#1231).
  Python: `prospicio.reinsurance.Payout(shares)` with
  `Payout.with_layer(layer, shares)` for one layer's own pattern, the
  getters `shares`, `layers` and `periods`, and pickling; and
  `Panel.apply_payout(result, payout, seed=0)` and
  `Panel.by_reinsurer_payout(result, payout, seed=0)`. R:
  `reinsurer_payout(shares)`, `payout_layer(payout, layer, shares)` (one
  layer, or several with a list of patterns),
  `apply_panel_payout(panel, result, payout, seed = 0)` and
  `panel_by_reinsurer_payout(panel, result, payout, seed = 0)`. R refuses
  a factor, character or logical pattern and `NA` or `NaN` shares, and
  takes an integer pattern such as `1L` as a double.
- `Panel::setoff` with a `Setoff` sets what the cedant owes a defaulted
  reinsurer off against what the reinsurer owes it, in every method that
  applies the panel (`apply`, `apply_term`, `apply_payout` and their
  `by_reinsurer` forms). On each layer the cedant owes
  `(U + RP + (W - D)^+ - K)^+`: premium given as unpaid
  (`Setoff::unpaid_premium`), the year's reinstatement and swing-rated
  premiums less a swing premium already paid (`swing_paid`), less the
  ceding commission, brokerage, profit commission and no-claims bonus,
  each read from the tower's result only when counted.
  `Setoff::per_layer()` sets each layer's debt off against that layer's
  recovery, and `Setoff::counterparty()` all of a reinsurer's debts
  against all its recoveries, before the collateral. A set-off never
  raises a credit loss, and no layer loses more than it ceded. What is
  owed is summed with compensation, so a premium and a commission that
  cancel do not round a small unpaid premium away. Over a
  term each year sets off its own debts; over a long payout only a
  default in period 1 does.
- A panel with a set-off is written at panel format version 2, and a
  tower's document carrying one at version 12, so that an older reader
  refuses it; documents without a set-off are unchanged (1 and 11).
- A layer's lines that sum to 1 only to 1e-9 are divided by their sum
  before use (lines that sum to exactly 1 are unchanged), and a layer's
  credit loss is cut to its ceded loss together with the reinsurers'
  credit losses on it, so the credit loss by layer, by reinsurer and the
  net after default agree.
- A panel in JSON with a `"factor"` other than `null` is refused rather
  than read as Gaussian.
- The P&L ledger (`Book::panel`) refuses a panel with a set-off, since
  its bad debt reads no premiums.
- Python, R and JavaScript bindings for `Setoff` to follow (#1243).
- `StructuralPanel` and `StructuralReinsurer`, a structural model of
  reinsurer default: a reinsurer with market share `m` and capital `K`
  fails in a simulated year when `m L > K` on the industry's loss `L`,
  given by year (or by path-year over a term), with a fixed recovery or a
  pro-rata estate's `R K / (m L)`. `apply`, `by_reinsurer`, `apply_term`
  and `by_reinsurer_term` give the same components as `Panel`'s, take no
  seed, and stay in default for the rest of a term with the breach year's
  recovery. Python, R and JavaScript bindings tracked in #1242 (#1238).
- `Panel::factor` with a `DefaultFactor` gives reinsurer default tail
  dependence with the worst years: `DefaultFactor::student_t(df)`, a
  Student t copula between the year's rank and each reinsurer with a
  correlation (`rho = 0` stays independent default), or
  `DefaultFactor::clayton(theta)`, a Clayton copula across the whole panel
  (the correlations are not used). Each keeps every reinsurer's
  probability of default, in every method that applies the panel (`apply`,
  `apply_term`, `apply_payout` and their `by_reinsurer` forms, with or
  without a `Setoff`). `DefaultFactor::Gaussian`, the default, draws as
  before, bit for bit; `Panel::factor_model` reads the factor back.
- A panel with a t or Clayton factor is written with a `"factor"` key at
  panel format version 3, and a tower's document carrying one at version
  13, with or without a set-off; documents with the Gaussian factor are
  unchanged.
- `DefaultFactor::student_t` takes at least 0.25 degrees of freedom:
  below that the t quantiles leave `f64`'s range and reinsurers stop
  keeping their probabilities of default.
- The P&L ledger (`Book::panel`) refuses a panel with a t or Clayton
  factor, since its bad debt averages the Gaussian factor.
- Python, R and JavaScript bindings for `DefaultFactor` are tracked in
  #1243.
- Python, R and JavaScript bindings for the structural reinsurer panel
  (#1242, #1258). Python: `prospicio.reinsurance.StructuralReinsurer(name,
  market_share, capital, recovery, collateral=0.0, pro_rata_estate=False)`
  and `StructuralPanel(reinsurers)` with `with_line`, `reinsurers`,
  `apply(result, industry_loss)`, `by_reinsurer`,
  `apply_term(result, n_years, industry_loss)` and `by_reinsurer_term`.
  Their numbers are ints, floats or NumPy integer and float scalars, and an
  industry loss an ordered sequence of them (a list, tuple, range, deque,
  `UserList` or `array.array`) or an unmasked 1-D NumPy array; a `bool`, a
  complex number, a `timedelta64`, a 0-d array, text, bytes, a dict, a set,
  an iterator and a masked array raise `TypeError` rather than being read
  as numbers.
  R: `structural_reinsurer()`, `structural_panel()`,
  `structural_panel_line()`, `apply_structural_panel()`,
  `structural_panel_by_reinsurer()`, `apply_structural_panel_term()` and
  `structural_panel_by_reinsurer_term()`, which refuse a factor, text, a
  logical value, a matrix or array, `NA`, `NaN` and a vector where one value
  is due rather than coerce them. JavaScript: `new StructuralPanel(reinsurers)`
  from plain objects, with `withLine`, `reinsurers`, `apply`, `byReinsurer`,
  `applyTerm` and `byReinsurerTerm`, and `EventSet.withLabels(labels)` to
  label simulated losses (for example by peril) from JavaScript.
- Python, R and JavaScript bindings for the set-off and the default factor
  of a reinsurer panel (#1243, #1265). Python: `prospicio.reinsurance.Setoff`
  (`per_layer()`, `counterparty()`, `with_reinstatement_premium()`,
  `with_swing_premium()`, `with_ceding_commissions()`, `with_brokerage()`,
  `with_profit_commissions()`, `with_no_claims_bonuses()`,
  `with_unpaid_premium(layer, amount)`, `with_swing_paid(layer, amount)`,
  getters `scope`, `counts`, `unpaid_premiums` and `swing_paid`) and
  `DefaultFactor` (`gaussian()`, `student_t(df)`, `clayton(theta)`, getters
  `kind`, `df` and `theta`), with `Panel.with_setoff`, `Panel.setoff`,
  `Panel.with_factor` and `Panel.factor_model`; amounts, `df` and `theta`
  refuse a `bool`, text and bytes. R: `panel_setoff()`,
  `panel_with_setoff()`, `panel_factor()` and `panel_with_factor()`, and a
  panel's `setoff` and `factor` properties, refusing rather than coercing
  what is not a number, a flag or a name. JavaScript: `Setoff`,
  `DefaultFactor` and `Payout`, with `Panel.withSetoff`, `setoff`,
  `withFactor`, `factor`, `applyPayout` and `byReinsurerPayout`. The core
  gains read-only accessors `Setoff::is_counterparty`, `counted_kinds`,
  `unpaid_premiums`, `paid_swing_premiums` and `Panel::setoff_model`.
- `StructuralPanel`'s Python loss methods refuse an industry loss that is
  a mapping, a set or an iterator even when it also claims to be a
  `Sequence` or is a NumPy array (a `dict` subclass was read by its keys,
  a self-iterating `UserList` or `ndarray` subclass used up), a follow-up
  to #1258.

### Pricing

- Short-rate cancellations and audit premium adjustments in
  `prospicio_pricing::earned`: `Policy::cancelled_short_rate` keeps a
  penalty share of the pro-rata unearned premium (`ShortRate::Penalty`)
  or reads a caller's short-rate table (`ShortRate::Table`,
  `ShortRateTable`), earned on the last day in force, and
  `Policy::audited` books an audit adjustment written and earned on its
  date; `earned_exposure`, `earned_between` and `unearned_at` carry both,
  and unearned premium still rolls forward as opening plus written less
  earned (#1216).
- `retro::DeductiblePlan` prices a large deductible policy with a
  per-occurrence deductible and an aggregate limit from a Table L: the
  insurer's per-occurrence and aggregate excess, the insured's expected
  reimbursement, the premium with a loss conversion factor, tax multiplier
  and uncollectible loading, and the insured's expected cost.
  `retro::DividendPlan` gives a participating policy's expected dividend
  (flat, sliding and capped) from the savings, and balances its threshold
  to a target net premium. Not yet bound in Python or R (#1214).
- Python and R bindings for the large deductible and dividend plans and for
  short-rate cancellations and audit adjustments (#1219). Python:
  `DeductiblePlan` with `quote` giving a `DeductibleQuote`, `DividendPlan`
  with `evaluate` and `balance` giving a `DividendResult`, `ShortRate` and
  `ShortRateTable`, and the `short_rate` and `audits` arguments of
  `earned_exposure`. R: `deductible_quote()`, `dividend_evaluate()`,
  `dividend_balance()`, `dividend_paid()`, `short_rate_table()`,
  `short_rate_earned_share()`, `short_rate_retained()`, and the same two
  arguments of `earned_exposure()`.
- `DividendPlan::balance` accepts a target net premium within a few ulps of
  either bound (`100 * (1 - 0.07)` against `100 - 0.07 * 100`), and
  `DividendPlan::dividend` gives NaN for a NaN loss or threshold instead of
  the flat dividend (#1230).
- Python's `DividendPlan.dividend` and R's `dividend_paid()` refuse a loss
  or a threshold that is NA, NaN or infinite, which read as no sliding
  dividend and paid the flat one; a short-rate table whose knots are stored
  as integers is read as the same table in R, not dropped (#1230).

### Models

- The GAM's effective degrees of freedom are a direct trace from forward
  substitutions on the inverse Cholesky factor instead of the full inverse
  of the penalized information: 2.5 to 2.8 times faster per smoothing
  trial, the same to 1e-12 at moderate fixed smoothing parameters, and
  more accurate at large ones, where the former `p - tr(A^-1 S)` was off
  by up to 4e-6 relative (#1212).

### Distributions and probability

- `Severity::layer_third_moment` keeps its accuracy on a finite layer far
  wider than the severity's scale (a gamma with scale 2 under a limit of
  1e8 gave 0 instead of 48), and the macro-built layer second moment no
  longer cancels on narrow layers far from zero. `Truncated` layer means,
  second moments and variances are computed from the loss clamped to the
  window, centred at its median where the inner moments would cancel, so a
  layer variance is never negative. `Mixture::variance` and
  `Mixture::layer_variance` use the law of total variance and are infinite
  when a component's mean is. A NaN limit, attachment or retention now
  gives NaN from every layer method, instead of being clamped to 0. A
  layer narrower than a thousandth of its attachment keeps its moments
  in every family, Grid and SizeOfLoss by exact sums (the layer 1 xs 2^54 of an exponential with mean 2^54
  gave 0 instead of e^-1), and the default unlimited third moment of a
  power-law tail is infinite for a tail index at most 3 and carried past
  the underflow of the survival function above it, instead of stopping
  at a finite subtotal (#1211).

### Fixes

- Models: a row of weight 0 adds nothing to `metrics::deviance` and
  `mean_deviance`, even where its deviance is infinite; such a row used to
  turn the total into NaN (0 times infinity). An undefined deviance still
  fails at weight 0. The CANN and tabular networks' early-stopping scores
  leave rows of weight 0 out, as their fits do (#1212).
- The Python site's user guide sidebar sections collapse again when their
  chevron is clicked; they used to spring back open (#1224).

## 0.4.0 (2026-11-29)

### Breaking changes

- Reserving (Rust): `prospicio_reserving::Error` has a new variant,
  `Error::Ifrs17`, for the IFRS 17 measurement's errors, so an exhaustive
  `match` on it outside the crate needs an arm for it or a wildcard
  (#982, #1149).

### Reserving

- `ifrs17::Group` allocates insurance finance income or expense to profit or
  loss under the OCI option for cash flows that vary with financial risk
  (B132(a)): `GroupOptions::allocation` takes a `FinanceAllocation`,
  `LockedIn` (B131, the default), `EffectiveYield` (B132(a)(i)) or
  `ProjectedCrediting` (B132(a)(ii), with `GroupOptions::crediting_rates`
  and `PeriodInputs::with_crediting_rates`); `Balances::present_value_allocated`
  is the present value at the allocation's rates and `Group::allocation_rates`
  the rates. IFRS 17 Examples 15A and 15B are matched to the unit (their OCI, a
  difference of rounded figures, within one and a half). Python's
  `Ifrs17Group` and R's `ifrs17_group()` take `allocation` and
  `crediting_rates` (#982, #1204).
- IFRS 17 measurement in R: `ifrs17_group()`, `paa_group()` and
  `reinsurance_held()`, rolled forward a period at a time with
  `roll_forward()` (each period's reconciliations as data frames) and saved
  with `ifrs17_to_json()` and `ifrs17_from_json()` in the JSON Python's
  `Ifrs17Group`, `PaaGroup` and `ReinsuranceHeld` read and write (#982, #1193).
- Expected-loss, Bornhuetter-Ferguson, Benktander and Cape Cod fits save to JSON and read back exactly: `ExpectedLossFit::to_json`/`from_json` and `CapeCodFit::to_json`/`from_json` in Rust, and `to_json`, `from_json` and `pickle` on Python's `ExpectedLossFit` and `CapeCodFit` (#978, #1142).
- ODP and Mack bootstrap fits save to JSON and read back exactly, their simulated reserves, patterns and cells included: `to_json`/`from_json` on `OdpBootstrapFit(s)` and `MackBootstrapFit(s)` in Rust, and `to_json`, `from_json` and `pickle` on Python's `OdpBootstrapFit` and `MackBootstrapFit` (#978, #1143).
- A chain-ladder fit saves to JSON and reads back exactly: `ChainLadderFit::to_json` and `from_json` in Rust (one segment or every segment), and `ChainLadderFit.to_json`, `ChainLadderFit.from_json` and `pickle` in Python (#978, #1140).
- A Mack fit saves to JSON and reads back exactly, its assumption tests included: `MackFit::to_json` and `from_json` in Rust (one segment or every segment), and `MackFit.to_json`, `MackFit.from_json` and `pickle` in Python (#978, #1141).
- `AnnualReading::NAMES`, `from_name` and `name`: the annual reading names
  (`"weibull"`, `"loglogistic"`, `"ln-linear"`) defined once in Rust, used
  by the four parsers in Python and R that had copies. Names and messages
  are unchanged (#990, #1136).
- `SegmentDependence::NAMES`, `from_name` and `name`: the segment
  dependence names defined once in Rust and shared by the Python and R
  parsers; `"rank_correlation"` comes back with an empty matrix for the
  front end to fill. Names and messages are unchanged (#1035, #1133).
- Python: `Ifrs17Group`, `PaaGroup` and `ReinsuranceHeld` in
  `prospicio.reserving` measure an IFRS 17 group under the general model,
  under the premium allocation approach, or a reinsurance contract held,
  from dicts of cash-flow columns, rolled forward period by period with
  each period's reconciliations as dicts of columns. Their state saves as
  versioned JSON (`to_json`, `from_json`) or by pickling, and a reloaded
  group rolls forward to the same numbers (#982, #1160).
- `ifrs17::Group`: IFRS 17's general measurement model for a group of
  contracts. Recognise it from expected cash flows by future period, an RA
  and a locked-in discount curve, then roll it forward a period at a time:
  each `GroupPeriod` gives the CSM (accreted, adjusted for future service,
  released by coverage units), the loss component and its reversal, the
  reconciliations by measurement component and by remaining coverage, and
  insurance revenue, service expenses and finance expenses. Matches the
  IASB's Illustrative Examples 1, 2, 3A, 7 and 8 to the unit (Example 8's
  later years within one and a half, as it chains on rounded figures) (#982, #1149).
- `ifrs17::Group` measures the present value at a current discount curve
  given each period (`PeriodInputs::with_current_curve`), with the changes
  that adjust the CSM at the locked-in curve and the difference in
  insurance finance income or expense; a change in financial assumptions is
  a revision of the opening view (`with_financial_revision`), a finance
  effect. `GroupOptions::oci` disaggregates the finance expense between
  profit or loss (at the locked-in curve) and OCI, and
  `GroupOptions::accretion_curve` accretes the CSM at the rates for nominal
  cash flows. IFRS 17 Example 6 is matched to the unit (#982, #1153).
- `ifrs17::paa`: the premium allocation approach. `PaaGroup` takes the
  expected premiums and acquisition cash flows of a coverage and a revenue
  pattern; each period gives insurance revenue and amortisation on the
  pattern (or acquisition expensed when paid), the LIC with its unwind and
  the change for past service (from `Lic` or a reserving fit's
  `DiscountedReserves` and RA), the onerous test's loss component and the
  reconciliation of paragraph 100 (#982, #1156).
- `ifrs17::reinsurance`: reinsurance contracts held. `ReinsuranceHeld` is
  recognised from the expected ceded premiums and recoveries, the RA for
  the risk transferred and a locked-in curve, with the CSM a net cost or a
  net gain (a retroactive net cost expensed at once); each period gives the
  reconciliation by component, the allocation of premiums paid and the
  amounts recovered, the loss-recovery component on onerous underlying
  groups, and the change in the reinsurer's risk of non-performance in
  profit or loss (#982, #1157).
- `MackProcess::NAMES`, `from_name` and `name`: the Mack bootstrap's
  process names defined once in Rust, which the Python, R and Excel front
  ends now share. Accepted names and defaults are unchanged; Excel's error
  message now lists the names in the same order as Python's and R's (#990, #1130).
- Requesting the current triangle grains preserves the observation mask and fitted reserves (#1161, #1176).
- Incurred-basis discounting checks the development ages before sharing a paid pattern across segments (#1162, #1178).
- `ifrs17::Group::add_contracts` adds contracts sold within the cohort's
  year to a group at a period end: they are measured at their own curve,
  and the group's locked-in curve becomes a weighted average of the two
  (B72(b), B73), read back with `Group::locked_in_curve`. In Python
  `Ifrs17Group.add_contracts` and `Ifrs17Group.locked_in_curve`, in R
  `ifrs17_add_contracts()` and the `locked_in_curve` property (#982, #1206).

### Examples

- R twins of the IFRS 17 and ESG guides: `ifrs17-measurement.qmd` and
  `esg-multi-year-projection.qmd`, with the same sections and numbers as
  the Python guides (#982, #983, #1199).
- Two new guides: `ifrs17-measurement.md`, an IFRS 17 group rolled forward
  period by period (the CSM, an onerous group, the OCI option, the PAA and
  reinsurance held, on the IASB's Examples 1 and 2), and
  `esg-multi-year-projection.md`, a five-year DFA on simulated economic
  scenarios with ruin and capital breach (#982, #983, #1191).

### Aggregate and reinsurance

- The economic scenario generator and the multi-year projection in R:
  `vasicek()`, `cir()`, `hull_white()`, `svensson()`, `esg_inflation()`,
  `superimposed_inflation()` and `esg()` with `esg_simulate()`, whose paths
  come back as matrices by path and step, and `underwriting_cycle()`,
  `dfa_projection()` and `run_projection()` with `projection_values()`,
  `ruin_probability()` and `capital_breach()`, as Python's
  `prospicio.esg` (#983, #1192).
- `CorrelationKind::NAMES` and `ApproximationKind::NAMES`, with
  `from_name` and `name`: the correlation kind (`"pearson"`,
  `"spearman"`) and compound-moment approximation names defined once in
  Rust and shared by the Python and R parsers. The accepted names are
  unchanged; errors end `got "..."`, and R's unknown approximation now
  lists the names (#1035, #1135).
- `CoverBasis::NAMES`, `from_name` and `name`: the cover basis names
  (`"losses_occurring"` or `"lod"`, `"risks_attaching"` or `"rad"`) defined
  once in Rust and shared by the Python and R parsers. The accepted names
  are unchanged; an unknown basis's error now lists the aliases too, as
  `cover basis must be ...` in Python and `basis must be ...` in R (#1035, #1134).
- Python: a new `prospicio.esg` namespace for the economic scenario
  generator (`Esg`, `Scenarios`, `Vasicek`, `Cir`, `HullWhite`, `Svensson`,
  `Inflation`, `Superimposed`) and the multi-year projection (`Projection`,
  `ProjectionPaths`, `Cycle`), with paths as NumPy matrices, ruin and
  capital breach (#983, #1159).
- A new crate, `prospicio-esg` (`prospicio::esg`): an economic scenario
  generator with the Vasicek, CIR and Hull-White short-rate models, their
  bond prices in closed form, the Nelson-Siegel-Svensson curve and its fit,
  and `Esg::simulate`, which gives the short rate, the stochastic discount
  factor and the curve on each path at monthly, quarterly or annual steps.
  The transitions are exact, and Hull-White reproduces today's curve.
  (#983, #1150).
- `prospicio_aggregate::dfa`: a multi-year projection of one company
  along the ESG's scenarios. `Projection` takes the opening assets and
  reserves, each year's premium and expenses, simulated losses by path and
  year scaled by the path's claims index, a payout pattern, and cash and
  bond buckets that earn the path's rates; `ProjectionPaths` gives premium,
  losses, reserve development, investment income, the result, assets,
  reserves and surplus by path and year, the probability of ruin within a
  horizon and of falling below a required capital, with standard errors.
  (#983, #1154).
- `prospicio-esg` simulates economic inflation (an Ornstein-Uhlenbeck rate,
  `Inflation`) and superimposed claims inflation above it (an AR(1) annual
  excess, `Superimposed`), their shocks correlated with the short rate's
  through `Esg::with_correlation`. `Scenarios` gives the inflation rate, the
  price and claims index levels and each year's excess, and
  `index_levels` gives the levels by year, quarter or month for
  `prospicio_reserving::IndexPaths`, so reserve cells re-inflate along the
  scenarios through `Indexation::reinflate_draws` (#983, #1152).
- `dfa::LossDependence` and `Projection::with_loss_dependence`: the year's
  new losses depend on the year's growth of the claims (or price) index
  through a Gaussian, Student's t or Archimedean copula on their ranks,
  each year's losses keeping their distribution (#983, #1158).
- The multi-year projection (`prospicio_aggregate::dfa`) takes an AR(2)
  underwriting cycle on the premium's rate adequacy (`Cycle`, with its
  period and moments), tax at a flat rate with losses carried forward or
  not (`Tax`), and dividends above or capital injections up to a ratio of
  premium or reserves (`CapitalRule`); ruin and breach are read on the
  surplus before dividends and injections (#983, #1155).
- Vasicek bond prices remain accurate near zero mean reversion (#1173, #1188).
- CIR zero-coupon bond prices stay finite at long maturities (#1174, #1189).
- Scenario simulation rejects output shapes whose element counts or byte layouts cannot be represented (#1175, #1190).
- The Svensson curve is checked against the Federal Reserve's published
  US Treasury curve (Gurkaynak, Sack and Wright): 38 days from 1990 to
  2026, whose parameters give the published zero yields and whose yields
  `Svensson::fit` recovers to a basis point (#983, #1205).

### Distributions and probability

- `QuantileMethod::NAMES` and `TvarMethod::NAMES`, with `from_name` and
  `name`: the quantile and TVaR method names defined once in Rust and
  shared by the Python, R and Excel parsers. The accepted names are
  unchanged; an unknown name's error now ends `got "..."` as the other
  option errors do (#1035, #1131).
- `PairFamily::NAMES` and `Archimedean::NAMES`, with `from_name` and
  `name`: the copula family names defined once in Rust and shared by the
  Python, R and Excel parsers. The accepted names are unchanged; an
  unknown family's error now reads `family must be ..., got "..."` (and
  `pair family must be ...`) in Python and R alike (#1035, #1132).
- Wide reinsurance layers integrate the third moment up to the severity's upper endpoint (#1163, #1180).
- Truncated severity variance retains precision on narrow bands far from zero (#1164, #1182).
- Policy limit profiles ignore zero-weight bands when computing moments and quantiles (#1168, #1183).
- The probability-one quantile of a bounded severity mixture returns the largest component endpoint (#1170, #1185).

### Models

- R `cross_validate()` and `grid_search()` take `map`, an `lapply`-shaped
  function that runs the fits, for example on a PSOCK cluster, and
  `seed`, which gives each fit its own seed so that the scores do not
  depend on the backend. `grid_search()` makes one task per candidate and
  split. The defaults keep the serial behaviour and scores (#761, #1139).
- `Statistic::NAMES` and `from_name` (`prospicio-bayes`) and
  `Smoothing::NAMES`, `from_name` and `name` (`prospicio-glm`): the
  posterior predictive check's statistics and the GAM's smoothing criteria
  named once in Rust and shared by the Python and R parsers. Python's
  `statistics` now also takes a quantile written `"q0.9"`, as R's does
  (#990, #1136).
- Deviance scoring reports an error for a non-finite or out-of-domain prediction (#1165, #1177).
- Gini, normalized Gini and ROC reject missing ranking scores (#1166, #1179).
- Discrete log scores remain finite when a positive count probability underflows (#1169, #1181).

### Pricing

- The experience modification of the general liability experience ratio plan: `prospicio_pricing::emod::ExperienceRatioPlan::modification` from each policy year's subject loss cost, unreported share and detrend factor and its occurrences of loss and ALAE, with the maximum single limit, the expected experience ratio and the credibility, returning every sum of the worksheet; `experience_ratio_modification` in Python and R (#981, #1146).
- The experience modification of the workers compensation split plan: `prospicio_pricing::emod::SplitPlan::modification` from class payrolls (expected loss rates and D-ratios) and claims, with the split point, per-claim and per-accident limits and the medical-only share, returning every sum of the worksheet; `split_plan_modification` in Python and R. Checked against NCCI's "ABCs of Experience Rating" (#981, #1145).
- Swiss Re calibration finds attainable shares of interior layers (#1167, #1184).
- MBBEFD reports unit total-loss probability at b = 0 (#1171, #1186).
- IRR retains its roots when cash flows are scaled down (#1172, #1187).

## 0.3.0 (2026-11-26)

### Breaking changes

- Seeded results move in the last bits, since the row sums are now added
  in blocks (eight running sums even on a small triangle): GLM, GAM and
  every other `prospicio-glm` fit that runs IRLS (among them the Laplace `Glmm`, the
  Tweedie profile, the double and zero-inflated GLMs: coefficients,
  standard errors, smoothing parameters), the Bayesian GLM's and
  `BayesGlmm`'s NUTS draws (`BayesGlmm` starts from the Laplace fit), and
  the Reserving lane's ODP GLM (`odp_glm`) and diagonal backtest fits,
  which call `Glm::fit`. Results no longer
  depend on the order of a row-by-row loop, and stay the same on any
  number of threads (#969, #1059).
- GAMs with REML smoothing and a canonical link, or the gamma family, give
  smoothing parameters that move in the last bits, since the information
  and the saturated log-likelihood are summed in another order (#969, #1060).
- `HierarchicalBf`'s seeded draws, reserves and one-year views change in
  their last digits: the hand-written gradient agrees with the dual one to
  rounding, not bit for bit, so the sampler's trajectories differ (#972, #1056).
- `credit_loss`, `recovered` and `net_after_default` are reserved names in
  `prospicio_aggregate`, like `brokerage` and `margin`: a deduction with one
  of these labels, in Rust or in a tower's JSON, is now refused (#980, #1068).
- Pricing: `Trace` is `#[non_exhaustive]`, so Rust code outside the crate can no longer build one with a struct literal, and a later field is not a break. `Trace` has a new public field, `first_month` (0 from inception, the valuation month from a valuation), and `ActualState::from_trace` refuses every trace from a valuation by it, including one whose trust and operating balances were both exactly 0 (#960, #1018, #1043, #1048).
- Reserving (Rust): `OdpBootstrapFit`, `OdpBootstrapFits`, `MackBootstrapFit` and
  `MackBootstrapFits` have a new public field, `cells`, so a struct literal
  of one of them outside the crate no longer compiles; set `cells: None`
  (#979, #1123).
- Reserving (Rust): `prospicio_reserving::Error` has a new variant,
  `Error::Inflation`, so an exhaustive `match` on it outside the crate needs
  an arm for it or a wildcard (#979, #1061).

### Reserving

- The age-period-cohort reserving GLM in Python and R (#979, PR 7, #1086):
  `ApcGlm` (effects `"APC"`, `"AP"`, `"AC"` or `"PC"`; extrapolation `"I0"`,
  `"I1"` or `"I2"`; the Poisson, gamma or Tweedie family) with `fit` and
  `ApcGlmFit` (canonical level, slopes and second differences, fitted
  cells, reserves, `future` as `FutureCells`, `odp_fit`,
  `prediction_error()` and `predict_distribution()`) in
  `prospicio.reserving`; `apc_glm()` and `apc_glm_fit` in R. The
  arithmetic separation method as a Poisson GLM, with its prediction
  error: `Separation.glm()` in Python, `separation_glm()` in R.
- The age-period-cohort reserving GLM (#979, Rust): `ApcGlm` with `ApcEffects` (the full model, or accident-period, age-period and accident-age sub-models) fits the canonical `3k - 3` parameter model of Kuang, Nielsen and Nielsen on a full triangle and projects the future calendar effect by `Extrapolation::I2`, `I1` or `I0`; `ApcGlmFit` gives the canonical coefficients, reserves, `prediction_error()` and `predict_distribution()`, and `FutureCells::from_apc_glm` feeds re-inflation. `Separation::glm` gives the arithmetic separation method as a Poisson GLM with a delta-method prediction error. Python and R bindings follow (#1078).
- R's `odp_bootstrap()` and `mack_bootstrap()` refuse a `cells` that is not
  a single `TRUE` or `FALSE` (`1`, `"TRUE"`, `NA` used to keep no cells
  without a word), and the fit's `cells` is built once with the fit, as
  `reserves` is, rather than copied from Rust on every access (#979, #1125).
- Separation and indexation fixes (#979, #1087): `SeparationFit::log_variance`
  (`log_variance` in Python and R) is `None` (`NULL` in R) rather than NaN
  when the geometric method has no degrees of freedom left, so a fit
  compares equal to itself; the geometric method's error for a
  non-positive increment says it is the increment over the normaliser; R
  `future_cells()` refuses an age that is not a whole number of months
  instead of truncating it, and `future_cells()` and `reinflated()` called
  without their arguments say what they need.
- Indexation in Python and R (#979, PR 2): `CalendarIndex`, `Indexation`
  (`restate`, `inflate`, `reinflate`), `FutureCells` and `Reinflated` in
  `prospicio.reserving`; `calendar_index()`, `indexation()`, `restate()`,
  `inflate()`, `reinflate()` and `future_cells()` in R. Python builds
  `FutureCells` from columns, a chain-ladder fit (`segment=` chooses one of
  several) or an ODP GLM fit (#1071).
- Indexation of a triangle by a calendar index (#979, Rust): `CalendarIndex`
  (one value per period of its grain, extended at a constant annual rate),
  `Indexation::restate` and `inflate` (each increment at the price level of a
  base period, by the index of the period containing its valuation month, in
  every segment and either basis) and `Indexation::reinflate`, which takes
  `FutureCells` from a chain ladder or an `OdpGlm` fit back to the money of
  their payment periods. New error variant `Error::Inflation` (#1061).
- The ODP, Mack and one-year bootstraps and the Bayesian models draw each
  process error and prior value without allocating a one-element vector
  (`Distribution::sample_one`); their seeded numbers are unchanged (#972, #1056).
- `HierarchicalBf` computes its log posterior's gradient by hand in one
  pass instead of several passes of the chunked dual numbers, which makes
  its fit and its one-year refits faster (#972, #1056).
- `ProcessDistribution::NAMES`, `from_name` and `name`: the option names
  `"gamma"` and `"none"` defined once in Rust, which the Python, R and
  Excel front ends now share; their accepted names, defaults and error
  messages are unchanged (#990, #1092).
- The bootstraps' reserve draws by future cell in Python and R (#979, #1124):
  `OdpBootstrap.fit(..., cells=True)` and `MackBootstrap.fit(..., cells=True)`
  keep them in the fit's `cells`, a `PredictiveDistribution` by the segment
  keys, `origin` and `development` (`None` otherwise); in R,
  `odp_bootstrap(..., cells = TRUE)` and `mack_bootstrap(..., cells = TRUE)`
  and the fit's `cells` (`NULL` otherwise). They sum to the reserves, which
  are unchanged, and `Indexation.reinflate_draws` (`reinflate_draws()` in R)
  re-inflates them.
- The ODP and Mack bootstraps can keep their reserve draws by future cell
  (#979, #1123): `fit_with_cells` and `fit_segments_with_cells` on `OdpBootstrap`
  and `MackBootstrap` return the usual fit with `cells` set, the simulated
  future increments by `origin` and `development` (after the segment keys),
  which sum to the reserves and which `Indexation::reinflate_draws` can
  re-inflate. The reserves are unchanged; `fit` and `fit_segments` leave
  `cells` empty.
- Stochastic re-inflation of reserve draws (#979, PR 8): `IndexPaths`, one
  future index path per simulation, and `Indexation::reinflate_draws`,
  which re-inflates a `PredictiveDistribution` of future cells (the draws
  of `OdpGlmFit` and `ApcGlmFit`) cell by cell, each simulation under its
  own path, or under the deterministic index without paths. In Python,
  `IndexPaths` and `Indexation.reinflate_draws`; in R, `index_paths()` and
  `reinflate_draws()` (#1094).
- Taylor's (1977) arithmetic separation method (#979, Rust): `Separation`
  with an optional normaliser per origin and future calendar indices from a
  rate, a `CalendarIndex` or the exponential trend of the last fitted
  indices (`FutureInflation`), giving `SeparationFit` with the development
  proportions, the calendar indices, the fitted and future cells
  (`FutureCells`, ready for `Indexation::reinflate`) and the reserves; also
  `fit_segments`. On a triangle restated by an economic index the indices
  measure superimposed inflation (#1067).
- Taylor's separation method in Python and R (#979, PR 5): `Separation`
  (arithmetic, geometric or geometric with lognormal means; the future
  indices from a rate, a calendar index or a trend) with `fit` and
  `SeparationFit` in `prospicio.reserving`; `separation()` in R (#1077).
- The geometric separation method (#979, Rust):
  `SeparationKind::Geometric(Retransformation)` fits `ln s_ij` by least
  squares on development and calendar effects, with the proportions summing
  to 1 as the arithmetic method's, and takes the fit back to amounts by the
  geometric means (the default) or the lognormal means;
  `SeparationFit::log_variance` reports the residual variance on the log
  scale (#1069).

### Pricing

- Earned exposure in Python and R: `prospicio.pricing.earned_exposure`,
  `calendar_windows` and `in_force`; R's `earned_exposure()`,
  `in_force_amount()` and `calendar_windows()`. Policies are passed as
  columns, with optional labels, mid-term changes and cancellations, and
  the table comes back as a dict of columns or a data frame (#981, #1096).
- `prospicio_pricing::earned`: written, earned, unearned and in-force
  exposure or premium by calendar or policy period from the policies'
  dates, earned by exact days, by label, and as of a valuation date
  (`Date`, `Policy`, `Windows`, `earned_exposure`). Rust only for now
  (#981, #1090).
- `earned`: mid-term changes (`Policy::endorsed`, a new full-term amount
  from a date) and cancellations (`Policy::cancelled`), each written when
  it happens, and two more earning methods, `EarningMethod::HalfMonth` (the
  ratemaking exhibits' grid) and `TwentyFourths` (the "15th of the month"
  rule). `Policy::amount_at` and `in_force` give the full-term amount in
  effect. Rust only for now (#981, #1091).
- `retro::RetroPlan`: a retrospective rating plan's premium for a year's
  losses, and `balance`, the basic premium (with the entry ratios of the
  minimum and the maximum) at which the plan collects the guaranteed-cost
  premium on average, from a Table M or, with a loss limit, a Table L.
  Rust only for now (#981, #1081).
- Retrospective rating in Python and R: `prospicio.pricing.InsuranceCharge`
  (Table M from a grid or a sample, Table L by `table_l`) and `RetroPlan`
  (`balance`, `premium`); R's `insurance_charge()` and `retro_balance()`,
  with the existing `retro_premium()` for the premium (#981, #1083).
- `prospicio_pricing::retro::InsuranceCharge`: the insurance charge and
  savings of an aggregate loss distribution (a grid from `fft` or `panjer`,
  or any fitted law) or of a sample of totals, at any entry ratio, and as a
  Table M (`table`). Rust only for now (#981, #1079).
- `retro::RetroPlan::loss_sensitive_premium(basic)` returns the plan's
  premium terms as the existing `LossSensitivePremium`, the tax multiplier
  folded in; it replaces `RetroPlan::premium`, added earlier in this
  release (`RetroPlan.premium` in Python). `balance` now refuses a plan
  that would balance only with a negative basic premium (#981, #1089).
- `retro::InsuranceCharge::table_l`: the charge and savings under a
  per-occurrence limit as a Table L (entry ratios on the unlimited
  expected loss, the limit's cost in the charge), made from the table of
  the limited aggregate, which is the limited Table M. Rust only for now
  (#981, #1080).
- `natural::Portfolio::from_independent` is 2.2 to 3.7 times faster: its
  transforms are real ones on one plan, through `prospicio_math::fft`.
  Results move by round-off (#973, #1051).
- `prospicio_pricing::payout::discount`, the present value of 1 paid at a
  time (#976, #1095).
- `DealRun` and `DealBook` save to and load from versioned JSON documents
  (`to_json`, `from_json`) in Rust and Python, and pickle in Python, with
  their deductions, patterns and investor flows (#978, #1116).

### Aggregate and reinsurance

- `fft_bivariate`, `finite_horizon`, `finite_horizon_poisson`,
  `wiener_hopf` and `renewal_count` use `prospicio_math::fft`: the
  bivariate compound is 1.2 to 1.4 times faster and the finite-time ruin
  probabilities 1.7 to 2.4 times, by real-input transforms. Results move by
  round-off (#973, #1050).
- `fft` and `audit_grid`'s FFT cells are 2.8 to 4.6 times faster: the
  aliasing audit reads the short buffer off the long one instead of
  transforming twice, and the severity takes a real-input transform, with
  half the pgf evaluations. `aliasing_error` is measured as before; results
  move by round-off (`1e-15`) (#973, #1049).
- The reinsurance tower's simulated paths (`Tower::apply`, `apply_aggregate`, `apply_annual`, `ceded_events`, `apply_term`, `apply_aggregate_term` and `apply_timeline`) run their years in parallel and allocate nothing per year: 17 to 38 times faster on 16 threads and 3.6 to 7.5 times on one, on 200,000 years. The results are the same to the last bit, on any number of threads, so seeded runs give the same numbers (#1053, part of #970).
- `CompoundMoments::covering_points`: the FFT points that cover the mean
  plus 12 standard deviations and a reach, as the Excel add-in sizes its
  grids (#976, #1095).
- `EventSet.from_years`, `from_long` and `from_ylt` in Python take NumPy arrays for their years, losses, slots, times and sums insured, read in one copy each, and `EventSet.to_numpy()` returns the losses and each year's offsets as read-only arrays that view the event set's own buffers. In Rust, `EventSet::losses` and `EventSet::offsets` give the same flat buffers (#978, #1121).
- Reinsurer default on a tower in Python and R. Python binds
  `prospicio.reinsurance.Reinsurer(name, probability, recovery,
  collateral=0.0, correlation=0.0)` and `Panel(reinsurers)`, with
  `with_line`, `with_driver`, `apply(result, seed=0)` (the tower's
  one-year result with `credit_loss` and `recovered` by layer and
  `net_after_default`) and `by_reinsurer(result, seed=0)`. R binds
  `reinsurer()`, `reinsurer_panel()`, `panel_line()`, `panel_driver()`,
  `apply_panel()` and `panel_by_reinsurer()` (#980, #1084).
- Reinsurer default on a tower's simulated years: `Panel` and `Reinsurer`
  in `prospicio_aggregate`, each reinsurer with a probability of default,
  a recovery rate, collateral and its signed lines on the layers.
  `Panel::apply` adds each layer's credit loss and recovery after default
  and the net loss after default to a tower's one-year result, and
  `Panel::by_reinsurer` gives each reinsurer's credit loss, exposure and
  default from the same draws. Defaults follow one Gaussian factor ranked
  on the year's gross loss (or a driver given), so they gather in the worst
  years without changing each reinsurer's probability of default; the
  result has the same bits on any number of threads. Rust only for now
  (#980, #1068).
- The Solvency II standard formula's counterparty default module for type 1
  exposures (Delegated Regulation (EU) 2015/35), as pure functions in
  `prospicio_aggregate::solvency2`: the probability of default by credit
  quality step (`probability_by_step`, Art 199(2)) and by solvency ratio
  (`probability_by_ratio`, Art 199(3), interpolated and clamped), the loss
  given default of a reinsurance arrangement (`reinsurance_lgd`, Art
  192(2), with the 50 % or 90 % share and the collateral factor as
  arguments), and `type1`, giving `V_inter`, `V_intra`, the standard
  deviation and `SCR_def,1` (Arts 200 and 201). In Python as
  `prospicio.reinsurance.solvency2_probability_by_step`,
  `solvency2_probability_by_ratio`, `solvency2_reinsurance_lgd` and
  `solvency2_type1` (returning `Solvency2Type1`), and in R as
  `solvency2_probability_by_step()`, `solvency2_probability_by_ratio()`,
  `solvency2_reinsurance_lgd()` and `solvency2_type1()` (#980, #1082).
- Reinsurer default over a contract term: `Panel::apply_term` and
  `Panel::by_reinsurer_term` take a term's paths (`Tower::apply_term`,
  `apply_aggregate_term`, `apply_timeline`) and the number of years. A
  default is final for the rest of the path, and the collateral is held
  once per reinsurer and path and used up year by year. Python binds
  `Panel.apply_term(result, n_years, seed=0)` and
  `Panel.by_reinsurer_term(result, n_years, seed=0)`, R
  `apply_panel_term()` and `panel_by_reinsurer_term()`; R's
  `reinsurer_panel` gains a `reinsurers` property (#980, #1085).

### Distributions and probability

- `prospicio_math::fft::Plan` and `RealPlan`: the transforms of one length,
  planned once, for a caller that transforms that length several times
  (#973, #1050).
- The characteristic-function engine (`chf`) takes its transforms through
  `prospicio_math::fft`: a two-sided stable law's convolution is about
  twice as fast, and its result moves by round-off; the inversion's masses
  are unchanged. `chf::Complex64` is the same type as before, re-exported
  from `prospicio_math::fft` (#973, #1072).
- `prospicio_math::fft`: `forward`, `inverse`, `real_forward` and
  `real_inverse`, with each thread's plans and scratch space kept between
  calls (#973, #1049).
- `Distribution::sample_one(&mut StreamRng) -> f64` draws one value without
  allocating a one-element vector. `k` calls give the same numbers, bit for
  bit, as `sample(rng, k)` from the same stream; `sample` now defaults to
  `n` calls of `sample_one`, and `Gamma` and `InverseGamma` override
  `sample_one`. Seeded draws are unchanged. A type outside the crate that
  overrides `sample` with a different sampler should override `sample_one`
  too (#972, #1055).
- `prospicio_prob::statistics::sample_moments`: a sample's mean, SD, CV and
  skewness on the population moments (#976, #1095).
- Rust: `prospicio_math` gains `integrate::gauss_hermite`,
  `linalg::semidefinite_solve` and `optimize::levenberg_marquardt`, moved
  from the GLMM, the monthly reading and the reserving growth curves,
  which now call them; results are unchanged (#977, #1100).
- Rust: `risk::quantile_type1_sorted` and `risk::quantile_type7_sorted`
  give R's `quantile(type = 1)` and `quantile(type = 7)` bit for bit,
  R's four-ulp fuzz included; the explanation kernels (`ale_grid`,
  `ale_numeric_distance`) use them instead of their own copies (#977, #1099).
- `Stable` implements `Distribution` (#977): `cdf`, `survival` and
  `quantile` by Nolan's integral representation, each tail computed
  directly so that far tails keep their relative precision, checked against
  SciPy's `levy_stable` and the Lévy, Cauchy and normal closed forms.
  `prospicio_math::integrate::adaptive_gauss_legendre` is new (#1103).
- The `prospicio` crate's documentation now describes its `io` feature
  (triangles from CSV and Excel files) (#1103).
- Every copula pickles in Python, and a loaded copula samples the same
  numbers; in Rust, `GaussianCopula::from_factor` and
  `StudentTCopula::from_factor` rebuild one from its Cholesky factor bit
  for bit (#978, #1115).
- The Python package now depends on NumPy. `PredictiveDistribution` takes its draws as a 2-D float64 NumPy array, read in one copy, as well as a list of rows, and `PredictiveDistribution.to_numpy()` returns the draws as a read-only array that views the distribution's own buffer without copying (#978, #1119).
- `PredictiveDistribution` saves to and loads from a JSON document
  without the `arrow` feature: `to_json` and `from_json` in Rust and
  Python, keys, provenance and draws bit for bit; a Python
  `PredictiveDistribution` now pickles (#978, #1101).

### Models

- The effective sample sizes of a Bayesian fit are computed 9 to 12 times
  faster: each chain's autocovariance takes real transforms through
  `prospicio_math::fft`, which keeps the plan between chains. Results move
  by round-off (#973, #1052).
- Faster GLM fits: `X'WX` and `X'Wz` are summed in fixed row blocks in
  parallel, each block reducing contiguous column slices, and IRLS reuses
  its buffers; the Bayesian GLM's log density and gradient run in row
  blocks in parallel. A Poisson GLM on 678,013 rows and 60 columns
  fits in about 1 s instead of 20 to 90 s, and the Bayesian GLM samples
  about 5 times faster. New `Design::linear_predictor_into`
  writes `X beta + offset` into a buffer. Benchmarks:
  `cargo run --release -p prospicio-glm --example glm_bench` and
  `cargo run --release -p prospicio-bayes --example bayes_glm_bench`
  (#969, #1059).
- Faster GAMs with REML smoothing: for a canonical link the score reuses
  IRLS's information, and the gamma family's dispersion search no longer
  sums over the rows at every step, so a gamma GAM on 50,000 rows fits in
  about 3 s instead of about 60 s. `tweedie_profile` fits its grid of
  powers in parallel (#969, #1060).
- `prospicio_glm::wald` (`p_value`, `critical_value`, `interval`) and
  `prospicio_glm::quantile::rows_by_tau`, the normal Wald inference and the
  non-crossing rearrangement that the Excel add-in used to compute itself
  (#976, #1095).
- `prospicio.models.mean_deviance`, `weighted_quantile`, `base_score`,
  `pearson_terms`, `pearson_dispersion` and `monotone_violations` in Python,
  from the Rust core. Python's `Booster` and R's `booster_fit()` start from
  the same base score, and compute the same dispersion and monotonicity
  check, through these functions instead of their own copies (#977, #1104).
- R's `bayes_glmm_model@coefficients` takes the posterior means in Rust
  instead of copying every draw into R (#1104).
- `elpd_lppd()` in R, the log pointwise predictive density that
  `elpd_loo()` and `elpd_waic()` correct, as `lppd` in Python (#977).
  `trend_factor()`, `credibility_weighted()`, `trended_present_rates()` and
  `ledger_stack()` in R now compute in Rust, with the same results (#1102).
- `BayesGlmFit` saves to and loads from a versioned JSON artifact
  (`to_json`, `from_json`) in Rust and Python, with every posterior draw,
  so a loaded fit summarizes and predicts as the original; it pickles in
  Python (#978, #1111).
- Posterior draws (`PosteriorDraws`, Python's `Draws`) and `BayesGlmmFit`
  save to and load from versioned JSON artifacts (`to_json`, `from_json`)
  in Rust and Python, and pickle in Python, `Draws` with its sampler
  columns (#978, #1112).
- `DoubleGlmFit` saves to and loads from a versioned JSON artifact
  (`to_json`, `from_json`) in Rust and Python, and pickles in Python
  (#978, #1108).
- `GlmmFit` saves to and loads from a versioned JSON artifact (`to_json`,
  `from_json`) in Rust and Python, random effects included, so a loaded
  fit predicts with the same groups; it pickles in Python (#978, #1110).
- `MarsFit` saves to and loads from a versioned JSON artifact (`to_json`,
  `from_json`) in Rust and Python, with the GLM fitted on its terms when
  there is one, and pickles in Python (#978, #1107).
- `Design` takes its columns as a 2-D float64 NumPy array (rows are the columns) or as a list of 1-D arrays or lists, and its offset and weights as arrays, each read in one copy; `Design.to_numpy()` returns the design matrix as an `(n_rows, n_columns)` array, which the boosting wrappers now use instead of stacking the columns one list at a time (#978, #1120).
- `QuantileFit` and `ExpectileFit` save to and load from versioned JSON
  artifacts (`to_json`, `from_json`) in Rust and Python, and pickle in
  Python (#978, #1106).
- R's `save_model()` and `load_model()` also save the models from
  `glmm_fit()`, `bayes_glm_fit()`, `bayes_glmm_fit()`, `dglm_fit()`,
  `zeroinfl_fit()`, `hurdle_fit()` and `expectreg_fit()`, with every
  setting `predict()` needs (the grouping factors, the dispersion and
  zero-part formulas); the estimates round-trip exactly. Files saved by
  earlier versions still load (#978, #1122).
- `Terms` and `Coding` save to and load from versioned JSON artifacts
  (`to_json`, `from_json`) in Rust and Python, and pickle in Python; a
  loaded coding builds the same design matrix on new data (#978, #1113).
- `TweedieFit` saves to and loads from a versioned JSON artifact
  (`to_json`, `from_json`) in Rust and Python, and pickles in Python
  (#978, #1114).
- Zero-inflated and hurdle fits (`TwoPartFit`) save to and load from a
  versioned JSON artifact (`to_json`, `from_json`) in Rust and Python, and
  pickle in Python (#978, #1109).

### Bindings

- R: every native function whose Rust signature returns a `Result` now
  raises its error in R from the generated wrapper, so no call site can
  return an `extendr_error` object as a value; `ale()` with a bins count
  the core rejects, and `shap()` when the exact enumeration fails, now
  stop with the core's message (#957). An error from a reserving binding
  keeps the condition class `prospicio_not_supported` whichever R
  function raises it (#1098).
- `Triangle`, `EventSet` and `Design` can be pickled in Python, so they
  pass to `multiprocessing` and `joblib` workers. `Triangle` and
  `EventSet` also gain `to_json()` and `from_json()`, an exact document of
  the object, also in Rust (`Triangle::to_json`, `EventSet::to_json`), and
  `EventSet` compares with `==` (#978, #1105).

## 0.2.1 (2026-11-23)

### Models

- Python: the means and standard errors of `Comparison`,
  `PermutationImportance`, `InteractionScreen` and `PartialDependence` are
  the same on every Python version. They were taken with the built-in
  `sum`, which adds floats with compensation from Python 3.12 only, so a
  value could differ in its last bit between 3.9 to 3.11 and 3.12; they
  now use `math.fsum` (#962, #1033).
- Python: the means and standard errors of `Comparison`, `PermutationImportance`, `InteractionScreen` and `PartialDependence` no longer raise for scores that are infinite or overflow. A score of +inf on one split and -inf on another gives a NaN mean, and scores of 1e308 give an infinite mean, as before #1033; finite scores are unchanged (#1037, #1038).
- `OnnxModel::from_bytes` returns an error, not a panic, for a malformed
  ONNX file that fails after the parse (a constant whose dims overflow) (#952, #1016).

### Excel

- `PRO.RES.BAYES.BF`'s help for `apriori` says it takes one number for
  every origin. It said a row or column per origin was allowed, which the
  function answers with `#PROSPICIO! apriori must be a positive number`
  (#955, #1026).
- `PRO.CAP.CASHFLOW` reads `u` and a per-simulation `commission` range together. A row blank in one range and not in the other is now an error naming the cell, where each range dropped its blanks on its own and the commissions were paired with the wrong loss ratios. A row blank in both is still dropped, and one commission for all simulations or none is read as before (#1004, #1011).
- Functions that take ranges meant to line up row by row (`PRO.PRC.PROFILE`,
  the tabulated exposure curve, the piecewise Pareto, payout patterns, rate
  histories, sliding-scale anchors, outcome tables with probabilities, the
  benchmark curve) read them together. A row blank in every range is still
  dropped; a row blank in one range and not in another is now an error naming
  the range and the cell, where each range's blanks were dropped on their own
  and the values paired one row off. Ranges of different sizes are an error
  (#1000).
- Asynchronous functions share a pool of threads instead of starting one per call, so a sheet of hundreds of cells no longer starts hundreds of threads. A result over 4 million cells is returned and not kept, so it no longer empties the kept results, and the least recently used result is evicted first, not the oldest. `PRO.CAP.COPULA.SIM` and `PRO.CAP.NESTED.SIM` return an error text for more than 10,000,000 cells (rows times columns) instead of risking an out-of-memory crash of Excel. Numbers do not change (#953, #1012).
- `PRO.RES.BAYES.ODP` and `PRO.RES.BAYES.BF`: cells that ask for different
  views of one fit in the same recalculation now wait for one sampler run
  instead of each starting their own, and no longer push duplicate fits out of
  the cache. Results are unchanged (#954, #1014).
- A finished asynchronous call no longer replies to Excel after the add-in closes (a shutdown flag set when Excel unloads it), so a run that finishes while Excel quits no longer calls into it. The next call to any function turns replies back on, so a quit cancelled at the save prompt leaves the add-in working (#955, #1036).

### Reserving

- Under `PaymentBasis::Incurred`, the `unpaid` draws of `discounted_reserves`
  record the basis, the paid pattern and the latest paid in their
  provenance, as the `discounted` draws did, and the `input_hash` of both
  is the fit's with the paid pattern and the latest paid hashed in. Before,
  two runs on different latest paid amounts gave different `unpaid` draws
  with the same record. The `input_hash` of an incurred-basis result
  changes once; the paid basis keeps the fit's (#958, #1022).
- `Triangle::stack` of incremental programs keeps each program's own
  unobserved cells. A program valued earlier than the others, or missing a
  cell, no longer gains observed zero increments there, so `HierarchicalBf`
  built from incremental triangles with unequal valuations no longer reads
  them as a year of zero development (#942, #993).
- `DiscountCurve.rate` and `factor` (Python, R and Rust) return NaN for a NaN time instead of panicking; a negative time still accumulates at the short rate, now documented (#947, #1006).
- `underwriting_paid_by_month` returns an error, instead of panicking, for an
  empty `written`, and also rejects `times` and `shares` of unequal length and
  a non-finite time. Valid inputs give the same results (#949, #1008).
- A triangle table with many segments over a wide grid (a nearly unique key
  such as a claim id), a latest-valuation table with a mistyped origin, and
  an Excel sheet with a stray cell far from the table now return an error
  instead of asking for tens of gigabytes and aborting the process (#951,
  #1019).
- The paid-incurred chain's `convention` takes the same names in Python, R and Excel, from `PicConvention::NAMES`: `model`, and `r_chainladder`, `r-chainladder`, `chainladder` or `r` for R ChainLadder's. Excel now accepts `r_chainladder`, and Python and R accept Excel's `r`, `chainladder` and `r-chainladder`. No spelling is removed (#956, #1025).
- The rule past the pattern's end takes the same names in Python, R and Excel, from `PastPatternEnd::NAMES`: `reject`, `no_development` (or `none`) and `tail`. Python and R now accept Excel's `none`. No spelling is removed (#956, #1030).
- Clark's and the benchmark curve's growth `curve` takes the same names in Python, R and Excel, from `GrowthCurve::NAMES`: `loglogistic` (or `log-logistic`, `log_logistic`) and `weibull`. Python and R now accept Excel's two extra spellings. No spelling is removed (#956, #1030).
- Meyers' `model` (`crc`, `csr`, `cay`) is read in any case in Python and R, from `MeyersModel::from_name`. R was exact before; Python already took any case (#956, #1030).

### Distributions and probability

- `risk::var_linear_sorted` gives NaN for draws that hold a NaN, in debug
  builds as in release builds. Before, a debug build panicked on its
  sortedness assertion, which reached the posterior summaries of
  `prospicio-bayes` (#959, #1024).
- `PredictiveDistribution::reorder_groups` and the reserving
  `SegmentDependence::RankCorrelation` built on it now state their rule for
  simulations whose group totals tie exactly: they rank in their order, the
  earlier one lower. The results are unchanged (#959, #1024).
- `optimize::golden_section_by` returns NaN at once for a bracket that is
  not finite. Before, with no step cap, the search could not end (#959, #1024).
- A CGMY (`TemperedStable`) law with `Y < 0` is compound Poisson with an atom
  at `mu`; the characteristic-function engine now takes the atom out before
  inversion, so the bucket at `mu` and its neighbours no longer ring. New
  `TemperedStable::atom`. Masses near `mu` change for `Y < 0` only. A grid
  that does not hold `mu` (one the user gives with `step` and `x_min`, or an
  automatic window that leaves out a negligible atom when the jumps go mostly
  one way) leaves the atom in, as before, instead of failing; so does a
  Tweedie's grid without 0 (#944, #1007).
- A stable law inverted with `x_min` given refuses `Tilt::Fixed` (the grid is
  inverted untilted, so the tilt was ignored; `Tilt::Auto` falls back to none,
  now documented). A tilted one-sided stable law on a given `step` with a
  window that, from its light edge, would not reach the mean is placed on the
  body (the mean); one that reaches it stays at the light edge, as before; the automatic tilt there counts the light side's mass below the
  window, which the tilt magnifies as it wraps (it falls to no tilt where that
  mass is large), and `Tilt::Fixed` is refused where it would magnify that
  mass past round-off. `Stable::tail_mass_above` returns an error where its
  series is not valid (at or below the location, near the body) instead of a
  value above 1 (above `alpha = 1` it answers while its smallest term is
  within 1e-3 of the sum); `chf::invert` then reports the mass beyond the
  window as what the masses leave of 1 under a tilt that keeps the tail from
  wrapping, under a smaller tilt `tau` as that divided by `1 - e^-tau`, and
  untilted as an upper bound (`P(X > location)`, or 1) (#945, #1010).
- `ChfDistribution::to_grid` refuses a window too far above 0 to pad, and
  `ks_bootstrap` refuses weights summing past 2^24, instead of aborting on
  the allocation (#951, #1019).
- The capital allocation method and the piecewise Pareto's truncation kind take the same names in Python, R and Excel, from `AllocationMethod::NAMES` and `Truncation::NAMES`: Python and R now accept Excel's `natural` (the Euler allocation), `last_piece` and `whole_distribution`. No spelling is removed (#956, #1031).
- `linalg::inverse` factors the matrix once and solves `n` triangular systems (about 7 times faster at `n = 50`), `linalg::cholesky_inverse` and the eigenvalue routine allocate less, `rearrange` sums and sorts each column less often (about 2.5 times faster at `d = 10`, `n = 10 000`), `correlated_normals` draws without a temporary vector and `Sampled` sorts its draws on first use. The results are the same to the last bit, and seeded runs give the same numbers (#971, #1002).
- `iman_conover`, `iman_conover_with` and the group reordering by correlation sort
  their columns on several threads once there are 4096 simulations or more and
  two or more components; the results are bit-for-bit the same (#971, #1029).

### Pricing

- `ActualState::from_trace` refuses a trace from a valuation, told by its
  nonzero opening balance. A valuation from a month above 0 whose trust and
  operating balances are both exactly 0 is still read as months `0..`; a
  `Trace::first_month` field would tell it, but adding a field to a `Trace`
  that can be built with a struct literal breaks semver, so it is left for
  0.3.0 (#960, #1018, #1043).
- The bonus-malus integrals over a very dispersed gamma heterogeneity (a cv
  above about 4.6) count the mass below `θ = 1e-300`, which they lost before
  (`1e-9` on a stationary probability at cv 6), and `stationary`,
  `optimal_relativities` and the other portfolio integrals return an error
  when they have not settled to `1e-8` at 4,096 panels, where they returned
  the last value (#960, #1018).
- `DealBook::summary` gives NaN for a ratio to a mean premium of 0, and
  `DealBook::adequacy` NaN for a return on a capital of 0. Before, they
  were `inf` (or NaN for 0 over 0) (#960, #1018).
- An ILF or ELF table read a rounding error past its last limit (for
  example `0.2 + 0.4` on a table ending at `0.6`) returns the last value
  instead of NaN, so a casualty profile's exposure factors stay finite (#939, #994).
- `BonusMalus::stationary_at` and everything built on it (`efficiency`,
  `mean_relativity`, `stationary`, `optimal_relativities`) now return an
  error for a table with more than one closed class of levels, which has no
  unique stationary distribution. Before, round-off could let the solve
  return one of the many solutions as if it were the answer (#940, #997).
- `irr` and `irr_rows` (and the forward and since-inception IRRs of a valuation) no longer report a found root for flows that are all zero, or that sum to 0 at every time: such a row is worth 0 at every rate, so it now gives `found = false`, NaN rate and NPV, and no sign changes. Summaries that counted a run-off deal's -0.19% as a return now leave it out (#941, #996).
- `DealBook::calendar` no longer panics on a book where some deals have
  investor flows and others do not; the table then has no `investor_flow`
  item, as `cashflows` already requires every deal's flows (#948, #1013).
- `ScheduleTrend::factors` (and `schedule_trend` in Python and R) rejects an
  inception or accident year more than 500 years from the schedule's years,
  such as `1e17` or a date serial like `20260101`, with an error that names
  the value; before, it hung or returned `inf`. In R, a year beyond the
  integer range is an error, not `NA` (#950, #1015).
- The cash-flow bases and options (base, adjustment base, funding rule and source, reference, interest basis, fee basis, release and funding dates), the rate-change rule (`applies`) and the period kind take the same names in Python, R and Excel, from the new `NAMES` tables in `prospicio_pricing`: Python and R now accept Excel's any-case spellings with `_`, `-` or a space as the separator (`Unearned Premium`), `inforce` and `accident`. `Period::new` and `PeriodKind` are new. No spelling is removed (#956, #1031).

### Aggregate and reinsurance

- `ruin::wiener_hopf` returns an error when every step `X - cW` is a
  multiple of two or more grid points (claims on a sub-lattice and a wait
  that rounds to one of its points). Before, every `psi` was NaN (#960, #1018).
- `YearLossTable::with_n_years` refuses a year count far above the rows,
  as `YearLossTable::new` does (#951, #1019).
- An event loss table's `bucketing` takes the same names in Python, R and Excel, from `EltBucketing::NAMES`: `nearest`, and `means_linear` or `linear` for the means-alone rule. Excel now accepts `means_linear`, and Python and R accept `linear`. No spelling is removed (#956, #1028).
- The P&L face takes the same names in Python, R and Excel, from `Face::NAMES`: Python and R now accept Excel's `top-down` and `bottom-up`, in any case with `_` or a space for `-`. No spelling is removed (#956, #1031).

### JavaScript (WebAssembly)

- `Triangle.fromLong` with neither `value` nor `values` says to give one;
  it said "give value or values, not both", the message for giving both
  (#1042).
- `EventSet.events(year)` past the last year says how many years the set
  has; its message no longer subtracts from the number of years (#1042).
- `Predictive.summary()` throws when a dimension is named `mean` or
  `std_dev` (a key column of that name): the summary's own column of that
  name replaced the dimension's labels (#1042).
- A JavaScript package over the WASM-scope crates, `crates/prospicio-wasm`
  (`wasm-bindgen`), built by `cargo xtask wasm` for bundlers, Node and a
  plain browser page (#576, #1039): `Triangle.fromLong`, `chainLadder`, `mack`,
  `bornhuetterFerguson` and `odpBootstrap`; `Dist.fromJson` with `cdf`,
  `quantile`, `lev`, `layer` and `tvar`; `Count`, `fft`, `simulateEvents`,
  `Tower.fromJson` with `apply`, `oep` and `occurrencePml`;
  `Distortion.fromName`, `price` and `priceAtCostOfCapital`. Tables are
  objects of `Float64Array` columns under the core's column names, a core
  error is a thrown `Error`, and a seed gives the same draws as in Rust,
  Python and R. The npm package will be `prospicio`; it is not published
  yet.

### Examples

- The weekly references rerun no longer fails on `sobol_scipy.csv` (only its SciPy
  version label moved, now listed as a moved source) or on `hawkes_scipy.csv`
  (an optimiser's last digits: the fitted parameters are now compared to 1e-6
  relative, where the Rust test allows 1e-4, and the log-likelihood to 1e-7
  absolute, inside the Rust test's 1e-6) (#935, #1017).
- `cargo xtask check [--changed] [--fast]` runs the checks CI runs on a pull
  request in one command: formatting, the Python governance scripts, clippy,
  tests, rustdoc, the WASM check and, when bindings change, `generated --check`.
  `--changed` runs only what CI's change filters ask for. AGENTS.md "Checks"
  names it and now lists `check_okf.py` and `bayes_shards.py` (#968, #1027).

### Bindings

- Python: `fit_curves`, `Grid.local_moment`, `Grid.rounding`, `Grid.lower`,
  `ParetoAnchor.fit` and `PredictiveDistribution.join` release the GIL
  while they compute, so other Python threads keep running (#1001).

### Packaging

- The release workflow builds and tests the JavaScript package on every
  run and publishes it to npm as `prospicio` on a version tag, by npm's
  trusted publishing, once the repository variable `NPM_PUBLISH` is set
  (#576, #1040; `docs/release.md`, one-time setup, step 4).

## 0.2.0 (2026-11-20)

### Distributions and probability

- A law's distribution on a grid from its characteristic function,
  `aggregate`'s `AggregateCHF` without tilting (`prospicio_prob::chf`:
  `invert` on a normal, gamma, exponential, inverse Gaussian, Tweedie with
  `1 < p < 2`, a scaled and shifted one of them, or your own
  characteristic function on a given grid; the window sized from the
  Chernoff edges and the bucket walked down past a truncation of 1e-6;
  Python `invert_chf` and `ChfDistribution`, R `invert_chf()` and
  `chf_to_grid()`), at parity with `aggregate` 2.1.0 (#779, #915).
- Exponential tilting in the characteristic-function engine, with the
  alpha-stable law (`prospicio_prob::Stable` in S1 or S0;
  `ChfOptions::tilt`, automatic, off or a given number of e-folds): a
  stable law with `beta` 1 or -1 is inverted along a tilted line that
  damps its power tail, the bucket capped and the mass beyond the window
  reported, at parity with `aggregate` 2.1.0 (Python `Stable` and
  `invert_chf(tilt=)`, R `stable_distribution()` and `invert_chf(tilt =)`;
  #779, #916).
- The normal inverse Gaussian, variance gamma and CGMY tempered stable
  laws in the characteristic-function engine (`prospicio_prob::levy`;
  Python `NormalInverseGaussian`, `VarianceGamma`, `TemperedStable`, R
  `normal_inverse_gaussian_distribution()`,
  `variance_gamma_distribution()`, `tempered_stable_distribution()`),
  computed on a grid by `invert_chf` at parity with `aggregate` 2.1.0
  (#780, #917).
- The Tweedie law at any power outside (0, 1] in the
  characteristic-function engine: the extreme stable laws below `p = 0`,
  the compound Poisson-gamma, the gamma, the inverse Gaussian and the
  positive extreme stable laws above `p = 2`
  (`prospicio_prob::levy::TweediePower`; Python `TweediePower`, R
  `tweedie_power_distribution()`), at parity with `aggregate` 2.1.0
  (#780, #918).
- A stable law with two power tails (`|beta| < 1`) under the tilt in
  `invert_chf`: split into its two totally skewed halves, each tilted
  toward its light side, convolved and cropped to equal mass outside on
  each side (`Stable::halves`), at parity with `aggregate` 2.1.0 (#780, #919).
- The alpha-stable law's algebra: sums of laws with a common `alpha`,
  shifts, scaling by any real number, `t` independent copies, `Pr(X >
  loc)` and the stable limit of a Poisson compound with a Pareto tail
  (`Stable::add`, `shift`, `scale_by`, `copies`, `prob_above_loc`,
  `from_compound_pareto`; Python `+`, `-`, `*`, `/` and `@` on `Stable`,
  R `stable_add()`, `stable_scale()`, `stable_copies()`,
  `stable_from_compound_pareto()`), at parity with `aggregate` 2.1.0
  (#780, #920).
- The tail value at risk of a law inverted from its characteristic
  function, as `aggregate`'s `AggregateCHF.tvar`
  (`prospicio_prob::chf::ChfDistribution::tvar`; Python
  `ChfDistribution.tvar`, R `TVaR()` on a `chf_distribution`), at parity
  with `aggregate` 2.1.0 (#779, #780, #964).
- Fixed: `invert_chf` on a stable law with two power tails (`|beta| < 1`)
  and a given `step` above `pi scale / (104 ln 2)^(1/alpha)` returned
  masses that were no distribution's (a sum of 21.2 at `alpha = 1.5`,
  `beta = 0.5`, `step = 0.5`), with nothing flagged. It now refuses the
  step and names the largest one the law can take; the automatic step is
  unchanged (#937, #988).
- Fixed: `Distortion::complement` (`1 - g(s)`) of a Tsallis distortion
  lost every digit at orders above about 100 for `s` between 0.75 and 1
  (0.0453 for 0.2362 at `alpha = 200`, `s = 0.76`), which moved the
  natural allocation's capital per unit of margin under a thin Tsallis
  margin. It is now accurate to 1e-13 for orders up to 1e6 (#938, #987).

### Aggregate and reinsurance

- An event loss table as the severity of a compound Poisson on a grid
  (#781, #921): `EventLossTable::count`, `severity_grid` (aggregate's two
  rules: the nearest node for a table with secondary uncertainty, the
  mean-preserving linear scatter for its means alone) and `aggregate_grid`
  by FFT, for `fft`, `panjer` and `Tower::on_grid`; parity with
  `aggregate` 2.1.0. Python `EventLossTable.count`, `severity_grid` and
  `aggregate_grid`; R `elt_severity_grid()` and `elt_aggregate_grid()`.

### Reserving

- Discounted reserves and an IFRS 17 risk adjustment (`prospicio_reserving::discount`, Rust; #553, #924):
  `discounted_reserves` discounts each simulation of a bootstrap or Bayesian fit's reserves (and of
  their fits over segments) on a `DiscountCurve` (flat or spot rates), spreading each reserve over
  that simulation's pattern (`Compartmental`: its paid cells) at mid-period or end-of-period timing,
  on a stated `PaymentBasis` (under `Incurred { paid_pattern, latest_paid }`, the whole unpaid, each
  reserve plus its origin's case reserve, spread along the paid pattern, as `DiscountedReserves::unpaid`);
  `DiscountedReserves::risk_adjustment` by a confidence level, TVaR or a
  cost of capital (charged at the end or the start of each year), with the implied confidence level
  and each segment's stand-alone result.
- Discounted reserves and the IFRS 17 risk adjustment in Python and R
  (#553, #925): `fit.discounted(basis=..., rate=... | curve=DiscountCurve(...))`
  on the stochastic reserving fits and `DiscountedReserves.risk_adjustment`
  by a confidence level, TVaR or a cost of capital, each with its implied
  confidence level; R `discounted_reserves()`, `risk_adjustment()` and
  `discount_curve()`. The basis (`"paid"` or `"incurred"`) is required.
- A fit over one segment (a triangle without keys) no longer reports that
  segment beside the total in `discounted_reserves`' segment labels and
  risk adjustments (#553, #925).

### Excel

- `PRO.CAP.ELT.AGG`: an event loss table's annual total on an FFT grid
  (a compound Poisson, as `aggregate` lowers `agg NAME elt`), ground up or
  to an occurrence layer: mean, SD, CV, skewness, VaR and TVaR, with the
  bucketing (nearest node with secondary uncertainty, the mean-preserving
  linear rule without) and the grid's diagnostics (#781, #922).
- `PRO.CAP.CHF`: a law's distribution on an FFT grid from its
  characteristic function, as `aggregate`'s `AggregateCHF`: the normal,
  gamma, inverse Gaussian, Tweedie at any power, alpha-stable (S1 or S0,
  its power tail tilted, a two-sided one split into halves), normal
  inverse Gaussian, variance gamma and CGMY tempered stable laws, with
  the window's mean, SD, VaR and TVaR and the inversion's errors, or each
  grid point's mass (#779, #780, #930).
- `PRO.CAP.STABLE` and `PRO.CAP.STABLE.PARETO`: an alpha-stable law's
  parameters in both parameterizations, mean, tail constants and
  `P(X > loc)`, given directly or as the stable limit of a Poisson
  compound with a Pareto tail (#780, #930).

### Guides

- `reserving-methods.md` section 11: the discounted reserve at a flat rate
  and on a spot curve, the IFRS 17 risk adjustment and its implied
  confidence level, and the one-year view's capital (its 99.5% loss less the
  expected loss) as the capital of a cost-of-capital risk margin (#553, #925).

### Packaging

- The R package builds on Windows with Rust 1.100 and later: `Makevars.win`
  links `-lsynchronization`, without which the install failed with
  undefined references to `WakeByAddressSingle` (#927).

## 0.1.0 (2026-11-13)

### Breaking changes

- Rust: `prospicio_aggregate::Layer` has the public field
  `disappearing: Option<f64>`, so a struct literal of `Layer` needs it;
  build layers with `Layer::xol` and the builders, or add
  `disappearing: None` (#772, #816).
- `Discrete` (Rust `Discrete::new`, Python `Discrete(values, probs)`, R
  `discrete_distribution()`) refuses probabilities that do not sum to 1
  within `1e-5`, naming the sum, as `aggregate` 2.1.0 refuses `dsev`;
  before, it rescaled any positive total. Rescale weights or counts on
  purpose with `Discrete::normalized`, Python `normalize=True` or R
  `normalize = TRUE`. Python `Count.fixed` takes `3.0` and refuses a
  fractional count such as `2.5` with a `ValueError`, as R
  `fixed_count()` already did (#774, #815).
- Rust: `prospicio_prob::Distortion` has the variant `Tsallis` and
  `prospicio_prob::Family` the variant `Tsallis`, so an exhaustive `match`
  on either needs an arm for it; it sits after `Exponential`, so the
  implicit discriminants of `Family::CappedLinear`, `CappedLogLinear`,
  `Lep` and `LinearYield` (read by an `as` cast) are one higher (#769,
  #812).
- Rust: `prospicio_prob::severity_fit::Family` has the variants
  `Loglogistic`, `Exponential`, `Pareto` and `GenPareto`, and
  `prospicio_prob::Dist` the variant `Exponential`, so an exhaustive
  `match` on either needs arms for them (#800, #862).
- Rust: `prospicio_prob::severity_fit::GoodnessOfFit` has the public field
  `ks_p_value: f64`, so a struct literal of it needs the field (#805,
  #872).
- Rust: `prospicio_reserving::Error` has the variants `TooLarge` (a
  triangle too large to build, #852) and `Stack` (stacking programs,
  #838, #865), so an exhaustive `match` on it needs arms for them.
- Rust: `prospicio_reserving::bayes::BayesOneYearFit` has the public field
  `warnings: Vec<String>`, so a struct literal of it needs the field (add
  `warnings: Vec::new()`) and an exhaustive pattern needs `..` (#762, #821).
- Excel: `PRO.SEV.FIT(..., "compare")` with `t` blank now has seven
  body-family rows (the loglogistic and exponential after the Weibull), so
  a legacy array formula over a fixed range of six rows misses the Burr
  and Lomax; a spilled formula needs two free rows more (#802, #863).
- Excel: `PRO.SEV.FIT(..., "compare")` has three more columns (KS p, Tail
  mean, Tail CV) before Converged and Note, and `"params"` three more rows
  before Converged, so a formula that picked Converged or Note by position
  moves (#805, #872).
- The posterior predictive checks (`prospicio_bayes::ppc::check`,
  `check_with`, `check_grouped`, `loo_pit`, and `BayesGlmFit`'s
  `posterior_predictive_check` and `loo_pit`; Python `ppc_check`,
  `loo_pit` and the fit's methods; R `ppc_check()`, `loo_pit()`,
  `bayes_ppc()`, `bayes_loo_pit()`) return an error where they returned a
  biased value: a replicate or observation that is not finite (a Bayesian
  GLM's replicate is NaN where a posterior draw's mean is invalid for the
  family, such as a mean at or below 0 under an identity link), or a
  statistic that is not finite (the sd of one value). The error says how
  many draws and observations are affected, and in `check_grouped` the
  group; a group with fewer observations than its statistic needs (the
  sd of a group of one) is left out of the grouped result
  (`Statistic::min_observations`) (#831, #852).
- Building from source needs Rust 1.92 for every crate (`rust-version`
  in `Cargo.toml`, checked by CI's new `msrv` job). The declared 1.85 was
  not true: let chains already needed 1.88, and `prospicio-nn` (Burn 0.21)
  1.92. The R package already asked for 1.92; Python users get wheels
  (#829, #852).
- Python and R: a GLM of the gamma, inverse Gaussian or Tweedie family
  given no `link` takes the log link, as Excel's `PRO.PRC.GLM` always did,
  instead of the canonical link (inverse, inverse squared, `power(1 - p)`);
  the Gaussian, Poisson, negative binomial and binomial keep theirs. This
  holds for every model that takes a family and a link (`Glm`, `Gam`,
  `ElasticNet`, `BayesGlm`, `DoubleGlm`, the networks' `scale="link"`).
  R's `glm()` and statsmodels default to the canonical link, so give
  `link` when porting such a model (`Family::default_link`; #835, #852).
- Pricing's payment-pattern interpolation `"log-linear"` is now
  `"log_linear_unpaid"` in Python and R (`Interpolation::LogLinearUnpaid`
  in Rust): the unpaid share falls geometrically, a different curve from
  the reserving patterns' log-linear reading of the development factors,
  which keeps its name. The old name is an error that gives the new one
  (#839, #852).
- Pricing's monthly earned pattern (`MonthlyPatterns::from_annual` and
  `from_paid`; Python `monthly_patterns`, R `cashflow_patterns_from_annual()`)
  earns a month's premium as written evenly through the month, the
  reserving crate's `UnderwritingBasis` convention, instead of at its
  start: half of a year's even writing is earned by its end (was 54.2%),
  and the accident-date route pays a little later (6.5% by month 12 on the
  sample submission, was 7.3%). `written_timing="at_start"`
  (`WrittenTiming::AtStart`) keeps the old rule for a contract written on
  its inception date. Rust callers pass the new argument (#839, #852).

### Aggregate and reinsurance

- The parity references against `aggregate` are regenerated with
  `aggregate` 2.1.0 and every script pins it; no prospicio result changes.
  The values that moved are fixes in `aggregate` toward prospicio's: the
  skewness it quotes for a layer, `PricingBounds` at `p -> 1` and below the
  top atom, and the lower envelope of `Bounds`. The tolerances on layer
  skewness are now 1e-8. The P&L ledger's annual aggregate deductible and
  limit on an occurrence cover are checked against `aggregate` 2.1.0 to
  1e-12 (#768, #811).
- A disappearing deductible on a layer, `aggregate` 2.1.0's `y xs d1 to d2
  disappearing` (`Layer::disappearing`; Python `Layer.with_disappearing`, R
  `with_disappearing()`), on events and on the grid, saved in the tower's
  JSON (format version 10), and the exact first three moments of one
  occurrence's recovery under an ordinary, franchise or disappearing
  deductible (`Layer::occurrence_moments`; Python and R
  `occurrence_moments`), at parity with `aggregate` 2.1.0's analytic
  severity moments (#772, #816).
- Event loss tables of several units that share events, `aggregate`
  2.1.0's `elt unit A [...] elt unit B [...]`: `UnitEventLossTables` with
  the portfolio's table rolled up by event and each unit's own table, and
  `EventLossTable::severity_moments`; Python `UnitEventLossTables` and
  `EventLossTable.severity_moments`, R `unit_event_loss_tables()` and
  `elt_severity_moments()` (#777, #819).
- `aggregate` 2.1.0's lattice rule for a discrete severity's bucket:
  `dyadic_lattice_step` (the dyadic step the atoms lie on),
  `lattice_candidates` (the buckets tried for it) and `lattice_bucket` (the
  first that holds the extent within `2^log2` points, or a coarser one with
  a warning naming the `log2` needed); in Python and R (#776, #818).
- The occurrence PML and OEP of a program's ceded or net loss, as
  `aggregate` 2.1.0's `oep` on an `occurrence ceded to` or `net of` clause,
  for any claim count: `pml::program_occurrence_pml`,
  `program_occurrence_exceedance` and `Tower::occurrence_ceded` (the
  program's ceded loss of one occurrence, annual terms left out); Python
  `occurrence_pml(..., tower=, view=)` and `occurrence_exceedance(...,
  tower=, view=)`, R the same arguments (#773, #817).
- A validation verdict on a compound distribution on a grid, `aggregate`
  2.1.0's `valid` and `Validation.passes`: `validate_grid` with
  `Validation` (`passes`, the failures by `aggregate`'s names `SEV_MEAN` to
  `AGG_SKEW`, `ALIASING` and `DEFECTIVE`, the six moment terms, the
  convolution residual and the mass beyond the grid); Python
  `validate_grid` and `Validation`, R `validate_grid()` (#778, #820).
- `read_ylt(day = , hour = )` takes its rule from one Rust function,
  `ylt::day_hour_times` (Python `prospicio.aggregate.day_hour_times`, R
  `day_hour_times()`), so Python and R check the same way (#838, #866): a day or
  hour that is missing or not a number is an error naming the row in both
  (R's `which()` used to drop it and Python's `float()` failed without the
  row; the user's decision of 2026-11-11).
- `YearLossTable::new` (Python `read_ylt`, R `read_ylt()`) refuses a year
  column whose largest year is above 2^24 and above 1,000 times the row
  count, such as trial ids read as years (#832, #852).
- The GIL is released during `EventLossTable.simulate`, `Hawkes.simulate`,
  `EventSet.grouped`, `eventual_ruin`, `wiener_hopf`,
  `Portfolio.price`, `Portfolio.calibrate`, `price_with_reinstatements`,
  `TowerQuote.technical` and `Tower.deal_ledger`, and in `worst_var` and
  `mars`, so other Python threads run while they compute (#847, #852).
- `Tower::from_json` refuses a document with `format_version` 0, as the
  model artifacts already did; no writer produces one (#840, #852).

### Distributions and probability

- The Tsallis distortion of order `alpha`, the Beta(alpha, 1) mixture of
  TVaRs, priced at the mean plus the cumulative residual Tsallis entropy
  (`Distortion::tsallis`; Python `Distortion.tsallis`, R
  `distortion("tsallis", alpha)`, Excel `"tsallis"`), at parity with
  `aggregate` 2.1.0 (#769, #812).
- The Gini index of every distortion, `2 * integral(g) - 1`, and the member
  of a one-parameter family with a given index (`Distortion::gini`,
  `Distortion::from_gini`; Python `.gini` and `Distortion.from_gini`, R
  `@gini` and `distortion_from_gini()`), at parity with `aggregate`
  2.1.0 (#770, #812).
- A set of distortion families calibrated to one premium, with
  `aggregate` 2.1.0's extended set that adds Tsallis
  (`distortion::calibrate_all`, `Family::EXTENDED`; Python and R
  `calibrate_distortions(..., extended=)`, Excel
  `PRO.CAP.DISTORTION.CALIBRATE` with `families` `"extended"`) (#771, #812).
- A Spearman target of 1 between two groups is accepted by
  `PredictiveDistribution::reorder_groups_with` (Python and R through the
  same call) and gives near-comonotone group totals. Before, only the
  diagonal's 1 stayed 1 in `CorrelationKind::Spearman`'s conversion and an
  off-diagonal 1 made the matrix singular, which was refused. Reserving's
  rank-correlated segments already accepted it and now use the same
  conversion (#843, #888).
- Tweedie parameter conversions, as `aggregate` 2.1.0's
  `TweedieConversion`: a Tweedie from its power, mean and coefficient of
  variation (`Tweedie::from_cv`), from its mean, coefficient of variation
  and dispersion (`from_cv_dispersion`, the power then follows) and from a
  Poisson count with a gamma severity's mean and coefficient of variation
  (`from_compound`), with the accessors `cv`, `severity_mean`,
  `severity_cv` and `p0`; Python `Tweedie.from_cv`, `.cv` and the others,
  R `tweedie_from_cv()`, `tweedie_from_cv_dispersion()`,
  `tweedie_from_compound()` and `@cv` (#775, #813).
- The fit-curves table: `fit_curves` sets every fitted family's survival
  conditional on a threshold beside the plotting positions
  `(n - i + 0.5) / n`, the families in AIC order, thinned to numpy's rows;
  `compare_fits` and `rank_by_aic` fit and rank any families, refusing a
  comparison whose likelihoods condition on different thresholds. Python
  `prospicio.distributions.fit_curves` and R `fit_curves()` (#804, #867).
- The KS p-value of a severity fit by the parametric bootstrap
  (`severity_fit::ks_bootstrap`, Python and R `ks_bootstrap`): samples
  drawn from the fit under the data's reporting thresholds, bounds from
  above and policy limits, each refitted, so the p-value accounts for the
  fitted parameters, which `goodness_of_fit`'s classical `ks_p_value` does
  not. Reproducible by seed on any number of threads (#876).
- The classical two-sided Kolmogorov-Smirnov p-value
  (`prospicio_math::kolmogorov::kolmogorov_sf`, matching SciPy's `kstwo`)
  on every goodness of fit (`GoodnessOfFit::ks_p_value`), and the tail
  mean and CV of a severity above a threshold (`tail_moments`); Python and
  R `goodness_of_fit` return `ks_p_value`, `tail_mean` and `tail_cv` (#805, #872).
- The loglogistic and exponential in `fit_severity`, and the single
  Pareto and Riegel's generalized Pareto fitted from a threshold `t`
  through `fit_severity_with_threshold`, scored on the same likelihood as
  the body families so that all nine rank by AIC (`t` is not counted); an
  `Exponential` distribution with exact layer moments, saved as JSON; the
  log-likelihood, AIC and BIC of any Pareto, piecewise Pareto or
  generalized Pareto fit (`fit_statistics`); Python
  `fit_severity(..., t=)`, `SeverityFit.threshold` and `Exponential`, R
  `severity_fit(..., t =)` and `exponential_distribution()` (#800, #862).
- The `risk::*_sorted` value-at-risk and TVaR functions return an error on
  an empty slice instead of panicking (#832, #852).
- `Dist::from_json` refuses `format_version` 0, as the model artifacts
  already did (#840, #852).
- `PredictiveDistribution`'s Arrow IPC (the `arrow` feature) is on arrow 60
  (was 59); the file format is unchanged (#829, #852).
- A body severity fit that runs to a boundary of its family stops there:
  the simplex runs in rounds and stops when one no longer improves the
  likelihood. The gamma fitted to losses above a high threshold took 5.2
  seconds and now takes under 0.1; fits that converged before are
  unchanged. `ks_bootstrap` refits each replicate from the data's
  estimate, several times faster (#883).

### Reserving

- The tables of `HierarchicalBf`'s fit and one-year view come from the
  Rust core (`HierarchicalBfFit::totals`, and `to_long` and `totals` on its
  one-year view), the same columns in Python's `to_frame` and
  `totals_frame` and R's `as.data.frame()` as before; the one-year view's
  claims development result moments are now computed as every other
  model's (#838, #869).
- `Triangle::stack`: one-segment triangles stacked as the segments of one
  triangle under a key, the stacking `HierarchicalBf` takes from a dict of
  triangles in Python and a named list in R, now one function in Rust that
  both bindings call (#838, #865). A value column named as the key is an error in
  both languages (Python accepted it before); the messages name the program
  as `program "a" has no column "missing"` in both.
- `HierarchicalBf`'s one-year view refits with a warm-started light refit
  by default (no pilot run, the sampler scaled by the opening posterior, 4
  chains of 150 warm-up and 250 kept draws), within 0.004 sd of full
  refits in the total on the reference panel (and 0.042 sd of each
  program's own) at about a tenth of their cost; `BayesOneYear::light_refit` sets another, and a refit mode chosen
  keeps the fit's own sampler as for `Compartmental`. Python
  `HierarchicalBf.one_year(light_refit=)` (its `refit` now defaults to
  `None`, still moment matching then refitting) and R
  `bayes_hierarchical_bf_one_year(light_refit =)`. A panel whose programs
  stop at different ages now warns, naming the programs whose next diagonal
  falls at ages they never observed (`BayesOneYearFit::warnings`; Python
  `UserWarning` and `warnings`, R `warning()` and `warnings`) (#762, #821).
- `Triangle::from_long` (and every reader built on it) refuses a long
  table whose origins and ages span a grid of more than 2^24 cells in a
  segment and more than 1,000 cells a row, as one origin far from the
  others (a mistyped `9020-01` among monthly origins) does, with the new
  `Error::TooLarge` naming the first and last origin and age, instead of
  trying to allocate tens of gigabytes; many sparse segments over the same
  periods are not affected (#832, #852).
  Rust: `prospicio_reserving::Error` has a new variant, so an exhaustive
  `match` on it needs an arm.
- The `io` feature reads Excel files with calamine 0.38 (was 0.35), which
  fixes its CFB/OLE2 parser's panics and unbounded allocations on a
  malformed legacy `.xls`, and quick-xml's and zip's advisories; the seven
  ignores in `deny.toml` are gone (#829, #852).

### Bindings

- The zero-inflated and hurdle count part's names come from one table,
  `CountDistribution::NAMES` with `from_name` in `prospicio-glm`, which
  Python, R and Excel read; an unknown name's error reads the same in all
  three, `count must be "poisson", "negative_binomial" or "negbin", got
  "binomial"` (R's argument is `dist`) (#834, #875).
- A distortion's names come from one table, `DistortionKind::NAMES` with
  `from_name` and `name` in `prospicio_prob::distortion` (and
  `Family::kind`), which Python, R and Excel read: R's `distortion()` now
  takes `aggregate`'s short names (`"ph"`, `"dual"`, `"exp"`, `"clin"`,
  `"cll"`, `"ly"`, `"wtdtvar"`) as Python's calibration and Excel do, and
  an unknown family in Excel reads `family must be "ccoc", "ph",
  "proportional_hazard", ..., got "nope"` (#834, #912).
- The GLM family and link names come from one table each,
  `FamilyKind::NAMES` and `LinkKind::NAMES` with `from_name` and `name` in
  `prospicio-models` (and `Family::kind`, `Link::kind`), which Python, R and
  Excel read: Python and R now take Excel's `"normal"` and `"negbin"`, and
  an unknown family or link reads the same in all three, `family must be
  "gaussian", "normal", ..., got "weibull"` (Excel lists its
  `"quasipoisson"` first). The GLMM family and the two-part models' zero
  link read the same tables and keep their narrower lists; Excel's
  `PRO.PRC.GLM` names the power link as one it has no exponent for (#834, #911).
- A mixed Poisson count's mixing names come from one table,
  `MixingFamily::NAMES` with `from_name` and `name` in
  `prospicio_prob::count_families`, which Python and R read: `"ig"` is
  `"inverse_gaussian"` in both, now also in R's `bonus_malus_portfolio()`,
  Python accepts `"sichel_skewness"` as R does, and an unknown name's error
  reads the same in both, `mixing must be "gamma", "inverse_gaussian",
  "ig", ..., got "lognormal"` (#834, #910).
- A selected pattern's kind takes its names from one table
  (`PatternKind::NAMES` with `from_name` and `name` in
  `prospicio-reserving`): `ldf_kind` in Python and R, the benchmark curve's
  `kind` and Excel's `kind` accept the same spellings, and an unknown name's
  error lists them the same way in all three (#834, #880).
- Mack's and the Munich chain ladder's sigma interpolation and the
  paid-incurred chain's variance extrapolation take their names from one
  table each (`SigmaInterpolation::NAMES`, `VarianceExtrapolation::NAMES`
  with `from_name` and `name` in `prospicio-reserving`); an unknown name's
  error reads the same in Python, R and Excel (#834, #878).
- One vocabulary for option names in Python, R and Excel (#834, step 1, #860).
  Each front end now accepts every spelling another one did: `negbin` and
  `negative_binomial` for the zero-inflated and hurdle count part;
  `log-linear`, `loglinear` and `log_linear` for Mack's and the Munich
  chain ladder's sigma, the paid-incurred chain's variance extrapolation
  and Excel's tail; a grain as `M`, `Q`, `S` or `Y` or as `month`,
  `quarter`, `semiannual` or `year`, in any case; the mixing alias `ig`
  in R; a selected pattern's kind as `percent`, `percent developed`,
  `age-to-age` or `age-to-ultimate` in Python and R. Distortion families
  have one parser, `Family::from_name` in `prospicio-prob`, which all three
  call: short or long names, in any case, with spaces or hyphens. R keeps
  `match.arg()`'s partial matching (`"vol"` for `"volume"`), which Python
  and Excel do not offer; nothing that was accepted before is refused.
- Three R functions now call the Rust core instead of recomputing it
  (#838, #864): `limited_fluctuation_credibility()` gives 0 for a `NaN` count,
  as Python does (it gave `NaN`); `worst_var()` takes its quantiles from
  the core, with its checks on `p` (in `(0, 1)`) and `n` (positive); and
  `predict()` on a `hachemeister_fit` is the core's prediction.
  `random_search(seed = )` no longer changes the caller's random state.
  `partial_credibility()` in `prospicio_pricing::credibility` is the square
  root rule on its own.

### Pricing

- Trend factors to a treaty period from a calendar-year rate schedule:
  `ScheduleTrend` over a `RateSchedule` in `prospicio_pricing::ratemaking`,
  losses or premium, risks attaching or losses occurring, an incomplete
  latest year, a calendar year not in the schedule at the latest year's
  rate; Python `schedule_trend`, R `schedule_trend()` (#801, #855).
- The running premium-weighted loss ratio, `cumulative_loss_ratio` in
  Rust, Python and R (#806, #855).
- `DevelopmentPattern::from_history` sums the claims in the order each
  first appears instead of a hash map's order, so its factors, and the
  IBNER and burning cost built on them, are the same to the bit on every
  run; a result may move once in its last bit (#830, #852).

### Excel

- `PRO.PRC.TREND.FACTORS` (trend factors by a calendar-year rate
  schedule), `PRO.PRC.LR.CUMULATIVE` (the running premium-weighted loss
  ratio) and `PRO.REVERSE` (a row reversed into a column, padded or cut
  to a length) (#803, #806, #855).
- `PRO.SEV.FIT` fits the loglogistic and exponential, gives the Pareto
  families' log-likelihood, AIC and BIC, and with a `t` its `"compare"`
  adds the Pareto and Riegel's generalized Pareto and ranks all nine
  families by AIC; a range of names in `family` restricts the comparison.
  The severity functions take `"exponential"` (`p1` the mean) (#802, #863).
- `PRO.SEV.FIT(..., "curves")` spills the same table, with a tenth
  argument `points` (#804, #867).
- A function whose result would have no rows or no columns shows a
  `#PROSPICIO!` error instead of an empty array (#832, #852).
- `PRO.SEV.FIT.KS(losses, [family], [t], [thresholds], [censored],
  [weights], [upper], [limits], [replicates], [seed])`: each fitted
  family's KS distance with its classical p-value and the p-value by the
  parametric bootstrap, in `PRO.SEV.FIT(..., "compare")`'s order (#883).
- `PRO.CAP.NESTED.CDF(points, family, nodes, members)` and
  `PRO.CAP.NESTED.SIM(family, nodes, members, [sims], [seed])`: nested
  Archimedean copulas (Clayton or Gumbel) on a sheet, the tree as a table
  of nodes (name, parent, theta) and the node each dimension joins; the
  simulation runs asynchronously and draws what Python's
  `NestedArchimedeanCopula.sample` draws at the same seed (#885).

### Guides

- Every guide that compares numbers now shows them as figures and formatted
  tables on both docs sites: fitted distributions over the data, exceedance
  curves, distortion functions, allocations by unit, development factors,
  residuals and reserve distributions, drawn from the values each guide
  computes, in the light and dark modes. 37 guides and their R twins (#808, #809).
- The guides show their tables of numbers as formatted tables (great_tables
  in Python, gt in R) in place of printed text: about 600 tables in the 38
  executed guides and their R twins, every cell still checked by the guide
  tests. The prose is about a fifth shorter (#810).

### Models

- `prospicio_bayes::elpd::psis` (and so `loo` and every Bayesian one-year
  view) no longer returns a NaN Pareto k. A tail it cannot fit, because a
  quarter or more of its exceedances are 0 (log ratios so far below the
  largest that `exp` underflows, or ties at the cutoff), now gets an
  infinite k and the raw weights, as a tail too short to fit already did.
  Before, the NaN k also set every tail weight to the largest one. In the
  one-year views those simulations are now moment-matched before they are
  refitted (#782, #814).
- `loo_pit` breaks ties with stream `u64::MAX` of its seed
  (`prospicio_bayes::ppc::TIE_STREAM`) instead of stream 0, which
  `BayesGlmFit::replicate` also gave its first draw; a seeded LOO-PIT of
  counts with ties changes once (#831, #852).
- `OnnxModel` returns an error quoting the parser's reason, not a Python
  `PanicException`, for an ONNX file on which its parser panics, and refuses a constant whose data does
  not fill its declared shape, which was read padded with zeros (#832, #852).
- R's `booster_fit(dispersion_model = TRUE)` no longer gives the dispersion
  booster the mean's `monotone` and `interaction_constraints`, as Python's
  never did: they describe the mean, and the dispersion often moves the
  other way. R dispersion models fitted with constraints change (#833, #852).
- Both boosting adapters draw their bootstrap rows and the dispersion
  model's folds from the Rust resampler (the new `bootstrap_rows`, and
  `k_fold`), so one seed gives the same rows and folds in Python and R. The
  bootstrap refits and dispersion models of both languages change once
  (#833, #852).

## 0.0.9 (2026-11-08)

### Breaking changes

- Excel: every function's name now carries its group, `PRO.RES.` for
  reserving, `PRO.PRC.` for pricing and `PRO.CAP.` for capital
  (`PRO.MACK` is `PRO.RES.MACK`, `PRO.ILF` is `PRO.PRC.ILF`,
  `PRO.AGG.STATS` is `PRO.CAP.AGG.STATS`), and the old names are gone: a
  formula with one shows `#NAME?`. Severities, EVT tails, triangle
  helpers, `PRO.VERSION` and `PRO.YEARFRACTION` keep their names.
  `docs/design/xll.md` decision 47 lists every old and new name (#746,
  #747).
- Rust: `prospicio_reserving::Compartmental` has the public field
  `development_levels: DevelopmentLevels`, so a struct literal of
  `Compartmental` needs it; build one with `Compartmental::model_1` or
  `Compartmental::model_2` and set the field, or add
  `development_levels: DevelopmentLevels::PerAge` to the literal (#763).

### Reserving

- `Compartmental` on quarterly or monthly data: model 2's development levels can be one for each development year instead of one for each age (`DevelopmentLevels::ByYear`; Python and R `development_levels="by_year"`), with one level for each age as the default and unchanged, and the prior predictive draws the same levels (R `compartmental_prior_predictive(development_levels =)`); a fit with cumulative paid on cells finer than a year warns, in the backtest's fits too, as a prompt to check the residuals and not as a failed diagnostic; the help covers the rate priors, seasonality, what a sub-annual fit promises and earned exposure. Fixes the one-year view of a model with grouped development effects, which indexed them by age (#759, #763).
- `HierarchicalBf.one_year()` (R `bayes_hierarchical_bf_one_year()`, Rust
  `HierarchicalBf::one_year`): the claims development result over the coming
  year of every program and origin at once, as one joint distribution with
  dimensions `program` and `origin`, by Pareto smoothed importance sampling
  with moment matching and NUTS refits of the whole panel. A program's next
  diagonal moves the others' closing reserves, so it is one view and not one
  per program. On the reference panel every simulation needs a refit, so it
  runs at most 2,000 simulations by default (#599, #758).
- `HierarchicalBf` (R `bayes_hierarchical_bf()`): a Bornhuetter-Ferguson over
  several programs, one segment of a triangle each, or named triangles in
  Python and R. An industry hyperprior anchors the loss ratio, programs are
  shrunk towards it by a sampled spread, the development pattern is
  partially pooled and the ODP scale is pooled per unit of premium. The fit
  gives each program's reserves, loss ratio and shrinkage, the
  hyperparameters' posterior and one joint distribution of all reserves
  (#599, #757).

### Pricing

- `monthly_patterns(..., accident_period="year")` (R
  `cashflow_patterns_from_annual(..., accident_period = "year")`) reads an
  accident-year, quarter or month payment pattern from the start of its
  period and converts it to the deal's underwriting year with the deal's
  own writing and policy term, with `reading=` as on `UnderwritingBasis`;
  `MonthlyPatterns::from_paid` takes such a converted paid pattern in Rust
  (#722, #745).

### Models

- Tabular networks with learned embeddings of rating factors and several
  claim heads on a shared body: `prospicio_nn::TabularNet` with `Head`,
  `Target` and `TabularNetFit` (`embeddings`, `embedding_design`, the
  `risk_rs.tabular_net_fit` artifact); one head without embeddings is
  `Cann` bit for bit. Python `TabularNet`, `Head`, `TabularNetFit`, R
  `tabular_net_fit()`, `net_head()`, `network_embeddings()`,
  `embedding_columns()` (#577, #749).

### Guides

- The Python and R docs sites share one look (the Jost face, a cool grey
  ground, a cobalt accent, light and dark modes), the guides' tables wrap
  to the text column instead of scrolling sideways, the R site has a home
  page, and the landing page shows the RAA triangle and the same Mack call
  in Python, R and Rust (#792).
- `docs/guides/reserving-industry-prior.md` and its R twin: an industry prior from a Schedule P line fetched at run time, fitted to a thin program and tested on every company of four lines held out in turn (#730).
- `examples/ils_deal_analysis.ipynb` and its R twin build the prior with `IndustryPrior` from synthetic peer triangles in place of the credibility estimate, draw the 2026 loss ratio with `new_year` in place of a lognormal, and pay each simulation on its own pattern (#730).
- The landing page is plainer and says where the name comes from (Latin,
  "I look ahead") and how that is the actuary's work; the Python and R
  sites link back to it, and the Python site has a button that hides the
  left navigation. The guides' `no-run` code blocks render as code on the
  Python site (they showed as paragraphs), and the definitions that opened
  seven guides moved to an appendix at the end (#797).
- Guides can run on the Python and R docs sites and show figures and
  formatted tables (matplotlib and great_tables, ggplot2 and gt) that follow
  the light and dark modes.
  The claim-size guide (Bahnemann) is the first: observed claims by band
  against the fitted gamma and lognormal, the ground-up and recorded claims
  against the fits with and without the deductible and limit, and the
  expected counts of Ex 2.11 as a table (#798).

### Excel

- The bootstraps (`PRO.RES.ODP`, `PRO.RES.MACK.BOOT` and their `.SIMS` and
  `.CDR`), the Bayesian fits (`PRO.RES.BAYES.ODP`, `PRO.RES.BAYES.BF`) and
  `PRO.CAP.COPULA.SIM` run in the background as Excel asynchronous
  functions: their cell shows `#GETTING_DATA` until the result arrives,
  and Excel stays usable. Cells with the same inputs share one run, and
  the last 32 results are kept, so a recalculation that changes none of a
  function's inputs answers at once with the same numbers
  (`docs/design/xll.md` decision 48; #748).
- `PRO.RES.BAYES.BF` gives a new year's loss ratio and ultimate
  (`output` `"new_year"`, `new_premium`) and takes a prior on the
  development pattern (`pattern_mean`, `pattern_sd`), and
  `PRO.RES.INDUSTRY.PRIOR` builds the industry prior from several
  companies' triangles (`docs/design/xll.md` decision 54; #742).
- The methods on claim counts: `PRO.RES.FREQSEV` and
  `PRO.RES.FREQSEV.TRENDED` (frequency-severity, Friedland's approaches #1
  and #2), `PRO.RES.DISPOSAL` (the disposal rate method),
  `PRO.RES.CASE.OS` (case outstanding development) and
  `PRO.RES.TREND.BY.AGE`; and the Berquist-Sherman adjustments
  `PRO.RES.BS.CASE`, `PRO.RES.BS.SETTLEMENT` and `PRO.RES.BS`, which give
  the adjusted triangles (`docs/design/xll.md` decision 52; #742).
- `PRO.RES.CURVE` and `PRO.RES.CURVE.STATS`: development curves fitted
  over every age (exponential, inverse power, Hoerl, Sherman, and Clark's
  log-logistic and Weibull), with fit statistics to choose a shape; the
  fitted factors and tail go on to `PRO.RES.CL` as `selected` and `tail`
  (`docs/design/xll.md` decision 50; #742).
- `PRO.RES.CY.TEST` and `PRO.RES.DEVCOR.TEST` run Mack's tests for
  calendar-year effects and correlated development factors, and
  `PRO.RES.BACKTEST` scores GLM reserving models on held-out calendar
  diagonals (`docs/design/xll.md` decision 57; #742).
- `PRO.RES.EXCESS.PATTERN` and `PRO.RES.EXCESS.SHAPE` derive an excess
  layer's development from a ground-up triangle, by the scale shift on
  an ultimate severity or by Pinto and Gogol's Pareto shape drift, and
  `PRO.RES.BENCHMARK.CURVE` fits a log-logistic or Weibull curve to a
  benchmark pattern (`docs/design/xll.md` decision 58; #742).
- `PRO.RES.DEV.EXHIBIT`: Friedland's development exhibit (six averages of
  the link ratios, the selected factors, CDF and percent developed), and
  `PRO.RES.SELECT`: the selected ultimate per origin as a weighting of
  several methods' ultimates, by origin or by age, with IBNR and unpaid
  (`docs/design/xll.md` decision 51; #742).
- `PRO.RES.RATIO`: Friedland's ratio approach for salvage and subrogation
  and ALAE (the ratio to paid claims developed by factors or by
  differences and applied to ultimate claims), and `PRO.RES.ULAE`: unpaid
  ULAE by the classical technique, Kittel's refinement or Conger and
  Nolibos' generalized approach (`docs/design/xll.md` decision 53; #742).
- Each group of functions is a category of its own in Insert Function
  ("Prospicio - Reserving", "- Pricing", "- Capital", "- Common") (#746).
- The add-in is built with link-time optimization: 14.0 MB in place of
  16.3 MB (#746).
- `PRO.RES.MUNICH` and `PRO.RES.MUNICH.PARAMS`: the Munich chain ladder on
  a paid and an incurred triangle, and `PRO.RES.PIC` and
  `PRO.RES.PIC.PARAMS`: Merz and Wüthrich's paid-incurred chain, each at
  parity with R ChainLadder (and chainladder-python for Munich). Every
  `tail` argument also takes `"log-linear"`, R's `tail = TRUE`
  (`docs/design/xll.md` decision 49; #742).
- `PRO.PRC.COUNTS` and `PRO.PRC.COUNTS.PREDICT` fit zero-inflated and
  hurdle Poisson or negative binomial models to a table (with Vuong's
  test against the plain GLM), and `PRO.PRC.QUANTREG` and
  `PRO.PRC.QUANTREG.PREDICT` linear quantile and expectile regression at
  one or more tau (`docs/design/xll.md` decision 55; #742).

## 0.0.8 (2026-11-04)

### Breaking changes

- Rust: `prospicio_reserving::CurveShape` has the variants `Hoerl`,
  `Sherman` and `Growth(GrowthCurve)`, and `prospicio_reserving::Error` the
  variant `DevelopmentCurve`, so an exhaustive `match` on either needs an
  arm for each; with the data-carrying `Growth` variant, `CurveShape`'s
  variants no longer have defined discriminants, so a `CurveShape as i32`
  cast no longer compiles (#556, #729).
- Rust: `prospicio_reserving::Error` has the variant `Counts`, so an exhaustive `match` on it needs an arm for it (#554, #555, #739).
- Rust: `prospicio_reserving::Error` has the variant `Exhibit`, so an
  exhaustive `match` on it needs an arm for it (#557, #735).
- Rust: `prospicio_reserving::Error` has the variant `IndustryPrior`, so
  an exhaustive `match` on it needs an arm for it (#604, #732).
- Rust: `prospicio_reserving::Error` has a new variant `Munich`, so an
  exhaustive `match` on it needs an arm (#559, #731).
- Rust: `prospicio_reserving::Error` has the variant `PaidIncurred`, so an
  exhaustive `match` on it needs an arm for it (#560, #734).
- Rust: a setting a reserving method does not support is `prospicio_reserving::Error::NotSupported` in every method, no longer `Error::Bootstrap`, `Error::Bayes` or `Error::ClaimsDevelopment` (Merz and Wuthrich's closed form with another `alpha`, a tail, a fully selected sparse age or link ratio exclusions; the bootstraps with a sparse age or a one-year tail or pattern that conflicts with the re-reserving method's; `Synchronized` Bayesian segments; `Compartmental` with one response under free rates, its outstanding table under `Fitted::PaidOnly` and the backtest of a response it does not fit), and the messages read "{setting} is not supported by {method}: {reason}". `Compartmental`'s bound on the `k_p` prior under `Fitted::IncurredOnly` is `Error::InvalidSetting`. `Error` has the variant `NotYetBuilt`, so an exhaustive `match` needs an arm for it (#580, #725).
- Python: these errors raise `prospicio.NotSupportedError`, a subclass of `ValueError`, and `Compartmental(priors, fitted="paid_only")` (or `"incurred_only"`) under free rates raises when it is built, not when it is fitted. R: they signal an error of class `prospicio_not_supported`, and the compartmental functions refuse those settings before reading the triangle (#580, #725).
- Excel: `PRO.NPV`, `PRO.IRR` and `PRO.MOIC` are removed. They duplicated
  Excel's `NPV`, `XNPV`, `IRR` and `XIRR`, or a one-line formula
  (`1 + released / (funded + opening)`); `PRO.CASHFLOW` still reports each
  simulation's IRR, NPV and MOIC (`docs/design/xll.md` decision 46; #723).

### Reserving

- A new underwriting year's loss ratio from the Bayesian models:
  `BayesBfNormalisedFit::new_year` and `MeyersFit::new_year` (with
  `new_year_with_level` and `NewOriginLevel`) return a `NewYear` with the
  loss ratio, the ultimate and each simulation's development pattern, for
  pricing a year not yet written; Python `fit.new_year`, R
  `bayes_new_year()` (#598, #728).
- Development curves fitted over every age (#556, #729): `DevelopmentCurve`
  fits the exponential, inverse power, Hoerl, Sherman or a log-logistic or
  Weibull growth curve to a triangle's estimated factors, keeps the
  observed factors before `keep_observed_until`, and gives the fitted
  factors as a selected pattern (`pattern()`, Python `selected()`, R
  `development_curve_selected()`) with the curve's tail (`tail()`), the
  residuals, the sum of squares, R-squared and adjusted R-squared;
  `compare` fits several shapes to the same factors. Python
  `DevelopmentCurve(shape=...)`, R `development_curve()` and
  `development_curve_compare()`. `TailCurve` (R `tail_curve()`) takes
  every shape. Matches R's `lm` and `nls` on RAA and GenIns.
- Methods on claim counts from Friedland's chapters 11 to 13 (#554, #555, #739): `FrequencySeverity` (approaches 1 and 2), `Disposal`, `CaseOutstanding` and `case_development_factor`, and the Berquist-Sherman adjustments `CaseAdequacy`, `SettlementRate` and `BerquistSherman`, which return a triangle for any method to project; at parity with the printed exhibits, GL Insurer's disposal among them, and chainladder-python's `BerquistSherman`. In Python (`case_adequacy_adjust`, `settlement_rate_adjust`, `berquist_sherman_adjust`, `prospicio.reserving.FrequencySeverity`, `Disposal`, `CaseOutstanding`) and R (`case_adequacy_adjust()`, `settlement_rate_adjust()`, `berquist_sherman_adjust()`, `frequency_severity()`, `disposal_method()`, `case_outstanding()`).
- Friedland's exhibits and a weighted selection of ultimates
  (`docs/design/reserving-v02.md`, decision 34): `DevelopmentExhibit` (link
  ratios, Friedland's six averages, selected factors, factors to ultimate
  and percents developed), `UltimateExhibit` (each method's ultimate, IBNR
  and unpaid beside the claims to date) and `UltimateExhibit::select` with
  `MethodWeights` by origin, by age or one method, each origin's weights
  summing to 1; Friedland's chapter 7 and 15 exhibits to the printed digits
  and chainladder-python's `VotingChainladder` on GenIns. Python
  `DevelopmentExhibit`, `UltimateExhibit`, `SelectedUltimates` and
  `select_ultimates`; R `development_exhibit()`, `ultimate_exhibit()` and
  `select_ultimates()` (#557, #735).
- Salvage and subrogation, ALAE and ULAE: the ratio of two columns developed
  to ultimate, multiplicatively or additively, with a selected ratio per
  origin, and unpaid ULAE by the classical technique, Kittel's refinement and
  Conger and Nolibos' generalized approach, at parity with Friedland's
  chapters 14, 16 and 17 (`RatioDevelopment`, `Ulae`; Python
  `RatioDevelopment`, `ulae_classical`, `ulae_kittel`, `ulae_conger_nolibos`;
  R `ratio_development()`, `ulae_estimate()`;
  `docs/design/reserving-v02.md` decision 37; #558, #740).
- An industry prior for the normalised Bayesian Bornhuetter-Ferguson from
  other companies' triangles (`reserving-bayes.md` decision 29):
  `IndustryPrior::from_triangles` (one triangle and premium vector per
  company) and `from_segments` (one triangle with a segment per company)
  estimate the mean ultimate loss ratio, its spread between companies
  (`common_cv`) and within a company (`cv`), the chain ladder's ODP
  process part, and a pattern prior (`PatternPrior`, the mean and sd over
  companies of each company's log share ratios), with a `PriorReport` and
  a warning below 10 companies; `at_age` cuts the prior to a younger
  triangle with a tail factor; `to_bf_normalised_settings`, `fit` and
  `one_year` give and fit the `BayesBfNormalised`. No data ships with the
  library. `BayesBfNormalised::fit_with_pattern_prior` and
  `one_year_with_pattern_prior` replace the vague normal prior on each log
  share ratio by the pattern prior's; without one every result is
  unchanged. Python `IndustryPrior`, `PatternPrior` and
  `BayesBfNormalised(pattern_prior=)`; R `industry_prior()`,
  `pattern_prior()`, `industry_prior_at_age()`, `bayes_bf_industry()`,
  `bayes_bf_industry_one_year()` and `bayes_bf_normalised(pattern_prior =)`
  (#604, #732).
- `DevelopmentPatterns::monthly` (Python `fit.patterns.monthly`, R
  `monthly_pattern_draws()`) is about fifty times faster under the Weibull
  and loglogistic readings (#717, #726): the simulations are read in parallel (a
  new `parallel` feature of `prospicio-reserving`, on with `bayes` and in
  the bindings, off on the WASM path), and each simulation's curve is
  searched from the mean pattern's. 2,000 ODP bootstrap draws at 144
  months on an underwriting basis take about 0.3 s on 16 cores, from 17 s
  to 21 s (3.4 s on one thread). The monthly shares move by less than
  `1e-9` of a share, and they do not depend on the number of threads. The
  documentation says that bootstrap draws usually need
  `monotone="running_max"`.
- The Munich chain ladder (Quarg and Mack 2004): paid and incurred
  developed together, each step's factor corrected by the origin's
  paid-to-incurred residual, at parity with R ChainLadder's
  `MunichChainLadder` and chainladder-python's `MunichAdjustment`, with
  tails and over segments (`MunichChainLadder`, `MunichFit`; Python
  `MunichChainLadder`, R `munich_chain_ladder()`;
  `docs/design/reserving-v02.md` decision 33; #559, #731).
- Merz and Wüthrich's paid-incurred chain: `PaidIncurredChain` in Rust
  and Python and `paid_incurred_chain()` in R fit the paid and the
  incurred triangle in one log-normal Bayesian model with a closed-form
  posterior, with each origin's ultimate, reserve, incurred weight and
  standard error. `convention = "r_chainladder"` reproduces R
  ChainLadder's `PaidIncurredChain`, which leaves out part of the
  posterior (`docs/design/reserving-v02.md` decision 32; #560, #734).
- One error for a setting a method does not support (#580, #725): `Error::NotSupported` with `Error::is_not_supported()`, `Compartmental::check_supported()`, Python `prospicio.NotSupportedError` and the R condition class `prospicio_not_supported`, so a caller can catch the case in one place.

### Models

- Zero-inflated and hurdle Poisson and negative binomial models
  (`prospicio_glm::zero::ZeroInflated`, `Hurdle`, `TwoPartFit`) with the
  probability of each count, joint draws and Vuong's test (`vuong`,
  `count_log_likelihoods`), matching pscl 1.5.9's `zeroinfl` and `hurdle`
  maximised to the end; Python `ZeroInflated`, `Hurdle`, R
  `zeroinfl_fit(y ~ x | z)`, `hurdle_fit()`, `vuong_test()` (#548, #727).
- Linear quantile regression (`prospicio_glm::quantile::QuantileRegression`)
  with Powell's kernel and paired bootstrap standard errors, several `tau`
  at once with rearrangement, and expectile regression
  (`ExpectileRegression`), penalised or not, with sandwich standard
  errors, matching quantreg 5.97's `rq(method = "br")` and `summary.rq(se
  = "ker")` and expectreg 0.54's `expectreg.ls`; Python
  `QuantileRegression`, `ExpectileRegression`, R `quantreg_fit()`,
  `expectreg_fit()` (#550, #727).
- ICE curves (`ice`), accumulated local effects (`ale`, as ALEPlot's,
  numeric and categorical) and SHAP values (`shap_values`, exact or by
  permutation sampling, additive, matching shap's exact `KernelExplainer`),
  and tree SHAP on the boosters from the engines' own contributions
  (`BoosterFit.contributions`); in Python and R (`ice()`, `ale()`,
  `shap_values()`, `booster_contributions()`) (#547, #727).

### Examples

- `ils_deal_analysis` and its R twin use the fixes of the closed workaround issues: `monthly_patterns`
  (#601), which also corrects an earned pattern that fell after month 24 and held the flat
  structure's median IRR at 18% where it is 40% (2,000 simulations), `loss_ratio_draws` (#602)
  and `deal_ave` on an illustrative actual paid (#603); its workaround table gives each row's
  status, with #600 kept on purpose and #605 done by `submission-schema`. The paid pattern's
  basis is #722.
- The `submission-schema` guide pays each bootstrap simulation on its own drawn pattern, read month
  by month on an underwriting basis (`boot.patterns.monthly(..., basis=UnderwritingBasis())` and
  `terms.run(..., paid_patterns=)`), with written and earned shares on the same basis; the flat
  structure's median IRR moves from 40.5% to 41.3% and the sample tables in
  `examples/data/deal_report/` change with it (#736).

### Excel

- The add-in's README is now a manual grouped by area (reserving,
  severity and layers, exposure rating, experience rating and ratemaking,
  aggregate and treaty terms, capital), with a "Start here" table of the
  functions most work needs and each area's arguments beside its table (#723).

## 0.0.7 (2026-10-29)

### Breaking changes

- Rust: `prospicio_reserving::Error` has the variants `PatternDraws` and `File`, so an exhaustive `match` on it needs an arm for each (#600, #673, #552, #685).
- Rust: the fit structs that carry a development pattern per simulation (the ODP and Mack bootstraps, `BayesOdp`, `BayesBf` and `BayesBfNormalised`, and their segment fits) gain the public field `patterns`, and can no longer be built with a struct literal that leaves it out (#600, #673).
- Rust: `MeyersFit` and `MeyersFits` gain the public field `patterns`; code that builds either in full adds it (#678, #686).
- Rust: `CompartmentalFit` and `CompartmentalFits` gain the public field `patterns`; code that builds either in full adds it (#679, #700).
- Rust: `Layer` gains the public fields `franchise`, `nth_event` and `drop_down`; code that builds one in full adds them. A tower with a franchise, nth-event or top-and-drop layer is saved as JSON format version 9 (#591, #699).
- Rust: `Layer` gains the public field `no_claims_bonus`, and `TowerGrids` and `AnnualGrids` gain `expected_no_claims_bonus`; code that builds any of them in full adds the field. A tower with a bonus is saved as JSON format version 8 (#592, #684).
- Python `Layer.ceded`, `Layer.ceded_by_event` and `Tower.ceded`, and R `ceded()` and `ceded_by_event()`, raise on a negative or non-finite loss, where they returned the loss as ceding nothing (#593, #677).
- Rust: `Irr` gains two public fields and `IrrOptions` one (`extend`); code that builds them in full adds the fields, or uses `..IrrOptions::default()` (#670, #675).
- Rust: `prospicio_prob::PairFamily` has the variant `Student`, so an exhaustive `match` on it needs an arm for it (#568, #706).

### Reserving

- A development pattern per simulation from `Compartmental`, models 1 and
  2 (#679, #700): `patterns` (`DevelopmentPatterns`) on `CompartmentalFit` and
  `CompartmentalFits`, each simulation's expected cumulative paid of the
  ODE at each age of the square over that at its last age, for an origin
  with nothing observed at the population's rates (with each observed
  age's development effects in model 2), ending at 1 where the reserves
  end and carried through a rank correlation of segments, in Python
  (`fit.patterns`) and R (`pattern_draws()`, `monthly_pattern_draws()`).
  The reserves and cells are unchanged. The paid curve rises, so in
  models 1 and 2 (the presets) the shares never fall and `monthly`'s
  default takes them.
- A development pattern per simulation from Meyers' CRC, CSR and CAY
  (#678, #686): `patterns` (`DevelopmentPatterns`) on `MeyersFit` and
  `MeyersFits`, each simulation's `exp(beta_d g)` of the posterior draw it
  took (`g` the speed-up of the origin after the newest in CSR, 1 in CRC
  and CAY), ending at 1 at the oldest age and carried through a rank
  correlation of segments, in Python (`fit.patterns`) and R
  (`pattern_draws()`, `monthly_pattern_draws()`). The ultimates and
  reserves are unchanged. A share usually falls somewhere and often
  passes 1 (on Meyers' group 353 data), so `monthly` needs
  `Monotone::RunningMax`.
- Fixed (#709): `DevelopmentPatterns::monthly` with `Monotone::RunningMax` no longer refuses, under the default Weibull reading, a draw that the running maximum holds flat until its last step (nearly complete at its first age, as a bootstrap or Meyers draw that falls after a high first share is held). The fit of the Weibull through such a pattern runs to the edge of its parameters, and the reading now takes the curve at the edge as its prior and still gives the pattern's values exactly; a pattern that falls is still refused. A draw is also read only up to the first age its share reaches 1, with the months after it at 1, so a draw held at 1 from 48 months now needs 48 months of terms (60 on an underwriting basis) instead of 72 (84), and its monthly values under the Weibull reading change; one complete at its first age is read linearly from 0. The same Weibull reading is behind `SelectedPattern::to_underwriting_basis` and the monthly conversions of a selected pattern (Python and R under the default `reading="weibull"`), so a selected pattern that never falls but whose curve fit runs to the edge, which they refused before, now converts there too. No API change (`reserving-v02.md` decision 28 item 4; Python `DevelopmentPatterns.monthly`, R `monthly_pattern_draws()`).
- A development pattern per simulation, aligned with the reserve draws, for
  the cash-flow engine's paid patterns (#600, #673): `DevelopmentPatterns` on the
  ODP and Mack bootstraps, `BayesOdp`, `BayesBf` and `BayesBfNormalised`
  (one fit or segments, carried through a rank correlation), with
  `pattern_draws` and `monthly` (on the origin's own basis or an
  underwriting basis, a falling pattern refused or held with
  `Monotone::RunningMax`), whose rows go to the engine's `PatternDraws`.
  The reserves are unchanged.
- Triangles read from files (#552, #685): `prospicio-reserving`'s optional `io`
  feature (off by default; the `csv` and `calamine` crates) adds
  `FileLayout` (long or wide), `Triangle::from_csv` on any reader,
  `Triangle::read_csv` and `Triangle::read_excel` (`.xlsx`, `.xlsm`,
  `.xlsb`, `.xls`, `.ods`), with errors that name the line or cell and the
  column. Python `Triangle.read_csv` and `Triangle.read_excel`, and
  `prospicio.reserving.schedule_p()`, CAS Schedule P triangles by line and
  company from the `cas-schedule-p` package, with the held-out lower
  triangle on request. R `read_triangle()` and `schedule_p_triangle()`, the
  latter on the CAS loss reserve database's CSV files.

### Models

- Auto-calibration checks and repairs: `prospicio_models::calibrate` with `isotonic` (weighted pool-adjacent-violators, as scikit-learn's `IsotonicRegression`, with bounds and linear or step reading), `Recalibrated` and `Balanced` wrappers of any fitted model, `balance_correction`, `reliability` (binned mean prediction against mean response) and `murphy` (the CORP decomposition of a mean deviance into miscalibration, discrimination and uncertainty) (`models.md`, "Auto-calibration"). Python `isotonic`, `recalibrate`, `balance_correction`, `reliability`, `murphy` in `prospicio.models`; R `isotonic_fit()`, `recalibrate()`, `balance_correction()`, `reliability()`, `murphy()` (#545, #712).
- Conformal prediction intervals around any model: `prospicio_models::conformal` with `split` (absolute, Pearson or scaled scores), `weighted_split`, `cqr` (conformalised quantile regression) and `cv_plus` (CV+ and the jackknife+), on predictions from any engine, and `split_fitted` and `cv_plus_fit` on Rust models; at parity with MAPIE 0.9.1 (`models.md`, "Conformal prediction"). Python `conformal_split`, `conformal_cqr`, `conformal_plus`, `conformal_intervals`; R the same names (#546, #713).
- Time-ordered splits with a rolling window, a forecast horizon, a gap and a step: `prospicio_models::resample::TimeSplits`, the defaults equal to `time_ordered` and scikit-learn's `TimeSeriesSplit` reproduced (`models.md`, "Time splits with windows, horizons and gaps"). Python `time_splits(periods, n_test, window=, horizon=, gap=, step=)`, R `time_splits()` (#549, #714).
- Typed monotone and interaction constraints on the boosting adapters: Python `Booster(monotone=, interaction_constraints=)` and R `booster_fit(monotone =, interaction_constraints =)` name features and map them onto the engine's own parameters on the design's columns, with `BoosterFit.check_monotone` and R `check_monotone()` for the fitted partial dependence (`models.md`, "Monotone and interaction constraints on the boosters") (#575, #715).

### Distributions and probability

- Sobol points and the multivariate normal distribution function in any dimension: `prospicio_math::qmc::Sobol` (Joe and Kuo's direction numbers up to 1,111 dimensions, unscrambled equal to SciPy's, or a linear matrix scramble with a digital shift from a seed) and `prospicio_math::mvn::mvn_probability` and `mvn_cdf` (Genz's method with Genz and Bretz's variable reordering on scrambled Sobol points, exact in one and two dimensions, with an error estimate; within the errors of R mvtnorm's `pmvnorm` in 3 to 10 dimensions), re-exported as `prospicio_prob::{mvn, qmc}`. `GaussianCopula::cdf` now works in more than two dimensions (about `1e-5`), `cdf_with` gives the settings and the error, and `sample_qmc` draws the copula on Sobol points. Python `prospicio.risk.mvn_cdf`, `sobol`, `MvnEstimate`, `GaussianCopula.cdf_estimate` and `.sample_qmc`; R `mvn_cdf()`, `sobol_points()`, `copula_cdf_estimate()`, `copula_sample_qmc()`; `PRO.COPULA.CDF` takes the Gaussian in any dimension (#565, #693).
- Weighted draws: `prospicio_prob::weighted::WeightedSample` gives an importance sample's self-normalised mean, VaR and TVaR with batch-means standard errors and the effective sample size. Python `prospicio.risk.WeightedSample`, R `weighted_tail()` (#566, #703).
- The Student t pair copula and pair copulas fitted to data: `PairCopula::student(rho, nu)` (its cdf by quadrature at any `nu`, closed-form density and `h`), and `prospicio_prob::vine_fit` with `pseudo_observations`, `kendall_tau`, `fit_pair` (one family and rotation by maximum likelihood within pyvinecopulib's bounds, the Student t by its profile likelihood) and `select_pair` (AIC or BIC over the families, the asymmetric ones in the rotations matching Kendall's tau, an optional independence test), at parity with pyvinecopulib 1.0.1; the t quantile is faster (Newton from a Cornish–Fisher start). Python `PairCopula("student", rho, nu=)`, `fit_pair`, `select_pair`, `kendall_tau`, `pseudo_observations`; R `pair_copula(..., nu)`, `fit_pair_copula()`, `select_pair_copula()`, `kendall_tau()`, `pseudo_obs()` (#568, #706).
- Regular vine copulas and fitting vines: `prospicio_prob::rvine::RVineCopula`, any R-vine from its matrix in vinecopulib's convention with its density, inverse Rosenblatt transform and draws (C- and D-vines convert to it), and `vine_fit::fit_vine` (sequential maximum likelihood on a given matrix) and `select_vine` (the structure by Dißmann's algorithm), at parity with pyvinecopulib 1.0.1. Python `RVineCopula`, `VineCopula.to_rvine`, `fit_vine`, `select_vine`, `VineFit`; R `rvine_copula()`, `rvine_structure()`, `fit_vine_copula()` (#568, #706).
- A window TVaR, the mean between two probability levels, such as the years between the 98th and 99th percentiles that retrocession and layer pricing read (`Empirical::window_tvar` and `window_tvar_with` on `Sampled`, `Grid::window_tvar`, `risk::window_tvar_sorted`, `window_tvar_linear_sorted`, `window_tvar_whole_years_sorted`, `window_tvar_weighted`, `TvarMethod::window_tvar`): `((1 - p_low) TVaR(p_low) - (1 - p_high) TVaR(p_high)) / (p_high - p_low)` under the exact and linear conventions, each draw counted with the share of its probability inside the window, and under whole years the draws ranked `floor((1 - p_high) n) + 1` to `floor((1 - p_low) n)` from the top. Python `Sampled.window_tvar(p_low, p_high, method=)` and `Grid.window_tvar`, R `window_tvar()` (#583, #676).

### Aggregate and reinsurance

- Importance sampling of the tail: `simulate_events_weighted(frequency, severity, n_sims, count, tail, seed)` draws years from a proposal claim count of any family and a defensive tail mixture for the losses (`TailMixture`), with each year's likelihood ratio; without either the years are `simulate_events`'s. On a compound Poisson the TVaR at 0.999 has a standard error 14 times smaller than plain Monte Carlo's (`aggregate.md`, "Importance sampling of the tail"). Python `prospicio.aggregate.simulate_events_weighted`, R `simulate_events_weighted()` (#566, #703).
- Self-exciting (Hawkes) event times for clustered catastrophe years: `prospicio_aggregate::Hawkes` (exponential kernel, time in years, a branching ratio below 1) with `simulate` (the branching construction), `annual_counts` and `event_set` (independent years with their times and a loss each, from an empty history or after `burn_in` years), `mean_count` and `stationary_count_variance`, and `Hawkes::fit` (maximum likelihood over one or more periods with standard errors; at SciPy's optimum on four data sets) (`cat-inputs.md` decision 17). Python `prospicio.aggregate.Hawkes` and `HawkesFit`; R `hawkes()`, `hawkes_simulate()`, `hawkes_counts()`, `hawkes_event_set()`, `hawkes_moments()`, `hawkes_log_likelihood()`, `hawkes_fit()` (#567, #696).
- A per-risk excess of loss with an event limit, inuring to a cat cover: `per_risk::per_risk_inuring(layer, event_limit, years, times, seed)` applies a per-risk layer to each risk's loss in each event, caps an event's recoveries at the event limit, uses up the layer's annual terms on them in order, and returns the cession and the events net of it as an `EventSet` for a tower of cat layers (`aggregate.md`, "A per-risk layer with an event limit"). Python `reinsurance.per_risk_inuring`, R `per_risk_inuring()` (#585, #705).
- Contract years for dated events: `EventSet::contract_years(start, PartialYears)` reads the simulated years as one timeline and regroups the losses into contract years starting at `start`, a fraction of the year, each loss's time rebased and its sum insured and labels kept, the partial first and last years dropped by default or kept (`cat-inputs.md` decision 16). Python `EventSet.contract_years(start, partial=)`, R `contract_years()` (#586, #683).
- Franchise, nth-event and top-and-drop covers on a layer: `Layer::franchise` (an occurrence at or above the attachment paid from the ground up, up to the limit), `Layer::nth_event(n, threshold)` (only the `n`-th and later events above the threshold in a year) and `Layer::top_and_drop(underlying, attachment)` (the layer drops to a lower attachment from the event after another layer's annual limit is used up); the grids and annual losses refuse the two that read the order of events, and the tower JSON moves to format version 9 when a layer has one (`aggregate.md`, "Franchise, nth-event and top-and-drop covers"). Python `Layer.with_franchise`, `with_nth_event`, `with_top_and_drop`; R `with_franchise()`, `with_nth_event()`, `with_top_and_drop()` (#591, #699).
- A no-claims bonus on a layer: `Layer::no_claims_bonus(share, years, threshold)` returns `share` of the year's premium when the layer's ceded loss over the last `years` contract years is at most `threshold`, beside any sliding scale or profit commission; a tower's result reports it as `no_claims_bonus`, `deal_ratios` as a deduction inside NMBF and `deal_ledger` and the cedant's ledger as a commission leg; `apply_term` and `apply_timeline` look back over the term (the window cut at its start), the grids give `expected_no_claims_bonus` for a one-year bonus and `Quote::technical_for_layer` solves the deposit with it (`aggregate.md`, "No-claims bonus"). Python `Layer.with_no_claims_bonus`, `no_claims_bonus`, `no_claims_bonus_for`; R `with_no_claims_bonus()`, `no_claims_bonus_for()` (#592, #684).
- A year loss table that stores losses as negative numbers is read with `losses_negative`: Python `read_ylt(..., losses_negative=True)` and `EventSet.from_ylt(..., losses_negative=True)`, R `read_ylt(..., losses_negative = TRUE)` and `event_set_from_ylt()`, Rust `YearLossTable::from_negative_losses`, each loss at most 0 and read with its sign flipped (`cat-inputs.md` decision 15). A negative or non-finite loss given to a layer is now an error rather than a silent zero: `Layer::try_ceded`, `Layer::try_ceded_by_event` and `Tower::try_ceded` in Rust, and in Python and R `Layer.ceded`, `Layer.ceded_by_event` and `Tower.ceded` (R `ceded()`, `ceded_by_event()` and the tower's `ceded()`) (#593, #677).
- R accessors Python has: an `event_set`'s `has_times` property (`ev@has_times`, as `EventSet.has_times`), and `book_names()`, `book_n_sims()` and `book_items()` for a `deal_book` (as `DealBook.names`, `n_sims` and `items`) (#596, #682).

### Pricing

- An efficient frontier of reinsurance structures: `prospicio_pricing::frontier` evaluates every retention and limit of a layer on simulated years with their events (per occurrence or aggregate), annual losses or an annual grid (exact), with the ceded premium by a premium rule on a capital standard or the expected value principle, the margin paid away against a VaR or TVaR of the net, the efficient structures, the least risk within a budget and Cai and Tan's least total (`pareto.md`, "Efficient frontier of structures"). Python `prospicio.reinsurance.frontier`, R `reinsurance_frontier()` (#569, #704).
- Cat bonds and insurance-linked securities: `prospicio_pricing::ils::CatBond`, a tranche of principal on an indemnity, modelled-loss, weighted industry-index or parametric trigger, per occurrence or on the annual aggregate, over a term of several years; its losses give the expected loss, the probabilities of attachment and exhaustion, the spread under a distortion and its calibration to a market spread, Lane's spread at given coefficients, the investor's return in each term and the basis risk against the cedant's indemnity recoveries (`pareto.md`, "Cat bonds"). Python `prospicio.reinsurance.CatBond`, R `cat_bond()` and its `cat_bond_*()` functions (#570, #708).
- A deal's and a book's price adequacy in one table: `DealBook::adequacy(rule, assets)` gives each deal and the book the premium charged and kept (less every deduction), the expected loss and margin, the allocated (Euler) and marginal assets and capital and the return on each, the technical and marginal premiums, the target premium that returns the book's target on the allocated capital, and the adequacy, kept over target (`time-value.md` decision 36). Python `DealBook.adequacy`, R `book_adequacy()` (#589, #701).
- An IRR whose root lies outside the searched range is told from flows with no root: `Irr::root_above` and `root_below` say whether a root lies above or below the range (by the signs of the value at the range's end and of its limit beyond), and `IrrOptions::extend` searches beyond the range for it when the grid sees none (off by default, so the reference model's results are unchanged; `time-value.md` decision 35). Python `IrrResult.root_above` and `root_below` and `extend=` on `irr`, `Cashflows.irr`, `Forward.forward_irr`, `Forward.since_inception_irr` and `DealBook.cashflows`; R `root_above` and `root_below` columns and `extend =` on `irr()` and `book_cashflows()` (#670, #675).

### Guides

- (#642, #711) `reserving-friedland` (and its R twin), `reserving-methods` and `choosing-a-method` give the a-priori loss ratio of the expected-loss, Bornhuetter-Ferguson and Benktander methods per origin (a dict or named vector keyed by year) in place of an expected-ultimate column with `apriori=1.0`. Every printed number is unchanged.
- (#718) `submission-schema` searches the investor's IRR with `cashflows(extend=True)` (#675) in
  place of `upper=5.0`, with every printed number unchanged, and names the per-simulation
  patterns of #673 that it does not use yet (#717).
- (#688) `cat-5-beyond-loss` (and its R twin) prices the no-claims bonus with the layer's own `no_claims_bonus` (#592) in place of a hand-built adjustment.

### Examples

- (#718) `ils_deal_analysis` and its R twin use `extend=True` (#675) in place of `upper=5.0`
  (output byte-identical) and say why the notebook keeps one payment pattern (#673).
  `one_year_view` and its R twin load GenIns with `Triangle.read_csv` and `read_triangle()`
  (#552).

### Excel

- `PRO.ALLOCATE` and `PRO.ALLOCATE.TOTAL`: capital allocation from columns of simulated draws, a distortion risk measure of the portfolio by Euler (natural), covariance, proportional, marginal or Shapley, or an amount from outside by the haircut or equal risk rule on stand-alone VaR, TVaR or EPD (#578, #698).
- `PRO.NPV`, `PRO.IRR` and `PRO.MOIC`: returns on flows in cells, at times in years, months or days, or on dates as `XNPV` and `XIRR` read them; one series or a block of simulations, a root beyond the search range named rather than `#NUM!`; Excel's worked examples reproduced (#578, #694).
- `PRO.CASHFLOW`: a collateralised deal's monthly cash flows on simulated loss ratios, its terms a block of labelled rows (every rule of `prospicio_pricing::cashflow`), giving each simulation's IRR, MOIC, NPV and totals, the monthly flows, or one simulation's accounts month by month (#578, #694).
- `PRO.EL`, `PRO.BF`, `PRO.BENKTANDER` and `PRO.CAPECOD` take a selected pattern (`selected`, `kind`, `weight`, as `PRO.CL` reads them), so BF runs on an industry or benchmark pattern; chainladder-python `DevelopmentConstant` parity on the CAS workers' compensation triangle (#635, #690).
- `pattern_ages` on the thirteen functions that take `selected` (`PRO.CL` and its siblings, `PRO.MACK`, `PRO.MACK.CDR`, `.CDR.YEARS` and the four expected-loss functions): each selected value's age in months, so a monthly pattern reaches a triangle (#680, #690).
- `apriori` on `PRO.EL`, `PRO.BF`, `PRO.BENKTANDER` and their `PRO.DIAG.*` twins takes a row or column with one loss ratio per origin (#635, #690).
- `PRO.GLM`, `PRO.GLM.PREDICT` and `PRO.GLM.RELATIVITIES` fit a GLM to a table with a header row (Poisson, quasi-Poisson, gamma, Gaussian, inverse Gaussian, binomial, Tweedie and negative binomial; an exposure offset and prior weights) and return its coefficients and fit statistics, predictions on new rows, or a rating manual's relativities with intervals; statsmodels parity (#578, #692).
- `PRO.PNL`: a book's P&L ledger over annual gross losses given as values and probabilities (or simulated years), with its expenses and the annual covers it buys, on the walk, the consolidated face or a peel; each line's distribution and the scenario columns that foot, the card, or the ratios; `aggregate` parity (#578, #695).
- `PRO.YLT.STATS`, `PRO.YLT.OEP`, `PRO.ELT.STATS` and `PRO.ELT.OEP`: a year loss table's annual totals (average annual loss, SD, VaR and TVaR under a stated quantile rule) and its occurrence and aggregate exceedance curves, by return period or at amounts, with an optional hours clause; an event loss table's expected annual loss and occurrence exceedance curve with secondary uncertainty (#578, #697).

## 0.0.6 (2026-10-28)

### Breaking changes

- Rust: `prospicio_reserving::Error` has the variant `LatestDiagonalOnly`,
  so an exhaustive `match` on it needs an arm for it (#544, #571).
- Rust: `prospicio_reserving::Error` has the variant `Diagonal`, so an
  exhaustive `match` on it needs an arm for it (#544, #606).
- Rust: `prospicio_reserving::Error` has the variant `BenchmarkCurve`, so
  an exhaustive `match` on it needs an arm for it (#637, #640).
- Rust: `prospicio_reserving::Error` has the variant `AgeBeforeFirst`, so
  an exhaustive `match` on it needs an arm for it (#667, #672).
- Rust: the `apriori` field of `ExpectedLoss`, `BornhuetterFerguson` and `Benktander` is an `Apriori`, not an `f64`: write `apriori: 0.7.into()`. `Error` has a new variant, `Error::Apriori` (#641).
- Default change: an annual accident-year pattern converted to an underwriting basis
  (`SelectedPattern::to_underwriting_basis`, Python and R `ldf_underwriting`) is now read
  between its ages as the Weibull fitted through the yearly averages and corrected to the
  nearest monotone accident-month pattern whose averages are the given values exactly
  (`reserving-v02.md` decision 25). On a simulated parallelogram book the converted share is
  within 0.2% of the truth at every age, where the previous reading was 31% too far developed at
  12 months and 8% short at 24. Converted patterns from accident periods longer than a month
  given at ages that are not every month from 1 change, and now start at 1 month; accident-month
  patterns and patterns given at every month are unchanged. The previous reading stays
  available: Rust `UnderwritingBasis::default().with_reading(AnnualReading::LnLinear)`, Python
  `UnderwritingBasis(reading="ln-linear")`, R `underwriting_basis(reading = "ln-linear")`, with
  `"loglogistic"` as a third choice. Accident-year patterns given at quarterly or semiannual
  ages read the same way, including patterns still developing at their last age. A single
  given value is now an error under the curve readings (#646, #650).
- Rust: `UnderwritingBasis` has a private field for the reading, so struct literals
  `UnderwritingBasis { writing, policy_months }` no longer compile: use `UnderwritingBasis::new`
  or `UnderwritingBasis::even` (#650).
- Rust: `CompartmentalFit::outstanding` and `CompartmentalFits::outstanding` are now `Option<PredictiveDistribution>`, `None` for a fit of paid alone (Python `None`, R `NULL`) (#538).
- The new `ulr` column below sits after each table's own columns in the
  Bayesian and Meyers frames, so the columns after it (`mean`,
  `std_dev`, `ultimate_mean` and so on) move one place. Code that reads
  these tables' columns by position or compares their exact names sees
  one more column (#636, #643).
- Rust: `prospicio_prob::statistics::QuantileMethod` has the variant
  `KthLargest` and `TvarMethod` the variant `WholeYears`, so an exhaustive
  `match` on either needs an arm for it (#582, #652).
- Rust: `Trace` has two new public fields, `funding_reference` and `opening_balance`, so a `Trace` struct literal must add them; `cashflow_trace()`'s `accounts` in R and `CashflowTerms.trace`'s dict in Python have a `funding_reference` column (#668).
- Rust: `PremiumFlow` gains the public field `deduct_commission`; code
  that builds one in full adds it (`false` keeps the old behaviour) (#618).
- `TowerQuote::technical` (Python `TowerQuote.technical`, R `tower_quote()`)
  now solves each layer's deposit under its sliding-scale or profit
  commission. A layer with either term gets a higher technical deposit than
  before, when those commissions were left out; the total cession still
  carries only the flat commissions. A layer whose scale is read before
  annual terms (`scales_before_annual_terms`) is now refused there, where
  its scale was left out before (#630).
- Rust: `Loads` gains the public fields `premium_tax` and `income_tax`, and
  `Quote` gains `terms` and `other_commission`; code that builds either in
  full adds them (`0.0`, `PremiumTerms::none()`) (#613).
- `Quote`'s `return_on_capital` is after income tax; it is unchanged
  without one (#613).
- Rust: `TowerGrids` gains the public field `total_ceded`; code that
  builds one in full adds it (#617).
- Rust: `TowerGrids` and `AnnualGrids` gain the public fields
  `expected_deal_ceding_commission` and `expected_deal_brokerage`; code
  that builds either in full adds them (empty `Vec`s for a tower without
  deals) (#541).
- `DealRun::from_tower` (Python `DealRun.from_tower`, R
  `deal_run_from_tower()`) now adds each year's reinstatement premium to the
  deposit premium; pass `reinstatement_premium=False` (Rust
  `from_tower_with(..., false)`) for the old premium. Rust: `DealColumns`
  gains the public field `reinstatement_premium`, which `from_columns` adds
  to the premium; code that builds one in full adds it (#595, #623).
- Rust: `Layer` gains the public field `scope`; code that builds one in
  full adds it (`None` covers every loss as before) (#584, #660).
- Towers saved with a scoped layer are JSON format version 7, which
  0.0.5 cannot read; towers without one are saved as before (#584, #660).

### Reserving

- An a-priori loss ratio per origin on `ExpectedLoss`, `BornhuetterFerguson` and `Benktander` (`Apriori`, `reserving-v02.md` decision 22): one number for every origin, one per origin oldest first (`Apriori::InOrder`), or one per origin period (`Apriori::by_origin`, `Apriori::from_labels` with labels such as `"2021"` or `"2021Q3"`). It is keyed by origin, since a latest diagonal's fit sorts its origins and a triangle segment is trimmed to the origins it observes; an origin without a value, a value for an origin the triangle does not have, an origin given twice or the wrong number of values in order is an error (`Error::Apriori`), and so are values in order on latest diagonals whose rows are not oldest first, since the exposure is read by row. It reaches segment fits (each segment takes its own origins' values), `fit_diagonal` and its segment versions, and the one-year re-reserving method of both bootstraps. Python `apriori` takes a float, a sequence in origin order or a dict keyed by origin label or year, and the property gives it back as given; R `apriori` takes a number, a vector in origin order or a vector named by origin. `CapeCod` is unchanged (#634, #641).
- Python's `apriori` reads a pandas Series by its index, as a dict keyed by origin label or integer year, so `df.set_index("origin")["elr"]` lines up with the origins in any row order; a Series with a default `RangeIndex` is an error asking for origin keys, since its order cannot be checked. Polars Series and numpy arrays stay values in origin order (#644, #647).
- `BenchmarkCurve` fits Clark's log-logistic or Weibull growth curve to a
  benchmark pattern (percents developed or factors to ultimate, with
  optional weights by age) by weighted least squares on the percents
  developed, with Clark's `max_age` and an optional average-date shift
  (`origin_width`). `BenchmarkCurveFit` gives the parameters, the fitted
  values and residuals, the percent developed and factor to ultimate at any
  age, and `pattern(ages)`, a `SelectedPattern` for the chain ladder, Mack
  and the expected-loss methods whose level at the oldest age is the
  curve's tail. Matches `scipy.optimize.least_squares` (Python
  `BenchmarkCurve`, R `benchmark_curve()`, `benchmark_selected()`; #637, #640).
  A flat or decreasing benchmark, which sends the fit to the edge of the
  parameters, is an error.
- `BayesBfNormalised`'s error for a development column whose observed increments sum to zero or less now names the age, its number of observed cells and their sum, says that the chain ladder accepts the triangle (with its factor into that age) and gives the remedy for where the age is: at the last age, rebuild the triangle from its long table without its rows, or fold it into the previous age, and carry the movement left out as a tail; at the first age, rebuild without its rows, which removes the origins observed only there (named in the message); at a middle age, no rebuild works today (the age comes back empty), which the message says. The error for an origin that sums too low names its cells and prints the `cv` below which its posterior is proper. The type docs in Rust, Python and R explain why such a column has no finite mode and how to drop an age (`reserving-bayes.md` decision 26, #610, #665).
- `Compartmental` fits a triangle whose development grain is finer than its origin grain, such as annual origins with quarterly or monthly development (`reserving-compartmental.md` decision 13), where it returned an error before. Each cell's development time is its age in years on every grain, so the rates are per year and every equal-grain fit is unchanged bit for bit. The square runs for as many origin periods as there are origins, in development periods (40 quarterly ages for ten annual origins), an incremental paid cell is the increment over one development period, model 2 has one development effect per development age, and the one-year view takes the cells valued in the next twelve months, up to four quarters per origin. `fit_segments`, the diagonal backtest (calendar quarters) and the prior predictive check work on the same square. Python and R take the grains from the triangle. Checked against the same model in Stan on a quarterly triangle simulated with known parameters, which the posterior recovers (#539).
- `Compartmental` fits one response alone with `fitted = Fitted::PaidOnly` or `Fitted::IncurredOnly` (Python `fitted="paid_only"`, `"incurred_only"`, R `fitted = "paid_only"`, `"incurred_only"`; `reserving-compartmental.md` decision 12). Both need `rate_order = RateOrder::Ordered`, since from one response the rate swap leaves the means unchanged and from paid alone only `RLR x RRF` is identified; under free rates the fit returns an error that says so. The model has one sigma. Paid alone does not read the second column (Python and R accept neither `outstanding` nor `incurred`) and has no outstanding cells. Incurred alone takes the incurred as paid and incurred does, uses the paid column for each origin's latest paid only, and forecasts the future paid without noise. Both have the one-year view, `fit_segments` and the diagonal backtest (the fitted response's table), and their own Stan references on company 337. Under one response the least-squares data start is not identified, so the fit keeps it only when its log posterior is at least the prior centre's (#538).
- `CompartmentalPriors::diffuse()` (Python `CompartmentalPriors.diffuse()`, R `compartmental_diffuse_priors()`): the paper's medians with a log-scale sd of 1 on `k_er`, `k_p`, `RLR` and `RRF`, the documented starting point for a fit to paid alone, with a narrower prior the option of a user who holds information about the rates that is not in the data (the user's decision of 2026-10-22; priors stay a required argument). On company 337 it fits paid alone well (total reserve 181,540 against 176,448 under the paper's preset), but the incurred alone does not identify the payment rate `k_p`, so its reserve is the prior's (-51,000 with an sd of 152,000 under the diffuse preset, 219,051 under the paper's). `Fitted::IncurredOnly` therefore adds a warning to the fit's diagnostics when the posterior sd of `log k_p` is more than half its prior's, and refuses a `k_p` prior with a log-scale sd above 0.5 (`MAX_INCURRED_ONLY_KP_SD`) with an error, so the diffuse preset is refused there and the user must give a `k_p` prior they believe (the user's decision of 2026-10-23; the check runs in `fit`, `fit_segments`, the one-year views and the backtest before any data are read, and not in `prior_predictive`) (#538).
- `SelectedPattern::averaged_over_origins` turns a pattern measured on one
  origin basis (accident months) into the pattern of a coarser one
  (accident years or quarters), with the exposure even through the period,
  for both the triangle methods and a latest diagonal (#544, #614). Rust only
  for now.
- On a triangle, a selected pattern may now give ages the triangle does not
  have: a monthly pattern on an annual triangle selects its annual factors,
  a misaligned pattern is read between its ages, and a pattern that runs
  past the oldest age folds what it gives there, with the tail, into a
  constant tail (`ChainLadderFit::pattern_tail`, keeping a constant tail's
  decay), so a development fitted on an older book projects a younger one
  on the plain triangle path too; such a pattern must be fully selected
  (#544, #614). Rust only for now.
- On a latest diagonal, an origin older than the pattern's end is developed
  as `LatestDiagonal::with_past_pattern_end` says: an error by default
  (whose message names the settings), a factor of 1
  (`PastPatternEnd::NoDevelopment`), or an a-priori or estimated tail spread
  from the pattern's end at one step per origin period
  (`PastPatternEnd::Tail`) (#544, #614). Rust only for now.
- Latest diagonals over segments: `LatestDiagonals` holds a latest diagonal
  per segment, from a long table (ages, one valuation or a valuation per
  row) or any triangle, and `fit_diagonal_segments` and
  `fit_diagonal_segments_from` on the chain ladder, `ExpectedLoss`,
  `BornhuetterFerguson`, `Benktander` and `CapeCod` fit each segment, with
  each segment's development taken from a source fit by label, by a map
  (`SegmentMap::Pairs`) or from a source of one segment for every segment
  (#544, #622).
- Python: `LatestDiagonal` (from arrays, `at_valuation`, `from_frame` or
  `from_triangle`, with `with_exposure` and `past_pattern_end`),
  `fit_diagonal(diagonal, development=None, segment_map=None)` on the five
  methods, `ChainLadderFit.to_chain_ladder()`, and `ldf_origin` on every
  method that takes `ldf` for a pattern measured on another origin basis
  (#544, #622).
- R: `latest_valuation()` and `as_latest_valuation()`, each origin's
  latest valuation in one or several segments, taken by `chain_ladder()`,
  `expected_loss()`, `bornhuetter_ferguson()`, `benktander()` and
  `cape_cod()` with `development` and `segment_map`; `with_exposure()`,
  `with_past_pattern_end()`, `segment()` on a latest valuation,
  `to_chain_ladder()` and `ldf_origin`. The expected-loss functions'
  `column` and `exposure` now default to `NULL` (still required for a
  triangle) (#544, #622).
- The `ldf` help in Python and R no longer says every age must be a
  development age of the triangle, and warns that one off-grid age changes
  how a sparse age-to-age pattern's other factors are read (#544, #622).
- `SelectedPattern::averaged_over_origins` with a weight by age (and
  `ldf_origin` with an `ldf_weight` by age in Python and R) is still an
  error, now ending "give one weight for every factor" rather than naming
  `with_weight` (#544, #622).
- A latest diagonal only (one value per origin at its own age, as a
  cedant's data summarised by origin gives it) is projected by the chain ladder, the expected loss
  method, Bornhuetter-Ferguson, Benktander and Cape Cod when the pattern is
  fully selected: a fully selected age with no link ratio is no longer an
  error. Mack, Mack's bootstrap and the ODP bootstrap reject such a
  triangle with `Error::LatestDiagonalOnly`, which names the method (#544, #571).
- `LatestDiagonal` holds one latest value per origin at its own
  age (or from a valuation date) with an optional exposure, and
  `fit_diagonal` on `ChainLadder`, `ExpectedLoss`, `BornhuetterFerguson`,
  `Benktander` and `CapeCod` projects it with a fully selected pattern
  from elsewhere. Ages between the pattern's are read log-linearly, so
  monthly or half-year ages work with an annual pattern; ages outside the
  pattern are an error. Rust only for now (#544, #606).
- `ChainLadderFit::to_chain_ladder` freezes a fitted development (its
  factors in use and its tail factor) as a chain ladder, and
  `LatestDiagonal::from_triangle` takes a triangle's latest diagonal with
  an optional exposure column, so a development fitted on one book
  projects another book or a latest diagonal on its own through
  `fit_diagonal`, by the
  chain ladder and the expected-loss methods, as chainladder-python's
  `fit(source).predict(target)` does. Rust only for now (#544, #612).
- Ultimates and loss ratios per simulation from every fit with reserve draws, for towers, deal books and the cash-flow engine (`UltimateDraws`, `reserving-v02.md` decision 26): `ultimates()` (the reserves with each origin's latest value added, the same components and rows), `ultimate_draws(origin)`, `loss_ratio_draws(origin, premium)`, `total_ultimate_draws()` and `total_loss_ratio_draws(premium)` on `OdpBootstrapFit(s)`, `MackBootstrapFit(s)`, `BayesOdpFit(s)`, `BayesBfFit`, `BayesBfNormalisedFit`, `MeyersFit(s)` and `CompartmentalFit(s)`. Index `i` is the same simulation for every origin, every call and every fit with the same seed. Meyers' ultimates are its own simulated draws; a compartmental model's are on the paid basis. An origin is named by its component key (the segment's key values first over segments). Python `fit.ultimates`, `fit.ultimate_draws(origin=None)` and `fit.loss_ratio_draws(origin, premium)`; R `ultimate_draws(fit, origin = NULL)`, `loss_ratio_draws(fit, origin = NULL, premium)` and `ultimate_distribution(fit)`; `None` or `NULL` gives the total (#602, #663).
- Mack's calendar-year effect test and development-factor correlation test (Mack 1994,
  appendices H and G; R ChainLadder's `cyEffTest` and `dfCorTest`): `calendar_year_effect` and
  `development_correlation` on a triangle's link ratios, and as `MackFit` methods on the link
  ratios the fit averaged, in Rust, Python (`prospicio.reserving.calendar_year_effect`,
  `development_correlation`, `MackFit.calendar_year_effect()`, `.development_correlation()`)
  and R (`calendar_year_effect()`, `development_correlation()`, with `print` and `summary`)
  (#664).
- A selected pattern of factors to ultimate or percents developed may have one value: it is the
  factor from its age to ultimate, the tail there, so a triangle observed at one age (one origin at
  one age, or a latest diagonal at one age) fits with `ldf={12: 3.0}, ldf_kind="cdf"` in the chain
  ladder and the expected-loss methods, in Rust, Python and R. Given at another age, with a tail or
  with `ldf_weight` below 1 it is an error naming why, on a latest diagonal also under
  `past_pattern_end="tail"` or `"no_development"`. A longer pattern that ends at a one-age
  triangle's only age is its level there in the same way, where it was an error (#632, #638).
- `Triangle::max_age(age)` keeps the development ages up to `age` months in
  every segment, measure and origin, as chainladder-python's
  `tri[tri.development <= age]`: any age at or past the first keeps the ages
  up to it, one past the last returns the triangle unchanged, and one before
  the first is an error (`Error::AgeBeforeFirst`). In Python
  (`Triangle.max_age`) and R (`max_age()`). The errors of
  `BayesBfNormalised`, `BayesOdp` and `BayesBf` for a falling last age now
  name it as the remedy, and on a triangle of several segments add that it
  cuts every segment (`reserving-bayes.md` decision 18, #667, #672).
- A `ulr` column, the ultimate over the exposure (a loss ratio only when
  the exposure is premium), in the long tables of the expected-loss
  methods, Clark's Cape Cod form, `BayesBf`, `BayesBfNormalised` and
  Meyers' CRC, CSR and CAY (on premium), per origin and in total: Rust
  `to_long` and `totals`, Python `to_frame` and `totals_frame`, R
  `as.data.frame()` and `totals_frame()`. The Bayesian tables' `ulr` is the
  chain ladder's ultimate over the exposure, as their `ultimate` column is.
  Their one-year views have `opening_ulr` instead: the opening ultimate
  (the latest value plus the posterior mean opening reserve) over the
  exposure, which differs from the lifetime fit's `ulr` for the same
  origin. `ReserveFit` gains a default `exposure()` method (#636, #643).
- A `ulr_mean` column, the posterior mean ultimate over the exposure (a
  loss ratio only when the exposure is premium), per origin and in total,
  at the end of the long tables of `BayesBf`, `BayesBfNormalised` and
  Meyers' CRC, CSR and CAY, alone and over segments: Rust `to_long` and
  `totals`, Python `to_frame` and `totals_frame`, R `as.data.frame()` and
  `totals_frame()`. Meyers' is its `ultimate_mean` over the premium; the
  two Bayesian BFs also gain `ultimate_mean`, the latest value plus the
  posterior mean reserve. `ulr` stays the chain ladder's ultimate over the
  exposure, and the one-year views keep `opening_ulr` (#645, #648).
- An accident-period development pattern converts to an underwriting-year
  basis from a writing pattern and a policy term:
  `SelectedPattern::to_underwriting_basis` and `UnderwritingBasis` in Rust,
  `UnderwritingBasis` and `ldf_underwriting=` beside `ldf_origin` on every
  method that takes `ldf` in Python, and `underwriting_basis()` with
  `ldf_underwriting` in R. The underwriting year's share developed is the
  accident pattern convolved with its exposure over accident months; the
  default is even writing over 12 months and 12-month policies, the
  parallelogram. In Python and R the writing must be no longer than the
  triangle's origin period (`UnderwritingBasis::check_within` in Rust),
  so underwriting quarters need three months of writing (#633, #639).

### Distributions and probability

- The docs of `PredictiveDistribution`, `Tower::apply_annual`, `DealBook` and `CashflowTerms::run` state the simulation order they keep, so vectors per simulation from one fit stay paired through a tower, a deal book and the cash flows (#602, #663).
- The catastrophe pricer's VaR and TVaR on simulated years: the `k`-th largest year and the mean of the `k` worst whole years, `k = max(1, floor((1 - p) n))` (`QuantileMethod::KthLargest`, `TvarMethod::WholeYears`, `risk::var_kth_largest_sorted`, `risk::tvar_whole_years_sorted`). They are methods of `Sampled`'s VaR and TVaR, of `StatisticsGrid` and of its bootstrap standard errors; Python `method="kth_largest"`, `"whole_years"` on `Sampled.var` and `.tvar` and `quantile=`, `tvar=` on `statistics`, R the same names on `VaR()`, `TVaR()` and `statistics()`. The `k`-th largest is one draw above the default inverted cdf (unless both are the largest), and the whole years' TVaR equals the exact one when `(1 - p) n` is whole (#582, #652).
- Multivariate normal and lognormal joints from a mean vector and a covariance matrix (`prospicio_prob::multivariate`): `MultivariateNormal::new`, `MultivariateLognormal::from_moments` (the mean and covariance matched exactly) and `from_log_scale`, with exact marginals, the normal's exact total and the lognormal's exact total mean and variance. `PredictiveDistribution::from_gaussian` draws either on the library's seeded streams, recording the model, its dimension, the seed and a hash of the mean and covariance. A covariance that is not symmetric and positive definite is refused, and so is one no lognormal has. Python `prospicio.risk.MultivariateNormal`, `MultivariateLognormal` and `PredictiveDistribution.from_gaussian`; R `multivariate_normal()`, `multivariate_lognormal()` and `predictive_from_gaussian()` (#564, #653).

### Aggregate and reinsurance

- A tower's ceded losses by event as an event set, for an occurrence retro
  on a reinsurer's own cessions (`Tower::ceded_events`): each event's
  ceded loss to the named layers after their annual terms, with its time
  and labels, adding to the layers' ceded totals in every year; several
  deals' sets join with `EventSet::merge`. Python `Tower.ceded_events`, R
  `ceded_events()` (#590, #661).
- A deal's scales on the grid and in the cedant's P&L ledger: the grid
  methods and the ledger no longer refuse a tower with a `DealScale`.
  `Tower::on_annual_grid` gives each deal's expected sliding-scale
  commission and brokerage, read on its sections' loss ratio together as
  `apply_annual` reads it; `Tower::on_grid` does when no section has
  annual terms and names the section otherwise. The cedant's ledger books
  each deal's commission with the cover that buys its last section; the
  stitched peel, which is guaranteed cost, refuses it. Python
  `TowerGrids.expected_deal_ceding_commission` and
  `expected_deal_brokerage` (by deal name), R `tower_on_grid()` and
  `tower_on_annual_grid()`'s `expected_deal_ceding_commission` and
  `expected_deal_brokerage` (#541).
- Ruin within a finite horizon: `finite_horizon` gives `psi(u, t)`, the
  chance that the surplus is negative at the end of some period up to
  `t`, for any claim count a period, by a convolution recursion on the
  grid; `finite_horizon_poisson` checks Poisson claims in sub-periods,
  which approaches continuous time from below. Python
  `prospicio.aggregate.finite_horizon_ruin`, R `finite_horizon_ruin()`
  (#562, #655).
- How often a layer is attached and used up on simulated years (`Layer::trial_statistics`, `TrialStatistics`, `aggregate.md` "Layer statistics and prices by view"): the share of years with an occurrence in the layer, with one that uses a whole limit and in which the annual limit is used up, each with its binomial standard error, the mean number of occurrences reaching the layer and the mean ceded loss a year and given attachment, counted as the first stage of a tower sees the years. Python `Layer.trial_statistics`, R `layer_trial_statistics()` (#581, #659).
- Layers scoped to a peril or class on a multi-peril event set
  (`Layer::scope(label, values)`): the layer's occurrence and annual terms
  see only the losses with those label values, so another peril's events
  neither use its annual limit nor count toward its deductible, and the
  losses it does not cover reach later inuring stages whole.
  `EventSet::filter` gives the set such a layer sees. A tower with a
  scoped layer needs labelled events; the grids, annual losses and the
  P&L ledger refuse it. Tower JSON format version 7. Python
  `Layer.with_scope`, `EventSet.filter`; R `with_scope()`,
  `filter_events()` (#584, #660).
- A year loss table's time of loss: `YearLossTable::with_times` in Rust,
  `read_ylt(..., time=)` or `day=` and `hour=` columns and
  `EventSet.from_ylt(times=)` in Python, `read_ylt(time, day, hour)` and
  `event_set_from_ylt(times)` in R. A year's rows are ordered by time, then
  slot, and the events carry the times, so the hours clause and
  reinstatements pro rata as to time run on a file read with it. The hours
  clause keeps labels on request: `EventSet::grouped_with` and
  `grouped_by` with `GroupLabels` in Rust, `EventSet.grouped(labels=,
  by=)` in Python and `hours_clause(labels, by)` in R, where `by="peril"`
  keeps each peril's windows apart; `grouped` alone still drops the labels
  (#594, #651).
- An aggregate (attritional) part on a timeline: `Timeline` keeps it by
  accident period (each accident year of `Timeline::from_years`, the whole
  term of `Timeline::new`, which no longer refuses it) and
  `Timeline::with_aggregate_pattern` spreads it over the period's months by
  twelve monthly weights, uniform by default; each month's amount falls to
  the contract years as an event in that month would, so each year's quota
  share or stop loss sees its part. Python `aggregate_pattern=` on
  `Timeline` and `Timeline.from_years`, R `aggregate_pattern =` on
  `timeline()` and `timeline_from_years()` (#540).

### Excel

- A latest diagonal (a bordereau) projected with a selected pattern:
  `PRO.DIAG.CL`, `PRO.DIAG.EL`, `PRO.DIAG.BF`, `PRO.DIAG.BENKTANDER` and
  `PRO.DIAG.CAPECOD` take origins as years or Excel dates, their ages or
  a valuation date, the latest values and a pattern as values and ages,
  with the origin grain (`"year"`, `"semiannual"`, `"quarter"` or
  `"month"`), a tail, `past_end` for origins older than the
  pattern's end and `pattern_origin` for a pattern of accident months;
  `PRO.PATTERN.AVERAGE` shows a pattern averaged to a coarser origin
  basis (#544, #620).

### Examples

- `examples/ils_deal_analysis.ipynb` and its R twin `ils_deal_analysis.qmd`, an end-to-end deal analysis for a collateralised reinsurance (ILS) investor: a submission's triangle, a diagonal backtest, an industry prior, the Bayesian Bornhuetter-Ferguson, the structure with a flat and a sliding-scale commission, collateral and monthly cash flows, the investor's IRR and MOIC distributions, the structures compared, and monitoring against the one-year view. The steps the library does not yet cover are named, with their issues, #598 to #605 (#607).
- `examples/templates/deal_report.qmd` (R) and `deal_report_py.qmd` (Python), a Quarto report
  template for an investor or committee: the structures, the loss ratio, ceded and net, the
  investor's IRR and MOIC with the probability of loss, the structures side by side and actual
  against expected. Parameters in the header and no data inside; CI renders both on
  `examples/data/deal_report/` (#605, #669).
- `examples/ils_deal_analysis.ipynb` and its R twin search the investor's IRR up to 500% a year
  (`cashflows(upper=5.0)`, R `upper = 5`). The default upper bound of 100% left the deal's best
  simulations without an IRR and out of the IRR percentiles (#671).

### Pricing

- A bound deal valued from its actual accounts (`time-value.md` decision 34): `CashflowTerms::valuation` takes an `ActualState` at a month (premium collected, losses paid, the trust's and operating account's balances, capital funded, equity released, optionally the investor's flows to date and the funding reference) and `Valuation::run` simulates the rest of the term from it, each simulation's ultimate conditioned on the paid to date by `condition_on_paid` (`Conditioning::BornhuetterFerguson`, the default, keeps every simulation at the actual paid plus its own unpaid; `Truncation` keeps those whose ultimate reaches the paid). `Forward` gives the flows with the return from the valuation month (the net asset value as the investment) and since inception (the actual flows first): rows, NPV, IRR and MOIC of each. `deal_ave` gives the actual against expected paid by month, the actual's percentile among the priced simulations and quantiles, with a paid pattern by simulation when given. A valuation at month 0 is `run`. `ActualState::from_trace` takes one simulated path's state, and `Trace` reports the funding reference and the opening balance. Python `CashflowTerms.valuation`, `CashflowTerms.actual_state`, `Valuation`, `Forward`, `condition_on_paid`, `deal_ave`; R `cashflow_valuation()`, `cashflow_actual_state()`, `cashflow_forward()`, `cashflow_valuation_trace()`, `condition_on_paid()`, `deal_ave()` (#603, #668).
- Bonus-malus and no-claim-discount scales as Markov chains:
  `bonus_malus::BonusMalus` from a rule or a table of next levels, with
  the transition matrix, the stationary distribution, the years to reach
  it and Loimaranta's efficiency at a claim frequency, and over a mixed
  Poisson portfolio (a priori classes and a gamma or inverse Gaussian
  heterogeneity) the stationary distribution of the levels and Norberg's
  optimal relativities. Python `prospicio.pricing.BonusMalus`, R
  `bonus_malus()` and `bonus_malus_portfolio()` (#563, #656).
- The cash-flow engine takes each simulation's commission rate off the
  premium paid into the trust under `deduct_commission` (off by default),
  so a sliding-scale deal runs in one call (#609, #618). Python
  `CashflowTerms(..., deduct_commission=True)`, R
  `cashflow_terms(..., deduct_commission = TRUE)`.
- `Cashflows::paid_first` flags simulations whose investor is paid before
  putting money in, as a requirement on the reserve alone does; their IRR
  is usually meaningless (#608, #618). Python `Cashflows.paid_first`, R
  `cashflow_run()$paid_first`; the reserve base's docs say a
  collateralised fund usually wants the outstanding loss.
- A layer's technical deposit solved under loss-sensitive commissions:
  `Quote::technical_for_layer` finds the deposit at which the loads and the
  expected sliding-scale and profit commission, read off the layer's ceded
  grid at that deposit (`Layer::expected_loss_sensitive_commissions`), leave
  the price's risk premium. A steep scale with several such deposits gives
  the lowest. A swing-rated layer is refused, since it has no deposit to
  solve for. Python `Quote.technical_for_layer`; R `layer_quote()` (#630).
- A deal book counts the reinstatement premium: `DealRun::from_tower` adds
  each year's reinstatement premium from the tower, pro rata as to amount
  and, where the layer says so, as to time, to the deposit or swing-rated
  premium, so the book's premium, margin and returns include it. Python
  `DealRun.premium` and `DealRun.loss` read a run back (#595, #623).
- Hachemeister's regression credibility: `credibility::Hachemeister` fits
  each risk's weighted least squares line, or any design shared by the
  risks, and shrinks it towards the collective by a credibility matrix,
  at the origin or with the intercept at the barycentre (`actuar::cm`'s
  `regformula` and `adj.intercept`), with `predict` at a design row.
  Python `prospicio.credibility.hachemeister`, R `hachemeister()` with
  `predict()` (#561, #654).
- The marginal price of a deal on a book (`DealBook::marginal_price` and `marginal_prices`, `time-value.md` decision 32): the book's loss priced with the deal and without it, by a cost of capital or a pricing distortion on a capital standard as `price_portfolio` prices a portfolio, and the differences, so `P = (EL + r dA) / (1 + r)` without building the book twice; under a subadditive standard at most the deal's Euler price, and the only deal's stand-alone price. Python `DealBook.marginal_price`, R `book_marginal_price()` (#588, #657).
- Monthly patterns for the cash-flow engine from a payment pattern by
  development age (#601, #619): `PaymentPattern::paid_by` and `to_monthly` read
  it at each month end, as a step, linearly or log-linearly between its
  times, and `MonthlyPatterns::from_annual` builds the written, earned and
  paid patterns from a written pattern and a policy term, losses paid from
  the accident month. Python `PaymentPattern.paid_by`, `to_monthly` and
  `monthly_patterns`; R `payment_pattern_monthly()` and
  `cashflow_patterns_from_annual()`.
- The cash-flow engine pays each simulation by its own paid pattern (`CashflowTerms::run_with_patterns` with `PatternDraws`, one pattern a simulation or a few shared by an index, and `trace_with_pattern`; `time-value.md` decision 33), so the timing of payments, and the collateral held and released with it, can vary by simulation; each pattern ends at the terms' paid share and identical patterns equal to the terms' reproduce `run` exactly. Python `CashflowTerms.run(..., paid_patterns=, pattern_index=)` and `trace(..., paid_pattern=)`, R `cashflow_run(..., paid_patterns =, pattern_index =)` and `cashflow_trace(..., paid_pattern =)`. The patterns from a reserving fit's draws are the Reserving lane's part of #600 (#600, #658).
- The quote's premium side and taxes: an expected reinstatement premium
  per unit of deposit (read off a tower grid with
  `PremiumTerms::from_layer`), brokerage on it or not, and a flat ceding
  commission, solved for in `Quote::technical_with`; sliding-scale and
  profit commissions and a swing's expected premium read back at a quoted
  deposit with `Quote::at_with_commission`. A premium tax is grossed up as
  brokerage is; an income tax on the margin keeps the price's return on
  capital after tax (`pre_tax_return_on_capital` beside it). New amounts
  `reinstatement_premium`, `premium_in_all`, `premium_tax`, `commission`
  and `income_tax`. Python `Quote.technical(..., premium_tax=,
  income_tax=, reinstatement_rate=, commission=,
  brokerage_on_reinstatements=)` and `Quote.at(premium, commission=)`; R
  `technical_quote()` with the same arguments and `implied_quote(quote,
  premium, commission)` (#613).
- A whole tower quoted at once: `TowerQuote::technical` quotes each layer
  standalone from its ceded grid and the total cession as one cover, the
  diversification being the layers' deposits less the total's. The total
  comes from the new `TowerGrids::total_ceded` (the whole tower's cession
  as one compound, `None` for several layers with annual terms or an
  aggregate cover after per-occurrence stages, when the quote is refused).
  Python `TowerQuote.technical` and `TowerGrids.total_ceded`; R
  `tower_quote()` and `tower_on_grid()$total_ceded`. Quotes in R now also
  carry `reinstatement_rate` and `commission_rate` (#617).
- The upfront premium of a cover whose reinstatement premium counts in
  its own price (#587, #624): `risk_load::price_with_reinstatements` solves
  `P = price(X − P g)`, with `g` each simulation's reinstatement premium
  per unit of upfront premium, under a cost of capital or a distortion.
  It returns the upfront premium with the expected reinstatement premium,
  the net outcome's assets and the bisection steps taken. Python
  `price_with_reinstatements` (`ReinstatementPrice`), R
  `price_with_reinstatements()`.

### Models

- MCMC draws from outside prospicio in its Bayes diagnostics and PSIS-LOO
  (#395, #543): `PosteriorDraws::from_chains`, `log_likelihood`,
  `relative_efficiency` and `loo`, and `prospicio_bayes::stan_csv::read`
  for CmdStan's CSV files (warmup dropped, sampler columns kept apart,
  divergences counted). Python `Draws`, `read_stan_csv`,
  `draws_from_arrays` and `draws_from_inference_data` (arviz, nutpie and
  PyMC), R `read_stan_csv()`, `mcmc_draws()` (a cmdstanr or rstan fit, a
  posterior draws object or an array), `draws_summary()` and
  `draws_loo()`. R-hat, ESS and LOO match posterior 1.7.0 and loo 2.10.1
  on a CmdStan run.

### Guides

- Both docs sites now have a subject-based table of contents, written once in
  `docs/guides/toc.yml`: Start here, Basics, Fitting distributions, Reserving,
  Pricing, Property catastrophe reinsurance, and Capital modelling and
  allocation, with the pages of each in reading order. The notebooks sit in the
  section of their subject instead of a "Worked examples" section, and the
  reading list groups the source texts the same way. The build fails if a guide
  or notebook is missing from the file (#621).
- The guides and example notebooks now say what prospicio does and how to use
  it. Passages and sections on what the library does not do are removed (the
  gaps stay in their issues), and the explanatory prose is rewritten in
  ASD-STE100 Simplified Technical English. Code and printed output are
  unchanged. `docs/guides/README.md` records the rule under "Writing style" (#625).
- `cat-6-pricing` and its R twin price the reinstatement premium inside the
  layer's price with `price_with_reinstatements` in place of a hand-written
  bisection, with the same upfront premium of 1.7421 (#629).
- `docs/guides/submission-schema.md`, the submission's files column by column (type, unit, meaning,
  which calls read them), a `check_submission` function with the checks the examples rely on, and the
  tidy tables a deal analysis writes for an investor report (`deal.csv`, `structures.csv`,
  `metrics.csv`, `actual_vs_expected.csv`), made from the sample submission for a quota share in two
  structures. A test fails when a file's header and the guide disagree (#605, #669).
- A property-catastrophe reinsurance track, `docs/guides/cat-0-overview.md`
  to `cat-7-portfolio.md`, each with an R twin: one synthetic book (a
  fictional reinsurer, three cedents, a YELT, an ELT and five contracts in
  `examples/data/cat_book_*.csv`, written by `make_cat_book.py`) carried
  from loss tables and risk metrics through contract terms, programs,
  reinstatement premium and commissions to the price of one layer and the
  whole book's capital; the gaps it found are #581 to #596 (#597).
- The Taylor and McGuire, Chalk (part 2) and Goldburd guides, with their R
  twins, call `OdpGlm` (`prediction_error`, `residuals`, custom designs), the
  GLM diagnostics and quantile residuals, and the model-agnostic explanation
  helpers in their code, with every printed number checked (#542).
- `docs/guides/a-first-course.md` and its R twin `a-first-course.qmd`, the start-here page for a
  student or new analyst: the ideas on a hand-sized book, two worked decisions (writing a new unit
  into two different books; excess of loss layers against a quota share for one cedant) and a
  ten-step checklist with a template for your own premium and loss files. CI checks every printed
  number (#533).

## 0.0.5 (2026-10-23)

### Breaking changes

- Rust: `Layer` gains the public fields `brokerage`, `deductions`,
  `scales_before_annual_terms` and `brokerage_within_commission_range`;
  code that builds a `Layer` in full adds them (`None`, an empty `Vec`,
  `false`, `false`) or uses the builders (#511).
- Rust: `Tower` gains the public fields `deals`, `cover_basis` and
  `interlocking`; code that builds a `Tower` in full adds them (an empty
  `Vec`, `None`, `false`) or uses `Tower::new` and the builders (#512,
  #527, #532).
- Rust: `BayesOneYear` gains the public fields `light_refit` and
  `no_light_refit`; code that builds it in full adds them or starts from
  `BayesOneYear::default()` (#499).
- Rust: `prospicio_reserving::Error` has the variant `Excess`, so an
  exhaustive `match` on it needs a new arm (#507).
- Default change: Compartmental model 2's one-year view refits its
  flagged simulations with a light refit by default, so it is slower and
  more accurate than in 0.0.4; see the Reserving item below for how to
  turn it off (#499).
- Towers saved with brokerage or deductions, a deal scale, a cover basis
  or interlocking are JSON format versions 3 to 6, which 0.0.4 cannot
  read; towers without them are saved as before (#511, #512, #527, #532).

### Reserving

- The Bayesian Bornhuetter-Ferguson with a normalised development
  pattern, `BayesBfNormalised` (behind the `bayes` feature): the
  expected ultimate of each origin has the gamma prior (mean `apriori`
  times the exposure, coefficient of variation `cv`) and the pattern is a
  set of shares summing to 1, so `apriori` is the expected ultimate loss
  ratio and moves the reserve, where `BayesBf`'s (EVW's Model 3.1,
  unchanged) barely does. A flat prior is the Bayesian chain ladder; a
  tight prior at the chain ladder's own ultimates is the classical
  Bornhuetter-Ferguson reserve (at other loss ratios the pattern is
  re-estimated given the ultimates). It has the one-year view
  (`BayesBfNormalised::one_year`) through the generic engine. In Python
  `BayesBfNormalised` and `BayesBfNormalisedFit` (`pattern`,
  `expected_ultimate`) with `.one_year()`, and in R `bayes_bf_normalised()`,
  `bayes_bf_normalised_fit` and `bayes_bf_normalised_one_year()`; the fit
  of a one-year view is the new fit class (#410, #498).
- Excess-layer development, PR 1 (Rust only; issue #192, `docs/design/reserving-excess.md`):
  `ExcessPattern::from_ground_up` derives a layer's age-to-age factors from a
  ground-up incurred triangle, an optional claim count column, the ground-up
  tail and the ultimate severity by a scale shift of the severity, reproducing
  Bloom and Patrik's worked example exactly; `ExcessPattern::selected` turns it
  into a `SelectedPattern`. `layer_share` and `layer_exposure` give the layer
  share of a severity and a layer exposure column for a BF or Cape Cod prior.
  A paid basis is an error. Python, R and the credibility blending follow (#507).
- A fully selected age whose own factor cannot be estimated (every earlier value
  zero, as in the early ages of a sparse layer) is no longer an error in
  `Development`: its own factor is missing (NaN) and the selected factor is used.
  Every result that was an estimate before is unchanged; Merz and Wuthrich's closed
  form and the bootstraps reject such a fit (#507).
- Excess-layer development, PR 2 (Rust only; issue #192, `docs/design/reserving-excess.md`):
  `ExcessPattern::credibility_weights` gives the weight on the derived layer
  pattern for a blend with the layer triangle's own factors, `1 - n/(n + k)`
  with `n` the layer claims (or origins with a positive value) and `k`
  required, capped so that removing one origin moves the blended factor by at
  most `max_influence` of it, and exactly 1 where the own factor cannot be
  estimated. `SeverityByMaturity::ParetoShape` with `ShapeBase` derives layer
  factors from Pinto and Gogol's Pareto shape drift and a base development
  (the counts above the threshold or a base layer's losses), reproducing their
  and Bear's examples. A 500-book simulation study checks the derived pattern
  and the blend against the layer's own chain ladder (#510).
- Excess-layer development, PR 3 (Python and R; issue #192, `docs/design/reserving-excess.md`):
  `prospicio.reserving` has `ExcessLayer`, `ScaleShift`, `ParetoShape`,
  `ExcessPattern.from_ground_up` (with `selected`, `tail`, `ldf` and
  `credibility_weights`), `layer_share`, `layer_exposure` and `layer_at_shift`;
  R has `excess_layer()`, `scale_shift()`, `pareto_shape()`, `excess_pattern()`,
  `excess_selected()`, `excess_credibility_weights()`, `layer_share()`,
  `layer_exposure()` and `layer_at_shift()`. A layer's development pattern
  derived from the ground-up triangle goes into `ChainLadder`, `Mack` and the
  expected-loss methods through their `ldf`, `ldf_kind`, `ldf_weight` and `tail`
  arguments. Bloom and Patrik's, Pinto and Gogol's and Bear's examples are
  reproduced in both languages (#513).
- Excess-layer development, PR 4 (#192): `LayerSharePrior` (Rust, Python and R:
  `layer_share_prior()`, `bayes_bf_layer()`, `bayes_bf_layer_one_year()`) turns
  a layer share and its uncertainty into the gamma prior of the normalised
  Bayesian Bornhuetter-Ferguson, centred on the ground-up loss ratio times the
  share, with the coefficient of variation of a product of independent
  variables. A wider share cv widens the layer's predictive interval (#516).
- The excess-layer BF prior (`LayerSharePrior`,
  Python `LayerSharePrior`, R `layer_share_prior()`) treats the share's
  error as one error common to all origins (#518, `reserving-excess.md`
  decision 23(a), PR #522). `BayesBfNormalised` gets an optional multiplier `s` (Rust
  `common_cv`, Python `common_cv=`, R `common_cv =`, a draw named `log_share`)
  with mean 1 and the share's cv, sampled jointly with the other parameters so
  the data update the share for every origin. The total's prior interval is
  about three times as wide as with independent priors, but its posterior
  interval is narrower on the test layer (the origins pool what they say about
  the share), and the fitted total interval narrows on well-developed triangles (where
  the data cannot identify the share it stays wider). Pass
  `share_dependence="per_origin"` (R `share_dependence = "per_origin"`, Rust
  `ShareDependence::PerOrigin`) for independent priors by origin. A common
  share error needs `apriori_cv > 0`; `LayerSharePrior::model` returns a
  `Result` in Rust. New: `prior_total` (Python `prior_total()`, R
  `layer_prior_total()`), the closed-form mean and sd of the layer's total
  prior ultimate. Models without `common_cv` are unchanged bit for bit.
  (`LayerSharePrior` is new in this release, so no released default changes.)
- **Behaviour change:** compartmental model 2's one-year view (`Compartmental::one_year`, `one_year_segments`; Python `Compartmental.one_year`, `one_year_segments`; R `compartmental_one_year()`, `compartmental_model_2_one_year()`, `compartmental_one_year_segments()`) now refits its flagged simulations with a light refit by default, so it is slower and accurate by default. `BayesOneYear::light_refit` (`LightRefit`; Python `light_refit=` and R `light_refit =`) is a shorter NUTS run scaled by the opening posterior: model 2's totals come within about 0.03 sd of full refits on company 337 at about a thirtieth of their cost, but 2,000 simulations take about 31 minutes on 16 threads, against 85 s when reweighted only, which was the default before (about 0.4 sd off a refit). Turn it off with `BayesOneYear::no_light_refit`, Python `light_refit=False` or R `light_refit = FALSE` (reweight only, with the approximate warning), or set `n_sims` or `max_refits` to bound the time. Model 1 and the other Bayesian models are unchanged (#394, #499).
- `Compartmental` fits paid and incurred with `fitted = Fitted::PaidAndIncurred` (Python `fitted="paid_and_incurred"`, R `fitted = "paid_and_incurred"`; `reserving-compartmental.md` decision 12): incurred replaces outstanding as the second response. An incurred cell's mean is `RLR_i (OS(t) + RRF_i PD(t))` times premium (or as a loss ratio), with the cumulative paid `PD` even under incremental paid, and the second sigma (`log_sigma_os`) is the incurred response's. Pass the incurred column (`incurred=`) or an outstanding column (`outstanding=`, the incurred is then outstanding plus paid). The fit's `outstanding` then holds the future incurred cells. It has the one-year view, `fit_segments` and the diagonal backtest like paid and outstanding, and its own Stan reference on company 337. `PaidOnly` and `IncurredOnly` still return a not-yet-built error (#534).

### Distributions and probability

- Bootstrap standard errors of a statistics grid
  (`StatisticsGrid::bootstrap_se`): each replicate resamples the
  simulations once for every column, so the items' errors share their
  resamples, and is read off counts on each column sorted once;
  `bootstrap_se_holding` keeps a fixed part of each simulation and
  resamples only the rest. Python `bootstrap_se` (with `hold_fixed`), R
  `bootstrap_se()` (with `fixed`) (#488, #503).
- Where each simulation came from in a reorder:
  `PredictiveDistribution::reorder_groups_indexed` and
  `reorder_groups_by_copula_indexed` return each group's source
  simulations beside the result (Python `return_index=True`, R
  `index = TRUE`), so anything simulated with a group follows it without
  matching values (#483, #504).
- `Grid::normalized` rescales probabilities that do not sum to 1, which
  `Grid::new` rejects (Python `Grid(..., normalize=True)`, R
  `grid_distribution(..., normalize = TRUE)`), and
  `Distortion::parameter` gives a one-parameter family's parameter (Python
  `Distortion.parameter`, R `@parameter`) (#214, #519).

### Aggregate and reinsurance

- `EventSet::permute` takes a set's years in another order, losses, sums
  insured, times and labels together: with a group's index from a reorder
  it keeps a class's large events with its reordered totals (Python
  `EventSet.permute`, R `permute_events()`) (#483, #504).
- An aggregate part on an `EventSet` (`EventSet::with_aggregate_part`):
  amounts a year with no event or time, attritional losses by peril or
  class, which quota shares and stop losses cede from
  (`Layer::sees_aggregate_part`) and per-occurrence layers skip; it comes
  before the events in the year under annual terms, and gross, net and
  `totals` include it (Python `EventSet.with_aggregate_part`,
  `aggregate_part`, `Layer.sees_aggregate_part`; R `with_aggregate_part()`,
  `aggregate_part()`) (#483, #505).
- A deal's deductions on a layer: brokerage, flat (`Layer::brokerage`) or
  on a loss-ratio scale (`brokerage_scale`), and `Deduction`s (a TPA fee,
  tax, reinsurance cost, fronting, a manager's fee) on the premium, the
  ceded loss or an amount, inside or outside NMBF, each its own component
  of a tower's results. `Tower::deal_ratios` gives each simulation's loss
  ratio, each deduction, the total, the combined ratio, NMBF and the
  margin, by year over a term. `Layer::scales_before_annual_terms` keys the
  commission and brokerage scales on the loss ratio before the annual terms
  and adds `loss_before_terms` to the results.
  `brokerage_within_commission_range` holds the brokerage key in the
  commission scale's range. Towers with them are JSON format version 3
  (Python `with_brokerage`, `with_brokerage_scale`, `with_deduction`,
  `with_scales_before_annual_terms`, `Tower.deal_ratios`; R
  `with_brokerage()`, `with_deduction()`, `deal_ratios()`) (#485, #477, #511).
- A deal-level scale on several layers together (`Tower::deal_scale` with a
  `DealScale`): a sliding-scale commission and a brokerage read on the sum
  of the sections' keys over the sum of their premiums, paid on that
  premium and added to each section's own, with its own carry over a term.
  The results gain `(ceding_commission, <deal>)` and `(brokerage,
  <deal>)`, and `Tower::deal_ratios` takes a deal's name. Towers with a deal
  are JSON format version 4; the grids and the P&L ledger refuse them
  (Python `Tower.with_deal_scale`, `Tower.deals`; R `with_deal_scale()`)
  (#477, #512).
- The reinsurer's P&L ledger of a layer or a deal (`Tower::deal_ledger`):
  one sell group over the annual gross losses with the premium, the ceded
  loss, the commissions, the brokerage and each deduction as legs, the
  amounts `deal_ratios` divides by the premium (Python `Tower.deal_ledger`;
  R `deal_ledger()`) (#477, #514).
- A monthly cash-flow engine for collateralised deals
  (`prospicio_pricing::cashflow`): a trust account and an investor's
  operating account per simulation, from its ultimate loss ratio and
  commission, with every rule a setting (the collateral requirement as
  loads on named bases with a floor and a switch to the limit, a
  commutation requirement, premium collection and adjustments, funding
  dates, rule and source, release timing, interest, opening capital,
  expenses, a buffer and a tiered performance fee); `CashflowTerms::run`
  gives the investor's monthly flows for `npv_rows` and `irr_rows`, and
  `trace` every account line of one simulation (#479, #515, #517); in Python (`prospicio.pricing.CashflowTerms`, `CollateralRequirement`,
  `PremiumAdjustment`, `Cashflows`) and R (`cashflow_terms()`,
  `cashflow_requirement()`, `cashflow_adjustment()`, `cashflow_run()`,
  `cashflow_trace()`).
- `PaymentPattern::unpaid_from(age)`: the pattern of what is unpaid at an
  age, times from the age and shares over the outstanding (Python
  `PaymentPattern.unpaid_from`, R `payment_pattern_unpaid()`), and
  Pentagon's loss under Price's name, `expected_loss`, in Python (#214, #519).
- A book of deals on one shared simulation (`prospicio_pricing::book`):
  `DealRun` holds a deal's premium, loss and deductions in each
  simulation (from `Tower::deal_columns`, the amounts behind
  `deal_ratios`, or from arrays), its inception in months and its
  investor's flows; `DealBook` selects and shifts deals and gives every
  amount by deal and in total with ratios as sums over sums, the
  distribution of an item with each deal's contribution and marginal
  effect on either tail, the investors' flows on one calendar with the
  book's IRR, NPV and MOIC on the summed flows, and premium, paid loss
  and flows by calendar year (#490, #521, #523); in Python (`DealRun`, `DealBook`,
  `BookCashflows`) and R (`deal_run()`, `deal_book()` and the `book_*()`
  functions).
- Underwriting years with a rank correlation for multi-year terms:
  `EventSet::correlated_years` reorders whole simulated years so their
  totals have a Spearman or normal-score correlation, every year keeping the
  one-year distribution, and `calibrate_year_correlation` finds the
  correlation for a target ratio of the term's spread to one year's (#489, #524);
  in Python (`EventSet.correlated_years`, `.calibrate_year_correlation`,
  `year_correlation_for_ratio`) and R (`correlated_years()`,
  `calibrate_year_correlation()`, `year_correlation_for_ratio()`).
- One accident-period timeline shared by the underwriting years of a term
  (`prospicio_aggregate::timeline`): `Timeline` holds each event once over
  the term's accident months, `Exposure` gives each underwriting year's
  share of each month, and `Timeline::years` splits it into contract years
  for `Tower::apply_term` on a losses-occurring or risks-attaching basis
  (#489, #525; Rust).
- A tower's cover basis (`Tower::cover_basis`, losses occurring or risks
  attaching) and `Tower::apply_timeline`, which applies the tower over the
  contract years that basis gives on a `Timeline`; a tower with a basis is
  JSON format version 5 (#489, #527; Rust).
- The shared timeline and a tower's cover basis in Python (`Timeline`,
  `Exposure`, `Tower.with_cover_basis`, `Tower.apply_timeline`) and R
  (`timeline()`, `timeline_from_years()`, `timeline_years()`,
  `uniform_exposure()`, `with_cover_basis()`, `apply_tower_timeline()`)
  (#489, #528).
- Interlocking contracts under risks attaching (`Tower::interlocking`,
  off by default): an event that several underwriting years write cuts
  each year's contract limits by that year's share of the event; a tower
  with interlocking is JSON format version 6 (Rust, Python
  `Tower.with_interlocking`, R `with_interlocking()`) (#532).

### Excel

- `PRO.BAYES.BF`: the Bayesian Bornhuetter-Ferguson by MCMC on a
  triangle and a premium column, with a gamma prior on each origin's
  ultimate (mean `apriori` times exposure, CV `cv`, or `"flat"`) and an
  optional multiplier common to all origins (`common_cv`). Views:
  reserves, prior and posterior ultimates, the posterior and the
  sampler's diagnostics, as `PRO.BAYES.ODP`'s (#410, #529).
- `PRO.EXPOSURE.CURVE` and `PRO.EXPOSURE.QUANTILE` tabulate several
  curves at once: a column of x against a row of Swiss Re c values (or
  MBBEFD b or g) gives one column per curve (#509).
- The test workbook (`harness/make_workbook.py`) calls every one of the
  96 functions with a check beside it; the ODP sheet's P95 checks read
  the P95 column (#509).

### Examples

- The notebook tests check the numbers and claims the notebooks' prose states
  (`reinsurance_pricing`, the "Reading the result" bullets of `one_year_view`)
  and run the chart cells under matplotlib's Agg backend; stale skewness,
  quantile-tie and density-deficit figures in `reinsurance_pricing` and its R
  twin are corrected. A notebook
  opened outside the repository now raises a `FileNotFoundError` that says
  where to run it, not a bare `StopIteration` (#269, #531).
- `one_year_view` (notebook and R twin) models reserve risk as the one-year
  claims development result (`OdpBootstrap.one_year`, R `odp_one_year()`), not
  the run-off reserve; places the per-risk XL at the premium it prices (TVaR
  99% plus a 10% cost of capital, deposit plus expected reinstatements); and
  charges the net view what the reinsurance costs (ceded premiums less the
  surplus's ceding commission, plus reinstatement premiums), reporting the TVaR
  saving net of cost and the cost against it (#266, #267, #268, #535).

### Guides

- New guide `docs/guides/reserving-excess-layers.md` with its R twin:
  excess-layer development from the ground-up triangle and a severity, with
  Bloom and Patrik's, Pinto and Gogol's and Bear's printed factors beside
  prospicio's, credibility blending, and the layer-share Bayesian BF prior
  with the share error common to all origins (#530).
- The Friedland and Werner-Modlin guides use the built development averages
  (`n_periods`, `drop_high`, `drop_low`, the geometric average, `n_links`,
  CDFs below 1 with `ldf_kind="cdf"`), and the compartmental guide names its
  built segment, one-year segment and backtest functions (#530).

## 0.0.4 (2026-10-21)

### Breaking changes

- Rust: `PSpline` gains a public `kind` field (`SmoothKind`); code that
  builds a `PSpline` in full adds it or uses `PSpline::new` (#282).
- Rust: `Layer` gains the public fields `profit_commission_carry` and
  `sliding_scale_carry`; code that builds it in full adds them (`None`)
  or uses the builders (#301).
- `prospicio_models::Term` has new variants (`Interaction`, `Poly`,
  `Hinges`, `Steps`, `Bins`, `Log`, `Ordinal`, `OrthogonalPoly`,
  `NaturalSpline`), so an exhaustive `match`
  on it needs new arms (#350).
- `prospicio_aggregate::ApproximationKind` and `Approximation` have the
  variants `NormalPower` and `WilsonHilferty`, so an exhaustive `match` on
  them needs new arms (#329).
- `prospicio_prob::Dist` has the variant `Affine`, so an exhaustive `match`
  on it needs a new arm (#318).
- `prospicio_prob::severity_fit::Family` has the variant `Lomax`, so an
  exhaustive `match` on it needs a new arm (#328).
- Rust: `OdpGlmFit::coding` is an `Option<Coding>`, `None` for a fit of
  `OdpGlm::fit_design`; `glm.names()` names the columns of either (#333).
- Rust: `OdpGlm` gains a public `family` field; code that builds it in
  full adds `family: Family::Poisson` or uses `..OdpGlm::default()` (#333, #445).
- Rust: `ElasticNet` gains the public fields `lower_limits` and
  `upper_limits`; code that builds it in full adds them (`None`) or uses
  `ElasticNet::new` (#356).
- `Mixing` has three new variants (`Beta`, `Sichel`, `SichelSkewness`);
  Rust code that matches it exhaustively adds arms for them or uses
  `Mixing::cv`.

### Reserving

- **Breaking:** `CellForecast` has a new field `diagnostics:
  Option<Diagnostics>`, the sampler diagnostics of the fit behind the
  forecast (`None` for a model with no sampler); code that builds a
  `CellForecast` in full must set it. `Diagnostics` moves to
  `prospicio_reserving::Diagnostics` (outside the `bayes` feature), and
  `prospicio_reserving::bayes::Diagnostics` stays as a re-export.
- **Breaking:** `METRICS` grows from four to six names, `mean_log_density`
  and `total_percentile` after the old four, so code that sizes arrays by
  its length changes. `diagonal_backtest` scores both.
- `Backtest::diagnostics(model)`, `Backtest::warnings()` and
  `Backtest::diagonals()`: every split's diagnostics, the warnings as
  `(model, split, message)` and each split's held-out calendar period. A
  Bayesian fit with warnings is still scored.
- **Breaking:** `diagonal_backtest` returns an error naming two models
  with the same name, before any fit (it used to accept them);
  `NamedModel::new(name, model)` renames one. (#420)
- The diagonal backtest in Python and R (#342, #420). Python:
  `prospicio.reserving.diagonal_backtest(triangle, column, models,
  n_diagonals, premium=...)` with `BayesOdp`, `Meyers` or a new
  `GlmCandidate` (`GlmCandidate.odp()` for the ODP model), returning a
  `Backtest` with `scores()`, `mean()`, `diagnostics()`, `warnings`,
  `diagonals` and `log_densities`. R: `diagonal_backtest()` with the new
  settings objects `odp_glm_spec()`, `bayes_odp_spec()` and
  `meyers_spec()`, and the same tables as data frames. Both report each
  split's sampler diagnostics and the two new metrics.
- Gesmann and Morris' compartmental model over segments and in the diagonal
  backtest (behind the `bayes` feature). `Compartmental::fit_segments`
  fits each segment of a keyed triangle on its own seeds (so `fit`'s draws
  are unchanged) into joint distributions of the reserves and of the
  future paid and outstanding cells, the segments independent or
  rank-correlated by a Spearman matrix; the rank correlation reorders each
  segment's reserves, paid cells and outstanding cells together, and
  `Synchronized` is an error. `Compartmental` gains a `dependence`
  setting. `CompartmentalCandidate` puts the model in the diagonal
  backtest next to the ODP GLM, `BayesOdp` and `Meyers`, and
  `outstanding_backtest` scores the held-out outstanding diagonals with the
  same metrics (Rust only). In Python `Compartmental(..., dependence=,
  spearman=)` and `Compartmental.fit_segments(triangle, paid, premium, *,
  outstanding=None, incurred=None)`, returning a `CompartmentalFits`; in R
  `compartmental_segments()`, returning a `compartmental_fits`.
- The one-year view of Gesmann and Morris' compartmental models 1 and 2,
  `Compartmental::one_year` (behind the `bayes` feature): the claims
  development result over the coming year by Pareto smoothed importance
  sampling of the posterior. An origin with no observed cell (and, in
  model 2, an age with none) has its effects in each posterior draw, so
  the year's cells update them. On company 337 about four in five of
  model 1's simulations are flagged and all of model 2's; for model 1
  moment matching rescues about 95% of them within a twentieth of an sd
  of their refits, for model 2 none, and each refit takes as long as a
  fit (for model 2 about 31 s of wall time with 8 running side by side).
  So, by the user's decision of 2026-10-16, model 1's view moment-matches
  its flagged simulations and refits with NUTS those it cannot rescue,
  while model 2's (any model with development effects,
  `Compartmental::one_year_refit`) reweights them only and says in the
  view's `approximate` that it is approximate (about 0.4 sd of the total
  off a refit per simulation); setting `refit` still refits. Both run at
  most `Compartmental::ONE_YEAR_SIMS` (2,000) one-year simulations by
  default; the lifetime view keeps `n_sims`. In Python
  `Compartmental.one_year(triangle, paid, premium, *, outstanding=None,
  incurred=None, k_threshold=0.7, refit=None, max_refits=None,
  n_sims=None)`, returning a `CompartmentalOneYearFit` (with
  `approximate`, and a warning when it is set); in R
  `compartmental_one_year()` and `compartmental_model_2_one_year()` (with
  `refit = NULL` and `one_year_sims = NULL`), returning a
  `compartmental_one_year_fit` (#303).
- A refit budget for every Bayesian one-year view:
  `BayesOneYear::max_refits` refits at most that many simulations (the
  first due for a refit, in order) and reweights the others, listing them
  in the view's new `unrefitted`; `None`, the default, refits every one as
  before, bit for bit. Over segments the budget applies to each segment. Python's `one_year` and `one_year_segments` of
  `BayesOdp`, `BayesBf` and `Meyers` take `max_refits=None` and their
  views have `unrefitted`; R's `bayes_odp_one_year()`,
  `bayes_odp_one_year_segments()`, `bayes_bf_one_year()`,
  `meyers_one_year()` and `meyers_one_year_segments()` take
  `max_refits = NULL` and their views have `@unrefitted`. A warning names
  the simulations left unrefitted. **Breaking (Rust):** `BayesOneYear`,
  `BayesOneYearFit` and `BayesOneYearSegment` have a new public field, so
  a struct literal of them without `..` must set it (#303).
- **Breaking (Rust):** `BayesOneYear::refit` is an `Option<OneYearRefit>`,
  `None` by default for the model's own one-year default (moment matching
  for every model but `Compartmental` with development effects, so
  `BayesOdp`, `BayesBf` and `Meyers` behave as before); write
  `refit: Some(OneYearRefit::RefitFlagged)` where `refit:
  OneYearRefit::RefitFlagged` was. `BayesOneYearFit` has a new public
  field, `approximate` (#303).
- The one-year view of the Bayesian Bornhuetter-Ferguson,
  `BayesBf::one_year` (behind the `bayes` feature, settings in
  `BayesOneYear`): the claims development result over the coming year by
  Pareto smoothed importance sampling of the posterior, the flagged
  simulations refitted with NUTS, as for `BayesOdp`. Under a flat prior
  its standard deviation agrees with `BayesOdp`'s one-year view; under a
  tight one with the closed form of the strong-prior limit. In Python
  `BayesBf.one_year(triangle, column, exposure, k_threshold=0.7,
  refit="refit_flagged")` and in R `bayes_bf_one_year()`, returning the
  same `BayesOneYearFit` / `bayes_one_year_fit` as `BayesOdp`, whose `fit`
  is now the model's own lifetime fit (a `BayesBfFit` here); its frames
  add `exposure` and `prior_ultimate` (#274).
- The Bayesian one-year view is written once for every Bayesian model,
  on `prospicio_bayes::elpd::psis`, and checked by a conformance suite
  run on each model. `BayesOdp`'s one-year view is unchanged, bit for
  bit. A simulation whose year has a log likelihood that is not a number
  is now an error, as a failed refit is (#274).
- Moment matching in the Bayesian one-year view, opt-in:
  `OneYearRefit::MomentMatchThenRefit` moves the posterior draws of a
  flagged simulation by affine maps to the moments its importance weights
  estimate (Paananen et al. 2021, as R's `loo::loo_moment_match`, with
  its split estimate) and refits with NUTS only a simulation whose Pareto
  k stays above the threshold; `BayesOneYearFit::moment_matched` (and
  `BayesOneYearSegment::moment_matched`) lists the simulations it
  rescued. `RefitFlagged` stays the default. In Python
  `refit="moment_match_then_refit"` and `.moment_matched`, in R the same
  `refit` value and `@moment_matched` (1-based). **Breaking (Rust)** for
  code that matches `OneYearRefit` exhaustively or builds
  `BayesOneYearFit` or `BayesOneYearSegment` in full (#274).
- **Behaviour change:** moment matching is now the default fallback of the
  Bayesian one-year view. `OneYearRefit::default()` and
  `BayesOneYear::default()` are `MomentMatchThenRefit` (was
  `RefitFlagged`), and the `refit` argument of Python's `one_year` and
  `one_year_segments` and of R's `bayes_odp_one_year()`,
  `bayes_odp_one_year_segments()` and `bayes_bf_one_year()` defaults to
  `"moment_match_then_refit"`. The simulated years and their Pareto k are
  unchanged; a flagged simulation that matching rescues is no longer
  refitted, so a default run of `BayesOdp` or `BayesBf` takes seconds
  instead of minutes and its rows differ from before within the refits'
  accuracy. Pass `RefitFlagged` (`refit="refit_flagged"`) for the old
  behaviour (#280).
- The one-year view of Meyers' CRC, CSR and CAY models,
  `Meyers::one_year` and `Meyers::one_year_segments` (behind the `bayes`
  feature): the claims development result over the coming year by Pareto
  smoothed importance sampling of the posterior, reweighted on the
  unconstrained scale NUTS samples, with moment matching and then a NUTS
  refit for the flagged simulations. On group 353 nearly every simulation
  is flagged; matching rescues about nine in ten within a tenth of an sd
  of their refits. In Python `Meyers.one_year(triangle, column, premium,
  k_threshold=0.7, refit="moment_match_then_refit")` and
  `Meyers.one_year_segments`, in R `meyers_one_year()` and
  `meyers_one_year_segments()`, returning the same `BayesOneYearFit` /
  `bayes_one_year_fit` (its `fit` a `MeyersFit`) and `BayesOneYearFits` /
  `bayes_one_year_fits`, which now has `premium` for Meyers' views
  (`scale` is the ODP's only) (#280).
- **Behaviour change:** `Meyers::one_year` and `one_year_segments` run at
  most 2,000 one-year simulations by default (`Meyers::ONE_YEAR_SIMS`),
  not the model's `n_sims` (10,000 by default), since nearly every
  simulation of these models costs a moment match or a NUTS refit; the
  lifetime view keeps `n_sims`. A new `BayesOneYear::n_sims`
  (`Option<usize>`, `None` by default) sets the count for any Bayesian
  one-year view; `None` keeps `BayesOdp`'s and `BayesBf`'s own `n_sims`.
  In Python `n_sims=None` on `one_year` and `one_year_segments`, in R
  `one_year_sims = NULL` on `bayes_odp_one_year()`,
  `bayes_odp_one_year_segments()`, `bayes_bf_one_year()`,
  `meyers_one_year()` and `meyers_one_year_segments()`. Adding the field
  breaks a `BayesOneYear { .. }` literal without `..Default::default()`
  (#280).
- The ODP bootstrap, Mack's bootstrap and their one-year views follow
  `n_periods`, `drop_high` and `drop_low`. `OdpBootstrap` gets the three
  settings (volume-weighted chain ladder only): the fitted values are
  back-cast with the factors under the exclusions, an incremental cell has a
  residual only if the link ratio it closes is kept, and the pseudo factors
  average the kept links only. The scale follows chainladder-python's rule
  (the kept squared residuals over `N - p`), so it is biased low under
  exclusions (RAA, `n_periods = 3`: 694 against 984). Mack's bootstrap uses
  the settings it already took: its standard deviation under them is Mack's
  standard error under the same settings. The drops stay fixed on the
  observed triangle in the simulations. A one-year view takes the
  re-reserving method's exclusions; a bootstrap that sets different ones is
  an error naming both, and the mean of the claims development result is
  not zero under the exclusions. Merz and Wuthrich's closed form still
  rejects them. The geometric average stays rejected. In Python
  (`OdpBootstrap(n_periods, drop_high, drop_low)`) and R (`odp_bootstrap()`;
  `odp_one_year()`, `mack_bootstrap()` and `mack_one_year()` no longer
  raise) (#401, #434). **Breaking (Rust):** `OdpBootstrap` has three new public
  fields, so struct literals need `..Default::default()`; `Error` has a new
  variant, `ExclusionsMismatch`.
- `prospicio-reserving` has a `slow-tests` feature for its own test suite:
  the unit tests that sample with NUTS are ignored without it, and CI runs
  them in release (#279).
- `Compartmental` (models 1 and 2) in the Python and R diagonal backtest:
  `Compartmental.candidate(...)` and `compartmental_candidate()` go in the
  `models` of `diagonal_backtest`, and `outstanding_backtest` and
  `compartmental_outstanding_backtest()` score the held-out outstanding on
  the same fits. `CompartmentalCandidate` now owns its triangle and columns
  (no lifetime parameter, **breaking** for Rust code that named
  `CompartmentalCandidate<'_>`) and a clone shares its cache of fits.
- The one-year view of `Compartmental` over segments,
  `Compartmental::one_year_segments` (behind the `bayes` feature): each
  segment of a triangle is viewed as `Compartmental::one_year` views a
  single-segment triangle (its own premium column and outstanding cells,
  model 1 moment-matching by default and model 2 reweighting only with the
  warning that it is approximate, at most 2,000 simulations a segment,
  `max_refits` a budget of each segment) on the seeds of `fit_segments`, so
  a one-segment triangle's view is `one_year` on segment 0's streams. The
  segments' claims development results are joined by row into one joint
  result as `Compartmental::dependence` says: `Independent` as drawn,
  `RankCorrelation` by Iman-Conover on their totals (as `BayesOdp` and
  `Meyers` do); `Synchronized` is an error. The result is a
  `CompartmentalOneYearFits` (new): per-segment views, `to_long`, `totals`
  and `segment`. In Python `Compartmental.one_year_segments(triangle, paid,
  premium, *, outstanding=None, incurred=None, k_threshold=0.7, refit=None,
  max_refits=None, n_sims=None)`, returning a `CompartmentalOneYearFits`;
  in R `compartmental_one_year_segments()` with
  `compartmental_one_year()`'s arguments and `dependence` and `spearman`,
  returning a `compartmental_one_year_fits`.
- Development factors averaged over the latest periods and without the
  highest and lowest link ratios: `n_periods`, `drop_high` and `drop_low`
  on `Development` (chainladder-python's names), for the chain ladder, the
  four expected-loss methods and Mack. `n_periods` counts calendar
  diagonals, and an age with fewer link ratios uses them all. The drops
  rank within the kept link ratios and are skipped at an age where they
  would leave none, as Friedland's medial average does. The exclusions
  enter sigma and Mack's standard errors too, at parity with
  chainladder-python 0.10.1 and R ChainLadder's `MackChainLadder(weights
  = W)`. `DevelopmentFit::n_links` gives the number of link ratios behind
  each factor. The bootstraps and the one-year views reject them for now.
  In Python and R as `n_periods`, `drop_high` and `drop_low` (#336, #339, #403).
- A geometric average, `average = "geometric"`, for the chain ladder and
  the expected-loss methods; Mack and the bootstraps reject it, since it
  has no variance. (#403) **Breaking (Rust):** `Average` has a new variant and
  `Average::alpha` returns `Option<f64>`, `None` for it; `Error` has a new
  variant, `NotSupported`; `Development` and `DevelopmentFit` gain public
  fields (`n_periods`, `drop_high`, `drop_low`; `n_links`, `excluded`), so
  struct literals need `..Default::default()` (or the new fields).
- A selected pattern of factors to ultimate (or percents developed) may
  now go below 1 and need not be monotone, for negative development such
  as Friedland's XYZ Insurer reported pattern (#336, #403).
- `MackFit.cdr` is the property form of `claims_development_result()`,
  named as `OneYearFit.cdr`; the method stays as its alias (#214).
- `CapeCod`'s `trended_apriori` is documented at the valuation date's price
  level, so a treaty year needs more trend beyond it (#214).
- `Synchronized` dependence on a Bayesian model says that a posterior has
  no residuals to resample and points to `RankCorrelation` (#393).
- The ODP GLM's analytic prediction error: `OdpGlmFit::prediction_error`
  gives each origin's and the total reserve's process and parameter
  variance by the delta method, matching Taylor and McGuire's Table 5-4
  (CAS Monograph 3) to the unit. `OdpGlm` and `OdpGlmFit` in Python
  (`prospicio.reserving`) and R (`odp_glm()`, with a
  `predict_distribution()` method), single segment (#333, #436).
- The ODP GLM's residual diagnostics: `OdpGlmFit::residuals` gives each
  observed cell's actual, fitted, actual-to-fitted ratio, Pearson and
  deviance residuals, leverage and standardized residuals with its origin,
  age and calendar period, and `OdpResiduals::summary` groups them by
  origin, development or calendar period; Taylor and McGuire's Figure 6-22
  heat map (CAS Monograph 3) reproduces exactly. Python
  `OdpGlmFit.residuals()` and `residual_summary(by)`, R `fit@residuals`
  and `residual_summary(fit, by)` (#333, #438).
- The ODP GLM on a custom design: `OdpGlm::fit_design(triangle, column,
  design)` fits any design over the triangle's cells (one row per row of its
  `TriangleFrame`): an origin effect as a polynomial, development effects as
  a line with a kink, calendar trends, interactions. Taylor and McGuire's
  models 7-2, 7-10 and 7-14 (CAS Monograph 3, Tables 7-1, 7-3 and 7-5)
  reproduce to the printed digits, with their reserves, prediction errors,
  residuals and draws as for the cross-classified model. Python
  `OdpGlm.cells(triangle, column)` and `OdpGlm().fit(triangle, column,
  design=...)`; R `odp_glm_cells()` and `odp_glm(triangle, formula = ~ ...)`
  (#333).
- The ODP GLM with a gamma or Tweedie error: `OdpGlm::family` is
  `Family::Poisson` (the default, the ODP), `Family::Gamma` (variance
  `phi mu^2`, Taylor and McGuire's section 6.5) or `Family::Tweedie {
  power }` with `1 < p < 2`, each with the log link and Pearson's
  dispersion, on the cross-classified model or a custom design. The
  prediction error, residuals and draws follow the family. R
  `glm(family = Gamma(link = "log"))` and statmod's `tweedie(var.power =
  1.5, link.power = 0)` parity on GenIns and ABC. Python
  `OdpGlm(family="gamma")`, `OdpGlm(family="tweedie", power=1.5)`; R
  `odp_glm(triangle, family = "gamma")`, `family = "tweedie", power = 1.5`
  (#333, #445).

### Models

- `prospicio_bayes::elpd::psis(log_ratios, r_eff)`: Pareto smoothed
  importance sampling of any log importance ratios, public. It returns the
  smoothed log weights (unnormalized, the largest raw ratio shifted to 0)
  and the Pareto k, by the smoothing `loo` applies, with the tail length
  `min(ceil(0.2 S), ceil(3 sqrt(S / r_eff)))`; ratios that are all -inf
  (every weight zero) are an error. `loo` and `waic` are
  unchanged (#273).
- Cyclic smooths in `prospicio_glm::gam`: `PSpline::cyclic(column)`,
  with `period(lo, hi)`, is mgcv's `s(x, bs = "cp")`: the fit and its
  slope meet at the ends of the period, and new data outside it wraps
  around (mgcv parity). Python `Gam(glm, [{"column": "month", "bs": "cp",
  "period": (0, 12)}])`, R `gam_fit(..., bs = "cp", period = list(month =
  c(0, 12)))`. A GAM artifact with a cyclic smooth is format version 2;
  one without stays version 1 (#282).
- Monotone smooths in `prospicio_glm::gam`: `PSpline::increasing` and
  `PSpline::decreasing` are scam's `bs = "mpi"` and `"mpd"`, smoothed by
  GCV, UBRE or fixed parameters (scam parity). Python `{"column": "x",
  "bs": "mpi"}`, R `gam_fit(..., bs = "mpi")`. This completes the GAM
  scope of v0.6 (#282).
- Bayesian hierarchical credibility: `prospicio_bayes::credibility::
  HierarchicalCredibility` fits Bühlmann–Straub's model, or Jewell's
  hierarchy of it (groups in cohorts in regions...), as a normal
  random-effects model sampled with NUTS, the means integrated out in
  closed form so only the standard deviations are sampled. The premiums
  are the credibility formula averaged over the structure parameters'
  posterior; `predictive` draws risk premiums or next-period ratios.
  `credibility_premiums` gives the formula at given structure parameters:
  Bühlmann–Straub's and Bühlmann–Gisler's hierarchical premiums, matching
  `actuar::cm` at `1e-10`. Python `prospicio.credibility.hierarchical_credibility`,
  `credibility_premiums`; R `hierarchical_credibility()`,
  `credibility_premiums()`, `credibility_predictive()` (#304).
- Posterior predictive checks in `prospicio_bayes::ppc`: `check` (and
  `check_grouped`, `check_with`) compares test statistics of the data
  (mean, sd, extremes, quantiles, the share of zeros, or any function)
  with their distribution over replicated datasets, with posterior
  predictive p-values; `loo_pit` gives each observation's leave-one-out
  PIT under its Pareto-smoothed importance weights, randomized over ties,
  matching R `loo`'s `E_loo` at `1e-9`. `BayesGlmFit::replicate`,
  `posterior_predictive_check` and `loo_pit`. Python
  `BayesGlmFit.replicate`, `.posterior_predictive_check`, `.loo_pit`,
  `models.ppc_check`, `models.loo_pit`; R `bayes_replicate()`,
  `bayes_ppc()`, `bayes_loo_pit()`, `ppc_check()`, `loo_pit()` (#305).
- ONNX import in `prospicio_nn::onnx` (Rust, behind the default `onnx`
  feature): `OnnxModel::load` parses a network trained elsewhere
  (PyTorch, Keras) with Burn's ONNX parser `onnx-ir` and runs it in
  `f64` for the operators a tabular network exports (`Gemm`, `Linear`,
  `MatMul`, broadcasting arithmetic, the common activations, `Softmax`,
  `Concat`, `Gather` embeddings, reshapes and reductions), refusing
  others at load. `OnnxPredictor` binds graph inputs to design columns,
  reads the output as a mean or on a link's scale with the offset, and
  implements `Fitted` with process draws from a family. Matches
  onnxruntime within float32 rounding (#306).
- Python: the neural networks of `prospicio-nn` in `prospicio.models`:
  `Cann` and `AttentionCann` (fit on a `Design`, `predict`,
  `predict_distribution`, `correction`, early stopping; the attention
  CANN's `attention` gives a `TokenAttention` of per-row, per-head
  weights), and `OnnxModel` and `OnnxPredictor` for networks trained
  elsewhere (onnxruntime parity). The wheel links Burn through the
  bindings' default `nn` feature, which needs Rust 1.92 (#308).
- R: the same networks: `cann_fit()` and `attention_cann_fit()` on a
  formula (`predict()`, `predict_distribution()`, `network_correction()`,
  `attention_weights()`), and `onnx_model()`, `onnx_run()` and
  `onnx_predictor()` for networks trained elsewhere. The package builds
  Burn through the default `nn` feature and now needs Rust 1.92
  (`SystemRequirements`) (#309).
- Fitted networks save and load: `CannFit::to_json` / `from_json` and
  `AttentionCannFit::to_json` / `from_json` write versioned JSON
  artifacts (`risk_rs.cann_fit`, `risk_rs.attention_cann_fit`) with
  every weight by its path in the network, and read them back bit for
  bit; `input_hash` on both. Python `CannFit` and `AttentionCannFit`
  gain `to_json`, `from_json`, `input_hash` and pickling; R
  `save_model()` and `load_model()` take `cann_model` and
  `attention_cann_model`. The shared envelope helpers are now public in
  `prospicio_models::artifact` (#391).
- A GAM's log-likelihood and AIC: `GamFit::log_likelihood` and `aic`
  (`-2 ℓ + 2 edf`, the GLM's conventions), saved in its artifact; Python
  `GamFit.log_likelihood` and `.aic`, R `gam_model@log_likelihood` and
  `@aic` (#360). R gains `deviance_score()` for `cross_validate()` (#360),
  and `pit_from_draws()` and `pit_histogram()` as Python's (#382).
- The negative binomial GLM with its `theta` estimated:
  `prospicio_glm::negbin::NegativeBinomialGlm` alternates the GLM's IRLS
  with Newton's method on `theta` as `MASS::glm.nb` does, with `MASS`'s
  standard error of `theta`, the log-likelihood and an AIC that counts
  `theta` (parity on `quine`). Python `NegativeBinomialGlm` and the
  Tweedie GLM with its power estimated (`TweedieGlm`, `tweedie_profile`);
  R `glm_nb_fit()`, `tweedie_glm_fit()` and `tweedie_profile()` (#352).
- Generalized linear mixed models with random intercepts and slopes:
  `prospicio_glm::glmm::Glmm` fits the Poisson, gamma and Tweedie (fixed
  power) with the log link and one, nested (`Grouping::nested`) or crossed
  grouping factors, each with a random intercept and any random slopes
  (`Grouping::slope`, `without_intercept`) under an unstructured
  covariance, by the Laplace approximation or, for one factor with one
  term, by adaptive Gauss-Hermite quadrature (`Glmm::quadrature`).
  `GlmmFit` gives the fixed effects with their covariance, each term's
  standard deviation, each factor's correlations, every parameter with its
  covariance (glmmTMB's `theta`), the dispersion, the log-likelihood, AIC
  and BIC, and each level's modes with their conditional and prediction
  variances; `predict` gives a level the fit has not seen the population
  mean. At parity with glmmTMB and lme4's `glmer` (#358).
- The GLMMs in Python and R: `prospicio.models.Glmm` and `GlmmFit`, with
  grouping factors as a dict of labels or of `labels`, `slopes`,
  `intercept` and `correlated`, and R `glmm_fit()` with lme4's `(1 | g)`,
  `(1 + x | g)`, `(0 + x | g)`, `(1 + x || g)` and `(1 | a/b)` terms in
  the formula, returning a `glmm_model` with `sd`, `correlations`,
  `random_effects` and `predict()` (#358).
- Bayesian GLMMs by NUTS: `prospicio_bayes::glmm::BayesGlmm` samples the
  same models jointly with their random effects (non-centred, started at
  the Laplace fit), with normal priors on the coefficients, half-normal
  ones on the standard deviations and the dispersion and LKJ priors on the
  correlations. `BayesGlmmFit` gives the parameters' and the effects'
  draws, the summary with R-hat and ESS, each effect's posterior mean and
  sd, the Laplace fit and the posterior mean of new rows' means. In Python
  `prospicio.models.BayesGlmm` and `BayesGlmmFit`, in R
  `bayes_glmm_fit()` with the random terms in the formula (#358).
- Double GLMs: `prospicio_glm::dglm::DoubleGlm` fits a GLM for the mean
  and a gamma GLM with the log link for the dispersion, each on its own
  design, for the Gaussian, Poisson, gamma and Tweedie, by ML (the
  default, as `dglm`) or REML (`.reml()`). `DoubleGlmFit` gives both sets of coefficients
  with their covariances, the fitted means and dispersions, `dglm`'s
  `m2loglik`, the REML criterion and AIC. At parity with R `dglm` where it
  is right; where its mean step is not (a non-canonical link such as the
  gamma's or Tweedie's log, or an offset), with its loop corrected (#353).
- The double GLMs in Python and R: `prospicio.models.DoubleGlm` and
  `DoubleGlmFit`, fitted on a mean and a dispersion `Design`, and R
  `dglm_fit(formula, dformula, data, ...)`, `dglm()`'s order of arguments,
  returning a `dglm_model` whose `predict()` gives means or, with
  `type = "dispersion"`, dispersions (#353).
- Elastic-net coefficient bounds: `ElasticNet::lower_limits` and
  `upper_limits` bound each coefficient on the design's scale, as glmnet's
  `lower.limits` and `upper.limits` (every bound 0 makes a step basis
  monotone). The relaxed lasso: `ElasticNetFit::relax(design, y, gamma)`
  refits the kept columns without the penalty and blends, and
  `ElasticNet::cross_validate_relaxed` chooses `(lambda, gamma)` as
  `cv.glmnet(relax = TRUE)` (glmnet parity). Paths on nearly collinear
  columns, such as hinges at neighbouring knots, converge about fifty
  times faster. An artifact with bounds or a relaxed fit is format
  version 2; one without stays version 1 (#356).
- The elastic net's bounds and relaxed lasso in Python and R: Python
  `ElasticNet(lower_limits=, upper_limits=)`, `ElasticNetFit.relax` and
  `.gamma`, and `ElasticNet.cross_validate_relaxed` with its `RelaxedCv`;
  R `elastic_net_fit(lower_limits, upper_limits, relax = TRUE)`, `coef()`
  and `predict()` with `gamma`, and `elastic_net_cv(relax = TRUE, gamma)`
  (#356).
- Model-agnostic explanations that need only `predict()`: permutation
  importance (single columns or groups shuffled together, with a score's
  increase per feature and its percent of the largest), the pairwise
  interaction screen `L_A + L_B - L_AB`, and partial dependence, on one
  fitted model or averaged over folds like `cross_validate`. Python
  `prospicio.models.permutation_importance`, `interaction_screen` and
  `partial_dependence` on a dict of raw columns and a design builder, with
  `PermutationImportance`, `InteractionScreen` and `PartialDependence`
  (`combine` for folds whose designs differ); R `permutation_importance()`,
  `interaction_screen()` and `partial_dependence()` on a data frame. Both
  shuffle with the new `permutation(n, seed, stream)`
  (`prospicio_models::resample::permutation`), so they give the same values
  on the same rows (#355).
- Randomized quantile residuals (Dunn and Smyth): `GlmFit::quantile_residuals(design, y, seed)` and
  `metrics::quantile_residuals`, the normal scores of the randomized PIT, exact for the Gaussian,
  gamma and inverse Gaussian and drawn by seed for the counts and the Tweedie's zero; `statmod::qresiduals`
  parity on quine. Python `GlmFit.quantile_residuals()` and `models.quantile_residuals()`, R
  `residuals(m, type = "quantile", seed = 0)` and `quantile_residuals()` (#464).
- MARS knot selection for hinge terms: `prospicio_glm::mars::Mars` runs R earth's forward pass with
  `degree = 1` (hinge pairs, earth's minimum and end spans, thresholds and GCV, weights optional) and an
  optional backward pass by GCV; `MarsFit::add_terms` puts the knots into `Terms` as `numeric` and
  `hinges`. With `glm(family, link)` each step scores candidates on the GLM's working response and
  compares deviances. earth parity on the Chalk portfolio: the knots, RSS and GCV of default,
  weighted, `nk = 15` and pruned runs. Python `models.mars()` and `MarsFit`, R `mars_knots()` and
  `mars_formula()` (#465).

### Aggregate and reinsurance

- `Tower::on_grid` sets probabilities below machine epsilon to 0 in its
  ceded and net grids: the FFT round-off there made the exponential and
  Esscher premiums of a stop loss's net loss read the top of the grid
  (509.4 for *Pricing Insurance Risk*'s 50.420). `Grid::remove_fuzz(eps)`,
  Python `Grid.remove_fuzz()`, R `remove_fuzz()` (#367).
- `TowerModel::diagnostics` warnings print each position at six
  significant figures (`the piece from 1.28998`, not every digit of the
  float); Python `TowerModel.diagnostics()` and R `tower_diagnostics()`
  carry the same text (#276).
- Multi-year contract terms: `Tower::apply_term` applies a tower to
  consecutive years of the same simulated paths (one `EventSet` per year;
  `EventSet::term_years` splits one simulation into the years of a term),
  and `apply_aggregate_term` does the same on aggregate losses; the result
  has a `year` dimension. A profit commission can carry its deficits
  forward (`Layer::profit_commission_carry_forward`) and a sliding scale
  its deficits, credits or both (`Layer::sliding_scale_carry_forward`),
  to extinction or for a number of years, used up oldest first;
  `profit_commissions_over` and `ceding_commissions_over` give the
  commissions over consecutive years. Tower documents with a carry are
  format version 2. Python `Layer.with_profit_commission_carry_forward`,
  `with_sliding_scale_carry_forward`, `Tower.apply_term`,
  `apply_aggregate_term`, `EventSet.term_years`; R
  `with_profit_commission_carry_forward()`,
  `with_sliding_scale_carry_forward()`, `apply_tower_term()`,
  `term_years()` (#301).
- The normal power and Wilson–Hilferty approximations of a compound sum
  (Bahnemann, CAS Monograph 2, section 4.4), defined by their quantiles:
  `ApproximationKind::NormalPower` and `WilsonHilferty`; Python
  `CompoundMoments.approximate("normal_power")` and
  `"wilson_hilferty"`, R `moment_approximation(m, "normal_power")` and
  `"wilson_hilferty"` (#329).
- `audit_grid` and `audit_portfolio_grid` (Python
  `prospicio.aggregate.audit_grid`, R `audit_grid()`) audit an FFT grid as
  `aggregate` 1.2.0's `sharpen` does: each cell scored by six moment
  errors against the exact moments, the step doubled and halved around the
  center, the best cell that loses no mass taken, preferring fewer points.
  `GridAudit` keeps every cell and the reason for the choice. With
  `recommend_portfolio_grid`, a grid for several units. `aggregate`'s
  scores and choices on its books, to six digits (#317).
- A layer's annual terms can split the year's recovery pro rata across its events
  (`LimitAllocation::ProRata`, `Layer::allocation`): every event's recovery is scaled by the annual
  recovery after the terms over the one before them, instead of using the limit up in event order.
  The annual total is unchanged; the split by event, and so what an inuring stage sees, differs.
  Refused with reinstatements pro rata as to time; written to a tower's JSON only when set. Python
  `Layer(..., allocation="pro_rata")`, R `xol_layer(..., allocation = "pro_rata")` (#476, #493).
- Labels on simulated events, a peril or a class, carried through a tower (`EventSet::with_labels`,
  `from_long_labeled`, kept by `merge`): with labels `Tower::apply` gives gross, each layer's ceded
  loss and net by label, with the label dimensions after `kind` and `layer` and the annual premiums
  and commissions labelled `""`; under an annual limit the split follows the layer's allocation.
  Unlabelled results are unchanged. Python `EventSet.with_labels`, `from_long(..., labels=)`,
  `labels`, R `with_labels()`, `event_labels()`, `event_set_from_long(..., labels =)` (#475, #493).
- `Tower::apply_annual` applies a tower to plain annual losses, one per simulation, with no
  `EventSet` or `PredictiveDistribution` to build; a contract stated on the loss ratio (a cap and
  a sliding scale on subject premium) is a stop loss with `premium_rate(1, P)` and a sliding
  scale. Python `Tower.apply_annual`, R `apply_tower()` on a numeric vector (#477, #493).
- A vendor's year loss table read, checked and expanded:
  `prospicio_aggregate::ylt::YearLossTable` takes each row's year (from
  1), loss, event slot and labels, checks the losses, the years, repeated
  year and slot within the labels named (`check_unique`) and the expected
  label values (`check_values`), orders the rows by year and slot, and
  expands the years to a run's simulations by tiling (a whole multiple) or
  resampling each simulation from its own stream. The source file's hash
  (`ylt::hash_bytes`) is the events' `EventSet::input_hash` and every
  result's provenance input hash. Python `prospicio.aggregate.read_ylt`
  and R `read_ylt()` read CSV or Parquet (with pyarrow or arrow);
  `EventSet.from_ylt` and `event_set_from_ylt()` take columns (#484, #496).
- The docs say where Panjer and the FFT assume independence (the count
  independent of the severities, i.i.d. severities, independent units on a
  grid) and name the dependent alternatives: `fft_bivariate`, the clash
  model, a mixed count on a severity mixture and `reorder_groups` on
  simulations; in the crate docs, `aggregate.md` and the Python and R help
  for `panjer`, `fft`, `fft_auto` and `compound_distribution()` (#491).
- R: `moment_approximation()` also takes a `compound_moments()` result
  alone, `moment_approximation(m, "gamma")`; calls with a count and a
  severity are unchanged (#327, #348).

### Distributions and probability

- Iman–Conover with other reference scores and shuffled rows:
  `copula::iman_conover_with` takes `ImanConover { scores, shuffle_rows }`,
  with `Scores::StudentT(dof)` (more joint extremes than normal scores at
  the same correlation, Monograph 15 section 8.2.3, `aggregate`'s `dof`)
  or `Scores::Given`, and `shuffle_rows` to undo the first component's
  ascending order, now documented on `iman_conover`. Python
  `iman_conover(..., dof=, scores=, shuffle_rows=)`, R `iman_conover(...,
  dof, scores, shuffle_rows)`. `prospicio_math::special::student_t_quantile`
  (#378).
- Threshold diagnostics for peaks over threshold:
  `prospicio_prob::evt::threshold_diagnostics` gives, at each threshold,
  the mean excess with its standard error and the generalized Pareto
  fitted to the exceedances, with the shape, the modified scale
  `beta - xi * u` and their standard errors from the observed information,
  the numbers behind R `ismev`'s `mrl.plot` and `gpd.fitrange` (parity).
  `Gpd::fit_with_covariance` returns a fit with the covariance of
  `(xi, beta)`. Python `prospicio.risk.threshold_diagnostics` (a dict of
  columns) and R `threshold_diagnostics()` (a data frame) (#282).
- A results table's statistics in one call: `prospicio_prob::statistics::StatisticsGrid`
  gives the mean, SD, CoV, min, max, variance, the percentiles, TVaRs and
  mean plus or minus multiples of the SD under stable names
  (`"Percentile 99.5"`, `"TVaR 99"`, `"Mean + 2 SD"`), of a `Sampled` or of
  each component of a `PredictiveDistribution`. Quantiles by the inverted
  cdf (the default) or linearly as numpy and R `type = 7`
  (`QuantileMethod`), TVaR exact (the default) or as the integral of the
  linear quantile function (`TvarMethod`); `Sampled::var_with` and
  `tvar_with`, `risk::var_linear_sorted` and `tvar_linear_sorted`. Python
  `prospicio.risk.statistics` and `Sampled.var(p, method=)`,
  `.tvar(p, method=)`; R `statistics()` and `VaR(x, p, method = )`,
  `TVaR(x, p, method = )` on a `sampled` (#474, #492).
- A Spearman target for `reorder_groups`: `reorder_groups_with(dim,
  correlation, CorrelationKind::Spearman, seed)` converts the matrix to
  `2 sin(π ρ / 6)` before Iman-Conover, so the achieved rank correlation
  of the group totals meets it (the default stays the normal scores'
  correlation). `correlation_from_pairs` builds the matrix from a long
  table `(group, group, rho)` with every pair once, `groups` lists the
  groups in matrix order and `group_spearman` gives the achieved
  Spearman's rho with ties at their average rank. Python
  `reorder_groups(..., kind="spearman")`, `groups`,
  `correlation_from_pairs`, `group_spearman`; R `reorder_groups(..., kind
  = "spearman")` with a matrix or a three-column data frame, and
  `group_spearman()` (#481, #493).
- Any copula's dependence on groups already simulated:
  `PredictiveDistribution::reorder_groups_by_copula(dim, copula, seed)`
  sorts each group's rows by its total and gives them the ranks of a
  column of the copula's draws, so the totals take the t, Gumbel, Clayton,
  nested or vine copula's rank pattern and joint tails, rows moving whole
  as under `reorder_groups`. Python
  `PredictiveDistribution.reorder_groups_by_copula`, R
  `reorder_groups_by_copula()` (#482, #495).
- Risk ratios on draws: `prospicio_prob::statistics::RiskRatios` gives the
  Sharpe ratio (population SD), the Sortino ratio over the downside
  deviation or, as a reference pricing model computes it, the SD of the
  values below the threshold (`Sortino`), the Omega ratio of partial
  moments or of counts (`Omega`) and the TVaR ratio `(mean - t) /
  TVaR_q(-x)` under `TvarMethod`, about a threshold, of a `Sampled` or
  each component of a `PredictiveDistribution`. Python
  `prospicio.risk.risk_ratios`, R `risk_ratios()` (#486, #495).
- Items read at a driver's percentiles: `StatisticsGrid::co_statistics`
  reads each item on the simulation the driver's mean, percentile or TVaR
  selects (the stable order of the driver, `h = q (n - 1)` rounded by
  `IndexRule`: halves to even as Python's `round`, floor or ceil; the TVaR
  over `o[ceil(h):]`), and `co_components` reads every component of a
  `PredictiveDistribution` at one component's or the total's ranks.
  Python `prospicio.risk.co_statistics`, R `co_statistics()` (#487, #495).
- `PanjerClass` (a count chosen by mean and dispersion) forwards its third
  moment and cumulant, `cdf`, `quantile` and `sample` to its family. The
  third cumulant had fallen to the trait's default, which cancels at large
  means: compound skewness at 1,000 claims was 1.2e-7 off; it is now exact
  (#307).
- TVaR of every parametric severity: `Severity::tvar(p)`, `VaR(p) +
  E[(X - VaR(p))+] / (1 - p)`, infinite where the mean is (closed-form
  parity for the lognormal, Pareto and exponential). Python severities gain
  `var` and `tvar`; R's `VaR()` and `TVaR()` take every parametric severity
  and `VaR()` a `grid_distribution` (#366 item 2, #373, #375; #397).
- The covariance allocation of the margin:
  `AllocationMethod::CovarianceMargin` gives each unit its expected loss
  plus a share of `ρ(S) − E[S]` by covariance with the total (Kalkbrener's
  allocation; *Pricing Insurance Risk* Exercise 217 exact), beside
  `Covariance`, which spreads the whole measure by covariance. Python
  `capital(..., "covariance_margin")`, R
  `capital_allocation(..., "covariance_margin")`.
- The Shapley value of any cost, not only a distortion:
  `PredictiveDistribution::shapley_with(cost)` with a closure of the
  sub-portfolio's draws (a standard deviation premium, an expected
  utility). Python `prospicio.risk.shapley(pd, cost)` with a callable, R
  `shapley_allocation(x, cost)` with a function (#369).
- The haircut and equal risk allocations of an exogenous total (a
  premium, a capital amount) by stand-alone VaR, TVaR or EPD at one level:
  `PredictiveDistribution::haircut(total, measure, level)` scales the
  stand-alone measures at a given level, `equal_risk(total, measure)`
  finds the level at which they add up (*Pricing Insurance Risk*
  Exercises 205 and 206 exact). Python `prospicio.risk.haircut` and
  `equal_risk` (a `LevelAllocation`), R `haircut_allocation()` and
  `equal_risk_allocation()` (#369).
- Nested GLM tests: `prospicio_glm::nested::f_test(small, big)` and
  `likelihood_ratio_test(small, big)`, R `anova(small, big, test = "F")`
  and `test = "Chisq"` (parity on quine); `GlmFit::bic`, counting the
  coefficients as `aic` does; `metrics::vif`, variance inflation factors of
  a design's columns. Python `f_test`, `likelihood_ratio_test`, `vif` and
  `GlmFit.bic`; R `f_test()`, `likelihood_ratio_test()`, `vif()` and
  `glm_model@bic` (#351).
- Charts for comparing and validating models (CAS Monograph 5, chapter 7):
  `metrics::double_lift` (bands by the ratio of two models' predictions,
  relativities to each overall average), `loss_ratio_chart` (bands by
  predicted loss ratio against current premium), `roc` with the area
  under the curve, `confusion_matrix` and `normalized_gini`. Python
  `double_lift`, `loss_ratio_chart`, `roc`, `confusion_matrix`,
  `normalized_gini`; R `double_lift_table()`, `loss_ratio_table()`,
  `roc_curve()`, `confusion_matrix()`, `normalized_gini()` (#351).
- GLM diagnostics and prediction errors: `GlmFit::diagnostics` (response,
  Pearson, deviance and working residuals, working weights, hat values,
  standardized residuals, Cook's distances; R `glm` parity),
  `prediction_se` (as `predict(type = "response", se.fit = TRUE)`),
  `sum_prediction_error` (the RMSEP of a reserve by the delta method plus
  process variance), `gcv` and `log_likelihood_at` a held dispersion.
  Python methods of the same names on `GlmFit`; R `residuals()`,
  `hatvalues()`, `rstandard()` and `cooks.distance()` on a `glm_model`,
  and `glm_diagnostics()`, `prediction_se()`, `sum_prediction_error()`,
  `glm_gcv()`, `log_likelihood_at()` (#334).
- Rating-variable terms (CAS Monographs 5 and 16): `Terms::interaction`
  (numeric and factor in any combination, named as R's `a:b`), `poly` (raw
  powers), `hinges` (`max(0, x - k)`), `steps` (`1[x >= k]`), `bins` (a
  numeric column cut into right-closed bins and coded as a factor, labels
  as R's `cut`), `log` (`ln(x / base)`) and `ordinal` (an ordered factor in
  cumulative coding). A `Coding` rebuilds them on new data. Python
  `Terms.interaction`, `.poly`, `.hinges`, `.steps`, `.bins`, `.log`,
  `.ordinal`; in R they are formula terms (#350, #357).
- Terms that learn from the training data: `Terms::orthogonal_poly`, R's
  `poly(x, degree)` recurrence (parity, on new data too), and
  `natural_spline`, a natural cubic spline in the restricted cubic basis,
  which spans R's `splines::ns`: fitted values and predictions agree with
  `lm(y ~ ns(x, knots))`, coefficients differ. Python
  `Terms.orthogonal_poly` and `.natural_spline` (#350).
- Out-of-fold target encoding of a high-cardinality factor with
  credibility (CAS Monograph 16, chapter 6):
  `prospicio_models::encode::target_encode` gives each training row its
  level's actual-to-expected ratio from the other folds, shrunk to 1 by
  `z = n / (n + K)`, and a `TargetEncoding` from all rows for new data.
  Python `target_encode` and `TargetEncoding`; R `target_encode()` and
  `encode_target()` (#357).
- The worst VaR of a sum with unknown dependence by the Rearrangement
  Algorithm (Puccetti and Rüschendorf): `rearrangement::rearrange` on any
  columns and `worst_var` on `n` quantiles of each marginal, from a start
  given as is, rotated or shuffled by seed, so a result is reproducible
  (*Pricing Insurance Risk* Exercise 59 as its guide prints it). Python
  `prospicio.risk.rearrange` and `worst_var`, R `rearrange()` and
  `worst_var()` (#366).
- The third moment of a layer of any severity,
  `Severity::layer_third_moment(limit, attachment)`, by adaptive
  quadrature of the survival function (the limited third moment at
  attachment 0, the unlimited layer at an infinite limit); Python
  `layer_third_moment` on every severity, R `layer_third_moment()` (#329).
- A normal distribution, `prospicio_prob::Normal`, on the whole real line,
  with its closed-form TVaR `mu + sigma phi(z_p) / (1 - p)` (*Pricing
  Insurance Risk*, section 4.3.3), and the ogive of grouped data,
  `prospicio_prob::Ogive` (`new` from tabulated `(x, F)`, `from_counts`
  from counts per band), a severity whose limited moments, VaR and TVaR
  are exact band by band (Exercise 50). Python
  `prospicio.distributions.Normal` and `Ogive`, R `normal_distribution()`,
  `ogive()` and `ogive_from_counts()` (#366).
- A severity scaled and shifted, `prospicio_prob::Affine` (`scale * X +
  shift`, `aggregate`'s `10 * lognorm 1 + 20`), whose layer moments, LEV
  and stop loss stay exact from the inner severity's, saved as JSON with
  it. Python `prospicio.distributions.Affine`, R `affine_distribution()`
  (#318).
- `fit_severity` fits the Lomax, `S(x) = (1 + x / scale)^(-alpha)`
  (Bahnemann's Pareto, CAS Monograph 2), as a Burr with `gamma = 1`:
  `Family::Lomax`, Python `fit_severity("lomax", ...)`, R
  `severity_fit("lomax", ...)` (#328).
- Losses truncated from above: `LargeLosses::truncated_above(u)` conditions
  each loss on `r < X <= u` (claims kept only up to a bound), which
  `fit_severity` uses for every family, a censored loss included;
  `goodness_of_fit` conditions both sides on a bound common to every loss
  and refuses bounds that differ. The Pareto fits refuse such data rather
  than ignore it. Python and R `truncated_above` on `fit_severity` /
  `severity_fit` and `goodness_of_fit` (#328).
- Grouped losses: `prospicio_prob::grouped_fit::fit_grouped` fits the
  lognormal, gamma, Weibull, Burr or Lomax to counts in size bands by
  maximum likelihood or minimum chi-square, conditioned on the range of the
  bands (a deductible's truncation, a truncation from above), with
  standard errors from the grouped Fisher information and the chi-square
  test; `fit_lev_distance` fits by the minimum distance to empirical
  limited expected values (Bahnemann, CAS Monograph 2). Python
  `fit_grouped`, `fit_lev_distance`, `grouped_goodness_of_fit`; R
  `grouped_fit()`, `lev_distance_fit()`, `grouped_goodness_of_fit()`
  (#328).
- `Distortion::complement(s)`, `1 - g(s)` computed from `1 - s` so that it
  keeps its relative accuracy as `s` approaches 1 (#330).
- `distortion::calibrate` merges equal values before it solves, so a
  portfolio's totals capped at the assets count once: calibrating Wang on
  *Pricing Insurance Risk*'s 2^19-point Hurricane/SCS portfolio takes
  0.25 s, not about 9 s (#331).
- `SizeOfLoss` (Python `prospicio.distributions.SizeOfLoss`, R
  `size_of_loss()`), a severity from claim counts and loss totals by size
  band, with each band's claims at its average so the limited expected
  value is exact at the band edges. `ilf`, `loss_elimination_ratio` and the
  layer functions take it, and it saves as JSON: Werner and Modlin's
  LAS(100K) 77,046, ILF 1.59 and LER 0.135 (#338).
- The beta and Sichel mixings of mixed Poisson counts, `aggregate`'s
  `mixed beta`, `sichel`, `sichel.gamma` and `sichel.ig`:
  `Mixing::Beta { cv, max }` (the Poisson mean `max` times a beta
  variable), `Mixing::Sichel { cv, shape }` (a generalized inverse
  Gaussian of the given shape) and `Mixing::SichelSkewness { cv, skewness }`
  (the shape solved for a skewness), with `Mixing::sichel_gamma(cv, f)`
  and `Mixing::sichel_ig(cv, f)`; `MixedPoisson::gig` gives the solved
  parameters and `Mixing::cv` the coefficient of variation. At parity with
  `aggregate` 1.2.0 for the Sichel and `sichel.ig`, and with quadrature
  and SciPy where `aggregate` is wrong (its beta probabilities are off by
  up to 8e-9, and `sichel.gamma 0.4 0.3` solves to a count of mean 14.76,
  not 10). `prospicio_math::special::ln_bessel_k`, `ln K_nu(x)` for real
  order. Python `Count.mixed_poisson(..., mixing="beta", max=)`,
  `mixing="sichel"` with `shape=` or `skewness=`, `"sichel_gamma"` and
  `"sichel_ig"` with `f=`, and `Count.gig()`; R `mixed_poisson_count()`
  with the same arguments and `gig_parameters()`.
- `PredictiveDistribution::scale_to_totals` rescales each simulation's components pro rata to a new
  total (factor 1 when they sum to 0): a loss-ratio cap over several classes or a stop loss on a mix
  of perils carried back onto its components. Inside a tower, a cover on the annual total with
  `LimitAllocation::ProRata` on labelled events does the same. Python
  `PredictiveDistribution.scale_to_totals`, R `scale_to_totals()` (#478, #493).
- R: `survival()`, `layer_variance()` and `layer_second_moment()` on
  `lognormal()`; a new generic `layer_second_moment(dist, limit, attachment)`
  on every family with `layer_variance()` (the Pareto family, gamma, Tweedie,
  Weibull, log-logistic, inverse gamma, inverse Gaussian, Burr, beta,
  truncated, policy limits, mixture, custom); `std_dev()`, the standard
  deviation of anything with a `variance()` (#327, #270, #348).
- Python: `Lognormal.layer_second_moment(limit, attachment)` (#327, #348).

### Pricing

- Log-log interpolation of tabulated exposure curves:
  `TabulatedCurve::with_interpolation(x, g, Interpolation::LogLog)` runs
  the curve as a power law between points (the first piece stays
  straight) and refuses a table it would make non-concave, naming the
  point where the elasticity rises. Linear stays the default. Python
  `TabulatedCurve(x, g, interpolation="log-log")`, R
  `tabulated_curve(x, g, interpolation = "log-log")` (#282).
- R `pentagon()` returns the risk discount `d = M / (a - L)` too, as
  Python's `Pentagon.discount` (#365). `Portfolio::price` (Python
  `Portfolio.price`, R `natural_price()`) documents its two conventions,
  both `aggregate` 1.0.1's: a total exactly at the assets keeps its own
  weight in the linear allocation, and the bottom layer of capital takes
  the units' margins at `g'(1) / (1 - g'(1))` (#368, #379; #398).
- Casualty exposure rating in `prospicio_pricing::casualty`: a
  `CasualtyProfile` of policies (attachment, limit, share, premium, ELR,
  and a curve each: a severity, an `IlfTable` or an `ElfTable`), rated
  for a per-policy treaty in the ILF form (`rate`) or the frequency form
  (`rate_by_frequency`), with ALAE pro rata, on top of the capped loss,
  or in the severity (`Alae`), kept policy by policy so a tagged segment
  can be left out. Clark's workers compensation example reproduces
  exactly (13,695, 3.42%) (#312).
- Casualty exposure checks: `CasualtyProfile::occurrences_above(t)` (each
  policy's counts above a threshold from its own curve), `sweep` (the
  frequency form at each alpha of a Pareto from the threshold),
  `ParetoAnchor::fit` (the censored Pareto fit to the trended claims, its
  standard error and the exceedances it rests on), `expected_claims` and
  `count_test` (expected against observed claims at a few sizes, with
  the one-sided Poisson probability, `poisson_tail`), and
  `Prepared::without(ids)` and `Prepared::trended` for the burning cost
  with and without a segment (#390).
- Casualty exposure rating in Python and R. Python
  `prospicio.pricing.CasualtyProfile` (`rate`, `rate_by_frequency`,
  `exposure_factors`, `occurrences_above`, `sweep`, `expected_claims`,
  `count_test`), `IlfTable`, `ElfTable`, `CasualtyRating` (`rows`,
  `without`, `by_tag`), `ParetoAnchor.fit`, `poisson_tail`, and
  `PreparedLosses.trended` and `.without`. R `casualty_profile()`,
  `ilf_table()`, `elf_table()`, `casualty_rate()`,
  `casualty_rate_by_frequency()`, `casualty_occurrences()`,
  `casualty_sweep()`, `casualty_expected_claims()`,
  `casualty_count_test()`, `pareto_anchor()` and `poisson_tail()`. The
  ALAE treatment is a required argument (#396).
- The book's conventions for the natural allocation as settings:
  `Portfolio::price_with(g, a, PriceSettings { allocation, bottom_layer,
  atom })`. `AtomAtAssets::Lumped` puts an outcome whose total is exactly
  the assets with the defaults in the linear allocation, as *Pricing
  Insurance Risk* does (Example 235's 4.3 and 5.7, #368);
  `BottomLayer::Zero` gives the layer the loss always reaches no capital,
  Monograph 15's equation 8.5 (#379). The defaults stay `aggregate`'s,
  which 1.2.0 leaves unchanged from 1.0.1. Python `Portfolio.price(...,
  bottom_layer="none", atom="lumped")`, R `natural_price(..., bottom_layer
  = "none", atom = "lumped")`.
- The natural allocation's capital by unit no longer moves with the last
  bit of the distortion's parameter: each layer's capital per unit of
  margin, `(1 - g) / (g - S)`, is computed from `1 - S`, where it cancelled
  near `S = 1`. Under the CCoC each unit's capital is now its margin over
  `r` to rounding; on *Pricing Insurance Risk*'s gross Cat/Non-Cat case the
  lifted Cat capital is 197.62767 at `r = 0.1` and at the calibrated `r`
  (197.62748 or 197.62785 before, #330).
- `Portfolio::premium_bounds` (Python `Portfolio.premium_bounds`, R
  `premium_bounds()`) runs in about the time of one pricing: each knot's
  TVaR prices come from prefix sums and the best BiTVaR for each unit from
  a convex hull, with the same bounds as the search over every pair. On
  *Pricing Insurance Risk*'s Cat/Non-Cat grid (71,795 totals) it takes
  0.05 s; it did not finish in two minutes (#368).
- `Portfolio::allocation_set` (Python `Portfolio.allocation_set`, R
  `allocation_set()`) gives each unit's smallest and largest premium over
  the natural allocation set, every order of the outcomes whose totals
  capped at the assets tie; *Pricing Insurance Risk*'s Example 259 (6.2009
  to 6.2085) and Exercise 260 exact. A portfolio built from rows only
  (#368).
- `Portfolio::bodoff_price` (Python `Portfolio.bodoff_price`, R
  `bodoff_price()`) prices Bodoff's percentile layers by any distortion:
  each layer's cost and capital are shared in Bodoff's proportions, and the
  premiums add up to the price of `X ∧ a`; Bodoff's Thought Experiment 1
  under the CCoC gives the book's 24.8729 and 5.8635 (#368).
- `layer::censored_las` (Python `prospicio.pricing.censored_las`, R
  `censored_las()`) estimates the limited average severity at each policy
  limit from claims censored at their limits, layer by layer, one
  `SizeOfLoss` table per limit: Werner and Modlin's Table 11.6 layers
  77,046, 44,575 and 15,213 (#338).
- Return metrics on simulated cash flows (`prospicio_pricing::returns`): the NPV at an annual
  rate, the IRR searched on a grid with a flag for whether a root was found and the number of
  roots seen (the one nearest 0 kept), monthly or actual/365 offsets, MOIC, leverage of premium
  on capital and a fee tiered on the margin. Python `npv`, `irr` (`IrrResult`), `moic`,
  `leverage`, `tiered_fee` in `prospicio.pricing`; R `npv()`, `irr()`, `moic()`, `leverage()`,
  `tiered_fee()` (#480, #494).
- R: `portfolio_kappa(port, unit)` and `portfolio_assets(port, p)`, a
  `capital_portfolio`'s conditional expectations by unit and its assets at
  a capital standard, as Python's `Portfolio.kappa(unit)` and
  `Portfolio.assets(p)` (#322, #347).

### Excel

- Aggregate covers in the Excel add-in: `PRO.AGG.COVER`, a stop loss or
  any annual limit xs retention on the year's total, ground up, net of
  per-occurrence layers or on their ceded total, with the chances of
  attaching and exhausting, the ceded moments and the loss on line (at
  parity with `aggregate`'s `reins_stats_df`) (#404).
- Aggregate distributions in the Excel add-in: `PRO.AGG.STATS`, the
  annual total of a count (by mean and dispersion) and a severity, ground
  up or to a per-occurrence layer, with its moments, VaR and TVaR on an
  FFT grid sized automatically or by `step` and `points`, and
  `PRO.AGG.LAYERS`, per-occurrence layer statistics one column per layer;
  at parity with `aggregate`'s `reins_stats_df` and compound moments (#302).
- `PRO.BAYES.ODP`'s `prior_sd` help and the README warn that a tight
  prior lifts the late development columns toward the first column's
  level and raises the reserve (#407).
- `PRO.BAYES.ODP` in the Excel add-in: the Bayesian ODP chain ladder
  sampled by MCMC (NUTS, four chains on worker threads by default), with
  three views of one fit: the reserve exhibit, the parameters' posterior
  with R-hat and ESS, and the sampler's diagnostics and warnings. Recent
  fits are kept, so a sheet showing all three samples once. At parity
  with the same model in Stan on RAA and GenIns (#310).
- `PRO.BURNINGCOST` in the Excel add-in: experience rating from large
  losses, each accident year's trended losses through one or more layers
  (with annual aggregate deductibles and limits), developed by the year's
  excess factor and divided by its on-level premium, with the total and
  the mean loss cost; a reporting threshold drops losses the older years
  would not have reported. At parity with Clark's per-risk example (#300).
- `PRO.CLARK` and `PRO.CLARK.PARAMS` in the Excel add-in: Clark's growth
  curves, the LDF method or Cape Cod with an exposure column, log-logistic
  or Weibull, with the reserve's process, parameter and total standard
  errors and the fitted parameters; at parity with R ChainLadder's
  `ClarkLDF` and `ClarkCapeCod` (#290).
- Copulas: `PRO.COPULA.CDF` (a Gaussian or Archimedean copula's distribution function at points), `PRO.COPULA.SIM` (uniforms simulated from a Gaussian, t or Archimedean copula, reproducible by seed and drawn as the Python and R packages draw them) and `PRO.IMAN.CONOVER` (simulated columns reordered to a rank correlation, normal or t scores); mpmath parity.
- Classical credibility in the Excel add-in: the limited fluctuation
  standards (`PRO.CRED.STANDARD`, frequency, severity or pure premium, a
  column of probabilities against a row of tolerances giving the table)
  and the square root rule (`PRO.CRED.Z`), and the Bühlmann–Straub model
  (`PRO.BUHLMANN`, `PRO.BUHLMANN.PARAMS`) with the unbiased or iterative
  estimator and blank cells as missing; at parity with R's `actuar` (#297).
- `PRO.DISTORTION`, `PRO.DISTORTION.PRICE` and `PRO.TOWER.PRICE` take the distortions with several parameters, given in one range: the bi-TVaR (`bitvar`: `p0, p1, w`), the beta (`a, b`) and the weighted TVaR (`wtdtvar`: levels and weights as two columns); `PRO.TOWER.PRICE` also takes the capped families, with `r0` and the parameter in one range (`aggregate` parity).
- Distortions in the Excel add-in: `PRO.DISTORTION` (g(s) for
  `aggregate`'s families), `PRO.DISTORTION.PRICE` (the risk measure of
  outcomes or simulated draws) and `PRO.DISTORTION.CALIBRATE` (each
  family's parameter that gives a target premium), at `aggregate` parity.
- The Excel add-in is built and smoke-tested by CI (`.github/workflows/xll.yml`)
  and kept as the `prospicio-xll` artifact with the test workbook; a version
  tag attaches it to a draft GitHub release. It is signed when a
  code-signing certificate is set as a repository secret (#284).
- Extreme value theory in the Excel add-in: `PRO.EVT.THRESHOLDS` (the
  mean excess and the GPD's shape and modified scale at each threshold,
  with standard errors, R `ismev` parity), `PRO.EVT.FIT` (the GPD fitted
  above a threshold with its VaR and TVaR) and `PRO.EVT.HILL` (Hill's tail
  index and Pareto alpha).
- Link-ratio exclusions and the geometric average: the `average` argument of the chain-ladder, Mack, expected-loss and Mack bootstrap functions takes `"geometric"` or a row `kind, n_periods, drop_high, drop_low` (such as `{"volume",5,1,1}`, the latest five calendar periods with the high and low link ratio left out), and `PRO.ODP`, `PRO.ODP.SIMS` and `PRO.ODP.CDR` take the same row as a last argument (chainladder-python and R ChainLadder parity).
- The expected-loss methods in the Excel add-in: `PRO.EL`, `PRO.BF`,
  `PRO.BENKTANDER` and `PRO.CAPECOD`, on a triangle with a premium
  (exposure) column, each an exhibit with the a priori loss ratio,
  ultimate and reserve per origin and a total; at parity with
  chainladder-python on GenIns (#287).
- Exposure curves in the Excel add-in: `PRO.EXPOSURE.CURVE`,
  `PRO.EXPOSURE.SHARE` (limits, attachments and MPLs broadcast, so a risk
  profile's column of sums insured gives each band's share of a layer),
  `PRO.EXPOSURE.QUANTILE` and `PRO.EXPOSURE.STATS` on Swiss Re, MBBEFD and
  tabulated curves, and the Swiss Re `c` of a mean rate or of a layer's
  share (`PRO.SWISSRE.C`, `PRO.SWISSRE.C.LAYER`); at parity with mpmath's
  quadrature of the MBBEFD curves (#295).
- The rate indication in the Excel add-in: the loss ratio and pure
  premium methods' experience (`PRO.LR.EXPERIENCE`, `PRO.PP.EXPERIENCE`),
  the indicated change and rate (`PRO.INDICATED.CHANGE`,
  `PRO.INDICATED.RATE`), the permissible loss ratio, the trended present
  rates complement, a credibility-weighted estimate and the premium-based
  expense split (`PRO.PERMISSIBLE.LR`, `PRO.TRENDED.PRESENT`,
  `PRO.CRED.WEIGHTED`, `PRO.EXPENSES`); Werner and Modlin's Appendices A
  to C reproduced end to end (#299).
- Layer pricing in the Excel add-in: `PRO.LEV`, `PRO.LAYER`, `PRO.LAYER.CV`
  and `PRO.ILF` on a Pareto (optionally truncated) or lognormal severity.
  Limits and attachments can be ranges; a column of attachments against a
  row of limits gives a layer table from one formula (#281).
- `PRO.MACK.BOOT` and `PRO.MACK.BOOT.SIMS` in the Excel add-in: Mack's
  bootstrap (England, Verrall and Wuthrich) as an exhibit laid out like
  `PRO.ODP`'s and as its draws, with gamma, lognormal, normal or residual
  process error, or parameter error only (#286).
- Options on the Excel add-in's chain-ladder functions and `PRO.MACK`:
  selected factors (`selected`, `kind` and `weight`: age-to-age factors,
  factors to ultimate or percents developed, blended with the estimates)
  and Mack's rule for the last sigma (`sigma`, also on `PRO.MACK.BOOT`);
  appended as new last arguments, so saved formulas are unchanged (#288).
- The occurrence and aggregate PML curves in the Excel add-in:
  `PRO.AGG.PML`, by return period, the loss the year's largest occurrence
  exceeds (any Panjer count, at parity with `aggregate`'s `oep`) beside
  the annual total's VaR on the FFT grid.
- `PRO.ODP` in the Excel add-in: the ODP bootstrap exhibit (R's
  `BootChainLadder`), with the chain-ladder reserve and the simulated
  mean, SD, CV and percentiles per origin and in total, reproducible by
  seed, with gamma process error or parameter error only (#283).
- The ODP GLM on a sheet: `PRO.ODP.GLM` (reserves with their analytic process and parameter standard errors, RMSEP and CV, Taylor and McGuire's Table 5-4), `PRO.ODP.GLM.PARAMS` (coefficients, standard errors and dispersion) and `PRO.ODP.GLM.RESIDUALS` (residuals and leverage by cell, or the standardized residuals grouped by origin, development or calendar period); R `glm` quasi-Poisson parity on GenIns and ABC.
- `PRO.ODP.SIMS` in the Excel add-in: the ODP bootstrap's simulated
  reserves, one row per simulation with a column per origin and the total,
  the same draws `PRO.ODP` summarizes for the same seed (at most 100,000)
  (#285).
- The one-year view in the Excel add-in: `PRO.MACK.CDR` and
  `PRO.MACK.CDR.YEARS` (Merz and Wuthrich's CDR standard errors, at parity
  with R ChainLadder's `CDR()`), and `PRO.ODP.CDR` and `PRO.MACK.BOOT.CDR`
  (the simulated claims development result of both bootstraps, re-reserving
  with the chain ladder) (#289).
- The Pareto helpers in the Excel add-in: `PRO.PARETO.EXTRAPOLATE` (from
  one layer to a table of others), `PRO.PARETO.ALPHA`,
  `PRO.PARETO.ALPHA.FREQLAYER` and `PRO.PARETO.ALPHA.FREQS`, optionally
  truncated; at parity with the R package Pareto (#293).
- The piecewise Pareto (`"piecewise_pareto"`, thresholds and alphas as
  ranges, truncated on the last piece or the whole distribution) and
  Riegel's generalized Pareto (`"gen_pareto"`) as severity families in the
  Excel add-in, and `PRO.LAYER.VAR`, a layer's variance; at parity with
  the R package Pareto (#294).
- A prototype Excel add-in, `prospicio.xll`, for 64-bit Excel on Windows
  (`crates/prospicio-xll`, `docs/design/xll.md`): the chain ladder and
  Mack's model as worksheet functions (`PRO.CL`, `PRO.CL.LDF`,
  `PRO.CL.CDF`, `PRO.CL.ULTIMATE`, `PRO.CL.RESERVE`, `PRO.CL.FACTORS`,
  `PRO.MACK`, `PRO.VERSION`), built with `cargo xtask xll`. Not yet
  distributed; unsigned (#278).
- A cover's quote in the Excel add-in: `PRO.QUOTE`, the technical premium
  of a risk premium grossed up for expenses, brokerage and a fixed
  expense, its build-up, capital and return, the loss ratio, multiple,
  rate on line and payback, and the same cover at quoted premiums.
- Rate level and trend in the Excel add-in: on-level factors and the
  parallelogram's cells (`PRO.ONLEVEL`, `PRO.RATELEVEL`, from changes or
  printed levels, written or in-force), average written and earned dates
  for trend lengths (`PRO.AVGDATE`), exponential and linear trend fits
  (`PRO.TREND.FIT`) and dates on the half-month grid
  (`PRO.YEARFRACTION`); every date argument takes an Excel date or a year
  fraction. At parity with Werner and Modlin's chapters 5 and 6 and
  Appendices A and C (#298).
- `PRO.PROFILE` in the Excel add-in: an exposure-rated risk profile, each
  band's mean sum insured, expected claims, surplus cession and loss to a
  per-risk layer with a total, on one curve or a Swiss Re `c` per band,
  with sums insured spread between bounds (uniform, tilted or auto) and a
  surplus treaty underneath; it matches `RiskProfile` in Rust, Python and
  R (#296).
- Every parametric severity family in the Excel add-in: the gamma,
  Weibull, log-logistic, inverse gamma, inverse Gaussian, Burr and
  generalized Pareto join the Pareto and lognormal in `PRO.LEV`,
  `PRO.LAYER`, `PRO.LAYER.CV` and `PRO.ILF`, with new `PRO.SEV.CDF`,
  `PRO.SEV.SURVIVAL`, `PRO.SEV.QUANTILE`, `PRO.SEV.STATS` and `PRO.LER`.
  The layer functions' last argument, formerly `truncation`, is now `p3`
  (the same for the Pareto; the Burr's scale) (#292).
- Severity fits in the Excel add-in: `PRO.SEV.FIT` fits the lognormal,
  gamma, Weibull and Burr by maximum likelihood to a column of large
  losses with reporting thresholds, policy-limit censoring and weights,
  and the Pareto, piecewise Pareto and Riegel's generalized Pareto by the
  R package Pareto's estimators; the parameters come out in the order the
  severity functions take them, with standard errors, AIC and BIC, P-P and
  Q-Q against the product-limit estimate, and the body families compared
  (#413).
- The newer severity fits: the Lomax (`"lomax"`, alpha and scale) in `PRO.SEV.FIT` and every severity function, truncation from above in `PRO.SEV.FIT` (a last `upper` argument), `PRO.SEV.FIT.GROUPED` (a body family fitted to counts in size bands by maximum likelihood or minimum chi-square, with the chi-square test) and `PRO.SEV.FIT.LEV` (fitted by the minimum distance to empirical limited expected values); Bahnemann parity. `PRO.SEV.FIT(..., "compare")` now has a fifth row, the Lomax.
- Multi-year contract terms: `PRO.PROFIT.COMMISSION.TERM` and `PRO.SLIDING.SCALE.TERM` give each year's commission over a term, one term a row of ceded losses, with profit commission deficits and a sliding scale's deficits and credits carried forward, used oldest first, for a number of years or until used up.
- Contract terms in the Excel add-in: `PRO.SWING` (swing-rated and retro
  premiums), `PRO.SLIDING.SCALE` and `PRO.PROFIT.COMMISSION` at a range of
  losses, and `PRO.LAYER.TERMS`, a layer's premium, reinstatement premium
  and ceding and profit commissions in expectation over its annual loss,
  at `aggregate` parity.
- The time value of money in the Excel add-in: `PRO.PAYOUT.PATTERN`,
  `PRO.PAYOUT.STATS` and `PRO.PAYOUT.PRICE`, a payment pattern from
  shares, the share paid to date or a chain ladder's factors to ultimate,
  its discount factor, duration and discounted capital years, and a
  cost-of-capital price restated over the payout.
- Towers priced on a grid in the Excel add-in: `PRO.TOWER.PRICE`, the
  gross, each per-occurrence layer (with annual deductibles and limits),
  the layers' total, a stop loss on the net and the net, each priced on
  its own by a distortion (CCoC, PH, Wang, dual, TVaR, exponential), at
  parity with `aggregate`'s `reins_price_df` (#406).
- Triangle helpers in the Excel add-in: `PRO.TRI.INCREMENTAL`,
  `PRO.TRI.CUMULATIVE`, `PRO.TRI.LINKRATIOS` and `PRO.TRI.LATEST` (#291).

### Examples

- R versions of `one_year_view` and `reinsurance_pricing` as Quarto documents
  (`examples/*.qmd`), with the same numbers as the notebooks.
- `examples/reading_path.ipynb` and its R twin `reading_path.qmd`: a reading path
  through the guides, one small synthetic book carried from severity and claim
  count through the aggregate, a layer price, a rate indication, reserving and
  capital allocation, each station naming the guides to read next (#387).

### Guides

- `docs/guides/prospicio-for-aggregate-users.qmd`, the R twin of the guide for
  users of Mildenhall's `aggregate`: its twenty-minute tour run with the R
  package, every number equal to the Python guide's. CI's R job runs its
  chunks and checks every printed number (`R/prospicio/tests/test-guides.R`) (#314).
- New guide `prospicio-for-aggregate-users.md`: the twenty-minute tour of Mildenhall's `aggregate` package run in prospicio, with both libraries' numbers side by side, a DecL-to-prospicio table and the gaps.
- R twins of the two guides reproducing CAS Monograph 2, Bahnemann's
  *Distributions for Actuaries*: `distributions-for-actuaries-claim-size.qmd`
  and `distributions-for-actuaries-counts-aggregates.qmd`, every number equal
  to the Python guides', checked by `R/prospicio/tests/test-guides.R` (#325).
- Two guides reproducing CAS Monograph 2, Bahnemann's *Distributions for
  Actuaries*, with the monograph's printed numbers beside prospicio's:
  `distributions-for-actuaries-claim-size.md` (limited expected values, fits
  to grouped, censored and truncated data, excess severity and layers, the
  leveraging effect of inflation, increased limit factors with ALAE and risk
  loads, deductibles) and `distributions-for-actuaries-counts-aggregates.md`
  (Poisson, mixed Poisson and negative binomial counts, contagion, moment
  approximations against Panjer, the FFT and simulation, aggregate limits)
  (#324).
- R twin of the compartmental guide, `reserving-compartmental.qmd`: Gesmann
  and Morris' models 1 and 2 on company 337 with `compartmental()`,
  `compartmental_model_2()`, `compartmental_prior_predictive()`,
  `bayes_loo()` and the one-year views, every checked chunk printing the
  Python guide's text (#384).
- New guide `reserving-compartmental.md` on Gesmann and Morris' hierarchical
  compartmental reserving models 1 and 2 on company 337: paid and
  outstanding as two compartments, the prior predictive check, both fits
  with the paper's printed posteriors beside prospicio's (model 1 checked in
  CI, model 2 recorded), the fitted development and test diagonal, the
  reserve against the outcome, why their elpd_loo values do not compare,
  and the one-year view of both models (#381).
- `docs/guides/glm-ratemaking-goldburd.qmd` and
  `docs/guides/glm-ratemaking-goldburd-validation.qmd`, the R twins of the
  guides to Goldburd, Khare, Tevet and Guller's GLM monograph (CAS Monograph 5):
  every number equal to the Python guides'. CI's R job runs their chunks and
  checks every printed number (`R/prospicio/tests/test-guides.R`). The R gaps
  found are filed as #360.
- Two guides following Goldburd, Khare, Tevet and Guller's *Generalized Linear
  Models for Insurance Rating* (CAS Monograph 5) with `prospicio.models`:
  `glm-ratemaking-goldburd.md` (the GLM as a multiplicative rating plan, base
  levels, offsets and weights, frequency, severity and Tweedie families, the
  F-test, AIC and BIC, what prospicio does not support) and
  `glm-ratemaking-goldburd-validation.md` (continuous variables, interactions,
  residuals, holdout lift, double lift and loss ratio charts, Gini and ROC,
  stability and the elastic net), with the monograph's printed arithmetic
  beside prospicio's and the workflow run on `validation/data/glm_policies.csv` (#354).
- R twins of the two CAS Monograph 16 guides (Chalk, Deacon, Guillen and
  Martinelli, *From GLMs to Comprehensive Insurance Pricing*),
  `glm-to-comprehensive-pricing-chalk.qmd` and
  `glm-to-comprehensive-pricing-chalk-2.qmd`, with the same numbers as the
  Python guides (the gradient boosting ones included), run by
  `R/prospicio/tests/test-guides.R`. The Python guide's simulated portfolio is
  shipped as `examples/data/chalk_portfolio.csv` and `chalk_toys.csv`, written
  by `examples/data/make_chalk_portfolio.py`, so R reads numpy's draws.
- Two guides to CAS Monograph 16 (Chalk, Deacon, Guillen and Martinelli, *From GLMs to Comprehensive Insurance Pricing*): `docs/guides/glm-to-comprehensive-pricing-chalk.md` (chapters 3 to 6: pseudo-R2, penalized regression, step functions and GAMs, target encoding) and `docs/guides/glm-to-comprehensive-pricing-chalk-2.md` (chapters 7 to 10: correlated features, two-stage models, learning from a boosting model), with every printed worked example recomputed (#359).
- The docs site's front page links only the Python, R and Rust sites; the guides are in the Python site's User Guide and the R site's Articles.
- R twins of the CAS Monograph 15 chapter 8 and chapters 1, 2 and 7 guides,
  `capital-modeling-monograph-15-iman-conover.qmd` and
  `capital-modeling-monograph-15-practice.qmd`, with the same numbers as the
  Python guides, run by `R/prospicio/tests/test-guides.R`; the chapters 3 and
  4 R guide's "leaves out" list now points to them. R has no
  `pit_from_draws()` or `pit_histogram()` yet, so the practice guide writes
  them out (#382).
- `docs/guides/capital-modeling-monograph-15-iman-conover.md`: CAS Monograph
  15, chapter 8. Parameter uncertainty, Iman-Conover Examples 1 and 2 with
  the achieved correlations against sampling ranges, the algorithm by hand
  with normal and t scores, Iman-Conover against the normal copula, block
  Iman-Conover by `reorder_groups` (Table 8.4 exactly), capital by layer
  (Tables 8.8 to 8.10 exactly; three conventions for Table 8.11's CCoC and
  PH) and Bodoff's allocation (Table 8.12 exactly); gaps filed as #378 and
  #379 (#380).
- `docs/guides/capital-modeling-monograph-15-practice.md`: CAS Monograph 15,
  chapters 1, 2 and 7. The parts of a capital model mapped to prospicio,
  InsCo's Table 2.1 and funding equation, loss ratio, leverage and return by
  unit, reinsurance as a negative unit, the capital structure and the pro
  formas of Tables 2.2 to 2.4 for every outcome, back testing by PIT, and the
  platform checklist of section 7.3 answered for prospicio (#380).
- `docs/guides/capital-modeling-monograph-15.qmd`, the R twin of the guide
  that reproduces CAS Monograph 15's chapter 9 (InsCo's five calibrated
  distortions, the natural allocation, the 35 xs 65 stop loss and the
  correlated Auto, GL and WC book): every number equal to the Python guide's,
  the seeded Iman-Conover samples included. CI's R job runs its chunks and
  checks every printed number (`R/prospicio/tests/test-guides.R`) (#321).
- R twins `docs/guides/capital-modeling-monograph-15-theory.qmd` and
  `capital-modeling-monograph-15-applications.qmd` of the CAS Monograph 15
  chapters 3 to 6 guides, every printed number equal to the Python guides';
  the R gap (`pentagon()` has no risk discount) is #365 (#372).
- `docs/guides/capital-modeling-monograph-15-theory.md` and
  `capital-modeling-monograph-15-applications.md`: CAS Monograph 15 (Major
  and Mildenhall), chapters 3 to 6, on the InsCo example. VaR and TVaR by the
  monograph's algorithms, coTVaR, the pentagon, layer pricing, the five
  calibrated distortions and their weights, the natural allocation by hand
  and by `Portfolio`, the industry standard approach; then performance
  assessment, the 35 xs 65 reinsurance decision, new business and acquisition
  pricing, portfolio optimization by grid search, and the range of unit
  premiums by `premium_bounds`, with the monograph's printed values beside
  prospicio's (#364).
- New guide `capital-modeling-monograph-15.md`: CAS Monograph 15's InsCo example, reinsurance decision and correlated three-unit book reproduced in prospicio, with the monograph's numbers beside ours.
- `docs/guides/pir-price-allocation.qmd` and `docs/guides/pir-price-allocation-practice.qmd`,
  the R twins of the *Pricing Insurance Risk* Part III allocation guides, every
  number equal to the Python guides'. CI's R job runs their chunks and checks
  every printed number (`R/prospicio/tests/test-guides.R`) (#374).
- `docs/guides/pir-price-allocation.md` and `docs/guides/pir-price-allocation-practice.md`:
  Part III of Mildenhall and Major's *Pricing Insurance Risk* reproduced, the
  classical allocations, the natural allocation linear and lifted, margin and
  capital by unit, Bodoff's percentile layer of capital, pricing bounds, the
  Cat/Non-Cat case-study tables and chapter 19's reinsurance test, with the
  book's printed numbers beside prospicio's, checked in CI (#370).
- R version of the Pricing Insurance Risk case studies guide (`pricing-insurance-risk-case-studies.qmd`), checked by `R/prospicio/tests/test-guides.R`.
- New guide `pricing-insurance-risk-case-studies.md`: the case studies of *Pricing Insurance Risk* (Discrete, Tame, Cat/Non-Cat and Hurricane/SCS, gross and net of reinsurance) priced by five distortions and allocated to units in prospicio, with `aggregate` 0.30.1's numbers beside ours (#323).
- `docs/guides/pir-risk-measures.qmd` and `docs/guides/pir-portfolio-pricing.qmd`,
  the R twins of the guides to Parts I and II of Mildenhall and Major's
  *Pricing Insurance Risk* (risk measures; portfolio pricing): every number
  equal to the Python guides', run by `R/prospicio/tests/test-guides.R`. The R
  gaps found are `VaR()` on grids (#373) and `VaR()` and `TVaR()` on
  parametric severities (#375).
- `docs/guides/pir-risk-measures.md` and `docs/guides/pir-portfolio-pricing.md`:
  Parts I and II of Mildenhall and Major's *Pricing Insurance Risk* run in
  prospicio (risk measures, VaR and TVaR on the case studies, classical
  premium principles, the portfolio CCoC price, ruin and the natural scale,
  the five distortions and the Blend priced by unit), with the book's printed
  numbers beside prospicio's and every mismatch explained (#371).
- `cargo xtask r` shows an R article that `_pkgdown.yml` does not list under a last group, "More articles", instead of failing the site build.
- The R site lists the reading-path example among its worked examples, which the Pages build needs (it fails on an article missing from `_pkgdown.yml`).
- The R twins of the guides (`docs/guides/*.qmd`) and of the notebooks
  (`examples/*.qmd`) are pages of the R docs site, under "Articles", grouped
  as in `docs/guides/reading-list.md`. `cargo xtask r` stages them as pkgdown
  articles (the `.qmd` files stay the only source) and points their links to
  the Python guides at the Python site's pages. A guide's chunks are shown
  with the output that `test-guides.R` checks, not re-run; the two examples
  run in full, and the build fails if `reinsurance_pricing.qmd` reports a
  comparison outside its tolerance. The site index links to them (#388).
- New page `reading-list.md`: each source text, its guides, knowledge file and open issues.
- The guides README points to the reading-path notebook.
- `docs/guides/reserving-friedland.qmd`, the R twin of the guide that
  reproduces Friedland's *Estimating Unpaid Claims Using Basic Techniques*
  (development, expected claims, Bornhuetter-Ferguson, Benktander and Cape
  Cod on U.S. Industry Auto and XYZ Insurer): every number equal to the
  Python guide's, checked by `R/prospicio/tests/test-guides.R` (#344).
- `reserving-friedland.md`: Friedland's *Estimating Unpaid Claims Using
  Basic Techniques* (CAS) reproduced on its U.S. Industry Auto and XYZ
  Insurer data: age-to-age averages and selected factors, the development,
  expected claims, Bornhuetter-Ferguson, Benktander and Cape Cod techniques
  and the book's reasonableness checks, with its printed ultimates and IBNR
  beside prospicio's (#337).
- R version of the Meyers Monograph 8 guide, `reserving-meyers.qmd`: the
  same sections, checks and recorded numbers with `meyers()`, `bayes_loo()`,
  `meyers_one_year()`, `mack()` and `odp_bootstrap()`, checked by
  `R/prospicio/tests/test-guides.R` (#346).
- New guide `reserving-meyers.md` reproducing CAS Monograph 8, Meyers'
  *Stochastic Loss Reserving Using Bayesian MCMC Models*: the model sequence
  from Mack and the ODP bootstrap to CRC, CSR and CAY, the validation by the
  outcome's percentile, p-p plots and the KS test, and his printed results on
  group 353 beside prospicio's, with the Monte Carlo error of each (#343).
- `docs/guides/reserving-taylor-mcguire.qmd`, the R twin of the Taylor and
  McGuire (CAS Monograph 3) guide: the cross-classified ODP GLM, delta-method
  and parametric-bootstrap prediction errors, residual heat maps, reduced
  models and AIC, BIC and GCV with `glm_fit()`, `chain_ladder()`, `mack()` and
  `odp_bootstrap()`, every printed number equal to the Python guide's (#341).
- `docs/guides/reserving-taylor-mcguire.md`: Taylor and McGuire's *Stochastic
  Loss Reserving Using Generalized Linear Models* (CAS Monograph 3)
  reproduced. The chain ladder as a cross-classified ODP GLM (Tables 3-1 to
  3-5 and 5-1 exactly), the delta-method prediction error by accident year and
  in total (Table 5-4 exactly), the parametric bootstrap (Tables 5-5, 7-2, 7-4,
  7-6 within noise), residual heat maps, the reduced models with interactions
  (Tables 7-1, 7-3, 7-5) and AIC, BIC and GCV (Table 7-7), with the gaps filed
  as #333 and #334 (#335).
- The reading list and the README's R-twin table list the Monograph 15 chapters 1, 2, 7 and 8 guides and the compartmental reserving guide, with their R twins.
- R twins of the two Werner and Modlin ratemaking guides,
  `ratemaking-werner-modlin.qmd` and
  `ratemaking-werner-modlin-indications.qmd`, with the same numbers as the
  Python guides, run by `R/prospicio/tests/test-guides.R` (#345).
- Two guides reproducing Werner and Modlin's *Basic Ratemaking* (CAS study
  note), with the book's printed numbers beside prospicio's:
  `ratemaking-werner-modlin.md` (half-month dates and trend lengths, the
  parallelogram method with law changes, premium and loss trend fits, loss
  development with `prospicio.reserving`, expenses and the permissible loss
  ratio, limited fluctuation and Buhlmann credibility) and
  `ratemaking-werner-modlin-indications.md` (Appendices A to C end to end,
  chapter 11's increased limits and deductibles, what prospicio does not
  cover) (#340).

## 0.0.3 (2026-10-15)

### Breaking changes

- `PreparedLoss` gains `development`, `ultimate` and `fx`, and its
  `trended` is now the developed amount trended; code that builds or
  matches it in full must name the new fields (#224, #225).
- `CompartmentalPriors` has three new public fields (`ker_effect_sd`,
  `kp_effect_sd`, `development_effect_sd`); code that builds it in full
  adds them or uses `..CompartmentalPriors::gesmann_morris()` (#254).
- Rust: `Development` is no longer `Copy` or `Eq`; `ChainLadder`, `Mack`
  and the four expected-loss settings are no longer `Copy`;
  `Development`, `OdpBootstrap`, `MackBootstrap`, `DevelopmentFit` and
  `ChainLadderFit` gain public fields, and `Error` gains `Pattern` (#264).
- The exponential premium principle's value changes at small `k`: it kept
  its loading where it used to fall below the mean (#258).

### Distributions and probability

- Third raw moments: `Severity::third_moment()` (`None` where a family has
  no closed form, infinite where the moment diverges) and
  `Counting::third_moment()` with `Counting::third_cumulant()`, for
  compound moments to third order (#183).
- `aggregate`'s named counts: `EmpiricalCount::fixed`,
  `Binomial::bernoulli` and `NegativeBinomial::geometric`; Python
  `Count.fixed`, `Count.bernoulli`, `Count.geometric`; R `fixed_count()`,
  `bernoulli_count()`, `geometric_count()` (#202).
- TVaR of a grid and `tvar_threshold`, the level at which TVaR reaches the
  VaR at `p` (`aggregate`'s `tvar_threshold`): `Grid::tvar`,
  `Grid::tvar_threshold`, `natural::Portfolio::tvar_threshold`,
  `risk::{var_weighted, tvar_weighted, tvar_threshold}`. Python
  `Grid.tvar`, `Grid.tvar_threshold`, `Portfolio.tvar_threshold`; R
  `TVaR()` on a `grid_distribution` and `tvar_threshold()` (#202).
- `Distortion::family()` and `Distortion::parameters()`: a distortion's
  family and its scalar parameters by name (for example the `rho` that
  `calibrate` returns). Python `Distortion.family`, `Distortion.parameters`;
  R `d@parameters` (#210).
- A copula's distribution function, `Copula::cdf`: the Archimedean
  copulas' in any dimension (with `ArchimedeanCopula::inverse_generator`)
  and the Gaussian copula's in two, from a new bivariate normal cdf
  (`prospicio_math::special::bivariate_norm_cdf`, Genz's BVND, about
  `1e-15`); an error for the t copula. Python `cdf` on the copula classes;
  R `copula_cdf()` (#234).
- A distribution on finitely many values of either sign and any spacing,
  `prospicio_prob::Discrete`, for the rows of a P&L: equal values merged,
  the lower and upper quantiles, TVaR and the return-period table as
  `aggregate` 1.0.1's `GridDistribution`, `pmf` and skewness. Python
  `Discrete`; R `discrete_distribution()`, `quantile_upper()`,
  `discrete_skewness()` and `return_periods()` (#241).
- Nested (hierarchical) Archimedean copulas,
  `prospicio_prob::NestedArchimedeanCopula`: Clayton or Gumbel copulas
  joining groups of dimensions inside a weaker outer one, to any depth,
  with the distribution function and McNeil's sampling. Python
  `prospicio.risk.NestedArchimedeanCopula`; R
  `nested_archimedean_copula()` and `nac_node()` (#261).
- Vine copulas, `prospicio_prob::vine`: pair copulas (independence,
  Gaussian, Clayton, Gumbel, Frank, Joe, with rotations) with their
  conditional distributions and densities, and C- and D-vines built from
  them (log-density, inverse Rosenblatt transform, sampling), matching
  pyvinecopulib 1.0.1. Python `prospicio.risk.PairCopula` and
  `VineCopula`; R `pair_copula()`, `vine_copula()` and
  `copula_log_density()` (#262).
- A severity under a mix of policy limits, `prospicio_prob::PolicyLimits`
  (#213): `min(X, L)` with each limit's weight, exact layer moments from
  the base severity's and an atom at each finite limit, so it discretizes,
  compounds and saves as JSON like any severity. Python `PolicyLimits`; R
  `policy_limits_distribution()`.
- Standard errors of the Pareto fits from the observed information
  (#213): `Pareto::fit_with_standard_error` (truncated or not) and
  `PiecewisePareto::fit_with_standard_errors` (uncorrelated by piece).
  Python `Pareto.fit_with_standard_error`,
  `PiecewisePareto.fit_with_standard_errors`; R `pareto_standard_error()`,
  `piecewise_pareto_standard_errors()`.
- Maximum likelihood fits of the lognormal, gamma, Weibull and Burr to
  large losses with reporting thresholds (left truncation), policy limits
  (censoring) and weights (#194):
  `prospicio_prob::severity_fit::fit_severity`, returning the
  distribution, parameters, standard errors and covariance,
  log-likelihood, AIC and BIC. Python `fit_severity` and `SeverityFit`; R
  `severity_fit()`.
- Goodness of fit for large losses with reporting thresholds and
  censoring (#194): the product-limit (Kaplan–Meier) estimator with left
  truncation, `severity_fit::product_limit`, and
  `severity_fit::goodness_of_fit`, which sets any severity against it
  (P-P, Q-Q and the largest distance). Python `product_limit`,
  `goodness_of_fit`; R `product_limit()`, `goodness_of_fit()`.

### Aggregate and reinsurance

- The occurrence exceedance (OEP) curve and occurrence PMLs for any claim
  count, `prospicio_aggregate::pml::{occurrence_exceedance,
  occurrence_pml}`, and each simulated year's largest loss,
  `EventSet::maxima()`, matching `aggregate` 1.0.1's `oep` on Poisson
  books. Python `prospicio.aggregate`; R `occurrence_exceedance()`,
  `occurrence_pml()`, `annual_maxima()` (#182).
- Compound moments to third order by cumulants and the moment
  approximations of `aggregate`'s `approximate` (normal, gamma, lognormal,
  shifted gamma, shifted lognormal), `prospicio_aggregate::moments`.
  Python `prospicio.aggregate.compound_moments`; R `compound_moments()`,
  `moment_approximation()`, `approximation_cdf()`,
  `approximation_quantile()` (#184).
- Per-occurrence layer statistics, `aggregate`'s `reins_stats_df`: the
  chances of attaching, detaching and a loss in the year, the loss on line,
  and the moments of the excess count, the layer severity and the annual
  ceded loss (`prospicio_aggregate::occurrence_layer_statistics`); and
  each view of a tower on the grid priced under a distortion,
  `reins_price_df` (`TowerGrids::price`). Python
  `prospicio.reinsurance.occurrence_layer_statistics`,
  `TowerGrids.price`; R `occurrence_layer_statistics()`, `tower_price()` (#187).
- The senior and junior priority ladder for capital, `aggregate`'s
  `priority_epd_df` and `priority_kappa`: each unit's recovery and EPD
  ratio from the assets when it ranks ahead of the other units, pro rata
  or behind them, and where the shortfall falls given the total
  (`natural::Portfolio::priority`, `priority_kappa`); exact under any
  dependence for a portfolio built from scenarios. Python
  `Portfolio.priority`, `Portfolio.priority_kappa`; R `priority_ladder()`,
  `priority_kappa()` (#201).
- Eventual ruin of the classical surplus process by the
  Pollaczeck–Khinchine formula, `aggregate`'s `pollaczeck_khinchine` and
  `eventual_ruin`: `ψ(u)` on the severity's grid, the capital for a ruin
  probability, and the Lundberg exponent, with the severity capped, in
  excess or stopped (`prospicio_aggregate::ruin`). Python
  `prospicio.aggregate.eventual_ruin`; R `eventual_ruin()` (#201).
- Layer loss picks, `aggregate`'s `Aggregate.picks`: a severity grid
  reshaped so that its expected loss to each layer of a tower is a pick,
  rescaling the survival function within each layer and keeping the tail
  (`prospicio_aggregate::picks::layer_loss_picks`). Infeasible picks are
  an error. Python `prospicio.aggregate.layer_loss_picks`; R
  `layer_loss_picks()` (#201).
- Pricing bounds for other risks, `aggregate`'s `PricingBounds` and
  `Bounds`: the range of a risk's price over every distortion that prices
  a reference risk at a premium, with the BiTVaRs attaining it, and the
  envelope of those distortions, both exact
  (`prospicio_pricing::bounds`). Python `prospicio.pricing.PricingBounds`,
  `distortion_envelope`; R `pricing_bounds()`, `distortion_envelope()` (#201).
- The total cession of a stage with several layers on the grid,
  `TowerGrids::stage_ceded`, priced in `TowerPrice::stages`; its statistics
  (`aggregate`'s `Ceded` column), `occurrence_cession_statistics`; and an
  aggregate cover's statistics on any annual grid,
  `aggregate_layer_statistics`. Python `TowerGrids.stage_ceded`,
  `TowerPrice.stages`, `prospicio.reinsurance.occurrence_cession_statistics`,
  `aggregate_layer_statistics`; R `tower_on_grid()`'s `stage_ceded`,
  `tower_price()`'s `stage_<k>` rows, `occurrence_cession_statistics()`,
  `aggregate_layer_statistics()` (#201).
- Each unit priced alone against the book priced together,
  `aggregate`'s `Portfolio.price_stand_alone`
  (`natural::Portfolio::price_stand_alone`), and Denuit et al.'s (2025)
  comonotonic allocation, `make_comonotonic_allocations`
  (`natural::Portfolio::comonotonic_kappa`). Python
  `Portfolio.price_stand_alone` (`StandAlone`), `Portfolio.comonotonic_kappa`;
  R `price_stand_alone()`, `comonotonic_allocation()` (#202).
- A tower on an annual loss distribution, `Tower::on_annual_grid`
  (`AnnualGrids`): a quota share or stop-loss on a loss-ratio grid, with its
  expected sliding-scale and profit commission, each year's total treated
  as one loss. Python `Tower.on_annual_grid`; R `tower_on_annual_grid()` (#210).
- Risk-loaded prices on a grid at any capital standard,
  `risk_load::price_grid`: Python `prospicio.pricing.price` and R
  `risk_loaded_price()` take a grid, such as a layer's exact annual loss (#210).
- A cover's quote, `prospicio_pricing::quote::Quote`: the technical
  premium from a risk-loaded price grossed up for internal expenses,
  brokerage and a fixed expense, with the rate on line, payback, multiple
  and loss ratio, and `Quote::at` for what a quoted premium gives the
  reinsurer (its return on capital). Python `prospicio.pricing.Quote`; R
  `technical_quote()`, `implied_quote()` (#222).
- Experience rating from individual large losses,
  `prospicio_pricing::experience`: each loss trended to the prospective
  period by a rate or a factor per loss, a reporting threshold carried to
  the level at which every year is complete, each year's tower applied to
  the year's trended losses, the layer totals developed and divided by the
  premium (the burning cost), reproducing Clark's study note. Python
  `LargeLossExperience`, `PreparedLosses`, `BurningCost`; R
  `trend_large_losses()`, `burning_cost()` (#223).
- Experience rating: each known large loss developed to ultimate (IBNER)
  by a `DevelopmentPattern` at its age at the valuation date or by a factor
  per loss, a pattern estimated from each claim's valuations (the chain
  ladder on the claims seen at both ages), and each year's count IBNR
  factor from a count pattern (`YearBasis::from_count_pattern`).
  `PreparedLoss` gains `development` and `ultimate`, and its `trended` is
  the developed amount trended (**breaking** for code that builds or
  matches `PreparedLoss` in full). Python `DevelopmentPattern` and
  `prepare(..., development=)`; R `development_pattern()`,
  `development_pattern_from_history()`, `pattern_factor()` (#224).
- Experience rating: losses converted to the pricing currency at a stated
  rate or a rate per loss (`Experience::with_fx`), and an index
  (stability) clause on the treaty, full or severe inflation, with a
  franchise (`IndexClause`, `Prepared::burning_cost_indexed`), for covers
  whose terms are all per occurrence. `PreparedLoss` gains `fx`
  (**breaking** for code that builds or matches it in full). Python
  `IndexClause`, `LargeLossExperience(..., fx=)` and `burning_cost(...,
  index=, ratios=)`; R `index_clause()` and the `fx`, `index` and `ratios`
  arguments (#225).
- As-if history: each year's large losses as reported under the program in
  force that year, beside the trended losses under the proposed tower, to
  reconcile with the cedant's recoveries (`Prepared::as_if`, `AsIf`).
  Python `PreparedLosses.as_if`; R `as_if_history()` (#226).
- The time value of money in a price, `prospicio_pricing::payout`: payment
  patterns (from shares or from factors to ultimate such as a paid chain
  ladder's), discount factors, the share outstanding, and a one-period
  price restated over the payout with capital held while losses are
  outstanding (`price_over_payout`). Python `PaymentPattern`,
  `price_over_payout`, `PayoutPrice`; R `payment_pattern()`,
  `payment_pattern_from_development()`, `pattern_values()`,
  `price_over_payout()` (#228).
- Catastrophe model output: an event loss table with secondary uncertainty
  (a beta on each event's exposure), its occurrence exceedance curve and
  PMLs, and simulated years of events with each loss's event
  (`prospicio_aggregate::cat::EventLossTable`), and a year loss table in
  long form (`EventSet::from_long`). Python `EventLossTable`,
  `EventSet.from_long`; R `event_loss_table()`, `elt_oep()`,
  `elt_occurrence_pml()`, `simulate_elt()`, `event_set_from_long()` (#229).
- Event sets merged year by year (a catastrophe set with a non-catastrophe
  one, interleaved by time) and grouped into occurrences by an hours clause
  (`EventSet::merge`, `EventSet::grouped`). Python `EventSet.merge`,
  `EventSet.grouped`; R `merge_event_sets()`, `hours_clause()` (#231).
- Two lines hit by the same events: their joint annual loss by a 2-D
  compound FFT from a joint per-event severity
  (`prospicio_aggregate::bivariate::{fft_bivariate, JointGrid}`, with each
  line's marginal, the total, mixed moments and the correlation), and
  `aggregate`'s `clash` model, given by the expected events hitting line
  A only, line B only and both (`Clash`), matching `aggregate` 1.0.1.
  Python `fft_bivariate`, `JointGrid`, `Clash`; R `fft_bivariate()`,
  `clash_model()`, `clash_severity()`, `clash_aggregate()` (#233).
- Two lines whose losses in an event are coupled by a copula: the joint
  per-event severity as the copula's rectangle probabilities over the two
  marginals (`JointGrid::from_copula`, with `bivariate::triggered` for a
  line an event hits with some probability), for `fft_bivariate`,
  matching `aggregate` 1.0.1's copula `bivariate`. Python
  `JointGrid.from_copula`; R `copula_severity()` (#235).
- Renewal claim counts: the number of claims by a horizon when the waits
  between claims follow any law (`prospicio_aggregate::renewal::renewal_count`,
  a `Wait` that is a distribution or discrete waits, possibly defective,
  with waits of zero arriving in clusters), on `aggregate`'s wait grid or
  a given one, matching `aggregate` 1.0.1's `years ... wait ...`
  frequency. Python `Count.renewal`; R `renewal_count()` (#236).
- Eventual ruin for renewal claims: `ψ(u)` when the waits between claims
  follow any law and the premium comes in at `(1 + ρ)` times the expected
  loss rate, by the cepstral Wiener–Hopf factorization of the claim walk
  (`prospicio_aggregate::ruin::wiener_hopf`, returning `RenewalRuin`),
  matching `aggregate` 1.0.1's `wiener_hopf`. Python `wiener_hopf`; R
  `wiener_hopf()` (#237).
- The P&L ledger, as `aggregate` 1.0.1's `PnL`
  (`prospicio_aggregate::pnl::{Ledger, Group, Leg}`): signed legs in books
  that sell or buy cover over a source, every row (legs, side totals,
  results, running nets, spans and net-of blocks, grand rows, the covers'
  total impact) a sum at each atom with its exact distribution, the card,
  and the scenario columns that condition each row on the grand result.
  Python `prospicio.aggregate.Ledger`, `Group`, `Leg`; R `pnl_ledger()`,
  `pnl_group()`, `pnl_leg()` and `ledger_sheet()`, `ledger_card()`,
  `ledger_marginal()`, `ledger_legs()`, `ledger_result()`, `ledger_row()`
  (#242).
- Legs rebucketed on a step (`Leg::step`, with `Ledger::validation`
  comparing the exact and grid means), the ratio exhibit
  (`Ledger::ratios`: premium, loss, expense and result by block, ratios of
  means and means of ratios, shares) and the stack of several ledgers'
  results with their differences (`pnl::stack`), as `aggregate` 1.0.1's
  `bs`, `economic_ratios_df` and `stack_marginal_pnls`. Python
  `Leg(step=)`, `Ledger.validation`, `Ledger.ratios`, `stack`; R
  `pnl_leg(step =)`, `ledger_validation()`, `ledger_ratios()`,
  `ledger_stack()` (#244).
- The ledger of a seller's book and the annual covers it buys, as
  `aggregate` 1.0.1's `pnl` and `xpnl` builders
  (`prospicio_aggregate::pnl::{Book, Expense, Face, derive_premium}`):
  consolidated (the net position over the net loss), walked (one group
  per stage of the tower) or peeled (one group per layer, top down or
  bottom up), with expenses on a fixed, premium or loss basis and
  `derive premium`. `pnl::Source` now keeps probabilities that already
  sum to 1 (to `1e-12`). Python `Book`, `Expense`, `derive_premium`; R
  `pnl_book()`, `pnl_expense()`, `book_ledger()`, `derive_premium()`
  (#245).
- Occurrence covers in the P&L ledger: a joint source of the annual
  gross and occurrence-ceded loss (`pnl::Source::joint`,
  `pnl::occurrence_source` by a 2-D FFT of each claim and its cession,
  `aggregate`'s `occ_bivariate`), legs of both coordinates
  (`pnl::Leg::of2`), and `Book::occurrence_ledger`: the walk through the
  occurrence covers and then aggregate covers on their net, the peel and
  the consolidated face, matching `aggregate` 1.0.1. Python
  `occurrence_source`, `Book.occurrence_ledger`; R `occurrence_source()`,
  `book_occurrence_ledger()` (#246).
- Variable terms in the P&L builders: a swing-rated premium, a
  sliding-scale or profit commission and a loss corridor booked as legs
  at each atom from the layer's own terms, on every face; retro rating of
  the book (`Book::retro`); and `pnl::pnl_program`, the premium and each
  layer's deposit from target combined ratios, with `size_premium` and
  `round_premium`, matching `aggregate` 1.0.1. The builders no longer
  refuse loss-sensitive terms (reinstatement premiums still are). Python
  `Book(retro=)`, `pnl_program`, `size_premium`, `round_premium`; R
  `pnl_book(retro =)`, `pnl_program()`, `size_premium()`,
  `round_premium()` (#247).
- Reinstatement premiums in the P&L ledger: an occurrence cover of one
  layer with annual terms and paid reinstatements over the joint of the
  gross loss and its unlimited annual cession, its recovery `A(R)` and
  premium `D + h(R)` varying with the year on every face, and an
  aggregate cover behind it, matching `aggregate` 1.0.1. Annual covers
  now refuse paid reinstatements with a pointer to
  `Book::occurrence_ledger` (#248).
- `pnl::pnl_program` also respells each priced deposit as a rate
  (`Program::rates`, `aggregate`'s `premium_style='rate'`), and
  `pnl::pnl_program_stated` prices an engine that states its own technical
  premium; `ProgramLayer` says its tier. Python `pnl_program_stated` and a
  `rates` entry; R `pnl_program_stated()` and `rates` (#249).
- The P&L's consolidated face books a loss-basis expense at each year's
  gross loss, so its margin is the walk's net margin year by year (the
  mean is unchanged; its spread now includes the expense's).
  `Book::expense_at_expected_loss` keeps the expected-loss booking of
  `aggregate`'s guaranteed-cost builder. Python
  `Book(expense_at_expected_loss=)`; R `pnl_book(expense_at_expected_loss
  =)` (#250).
- The stitched peel of several occurrence layers, `aggregate`'s `xpnl ...
  peel` with two or more occurrence layers: `Book::occurrence_peel` builds
  every row as its own exact marginal (compounds of per-claim maps, and
  pushforwards for aggregate covers behind them) through
  `pnl::Ledger::stitched`; the mean column foots, the other statistics and
  the card are each row's own, with no scenario columns. Python
  `Book.occurrence_peel` and `Ledger.is_stitched`; R
  `book_occurrence_peel()` and `ledger_is_stitched()` (#251).
- `PredictiveDistribution::select(dim, keys)`: the components with given
  values on one dimension, joint structure kept, so a tower's ceded part
  can be joined to a book (#193). Python `PredictiveDistribution.select`, R
  `select_components()`; `Tower.apply`'s docs now warn against summing over
  `kind`.
- Tower matching diagnostics (#211): `TowerModel::diagnostics` reports
  alphas below a minimum, jumps between neighbouring alphas and an
  infinite mean, and `fit_references_bounded` keeps the alpha between
  reference points within bounds; `fit_references` no longer says
  `references = NaN` when it refuses. Python `TowerModel.diagnostics()` and
  `fit_references(..., alpha_bounds=)`; R `tower_diagnostics()` and
  `fit_references(alpha_bounds =)`.
- Exposure-rating helpers (#212): `TabulatedCurve::from_severity` (a
  severity's exposure curve, tabulated where it bends),
  `Mbbefd::swiss_re_for_mean_rate` and `swiss_re_for_layer_share` (the
  Swiss Re `c` calibrated to a mean destruction rate or to one layer's
  share), and `layer::layer_cv` (the CV of a layer's loss per loss that
  reaches it). A risk profile's band may start at 0, and
  `Band::with_spread_bounds` keeps the band's sum insured as the mean
  when it can. The Python and R risk profiles now warn when the default
  uniform spread moves a band's mean, and take `spread="auto"`. Python
  `TabulatedCurve.from_severity`, `Mbbefd.swiss_re_for_mean_rate`,
  `Mbbefd.swiss_re_for_layer_share`, `layer_cv`; R
  `tabulated_curve_from_severity()`, `swiss_re_for_mean_rate()`,
  `swiss_re_for_layer_share()`, `layer_cv()` and
  `risk_profile(spread = "auto")`.
- Small fixes from the guides (#214): `LimitedFluctuation::p` and `k`
  (Python `LimitedFluctuation.p`, `.k`); `year_fraction`'s docs warn
  against assigning accident years with it; the exponential premium
  principle keeps its loading at a very small `k` (it fell below the
  mean at `k = 1e-12`); `Portfolio::epd` no longer returns a tiny
  negative ratio.

### Examples

- `examples/reinsurance_pricing.ipynb` prices an occurrence tower, a
  program and a share, an aggregate limit with reinstatements, stop loss and
  aggregate deductible, retro, swing, profit commission and sliding scale,
  and distortion premiums, and compares 343 results (321 independent
  comparisons and 22 consistency checks) with Mildenhall's `aggregate` 1.0.1 (reference file `validation/reference/re_pricing_aggregate.csv`) (#186).
- The notebooks in `examples/` are committed without outputs, and an
  nbstripout git filter (`.gitattributes`; setup in `examples/README.md`)
  keeps a local run out of commits; the docs site executes them and
  publishes their results, with the guides, in the Python site's User Guide (#215).
- `examples/submission_evaluation.ipynb` evaluates a synthetic per-risk
  excess of loss submission end to end, from the raw files (premium and rate
  changes, a large-loss listing, a loss triangle, a risk profile, treaty
  terms; generated by `examples/data/make_submission.py`) to a decision to
  quote, counter, decline or refer to the portfolio view: on-level premium
  and trend, chain ladder and Cape Cod, large-loss development, trend and a
  Pareto fit with truncation and censoring, experience and exposure rating
  blended by credibility, the program on the grid, risk metrics, technical
  premium against the broker's quote and against one price of risk,
  sensitivity and parameter uncertainty, and the estimates against the
  generator's true parameters (`examples/data/answer_key.json`). It needs a
  prospicio newer than 0.0.2 (#217).
- `examples/submission_evaluation.ipynb` uses the same features in place of
  by-hand steps, and `examples/reinsurance_pricing.ipynb` checks calibrated
  distortions through `Distortion.parameters` (#232).

### Guides

- `docs/guides/reinsurance-price.md`, "What a reinsurance price is": the pricing pentagon, an excess of loss layer's technical premium and reinstatements, where a layer sits in a tower, a quota share's technical commission with a sliding scale and a profit commission, how price follows a risk profile, a contract alone and in a book, soft and hard markets, and what the model leaves out. CI runs its code and checks every printed number (`python/tests/test_guides.py`) (#203).

- Six "when to use what" guides in `docs/guides/`: `choosing-a-method.md` (the map from a situation to the method and the calls), `risk-loads-and-distortions.md`, `experience-and-exposure-rating.md`, `aggregate-distributions.md`, `severity-and-frequency.md` and `reserving-methods.md`. CI runs their code and checks every printed number (`python/tests/test_guides.py`); `docs/guides/README.md` lists them (#216).
- The guides and notebooks use the features from #193, #194 and #211 to
  #214: `PredictiveDistribution.select` for a tower's ceded part,
  `fit_severity` and `goodness_of_fit` for the body,
  `Pareto.fit_with_standard_error`, `TowerModel.diagnostics` and
  `alpha_bounds`, `TabulatedCurve.from_severity`, the Swiss Re `c`
  calibrations, `layer_cv`, `PolicyLimits` in the submission evaluation,
  and an explicit `spread` on risk profiles with bounds. The gaps tables
  keep #192 and clash across more than two lines (#265).
- The pricing, experience and exposure rating, risk load, distribution,
  severity and reserving guides, and the method map, use the current API:
  large-loss preparation with currency, development, trend and an index
  clause, as-if history under past programs, payment patterns and the price
  over the payout, event loss tables and year loss tables, the quote,
  `price` on a grid at a capital standard, a distortion's `family` and
  `parameters`, and towers on an annual loss grid. The list of what the
  library does not do yet keeps only the open issues (#232).

### Reserving

- The one-year view of both bootstraps accepts a bootstrap tail, which
  must equal the re-reserving method's tail: an origin whose tail step falls
  in the year closes at its simulated ultimate, and the tail's parameter
  error is drawn as in the lifetime view. R gains `bootstrap_tail`,
  `tail_std_err` and `tail_sigma` on `odp_one_year()` and
  `mack_one_year()` (#176).
- The Bayesian chain ladder, `prospicio_reserving::bayes::BayesOdp`, behind
  a new `bayes` feature of `prospicio-reserving` (on in the umbrella's
  `bayes` feature; the default build and the WASM scope are unchanged):
  England and Verrall's over-dispersed Poisson model with log-linear
  origin and development effects, normal priors and the chain ladder's
  Pearson scale plugged in, sampled with NUTS on a scale whitened at the
  posterior mode (target acceptance 0.95 by default). Reserves are a
  `PredictiveDistribution` by origin, as the ODP
  bootstrap's, with Gamma process error or none; the fit carries
  the posterior draws, R-hat, ESS and divergence warnings, and PSIS-LOO.
  Checked against the same model in Stan (CmdStan 2.39.0) on GenIns and
  RAA, and against the chain ladder and the ODP bootstrap on GenIns
  (`docs/design/reserving-bayes.md`). In Python as
  `prospicio.reserving.BayesOdp` and in R as `bayes_odp()`, for a
  single-segment triangle, with the posterior summary, the long tables,
  PSIS-LOO (`BayesOdpFit.loo()`, R's `bayes_loo()`), and failed
  diagnostics raised as a Python `UserWarning` or an R `warning()` (#188).
- Meyers' correlated chain ladder (CRC) and changing settlement rate (CSR)
  models, `prospicio_reserving::bayes::Meyers` with `MeyersModel::{Crc,
  Csr}`, behind the `bayes` feature: log-normal cumulative values with
  premium from a measure column, his priors and his floor on each variance
  step, sampled with NUTS on a dense scale from a pilot run. Ultimates and
  reserves are `PredictiveDistribution`s by origin; the fit carries the
  model (`MeyersFit::model()`), posterior draws, diagnostics and PSIS-LOO
  on Meyers' log scale. Checked against Meyers' own Stan code
  (transcribed, CmdStan 2.39.0) and his printed results on his group 353 Commercial Auto data, now in
  `validation/data/clrd_comauto_353.csv` (`docs/design/reserving-bayes.md`,
  PR 3). In Python as `prospicio.reserving.Meyers` and in R as `meyers()`,
  for a single-segment triangle, with the ultimates and reserves, the
  posterior summary, the long tables, PSIS-LOO (`MeyersFit.loo()`, R's
  `bayes_loo()`), and failed diagnostics raised as a Python `UserWarning`
  or an R `warning()` (#200).
- The Bayesian Bornhuetter–Ferguson, `prospicio_reserving::bayes::BayesBf`,
  behind the `bayes` feature: England, Verrall and Wüthrich's (2012) ODP
  model with a gamma prior on each origin's row parameter (mean `apriori`
  times exposure from a measure column, coefficient of variation `cv`,
  flat when infinite) and a vague prior on the unnormalised development
  pattern, so the expected ultimate is the row parameter times the
  pattern's sum and `apriori` is a loss ratio only when that sum is 1.
  A flat prior gives the Bayesian chain ladder; a tight one EVW's
  strong-prior limit, Mack's Bornhuetter–Ferguson with the raw pattern,
  which is the classical one only when the prior ultimates are the chain
  ladder's. Checked against the same model in Stan on GenIns with premium
  and on EVW's triangle, now in `validation/data/evw2012.csv`, and against
  their printed totals (`docs/design/reserving-bayes.md`, PR 4). The mode
  finder of the Bayesian models no longer stalls under a tight prior. In
  Python (`prospicio.reserving.BayesBf`, `fit(triangle, column, exposure)`)
  and R (`bayes_bf()`), for one segment, with the fit's `exposure` and
  `prior_ultimate`, the posterior summary, the long tables, PSIS-LOO and
  failed diagnostics raised as a Python `UserWarning` or an R `warning()` (#208).
- `BayesOdp` over segments and in the diagonal backtest
  (`docs/design/reserving-bayes.md`, PR 2): `BayesOdp::fit_segments`
  fits each segment's own posterior into a joint `BayesOdpFits`, with
  `SegmentDependence::Independent` (each segment on its own derived
  seeds) or `RankCorrelation` (Iman–Conover, as in the bootstraps);
  `Synchronized` is an error, since a posterior has no residuals to share.
  A bad `RankCorrelation` matrix (the wrong size for the segments, not
  symmetric, or not positive definite after `2 sin(pi rho / 6)`) fails
  before any sampling; the bootstraps now also report a matrix that is not
  positive definite as `InvalidSetting`.
  `BayesOdp` implements `TriangleModel`, so `diagonal_backtest` scores it
  next to the ODP GLM, with log predictive densities for stacking. The
  posterior mode's Newton method now also stops at the rounding floor on
  very large values (a line summed over companies). In Python,
  `BayesOdp(dependence=..., spearman=...).fit_segments()` returns a
  `BayesOdpFits` (joint reserves, frames, `diagnostics_frame()`,
  `segment(...)`); in R, `bayes_odp_segments()` returns a
  `bayes_odp_fits` (#207).
- Meyers' correlated accident year model (CAY), `MeyersModel::Cay`: CRC
  with `rho` times the previous origin's residual at the same age added to
  each mean (a moving average of order 1 down each age's column, so
  neighbouring origins correlate), Meyers' `Beta(2, 2)` prior on
  `(1 - rho) / 2` (`Meyers::rho_shape`, default 2), and ultimates drawn
  origin by origin down the oldest age. Checked on group 353 incurred
  against Meyers' own `CAY.R` Stan code (transcribed, CmdStan 2.39.0),
  including the correlation of neighbouring origins' reserves, and against
  his printed results (`docs/design/reserving-bayes.md`, PR 5). In Python
  `Meyers("cay", rho_shape=2.0)` and in R
  `meyers(..., model = "cay", rho_shape = 2)`; `rho_shape` follows
  `gamma_sd` in both signatures (#218).
- Meyers' models (CRC, CSR and CAY) over segments and in the diagonal
  backtest (`docs/design/reserving-bayes.md`, PR 6), in Rust:
  `Meyers::fit_segments(triangle, column, premium)` fits each segment's
  own posterior into a joint `MeyersFits` (ultimates and reserves, with
  `to_long`, `totals`, `development_table` and `segment`), with
  `Meyers::dependence`, a new field: `Independent` (each segment on its own
  derived seeds) or `RankCorrelation` (Iman–Conover on the reserves, each
  segment's ultimates moving with them); `Synchronized` and a bad matrix
  fail before any sampling. `Meyers` implements `TriangleModel`
  (`meyers_crc`, `meyers_csr`, `meyers_cay`): it rebuilds each origin's
  cumulative values from the train increments, reads premium from the
  frame's exposure, simulates each origin's path jointly (a test
  increment is the difference of consecutive values on one path) and gives
  the log-normal log predictive density of a held-out diagonal. It
  reports no diagnostics; on group 353's small held-out triangles the
  default target acceptance 0.95 sometimes fails to converge, and its
  doc advises 0.99 there.
  `validation/data/clrd_lines.csv` gains each line's net earned premium
  (`validation/scripts/clrd_lines.py`). In Python,
  `Meyers(..., dependence="independent", spearman=None)` and
  `Meyers.fit_segments(triangle, column, premium)` returning `MeyersFits`
  (joint `ultimates` and `reserves`, `premium`, the frames,
  `diagnostics_frame()`, `segment(...)`); in R,
  `meyers_segments(triangle, column, premium, ..., dependence, spearman)`
  returns a `meyers_fits`. The diagonal backtest stays Rust-only (#227).
- `Compartmental` fits Gesmann and Morris' model 2: the log-normal
  likelihood (`CompartmentalLikelihood::LogNormal`), loss ratios to
  premium (`Scale::LossRatio`) and incremental paid
  (`PaidResponse::Incremental`, each increment the closed form at its age
  less the same at the age before, with the cell's own parameters) are
  built, in any combination with the normal likelihood, amounts and
  cumulative paid. The hierarchy is in the priors: `CompartmentalPriors`
  gains `ker_effect_sd`, `kp_effect_sd` (origin effects on the rates) and
  `development_effect_sd` (development-year effects on any of the four
  parameters), all `None` in `gesmann_morris()`, and
  `CompartmentalPriors::gesmann_morris_2()` is the paper's model 2 preset.
  A development age with no observed cell takes a new effect from the
  population in each simulation, as an origin with none does.
  `CompartmentalFit::cell_rate_swaps` reports the share of draws and cells
  with `k_er <= k_p` when the rates vary by cell. At parity with the
  paper's model 2 code reconstructed in Stan and its printed posterior on
  company 337. `CompartmentalPriors` has three new public fields
  (**breaking** for code that builds it in full; `..CompartmentalPriors::gesmann_morris()`
  keeps model 1's hierarchy) (#254).
- Python: `CompartmentalPriors` takes `ker_effect_sd`, `kp_effect_sd` and
  `development_effect_sd` (all `None` by default, model 1's hierarchy),
  with `CompartmentalPriors.gesmann_morris_2()` and, in `replace`, `False`
  to remove an effect; `Compartmental.model_2(priors, ...)` sets model 2's
  likelihood, scale, paid response and sampler; the log-normal, loss
  ratios and incremental paid no longer raise "not yet built";
  `CompartmentalFit.cell_rate_swaps` (#254).
- R: `compartmental_priors()` takes `ker_effect_sd`, `kp_effect_sd` and
  `development_effect_sd` (a named list over `k_er`, `k_p`, `rlr` and
  `rrf`), with `gesmann_morris_2_priors()`; `compartmental_model_2()`;
  the fit's `cell_rate_swaps`; `compartmental_prior_predictive()` takes
  `paid_response`; the log-normal, loss ratios and incremental paid no
  longer stop with "not yet built" (#254).
- Gesmann and Morris' hierarchical compartmental reserving model with one
  outstanding compartment (`prospicio_reserving::bayes::Compartmental`,
  behind the `bayes` feature): paid and outstanding fitted jointly with
  NUTS from a reporting rate, a payment rate and each origin's reported
  loss ratio and reserve robustness factor (correlated origin effects),
  with priors a required argument (`CompartmentalPriors`, and the paper's
  case study as `CompartmentalPriors::gesmann_morris()`), a prior
  predictive check (`prior_predictive`), the reserve to the square's last
  age as a joint `PredictiveDistribution`, the future paid and outstanding
  cells, PSIS-LOO split by type, and a warning when a draw's rates are in
  the swapped order (or `RateOrder::Ordered`). The likelihood, scale, paid
  response and fitted pair are settings; this release fits the paper's
  model 1 (normal on amounts, cumulative paid, paid and outstanding), at
  parity with the paper's code reconstructed in Stan and its printed
  posterior on company 337; the other values are an error saying they are
  not yet built. In Python as `prospicio.reserving.Compartmental`
  (`CompartmentalPriors.gesmann_morris()`, `fit(..., incurred=...)` or
  `outstanding=...`, `prior_predictive`) and in R as `compartmental()`
  (`gesmann_morris_priors()`, `compartmental_prior_predictive()`), with
  the settings as strings, the diagnostics as one warning, and
  `bayes_loo()` in R (#243).
- The one-year view of the Bayesian ODP chain ladder,
  `BayesOdp::one_year` and `BayesOdp::one_year_segments` (behind the
  `bayes` feature, settings in `BayesOneYear`): the claims development
  result over the coming year by Pareto smoothed importance sampling of
  the posterior draws, each simulated year reweighting them; a
  simulation whose Pareto k is above `k_threshold` (0.7) is refitted
  with NUTS on the extended triangle (`OneYearRefit::RefitFlagged`, the
  default; `ReweightOnly` and `RefitAll` too). Each simulation's Pareto
  k and the flagged share are reported; segments are independent or rank
  correlated. Its standard deviation agrees with the ODP bootstrap's
  one-year view on RAA and GenIns on average over seeds. A triangle with
  no cells in the coming year gives a zero CDR, Pareto k of 0 and no
  refits. In Python `BayesOdp.one_year` and
  `one_year_segments` (`k_threshold=0.7`, `refit="refit_flagged"`,
  `"reweight_only"` or `"refit_all"`) return `BayesOneYearFit` and
  `BayesOneYearFits`; in R `bayes_odp_one_year()` and
  `bayes_odp_one_year_segments()` return a `bayes_one_year_fit` and a
  `bayes_one_year_fits`, with `fit`, `cdr`, `pareto_k`, `refitted`,
  `flagged_share` and the frames. Refits that fail their MCMC
  diagnostics raise a warning (#252).
- Selected development patterns: `SelectedPattern` on `Development`
  (`pattern`) gives benchmark factors that replace, or blend with, the
  factors estimated from the triangle, as age-to-age factors, factors to
  ultimate or percents developed (`PatternKind`, named by the user), for
  all ages or some (the rest stay estimated), with a weight per pattern or
  per age (`PatternWeight`). The chain ladder, `ExpectedLoss`,
  `BornhuetterFerguson`, `Benktander`, `CapeCod`, `Mack` (with Merz and
  Wüthrich's one-year view) and `MackBootstrap` take it through their
  `Development`, `OdpBootstrap` through its own `pattern`. A selected
  factor carries no parameter error and a blended one `(1 - w)` of the
  estimate's, so a pattern lowers the reported uncertainty; the process
  error stays the triangle's. A cumulative pattern (factors to ultimate
  or percents developed) with skipped ages is interpolated, `ln CDF`
  linear in age between the given ages. Its level at its last age selects
  no factor: with no tail and a last age that is the oldest, the level is
  the tail, a constant with no parameter error, as chainladder-python's
  `DevelopmentConstant` keeps it (`ChainLadderFit::pattern_tail`, also a
  `pattern_tail` column of `totals()`); otherwise it is rescaled to the
  factors in use and the tail (`ChainLadderFit::pattern_rescale`; with a
  tail, percent developed at the oldest age times the tail factor is
  100%). In the one-year view a bootstrap without a pattern takes the
  method's (`OneYearPattern::Method`, the default, on `OdpBootstrap` and
  `MackBootstrap`; `OneYearPattern::Estimated` simulates from the
  triangle's own factors) and reads it as the method does (no implied
  tail when the method has a tail of its own); a bootstrap's own pattern
  must select the same factors and weights as the method's, in any order,
  kind or form of weight, and the tail it implies must be the one the
  method uses (its own, or the one its pattern implies). The ODP bootstrap
  keeps the origins' level error with every factor selected (about 73% of
  the unblended standard deviation on RAA); Mack's bootstrap keeps only
  the process error. Fits
  report the estimate next to the selection (`DevelopmentFit::selected`,
  `weight`, `blended_ldf()`, `blended_std_err()`, and five new columns of
  `development_table()`). Parity with chainladder-python's
  `DevelopmentConstant` and with R's `MackChainLadder` on the triangle's
  own factors (`reserving-v02.md`, decision 12). **Breaking (Rust):**
  `Development` is no longer `Copy` or `Eq`, and `ChainLadder`, `Mack`
  and the four expected-loss settings are no longer `Copy`; `Development`,
  `OdpBootstrap`, `MackBootstrap`, `DevelopmentFit` and
  `ChainLadderFit` gain public fields, and `Error` gains `Pattern` (#264).
- Selected development patterns in Python and R: `ChainLadder`, `Mack`,
  `ExpectedLoss`, `BornhuetterFerguson`, `Benktander`, `CapeCod`,
  `OdpBootstrap` and `MackBootstrap` (in R `chain_ladder()`, `mack()`,
  `expected_loss()`, `bornhuetter_ferguson()`, `benktander()`,
  `cape_cod()`, `odp_bootstrap()`, `mack_bootstrap()`, `odp_one_year()`
  and `mack_one_year()`) take `ldf` (a dict, or a named vector or
  data.frame in R, from age in months to value), `ldf_kind` (`"ldf"`,
  `"cdf"` or `"percent_developed"`, required with `ldf`) and `ldf_weight`
  (a number or a weight by age); the one-year views (R's
  `odp_one_year()` and `mack_one_year()`, Python's `OdpBootstrap.one_year`
  and `MackBootstrap.one_year`) also take `bootstrap_ldf`, default true:
  a bootstrap without a pattern of its own takes the method's. Chain-ladder and Mack fits gain `selected_ldf`,
  `ldf_weight`, `blended_ldf`, `estimated_std_err`, `pattern_rescale` and
  `pattern_tail`,
  and their `std_err` is the standard error of the factor in use
  (unchanged without a pattern) (#264).

### Pricing

- Ratemaking in `prospicio_pricing::ratemaking`: premium at the current
  rate level by the parallelogram method (`RateHistory`, for calendar or
  policy periods, any term, and changes to written or in-force policies),
  trend fits (`TrendFit`, exponential or linear) and factors, and the
  average written and earned dates that set trend lengths (`Period`,
  `year_fraction`), after Werner and Modlin's *Basic Ratemaking*. Python
  `prospicio.pricing`; R `rate_level()`, `trend_fit()`, `trend_factor()`,
  `average_written_date()`, `average_earned_date()`, `year_fraction()`
  (#179).
- The overall rate indication in `prospicio_pricing::ratemaking`: the loss
  ratio and pure premium methods over experience years projected to the
  forecast period (`LossRatioExperience`, `PurePremiumExperience`),
  expense and profit provisions with the permissible loss ratio
  (`Provisions`, `premium_based_expenses`), and credibility against a
  complement (`credibility_weighted`, `trended_present_rates`), matching
  Werner and Modlin's Appendices A to C. Python `prospicio.pricing`; R
  `loss_ratio_experience()`, `pure_premium_experience()`,
  `indicated_change()`, `indicated_rate()`, `permissible_loss_ratio()`,
  `premium_based_expenses()`, `credibility_weighted()`,
  `trended_present_rates()` (#180).

### Models

- REML smoothing for GAMs (`Smoothing::Reml`, mgcv's `method = "REML"`):
  the Laplace-approximate restricted likelihood with the observed
  information, an unknown dispersion estimated with the smoothing
  parameters (`GamFit::reml_scale`), for the Gaussian, Poisson, gamma,
  inverse Gaussian and binomial families, matching mgcv 1.9.1. Python
  `Gam(..., smoothing="reml")` and `GamFit.reml_scale`; R
  `gam_fit(smoothing = "reml")` and `@reml_scale`. New in
  `prospicio-math`: `linalg::symmetric_eigenvalues` (#263).
- Tensor product smooths for GAMs (`TensorSpline`, `Gam::tensor`):
  mgcv's `te(..., bs = "ps", np = FALSE)`, a smoothing parameter per
  margin, with GCV, UBRE or REML, matching mgcv 1.9.1. Searches with
  several smoothing parameters now polish a coarse coordinate pass
  jointly. Python `Gam(..., tensors=)`; R `gam_fit(tensors =,
  tensor_basis =)` (#263).

## 0.0.2 (2026-10-12)

### Breaking changes

- `MackBootstrap` centres the residuals by default (`centre_residuals`
  is `true` in Rust, `True` in Python, `TRUE` in R), so its results change.
  Pass `false` for England and Verrall's Appendix 1 as written (#163).
- Every Gamma draw changes: `Gamma::sample` uses Marsaglia and Tsang instead
  of the inverse transform. This moves `Dist::Gamma`, the Gamma process of
  the ODP and Mack bootstraps, and the bindings' `sample` at a fixed seed.
  Sampler versions are now recorded in `Provenance::samplers` (#164, #169).
- `Distortion` is `Clone`, no longer `Copy` (#165).
- `Counting::panjer_ab` returns an `Option` and means the (a, b, 1) class
  (#165).
- `OdpBootstrap` and `MackBootstrap` are no longer `Copy` or `Eq`; struct
  literals need `..Default::default()` (#171).
- The Python and R layer constructors keep a `premium` given without paid
  reinstatements; it used to be dropped (#170).

### Reserving

- `MackBootstrap::fit` and `fit_segments`: the lifetime (run-off) view,
  `MackBootstrapFit` and `MackBootstrapFits` (#159).
- `SegmentDependence` for joint reserves across lines in both bootstraps:
  `Independent` (default), `Synchronized` residuals, or
  `RankCorrelation { spearman }`, in the lifetime and one-year views (#171).
- Tails in both bootstraps' lifetime view: an estimated tail refitted per
  simulation, a constant one drawn with its standard error, Mack's
  `tail_sigma` or the ODP's process past the oldest age; reconciled with
  R's `MackChainLadder(tail = ...)` (#172).
- Closed-form tests pinning the Mack bootstrap against Merz and Wüthrich
  (#160).

### Distributions and probability

- Severities: `InverseGamma`, `InverseGaussian`, `Burr`, scaled `Beta`,
  `Truncated` and splicing (#167).
- Claim counts beyond (a, b, 0): zero-modified and zero-truncated,
  logarithmic, mixed Poisson (negative binomial, Delaporte,
  Poisson-inverse Gaussian), Neyman A, Pólya-Aeppli and empirical, under
  the new `CountDist` (#165).
- Distortions: `Ccoc`, `BiTvar`, `WeightedTvar`, `CappedLinear`,
  `CappedLogLinear`, `Lep`, `LinearYield`, `Beta`, `Mixture`, `Minimum`,
  `Convex`, with `g_inv`, `g_dual`, `mass`, `slope_at_one` and
  `distortion::calibrate` (#165).
- A faster Gamma sampler: the Mack bootstrap on ABC takes 0.02 s instead of
  39 s (#164).
- `Provenance::samplers`, `shares_streams`, `replays_same_draws` and
  `current_samplers()`; older files still load (#169).

### Aggregate and reinsurance

- Seasonal event times (`EventSet::with_seasonal_times`), loss corridors
  (`Layer::loss_corridor`) and sums insured tilted within a band
  (`Band::with_tilted_bounds`) (#162).
- The FFT grid sized automatically: `recommend_grid`, `fft_auto`,
  `round_bucket` (#168).
- Contract terms on `Layer`: deposit premium, rate on line, premium rate,
  ceding, sliding-scale and profit commissions, and swing rating
  (`LossSensitivePremium`) (#170).

### Pricing

- Natural allocation (`prospicio_pricing::natural`: `Portfolio`,
  `NaturalPrice`, `Pentagon`) and classical premium principles with
  calibration (`prospicio_pricing::classical`) (#165).
- Classical credibility (`prospicio_pricing::credibility`): limited
  fluctuation and Bühlmann–Straub, checked against `actuar::cm`; Python
  `prospicio.credibility` (#175).

### Packaging

- The R package installs with
  `remotes::install_github("EKtheSage/prospicio", subdir = "R/prospicio")`
  (#174).
- crates.io publishing through trusted publishing only (#173).

## 0.0.1 (2026-10-07)

The first release, to PyPI (`prospicio`) and crates.io (11 crates).

- **Reserving**: `Triangle`; chain ladder, Mack, ODP bootstrap and ODP GLM;
  expected loss, Bornhuetter–Ferguson, Benktander, Cape Cod, tails and
  Clark; the Merz–Wüthrich one-year view and a simulated one-year view by
  re-reserving on the ODP or Mack bootstrap; diagonal backtest and segment
  fits. Parity with R ChainLadder and chainladder-python.
- **Distributions**: severities and counts, `Grid`, the Pareto family,
  `PredictiveDistribution` (join, reorder, blend, Arrow IPC), distortions,
  allocation, copulas, EVT, the `Dist` enum, `Custom`, JSON save and load.
- **Aggregate and reinsurance**: compound distributions, collective model,
  towers, layer rating and tower matching, exposure curves (MBBEFD,
  tabulated, severity), sums insured on events, surplus treaties, risk
  profiles, reinstatements pro rata as to time, towers as JSON.
- **Pricing**: risk-loaded pricing.
- **Models**: GLM, GAM, elastic net and Tweedie (statsmodels parity,
  freMTPL2); `prospicio-nn`; `prospicio-bayes` (NUTS, Bayesian GLM,
  stacking); LightGBM and XGBoost adapters in Python and R.
- **Bindings**: Python and R across every lane.
