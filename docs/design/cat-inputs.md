# Design note: catastrophe XL inputs

Status: **Implemented** (PR 1: event loss tables with secondary
uncertainty, the OEP curve, simulated years, year loss tables; PR 2:
merging event sets, the hours clause; clash stays parked; PR 3: a year
loss table checked and expanded, read from CSV or Parquet by the bindings;
PR 4: a year loss table's times of loss, and labels kept through the hours
clause)
· Depends on: `EventSet`, towers · Lane: Aggregate · Issues: #196, #484, #594

## Goal

A cat XL is priced from a catastrophe model's output: an event loss table
(ELT), one row per event with its annual rate and its loss, often with
secondary uncertainty (a distribution of the loss given the event, not a
point), or a year loss table (YLT) of simulated years. Before this note a
user parsed a YLT into `EventSet::from_years` by hand and had no way to use
an ELT. Issue #196 also lists merging a cat event set with a non-cat one,
an hours clause that groups per-risk losses into occurrences, and clash
across lines.

## What exists

`prospicio_aggregate::cat`:

- `EventLossTable::new(rates, means, sd_independent, sd_correlated,
  exposures)`: one row per event.
- `rate()` (`Λ = Σ rate`), `expected_annual_loss()`,
  `exceedance_frequency(x)` (`Σ rate_i P(L_i > x)`), `oep(x)` and
  `occurrence_pml(p)`.
- `simulate(n_years, seed) -> (EventSet, Vec<Vec<usize>>)`: simulated
  years, each loss with the row of its event, ready for any tower.

`EventSet::from_long(years, losses, n_years, seed)` reads a YLT in long
form (one row per loss with its year), filling years with no loss.

PR 2: `EventSet::merge(&other)` puts two sets' losses in each year
together (a cat event set with a non-cat one), and `EventSet::grouped(
window_hours)` groups each year's losses into occurrences by an hours
clause.

As of #1395 a merge retains the original input records in order, including
repeated inputs. Event set JSON includes an optional `sources` array of
provenance documents. Single-source documents remain unchanged. The first
input still supplies the random number seed for later operations such as
drawing event times. The total's provenance identifies all input streams.
A merge records each input's own scheme, versions, samplers and hash when
known. Filtering and grouping preserve those origins.

PR 3 (#484): `prospicio_aggregate::ylt::YearLossTable` holds a vendor's
year loss table as columns (each row's year from 1, loss, optional event
slot and labels), checks it (`check_unique(dims)`: no repeated year and
slot within the labels `dims`; `check_values(dim, expected)`; losses finite
and non-negative and years from 1 on construction) and expands it to a
run's simulations (`events(n_sims, Expansion::Tile | Resample { seed })`).
`ylt::hash_bytes` hashes the source file, which the events carry as
`EventSet::input_hash` into every result's provenance. Python
`prospicio.aggregate.read_ylt(path, ...)` and R `read_ylt()` read CSV or
Parquet (pyarrow or arrow, optional) into it; `EventSet.from_ylt` and
`event_set_from_ylt()` take columns.

PR 4 (#594): `YearLossTable::with_times` takes each row's time of loss, a
fraction of its year, so a table read from a file carries times
(`EventSet::has_times`) and the hours clause and reinstatements pro rata
as to time run on it; the bindings read a `time` column, or `day` and
`hour` columns. `EventSet::grouped_with(window_hours, GroupLabels)` keeps
the labels through the hours clause and `EventSet::grouped_by(dim,
window_hours, GroupLabels)` applies it within each value of a label
dimension, a peril say. Python `EventSet.grouped(window_hours, labels=,
by=)` and `read_ylt(..., time=, day=, hour=)`; R `hours_clause(x,
window_hours, labels, by)` and `read_ylt(..., time, day, hour)`.

Bindings: Python `prospicio.aggregate.EventLossTable`,
`EventSet.from_long`, `EventSet.merge` and `EventSet.grouped`; R
`event_loss_table()`, `elt_oep()`, `elt_occurrence_pml()`, `simulate_elt()`,
`event_set_from_long()`, `merge_event_sets()` and `hours_clause()`.

## Decisions

1. **Events are independent Poisson processes**, so the ELT is a compound
   Poisson model: a Poisson count with mean `Λ`, each event the row `i`
   with probability `rate_i / Λ`. The OEP is then exact,
   `1 − exp(−Σ rate_i P(L_i > x))`, and is the reference the simulation is
   checked against.
2. **Secondary uncertainty is a beta on `[0, exposure]`** with the row's
   mean and standard deviation, the usual convention of catastrophe models'
   ELTs. A row with no standard deviation loses its mean exactly.
3. **The standard deviation is `σ_independent + σ_correlated`**, summed, not
   in quadrature, as the models report them for one portfolio. The split
   matters only when ELTs are combined by event across portfolios, which is
   not done here.
4. **An infeasible row is an error that names it.** A beta with mean `m`
   on `[0, E]` needs `σ² < m (E − m)`; real tables sometimes break it.
   Clamping would change the table silently; the error says which row and
   the largest standard deviation it allows.
5. **Simulation draws one Poisson count, then picks each event by its
   rate** (a binary search on the cumulative rates), so a year costs its
   number of events, not the table's length, and year `i` draws from its
   own stream: any year replays alone.
6. **Event ids are returned beside the `EventSet`**, not stored in it, so
   the set's shape is unchanged; PR 2's merge and any later clash can use
   them.
7. **No file reading in the crate** (the WASM scope): an ELT or YLT enters
   as columns, from a data frame in Python or R.
8. **Merged years interleave by time**, when both sets carry times, so
   annual terms are used up in the order the losses happened; without
   times, the first set's losses come first. Times or sums insured on only
   one set are an error rather than dropped.
9. **The hours clause opens a window at each first loss in turn.** A
   treaty lets the cedant place its windows where they recover most; that
   choice depends on the layer, so the greedy windows are the plain
   reading, and a user can group losses another way before building the
   set. A year is 8,760 hours; a window includes a loss exactly
   `window_hours` after its start. An occurrence's time is its window's
   start, and sums insured are not carried, since it spans risks.
10. **A YLT's rows stay separate losses** (#484). Rows are ordered by year,
    then slot, the file's order breaking ties. Rows that share a slot (one
    event hitting several classes) are not summed into one occurrence, as
    the reference model the issue reproduces does not sum them; a user who
    wants one occurrence per event groups the rows first. The duplicate
    check is by year, slot and the labels the user names (`unique_by`,
    peril in the issue), every label by default, since which labels split
    an event is the vendor's convention. Since #1383 the rows may carry
    occurrence ids (`YearLossTable::with_occurrence_ids`, `read_ylt`'s
    `occurrence` column): rows of a year with one id are then one
    occurrence, whose total an occurrence layer reads and whose recovery
    it splits back to the rows by class, without grouping. The ids are
    opt-in, so the default stays as above (`aggregate.md`, "One occurrence
    across classes (#1383)").
11. **Tiling needs a whole multiple; resampling draws per simulation.**
    `Tile` gives simulation `i` year `i mod n_years` and refuses a count
    that is not a multiple of the table's years, which would weight the
    early years more; `Resample` draws simulation `i`'s year from
    `StreamRng::new(seed, i)`, so any simulation replays alone. `n_years`
    is the largest year unless given, for a table whose last years have
    no loss.
12. **The file's hash is the results' input hash.** The bindings hash the
    bytes they read (blake3 through `InputHasher`, so it is not a plain
    blake3 of the file), and the events pass it to provenance's
    `input_hash`; merging two sets with hashes hashes the pair in order.
    The loss samplers stay unrecorded, as for any years from elsewhere.
    Resampling records this build's stream scheme and versions for the
    choice of year, so a merge can detect another use of those draws.
    Tiling makes no random choice (#1395).
13. **A YLT's times order its rows** (#594). With times, rows are ordered
    by year, then time, then slot, the file's order breaking the last
    ties, since an `EventSet`'s losses are chronological within a year.
    A time is a fraction of the year in `[0, 1]`, the range
    `EventSet::with_times` takes (the issue asked for `[0, 1)`; 1 is kept
    so a time built from a set's own times always reads back). From day
    and hour columns the time is `((day - 1) * 24 + hour) / 8760`, day 1
    to 365 and hour 0 to 24, on the hours clause's 8,760-hour year; a
    366th day is refused rather than folded into a leap year the clause
    does not have.
14. **The hours clause keeps labels only when asked** (#594). `grouped`
    still drops the labels (`GroupLabels::Drop`), so every existing call,
    the cat guides' among them, gives the same result; a set that kept
    them would split `Tower::apply`'s result by label where it did not
    before. `GroupLabels::Agree` keeps the labels of an occurrence whose
    losses agree and refuses one whose losses disagree, naming the year,
    the time and the two labels; `GroupLabels::Largest` takes the largest
    loss's labels (the earliest of equal ones), the issue's other rule.
    `grouped_by(dim, ...)` keeps windows of different values of `dim`
    apart (a windstorm and a flood a day apart stay two occurrences),
    lists the occurrences by the time each window opens, and keeps the
    labels (`Drop` read as `Agree` in the bindings); it is one pass over
    the year, equal to grouping each value's set and merging them by
    time. An aggregate part keeps its labelled columns when the labels
    are kept and is summed into one column when they are dropped, as
    before. Whether `grouped` should keep labels by default is left for
    the user: switching it would change the result of every call on a
    labelled set.

15. **Losses stored as negative numbers are read with a flag, and a
    negative loss in a layer is an error** (#593, proposed by the
    Aggregate lane and accepted by the user on 2026-10-29 as built). Some vendor and cedent files
    write losses as money going out. `read_ylt(..., losses_negative=True)`
    (R `losses_negative = TRUE`, Rust `YearLossTable::from_negative_losses`)
    reads them with the sign flipped and refuses a positive value, which
    such a file does not hold; without the flag a negative loss stays an
    error, naming its row. A negative loss given to a layer directly lay
    below its attachment and ceded nothing without a word: `Layer::try_ceded`,
    `try_ceded_by_event` and `Tower::try_ceded` refuse a negative or
    non-finite loss, and the Python and R `ceded`, `ceded_by_event` and the
    tower's `ceded` use them. The Rust `ceded` functions keep their `f64`
    results, since every path that builds an event set already checks its
    losses, with docs that point to the checked ones. There is no event
    loss table reader to give the flag: an `EventLossTable` is built from
    columns whose means and rates it already checks.

16. **Contract years cut a timeline of dated events** (#586, proposed by
    the Aggregate lane and accepted by the user on 2026-10-29 as built). `EventSet::contract_years(start,
    partial)` reads the simulated years as consecutive years of one
    timeline, a loss of year `i` at time `t` at `i + t`, and regroups the
    losses into contract years from `j + start` to `j + 1 + start`, each
    loss's time rebased and its sum insured and labels kept. The first and
    last contract years are partial (only part of each is simulated):
    `PartialYears::Drop`, the default, leaves them and their losses out,
    `Keep` keeps them, so a set of `n` years gives `n - 1` or `n + 1`. With
    the timeline every loss lies in one contract year, so there is no loss
    outside every year to warn of; a dropped loss is one in a partial
    year. Independent simulated years (a YLT's) are not a timeline, so
    regrouping them joins the end of one year to the start of another; the
    docs say so. An aggregate part has no times to cut and is refused.
    Python `EventSet.contract_years(start, partial=)`, R `contract_years()`.
17. **Self-exciting (Hawkes) event times** (#567, items (a) to (e)
    proposed by the Aggregate lane and accepted by the user on 2026-10-29
    as built).
    `prospicio_aggregate::Hawkes` is the process with intensity
    `μ + Σ α e^{−β(t − t_i)}`, `Hawkes::simulate` a path by the branching
    construction (exact: immigrants a Poisson process, each event a
    Poisson(`α/β`) number of children after exponential delays),
    `annual_counts` and `event_set` independent years with their times and
    losses, `mean_count` and `stationary_count_variance` the closed forms,
    and `Hawkes::fit` the maximum likelihood estimate with standard errors
    from the observed information. (a) *The exponential kernel alone*: it
    has an `O(n)` likelihood and closed-form moments; a power-law kernel
    (aftershocks) waits for a user who needs it. (b) *Time is in years*,
    `μ` and `β` a year. (c) *Years are independent, each from an empty
    history by default*, so a year's mean count is `mean_count(1)`, below
    the stationary `μ / (1 − n)`; `burn_in` years simulated before each
    year and dropped bring it near the stationary state, and clustering
    across years needs a longer path cut into years by the user
    (`simulate` and `EventSet::from_years`). (d) *A fit assumes each period
    starts empty*, the likelihood's usual form, and its branching ratio is
    not constrained: a fit at or above 1 is returned, and
    `HawkesFit::process` refuses it. (e) *The reference for the fit is an
    independent SciPy implementation* (Ogata's thinning and
    `scipy.optimize` on the log parameters), since `tick` and R's `hawkes`
    package are not installed in the build; Python `Hawkes`, `HawkesFit`,
    R `hawkes()`, `hawkes_simulate()`, `hawkes_counts()`,
    `hawkes_event_set()`, `hawkes_moments()`, `hawkes_log_likelihood()`
    and `hawkes_fit()`. (f) *An event set's losses on a sub-stream of their
    own* (#1324, 2026-12-10): `event_set` draws a year's times from
    sub-stream 0 of the year's stream and its losses from sub-stream 1, so
    a change of the process's parameters leaves the losses both runs have
    bit for bit; the draw order is the sampler id
    `hawkes_event_set = substreams/2026-12` (`rng.md`, stability log).

### Event loss tables of several units (#777)

`aggregate` 2.1.0 reads `elt unit A [...] elt unit B [...]`, one row per
event and unit, and treats an event on several units as one occurrence.
`UnitEventLossTables` takes the same long table (event identifier, unit
tag, rate, mean, independent and correlated standard deviations,
exposure): `rolled()` is the portfolio's `EventLossTable` with each shared
event's rows rolled up as `aggregate` does by default
(`[ELT-Shared-Event-Rollup]`: the event's rate, which its rows must share
to `1e-12`; means, exposures and correlated standard deviations summed;
independent ones in quadrature), `unit(name)` each unit's own table, and
`EventLossTable::severity_moments` the event severity's first three raw
moments. Checked against `aggregate`'s analytic moments (by `eltq`) on two
tables of two and three units (`validation/scripts/aggregate_elt_units.py`).

Proposed for the user's acceptance: (a) *the roll-up is the only rule*:
`aggregate`'s Burke one-factor copula across a shared event's units is
pended there and not built here; (b) *a unit's view is its own table*, not
the rolled one conditioned on the unit; (c) *rates that disagree within an
event are an error*, never averaged; (d) *simulated years carry no unit
split*: the rolled table simulates as any `EventLossTable`, and splitting
each simulated event loss among units needs the joint model of (a).
Amended by #1383 (open for the user): `UnitEventLossTables::simulate`
draws what the rolled table draws and splits each draw among its event's
units pro rata to their means, one loss per unit labelled `unit`, the
units of one draw sharing an occurrence id. It is the one split that keeps
each occurrence's total the rolled draw (to rounding: the parts are
`x * (m / total)`, so their sum can differ in the last bits) under the roll-up rule of
(a); a unit's part follows the rolled event's distribution scaled by its
mean share, not its own table (so it departs from (b) for simulation), and
the copula split stays pending with (a).

### An event loss table on a grid (#781)

`aggregate` 2.1.0 lowers `agg NAME elt [...]` to a compound Poisson: the
year's events a Poisson count with mean `Λ = Σ rate`, one event's loss the
mixture of the rows' losses by `rate / Λ`, bucketed on the FFT grid.
`EventLossTable::count()` is that Poisson, `severity_grid(step, points,
bucketing)` the severity on `0, step, …, (points − 1) step` with an
`EltGridReport` (`rate_above`, the table's and the grid's severity mean),
and `aggregate_grid(step, points, bucketing)` the annual total by `fft`
with the severity on the same points. The severity goes to any grid
engine: `fft`, `panjer`, `Tower::on_grid` for a tower's gross, ceded and
net annual losses. Python `EventLossTable.count()`, `severity_grid()` and
`aggregate_grid()` (the report a dict); R `elt_severity_grid()` and
`elt_aggregate_grid()`.

Decisions, proposed for the user's acceptance:

(a) *Two bucketing rules, aggregate's two*. `EltBucketing::Nearest`, the
default, is `aggregate`'s rule for an ELT6 (a table with secondary
uncertainty, quantized by `eltq`'s survival method): each row's beta or
atom bucketed by the nearest node, node `k` taking `((k − ½) h, (k + ½)
h]`, the mass above the top edge `(n − ½) h` moved onto the top node.
`EltBucketing::MeansLinear` is its rule for an ELT3, an ELT4 or an ELT6
under `no2u`: the secondary uncertainty dropped, each mean an atom split
between its two neighbouring nodes so that the mean is exact
(`dsev_bucket='linear'`, with `aggregate`'s `1e-12` snap of an atom that
round-off moved off a node). A table always has standard deviations here,
so the caller chooses `MeansLinear` for a means-only model, as `no2u` does.
(b) *The nearest rule is computed exactly*, from each row's beta survival at
the bucket edges; `eltq` interpolates each row's survival between
log-spaced nodes, within about `1e-4` relative of it, so the two agree to
about `1e-8` in a bucket's probability, and prospicio matches SciPy's beta
exactly. (c) *An atom exactly on a bucket edge is split evenly* between
its two nodes, as `eltq` does; elsewhere an atom lands whole. (d) *The
step and the number of points are the caller's*, as for `fft`; `aggregate`'s
choice of bucket for an ELT (its tail check) is not repeated, and
`rate_above` says how much of the table the grid cut off. (e) *The annual
total keeps `fft`'s conventions*: the mass above the grid lumped onto the
last node (`tail_mass`) and the wrap-around measured
(`aliasing_error`), where `aggregate` leaves the mass out.

### Saved loss tables (#1319)

A catastrophe model's tables are a model's input, so they save as
versioned documents like the other inputs: `EventLossTable::to_json` and
`from_json` (`risk_rs.event_loss_table`), `UnitEventLossTables::to_json`
and `from_json` (`risk_rs.unit_event_loss_tables`) and
`YearLossTable::to_json` and `from_json` (`risk_rs.year_loss_table`), each
at format version 1, read by the shared version check, so that version 0
and newer versions are refused. Python `EventLossTable.to_json` and
`from_json`, the same on `UnitEventLossTables`, and `ylt_to_json` and
`ylt_from_json`; R `elt_to_json()`, `elt_from_json()`, `ylt_to_json()`
and `ylt_from_json()`. A year loss table with occurrence ids (#1383) is
written at version 2, with `"occurrence_ids"` (a number below 2^53 or
`null` per row); without ids it is written at version 1 as before, and a
version 1 document holding the key is refused.

Decisions:

(a) *JSON, not Arrow*. The crate is in the WASM scope (no files and no C
dependencies on its default path), every other document is JSON, and the
workspace's JSON writer gives floats back bit for bit. Measured on
100,000 rows of full-precision numbers
(`validation/tests/aggregate_loss_table_documents.rs`), an event loss
table's document is about 95 bytes a row (9.5 MB) and a year loss table's
with slots about 30 bytes a row (3 MB), the test asserting under 110 and
40. Uncompressed eight-byte columns, as an Arrow file holds them, take 40
and 24 bytes a row, so JSON costs about two and a half times and one and
a quarter times that, a few megabytes per 100,000 rows; an Arrow format
stays possible later beside the JSON one and is not built here.
(b) *A document holds what the constructor takes*, and loading rebuilds
the table through the constructor and the `with_*` builders, so a
document with a row they refuse is refused with their message. An event
loss table keeps its independent and correlated standard deviations as
given, not only their sum, so that the document can hold them; two tables
with the same sums split differently are no longer equal. A year loss
table writes its years from 1, `n_years` always, and the slots, times,
labels and source hash only when set (an absent key and `null` both read
as not set); labels are an ordered list of `{"dimension", "values"}`
objects, since their order is part of the table. A table built by
`from_negative_losses` holds its losses with the sign flipped, as `new`
of those losses would, so the document needs no flag for it.
(c) *The tables of several units are one long table*, the same five
numeric columns as one table's document beside each row's event identifier
and unit tag, read by the same function: nesting one table per unit would
lose the event identifiers and the row order that `new` takes, so it could
not rebuild an equal value.
(d) *The bindings follow each language's tables*. Python's tables are
classes and take methods; a year loss table has no class in either
language (it is expanded into an event set at once), so `ylt_to_json`
takes `EventSet.from_ylt`'s table arguments and `ylt_from_json` gives them
back, for `EventSet.from_ylt(**ylt_from_json(text), n_sims=...)`. R's
tables are lists, so `elt_to_json()` takes either kind and
`elt_from_json()` gives back what the constructor would;
`unit_event_loss_tables()` now keeps its long table as `columns`. R holds
years and slots as doubles, exact up to 2^53.

## Validation

- Each row's beta has the row's mean and standard deviation (unit test).
- Merging keeps every loss, orders by time (the first set first on a
  tie), and refuses sets of different lengths or with times or sums
  insured on one side only; grouping keeps each year's total and puts a
  loss exactly at the window's end inside it (unit tests).
- Simulated years against the analytic OEP, within four binomial standard
  errors, at the steps of a table without secondary uncertainty and at
  return periods 10, 50, 100 and 250 years of one with it; the mean count
  and the mean annual loss within four standard errors of `Λ` and the
  expected annual loss (`validation/tests/aggregate.rs`, module
  `event_loss_table`, 200,000 years).
- The PML inverts the OEP to 1e-9.
- A YLT orders its rows by year and slot, tiles (refusing a count that is
  not a multiple), resamples each simulation from its own stream with
  about equal shares of the years, names the rows a check fails on, and
  carries the source hash into a result's provenance and through a merge
  (unit tests in `ylt.rs`; Python and R tests read a synthetic CSV, and
  Parquet when pyarrow is installed).
- A YLT with a time column read and grouped equals the hand-built set
  (times out of order and slots that would order them otherwise); equal
  times fall back on the slots; times outside `[0, 1]` are refused. An
  hours clause on a set with one label value keeps it under either rule
  and drops it by default; mixed labels are refused under `Agree` and
  take the largest loss's under `Largest`; grouping by peril keeps two
  perils' windows apart and equals the plain clause on one peril (unit
  tests in `ylt.rs` and `monte_carlo.rs`; the same file read and grouped
  in Python and R, and day and hour columns).
- A file of negative losses read with the flag equals its sign-flipped
  copy; a positive value in it, or a negative loss without the flag, is
  refused naming the row; a negative or non-finite loss given to a layer,
  its events or a tower is an error in the checked calls and the bindings
  (unit tests in `ylt.rs` and `reinsurance.rs`; Python and R tests).

- Contract years from the simulated start are the set itself; a set
  shifted along its timeline by `start` and cut at `start` gives the
  original's years, times and labels back, at three starts, and keeping
  the partial years keeps every loss (unit tests in `monte_carlo.rs`;
  Python and R tests on a hand case).
- Hawkes: the mean annual count from an empty history within four
  standard errors of `mean_count(1)` over 40,000 years; after a burn-in
  the mean is the stationary rate and the variance Hawkes and Oakes'
  within 5%, and within 3% for a slow decay whose window correction is a
  third of it; `α = 0` is the Poisson process by seed; the fit recovers
  simulated parameters within three standard errors, no nearby point
  beats it, and on four data sets (one long path and three sets of years,
  `validation/reference/hawkes_scipy.csv`,
  `validation/scripts/hawkes_scipy.py`) its log-likelihood equals SciPy's
  optimum within `1e-6` and its parameters within `1e-4` relative, where
  the data identify them (unit tests in `hawkes.rs`;
  `validation/tests/aggregate.rs`, `hawkes_fits_match_scipy`; Python and
  R tests).

- An event loss table on a grid: the severity and the annual total of a
  table of means placed by the linear scatter, with and without an
  occurrence layer (`1000 xs 500` through `Tower::on_grid`), against
  `aggregate` 2.1.0 to `1e-13`; a table with secondary uncertainty
  against `aggregate` (through `eltq` 2.15.0) to `1e-7` and against the
  exact nearest-node buckets of SciPy's beta to `1e-12`, at every node of
  a 1,024-point grid (`validation/reference/elt_grid_aggregate.csv`,
  `validation/scripts/aggregate_elt_grid.py`;
  `validation/tests/aggregate_elt_grid.rs`, Python and R tests on the same
  rows); an atom on
  a bucket edge splits evenly, the rate above the top edge is reported,
  and the mean is kept by the linear rule (unit tests in `cat/grid.rs`).

## Next

- Clash across lines is done in `prospicio_aggregate::bivariate`
  (`docs/design/aggregate.md`, "Two lines and clash"); #196 closed without
  it.
