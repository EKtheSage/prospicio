# Design note: PredictiveDistribution

Status: **Core implemented** (draws only) · v0.1 · Depends on: `distributions.md` · Blocks: v0.1 ODP bootstrap, Mack output

## What exists

`prospicio_prob::PredictiveDistribution`, with:

- `from_draws(dims, components, draws, provenance)` for draws already laid
  out simulation-major;
- `simulate(dims, components, n_sims, seed, provenance, f)`, which fills row
  `i` in parallel from `StreamRng::new(seed, i)`, and records the seed,
  `SIM_INDEX_SCHEME` (`"chacha20/sim-index/v1"`) and the build's samplers
  (`provenance::SAMPLERS`) in the provenance;
- `marginal(key) -> Option<Sampled>`, `aggregate(keep) -> PredictiveDistribution`
  and `resample(rng, n)`, which draws whole rows;
- `total() -> &Sampled` (row sums, computed on first use). The
  `Distribution` and `Empirical` impls (`mean`, `quantile`, `var`, `tvar`, …)
  describe the total and go through `risk::*`;
- `Provenance` with `model`, `parameters`, `seed`, `stream_scheme`,
  `samplers`, `versions` (starting with `prospicio-prob`), `input_hash`
  and `build`, and the checks `shares_streams` (seed and scheme) and
  `replays_same_draws` (seed, scheme and samplers);
- `prospicio_prob::portfolio`: `join(parts, dim, Pairing)` puts distributions of
  different models side by side under a new leading dimension (the union
  of their dimensions after it, `""` where a part lacks one), pairing
  simulation `i` of every part; `Pairing::Independent` refuses two parts
  with the same seed and stream scheme, which would share random numbers
  whatever their samplers,
  and `Pairing::SameSimulations` is for parts derived from the same
  scenarios. `reorder_groups(dim, correlation, seed)` sets the dependence
  between groups by Iman–Conover on their totals, moving each group's
  simulations as whole rows so its internal joint structure is kept. With
  `Tower::apply_aggregate` this closes the v0.4 gate: a reserve bootstrap
  and a tower feed capital allocation end to end
  (`validation/tests/aggregate.rs`);
- with the `arrow` feature, `write_ipc` / `read_ipc` (Arrow IPC files) and
  `to_record_batch` / `from_record_batch`, in `prospicio_prob::ipc`.

### Decisions

- **Draws only, `f64` only** (open questions 1 and 2): `Joint::Gaussian`
  and `f32` draws wait until a consumer or memory needs them. There is no
  `Joint` enum yet; it is introduced with the second variant.
- **Gaussian joints are drawn, not stored (#564).** A mean and covariance
  arrive as `prospicio_prob::multivariate::MultivariateNormal` or
  `MultivariateLognormal`, which hold the exact marginals (`marginal(j)`),
  the normal's exact total (`total()`, normal with variance `1ᵀ Σ 1`) and
  the lognormal's exact total moments (`total_mean`, `total_variance`: a
  sum of lognormals has no closed form). `PredictiveDistribution::from_gaussian`
  turns either into draws through `simulate`, so the result is an ordinary
  draws-backed distribution and the `Joint` enum is still not needed.
  Simulation `i` draws `z_j = Φ⁻¹(u_j)` from stream `i`, one uniform per
  component in order, and returns `mean + L z` (or its exponential), `L` the
  lower Cholesky factor: inverse transform, so no `SAMPLERS` entry. The
  provenance records the model (`multivariate_normal`,
  `multivariate_lognormal`), `dim`, `n_sims`, the seed, and the mean and
  covariance hashed into `input_hash` (the lognormal's on the log scale).
- **Positive definite, not semi-definite (#564).** The covariance is
  factored by `linalg::cholesky`, which refuses a singular matrix, so a
  zero variance or a perfect correlation is an error rather than a
  degenerate component; a pivoted factor is out of proportion until a
  consumer needs one. Symmetry is checked to `1e-10` of the largest
  variance, since Cholesky reads only the lower triangle.
- **The lognormal from its moments is exact (#564).** `from_moments` sets
  `log_cov_ij = ln(1 + cov_ij / (m_i m_j))` and
  `mu_i = ln m_i - log_cov_ii / 2`, which reproduces the mean and
  covariance to rounding. It refuses a mean that is not positive, a
  covariance at or below `-m_i m_j` (no lognormal pair is that negatively
  correlated), and a log-scale covariance that is not positive definite,
  which can happen when `cov` is: correlation -0.9 at cv 1 gives
  `ln 0.1 = -2.30` against log variances `ln 2 = 0.69`.
  `from_log_scale(mu, log_cov)` takes the log scale directly.
- **Key values are `Int`, `Text` or `Period`.** `Period` is
  `prospicio_core::Period`, the same type as the Triangle's origins, so a reserve
  component keyed by origin joins back to its triangle row without
  conversion. A `Period` key never equals an `Int` key: the 2019 accident
  year is `Period::year(2019)`, not `2019`.
- **`aggregate(keep)`** keeps the listed dimensions in the listed order and
  sums the rest within each simulation. Groups appear in the order of their
  first component. `aggregate(&[])` is the total as a one-component
  distribution.
- **`draw_matrix()`** is the full simulation-major matrix. `Empirical::draws()`
  is the per-simulation total, like every other `Distribution` method.
- **Errors** use `prospicio_core::Error::InvalidParameter`, with the offending
  index or length as the value. Dedicated `Shape` / `UnknownKey` variants
  would read better, but changing `prospicio-core` needs its own PR (AGENTS.md).
- **`input_hash`** comes from `provenance::InputHasher` (BLAKE3 in
  key-derivation mode, context `INPUT_HASH_CONTEXT` =
  `"risk-rs 2026-09-30 input-hash v1"`). Each field is a one-byte type tag,
  a little-endian `u64` length and the payload, so field boundaries and
  types cannot collide. Floats are hashed by their bits, with `-0.0` as
  `0.0` and one canonical NaN. The hash is written `"blake3:<64 hex>"`.
  Golden values are reproduced independently by
  `validation/scripts/input_hash_golden.py`. Changing the encoding means a
  new context (`v2`). Models choose what to feed it; once Arrow lands, a
  triangle's canonical Arrow IPC bytes go in through `bytes()`.
- **Arrow IPC files** (open question 4), behind prospicio-prob's `arrow`
  feature (off by default; the `validation` crate turns it on, so
  `cargo test` covers it). The layout is **wide**: one non-null `Float64`
  column per component, so each column is a marginal and each row a
  simulation, and pyarrow, R `arrow` and Polars read it as a plain table.
  A long table (`sim, lob, origin, value`) would repeat every key in every
  simulation, and would force one Arrow type per dimension, which
  `KeyValue` does not. Each field's metadata holds its typed key as JSON
  (`{"int": …}`, `{"text": …}`, `{"period": {"start": "2019-01", "grain":
  "Y"}}`). The schema metadata holds the format name, `format_version`
  `"1"`, the dimension names and the provenance as JSON, with the seed as
  a decimal string because JSON numbers lose precision above 2^53.
  Readers reject unknown versions. A new optional provenance key is not a
  new version: readers look keys up by name, ignore the others and read
  a missing one as `null`. `samplers` was added that way on 2026-10-08
  (`rng.md`), so the version-1 files written before it, the pyarrow
  fixture among them, read with `samplers` not recorded. The full spec is in the `ipc` module
  docs. `validation/scripts/predictive_ipc.py` writes a fixture from that
  spec with pyarrow, which `validation/tests/predictive.rs` must read
  back, and it can check a file Rust wrote. Errors use `ipc::IpcError`
  for I/O and format errors.
- **Saved runs in the bindings (#1389, implemented).** Python's
  `PredictiveDistribution.write_ipc(path)` and `read_ipc(path)` use the
  Rust file format above. The JSON methods `to_json()` and
  `from_json(text)` use the same typed keys and provenance, with the
  draws stored in simulation order. R's `write_ipc(x, path)`,
  `read_ipc(path)`, `to_json(x)` and `from_json(text)` also handle
  `EventSet` (see `aggregate.md`). The readers select the class from
  the saved format. R dispatches on the decoded top-level JSON format.
  When an integer dimension includes an identifier of magnitude at
  least 2^53, R displays that column as decimal strings. Marginal
  lookup and selection recover the exact integers only on that type of
  column. Text identifiers keep their original type.
  Both bindings wrap the original Rust value directly, keeping
  period keys, repeated parameters, the complete random number seed,
  the recorded build and all other provenance. The bindings compile
  with the Arrow feature and need no Arrow package installed in Python
  or R. The original pyarrow fixture stays in use alongside the
  Rust-written `validation/reference/rust_predictive_distribution_v1.arrow`.

## Goal

The single object every model returns and every risk measure consumes. It
is **joint by default**: components (origin years, lines, layers) keep
their dependence, because the 99.5% of a total reserve is not the sum of
per-origin 99.5%s.

## Shape

```text
PredictiveDistribution
├── components: Vec<ComponentKey>        e.g. {lob: "Auto", origin: 2019}
├── joint:      Joint                    how the components depend on each other
└── provenance: Provenance               model, params, seed, streams, version, input hash
```

```rust
pub enum Joint {
    /// n_sims × n_components, simulation-major: row i is simulation i.
    Draws(DrawMatrix),
    /// Not built: a mean and covariance are drawn into `Draws` by
    /// `PredictiveDistribution::from_gaussian` (#564, Decisions).
    Gaussian { mean: Vec<f64>, cov: Vec<f64> },
}
```

**Simulation-major storage.** The Rayon outer loop runs over simulations,
so each task writes one contiguous row with no synchronization, and row i
is exactly the output of stream i. `aggregate` (row sums) is also
row-contiguous. `marginal` is a strided copy, which is cheap next to the
simulation that produced the draws.

## API

```text
mean() variance() cdf(x) quantile(p) var(p) tvar(p)   on the total (all components)
sample(n, seed)                                       resample whole rows (joint)
marginal(key)            -> Sampled                   one component
aggregate(selector)      -> PredictiveDistribution    sum components per simulation,
                                                      e.g. by lob, by calendar year
components()             -> &[ComponentKey]
provenance()             -> &Provenance
```

Risk measures are **not** implemented here. `var` / `tvar` delegate to the
shared risk-measure functions in `prospicio-prob` (the plan's rule: reserving
never implements its own quantiles).

## Progress and cancellation (#1385)

Pass a `RunObserver` to the Rust `_observed` entry points. Only the calling
thread invokes it. A run reports zero, then the number finished after each
block, including a short last block. A cancellation request at any of these
boundaries returns `Error::Cancelled` and discards the result. The ordinary
Rust calls have no callback. An absolute row index chooses the random
stream even when a new block starts.

| Entry point | Maximum work between reports |
| --- | --- |
| Predictive distribution, ODP, Mack, one-year and Munich bootstrap | 256 simulations |
| Event simulation and tower | 4096 years |
| Cash flows and deal book returns | 256 scenarios |
| Diagonal backtest | One candidate fit and its scoring for one split |

Input preparation and assembly of the final result can also take time.
A signal arriving during a block waits for the next boundary.
In Python the bindings check for pending signals at these points on the
calling thread. Run on the main Python thread to receive Ctrl+C as
`KeyboardInterrupt`. In R, set `options(prospicio.progress = function(done,
total) { ... })`. Return `FALSE` to stop, or `TRUE` or `NULL` to continue.
Remove the handler with `options(prospicio.progress = NULL)`.

## Component keys

A `ComponentKey` is an ordered set of `(dimension, value)` pairs with a
shared dimension schema per distribution, e.g. `(lob, origin)`. Aggregation
takes a list of dimensions to keep (`["lob"]` sums over origins). Values are
strings, integers or periods. Periods reuse the Triangle's period type, so an
origin in a reserve distribution and an origin in a triangle compare equal.

## Provenance

Merged events, joins, blends and multi-year terms record their contributing
inputs in order (#1395). `Provenance::sources` takes a vector of records.
`source_records()` reads the original inputs. A blend records its own
selection stream separately. When it in turn becomes an input, the
selection stream precedes the models with positive weight. Duplicate
inputs stay in the list. `draws_from` copies that history.

A reordering keeps the inputs and adds the stream used for its ranks.
A copula draws once per simulation. Iman-Conover shuffles group `j > 0`
with the same stream used by simulation `j` of that key. The two methods
can therefore overlap even when the underlying losses are independent.
A single group needs no Iman-Conover shuffle and records no extra stream.

JSON and Arrow store an optional `sources` array of flat provenance
objects. Older readers ignore the key. Python and R expose the decoded
records separately from the model parameters. Existing Rust struct
literals remain valid. Internally the ordered parameter vector also
holds the source records under a private key beginning with a zero byte.
The builder and readers escape ordinary keys beginning with that byte.
Use `model_parameters()` for the original names and values. On disk an
ordinary parameter never identifies a source, even when its value is
a complete provenance document.

A stream shared by any two components prevents independent pairing, even
when that component appears last in a merge. Replay requires matching
streams and known matching samplers in the same order for every input.
Imported event years keep unknown schemes and samplers unknown.

| Field | Example |
|---|---|
| `model` | `"odp_bootstrap"` |
| `parameters` | ordered key/value list (serializable) |
| `sources` | optional ordered list of contributing provenance records |
| `seed`, `stream_scheme` | `42`, `"chacha20/sim-index/v1"` |
| `samplers` | `[("gamma", "marsaglia-tsang/2026-10"), ("hawkes_event_set", "substreams/2026-12")]`, or none when not recorded |
| `versions` | crate version of `prospicio-prob` and the model's crate |
| `input_hash` | `"blake3:<64 hex>"`: BLAKE3 over the input's fields, each tagged and length-prefixed (`InputHasher`, above) |
| `build` | `"git:"` and the commit a Python or R library was built from, or none |

`stream_scheme` names the rule in `rng.md` that maps simulations to
streams; `samplers` names the samplers that turned the streams' uniforms
into draws: the build's sampler table, so every sampler the draws may
have used (a family not listed uses its first sampler, inverse transform
for a distribution and the documented method for a copula's frailty).
A result computed from draws it did not make records its source's
samplers (a tower on a reserve bootstrap; a blend whose models agree) or
none (years of losses from elsewhere, `EventSet::from_years`). With both,
a result can be replayed years later (`replays_same_draws`); `join`'s
check that independent parts do not share random numbers needs only the
first (`shares_streams`). See `rng.md`, stability policy.

The record is for telling two results apart: two results with the same
model, parameters, random number seed, stream scheme, samplers, versions
and input hash are the same result. It does not hold enough to run the
model again: the parameters are text as the model reports them, and the
inputs are only a hash.

**The record as a document of its own** (#1321). `Provenance::to_json`
and `Provenance::from_json` save the record apart from the draws, which
can be hundreds of megabytes while the record is a few lines. The
document is the object the predictive distribution document nests under
`provenance`, with two keys added at the top: `format`
(`"risk_rs.provenance"`) and `format_version` (1). Its keys are `model`,
`parameters` (an array of `[name, value]` string pairs, in the model's
order, so two parameters of the same name are both kept), `seed` (a
decimal string, exact for every `u64`), `stream_scheme`, `samplers`
(`[family, id]` pairs strictly sorted by family), `versions` and
`input_hash`. The reader refuses another `format` and a `format_version`
that is missing, 0 or newer than 1; a missing or `null` optional key
(`seed`, `stream_scheme`, `samplers`, `input_hash`) reads as not recorded.
As for the nested object, a new optional key is not a new version (the
`samplers` precedent above). The nested object itself is unchanged: the
predictive distribution document and the Arrow IPC metadata gain no
envelope keys, so documents saved before keep their text. The IPC file's
schema metadata key is also named `risk_rs.provenance`, but its value is
the nested object, without `format` or `format_version`. A frozen
`validation/reference/artifacts/provenance_v1.json` pins version 1.

Bindings: Python's `PredictiveDistribution.provenance_to_json()` writes
the document and `provenance_from_json(text)` reads it back to the dict
`provenance()` returns (the random number seed an `int`, pairs as lists
of tuples). R's `provenance_to_json(dist)` and `provenance_from_json(text)`
do the same with the list `provenance()` returns, in which, since #1321,
the random number seed is a character string (a double is exact only
below 2^53) and `parameters`, `samplers` and `versions` are data frames
with character columns `name` and `value`, one row per pair: a named list
reached only the first of two parameters of the same name with `[[name]]`.

**The build** (#1323). Every crate carries the one workspace version, so
`versions` cannot tell two builds from different commits between releases
apart. `build` names the build of the library that made the record when
the release number does not: `git:` and the 40 hex digits of the commit
it was built from, `None` for a release build, a build without git, or a
record from before the field. Decisions:

1. *Beside `versions`, not an entry in it*, and left out of `==`,
   `shares_streams` and `replays_same_draws`: a rebuild of one release
   makes the same draws (the stream scheme and the samplers version
   those), so records of one result from two builds stay equal.
   `Provenance`'s `PartialEq` is written by hand for that. The limit:
   Python's dict and R's list carry `build` as a key, so they differ
   between builds.
2. *A process-wide setting*: `provenance::set_build(id)` (a `OnceLock`;
   the first call sets it, the same id again is `Ok`, another id is
   `Error::Data`) and `provenance::build()`. `Provenance::new` copies it
   into the record. Nothing in the Rust crates calls `set_build`, so a
   Rust program records no build unless it sets one, and every Rust test
   and frozen file has none.
3. *Computed by the binding crates' build scripts*, not by one in
   `prospicio-core` or `prospicio-prob`: a script there reruns on every
   commit and rebuilds nearly the whole workspace, one in the binding
   crates rebuilds only the binding. `crates/prospicio-python/build.rs` and
   `crates/prospicio-r/build.rs` include the same `build_identity.rs` (one
   copy in each crate, since the R package's source tarball copies only
   `prospicio-r` and its dependencies; a validation test checks the copies
   match and tests the rules) and set `PROSPICIO_BUILD` for the crate's
   compilation; the Python module's init and R's `.onLoad` register it.
   The rules, in order, never failing the build: the environment variable
   `PROSPICIO_BUILD` when set (empty means none); none when git is missing
   or fails, or when `git rev-parse --show-toplevel` is not the workspace
   root (a tarball's copy unpacked inside another repository must not take
   that repository's commit); none when `v<version>` is among
   `git tag --points-at HEAD` (a release build is named by its release
   number alone, so `release.yml` needs no change); otherwise
   `git:<HEAD>`. The script reruns when `PROSPICIO_BUILD` changes or HEAD
   moves: on git's HEAD file, HEAD's reflog `logs/HEAD` (appended to on
   every commit, so it covers a branch whose ref is packed), the branch's
   ref file, `packed-refs` and a reftable repository's
   `reftable/tables.list`, those that exist (the paths asked of git, since
   in a worktree `.git` is a file). The one case left is a packed branch
   ref without a reflog: its next commit changes no watched file, and the
   build keeps the old commit until a watched file or `PROSPICIO_BUILD`
   changes. It names the
   commit the build started from: uncommitted changes are not marked, as
   such a mark would go stale without a rerun.
4. *JSON*: `"build"` beside `versions`, written only when known, so a
   record without one writes the text it wrote before; read as none when
   missing or `null`. As for `samplers`, no format version changes: not
   the predictive document's, the IPC metadata's or `risk_rs.provenance`'s.
5. *Breaking for Rust*: `Provenance` has public fields and is not
   `#[non_exhaustive]`, so a struct literal needs `build`. Model artifacts
   (`prospicio_models::artifact::provenance`) are unchanged.

Python's `provenance()` dict gains `"build"` (a string or `None`), R's
list gains `build` (a string or `NULL`). `prospicio.__version__` is
`importlib.metadata.version("prospicio")`, the version pip installed; R
has `packageVersion("prospicio")`.

## Memory

10,000 simulations × 100 components × 8 bytes = 8 MB, so v0.1 stores
everything. For 10^6 simulations × 10^3 components (8 GB) we will need
chunked or streaming aggregation. The API above does not preclude it
(`aggregate` and risk measures only need row-wise passes).

## Validation

Bootstrap outputs are checked in `validation/` by comparing moments and
quantiles, and by a KS statistic under fixed seeds, against chainladder-python
and R ChainLadder, with tolerances per test.

## Open questions

All four were decided on 2026-09-30, following the recommendations:

1. ~~`Joint::Gaussian` in v0.1~~: draws only; add `Gaussian` when a
   consumer needs analytic results.
2. ~~`f32` draws~~: `f64` only until memory forces the question.
3. ~~Hash function~~: BLAKE3 for `input_hash` (implemented, see Decisions).
4. ~~Serialization format~~: Arrow IPC, with provenance in the schema
   metadata (implemented, see Decisions).

Also decided:

5. ~~`Period` in `prospicio-core`~~: done in #13 (2026-09-30), and `KeyValue`
   has a `Period` variant.
