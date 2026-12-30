# Releasing

A release publishes the Python package `prospicio` to PyPI, the Rust
crates to crates.io and the JavaScript package `prospicio` to npm from one
version tag. `.github/workflows/release.yml`
does the work; this note is the checklist around it.

> **0.8.0 is released from `main`.** See the
> [upgrade notes](#080-upgrade-from-071) before changing versions.
> [0.7.1](https://github.com/EKtheSage/prospicio/tree/v0.7.1) was
> tagged at `f997aecf` on `maintenance/0.7` after Azure DevOps integration.
> The maintainer submits the tagged R source archive separately (#1276).

## What is published

| Registry | Name | Built from |
|---|---|---|
| PyPI | `prospicio` | `python/` and `crates/prospicio-python`: an sdist, and one abi3 wheel (Python 3.9+) each for Linux x86_64 and aarch64 (manylinux), macOS (universal2) and Windows x64; each wheel is tested on Python 3.12, and the Linux x86_64 wheel on 3.9 as well (#962) |
| crates.io | `prospicio` | `crates/prospicio`: the umbrella crate. It re-exports the others as modules (`prospicio::reserving`, `prospicio::prob`, ...); `bayes` and `nn` are features |
| crates.io | `prospicio-core`, `-math`, `-prob`, `-esg`, `-aggregate`, `-pricing`, `-reserving`, `-models`, `-glm`, `-bayes`, `-nn` | `crates/prospicio-*` |
| npm | `prospicio` | `crates/prospicio-wasm`, built by `cargo xtask wasm`: one WebAssembly module with glue for bundlers, Node and a plain browser page (`docs/design/wasm.md`). Published once the owner has done step 4 of the one-time setup |

The Excel add-in is not on a registry: `.github/workflows/xll.yml` attaches
`prospicio-xll-<tag>.zip` (`prospicio.xll`, the test workbook, its README
and a SHA-256) to a **draft** GitHub release for the tag, which the owner
reviews and publishes (`docs/design/xll.md`, decision 15).

`prospicio-python`, `prospicio-r`, `prospicio-xll`, `prospicio-wasm`,
`validation` and `xtask` set `publish = false` (the JavaScript package
goes to npm, not crates.io). The R package
installs from GitHub with `remotes::install_github("EKtheSage/prospicio",
subdir = "R/prospicio")`: `R/prospicio/bootstrap.R`, which pkgbuild runs
before `R CMD build`, copies `prospicio-r` and the workspace crates it
depends on into the tarball's `src/rust/`. For CRAN the release workflow
also builds a source tarball with the third-party crates vendored, for an
offline build, and checks it; the maintainer submits it by hand ("The CRAN
submission" below).

Every crate, the Python package and the npm package take their version
from `workspace.package.version` in the root `Cargo.toml` (`cargo xtask
wasm` writes it into the package's `package.json`). The `prospicio-*`
entries in `[workspace.dependencies]` repeat it (`cargo publish` puts that
version in place of the path), so a version bump changes both.

## One-time setup (the repository owner)

Do these once, before the first release.

1. **PyPI.** Sign in at pypi.org (create the account and turn on 2FA if
   needed). Under *Your account → Publishing*, add a **pending publisher**
   on the *GitHub* tab, one value per field:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `prospicio` |
   | Owner | `EKtheSage` |
   | Repository name | `prospicio` (the name only: no owner, no slash) |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   No token is stored anywhere. A pending publisher does not reserve the
   name; the first upload does.
2. **crates.io.** Sign in at crates.io with GitHub and verify an email
   address. On each of the 12 crates' *Settings → Trusted Publishing*, add
   GitHub with the same fields as PyPI's: owner `EKtheSage`, repository
   `prospicio` (no owner or slash), workflow `release.yml`, environment
   `crates-io`. The workflow then asks crates.io for a short-lived token
   itself (`rust-lang/crates-io-auth-action`); no token is stored.
   Trusted publishing works only for crates that already exist, so a new
   `prospicio-*` crate is published once by hand (see "Publishing from a
   laptop instead", with a token scoped to `publish-new` and a short
   expiry, revoked afterwards) and then added here. The first release,
   v0.0.1, used such a token for all 11 crates.
3. **GitHub environments** (optional but recommended). The publish jobs run
   in the environments `pypi`, `crates-io` and `npm`; GitHub creates them on
   first use. Adding yourself as a required reviewer on each (*Settings →
   Environments*) makes every publish wait for your approval.
4. **npm.** Until this step is done the workflow's `npm` job is skipped and
   a tag publishes to PyPI and crates.io only. npm lets a trusted publisher
   be added only on a package that exists, so the first version goes up by
   hand:

   1. Create an account at npmjs.com with 2FA. The name `prospicio` was
      free on 2026-11-20 (`npm view prospicio` returned 404).
   2. After a release's tag run has finished, download its `npm-package`
      artifact (*Actions → Release → the run → Artifacts*), unpack it, and
      in that folder run `npm login` and `npm publish`. This is the same
      package the run built and tested; it reserves the name with that
      release's version.
   3. Before the **next** release, and no more than two days before its
      tag (a trusted publisher that has not published within two days of
      being created expires): on npmjs.com open the package's *Settings →
      Trusted Publisher*, choose GitHub Actions and give

      | Field | Value |
      |---|---|
      | Organization or user | `EKtheSage` |
      | Repository | `prospicio` |
      | Workflow filename | `release.yml` |
      | Environment name | `npm` |
      | Allowed actions | `npm publish` |

      npm does not check these when they are saved; a wrong value shows
      only as an authentication error at the publish.
   4. In the repository's *Settings → Secrets and variables → Actions →
      Variables*, add `NPM_PUBLISH` with the value `true`. From then on a
      tag publishes the package from the `npm` job, with no stored token
      and with a provenance attestation.

## Version plan

After 0.0.9 comes 0.1.0, then 0.2.0, and so on up to 0.9.0. The 0.9 line is
the release candidates: 0.9.0, then 0.9.1 and later patches as needed. Then
1.0. Before 1.0 a minor bump may break the API; a patch bump stays
compatible. A patch may add to the API (a new function, an option alias, a
new package) as well as fix bugs (the user's decision of 2026-11-20), but
it does not change the numbers a seeded run gives, since results must be
reproducible from a seed (`docs/architecture.md`). The scope of each
version is the user's decision (see below).

### Choosing the next number before 1.0

Choose the scope first. Priority tells us when to fix an issue. The least
compatible change in the proposed release determines the version.

| Starting at 0.7.1 | When to use it | Example |
|---|---|---|
| Patch, 0.7.2 | Existing programs and bindings still work, saved data remains compatible and existing simulations reproduce their results. | A bug fix that preserves those guarantees or a new opt-in function like `weighted_rmse` (#1390). |
| Minor, 0.8.0 | An existing caller needs an edit, a reader needs an upgrade or an existing run can give different numbers. Reset the patch number to zero. | Requiring `exclude` in a Rust struct literal (#1387) or changing the rounding of a per-risk recovery (#1415). |

For example, [Cargo's default version requirement](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#version-requirement-syntax)
`"0.7.1"` allows a resolver to select 0.7.2 and stops before 0.8.0.
That is why even one incompatible change matters. To ship a compatible
fix separately, start from the latest 0.7 tag and bring only that fix
and its dependencies to the maintenance branch.

Test an unchanged downstream client against the previous release and
the candidate. Check saved documents in both directions, binding calls
and reproducible outputs as well as the Rust API. The advisory job
forces `--release-type minor` so it lists changes that would break
existing clients. A reported major change before 1.0 calls for the next
incompatible line, here 0.8.0.

## Scope of the next release

What goes into a release is the user's decision. The chosen issues and PRs
carry the GitHub milestone of that version; an issue without one waits for a
later release. The label `P4` marks an issue the user does not plan for any
upcoming release.

**0.0.6** was released on 2026-10-28 with the scope the user set on
2026-10-23 (the work in flight and small fixes).

**0.0.7** (the user's decision of 2026-10-28): the four P1s 0.0.6 deferred,
the rest of #600's breaking change, and small fixes. Already on `main` since
v0.0.6: #673 (#600, breaking), #675 (#670, breaking), #583.

| Lane | New work | Small items |
|---|---|---|
| Reserving | #552 (`read_csv` takes a reader or sits behind an optional feature, and `csv` and `calamine` are optional dependencies, so the WASM check still passes), #678 and #679 (pattern draws from Meyers and Compartmental, breaking as #673 was) | |
| Models | #545, then #546 | #549, #575 |
| Excel | #680 (pattern ages on the triangle functions) | #635 (both its parts; one argument order with #680) |
| Guides | `[guides-current]`: #673's pattern draws, #552's loaders, #675's `extend` in place of the notebook's `upper=5.0` | #642 (the Friedland guide and its R twin too) |
| Shared | #572, a PR of its own (the local session) | |

Probability and Aggregate have no 0.0.7 item: the cloud session that runs
them carries the Models items, and picks up at most one or two of the P3s
#593 and #596 after them. Everything else waits for 0.0.8 or later (see
below).

**0.0.8** (the user's decision of 2026-10-29): the gaps the ILS deal notebook
found, the breaking change #580 left from 0.0.7, two new Models fits, and
Excel parity with the Python and R bindings. On 2026-11-03 the user added
#547 (local explanations), built with the two fits in #727.

| Lane | New work | Small items |
|---|---|---|
| Reserving | Done: #598 (a new underwriting year's predictive loss ratio, #728), then #604 (an industry prior from Schedule P triangles, #732) | Done: #717 (faster monthly Weibull and loglogistic patterns, #726) |
| Reserving and bindings | Done in #725: #580 (one `NotSupported` error, breaking) | |
| Reserving | Done: #599's design note (#733); the model waits for the user's choice of pooling structure | |
| Models | Done in #727: #548 (zero-inflated and hurdle counts), #550 (quantile and expectile regression), #547 (ICE curves, accumulated local effects and SHAP values) | |
| Excel | Not started: parity with the Python and R bindings (the issue was not filed); moves to 0.0.9 | Done: the duplicates of Excel's own functions removed and the README rewritten (#723) |
| Guides | Moves to 0.0.9: `examples/ils_deal_analysis.ipynb` uses #598 and #604 in place of its hard-coded prior (#730). Done: the submission-schema guide pays each simulation on its own pattern (#736) | `[guides-current]` for 0.0.8's changes; the ILS notebook's workaround table (#724) |

Probability and Aggregate have no 0.0.8 item. Merged beyond the scope, ahead
of 0.0.9: #554 and #555 (#739), #556 (#729), #557 (#735), #558 (#740), #559
(#731) and #560 (#734).

Status on 2026-11-04: the release PR sets 0.0.8; the Excel parity batches and
#730 move to 0.0.9.

**0.0.9** (the user's decision of 2026-11-04): close as many of the open
issues as possible. Only IFRS 17 (#553, `P4`), claim-level reserving and the
survival models stay parked. #599's pooling structure is the recommended one
(`reserving-bayes.md` open decision 26, decided 2026-11-04).

| Lane | New work | Small items |
|---|---|---|
| Reserving | #599: `HierarchicalBf` with the recommended pooling (a non-centred lognormal program effect, one partially pooled pattern, half-normal spread priors, the ODP scale pooled per unit of premium), then its one-year view; Compartmental at a sub-annual grain (`[compartmental-subannual]`, built on 2026-11-06) | |
| Aggregate | | #722 (an accident-year payment pattern on the underwriting basis in `monthly_patterns`) |
| Models | #577 (tabular networks with categorical embeddings and multi-task heads) | |
| Excel | parity with the Python and R bindings in batches (#742) | |
| Guides | Done: #730 (an industry prior from a user-fetched Schedule P line, replacing the ILS notebook's hard-coded prior) | `[guides-current-next]` for the methods 0.0.8 added |
| Shared | #579 (one large file split per PR) | |

Status on 2026-11-08: the release PR sets 0.0.9, and every 0.0.9 item is
done. #599 (`HierarchicalBf`, #757, and its one-year view, #758), Compartmental
at a sub-annual grain (#759, #763), #722 (#745), #577 (#749), #742 (closed
with its PRs #784 to #796), #730 (#756) and #579 (closed with #750 to #755,
#765 to #767, #793 and #794). #576 is parked (#787).

Probability has no open item. Parked: #553 (IFRS 17, `P4`; the user took
it up on 2026-11-14, `reserving-ifrs17.md`), claim-level
reserving and the survival models. #576 (the WASM JavaScript package) was
parked by the user's decision of 2026-11-07 (the XLL already reaches Excel
users, and a browser package needs more enterprise work to deploy, such as
security review and user groups on Azure) and taken up again on 2026-11-20
for 0.2.1: the package is built and tested (`docs/design/wasm.md`), and
it is published to npm as `prospicio` (the user's decision of
2026-11-20) by the release workflow's `npm` job, once the owner has done
step 4 of the one-time setup above. The crates stay WASM-compatible: the
`wasm32-unknown-unknown` check in `AGENTS.md` is unchanged.

**0.1.0** (the user's decision of 2026-11-07, planned; the release after
0.0.9): parity with Python `aggregate` 2.1.0 (released 2026-11-07), except
the characteristic-function engine, and the 0.0.9 leftovers the user moves
here. Milestone 0.1.0. #768 goes first: the other items check their numbers
against its references.
On 2026-11-08 the user moved two 0.0.9 leftovers here: #782 (Models: a NaN
Pareto k from `gpd_fit` in the one-year view) and #762 (Reserving: the cost
and usability decisions on `HierarchicalBf`'s one-year view). Both now carry
milestone 0.1.0.

| Lane | New work | Small items |
|---|---|---|
| Aggregate (Probability for its files) | #768 (re-pin the parity references to aggregate 2.1.0, and settle three open checks) | |
| Reserving | #762 (the cost and usability decisions on `HierarchicalBf`'s one-year view; moved from 0.0.9 on 2026-11-08) | |
| Models | #782 (a NaN Pareto k from `gpd_fit` in the one-year view; moved from 0.0.9 on 2026-11-08) | |
| Probability | #769 (Tsallis distortion), #770 (Gini index of a distortion, `from_gini`) | #774 (refuse invalid discrete inputs, breaking), #775 (Tweedie parameter conversions) |
| Aggregate | #772 (disappearing deductible), #773 (OEP of a program, net or ceded), #777 (event loss tables across units), #778 (a validation verdict), #776 (lattice bucket rule and warning) | #771 (the extended distortion calibration set) |

Status on 2026-11-13: the release PR sets 0.1.0, and every 0.1.0 item is
done. The `aggregate` 2.1.0 parity issues closed with #811 to #820, #762
with #821 and #782 with #814. The codebase audit of 2026-11-09 (#822) was
added to the release and finished with it: its 30 sub-issues closed, the
last with #909 to #912 (#834 and #843). The severity fits (#800, #802, #804,
#805), the trend schedule (#801, #803, #806; the AP demo's cumulative loss
ratios wait for its inputs) and the Excel functions merged since 0.0.9 are
in it too.

**0.2.0** was released on 2026-11-20: the characteristic-function engine, #779, the laws that
need it, #780, and an event loss table as a compound severity, #781.
Milestone 0.2.0.

Status on 2026-11-20: the release PR sets 0.2.0, and every 0.2.0 item is
done. #779 closed with #915 and #916 (and the inversion's TVaR, #964), #780
with #917 to #920 and #781 with #921 (its Excel function, #922); the
engine's Excel functions came with #930. Also in
the release: discounted reserves and the IFRS 17 risk adjustment (#553,
#924 to #926), the AP pricing demo's cumulative loss ratios as a test
(#806, #923, #929) and the fixes of the nightly run (#927). The codebase
review of 2026-11-19 (#931, its sub-issues #932 to #983) is not part of
0.2.0, except three of its findings, which the user held the tag for on
2026-11-20: #937 (a two-sided stable law on a given step above the split's
limit, #988), #938 (the Tsallis complement at a large order, #987) and
#934 (a RustSec advisory that failed `cargo deny`, #986). The others wait
for the user's decision on their release.

**0.2.1** (the user's decision of 2026-11-20): the fixes the codebase review
of 2026-11-19 found, the additive items that are ready, and the CI work.
The milestone tracks all of it, including work that does not change a
package.

| Kind | Items |
|---|---|
| Bugs (P1) | #939, #940, #941, #942, #943, #975 (GIL releases and FFI panics in the Python bindings and the Excel add-in) |
| Bugs (P2) | #935, #944 to #954 |
| Bugs (P3) | #955, #958, #959, #960 |
| Additive | #956 (option names made the same in Python, R and Excel, with the old names kept as deprecated aliases), #576 (the WASM JavaScript package, #1039 and #1040) |
| Numerics with unchanged results | #971 (one LU factorization in `linalg::inverse`, the rearrangement algorithm's sweeps) |
| CI and tooling | #936, #962, #965, #966, #967, #968 |
| Docs | #961 |

Status on 2026-11-23: the release PR sets 0.2.1, with no breaking change.
The fixes of the review, the option-name aliases (#956), the JavaScript package
(#576) and the CI work are in the changelog section; #961 and the CI items
that change no package are tracked by the milestone only.

**0.3.0** (the user's decision of 2026-11-20, planned): the performance
work that changes how simulations draw or sum (so a seeded run's numbers
change, noted under "Breaking changes"), the refactors of the bindings, and
two actuarial tracks.

| Kind | Items |
|---|---|
| Performance (each starts with a benchmark) | #969, #970, #972 |
| Bindings and refactors | #957, #963 (with small `macro_rules!` helpers for the repeated glue), #976, #977, #978, #990, #991 |
| Actuarial | #979 (calendar-year and superimposed inflation), #980 (reinsurer default risk on towers) |
| Breaking, deferred from 0.2.1 | #1043 (`Trace::first_month` restored, `Trace` `#[non_exhaustive]`) |

#973, #974, #761 and #981 to #983 have no milestone yet.

Status on 2026-11-26: the release PR sets 0.3.0 (the user's decision of
2026-11-26 to cut it with what is done). In it: the performance items #969,
#970 and #972, the binding refactors #957, #963, #976 and #977, the
inflation track #979 and reinsurer default #980, #1043, and most of #978
(JSON artifacts and pickling for the fitted models and containers, `RMatrix`
returns in R, NumPy arrays in and out of `PredictiveDistribution`, `Design`
and `EventSet`, which makes NumPy a runtime dependency of the Python
package). Merged beyond the scope: the FFT consolidation (#973) and the
retrospective rating and earned exposure work (#981). Moved to the next
release: the rest of #978 (pickling the reserving fits), #990 and #991.

**0.4.0** (the user's decisions of 2026-11-27): all nine open issues,
#978, #990, #991, #981, #982, #983, #1035, #1126 and #761, in milestone 9.

| Kind | Items |
|---|---|
| Bindings and refactors | the rest of #978 (JSON and pickling for the chain-ladder, Mack, expected-loss, Bornhuetter-Ferguson, Benktander, Cape Cod and bootstrap fits), #990 and #1035 (option names defined once in Rust), #991 (method documentation in Rust), #761 (R's `cross_validate()` and `grid_search()` take a map) |
| Performance | #1126 (profiled: no scratch buffers needed) |
| Actuarial | #981 (the workers compensation split plan and the general liability experience ratio plan), #982 (IFRS 17 measurement: the GMM, OCI with the B132(a) allocations, the PAA, reinsurance held, contracts added within the cohort's year), #983 (the economic scenario generator `prospicio-esg` and the multi-year DFA projection) |

Status on 2026-11-29: every item is merged, the last ones in #1205 (#983)
and #1206 (#982), and the release PR sets 0.4.0.
`prospicio-esg` is a new crate, so it is published once by hand before the
tag and then added as a trusted publisher on crates.io (one-time setup,
step 2).

**0.5.0** (the user's decisions of 2026-12-01): the completed triangle of
every reserving fit (`reserving-v02.md` decision 38), #1245 to #1253, in
milestone 11.

| Lane | Items |
|---|---|
| Reserving | #1245 (the shared `CompletedTriangle`, the chain ladder, Mack and the expected-loss methods, the bootstraps' cells), #1246 (the bootstraps keep each cell's summary by default), #1247 (the Bayesian models), #1248 (the ODP and APC GLMs), #1249 (Mack's standard error per cell, Clark, Munich, the paid-incurred chain, the count methods), #1250 (over segments and of latest diagonals) |
| Bindings | #1253 (Python and R, with #1245) |
| Excel | #1251 (completed triangles on the sheet) |
| Guides | #1252 (the completed triangle in the reserving guides and their R twins) |

Status on 2026-12-02: every item is merged, the last ones in #1271 (#1250),
#1272 (#1251) and #1273 (#1252), and the release PR sets 0.5.0. Merged
beyond the scope: reinsurer default set-off, the structural default model
and tail dependence (with their Python, R and JavaScript bindings, #1231,
#1242, #1243), the ESG and DFA hardening (#1208, #1209) and the model
metrics' input checks (#1212). `pin-project-lite` 0.2.17, yanked on
crates.io, moved to 0.2.19 (#1277) so that `cargo deny` passes.

**0.6.0** (milestone 10): logistic credibility with temporal decay (Morris
2026), the Munich chain ladder bootstrap, the completed triangle in the npm
package, the R package on S7 1.0, simulated towers and counterparty default
in Excel, and preparation for the R package's first CRAN submission.

| Lane | Items |
|---|---|
| Models | #1232 (logistic credibility with temporal decay), #1233 (the experience panel and held-out scoring), #1234 (the joint gamma fit), #1235 (count and Tweedie likelihoods, predictive and profile intervals), #1236 (the NUTS fit) |
| Reserving | #1275 (the Munich chain ladder bootstrap, Liu and Verrall 2010) |
| Bindings | #1261 (the R package on S7 1.0), #1274 (the completed triangle in the npm package) |
| Excel | #1223 (simulated-year towers and counterparty `Panel` default) |
| Packaging | #1276 (the first CRAN submission) |

The 0.6.0 release included the logistic credibility implementation and
validation (#1282, #1284, #1286, #1288, #1289, #1291, #1292). Two
milestone issues carried over. The Munich bootstrap work closed in
[PR #1456](https://github.com/EKtheSage/prospicio/pull/1456). The
maintainer's first CRAN submission (#1276) remains open.

- **Lloyd's replication (#1275).** The public Munich bootstrap (#1283)
  averaged 2,188.25 for total paid prediction error and 2,279.87 for total
  incurred across 100 runs of 10,000 simulations. Table 9 reports 1,911
  and 1,994. The bootstrap mean reserves were within 0.5% of the Table 8
  totals. R ChainLadder reproduced all 22 rounded deterministic MCL
  values in Table 8 with both terminal sigmas fixed at 0.1. The same
  optional pair in prospicio matches the R point estimates. A separate
  paired simulation held the final-period ratio dispersions (`rho`) at
  their original fitted values. Total paid prediction error fell by 0.83
  (paired Monte Carlo SE 0.05), and total incurred rose by 1.57 (SE 0.09).
  A further check combined both terminal assumptions and integrated
  the process error with conditional variance bounds. The estimated
  lower endpoints for the two total standard deviations were 2,192.75
  and 2,282.12. For every projected cell and both totals, CI checks
  the public bootstrap against the conditional bounds at the defaults
  and with both final sigmas set to 0.1. Both checks re-estimate the
  ratio dispersions in each draw. For the ordinary chain ladder
  control on incurred data, the first process shock alone implies
  a population SD of at least 2,089 for origin 2010 under our
  resampling conventions. Table 9 reports 1,963. The paper's
  settings remain unknown. See decision 39 in [the reserving design](design/reserving-v02.md)
  and #1287, #1293 and #1297.
- **CRAN submission (#1276).** PRs #1285, #1290 and #1294 cover the source
  package, the platform checks and the faster R example. All three
  platforms checked the same 19,132,331-byte 0.6.0 rehearsal tarball with
  zero errors or warnings. All reported an incoming-feasibility NOTE
  identifying the maintainer and source size. Linux also reported that
  it could not verify the time with networking disabled. The maintainer
  submits the tarball built and checked on the release tag.
  [Rehearsal run and logs](https://github.com/EKtheSage/prospicio/actions/runs/47474112875)

Additional fixes cover Mack's sigma at equal link ratios (#1283), Tweedie
probabilities and the incomplete gamma function at large shapes, and
Calamine 0.39.0 for RUSTSEC-2026-0628 (#1286).

**0.7.0** (the user's decision of 2026-12-10): the work of milestones 0.6.1
and 0.6.2, released as one minor version, since #1340 (a negative shift in
`Affine`, #1359) is a breaking change and a patch stays compatible. Milestone
0.6.2 was renamed 0.7.0 and holds the 0.6.1 issues too. The 0.6.2 issues
without a PR on 2026-12-10 moved to milestone 0.7.1, and those merged
before the release PR (#1318 to #1320, #1322, #1324, #1327 to #1332) moved
back. 0.6.0 was published on 2026-12-05.

| Kind | Items |
|---|---|
| Probability | #1315 (target fits), #1316 (the count document), #1317 (the copula document), #1318 (the vine copula document), #1337 (Kumaraswamy), #1338 (kappa), #1339 (target fits under wrappers, skewness and kurtosis for any severity), #1340 (a negative shift in `Affine`, breaking), #1341 (the nearest correlation matrix), #1342 (an expanded class correlation), #1343 (the excess over the mean), #1326 (`PolicyLimits` reloads bit for bit), #1321 (provenance as JSON), #1324 (random number sub-streams, and Hawkes losses drawn from them, breaking for seeded Hawkes runs) |
| Aggregate | #1344 (attritional losses by class), #1355 (`SizeOfLoss` layer moments under a negative limit), #1319 (event loss and year loss table documents), #1320 (payment pattern, cash flow term and cat bond documents), #1322 (event set document version 2), #1327 to #1330 and #1332 (tower, deal run and payment pattern document fixes) |
| Shared | #1331 (the readers refuse `format_version` 0), #1323 (`prospicio.__version__` and a build identity) |
| Bindings | #1325 (R bindings for the target fit and the count and copula documents) |
| Docs and guides | #1299 to #1302, #1304, #1305 |

Status on 2026-12-11: every item is merged, the last ones in #1375 to
#1382, and the release PR sets 0.7.0. #1333 (stale statements in the
design notes) stays in milestone 0.7.1.

### 0.7.1 maintenance branch

The owner chose a compatible patch. [PR #1453](https://github.com/EKtheSage/prospicio/pull/1453)
set the version on `maintenance/0.7`. Both [full CI](https://github.com/EKtheSage/prospicio/actions/runs/49095398991)
and the [release rehearsal](https://github.com/EKtheSage/prospicio/actions/runs/49095389599)
passed on the tagged commit. A Rust client that compiled on 0.7.0 failed
on `main` because two public structs gained required fields and two
exhaustive error enums gained variants (#1410, #1412).

The subset includes occurrence ids (#1383), investor premium netting
(#1384), triangle intake and checks (#1386, #1398), diagonal outcomes
(#1388), Arrow interchange (#1389), weighted RMSE (#1390), valuation
cuts (#1391), multi-year results (#1393), premium patterns (#1394),
discounted portfolio cash flows (#1396), column arithmetic (#1397) and
version reporting (#1400). It includes the design corrections (#1333),
the Munich bootstrap option and reference checks (#1275) and CRAN
packaging fixes (#1276). The later check of the published percentages
(#1456) found three discrepancies in the paid chain ladder controls.
Reproducing the Table 9 prediction errors still depends on obtaining the
authors' spreadsheets or run settings.

The [0.7.1 tag run](https://github.com/EKtheSage/prospicio/actions/runs/49192392033)
checked the archive with `--no-manual`. On 2026-12-15 CRAN's Windows and
Debian checks failed while building the PDF. Debian also reported three
triangle help pages with arguments but no usage. The corrections for
0.7.2 keep the pricing formulas in plain text, document the S7 methods
and require the PDF in every check. See
[the incoming findings](../knowledge/environment/cran-tarball.md#incoming-checks-for-071)
for details. Keep #1276 open until CRAN accepts the package.

### 0.8.0 upgrade from 0.7.1

The [0.8.0 milestone](https://github.com/EKtheSage/prospicio/milestone/15)
covers reserving (#1385, #1387, #1392, #1399), grid validation and
signed amounts (#1367, #1368), SciPy severities (#1369), an exact
compound reference (#1370), smaller wheels (#1371), joint loss
distributions (#1372), inuring pairs (#1401) and examples of actuarial
plots (#1306). Some of these additions could ship on their own in a
patch. A release containing all of them needs the new minor version
because of the changes below. The [changelog](../CHANGELOG.md) lists
the differences from 0.7.1.

Status on 2026-12-26: every item is merged, the last one in #1473 (the
minimum Rust 1.101), and the release PR dates 0.8.0. The R manual fix
that 0.7.2 shipped from `maintenance/0.7` (#1468) is in it too (#1469).
CRAN gets no 0.8.0 archive yet, because its Windows machine had Rust
1.92 when it checked 0.7.2 (#1276).

- For a Rust client that lists every field, add `exclude: Vec::new()`
  to `Development` and `OdpBootstrap`. In exhaustive error matches,
  handle `prospicio_reserving::Error::LinkExclusion(_)` and
  `prospicio_core::Error::Cancelled`. These four changes let a client
  built against 0.7.1 compile with the new exclusions (#1387) and
  progress reporting (#1385).
- Destructure grid reports with `..` to ignore fields you do not use.
  For example, `let CompoundReport { grid_mean, .. } = report;` keeps
  working as the report grows. For struct literals, use the fields below
  or take the results directly from the calculation.

  | Rust type | Fields added in 0.8.0 |
  | --- | --- |
  | `DiscretizationReport` | `lower_tail_mass` |
  | `CompoundReport` | `lower_tail_mass`, `validation` |
  | `GridSize` | `zero_index` |
  | `GridCell` | `zero_index`, `validation` |
  | `TowerGrids` | `net_report`, `stage_ceded_reports`, `total_ceded_report` |

  On a nonnegative grid starting at zero, `zero_index` is 0 and
  `lower_tail_mass` is 0.0. A missing validation means no check was
  possible. A failed check still returns the calculated grid (#1367,
  #1368).
- Replace `Tower` struct literals with `Tower::new(layers)?` for layers
  on gross or `Tower::inuring(stages)?` for successive stages. To name
  which layers reduce the losses seen by each later layer, use
  `Tower::inuring_graph(layers, edges)?` (#1401).
- Use a 0.8 reader for `signed_grid` distributions and version 15
  towers with explicit inuring pairs. Ordinary grids and towers built
  by stages keep their existing formats. A 0.7.1 reader rejects the
  new formats.
- In Excel, leave one more row free below `PRO.CAP.AGG.STATS` and
  `PRO.CAP.ELT.AGG`. The new `Validation` row follows the aliasing error.
  With the three default probabilities the results now use 16 and 21
  rows respectively (#1367).
- Age-specific estimates (#1399) build on the exclusion API. When
  sharing a Mack fit with mixed variance exponents, upgrade readers
  first. The new deterministic backtest adapters (#1392) keep the
  successful forecasts after a failed fit. Check `Backtest::failures()`
  for the affected model and diagonal before ranking candidates.
- Check for shared component draws before joining runs as independent
  (#1395). Upgrade Bayesian and neural network readers before sharing
  new version 2 documents (#1404). Keep older copies for clients still
  on 0.7.
- An old event set or year loss table document with a non-null
  `occurrence_ids` extension now fails validation. Write the ids in
  event set version 3 or year loss table version 2 (#1383).
- For a year loss table without occurrence ids, `ylt_from_json`
  returned seven fields in 0.7.1. It now appends `occurrence_ids`
  as the eighth field. The version 1 JSON stays the same. To read
  either result, use `table.get("occurrence_ids")` in Python or
  `table$occurrence_ids` in R. Both handle a missing field as well as
  an explicit `None` or `NULL` (#1383).
- Install Rust 1.101 or later (`rustup update stable`) before building
  0.8.0 from source: a Rust crate, the Python source distribution, a
  checkout or the R package. 0.7 needed 1.92. The published wheels and
  the npm package need no Rust (#1473).
- Review numerical baselines that use `per_risk_inuring`. A fully covered
  loss of 0.25 after a loss of 10^16 now leaves zero net loss where
  0.7.1 left 0.25 (#1415).

### Checking another maintenance patch

Start from the latest released patch. Preserve the per-risk arithmetic
and year loss table fields used by existing 0.7 callers. Shared
occurrences require an explicit identifier in the new document version.
Old document versions on this line ignore the additional field.

For a proposed 0.7.2, compare the candidate with the released 0.7.1
tag using `cargo semver-checks check-release --workspace --baseline-rev v0.7.1 --release-type patch`.
Check the original 0.7.0 clients too. Run the checks on the maintenance
branch itself, including binding signatures, saved documents and
reproducible simulation outputs.

## Each release

1. On the release branch (`maintenance/0.7` for 0.7.x, otherwise
   `main`), set `workspace.package.version`, the `prospicio-*`
   versions in `[workspace.dependencies]` and `Version:` in
   `R/prospicio/DESCRIPTION` to the new version (the release workflow
   fails when `DESCRIPTION` differs), fold the
   pending change fragments (`python3 validation/scripts/fold_changes.py`,
   which empties `changes/` into `knowledge/log.md` and `CHANGELOG.md`
   and deletes the lane files' finished Next bullets),
   and move `CHANGELOG.md`'s "Unreleased" items into a section for the new
   version (breaking changes first, each item with its PR number), in a PR.
2. After it merges, run the **Release** workflow by hand (*Actions →
   Release → Run workflow* on that same branch). Without a tag it builds and tests
   every wheel, the sdist and the crates, and publishes nothing; it also
   runs so every week on its own (#828), so the last scheduled run shows
   whether the wheels still build on every platform. The Linux and macOS
   wheels use `--profile wheel` for thin LTO and symbol stripping. Windows
   uses `--release`. Keep panics unwinding in both profiles for PyO3.
   See the [size and time measurements](../knowledge/environment/wheel-profile.md)
   before changing either profile. The workflow’s
   `semver` job runs `cargo semver-checks check-release --workspace
   --release-type minor` against each crate's last version on crates.io
   (locally: `cargo install cargo-semver-checks --locked`, then the same
   command). Before 1.0 the `semver` job is advisory. Read its own log and
   conclusion even when the workflow succeeds. Reconcile every reported
   Rust API break with the release's **Breaking changes** entries. Review
   numerical behavior and binding requirements separately. Check the
   `cran` job and its five logs before tagging. Registry publication can
   proceed independently of either job.

   When repeating `cargo publish --workspace --dry-run` locally for the
   same version, use fresh `CARGO_HOME` and `CARGO_TARGET_DIR` directories
   for that command. Cargo can otherwise compile an earlier copy from
   its [temporary registry](../knowledge/environment/publishing.md).
   Keep the normal Cargo cache intact.

   Licences, RustSec advisories and crate sources are checked on every
   pull request that changes the dependencies and on the nightly run
   (`cargo deny check`, `deny.toml`). An advisory found by the nightly run
   is fixed, or ignored in `deny.toml` with its reason, before a
   release.
3. Check out the release merge commit that passed the dry run. Read its
   workspace version, tag that commit and push that single tag. The shell
   example uses Python 3.11 or later.

   ```sh
   tag=$(python3 -c 'import tomllib; from pathlib import Path; print("v" + tomllib.loads(Path("Cargo.toml").read_text())["workspace"]["package"]["version"])') &&
     git tag "$tag" HEAD &&
     git push origin "refs/tags/$tag"
   ```

   The workflow checks that the tag and the R package's `DESCRIPTION`
   match the workspace version, builds
   and tests again, then publishes to PyPI and crates.io, and to npm once
   `NPM_PUBLISH` is set (one-time setup, step 4).

   The same run builds and checks the R package's CRAN tarball (its
   `cran` job); submitting it is a separate, manual step ("The CRAN
   submission" below).

   The **XLL** workflow builds the Excel add-in for the same tag and
   attaches it to a draft GitHub release; publish the draft (*Releases*)
   when the add-in is to go out with the version.

   A cloud session can do steps 1 and 2 but cannot push the tag: its git
   access stops at its own branch, and the push comes back `403`. The
   owner pushes the tag.

No registry lets a version be replaced. A bad release is yanked
(`cargo yank`, *Manage project* on PyPI, `npm deprecate` on npm) and fixed
in the next version.
`cargo publish --workspace` uploads the crates one at a time. If it stops
partway, the crates already uploaded stay published, and rerunning it fails
on them; publish the remaining crates with `cargo publish -p <crate>`, in
dependency order.

## The CRAN submission (the maintainer)

CRAN takes a source tarball through its web form, sent by the maintainer
named in `DESCRIPTION`; no workflow uploads it, and nothing here sends
anything to CRAN or to win-builder. The release workflow prepares and
checks the file (#1276):

- Every pull request and `cargo xtask check` stage the R tests on a
  temporary copy (`python3 validation/scripts/test_cran_staging.py`).
  Each test in the tarball must find `helper.R` from the package's
  `tests/` directory. The staging script rewrites the standard lookup
  there. A standalone comment citing a Rust reference test leaves the
  R test eligible for the tarball.
- `cargo xtask generated --check` checks the installed help pages with
  `tools::checkDocFiles()`, including the arguments of S7 constructors.
  An undocumented argument triggers a warning under `R CMD check`.
- The `cran` job (`.github/workflows/cran.yml`) also runs on pull
  requests that change R packaging, the manual, a workspace or crate
  manifest, or `Cargo.lock`. It builds
  `prospicio_<version>.tar.gz` with
  `python3 validation/scripts/cran_tarball.py build <new dir>`, builds it a
  second time to show that the vendored crates come out byte for byte the
  same, and runs `R CMD check --as-cran` on that same tarball with
  released R on Linux, Windows and macOS and R-devel on Linux and Windows.
  Every runner must build the PDF with TinyTeX and validate the HTML
  manual with HTML Tidy. The checks also require usage for help pages
  with arguments.
  Both Linux checks run in a network namespace without network access.
  Each check has its own directory outside the checkout with an empty
  `CARGO_HOME`. A WARNING or an ERROR fails the job. So does a check that
  takes over 7 minutes, the installation aside, on Windows with R-devel:
  CRAN rejects a new package automatically over 10 minutes there. Each job
  prints the seconds of every step (`check-times.tsv`). The weekly release
  report includes the CRAN result. Each `00check.log` lists its NOTEs.
- Its artifacts are the tarball with `inst/AUTHORS` (`cran-tarball`) and
  the check logs and example timings for released R (`cran-check-<os>`)
  and R-devel (`cran-check-<os>-devel`), kept 30 days. Each check also
  retains the PDF manual and its LaTeX log.

What the tarball holds, beyond `R/prospicio`:

- `src/rust/`: the workspace crates `prospicio-r` needs, copied by
  `bootstrap.R` and compared byte for byte with the checkout, and the root
  `Cargo.lock` cut down by cargo to their graph, every entry at the
  workspace's version and checksum.
- `src/rust/vendor.tar.xz`: every third-party crate of that lock file, from
  `cargo vendor --locked`. Crates that no target or build host in the
  script's `PLATFORMS` compiles with `prospicio-r`'s default features
  (optional backends such as `tch` and `cudarc`, other systems'
  `winapi-*`) keep only their manifest and licence files, which cargo
  needs to read the lock file offline; the choice is the same whichever
  machine builds the tarball. The other crates lose their tests, benches
  and examples unless their sources name them. Every crate keeps all its
  licence and notice files byte for byte (any name such as `LICENSE.txt`,
  `NOTICE.txt`, `LICENSE.APACHE`, `COPYRIGHT` or `COPYING.*`, nested ones,
  those under a `LICENSES/` directory and the manifest's `license-file`),
  each `.cargo-checksum.json` lists the kept files with their upstream
  checksums, which cargo verifies when it builds, and the build reads the
  archive back and compares every file with the vendored crates
  (`validation/scripts/test_cran_tarball.py` tests this). For 0.5.0: 252
  of 611 crates with sources, 999 licence files, 15.6 MB, and a 19.0 MB
  tarball.
  `src/Makevars` and `src/Makevars.win` unpack it and build with
  `cargo build --offline --locked -j 2` (CRAN's two-core limit;
  `NOT_CRAN=true` lifts it) and a `CARGO_HOME` of their own under `src/`,
  then remove the unpacked crates and the build directory.
- `configure` and `configure.win` run `tools/rust-check.R`, which finds
  `cargo` and `rustc` on the PATH or in `~/.cargo/bin`
  (`%USERPROFILE%` `.cargo/bin` on Windows), where `src/Makevars*` also
  look, after the PATH, so they run the same tools; it prints their
  versions in the installation log, and stops with install instructions
  when either is missing or `rustc` is older than `SystemRequirements`
  says. With rustc 1.101 or later on Windows it also has Rtools' GCC link
  with rustc's LLD (`src/rust-lld.specs`).
- A lower Rust minimum than the workspace's. `main` requires the current
  stable Rust (1.101); CRAN's machines update late, and its Windows
  machine still had 1.92.0 on 2026-12-19. The script declares `CRAN_RUST`
  (1.92) in the tarball's manifest and `SystemRequirements` and changes no
  source, so the crates `prospicio-r` builds must compile on it. The two
  R-devel jobs of `cran.yml` compile with that version, so a pull request
  that needs a newer Rust there and touches the workflow's paths fails, and
  the weekly release run finds the rest. Then either avoid the new feature
  in those crates or, once CRAN's Windows machine has moved on, raise
  `CRAN_RUST`. The installation log of any package with Rust on CRAN's
  check pages shows the version.
- Whole-program optimization (`VENDOR_CONFIG` in the script): it takes the
  functions the package never calls out of the library, which shortens the
  check on Windows (`knowledge/environment/cran-tarball.md`, "The check
  time on Windows").
- `inst/AUTHORS`: each vendored crate's authors, licence and repository;
  `DESCRIPTION`'s `Authors@R` gains a `ctb`/`cph` entry for the crates'
  authors that points to it. `cargo deny` keeps their licences on CRAN's
  list (`deny.toml`).
- The test files that read the checkout (`validation/reference/`, the
  guides) or run five seconds or more (the NUTS-heavy files, listed in
  the script's `SLOW_TESTS`) are left out of the tarball; CI runs every
  file from the checkout as before. The others are in `tests/cases/`, and
  `tests/run-all.R` (`validation/scripts/cran_tests.R`) runs them in one R
  process. Under `R CMD check`, `.onLoad` gives
  rayon two threads (`R/zzz.R`) unless `RAYON_NUM_THREADS` is set.

To submit a release:

1. After the tag's run of the Release workflow, download the
   `cran-tarball` artifact and read all five `cran-check-*` logs. Each
   should end `Status: OK` or with NOTEs only. Confirm that the Rd contents,
   PDF and HTML checks passed. On resubmission, describe the
   changes since the previous upload and explain any remaining NOTEs.
   `R/prospicio/cran-comments.md` holds the text for the form's comment
   field; bring its sizes and check results up to date from these logs.
   CRAN's submission page says when it is closed (2026-12-22 to 2027-01-07
   for the holidays).
2. Optionally run the same checks on CRAN's own builders: upload the
   tarball to win-builder (https://win-builder.r-project.org/upload.aspx,
   R-devel) and the macOS builder (https://mac.r-project.org/macbuilder/).
   Both e-mail the maintainer.
3. Submit the tarball at https://cran.r-project.org/submit.html, with a
   comment that explains each NOTE. Identify the first submission as
   "New submission". Burn and the other crates account for the installed
   library's size. If the source tarball exceeds CRAN's 10 MB guideline,
   request a size exception.
   Give the exact sizes from the build log for the source tarball and
   `vendor.tar.xz` and explain that the bundled Rust dependencies let
   Cargo install the package offline. The [CRAN Repository Policy](https://cran.r-project.org/web/packages/policies.html)
   describes the size exception and the R-devel check. Offline Linux
   runs can report "unable to verify current time" under "future file
   timestamps" because the check cannot reach the time server.
   `knowledge/environment/cran-tarball.md` has the latest results.
4. Confirm the e-mail CRAN sends the maintainer, and answer the reviewers'
   comments in a new version if they ask for changes.

To build and check the tarball on a laptop: `python3
validation/scripts/cran_tarball.py build <new dir>` (R, Rust and Python
3.11 or later; `--offline` vendors from cargo's cache), then
`python3 validation/scripts/cran_tarball.py check <tarball> <new dir
outside the checkout>`, which installs S7 into a private library. Put
TinyTeX or another complete TeX Live installation on `PATH` first.
Use a recent HTML Tidy (`tidy` on Ubuntu, `tidy-html5` in Homebrew,
included in Rtools on Windows). On Windows, check out with the
`.gitattributes` rules in place, so `configure` and `src/Makevars*` keep
LF line endings.

## Publishing from a laptop instead

For a new crate, or if the workflow cannot be used, the same result comes
from a clean checkout of the tagged commit:

```sh
cargo login                        # paste the crates.io token
cargo publish --workspace          # every publishable crate, in order
```

PyPI uploads from a laptop need wheels for every platform, so they are
best left to the workflow.

The npm package builds on any machine with the `wasm32-unknown-unknown`
target, Node and the pinned `wasm-bindgen` tool (`cargo xtask wasm` prints
the install command):

```sh
cargo xtask wasm                   # builds and tests target/wasm/pkg
cd target/wasm/pkg
npm login
npm publish
```
