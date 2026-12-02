# Binding conventions

Conventions that every front end (Python, R, Excel, JavaScript) follows
when it wraps a core crate. Each section names the issue that set it.

## Option names (#990)

A string option that several front ends parse (a process distribution, an
interpolation rule, a family name) has its vocabulary defined once, on the
Rust type that owns it:

- `pub const NAMES: &'static [(&'static str, Self)]`: every name a front
  end accepts, with its variant, the canonical name of each variant first
  and any alias after it.
- `pub fn from_name(name: &str) -> Option<Self>`: the lookup in `NAMES`.
- `pub fn name(self) -> &'static str`: the canonical name, for a front end
  that reports the option back (a Python property, an R print method).

A front end does not repeat the table. It normalizes its own input first,
then looks the name up, and on `None` builds its error with its crate's
`unknown_name(arg, got, NAMES)`, which lists the accepted names in the
form `process must be "gamma" or "none", got "poisson"`:

- **Python** takes the string as given.
- **R** narrows the argument with `match.arg` in the R wrapper, so
  abbreviations keep working, and passes the full name to Rust.
- **Excel** reads the cell with `text_option`, which trims and lower-cases
  it, and maps a blank cell to the type's `Default`.

The default of an omitted option stays in each front end's signature
(Python's keyword default, R's first `match.arg` choice, Excel's blank
cell), so the published signatures do not change.

`Average`, `SigmaInterpolation` and `Interpolation` followed this pattern
first; `ProcessDistribution` is the pilot that #990 named. #990 and #1035
then moved every vocabulary that two or three front ends parsed by hand:
`MackProcess` (Excel's error had listed its names in another order),
`QuantileMethod` and `TvarMethod`, `PairFamily` and `Archimedean`,
`SegmentDependence`, `CoverBasis` (with its aliases `lod` and `rad`),
`CorrelationKind`, `ApproximationKind`, `AnnualReading`, `Statistic` and
`Smoothing`.

Two kinds of entry don't fit a plain `(name, variant)` table, and each
says how it is handled in its `NAMES` doc comment:

- A variant that carries data a front end supplies from another argument
  (`SegmentDependence::RankCorrelation`'s matrix, `Smoothing::Fixed`'s
  parameters). `SegmentDependence`'s entry holds an empty matrix for the
  front end to fill; `Smoothing` leaves `Fixed` out of `NAMES`, since
  Python takes a list of numbers and R the name `"fixed"` with `lambdas`.
- A parameterized variant (`Statistic::Quantile`): `from_name` also reads
  `q<p>`, the form `name` writes.

Excel's tail kinds (`PRO.RES.*`'s `tail`) and severity families
(`PRO.PRICE.*`'s `family`, with parameterizations such as `lognormal_cv`)
stay in the add-in. No other front end parses them as text: Python and R
take typed tail and distribution objects, so there is no second copy to
drift. They move onto a core type when a second front end starts
parsing them by name.

## Method documentation (#991)

A method's definition, formulas, assumptions and references are written
once, in the Rust doc comment of the type or function that implements it
(`docs/architecture.md`, "Documentation"). A binding's documentation
describes the language API: what the object is for in a sentence or two,
its parameters, defaults, return values, errors and examples. In place of
the method's exposition it links to the Rust reference on docs.rs, at the
item's page under `latest`:

- **Python** (numpydoc in the PyO3 doc comment): a sentence that ends with
  the bare URL, as in "The method, its formulas and its reference are
  documented once, in the Rust reference: https://docs.rs/...". A bare
  URL is clickable on the great-docs site and readable in `help()`.
- **R** (roxygen2 with markdown): the same sentence with a markdown link,
  `[Rust reference](https://docs.rs/...)`, which roxygen writes as
  `\href{}{}`: a link on the pkgdown site and in the HTML help, and the
  URL in text help.

The link names the crate that defines the item (`prospicio-pricing`, not
the umbrella `prospicio`). A formula that
the user needs to read a return value (a column's definition, say) may
stay in the binding's `Returns` section.

Limited fluctuation credibility (`LimitedFluctuation`,
`credibility_standard()`) is the pilot, and the Mack bootstrap
(`MackBootstrap`, `mack_bootstrap()`, `mack_one_year()`) followed, its
link to the `mack_bootstrap` module page, whose documentation holds the
method. Bühlmann–Straub (`buhlmann_straub`) and Hachemeister
(`hachemeister`) closed #991: their binding docs keep the model in a
sentence and what the arguments do, and link to their structs' pages.
A new binding follows the same rule from its first PR.

## The R package's S7 hooks, error calls and renames (#1261)

The R package requires S7 1.0.0 (`Imports: S7 (>= 1.0.0)`) and follows
its package API:

- **Hooks.** `R/zzz.R` holds `.onLoad()` calling `S7::S7_on_load()`,
  `.onUnload()` calling `S7::S7_on_unload()`, and a top-level
  `S7::S7_on_build()`. `zzz.R` collates last, after every method
  registration: roxygen2 writes `Collate` from the `@include` tags, and
  `zzz.R` sorts last and is included by no file. A new file needs no
  change to it. No other file defines `.onLoad()` or `.onUnload()`.
  `S7_on_unload()` unregisters methods on S7 generics of other packages
  and removes `S7_on_load()`'s hooks; the S3 methods registered on base
  and stats generics stay registered after an unload, as base R leaves
  them, until the next load replaces them.
- **Error calls.** A Rust error is raised in R by `rust_result(x, call)`
  and names the call that reached the generic or function, never the
  method or a helper. This holds for the errors `rust_result()` raises,
  not for errors that R itself raises earlier in a method:
  - in a method of an S7 generic (`VaR`, `draws`, `ceded`,
    `predict_distribution`), `call` is `S7::S7_generic_call()`, which
    also works from a helper the method calls;
  - in a method that an S7 class registers on an S3 generic of base or
    stats (`predict`, `residuals`, `quantile`, `vcov`), where
    `S7_generic_call()` is not supported, `call` is
    `s3_call(sys.call(), quote(<generic>))`: the method's own call, with
    the arguments as the caller wrote them (names, order, and a forwarded
    `...` as `...`), under the generic's bare name, so `stats::predict`
    or an alias of `predict` shows as `predict`;
  - in a plain function, `call` is left to `rust_result()`'s default, the
    function's own call, or is `sys.call()`; an internal helper takes the
    exported function's `sys.call()` as an argument (`zero_fit()`).

  No code counts frames (`sys.call(sys.parent(n))`) to find a call.
  `R/prospicio/tests/test-r-s7-lifecycle.R` checks each kind.
- **Renames.** A class, generic or property of the R package that is
  renamed or removed keeps working for at least one minor release, with a
  warning, before it goes:
  - a class: `S7::deprecated_class("old", ..., when = "<version>", new =
    <class>)`, with `alias = TRUE` when the old name should construct the
    new class;
  - a generic: `S7::deprecated_generic("old", when = "<version>", new =
    <generic>)`, which forwards calls and method registrations to the new
    generic;
  - a property: `S7::deprecated_property("old", new = "<name>", when =
    "<version>")` in the class's `properties`, which forwards reads and
    writes.

  `when` is the package version that first carries the deprecation, and
  the signal is S7's default base R warning (the package does not depend
  on lifecycle). The R binding keeps the old name exported and documented
  as deprecated, and the PR adds a changelog line under "Breaking changes"
  for the release that finally removes it. A rename in Rust or Python
  does not by itself rename the R API.
