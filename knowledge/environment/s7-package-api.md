---
type: Environment Fact
title: S7 1.0's package hooks and error calls in the R package
description: The R package requires S7 1.0.0 and calls S7_on_load, S7_on_unload and S7_on_build from R/zzz.R, which collates last; S7_generic_call() gives the user's call in a method of an S7 generic but errors in a method that an S7 class registers on an S3 generic such as predict, whose own sys.call() names the method; the old frame-counting helper named s7_call() or the caller's call there.
tags: [environment, r, bindings, s7, errors]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-02T00:00:00Z }
stale_after: 2027-06-02T00:00:00Z
sources:
  - id: s7-source
    resource: https://cran.r-project.org/package=S7
    title: S7 1.0.0 (CRAN, 2026-11-19), NEWS.md and the help pages of S7_on_load, S7_generic_call, deprecated_class, deprecated_generic and deprecated_property
  - id: probe
    resource: process:local session t3/s7-lifecycle-error-calls (#1261), 2026-12-02
    title: conditionCall() of Rust errors from the installed package before and after the change, S7 1.0.0 and R 4.5.3 on Windows
  - id: test
    resource: ../R/prospicio/tests/test-r-s7-lifecycle.R
    title: The R test of the hooks, the error calls and an unload and reload
---

# Facts (2026-12-02)

* S7 1.0.0 reached CRAN on 2026-11-19 and still needs only R 4.2.0. Its
  package hooks are `S7_on_load()` (the new name of `methods_register()`,
  which stays as an alias), `S7_on_unload()` and `S7_on_build()`. The
  first is called from `.onLoad()` and the second from `.onUnload()`. The
  third is called at the top level of `zzz.R`, after every method
  registration, never inside `.onLoad()`.[^s7-source]
* Since #1261 `R/prospicio/DESCRIPTION` imports `S7 (>= 1.0.0)`, and
  `R/prospicio/R/zzz.R` holds the three hooks. roxygen2's
  `update_collate()` puts `zzz.R` last in `Collate` with no `@include`
  tag of its own, since it sorts last and nothing includes it.[^probe]
* `S7_on_build()` removed 17 names from the package namespace: the copies
  of the external generics that `S7::method<-` used to leave there
  (`print`, `summary`, `mean`, `quantile`, `aggregate`, `predict`, `coef`,
  `vcov`, `residuals`, `format`, `subset`, `as.data.frame` and others).
  Methods on those generics still dispatch, and `codetools` finds no
  unbound function in the namespace. Note that `quantile` and `aggregate`
  still come from the `importFrom(stats, ...)` line.[^probe]
* `S7_on_unload()` unregisters the methods a package registered on *S7*
  generics of other packages. The S3 methods that `S7_on_load()` registers
  on base and stats generics (281 `prospicio::` entries in their
  `.__S3MethodsTable__.`) stay after `unloadNamespace("prospicio")`, as
  base R leaves any package's S3 registrations. A reload overwrites them.
  An unload and reload under `options(warn = 2)` raises no warning.[^probe] [^test]
* `S7::S7_generic_call()` returns the call the user made to an S7
  generic, such as `VaR(d, 2)`, `prospicio::VaR(d, 2)` or `VaR(x, 2)` from
  inside a function. It works from a helper that the method calls and in
  a promise that `rust_result()` forces. Called outside a method of an S7
  generic, it stops with "Must be called from within a method". That
  covers a method that an S7 class registers on an S3 generic (S7's help
  page says so), and a plain function.[^s7-source] [^probe]
* Before #1261 every caller used `s7_call()`, defined as
  `sys.call(sys.parent(2))`. It gave the same call as `S7_generic_call()`
  in methods of S7 generics. In the 18 methods on stats generics
  (`predict`, `residuals`, `hatvalues`, `rstandard`, `cooks.distance`,
  `vcov`) and in the exported `vuong_test()`, `count_log_likelihoods()`,
  `quantreg_fit()` and `expectreg_fit()`, it named `s7_call()` at the top
  level, or the caller's own call from inside a function. Those now take
  `s3_call(sys.call(), quote(predict))`, which replaces the method name
  in the method's own call (`predict.prospicio::glm_model(...)`), or their
  own `sys.call()`. The S3 method's call keeps the caller's argument
  expressions, names and order (a forwarded `...` stays `...`), but not
  a `stats::` prefix or an alias: `stats::predict(offset = o, newdata = d,
  object = m)` reads `predict(offset = o, newdata = d, object = m)`.[^probe] [^test]
* `deprecated_class()`, `deprecated_generic()` and `deprecated_property()`
  keep an old name working while warning: a renamed generic forwards calls
  and method registrations to `new`, and a renamed property forwards reads
  and writes. The signal is a base R warning by default, or lifecycle's
  `deprecate_warn()` and `deprecate_stop()`, which need lifecycle as a
  dependency. The R package's rule for using them is in
  `docs/design/bindings.md`.[^s7-source]

[^s7-source]: S7 1.0.0's NEWS.md and its help pages.
[^probe]: The comparison of the installed package's error calls and namespace before and after the change.
[^test]: `R/prospicio/tests/test-r-s7-lifecycle.R`.
