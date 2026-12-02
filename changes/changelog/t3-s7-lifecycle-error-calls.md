### Breaking changes

- R: the package requires S7 1.0.0 or later (`Imports: S7 (>= 1.0.0)`);
  update S7 before installing it (#1261, #1280).

### Bindings

- R: the package uses S7 1.0's hooks (`S7_on_load()`, `S7_on_unload()`
  and `S7_on_build()` in `R/zzz.R`), so its namespace no longer holds
  copies of `print`, `predict` and the other generics it adds methods to.
  `S7_on_unload()` unregisters methods on S7 generics of other packages;
  the S3 methods on base and stats generics stay registered after
  `unloadNamespace()` until the next load replaces them. Rust errors raised in methods of S7 generics take their
  call from `S7::S7_generic_call()` (#1261, #1280).

### Fixes

- R: a Rust error raised in `predict()`, `residuals()`, `hatvalues()`,
  `rstandard()`, `cooks.distance()` or `vcov()` on a fitted model, or in
  `vuong_test()`, `count_log_likelihoods()`, `quantreg_fit()` or
  `expectreg_fit()`, names the call that reached it: the generic's or
  function's name with the arguments as written (an S3 method shows the
  bare generic name, so `stats::predict(...)` reads `predict(...)`). It
  used to name `s7_call()`, or the function the call was made from
  (#1261, #1280).
