### Reserving

- JavaScript: the completed triangle of a fit, `completedChainLadder`,
  `completedMack` (with each projected cell's prediction error),
  `completedBornhuetterFerguson` and `completedOdpBootstrap` (each cell's
  standard deviation and percentiles at `levels`): a row-major grid per
  segment with each cell's status and the tail's age, and the same cells as
  one long table, from the Rust core (#1274, #1279).
- JavaScript: a key or measure column named `__proto__` is kept in the
  tables of every reserving fit, where it used to vanish (#1279).
