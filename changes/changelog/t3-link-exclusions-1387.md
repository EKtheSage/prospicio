### Breaking changes

- Rust: `Development` has a new public field, `exclude: Vec<LinkExclusion>`,
  and `OdpBootstrap` one of the same name, so a struct literal of either
  needs `exclude: Vec::new()` (or `..Default::default()`). The reserving
  `Error` has a new variant, `Error::LinkExclusion`, so a `match` on it
  without a wildcard arm needs an arm for it (#1387, #1410).

### Reserving

- Link ratios left out by name: `Development::exclude` takes a list of
  `LinkExclusion`s, one origin's link (`Link { origin, age }`), every link
  of an origin (`Origin`) or every link that starts on a valuation
  diagonal (`Valuation`, chainladder-python's `drop_valuation`). They are
  left out before `n_periods` and the drops, and Mack's standard errors,
  both bootstraps and their one-year views follow them, so an outlying
  link is no longer taken out through a selected factor that carries no
  parameter error. On RAA, leaving out 1982's link from 12 to 24 months
  gives the factor 2.8167 (from 2.9994), the total reserve 51,014.8 (from
  52,135.2) and Mack's total standard error 19,304.7 (from 26,880.7), as R
  ChainLadder's `MackChainLadder(weights = W)`.
  `Development::kept_links(triangle, column)` gives the mask of the link
  ratios used, for an exhibit to strike out the others. Python:
  `exclude=[("link", 1982, 12), ("origin", 1985), ("valuation",
  datetime.date(1988, 12, 31))]` on `ChainLadder`, `Mack`, `MackBootstrap`
  and `OdpBootstrap`, with `ChainLadder.kept_links`; R: `exclude =
  data.frame(kind = "link", origin = 1982, age = 12)` on `chain_ladder()`,
  `mack()`, `mack_bootstrap()` and `odp_bootstrap()`, and `kept_links()`
  (#1387).
