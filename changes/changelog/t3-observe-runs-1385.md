### Distributions and probability

- Report progress and cancel long bootstraps, diagonal backtests, event and
  tower simulations, cash flows and portfolio returns between blocks.
  Rust accepts a `RunObserver`, Python checks for Ctrl+C, and R accepts a
  function in `options(prospicio.progress = ...)` (#1385, #1416).
