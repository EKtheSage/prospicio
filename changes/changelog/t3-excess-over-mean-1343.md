### Distributions and probability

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
