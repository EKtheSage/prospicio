library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Hawkes event sets draw their losses from a sub-stream of their own
# (#1324): a change of the baseline leaves the losses two runs share bit for
# bit, and the result records the draw order's sampler id. The twin of
# python/tests/test_aggregate_hawkes_substreams.py.

sev <- lognormal_from_mean_cv(10, 1.5)
a <- hawkes_event_set(hawkes(2, 12, 24), sev, 500, burn_in = 0.5, seed = 17)
b <- hawkes_event_set(hawkes(3.5, 12, 24), sev, 500, burn_in = 0.5, seed = 17)
compared <- 0
for (y in 1:500) {
  x <- events(a, y)
  z <- events(b, y)
  m <- min(length(x), length(z))
  stopifnot(identical(x[seq_len(m)], z[seq_len(m)]))
  compared <- compared + m
}
stopifnot(compared > 1000, !identical(event_counts(a), event_counts(b)))
s <- provenance(total(a))$samplers
stopifnot(identical(s$value[s$name == "hawkes_event_set"], "substreams/2026-12"))
