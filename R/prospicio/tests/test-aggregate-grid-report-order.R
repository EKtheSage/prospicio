library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# A caller using indices from 0.7.1 must still read the same quantity.
n <- poisson_count(2)
x <- gamma_distribution(2, 3)
units <- list(list(n, x))
g <- discretize(x, 1, 64)
stopifnot(identical(names(g@report)[1:7],
                    c("method", "step", "points", "tail_mass", "source_mean", "grid_mean", "mean_error")),
          g@report[[5]] == 6, identical(g@report$lower_tail_mass, 0))

sizing <- c("step", "points", "extent", "method", "moment_extent", "jump_extent", "tail_estimate")
auto <- compound_auto(n, x, log2 = 9)@report
for (size in list(recommend_grid(n, x, log2 = 9), recommend_portfolio_grid(units, log2 = 9),
                  auto[[8]])) {
  stopifnot(identical(names(size)[1:7], sizing), size[[2]] == 512,
            identical(size$zero_index, 0), identical(size$origin, 0))
}

compound <- c("method", "points", "tail_mass", "aliasing_error",
              "expected_mean", "grid_mean", "mean_error")
stopifnot(identical(names(auto)[1:8], c(compound, "sizing")))
for (report in list(compound_distribution(n, g, 256, "fft")@report, auto)) {
  stopifnot(identical(names(report)[1:7], compound), identical(report[[4]], report$aliasing_error),
            identical(report$lower_tail_mass, 0), is.list(report$validation))
}

columns <- c("d_step", "d_log2", "step", "log2", "score", "severity_mean", "severity_cv",
             "severity_skew", "aggregate_mean", "aggregate_cv", "aggregate_skew",
             "tail_mass", "aliasing_error", "defective", "selected", "note")
for (audit in list(audit_grid(n, x, step = 1, log2 = 9),
                   audit_portfolio_grid(units, step = 1, log2 = 9))) {
  stopifnot(identical(names(audit)[1:8],
                      c("cells", "selected", "step", "log2", "score", "probed", "grew", "reason")),
            identical(names(audit$cells)[1:16], columns),
            audit$cells[[3]][audit[[2]]] == audit$step,
            identical(audit$zero_index, 0), identical(audit$cells[[17]], audit$cells$zero_index),
            all(audit$cells$zero_index == 0),
            length(audit$validation) == nrow(audit$cells))
}
