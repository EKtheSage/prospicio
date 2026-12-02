suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# completed() of the ODP GLM and the APC GLM (reserving-v02.md decision 38
# item 14, #1248) on GenIns: the point estimate with each projected cell's
# prediction error, and with levels or n_sims the simulated spread. The Rust
# tests in validation/tests/reserving_completed_glm.rs check the numbers.

genins <- triangle(utils::read.csv(validation("data", "genins.csv"), comment.char = "#"),
                   "origin", "development", "value")

fit <- odp_glm(genins)
glm <- completed(fit, genins)
cl <- completed(chain_ladder(genins), genins)
stopifnot(
  S7::S7_inherits(glm, completed_triangle),
  is.null(glm@levels), is.null(glm@std_dev),
  near(glm@values, cl@values, rel = 1e-8),
  is.matrix(glm@prediction_error),
  is.na(glm@prediction_error[1, 1]),
  glm@prediction_error[10, 10] > glm@prediction_error[10, 2],
  "rmsep" %in% names(as.data.frame(glm)),
  is.null(cl@prediction_error)
)
sim <- completed(fit, genins, n_sims = 2000, seed = 1)
stopifnot(
  identical(sim@levels, c(0.05, 0.5, 0.95)), sim@n_sims == 2000L,
  near(sim@prediction_error[10, 10], glm@prediction_error[10, 10])
)
other <- completed(fit, genins, levels = 0.25, seed = 1)
stopifnot(identical(other@levels, 0.25), other@n_sims == 10000L)
expect_error_like(completed(fit, genins, levels = 1.5), "")

apc <- apc_glm(genins, effects = "apc")
stopifnot(
  identical(completed(apc, genins)@values, completed(apc@odp_fit, genins)@values),
  completed(apc, genins, n_sims = 500)@n_sims == 500L
)
