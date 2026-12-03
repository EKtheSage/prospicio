suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Liu and Verrall's (2010) bootstrap of the Munich chain ladder
# (docs/design/reserving-v02.md, decision 39). The Rust core is checked
# against a numpy port of the paper and the paper's Table 8 in
# validation/tests/reserving_munich_bootstrap.rs; these tests check the
# binding's arguments, results, frames, print and errors, and the port's
# resampled parameters through R.

# Tests run from the repository root (CI and `cargo xtask r`).
read_triangle <- function(name) {
  long <- utils::read.csv(validation("data", paste0(name, ".csv")), comment.char = "#")
  triangle(long, "origin", "development", c("paid", "incurred"))
}
mcl <- read_triangle("mcl")
lloyds <- read_triangle("lloyds_liu_verrall")
file <- "reserving_munich_bootstrap_python.csv"

# The point estimate is the Munich fit's.
boot <- munich_bootstrap(mcl, n_sims = 1000, seed = 1)
point <- munich_chain_ladder(mcl)
stopifnot(S7::S7_inherits(boot, munich_bootstrap_fit))
stopifnot(S7::S7_inherits(boot@munich, munich_fit))
near(boot@munich@ultimate_paid, point@ultimate_paid)
near(boot@munich@ultimate_incurred, point@ultimate_incurred)
stopifnot(identical(boot@origins, point@origins), identical(boot@development, 12L * 1:7))
stopifnot(boot@reserves_paid@n_sims == 1000, identical(boot@reserves_paid@dims, "origin"))
stopifnot(boot@correlation > -1, boot@correlation < 1)

# A seed reproduces its draws.
again <- munich_bootstrap(mcl, n_sims = 1000, seed = 1)
other <- munich_bootstrap(mcl, n_sims = 1000, seed = 2)
stopifnot(identical(mean(boot@reserves_paid), mean(again@reserves_paid)))
stopifnot(identical(variance(boot@reserves_incurred), variance(again@reserves_incurred)))
stopifnot(!identical(mean(boot@reserves_paid), mean(other@reserves_paid)))

# The residual grids: origin x development, the latest diagonal empty.
r <- boot@residuals_paid
stopifnot(identical(dim(r), c(7L, 7L)), all(is.na(r[cbind(1:7, 7:1)])), !is.na(r[1, 1]))
stopifnot(identical(dim(boot@residuals_q), c(7L, 7L)))
n <- sum(!is.na(r))

# One resample's parameters match the numpy port's to round-off.
for (scheme in c("identity", "stride", "reverse")) {
  picks <- switch(scheme, identity = seq_len(n) - 1, stride = (7 * (seq_len(n) - 1) + 3) %% n,
                  reverse = rev(seq_len(n) - 1))
  got <- boot@resampled(picks)
  test <- paste0("resampled;", scheme)
  near(got$lambda_paid, reference(file, dataset = "mcl", test = test, quantity = "lambda_paid"),
       rel = 1e-10, abs = 1e-9)
  near(got$lambda_incurred, reference(file, dataset = "mcl", test = test,
                                      quantity = "lambda_incurred"), rel = 1e-10, abs = 1e-9)
  for (k in 0:5) {
    near(got$ldf_paid[k + 1], reference(file, dataset = "mcl", test = test, quantity = "ldf_paid",
                                        arg = k), rel = 1e-10, abs = 1e-9)
    near(got$sigma_incurred[k + 1], reference(file, dataset = "mcl", test = test,
                                              quantity = "sigma_incurred", arg = k),
         rel = 1e-10, abs = 1e-9)
  }
  for (o in 1:7) {
    near(got$ultimate_paid[o], reference(file, dataset = "mcl", test = test,
                                         quantity = "ultimate_paid", arg = 2000 + o),
         rel = 1e-10, abs = 1e-9)
    near(got$ultimate_incurred[o], reference(file, dataset = "mcl", test = test,
                                             quantity = "ultimate_incurred", arg = 2000 + o),
         rel = 1e-10, abs = 1e-9)
  }
}
expect_error_like(boot@resampled(0), "pick")

# The frames.
frame <- as.data.frame(boot)
stopifnot(nrow(frame) == 7, all(c("reserve_paid", "mean_paid", "std_dev_incurred") %in% names(frame)))
totals <- totals_frame(boot)
stopifnot(nrow(totals) == 1)
near(totals$correlation, boot@correlation)
near(totals$mean_paid, mean(boot@reserves_paid))
printed <- capture.output(print(boot))
stopifnot(startsWith(printed[1], "<munich_bootstrap_fit> 1000 simulations"))

# The completed triangles.
fit <- munich_bootstrap(lloyds, n_sims = 2000, seed = 3)
for (response in c("paid", "incurred")) {
  done <- completed(fit, lloyds, response = response)
  stopifnot(all(done@status[1, ] == "observed"), all(done@status[10, -1] == "projected"))
  stopifnot(done@std_dev[10, 10] > 0, is.na(done@std_dev[1, 1]))
  p <- done@percentiles[10, 10, ]
  stopifnot(p[1] <= p[2], p[2] <= p[3])
}
expect_error_like(completed(fit, lloyds, "incurred", response = "paid"), "")
bare <- munich_bootstrap(lloyds, n_sims = 100, cell_levels = numeric(0))
stopped <- tryCatch(completed(bare, lloyds), prospicio_not_supported = function(e) "caught")
stopifnot(identical(stopped, "caught"))

# The settings.
for (process in c("gamma", "lognormal", "residuals", "none")) {
  f <- munich_bootstrap(mcl, n_sims = 200, seed = 1, process = process)
  stopifnot(variance(f@reserves_paid) > 0)
}
# The residual process on a column flat at every link (paid link ratios
# 1.5, 1.2 and 1.1): its variance is 0 at every step and it needs no pool,
# so it stays at its forecast while the other column varies, either way round.
flat_paid <- triangle(
  data.frame(
    origin = c(2001, 2001, 2001, 2001, 2002, 2002, 2002, 2003, 2003, 2004),
    development = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
    paid = c(100, 150, 180, 198, 80, 120, 144, 90, 135, 70),
    incurred = c(200, 230, 240, 236, 170, 210, 205, 160, 190, 150)
  ),
  "origin", "development", c("paid", "incurred")
)
# The elevens' first link ratios are all 15/11, though the factor times 11
# rounds to 14.999999999999998: their sigma is still exactly 0.
elevens_long <- data.frame(
  origin = c(2001, 2001, 2001, 2001, 2002, 2002, 2002, 2003, 2003, 2004),
  development = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
  paid = c(11, 15, 30, 33, 11, 15, 30, 11, 15, 11),
  incurred = c(200, 230, 240, 236, 170, 210, 205, 160, 190, 150)
)
elevens <- triangle(elevens_long, "origin", "development", c("paid", "incurred"))
for (tri in list(flat_paid, elevens)) {
  for (way in list(c("paid", "incurred"), c("incurred", "paid"))) {
    f <- munich_bootstrap(tri, way[1], way[2], n_sims = 1000, seed = 52,
                          process = "residuals", sigma_interpolation_paid = "mack",
                          sigma_interpolation_incurred = "mack")
    sds <- c(sqrt(variance(total(f@reserves_paid))), sqrt(variance(total(f@reserves_incurred))))
    if (way[1] == "incurred") sds <- rev(sds)
    stopifnot(sds[1] < 1e-9, sds[2] > 1)
  }
}
expect_error_like(munich_bootstrap(mcl, process = "poisson"), "should be one of")
expect_error_like(munich_bootstrap(mcl, cell_levels = 1.5), "cell_levels")
expect_error_like(munich_bootstrap(mcl, incurred = "missing"), "missing")
