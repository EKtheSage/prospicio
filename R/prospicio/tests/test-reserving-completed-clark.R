suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# completed() of Clark's LDF method (reserving-v02.md decision 38 item 16,
# #1249) on GenIns: each reserve emerging by the growth curve, an age for the
# ultimate, each projected cell's standard error. The Rust tests in
# validation/tests/reserving_completed_clark.rs check the numbers.

genins <- triangle(utils::read.csv(validation("data", "genins.csv"), comment.char = "#"),
                   "origin", "development", "value")

fit <- clark_ldf(genins)
cl <- completed(fit, genins)
stopifnot(
  S7::S7_inherits(cl, completed_triangle),
  cl@has_tail_age,
  is.null(cl@levels),
  near(unname(cl@values[, 11]), unname(fit@ultimate), rel = 1e-12),
  near(unname(cl@prediction_error[, 11]), unname(fit@standard_error), rel = 1e-12),
  is.na(cl@prediction_error[1, 1]),
  cl@prediction_error[10, 11] > cl@prediction_error[10, 2],
  "rmsep" %in% names(as.data.frame(cl))
)
