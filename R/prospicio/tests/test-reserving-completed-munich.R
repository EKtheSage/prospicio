suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# completed() of the Munich chain ladder (reserving-v02.md decision 38 item
# 17, #1249) on MCLpaid and MCLincurred: paid and incurred developed
# together, each row ending at the Munich ultimate. The Rust tests in
# validation/tests/reserving_completed_munich.rs check every cell against R.

long <- utils::read.csv(validation("data", "mcl.csv"), comment.char = "#")
mcl <- triangle(long, "origin", "development", c("paid", "incurred"))
fit <- munich_chain_ladder(mcl)
paid <- completed(fit, mcl)
incurred <- completed(fit, mcl, response = "incurred")
stopifnot(
  S7::S7_inherits(paid, completed_triangle),
  paid@column == "paid", incurred@column == "incurred",
  is.null(paid@prediction_error), is.null(paid@levels),
  near(unname(paid@values[, 7]), unname(fit@ultimate_paid), rel = 1e-12),
  near(unname(incurred@values[, 7]), unname(fit@ultimate_incurred), rel = 1e-12),
  paid@status[7, 2] == "projected"
)
expect_error_like(completed(fit, mcl, response = "outstanding"), "should be one of")
