suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# completed() of the paid-incurred chain (reserving-v02.md decision 38 item
# 18, #1249) on USAA: the paid triangle with each future cell's posterior
# mean and prediction error, each row's last the fit's ultimate and std_err.
# The Rust tests in validation/tests/reserving_completed_pic.rs check the
# numbers.

long <- utils::read.csv(validation("data", "usaa.csv"), comment.char = "#")
tri <- triangle(long, "origin", "development", c("paid", "incurred"))
fit <- paid_incurred_chain(tri, "paid", "incurred")
pic <- completed(fit, tri, "paid")
n <- length(fit@ultimate)
stopifnot(
  S7::S7_inherits(pic, completed_triangle),
  pic@column == "paid",
  is.null(pic@levels),
  near(unname(pic@values[, n]), unname(fit@ultimate), rel = 1e-12),
  is.na(pic@prediction_error[1, n]),
  near(unname(pic@prediction_error[-1, n]), unname(fit@std_err[-1]), rel = 1e-10),
  pic@prediction_error[n, n] > pic@prediction_error[n, 2],
  "rmsep" %in% names(as.data.frame(pic))
)
expect_error_like(completed(fit, tri, "incurred"), "paid")
inc <- completed(fit, tri, response = "incurred")
stopifnot(
  inc@column == "incurred",
  near(unname(inc@values[-1, n]), unname(fit@ultimate[-1]), rel = 1e-12),
  near(unname(inc@prediction_error[-1, n]), unname(fit@std_err[-1]), rel = 1e-10)
)
