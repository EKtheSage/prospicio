suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# completed() of Mack's model (reserving-v02.md decision 38 item 15, #1249)
# on GenIns: the chain ladder's cells with each projected cell's Mack
# standard error, each row's last the origin's. The Rust tests in
# validation/tests/reserving_completed_mack.rs check the numbers.

genins <- triangle(utils::read.csv(validation("data", "genins.csv"), comment.char = "#"),
                   "origin", "development", "value")

fit <- mack(genins)
m <- completed(fit, genins)
cl <- completed(chain_ladder(genins), genins)
stopifnot(
  is.null(m@levels), is.null(m@std_dev),
  near(m@values, cl@values, rel = 1e-12),
  is.matrix(m@prediction_error),
  is.na(m@prediction_error[1, 1]),
  near(unname(m@prediction_error[2:10, 10]), unname(fit@standard_error[2:10]), rel = 1e-12),
  m@prediction_error[10, 10] > m@prediction_error[10, 2],
  "rmsep" %in% names(as.data.frame(m))
)
