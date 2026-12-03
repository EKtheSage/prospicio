suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Equal link ratios and Mack's sigma (docs/design/triangle.md, #1283): a
# sigma is exactly 0 where every link ratio is the same and the factor is
# made of them alone; an origin moving from 0 to a positive value adds to the
# volume factor without a ratio, so the others keep the formula's sigma. The
# Rust core is checked in validation/tests/reserving_equal_ratios.rs.

zero_start <- function(first) {
  rows <- list(first, c(10, 20, 26), c(20, 40, 60), 30)
  long <- do.call(rbind, lapply(seq_along(rows), function(o) {
    data.frame(origin = 2000 + o, age = 12 * seq_along(rows[[o]]), paid = rows[[o]])
  }))
  triangle(long, "origin", "age", "paid")
}

# 0 to 30 adds its 30 to the volume factor: 3 from ratios of 2, residuals -10
# and -20, the sigma sqrt(30) and the youngest standard error as before.
moved <- mack(zero_start(c(0, 30, 37.5)), average = "volume")
near_abs(unname(moved@standard_error[4]), 59.142952994324595, 1e-11)

# 0 to 0 adds nothing: the ratios are on the factor 2 and the sigma is 0.
stayed <- mack(zero_start(c(0, 0, 0)), average = "volume")
near_abs(unname(stayed@standard_error[4]), 8, 1e-12)

# 1.3 and 1.3000000000000003 over 1 and 26: the factor 1.3 times each start
# rounds to its end, so the plain residuals are 0; taken fused, the sigma is
# its exact value. The second origin's third value gives the second link two
# ratios, so Mack has its sigma.
cancel <- triangle(
  data.frame(origin = c(2001, 2001, 2001, 2002, 2002, 2002, 2003),
             age = c(12, 24, 36, 12, 24, 36, 12),
             paid = c(1, 1.3, 1.6, 26, 33.800000000000004, 40, 13)),
  "origin", "age", "paid"
)
m <- mack(cancel, average = "volume", sigma_interpolation = "mack")
stopifnot(m@ldf[1] == 1.3)
near(m@sigma[1], 6.096514164465497e-16, 1e-12)
