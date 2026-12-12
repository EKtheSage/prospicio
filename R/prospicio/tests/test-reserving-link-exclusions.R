suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Link ratios left out by name (`exclude`; docs/design/reserving-v02.md,
# decision 40, issue #1387). The Rust core is checked against R
# ChainLadder's MackChainLadder(weights = W) in
# validation/tests/reserving_link_exclusions.rs; these tests check the
# binding's argument, kept_links() and errors against the same reference.

# Tests run from the repository root (CI and `cargo xtask r`).
raa_long <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
raa <- triangle(raa_long, "origin", "development", "value")

lines <- grep("^#", readLines(validation("reference", "reserving_link_exclusions_r.csv")),
              value = TRUE, invert = TRUE)
# The last column, `source`, holds commas: keep the first seven fields.
fields <- lapply(strsplit(lines[-1], ",", fixed = TRUE), `[`, 1:7)
ref <- stats::setNames(as.data.frame(do.call(rbind, fields), stringsAsFactors = FALSE),
                       strsplit(lines[1], ",", fixed = TRUE)[[1]][1:7])
ref$expected <- as.numeric(ref$expected)
ref <- ref[ref$dataset == "raa" & ref$method == "link=1:12", ]
want <- function(quantity) ref[ref$quantity == quantity, "expected"]

link_1982 <- data.frame(kind = "link", origin = 1982, age = 12)

# The issue's numbers, and Mack's standard error as R's under the weights.
plain <- mack(raa)
m <- mack(raa, exclude = link_1982)
stopifnot(round(plain@ldf[[1]], 4) == 2.9994, round(m@ldf[[1]], 4) == 2.8167,
          round(plain@total_reserve, 1) == 52135.2, round(m@total_reserve, 1) == 51014.8,
          m@excluded, m@n_links[[1]] == 8L)
near(m@total_standard_error, want("total_standard_error"), 1e-9)
near(unname(m@ldf), want("ldf")[order(ref[ref$quantity == "ldf", "arg"])], 1e-9)

# The chain ladder and both bootstraps take the argument.
stopifnot(round(chain_ladder(raa, exclude = link_1982)@ldf[[1]], 4) == 2.8167)
for (boot in list(mack_bootstrap, odp_bootstrap)) {
  a <- boot(raa, n_sims = 500, seed = 1)
  b <- boot(raa, n_sims = 500, seed = 1, exclude = link_1982)
  stopifnot(totals_frame(b)$std_dev < totals_frame(a)$std_dev)
}

# A valuation is a Date and names the links that start on it
# (chainladder-python 0.10.1's drop_valuation = '1988').
v <- chain_ladder(raa, exclude = data.frame(kind = "valuation",
                                            valuation = as.Date("1988-12-31")))
stopifnot(round(v@ldf[[1]], 6) == 2.857994)
expect_error_like(chain_ladder(raa, exclude = data.frame(kind = "valuation", valuation = 1988)),
                  "Dates")

# Mixed kinds in one frame, unused columns NA.
mixed <- data.frame(kind = c("link", "origin"), origin = c(1982, 1985), age = c(12, NA))
stopifnot(chain_ladder(raa, exclude = mixed)@n_links[[1]] == 7L)

# kept_links(): origins by links.
k <- kept_links(raa, exclude = link_1982)
stopifnot(is.logical(k), identical(dim(k), c(10L, 9L)), !k[2, 1], k[1, 1], !k[10, 1],
          identical(colnames(k)[1], "12-24"))
stopifnot(sum(kept_links(raa)) == 45L)

# Errors.
expect_error_like(chain_ladder(raa, exclude = data.frame(kind = "origin", origin = 1975)),
                  "names no observed link ratio")
expect_error_like(chain_ladder(raa, exclude = data.frame(kind = "origin", origin = 1981)),
                  "every link ratio at this age is excluded")
expect_error_like(chain_ladder(raa, exclude = data.frame(kind = "diagonal", origin = 1981)),
                  "unknown kind")
expect_error_like(chain_ladder(raa, exclude = list(origin = 1981)), "kind")
# A fractional origin year or an age past the largest is refused, not cut.
expect_error_like(chain_ladder(raa, exclude = data.frame(kind = "origin", origin = 1982.5)),
                  "whole numbers")
expect_error_like(chain_ladder(raa, exclude = data.frame(kind = "link", origin = 1982,
                                                         age = 1e12)),
                  "whole number of months")
# kept_links() refuses what the fit refuses.
expect_error_like(kept_links(raa, exclude = data.frame(kind = "origin", origin = 1981)),
                  "every link ratio at this age is excluded")
