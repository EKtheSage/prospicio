library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# var_excess() and tvar_excess(): the excess of a percentile and of a TVaR
# over the mean (#1343), and the cells of statistics() that report them, the
# twin of python/tests/test_probability_excess_over_mean.py.

# Ten draws that sort to 1, 2, 3, 4, 5, 6, 7, 10, 22 and 40: the sum is 100,
# the mean 10.
ten <- c(4, 1, 10, 2, 3, 40, 5, 6, 7, 22)
s <- sampled(ten)
quantiles <- c("inverted_cdf", "linear", "kth_largest")
tvars <- c("exact", "linear", "whole_years")
stopifnot(mean(s) == 10)

# By hand at 90%: the ninth draw, 22; 22 + 0.1 (40 - 22) at h = 0.9 * 9; the
# largest draw. At 80%: the mean of 22 and 40; the linear quantile function's
# mean over [0.8, 1], 44.76 / 1.8; the two worst whole years.
stopifnot(var_excess(s, 0.9) == 12)
near_abs(vapply(quantiles, function(m) var_excess(s, 0.9, method = m), 0), c(12, 13.8, 30), 1e-12)
near_abs(tvar_excess(s, 0.8), 21, 1e-12)
near_abs(vapply(tvars, function(m) tvar_excess(s, 0.8, method = m), 0),
         c(21, 44.76 / 1.8 - 10, 21), 1e-12)
# Below the mean the excess is negative.
stopifnot(var_excess(s, 0.5) == -5)

# Each is the two calls it replaces, for a vector of levels and each method.
p <- c(0, 0.1, 0.5, 0.8, 0.9, 0.995, 1)
stopifnot(identical(var_excess(s, p), VaR(s, p) - mean(s)),
          identical(tvar_excess(s, p), TVaR(s, p) - mean(s)))
for (m in quantiles) {
  stopifnot(identical(var_excess(s, p, method = m), VaR(s, p, method = m) - mean(s)))
}
for (m in tvars) {
  stopifnot(identical(tvar_excess(s, p, method = m), TVaR(s, p, method = m) - mean(s)))
}
expect_error_like(var_excess(s, 1.5), "probability 1.5 is not in [0, 1]")
expect_error_like(tvar_excess(s, -0.5), "probability -0.5 is not in [0, 1]")
expect_error_like(var_excess(s, 0.5, method = "exact"), "quantile method")
expect_error_like(tvar_excess(s, 0.5, method = "inverted_cdf"), "TVaR method")

# A predictive distribution reads its total: 4, 2, 10 and 24, mean 10.
pd <- predictive_distribution(cbind(c(1, 2, 3, 4), c(3, 0, 7, 20)), data.frame(line = c("a", "b")))
stopifnot(var_excess(pd, 0.75) == 0, tvar_excess(pd, 0.75) == 14,
          identical(var_excess(pd, c(0.5, 1)), VaR(pd, c(0.5, 1)) - mean(pd)),
          identical(tvar_excess(pd, c(0.5, 1)), TVaR(pd, c(0.5, 1)) - mean(pd)))
expect_error_like(var_excess(pd, 2), "probability 2 is not in [0, 1]")

# The table: the excess cells follow the cells of their measure, and every
# cell the table had keeps its name, its order and its value.
legacy <- c("Mean", "SD", "CoV", "Min", "Max", "Variance", "Percentile 50", "Percentile 90",
            "TVaR 80", "Mean + 1 SD", "Mean - 1 SD")
stopifnot(identical(names(statistics(ten, c(50, 90), tvar_levels = 80, sd_multiples = 1)), legacy))
for (q in quantiles) {
  for (t in tvars) {
    before <- statistics(ten, c(50, 90), tvar_levels = 80, sd_multiples = 1, quantile = q, tvar = t)
    after <- statistics(s, c(50, 90), tvar_levels = 80, sd_multiples = 1, quantile = q, tvar = t,
                        var_excess_levels = c(90, 99.5), tvar_excess_levels = 80)
    stopifnot(identical(names(after),
                        c("Mean", "SD", "CoV", "Min", "Max", "Variance", "Percentile 50",
                          "Percentile 90", "Percentile 90 - Mean", "Percentile 99.5 - Mean",
                          "TVaR 80", "TVaR 80 - Mean", "Mean + 1 SD", "Mean - 1 SD")),
              identical(after[legacy], before),
              after[["Percentile 90 - Mean"]] == var_excess(s, 90 / 100, method = q),
              after[["Percentile 99.5 - Mean"]] == var_excess(s, 99.5 / 100, method = q),
              after[["TVaR 80 - Mean"]] == tvar_excess(s, 80 / 100, method = t),
              after[["Percentile 90 - Mean"]] == after[["Percentile 90"]] - after[["Mean"]],
              after[["TVaR 80 - Mean"]] == after[["TVaR 80"]] - after[["Mean"]])
  }
}
expect_error_like(statistics(ten, 50, var_excess_levels = 100.5), "var_excess_levels")
expect_error_like(statistics(ten, 50, tvar_excess_levels = -1), "tvar_excess_levels")

# One row per component of a predictive distribution.
st_pd <- predictive_distribution(cbind(1:10, 2 * (1:10)), data.frame(lob = c("a", "b")))
tab <- statistics(st_pd, 50, tvar_levels = 90, sd_multiples = 1,
                  var_excess_levels = 50, tvar_excess_levels = 90)
stopifnot(identical(names(tab),
                    c("lob", "Mean", "SD", "CoV", "Min", "Max", "Variance", "Percentile 50",
                      "Percentile 50 - Mean", "TVaR 90", "TVaR 90 - Mean", "Mean + 1 SD",
                      "Mean - 1 SD")),
          all(tab[["Percentile 50 - Mean"]] == c(5 - 5.5, 10 - 11)))
near(tab[["TVaR 90 - Mean"]], c(10 - 5.5, 20 - 11), 1e-12)

# Items at a driver's ranks: the excess is the reading less the table's
# mean. The margin is 0.2 at the mean ULR and at its percentile, 0 at the
# largest ULR and 0.05 on average over the two largest.
ulr <- c(0.6, 0.9, 0.5, 0.7, 0.8)
margin <- c(0.3, 0, 0.4, 0.2, 0.1)
co <- co_statistics(list(margin = margin), ulr, 62.5, tvar_levels = 62.5,
                    var_excess_levels = c(62.5, 100), tvar_excess_levels = 62.5)
stopifnot(identical(names(co),
                    c("item", "Mean", "Percentile 62.5", "Percentile 62.5 - Mean",
                      "Percentile 100 - Mean", "TVaR 62.5", "TVaR 62.5 - Mean")),
          co$Mean == 0.2, co[["Percentile 62.5 - Mean"]] == 0,
          co[["Percentile 100 - Mean"]] == -0.2,
          co[["TVaR 62.5 - Mean"]] == co[["TVaR 62.5"]] - co$Mean)
near_abs(co[["TVaR 62.5 - Mean"]], 0.05 - 0.2, 1e-15)
plain <- co_statistics(list(margin = margin), ulr, 62.5, tvar_levels = 62.5)
stopifnot(identical(names(plain), c("item", "Mean", "Percentile 62.5", "TVaR 62.5")),
          identical(co[names(plain)], plain))
co_pd <- predictive_distribution(cbind(ulr, margin), data.frame(kind = c("ulr", "m")))
co_tab <- co_statistics(co_pd, NULL, 50, tvar_levels = double(), var_excess_levels = 50)
stopifnot(identical(names(co_tab), c("kind", "Mean", "Percentile 50", "Percentile 50 - Mean")),
          all(co_tab[["Percentile 50 - Mean"]] == co_tab[["Percentile 50"]] - co_tab$Mean))

# The bootstrap has the cells; the cells it had keep their errors. A shift
# moves the percentile and the mean together, so the excess keeps its error,
# and a doubled item has twice the error. The two arguments take different
# levels, so that a swap of them shows.
x <- (seq_len(1000) * 37) %% 1000
se_plain <- bootstrap_se(x, c(50, 99), replicates = 50, seed = 7, tvar_levels = 99, sd_multiples = 1)
se <- bootstrap_se(x, c(50, 99), replicates = 50, seed = 7, tvar_levels = 99, sd_multiples = 1,
                   var_excess_levels = 99, tvar_excess_levels = 90)
stopifnot(identical(names(se),
                    c("Mean", "SD", "CoV", "Min", "Max", "Variance", "Percentile 50",
                      "Percentile 99", "Percentile 99 - Mean", "TVaR 99", "TVaR 90 - Mean",
                      "Mean + 1 SD", "Mean - 1 SD")),
          identical(se[names(se_plain)], se_plain),
          se[["Percentile 99 - Mean"]] > 0, se[["TVaR 90 - Mean"]] > 0)
by <- bootstrap_se(list(a = x, b = 2 * x + 5), double(), replicates = 50, seed = 7,
                   tvar_levels = 99, sd_multiples = 1,
                   var_excess_levels = 99, tvar_excess_levels = 90)
stopifnot(identical(names(by)[8:10], c("Percentile 99 - Mean", "TVaR 99", "TVaR 90 - Mean")))
for (cell in c("Percentile 99 - Mean", "TVaR 90 - Mean")) {
  stopifnot(by[[cell]][1] == se[[cell]])
  near(by[[cell]][2], 2 * by[[cell]][1], 1e-12)
}

# A book: losses 5, 3, 5, 12 and 12 (mean 7.4), deal means 3.8 and 3.6; in
# the simulation of the book's 80th percentile the deals lose 9 and 3. The
# margins are 15, 17, 15, 8 and 8 (mean 12.6): their low tail is 8.
a <- deal_run("a", rep(10, 5), c(1, 2, 3, 9, 4))
b <- deal_run("b", rep(10, 5), c(4, 1, 2, 3, 8))
book <- deal_book(list(a, b))
cells <- c("Percentile 80 - Mean", "TVaR 60 - Mean")
d <- book_distribution(book, "loss", 80, tvar_levels = 60,
                       var_excess_levels = 80, tvar_excess_levels = 60)
stopifnot(identical(rownames(d$contribution),
                    c("Mean", "Percentile 80", "Percentile 80 - Mean", "TVaR 60",
                      "TVaR 60 - Mean")),
          d$total[["Percentile 80 - Mean"]] == 12 - 7.4)
near(d$total[["TVaR 60 - Mean"]], 12 - 7.4, 1e-14)
near(d$contribution["Percentile 80 - Mean", ], c(9 - 3.8, 3 - 3.6), 1e-13)
m <- book_distribution(book, "margin", 80, tvar_levels = 60, tail = "lower",
                       var_excess_levels = 80, tvar_excess_levels = 60)
stopifnot(m$total[["Percentile 80"]] == 8,
          m$total[["Percentile 80 - Mean"]] == m$total[["Percentile 80"]] - m$total[["Mean"]])
near(m$total[cells], c(8 - 12.6, 8 - 12.6), 1e-14)
for (tab in list(d, m)) {
  near(rowSums(tab$contribution)[cells], tab$total[cells], 1e-13)
  for (part in list(tab$contribution, tab$marginal)) {
    near(part["Percentile 80 - Mean", ], part["Percentile 80", ] - part["Mean", ], 1e-13, 1e-13)
    near(part["TVaR 60 - Mean", ], part["TVaR 60", ] - part["Mean", ], 1e-13, 1e-13)
  }
}
