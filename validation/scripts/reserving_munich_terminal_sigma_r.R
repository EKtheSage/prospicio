# Regenerate validation/reference/reserving_munich_terminal_sigma_r.csv from
# R ChainLadder's MunichChainLadder on two examples, under three conventions
# for the sigma of the last link, the one link with a single link ratio:
#
#   mcl     MCLpaid and MCLincurred (the triangles of validation/data/mcl.csv),
#           Quarg and Mack's example
#   lloyds  validation/data/lloyds_liu_verrall.csv, Liu and Verrall's (2010)
#           Tables 6 and 7
#
# The conventions:
#
#   est.sigma=Mack        est.sigmaP = est.sigmaI = "Mack", Mack's rule
#                         sqrt(min(s[n-1]^4 / s[n-2]^2, s[n-2]^2, s[n-1]^2))
#   est.sigma=log-linear  R's default, which on this data falls back to
#                         Mack's rule with a warning (its log-linear model of
#                         sigma has a p-value above 5%); the warning is in the
#                         `warning` rows
#   est.sigma=0.1         est.sigmaP = est.sigmaI = 0.1, the example of
#                         ?MunichChainLadder: a number replaces the last
#                         link's sigma (a vector of length k the last k), the
#                         rhos still filled log-linearly. Its reserves are
#                         Liu and Verrall's (2010) Table 3 MCL column on mcl,
#                         paid 6846 and incurred 7163 in total, and their
#                         Table 8 MCL column on lloyds, paid 16192 and
#                         incurred 17092, each origin to the unit.
#
# Run from the repository root:
#
#     Rscript validation/scripts/reserving_munich_terminal_sigma_r.R
#
# `arg` is the origin year (2001 for R's origin 1) for per-origin quantities,
# the age in months for per-age ones, and empty otherwise. reserve_paid is
# the paid ultimate less the latest paid, reserve_incurred the incurred
# ultimate less the latest paid (as Liu and Verrall's tables).

suppressPackageStartupMessages(library(ChainLadder))

OUT <- "validation/reference/reserving_munich_terminal_sigma_r.csv"
VER <- as.character(packageVersion("ChainLadder"))
REL <- 1e-12
ABS <- 1e-9

rows <- character(0)
dataset <- NULL
emit <- function(test, quantity, arg, value, source) {
  rows <<- c(rows, sprintf("%s,%s,%s,%s,%s,%s,%s,\"%s\"", dataset, test, quantity, arg,
                           if (is.character(value)) value else sprintf("%.17g", value),
                           format(ABS), format(REL), source))
}

arms <- list(
  list(test = "est.sigma=Mack", sigma = "Mack", label = "'Mack'"),
  list(test = "est.sigma=log-linear", sigma = "log-linear", label = "'log-linear'"),
  list(test = "est.sigma=0.1", sigma = 0.1, label = "0.1")
)
lloyds <- read.csv("validation/data/lloyds_liu_verrall.csv", comment.char = "#")
examples <- list(
  list(dataset = "mcl", paid = MCLpaid, incurred = MCLincurred,
       call = "MunichChainLadder(MCLpaid, MCLincurred"),
  list(dataset = "lloyds",
       paid = as.triangle(lloyds, origin = "origin", dev = "development", value = "paid"),
       incurred = as.triangle(lloyds, origin = "origin", dev = "development", value = "incurred"),
       call = "MunichChainLadder(paid, incurred of lloyds_liu_verrall.csv")
)
for (ex in examples) {
dataset <- ex$dataset
n <- ncol(ex$paid)
ages <- 12 * seq_len(n)
years <- 2000 + seq_len(nrow(ex$paid))
latest <- getLatestCumulative(ex$paid)
for (a in arms) {
  warned <- character(0)
  m <- withCallingHandlers(
    MunichChainLadder(ex$paid, ex$incurred, est.sigmaP = a$sigma, est.sigmaI = a$sigma),
    warning = function(w) {
      warned <<- c(warned, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  src <- sprintf("R ChainLadder %s: %s, est.sigmaP = %s, est.sigmaI = %s)",
                 VER, ex$call, a$label, a$label)
  emit(a$test, "warnings", "", length(warned), paste0(src, ": number of warnings"))
  emit(a$test, "lambda_paid", "", coef(m$lambdaP)[1], paste0(src, "$lambdaP"))
  emit(a$test, "lambda_incurred", "", coef(m$lambdaI)[1], paste0(src, "$lambdaI"))
  ult <- ncol(m$MCLPaid)
  for (o in seq_along(years)) {
    emit(a$test, "reserve_paid", years[o], m$MCLPaid[o, ult] - latest[o], paste0(src, "$MCLPaid less the latest paid"))
    emit(a$test, "reserve_incurred", years[o], m$MCLIncurred[o, ult] - latest[o], paste0(src, "$MCLIncurred less the latest paid"))
  }
  emit(a$test, "reserve_paid", "total", sum(m$MCLPaid[, ult] - latest), paste0(src, "$MCLPaid less the latest paid, total"))
  emit(a$test, "reserve_incurred", "total", sum(m$MCLIncurred[, ult] - latest), paste0(src, "$MCLIncurred less the latest paid, total"))
  for (s in seq_len(n)) {
    emit(a$test, "rho_paid", ages[s], m$rhoP.sigma[s], paste0(src, "$rhoP.sigma"))
    emit(a$test, "rho_incurred", ages[s], m$rhoI.sigma[s], paste0(src, "$rhoI.sigma"))
  }
  for (s in seq_len(n - 1)) {
    emit(a$test, "sigma_paid", ages[s], m$MackPaid$sigma[s], paste0(src, "$MackPaid$sigma"))
    emit(a$test, "sigma_incurred", ages[s], m$MackIncurred$sigma[s], paste0(src, "$MackIncurred$sigma"))
  }
}
}

header <- c(
  sprintf("# Generated by validation/scripts/reserving_munich_terminal_sigma_r.R with %s, ChainLadder %s.",
          R.version.string, VER),
  "# The Munich chain ladder on MCLpaid and MCLincurred (mcl) and Liu and Verrall's Lloyd's data (lloyds) under three conventions for the last link's sigma.",
  "dataset,test,quantity,arg,expected,abs_tol,rel_tol,source")
writeLines(c(header, rows), OUT)
