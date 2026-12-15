# Regenerate validation/reference/reserving_link_exclusions_r.csv from R ChainLadder.
#
# Run from the repository root:
#
#     Rscript validation/scripts/reserving_link_exclusions_r.R
#
# Link ratios left out by name (decision 40 of docs/design/reserving-v02.md,
# issue #1387) against R ChainLadder's MackChainLadder(weights = W), where W
# is a 0/1 matrix of the triangle's dimensions: W[i, j] = 1 keeps the link
# ratio from development j to j + 1 of origin i. The script builds W itself
# from the rule of the decision, apart from the library:
#
# * link=O:A leaves out origin O's link ratio that starts at age A months;
# * origin=O leaves out every link ratio of origin O;
# * valuation=Y leaves out every link ratio whose starting cell is valued at
#   the end of year Y (chainladder-python's drop_valuation);
# * then n_periods = n keeps the link ratios that start on the latest n
#   diagonals, and drop_high and drop_low leave out the highest and lowest
#   of those still kept at each age, ties broken by the starting value,
#   unless that would leave none.
#
# Cases for which R falls back to Mack's sigma rule (a warning) are left out
# and listed in the header. Rows give Mack's factors, sigmas, standard
# errors by origin and in total, and the total reserve, for each setting.
# `arg` is the 0-based development index k (k links age k to k+1) for the
# per-age quantities, the origin year for the per-origin ones, empty for
# totals.

suppressPackageStartupMessages(library(ChainLadder))

OUT <- "validation/reference/reserving_link_exclusions_r.csv"
DATASETS <- c("raa", "genins")
VER <- as.character(packageVersion("ChainLadder"))
REL <- 1e-9
ZERO_ABS <- 1e-9

# Origins as offsets from the first origin year, so that one setting serves
# both triangles (raa starts in 1981, genins in 1).
SETTINGS <- list(
  list(name = "link=1:12", link = c(1, 12)),
  list(name = "origin=4", origin = 4),
  list(name = "valuation=3", valuation = 3),
  list(name = "link=1:12;link=3:24;valuation=6", link = rbind(c(1, 12), c(3, 24)),
       valuation = 6),
  list(name = "link=1:12;n_periods=5;drop_high=1", link = c(1, 12), n_periods = 5,
       drop_high = 1)
)

read_triangle <- function(name) {
  d <- read.csv(file.path("validation/data", paste0(name, ".csv")), comment.char = "#")
  origins <- sort(unique(d$origin))
  devs <- sort(unique(d$development))
  tri <- matrix(NA_real_, length(origins), length(devs),
                dimnames = list(origin = origins, dev = devs))
  tri[cbind(match(d$origin, origins), match(d$development, devs))] <- d$value
  as.triangle(tri)
}

# The 0/1 weight matrix of a setting; ages are the triangle's column names
# in months.
weights_for <- function(tri, s) {
  n <- nrow(tri)
  ages <- as.numeric(colnames(tri))
  out <- matrix(1, nrow(tri), ncol(tri))
  if (!is.null(s$link)) {
    links <- matrix(s$link, ncol = 2)
    for (r in seq_len(nrow(links))) out[links[r, 1] + 1, match(links[r, 2], ages)] <- 0
  }
  if (!is.null(s$origin)) out[s$origin + 1, ] <- 0
  if (!is.null(s$valuation)) {
    # Origin i (0-based) at development j (0-based) is valued in year
    # i + j from the first origin.
    for (i in seq_len(n)) for (j in seq_len(ncol(tri))) {
      if ((i - 1) + (j - 1) == s$valuation) out[i, j] <- 0
    }
  }
  # Unobserved cells keep the weight 1: R's Mack.S.E reads the weights of
  # the projected cells too, and a 0 there makes every standard error Inf.
  w <- matrix(1, nrow(tri), ncol(tri))
  for (j in seq_len(ncol(tri) - 1)) {
    observed <- which(!is.na(tri[, j]) & !is.na(tri[, j + 1]))
    w[observed, j] <- 0
    pairs <- which(!is.na(tri[, j]) & !is.na(tri[, j + 1]) & out[, j] == 1)
    if (!is.null(s$n_periods)) {
      pairs <- pairs[(pairs - 1) + (j - 1) >= (n - 1) - s$n_periods]
    }
    high <- if (is.null(s$drop_high)) 0 else s$drop_high
    low <- if (is.null(s$drop_low)) 0 else s$drop_low
    if (high + low > 0 && length(pairs) > high + low) {
      ratio <- tri[pairs, j + 1] / tri[pairs, j]
      ord <- order(ratio, tri[pairs, j])
      pairs <- pairs[ord][(low + 1):(length(pairs) - high)]
    }
    w[pairs, j] <- 1
  }
  w
}

rows <- character(0)
notes <- character(0)

emit <- function(dataset, method, quantity, arg, value, source) {
  abs_tol <- if (value == 0) ZERO_ABS else 0
  rows <<- c(rows, sprintf("%s,%s,%s,%s,%s,%s,%s,%s", dataset, method, quantity,
                           arg, sprintf("%.15g", value), format(abs_tol),
                           format(REL), source))
}

for (name in DATASETS) {
  tri <- read_triangle(name)
  n <- ncol(tri)
  origins <- rownames(tri)
  for (s in SETTINGS) {
    w <- weights_for(tri, s)
    warned <- FALSE
    m <- withCallingHandlers(
      MackChainLadder(tri, weights = w, est.sigma = "log-linear"),
      warning = function(cond) {
        warned <<- TRUE
        notes <<- c(notes, sprintf("# %s %s: R warning: %s", name, s$name,
                                   gsub("\\s+", " ", conditionMessage(cond))))
        invokeRestart("muffleWarning")
      })
    if (warned) next
    if (!all(is.finite(m$Mack.S.E[, n])) || !is.finite(m$Total.Mack.S.E)) {
      notes <- c(notes, sprintf("# %s %s: R's standard errors are not finite; left out", name, s$name))
      next
    }
    call <- sprintf("R ChainLadder %s: MackChainLadder(tri, weights = W, est.sigma = 'log-linear')",
                    VER)
    for (k in seq_len(n - 1)) {
      emit(name, s$name, "ldf", k - 1, m$f[k], paste0(call, "$f"))
      emit(name, s$name, "sigma", k - 1, m$sigma[k], paste0(call, "$sigma"))
    }
    for (i in seq_along(origins))
      emit(name, s$name, "se", origins[i], m$Mack.S.E[i, n], paste0(call, "$Mack.S.E[,n]"))
    emit(name, s$name, "total_standard_error", "", m$Total.Mack.S.E,
         paste0(call, "$Total.Mack.S.E"))
    emit(name, s$name, "total_reserve", "", sum(summary(m)$ByOrigin$IBNR),
         paste0(call, " summary IBNR"))
  }
}

header <- c(
  sprintf("# Generated by validation/scripts/reserving_link_exclusions_r.R with R %s, ChainLadder %s.",
          paste(R.version$major, R.version$minor, sep = "."), VER),
  "# Mack's model with link ratios left out by name, as MackChainLadder(weights = W). Origins",
  "# in the method are offsets from the first origin year. Mack risks are standard errors.",
  unique(notes),
  "dataset,method,quantity,arg,expected,abs_tol,rel_tol,source"
)
con <- file(OUT, "wb")
writeLines(c(header, rows), con)
close(con)
cat(sprintf("wrote %d cases to %s\n", length(rows), OUT))
