## Regenerate validation/reference/kappa_reference.csv: reference values for
## Hosking's four-parameter kappa distribution (Hosking 1994, IBM Journal of
## Research and Development 38(3)), for prospicio_prob::Kappa (issue #1338).
##
## Needs base R and the package 'lmom'; 'lmomco' is optional. Neither is the
## source of a value in the file: the values come from the forms written
## below, in logarithms, and the packages are printed beside them as a
## check (they agree to about 1e-14 on the nine sets, and lose digits where
## a shape is small). Run from the repository root, with the library that
## holds the packages as an optional argument:
##
##     Rscript --vanilla validation/scripts/kappa_reference.R [path-to-R-library]
##
## The file holds, for nine parameter sets (every sign of k and of h),
## quantiles at six probabilities, the distribution function at three
## points, the ends of the support and the mean, the standard deviation,
## the skewness and the excess kurtosis (integrated from the quantile
## function with integrate(), and printed beside Hosking's gamma function
## forms); and, for shapes of 1e-10 in size, quantiles and values of the
## distribution function. The printed table also compares the L-moments,
## which the file does not hold.
##
## Every package call is namespace-qualified (lmom:: / lmomco::) because both
## packages export cdfkap and quakap with different argument conventions.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1) .libPaths(c(args[1], .libPaths()))
OUT <- "validation/reference/kappa_reference.csv"
stopifnot(requireNamespace("lmom", quietly = TRUE))
have_lmomco <- requireNamespace("lmomco", quietly = TRUE)
cat("R", as.character(getRversion()), " lmom", as.character(packageVersion("lmom")),
    " lmomco", if (have_lmomco) as.character(packageVersion("lmomco")) else "NOT AVAILABLE", "\n")

f15 <- function(x) formatC(x, digits = 15, format = "g", flag = "-#")   # 15 significant digits, trailing zeros kept
## One line of the file: a value to 17 significant digits with its tolerances.
num <- function(x) if (is.infinite(x)) (if (x > 0) "inf" else "-inf") else sprintf("%.17g", x)
SOURCE <- paste0("R ", as.character(getRversion()), ": the forms of kappa_reference.R")
rows <- character(0)
add_row <- function(set, para, quantity, arg, value, abs_tol, rel_tol) {
  rows <<- c(rows, paste(set, num(para[1]), num(para[2]), num(para[3]), num(para[4]), quantity,
                         if (is.na(arg)) "" else num(arg), num(value),
                         format(abs_tol), format(rel_tol), SOURCE, sep = ","))
}
e2  <- function(x) formatC(x, digits = 2, format = "e")
EULER <- -digamma(1)

## ---------------------------------------------------------------- stable forms
## para = c(xi, alpha, k, h).  All take the limits k = 0 and h = 0 exactly.
## y(F) = (1 - F^h)/h  (-> -log F as h -> 0), evaluated from log F.
kap_y <- function(logF, h) if (h == 0) -logF else -expm1(h * logF) / h
## x = xi + alpha * (1 - y^k)/k  (-> -log y as k -> 0)
kap_q_logF <- function(logF, para) {
  y <- kap_y(logF, para[4])
  z <- if (para[3] == 0) -log(y) else -expm1(para[3] * log(y)) / para[3]
  para[1] + para[2] * z
}
kap_q       <- function(p, para) kap_q_logF(log(p), para)          # p = F
kap_q_upper <- function(u, para) kap_q_logF(log1p(-u), para)       # u = 1 - F
kap_cdf <- function(x, para) {
  xi <- para[1]; a <- para[2]; k <- para[3]; h <- para[4]
  z <- (x - xi) / a
  out <- numeric(length(z))
  for (i in seq_along(z)) {
    t <- 1 - k * z[i]
    if (k != 0 && t <= 0) { out[i] <- if (k > 0) 1 else 0; next }
    w <- if (k == 0) exp(-z[i]) else exp(log1p(-k * z[i]) / k)     # (1-kz)^(1/k)
    if (h > 0 && 1 - h * w <= 0) { out[i] <- 0; next }
    out[i] <- if (h == 0) exp(-w) else exp(log1p(-h * w) / h)      # (1-hw)^(1/h)
  }
  out
}
## support bounds, Hosking (1994) p. 253
kap_bounds <- function(para) {
  xi <- para[1]; a <- para[2]; k <- para[3]; h <- para[4]
  lo <- if (h > 0) { if (k == 0) xi + a * log(h) else xi + a * (-expm1(-k * log(h))) / k }
        else if (k < 0) xi + a / k else -Inf
  hi <- if (k > 0) xi + a / k else Inf
  c(lower = lo, upper = hi)
}

## ---------------------------------------------- L-moments, Hosking (1994) eq. (12)
## d_r = r * beta_{r-1};  (12a) for k != 0, (12b) for k = 0.
kap_rbeta <- function(r, para) {
  xi <- para[1]; a <- para[2]; k <- para[3]; h <- para[4]
  if (k == 0) {
    if (h > 0)       xi + a * (EULER + log(h) + digamma(1 + r / h))
    else if (h == 0) xi + a * (EULER + log(r))
    else             xi + a * (EULER + log(-h) + digamma(-r / h))
  } else {
    g <- if (h > 0)       exp(log(r) + lgamma(1 + k) + lgamma(r / h) - (1 + k) * log(h) - lgamma(1 + k + r / h))
         else if (h == 0) exp(lgamma(1 + k) - k * log(r))
         else             exp(log(r) + lgamma(1 + k) + lgamma(-k - r / h) - (1 + k) * log(-h) - lgamma(1 - r / h))
    xi + a * (1 - g) / k
  }
}
kap_lmom_closed <- function(para) {
  b <- sapply(1:4, function(r) kap_rbeta(r, para) / r)      # beta_0..beta_3
  l1 <- b[1]; l2 <- 2 * b[2] - b[1]
  l3 <- 6 * b[3] - 6 * b[2] + b[1]
  l4 <- 20 * b[4] - 30 * b[3] + 12 * b[2] - b[1]
  c(lambda_1 = l1, lambda_2 = l2, tau_3 = l3 / l2, tau_4 = l4 / l2)
}

## ------------------------------------------- ordinary moments in closed form
## k != 0, h != 0: Hosking (1994) eq. (9) and the display after it,
##   m_r = E[1 - k(X-xi)/alpha]^r.
## h = 0 (m_r = Gamma(1+rk)) and k = 0 (cumulants by polygamma) are DERIVED limits.
kap_moments_closed <- function(para) {
  xi <- para[1]; a <- para[2]; k <- para[3]; h <- para[4]
  if (k == 0) {
    if (h > 0) {
      k1 <- EULER + log(h) + digamma(1 + 1 / h)
      kn <- function(n) (-1)^n * (psigamma(1, n - 1) - psigamma(1 + 1 / h, n - 1))
    } else if (h == 0) {
      k1 <- EULER
      kn <- function(n) (-1)^n * psigamma(1, n - 1)
    } else {
      k1 <- EULER + log(-h) + digamma(-1 / h)
      kn <- function(n) (-1)^n * psigamma(1, n - 1) + psigamma(-1 / h, n - 1)
    }
    k2 <- kn(2)
    return(c(mean = xi + a * k1, sd = a * sqrt(k2), skew = kn(3) / k2^1.5, exkurt = kn(4) / k2^2))
  }
  m <- sapply(1:4, function(r) {
    if (h > 0)       exp(-(1 + r * k) * log(h) + lgamma(1 + r * k) + lgamma(1 / h) - lgamma(1 + r * k + 1 / h))
    else if (h == 0) exp(lgamma(1 + r * k))
    else             exp(-(1 + r * k) * log(-h) + lgamma(1 + r * k) + lgamma(-r * k - 1 / h) - lgamma(1 - 1 / h))
  })
  v  <- m[2] - m[1]^2
  c3 <- m[3] - 3 * m[1] * m[2] + 2 * m[1]^3
  c4 <- m[4] - 4 * m[1] * m[3] + 6 * m[1]^2 * m[2] - 3 * m[1]^4
  c(mean = xi + a * (1 - m[1]) / k, sd = a * sqrt(v) / abs(k),
    skew = -sign(k) * c3 / v^1.5, exkurt = c4 / v^2 - 3)
}
## the r-th moment exists iff (Hosking 1994 p. 253-254): k >= 0, h >= 0: all r;
## h < 0, k >= 0: r < -1/(h k);  k < 0: r < -1/k.
kap_moment_exists <- function(r, para) {
  k <- para[3]; h <- para[4]
  if (k < 0) r < -1 / k else if (h < 0 && k > 0) r < -1 / (h * k) else TRUE
}

## ------------------------------- moments and L-moments by integrating the quantile
## function with integrate().  int_0^1 g dF is split at F = 1/2, with F = exp(-s)
## below and u = 1 - F = exp(-t) above, so both pieces are smooth, exponentially
## decaying integrands on (log 2, Inf); the upper piece evaluates x from the tail
## probability u.  gl(x, F) is the integrand below 1/2, gu(x, u) the one above.
RELTOL <- 1e-13
int_q <- function(gl, gu, para) {
  wt <- function(v, w) ifelse(w == 0, 0, v * w)   # the weight underflows long before the integrand matters
  lo <- integrate(function(s) wt(gl(kap_q_logF(-s, para), exp(-s)), exp(-s)), log(2), Inf,
                  rel.tol = RELTOL, abs.tol = 0, subdivisions = 5000L, stop.on.error = FALSE)
  up <- integrate(function(t) wt(gu(kap_q_upper(exp(-t), para), exp(-t)), exp(-t)), log(2), Inf,
                  rel.tol = RELTOL, abs.tol = 0, subdivisions = 5000L, stop.on.error = FALSE)
  list(value = lo$value + up$value, abs.error = lo$abs.error + up$abs.error,
       msg = unique(c(lo$message, up$message)))
}
kap_moments_quad <- function(para) {
  ig <- function(n, mu) int_q(function(x, F) (x - mu)^n, function(x, u) (x - mu)^n, para)
  i1 <- ig(1, 0); mu <- i1$value
  i2 <- ig(2, mu); i3 <- ig(3, mu); i4 <- ig(4, mu)
  list(val = c(mean = mu, sd = sqrt(i2$value), skew = i3$value / i2$value^1.5,
               exkurt = i4$value / i2$value^2 - 3),
       est = c(i1$abs.error, i2$abs.error / i2$value, i3$abs.error / i2$value^1.5,
               i4$abs.error / i2$value^2),
       msg = unique(c(i1$msg, i2$msg, i3$msg, i4$msg)))
}
## lambda_r = int_0^1 x(F) P*_{r-1}(F) dF, P* the shifted Legendre polynomials;
## P*_n(1-u) = (-1)^n P*_n(u), and x is centred at lambda_1 for r >= 2.
kap_lmom_quad <- function(para) {
  P <- list(function(v) 1 + 0 * v, function(v) 2 * v - 1, function(v) 6 * v^2 - 6 * v + 1,
            function(v) 20 * v^3 - 30 * v^2 + 12 * v - 1)
  i1 <- int_q(function(x, F) x, function(x, u) x, para); l1 <- i1$value
  ir <- lapply(2:4, function(r) int_q(function(x, F) (x - l1) * P[[r]](F),
                                      function(x, u) (x - l1) * (-1)^(r - 1) * P[[r]](u), para))
  l <- c(l1, sapply(ir, `[[`, "value"))
  list(val = c(lambda_1 = l[1], lambda_2 = l[2], tau_3 = l[3] / l[2], tau_4 = l[4] / l[2]),
       msg = unique(c(i1$msg, unlist(lapply(ir, `[[`, "msg")))))
}

## ---------------------------------------------------------------- parameter sets
## A-F are the six requested sets; G-I complete the nine sign cases of (k, h).
sets <- list(
  A = list(para = c(  0, 1.0, -0.2, -1.0), x = c(-1.0, 0.5,  4.0), note = "core; h<0,k<0 (generalised logistic)"),
  B = list(para = c( 10, 2.0,  0.3, -0.5), x = c( 5.0, 11.0, 15.0), note = "core; h<0,k>0"),
  C = list(para = c(  0, 1.0, -0.2,  0.0), x = c(-1.0, 0.5,  5.0), note = "core; h=0,k<0 (GEV)"),
  D = list(para = c( -2, 3.0, -0.2,  0.5), x = c(-3.0, 0.0, 10.0), note = "core; h>0,k<0"),
  E = list(para = c(  1, 0.5,  0.0,  0.5), x = c( 0.8, 1.5,  3.0), note = "core; h>0,k=0"),
  F = list(para = c(  0, 1.0,  0.3,  1.0), x = c( 0.2, 1.0,  3.0), note = "core; h>0,k>0 (generalised Pareto)"),
  G = list(para = c(  5, 2.0,  0.0, -0.5), x = c( 2.0, 6.0, 12.0), note = "extra; h<0,k=0"),
  H = list(para = c(  0, 1.0,  0.0,  0.0), x = c(-1.0, 0.5,  4.0), note = "extra; h=0,k=0 (Gumbel)"),
  I = list(para = c(  3, 1.5,  0.3,  0.0), x = c( 1.0, 4.0,  7.0), note = "extra; h=0,k>0 (GEV)")
)
probs <- c(0.01, 0.1, 0.5, 0.9, 0.99, 0.999)
reld <- function(a, b) ifelse(a == b, 0, abs(a - b) / pmax(abs(b), .Machine$double.xmin))

worst <- c(q_lmom = 0, q_lmomco = 0, cdf_lmom = 0, cdf_lmomco = 0,
           lmr_lmom = 0, lmr_lmomco = 0, lmr_eq12 = 0, mom_closed = 0,
           q_pair = 0, cdf_pair = 0, lmr_pair = 0)   # *_pair: lmom against lmomco directly
for (nm in names(sets)) {
  s <- sets[[nm]]; para <- s$para
  cat("\n==== Set ", nm, ": xi=", para[1], " alpha=", para[2], " k=", para[3], " h=", para[4],
      "   [", s$note, "]\n", sep = "")
  lco <- if (have_lmomco) lmomco::vec2par(para, type = "kap") else NULL
  b <- kap_bounds(para)
  cat("support  lower = ", f15(b[1]), "  upper = ", f15(b[2]), "\n", sep = "")
  add_row(nm, para, "lower", NA, b[1], 0, 1e-12)
  add_row(nm, para, "upper", NA, b[2], 0, 1e-12)

  cat("quantile         reference (stable form)  reldiff lmom  reldiff lmomco\n")
  for (p in probs) {
    ref <- kap_q(p, para)
    ## A quantile of zero (the median of set A) is held to the scale.
    add_row(nm, para, "quantile", p, ref, 1e-12 * para[2], 1e-12)
    d1 <- reld(lmom::quakap(p, para), ref)
    d2 <- if (have_lmomco) reld(lmomco::quakap(p, lco), ref) else NA_real_
    worst["q_lmom"] <- max(worst["q_lmom"], d1); worst["q_lmomco"] <- max(worst["q_lmomco"], d2, na.rm = TRUE)
    if (have_lmomco) worst["q_pair"] <- max(worst["q_pair"], reld(lmom::quakap(p, para), lmomco::quakap(p, lco)))
    cat(sprintf("  q(%-5s)       %-22s   %s      %s\n", format(p), f15(ref), e2(d1), e2(d2)))
  }
  cat("cdf              reference (stable form)  reldiff lmom  reldiff lmomco\n")
  for (x in s$x) {
    ref <- kap_cdf(x, para)
    add_row(nm, para, "cdf", x, ref, 0, 1e-12)
    d1 <- reld(lmom::cdfkap(x, para), ref)
    d2 <- if (have_lmomco) reld(lmomco::cdfkap(x, lco), ref) else NA_real_
    worst["cdf_lmom"] <- max(worst["cdf_lmom"], d1); worst["cdf_lmomco"] <- max(worst["cdf_lmomco"], d2, na.rm = TRUE)
    if (have_lmomco) worst["cdf_pair"] <- max(worst["cdf_pair"], reld(lmom::cdfkap(x, para), lmomco::cdfkap(x, lco)))
    cat(sprintf("  F(%-5s)       %-22s   %s      %s\n", format(x), f15(ref), e2(d1), e2(d2)))
  }

  lm <- lmom::lmrkap(para, nmom = 4)
  cl <- kap_lmom_closed(para)
  lq <- kap_lmom_quad(para)
  if (have_lmomco) { z <- lmomco::lmomkap(lco, nmom = 4); lc <- c(z$lambdas[1:2], z$ratios[3:4]) } else lc <- rep(NA_real_, 4)
  cat("L-moment         reference (integrate)    lmom::lmrkap             |lmrkap-ref| |lmomco-ref| |eq12-ref|\n")
  for (i in 1:4) {
    cat(sprintf("  %-9s      %-22s   %-22s   %s     %s     %s\n", names(cl)[i], f15(lq$val[i]), f15(lm[i]),
                e2(abs(lm[i] - lq$val[i])), e2(abs(lc[i] - lq$val[i])), e2(abs(cl[i] - lq$val[i]))))
  }
  worst["lmr_lmom"]   <- max(worst["lmr_lmom"],   abs(lm - lq$val))
  worst["lmr_lmomco"] <- max(worst["lmr_lmomco"], abs(lc - lq$val), na.rm = TRUE)
  worst["lmr_eq12"]   <- max(worst["lmr_eq12"],   abs(cl - lq$val))
  worst["lmr_pair"]   <- max(worst["lmr_pair"],   abs(lm - lc), na.rm = TRUE)

  stopifnot(all(sapply(1:4, kap_moment_exists, para = para)))
  mq <- kap_moments_quad(para); mc <- kap_moments_closed(para)
  for (i in 1:4) {
    add_row(nm, para, c("mean", "sd", "skewness", "excess_kurtosis")[i], NA, mq$val[i], 1e-12, 1e-11)
  }
  cat("moment           reference (integrate)    closed form (gamma)      |closed-ref| integrate error estimate\n")
  for (i in 1:4) {
    cat(sprintf("  %-9s      %-22s   %-22s   %s     %s\n", names(mc)[i], f15(mq$val[i]), f15(mc[i]),
                e2(abs(mq$val[i] - mc[i])), e2(mq$est[i])))
  }
  msgs <- unique(c(mq$msg, lq$msg))
  if (!all(msgs == "OK")) cat("  integrate messages:", paste(msgs, collapse = " | "), "\n")
  worst["mom_closed"] <- max(worst["mom_closed"], abs(mq$val - mc))
}
cat("\n==== worst differences over all sets (quantile and cdf relative, others absolute)\n")
if (!have_lmomco) worst[c("q_lmomco", "cdf_lmomco", "lmr_lmomco", "q_pair", "cdf_pair", "lmr_pair")] <- NA
for (n in names(worst)) cat(sprintf("  %-11s %s\n", n, e2(worst[n])))

## ------------------------------------------- shapes of 1e-10 in size
## The quantile and the distribution function where h or k is 1e-10 in size,
## from the forms above, which keep their digits there: (1 - F^h)/h taken
## directly loses six. Each is within 1e-9 of its limit at a shape of zero.
small <- list(
  S1 = c(0, 1, -0.2,  1e-10), S2 = c(0, 1, -0.2, -1e-10),
  S3 = c(0, 1,  0.3,  1e-10), S4 = c(0, 1,  0.3, -1e-10),
  S5 = c(0, 1,  1e-10, -1.0), S6 = c(0, 1, -1e-10, -1.0),
  S7 = c(0, 1,  1e-10,  0.5), S8 = c(0, 1, -1e-10,  0.5),
  S9 = c(3, 1.5, 1e-10, 1e-10), S10 = c(3, 1.5, -1e-10, -1e-10)
)
for (nm in names(small)) {
  para <- small[[nm]]
  for (p in probs) {
    q <- kap_q(p, para)
    add_row(nm, para, "quantile", p, q, 1e-12 * para[2], 1e-12)
    add_row(nm, para, "cdf", q, kap_cdf(q, para), 0, 1e-12)
  }
}

header <- c(
  paste0("# Generated by validation/scripts/kappa_reference.R with R ", as.character(getRversion()),
         " (lmom ", as.character(packageVersion("lmom")), " and lmomco ",
         if (have_lmomco) as.character(packageVersion("lmomco")) else "absent",
         " printed beside the values as a check)."),
  "# Hosking's four-parameter kappa distribution: nine parameter sets, and shapes of 1e-10 in size.",
  "set,xi,alpha,k,h,quantity,arg,expected,abs_tol,rel_tol,source")
con <- file(OUT, open = "wb")
writeLines(c(header, rows), con, sep = "\n")
close(con)
cat("\nwrote", length(rows), "rows to", OUT, "\n")
