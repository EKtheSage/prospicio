# Optional independent simulation of the two Mack controls in Table 4
# of Liu and Verrall (2010). Run with Rscript from the repository root.
# Uses only R ChainLadder (checked with 0.2.21) and base R. It reads no
# prospicio estimates or reference files and writes no files.
suppressPackageStartupMessages(library(ChainLadder))
data("MCLpaid", package = "ChainLadder")
data("MCLincurred", package = "ChainLadder")

control <- function(tri, batches = 60L, n = 10000L) {
  stopifnot(ncol(tri) == 7L, nrow(tri) == 7L)
  fit <- MackChainLadder(tri, est.sigma = "Mack")
  observed <- diag(as.matrix(tri)[, 7:1])
  # The final link has a single observation. There is no residual to
  # donate at that link, even when testing an extra draw into it.
  pool <- unlist(lapply(1:5, function(k) {
    m <- 7 - k
    x <- tri[seq_len(m), k]
    ratios <- tri[seq_len(m), k + 1] / x
    (ratios - fit$f[k]) * sqrt(x * m / (m - 1)) / fit$sigma[k]
  }))
  stopifnot(length(pool) == 20, all(is.finite(pool)))
  pool_sd <- sqrt(mean((pool - mean(pool))^2))

  batch <- function() {
    amounts <- matrix(rep(observed, each = n), n, 7)
    for (k in 1:5) {
      x <- tri[seq_len(7 - k), k]
      r <- matrix(sample(pool, length(x) * n, replace = TRUE), n, length(x))
      ratios <- fit$f[k] + sweep(r, 2, fit$sigma[k] / sqrt(x), "*")
      coef <- drop(ratios %*% (x / sum(x)))
      scales <- sqrt(drop((ratios - coef)^2 %*% (x / (length(x) - 1))))
      for (i in (8 - k):7) {
        amounts[, i] <- amounts[, i] * coef + rnorm(n) * sqrt(abs(amounts[, i])) * scales
      }
    }
    # Across the three comparisons keep the same early history and
    # process draws. Within each path all six origins use the same ldf.
    donor <- sample(pool, n, replace = TRUE)
    eps <- matrix(rnorm(6 * n), n, 6)
    cum <- amounts[, 2:7]
    draws <- list(fixed = numeric(n), donor = donor, standard = (donor - mean(pool)) / pool_sd)
    vapply(draws, function(z) {
      ldf <- fit$f[6] + fit$sigma[6] * z / sqrt(tri[1, 6])
      ultimate <- cum * ldf + fit$sigma[6] * eps * sqrt(abs(cum))
      reserve <- sweep(ultimate, 2, observed[-1], "-")
      apply(cbind(reserve, rowSums(reserve)), 2, var)
    }, numeric(7))
  }
  # Average the unbiased variances before taking a square root. Use
  # the delta method for the Monte Carlo SE across independent batches.
  sample_vars <- replicate(batches, batch())
  sds <- sqrt(apply(sample_vars, c(1, 2), mean))
  se <- apply(sample_vars, c(1, 2), sd) / sqrt(batches) / (2 * sds)
  colnames(se) <- paste0(colnames(sds), "_se")
  result <- cbind(sds, se)
  rownames(result) <- c(paste("origin", 2:7), "total")
  result
}

set.seed(12751212)
cat("R ChainLadder", as.character(packageVersion("ChainLadder")), "\n")
cat("Paid SDs and Monte Carlo SEs\n")
print(round(control(MCLpaid), 5))
cat("Incurred SDs and Monte Carlo SEs\n")
print(round(control(MCLincurred), 5))
