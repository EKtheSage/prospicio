library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# compare_models computes each summary and each metric's best model once for
# the table (#1195), with the rows the per-row search gave before.
by_rows <- function(s) {
  se <- function(v) stats::sd(v) / sqrt(length(v))
  rows <- expand.grid(metric = dimnames(s)[[2]], model = dimnames(s)[[1]], stringsAsFactors = FALSE)
  rows <- rows[, c("model", "metric")]
  rows$mean <- mapply(function(m, sc) mean(s[m, sc, ]), rows$model, rows$metric)
  rows$std_error <- mapply(function(m, sc) se(s[m, sc, ]), rows$model, rows$metric)
  rows$difference_std_error <- mapply(function(m, sc) {
    means <- apply(s[, sc, , drop = FALSE], 1, mean)
    best <- dimnames(s)[[1]][which.min(means)]
    se(s[m, sc, ] - s[best, sc, ])
  }, rows$model, rows$metric)
  rownames(rows) <- NULL
  attr(rows, "split_scores") <- s
  rows
}

# Each model's fit is its name; each score is looked up by model, metric and
# split, so the table's inputs are fixed.
table_of <- function(v) {
  splits <- lapply(seq_len(dim(v)[3]), function(i) list(train = i, test = i))
  models <- lapply(stats::setNames(dimnames(v)[[1]], dimnames(v)[[1]]), function(m) function(train) m)
  scores <- lapply(stats::setNames(dimnames(v)[[2]], dimnames(v)[[2]]),
                   function(sc) function(m, test) v[m, sc, test$i])
  compare_models(models, data.frame(i = seq_len(dim(v)[3])), splits, scores)
}

v <- array(NA_real_, c(10, 2, 3), dimnames = list(paste0("m", 1:10), c("mse", "mae"), NULL))
for (i in 1:10) for (s in 1:3) {
  v[i, "mse", s] <- 1 + 0.1 * ((i * 7) %% 10) + 0.01 * s * i
  v[i, "mae", s] <- 2 - 0.05 * i + 0.3 * sin(i + s)
}
cmp <- table_of(v)
stopifnot(identical(cmp, by_rows(v)))
stopifnot(identical(cmp$model, rep(paste0("m", 1:10), each = 2)), identical(cmp$metric, rep(c("mse", "mae"), 10)))

# A tie goes to the first model.
tie <- array(c(2, 1, 3, 2, 3, 1), c(3, 1, 2), dimnames = list(c("a", "b", "c"), "mse", NULL))
cmp <- table_of(tie)
stopifnot(identical(cmp, by_rows(tie)), cmp$difference_std_error[1] == 0, cmp$difference_std_error[2] > 0)

# One split: the standard errors are NA.
one <- array(c(2, 1), c(2, 1, 1), dimnames = list(c("a", "b"), "mse", NULL))
cmp <- table_of(one)
stopifnot(identical(cmp, by_rows(one)), identical(unname(cmp$mean), c(2, 1)),
          all(is.na(cmp$std_error)), all(is.na(cmp$difference_std_error)))
