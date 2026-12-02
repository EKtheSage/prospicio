library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The package's S7 hooks and error calls under S7 1.0 (#1261).

stopifnot(packageVersion("S7") >= "1.0.0")

call_of <- function(expr) {
  e <- tryCatch({ expr; NULL }, error = function(e) e)
  stopifnot(inherits(e, "error"))
  conditionCall(e)
}

# A method of an S7 generic names the generic the user called
# (S7::S7_generic_call()), at the top level and from inside a function.
d <- lognormal(0, 1)
stopifnot(identical(call_of(VaR(d, 2)), quote(VaR(d, 2))))
in_function <- function(x) VaR(x, 2)
stopifnot(identical(call_of(in_function(d)), quote(VaR(x, 2))))
stopifnot(identical(call_of(prospicio::VaR(d, 2)), quote(prospicio::VaR(d, 2))))
stopifnot(identical(call_of(draws(d, 3, seed = -1)), quote(draws(d, 3, seed = -1))))
stopifnot(identical(call_of(ceded(xol_layer("L", 10, 5), -1)), quote(ceded(xol_layer("L", 10, 5), -1))))

# A method of an S3 generic of stats names the generic, not the method and
# not its caller: `predict`, `residuals` and `vcov` on S7 classes.
set.seed(1)
df <- data.frame(x = runif(30), y = rpois(30, 2))
m <- glm_fit(y ~ x, df)
stopifnot(identical(call_of(predict(m, df, offset = c(1, 2))), quote(predict(m, df, offset = c(1, 2)))))
predict_in_function <- function(model) predict(model, df, offset = c(1, 2))
stopifnot(identical(call_of(predict_in_function(m)), quote(predict(model, df, offset = c(1, 2)))))
stopifnot(identical(call_of(residuals(m, type = "quantile", seed = -1)),
                    quote(residuals(m, type = "quantile", seed = -1))))
q <- quantreg_fit(y ~ x, df)
stopifnot(identical(call_of(vcov(q, se = "boot", n_boot = -1)), quote(vcov(q, se = "boot", n_boot = -1))))

# A plain exported function names its own call, wherever it is called from;
# zeroinfl_fit() and hurdle_fit() name themselves through their shared helper.
stopifnot(identical(call_of(vuong_test(c(1, 2, 3), c(1, 2), k1 = 1, k2 = 1)),
                    quote(vuong_test(c(1, 2, 3), c(1, 2), k1 = 1, k2 = 1))))
fit_in_function <- function(t) quantreg_fit(y ~ x, df, tau = t)
stopifnot(identical(call_of(fit_in_function(2)), quote(quantreg_fit(y ~ x, df, tau = t))))
stopifnot(identical(call_of(count_log_likelihoods(c(1, 2), 1)), quote(count_log_likelihoods(c(1, 2), 1))))
stopifnot(identical(call_of(zeroinfl_fit(y ~ x, df, dist = "bogus")), quote(zeroinfl_fit(y ~ x, df, dist = "bogus"))))
stopifnot(identical(call_of(hurdle_fit(y ~ x, df, link = "bogus")), quote(hurdle_fit(y ~ x, df, link = "bogus"))))

# S7_on_build() leaves no copies of external generics in the namespace, and
# the methods on them still dispatch.
ns <- asNamespace("prospicio")
for (g in c("print", "summary", "mean", "quantile", "predict", "coef", "vcov", "residuals")) {
  stopifnot(!exists(g, envir = ns, inherits = FALSE))
}
stopifnot(identical(quantile(d, 0.5), 1), length(predict(m, df)) == 30, length(coef(m)) == 2)

# The package unloads and loads again without a warning, and its methods
# and error calls work after the reload.
local({
  old <- options(warn = 2)
  on.exit(options(old))
  detach("package:prospicio")
  unloadNamespace("prospicio")
  stopifnot(!"prospicio" %in% loadedNamespaces())
  library(prospicio)
})
d <- lognormal(0, 1)
stopifnot(identical(quantile(d, 0.5), 1), identical(call_of(VaR(d, 2)), quote(VaR(d, 2))))
m <- glm_fit(y ~ x, df)
stopifnot(identical(call_of(predict(m, df, offset = c(1, 2))), quote(predict(m, df, offset = c(1, 2)))))
stopifnot(identical(capture.output(print(d)), "<lognormal> meanlog = 0, sdlog = 1"))

# A method retrieved with S7::method() runs outside dispatch: its error call
# is a promise that rust_result() forces only on an error, so a successful
# call gives the same result as the dispatched one.
tw <- reinsurance_tower(list(xol_layer("L", 10, 5)))
direct <- S7::method(apply_tower, reinsurance_tower)(tw, c(5, 15, 30))
dispatched <- apply_tower(tw, c(5, 15, 30))
stopifnot(S7::S7_inherits(direct, predictive_distribution),
          identical(draw_matrix(direct), draw_matrix(dispatched)))
stopifnot(identical(call_of(apply_tower(tw, -1)), quote(apply_tower(tw, -1))))

# An S3 method's error call is the method's own call under the bare generic
# name: the caller's argument expressions, names and order, without a
# `stats::` prefix.
o <- c(1, 2)
cl <- call_of(stats::predict(offset = o, newdata = df, object = m))
stopifnot(identical(cl, quote(predict(offset = o, newdata = df, object = m))),
          identical(names(as.list(cl)), c("", "offset", "newdata", "object")))
cl <- call_of(stats::predict(newdata = df, m, offset = o))
stopifnot(identical(cl, quote(predict(newdata = df, m, offset = o))))
forward <- function(...) stats::predict(m, ...)
stopifnot(identical(call_of(forward(df, offset = o)), quote(predict(m, ...))))
