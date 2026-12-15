library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# attritional_losses() and paid_patterns_by_class(): attritional losses by
# class and each simulation's paid pattern (#1344), the twin of
# python/tests/test_aggregate_attritional_classes.py.

classes <- c("motor", "property", "liability")
premiums <- c(500, 200, 300)
ratios <- function() {
  list(lognormal_from_mean_cv(0.65, 0.08), lognormal_from_mean_cv(0.5, 0.3),
       gamma_from_mean_cv(0.7, 0.15))
}
correlation <- matrix(c(1, 0.5, 0.2,
                        0.5, 1, 0.3,
                        0.2, 0.3, 1), 3, byrow = TRUE)

# Three classes under a Gaussian copula are copula_simulate() on the loss
# ratios scaled by the premiums, bit for bit, with the class names as labels.
copula <- gaussian_copula(correlation)
losses <- attritional_losses(classes, premiums, ratios(), n_sims = 5000, seed = 1344,
                             copula = copula)
scaled <- Map(function(r, p) affine_distribution(r, scale = p), ratios(), premiums)
direct <- copula_simulate(copula, scaled, n_sims = 5000, seed = 1344,
                          keys = data.frame(class = classes))
stopifnot(identical(draw_matrix(losses), draw_matrix(direct)),
          identical(names(losses@keys), "class"),
          identical(as.character(losses@keys$class), classes))

# The provenance: the model, the premiums, the copula and the random number
# seed.
p <- provenance(losses)
param <- function(p, name) p$parameters$value[p$parameters$name == name]
stopifnot(p$model == "attritional_losses", identical(p$seed, "1344"),
          startsWith(param(p, "class:motor"), "premium 500, loss ratio {"),
          startsWith(param(p, "class:property"), "premium 200, loss ratio {"),
          startsWith(param(p, "class:liability"), "premium 300, loss ratio {"),
          grepl("\"family\":\"gamma\"", param(p, "class:liability"), fixed = TRUE),
          # The copula is recorded by its document, the family and the factor.
          param(p, "copula") == copula_to_json(copula))
# Other premiums are other inputs; another random number seed is not.
input_hash <- function(premiums, seed) {
  provenance(attritional_losses(classes, premiums, ratios(), 50, seed, copula = copula))$input_hash
}
stopifnot(input_hash(premiums, 1) == p$input_hash,
          input_hash(c(500, 200, 301), 1344) != p$input_hash)
# Another correlation is another input.
weaker <- correlation
weaker[2, 3] <- weaker[3, 2] <- 0.1
other <- attritional_losses(classes, premiums, ratios(), 50, 1344,
                            copula = gaussian_copula(weaker))
stopifnot(provenance(other)$input_hash != p$input_hash)

# Without a copula the classes are independent. Each class's mean is its
# premium times its expected loss ratio: 325, 100 and 210, within five
# standard errors (sd / sqrt(20,000)).
independent <- attritional_losses(classes, premiums, ratios(), n_sims = 20000, seed = 7)
stopifnot(param(provenance(independent), "copula") == "independent")
means <- colMeans(draw_matrix(independent))
want <- c(325, 100, 210)
stopifnot(all(abs(means - want) < 5 * want * c(0.08, 0.3, 0.15) / sqrt(20000)))
# One column per class is what an event set's aggregate part takes.
ev <- with_aggregate_part(events_from_years(rep(list(numeric(0)), 20000)), independent)
near(mean(total(ev)), mean(independent), rel = 1e-12)
# One distribution alone is one class.
one <- attritional_losses("motor", 500, lognormal_from_mean_cv(0.6, 0.1), 100, 3)
stopifnot(identical(dim(draw_matrix(one)), c(100L, 1L)))

one_ratio <- list(lognormal_from_mean_cv(0.6, 0.1))
expect_error_like(attritional_losses(character(0), numeric(0), list(), 10, 1), "at least one class")
expect_error_like(attritional_losses(c("a", "b"), 1, one_ratio, 10, 1), "one of each per class")
expect_error_like(attritional_losses(c("a", "a"), c(1, 2), rep(one_ratio, 2), 10, 1),
                  "two classes are named \"a\"")
expect_error_like(attritional_losses("a", 0, one_ratio, 10, 1), "premium")
expect_error_like(attritional_losses("", 1, one_ratio, 10, 1), "a class needs a name")
expect_error_like(attritional_losses("a", 1, one_ratio, 10, 1, copula = copula),
                  "dimension 3 for 1 classes")
expect_error_like(attritional_losses("a", 1, one_ratio, 10, 1, copula = "gaussian"),
                  "copula must be NULL or a copula")
expect_error_like(attritional_losses(1, 1, one_ratio, 10, 1), "names must be the class names")
expect_error_like(attritional_losses("a", "1", one_ratio, 10, 1), "premiums must be numeric")

# Two classes against a hand calculation. A simulation with loss in one
# class pays by that class. Losses of 100 and 100 pay
# (100 * 0.5 + 100 * 0.2) / 200 = 0.35 in the first month. No loss at all
# takes the fallback weights 3 and 1: (3 * 0.5 + 1 * 0.2) / 4 = 0.425.
two_classes <- function(rows) {
  predictive_distribution(rows, data.frame(class = c("motor", "liability")))
}
by_hand <- two_classes(rbind(c(100, 0), c(0, 50), c(100, 100), c(0, 0)))
patterns <- rbind(motor = c(0.5, 1), liability = c(0.2, 1))
paid <- paid_patterns_by_class(by_hand, patterns, fallback_weights = c(3, 1))
stopifnot(is.matrix(paid), identical(dim(paid), c(4L, 2L)),
          identical(paid[1:3, ], rbind(c(0.5, 1), c(0.2, 1), c(0.35, 1))))
near_abs(paid[4, ], c(0.425, 1), 1e-15)
# A named list is the same, and the patterns go by their names, not their
# order, the weights by the order of the patterns.
stopifnot(identical(paid_patterns_by_class(by_hand, list(motor = c(0.5, 1), liability = c(0.2, 1)),
                                           c(3, 1)), paid),
          identical(paid_patterns_by_class(by_hand, patterns[2:1, ], c(1, 3)), paid))
# Another name for the dimension.
by_lob <- predictive_distribution(rbind(c(100, 100)), data.frame(lob = c("motor", "liability")))
stopifnot(identical(paid_patterns_by_class(by_lob, patterns, c(1, 1), dim = "lob"),
                    rbind(c(0.35, 1))))

# A deal paid by the blend pays what its classes pay: motor with premium 60
# pays over 3 months, liability with premium 40 over 12, and the deal's
# flows are the two classes' added.
ramp <- function(months) pmin(seq_len(12) / months, 1)
deal <- function(premium, paid) {
  cashflow_terms(premium, 12, rep(1, 12), ramp(6), paid,
                 cashflow_requirement(c(outstanding = 1)))
}
rows <- rbind(c(45, 10), c(0, 70), c(30, 30), c(0, 0))
blend <- paid_patterns_by_class(two_classes(rows), rbind(motor = ramp(3), liability = ramp(12)),
                                fallback_weights = c(60, 40))
together <- cashflow_run(deal(100, ramp(3)), rowSums(rows) / 100, paid_patterns = blend)
motor <- cashflow_run(deal(60, ramp(3)), rows[, 1] / 60)
liability <- cashflow_run(deal(40, ramp(12)), rows[, 2] / 40)
near_abs(together$flows, motor$flows + liability$flows, 1e-12)

pd <- two_classes(rbind(c(100, 50)))
expect_error_like(paid_patterns_by_class(pd, patterns[1, , drop = FALSE], 1),
                  "\"liability\" of the losses has no pattern")
expect_error_like(paid_patterns_by_class(pd, rbind(patterns, marine = c(0.1, 1)), c(1, 1, 1)),
                  "\"marine\", which is no class")
expect_error_like(paid_patterns_by_class(pd, list(motor = c(0.5, 1), liability = c(0.2, 0.6, 1)),
                                         c(1, 1)), "numeric vectors of one length")
expect_error_like(paid_patterns_by_class(pd, rbind(motor = c(0.5, 1), liability = c(1, 0.9)),
                                         c(1, 1)), "falls in month 1")
expect_error_like(paid_patterns_by_class(pd, patterns, c(0, 0)), "all zero")
expect_error_like(paid_patterns_by_class(pd, patterns, 1),
                  "1 fallback weights for 2 class patterns")
expect_error_like(paid_patterns_by_class(pd, patterns, c(1, NA)), "fallback_weights")
expect_error_like(paid_patterns_by_class(pd, patterns, c(1, 1), dim = "lob"),
                  "no dimension \"lob\"")
expect_error_like(paid_patterns_by_class(pd, unname(patterns), c(1, 1)),
                  "patterns needs the name of each class")
expect_error_like(paid_patterns_by_class(pd, "motor", c(1, 1)), "patterns must be a numeric matrix")
expect_error_like(paid_patterns_by_class(patterns, patterns, c(1, 1)),
                  "losses must be a predictive_distribution")
expect_error_like(paid_patterns_by_class(two_classes(rbind(c(100, -1))), patterns, c(1, 1)),
                  "class \"liability\" has a loss of -1")
