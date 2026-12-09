library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# count_to_json() and count_from_json(): a claim count as a saved document
# (#1325), the twin of python/tests/test_probability_count_document.py.

# Every count reloads exactly, in the class it was built in.
counts <- list(
  poisson_count(2.5),
  negative_binomial_count(2, 3),
  binomial_count(10, 0.3),
  # Parameters that need every digit: the three classes with constructors
  # of their own are rebuilt from the loaded count's parameters.
  poisson_count(pi),
  negative_binomial_count(0.1 + 0.2, 1 / 3),
  binomial_count(7, 1 / 3),
  logarithmic_count(0.4),
  zero_truncated_count(poisson_count(2)),
  zero_modified_count(negative_binomial_count(2, 3), 0.25),
  mixed_poisson_count(10, 0.5, mixing = "inverse_gaussian", shift = 0.25),
  mixed_poisson_count(10, 0.4, mixing = "sichel_gamma", f = 0.2),
  mixed_poisson_count(10, 0.3, mixing = "beta", max = 40),
  compound_poisson_count(2, poisson_count(3)),
  zero_modified_count(compound_poisson_count(1.5, negative_binomial_count(2, 3)), 0.1),
  empirical_count(c(0.3, 0.3, 0.3, 0.1)),
  fixed_count(3)
)
for (n in counts) {
  text <- count_to_json(n)
  back <- count_from_json(text)
  stopifnot(is.character(text), length(text) == 1L,
            identical(count_to_json(back), text),
            identical(class(back), class(n)),
            identical(pmf(back, c(0, 1, 2, 10)), pmf(n, c(0, 1, 2, 10))),
            identical(mean(back), mean(n)))
}

# The document names its format, its version and its family, its keys in
# alphabetical order, and a zero-modified count holds its base's document.
stopifnot(identical(
  count_to_json(binomial_count(10, 0.3)),
  paste0('{"family":"binomial","format":"risk_rs.count_distribution","format_version":1,',
         '"n":10,"p":0.3}')
))
stopifnot(grepl('"base":{"family":"poisson","lambda":2.0}',
                count_to_json(zero_truncated_count(poisson_count(2))), fixed = TRUE))

# The classes a user would have built: the Poisson, negative binomial and
# binomial families have classes of their own, whichever function built the
# count, and every other family is a claim_count_dist.
reload <- function(n) count_from_json(count_to_json(n))
stopifnot(S7::S7_inherits(reload(poisson_count(2)), poisson_count),
          S7::S7_inherits(reload(negative_binomial_count(2, 3)), negative_binomial_count),
          S7::S7_inherits(reload(binomial_count(10, 0.3)), binomial_count),
          S7::S7_inherits(reload(bernoulli_count(0.3)), binomial_count),
          reload(bernoulli_count(0.3))@n == 1,
          S7::S7_inherits(reload(geometric_count(4)), negative_binomial_count),
          reload(geometric_count(4))@r == 1,
          S7::S7_inherits(reload(fixed_count(2)), claim_count_dist),
          identical(reload(fixed_count(2))@kind, "empirical"),
          identical(reload(logarithmic_count(0.4))@kind, "logarithmic"))

# A chain deeper than the reader takes is not written: 127 counts when the
# innermost is a Poisson, 126 when it is an empirical or a mixed Poisson
# count, whose own body nests one level more.
chain <- function(counts, innermost) {
  n <- innermost
  for (i in seq_len(counts - 1)) n <- zero_modified_count(n, 0.3)
  n
}
cases <- list(list(poisson_count(2), 127),
              list(empirical_count(c(0.5, 0.25, 0.25)), 126),
              list(mixed_poisson_count(10, 0.5), 126))
for (case in cases) {
  n <- chain(case[[2]], case[[1]])
  text <- count_to_json(n)
  back <- count_from_json(text)
  stopifnot(identical(count_to_json(back), text), identical(pmf(back, 2), pmf(n, 2)))
  msg <- expect_error_like(count_to_json(chain(case[[2]] + 1, case[[1]])), "128 levels deep")
  stopifnot(grepl("at most 127", msg, fixed = TRUE))
}

# What the reader refuses: malformed JSON, another format, a missing, zero
# or newer version, an unknown family and parameters out of range.
good <- count_to_json(poisson_count(2))
stopifnot(identical(
  good,
  '{"family":"poisson","format":"risk_rs.count_distribution","format_version":1,"lambda":2.0}'
))
change <- function(old, new) {
  text <- sub(old, new, good, fixed = TRUE)
  stopifnot(!identical(text, good))
  text
}
expect_error_like(count_from_json("not json"), "not a JSON document")
expect_error_like(count_from_json(change("risk_rs.count_distribution", "risk_rs.distribution")),
                  "not a count")
expect_error_like(count_from_json(change('"format_version":1', '"format_version":0')),
                  "format_version")
expect_error_like(count_from_json(change('"format_version":1', '"format_version":2')),
                  "format_version")
expect_error_like(count_from_json(change('"format_version":1,', "")), "format_version")
expect_error_like(count_from_json(change('"family":"poisson"', '"family":"geometric"')),
                  "geometric")
expect_error_like(count_from_json(change('"lambda":2.0', '"lambda":-1')), "lambda")
expect_error_like(count_from_json(change('"lambda":2.0', '"lambda":"two"')), "lambda")

# A document whose family is binomial with 2^53 trials or more, which a
# double cannot hold exactly, is refused by binomial_count() and not
# rounded. The same binomial inside a zero-modified count is not rebuilt
# through binomial_count(): it loads and is written back unchanged.
expect_error_like(
  count_from_json(change('"family":"poisson"', '"family":"binomial","n":9007199254740993,"p":0.3')),
  "below 2^53"
)
text <- paste0('{"base":{"family":"binomial","n":9007199254740993,"p":0.3},',
               '"family":"zero_modified","format":"risk_rs.count_distribution",',
               '"format_version":1,"p0":0.25}')
back <- count_from_json(text)
stopifnot(S7::S7_inherits(back, claim_count_dist), identical(count_to_json(back), text))

# What the writer refuses: anything that is not a claim count.
expect_error_like(count_to_json(lognormal(0, 1)), "expected a claim count")
stopifnot(inherits(try(count_to_json("not a count"), silent = TRUE), "try-error"))
