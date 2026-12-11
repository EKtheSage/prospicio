library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# copula_to_json() and copula_from_json(): a copula as a saved document
# (#1325), the twin of python/tests/test_probability_copula_document.py.

r <- matrix(c(1.0, 0.45, 0.2, -0.1,
              0.45, 1.0, 0.35, 0.15,
              0.2, 0.35, 1.0, 0.3,
              -0.1, 0.15, 0.3, 1.0), 4, byrow = TRUE)

# Every family reloads to an equal copula, which draws the same numbers.
copulas <- list(
  gaussian = gaussian_copula(r),
  student_t = t_copula(r, 5.5),
  archimedean = archimedean_copula("clayton", 2.3, dim = 3),
  archimedean = archimedean_copula("joe", 2.9, dim = 3),
  nested_archimedean = nested_archimedean_copula(
    "gumbel", nac_node(1.5, 1, list(nac_node(2.5, 2, list(nac_node(4, c(3, 4)))))))
)
for (k in seq_along(copulas)) {
  c0 <- copulas[[k]]
  text <- copula_to_json(c0)
  back <- copula_from_json(text)
  stopifnot(is.character(text), length(text) == 1L,
            S7::S7_inherits(back, copula),
            identical(back@dimension, c0@dimension),
            identical(back@description, c0@description),
            identical(copula_to_json(back), text),
            identical(copula_sample(back, 25, seed = 3), copula_sample(c0, 25, seed = 3)),
            grepl('"format":"risk_rs.copula","format_version":1', text, fixed = TRUE),
            grepl(sprintf('"family":"%s"', names(copulas)[[k]]), text, fixed = TRUE))
}

# The Gaussian and Student t documents keep the Cholesky factor, not the
# correlation matrix.
text <- copula_to_json(copulas$gaussian)
stopifnot(grepl('"dim":4', text, fixed = TRUE), grepl('"factor":[', text, fixed = TRUE),
          !grepl('"correlation"', text, fixed = TRUE))

# A document with the correlation matrix in place of the factor is read
# through the constructor: the copula is the one t_copula() builds.
text <- sprintf(paste0('{"format": "risk_rs.copula", "format_version": 1, ',
                       '"family": "student_t", "dim": 4, "nu": 5.5, "correlation": [%s]}'),
                paste(format(as.double(t(r)), digits = 17), collapse = ", "))
back <- copula_from_json(text)
stopifnot(identical(back@description, t_copula(r, 5.5)@description),
          identical(copula_sample(back, 10, seed = 1), copula_sample(t_copula(r, 5.5), 10, seed = 1)))

# A nested tree deeper than the reader takes is not written: 63 levels (the
# nodes from the root to the deepest node) are saved, 64 refused. The tree
# is a chain, one leaf a node and two at the deepest.
chain <- function(levels) {
  node <- nac_node(levels, c(levels, levels + 1))
  for (k in rev(seq_len(levels - 1))) node <- nac_node(k, k, list(node))
  nested_archimedean_copula("gumbel", node)
}
c63 <- chain(63)
back <- copula_from_json(copula_to_json(c63))
stopifnot(identical(copula_to_json(back), copula_to_json(c63)),
          identical(copula_sample(back, 5, seed = 2), copula_sample(c63, 5, seed = 2)))
expect_error_like(copula_to_json(chain(64)), "64 levels")

# Vine copulas are saved too (#1318): a C- or D-vine and an R-vine reload,
# with their own tests in test-probability-vine-copula-document.R.
g <- pair_copula("gaussian", 0.5)
for (v in list(vine_copula("d", 1:3, list(list(g, g), list(g))),
               rvine_copula(matrix(c(2, 3, 1, 3, 2, 0, 3, 0, 0), 3), list(list(g, g), list(g))))) {
  stopifnot(identical(copula_to_json(copula_from_json(copula_to_json(v))), copula_to_json(v)))
}

# What the writer refuses: anything that is not a copula, also an object
# with a document of its own (a tower) and a severity or a count.
tower <- reinsurance_tower(list(xol_layer("5x5", 5e6, 5e6)))
for (x in list(tower, lognormal(0, 1), poisson_count(2))) {
  expect_error_like(copula_to_json(x), "expected a copula")
}
stopifnot(inherits(try(copula_to_json("not a copula"), silent = TRUE), "try-error"))

# What the reader refuses: malformed JSON, another format, a zero or newer
# version, an unknown family or generator and parameters out of range.
good <- copula_to_json(archimedean_copula("clayton", 2, dim = 2))
stopifnot(identical(
  good,
  paste0('{"dim":2,"family":"archimedean","format":"risk_rs.copula","format_version":1,',
         '"generator":"clayton","theta":2.0}')
))
change <- function(old, new) {
  text <- sub(old, new, good, fixed = TRUE)
  stopifnot(!identical(text, good))
  text
}
expect_error_like(copula_from_json("not json"), "not a JSON document")
expect_error_like(copula_from_json(change("risk_rs.copula", "risk_rs.distribution")),
                  "not a copula document")
expect_error_like(copula_from_json(change('"format_version":1', '"format_version":0')),
                  "format_version")
expect_error_like(copula_from_json(change('"format_version":1', '"format_version":2')),
                  "format_version")
expect_error_like(copula_from_json(change('"family":"archimedean"', '"family":"plackett"')),
                  "plackett")
expect_error_like(copula_from_json(change('"family":"archimedean"', '"family":"vine"')), "kind")
expect_error_like(copula_from_json(change('"generator":"clayton"', '"generator":"unknown"')),
                  "unknown")
expect_error_like(copula_from_json(change('"theta":2.0', '"theta":-1.0')), "theta")
