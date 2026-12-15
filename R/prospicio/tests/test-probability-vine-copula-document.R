library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# copula_to_json() and copula_from_json() for vine copulas (#1318), the
# twin of python/tests/test_probability_vine_copula_document.py.

trees <- list(
  list(pair_copula("student", 0.5, nu = 4), pair_copula("clayton", 1.2, 180),
       pair_copula("frank", 3)),
  list(pair_copula("independence"), pair_copula("gumbel", 1.4, 90)),
  list(pair_copula("gaussian", -0.3))
)

same <- function(c0) {
  text <- copula_to_json(c0)
  back <- copula_from_json(text)
  stopifnot(is.character(text), length(text) == 1L,
            S7::S7_inherits(back, copula),
            identical(back@dimension, c0@dimension),
            identical(back@description, c0@description),
            identical(copula_to_json(back), text),
            identical(copula_sample(back, 25, seed = 3), copula_sample(c0, 25, seed = 3)))
  text
}

# A C- and a D-vine, full and truncated: the order is saved 0-based.
for (kind in c("c", "d")) {
  for (k in c(3, 1)) {
    text <- same(vine_copula(kind, c(3, 1, 4, 2), trees[seq_len(k)]))
    stopifnot(grepl('"family":"vine"', text, fixed = TRUE),
              grepl(sprintf('"kind":"%s"', if (kind == "c") "canonical" else "drawable"), text,
                    fixed = TRUE),
              grepl('"order":[2,0,3,1]', text, fixed = TRUE),
              grepl(sprintf('"trunc_level":%d', k), text, fixed = TRUE))
  }
}

# A 5-dimensional R-vine (tree 1 is 1-2, 2-3, 2-4, 4-5) truncated after two
# trees: its matrix is saved as rvine_structure() gives it, row by row.
m <- matrix(c(2, 3, 4, 5, 1,
              2, 4, 5, 3, 0,
              4, 5, 2, 0, 0,
              5, 4, 0, 0, 0,
              5, 0, 0, 0, 0), 5)
g <- pair_copula("gaussian", 0.4)
rv <- rvine_copula(m, list(
  list(pair_copula("gumbel", 1.6), pair_copula("student", 0.3, nu = 6),
       pair_copula("clayton", 0.8, 270), g),
  list(pair_copula("frank", 1.9), pair_copula("joe", 1.4, 180), pair_copula("independence"))
))
text <- same(rv)
stopifnot(grepl('"family":"r_vine"', text, fixed = TRUE),
          grepl('"trunc_level":2', text, fixed = TRUE),
          grepl('"matrix":[[2,2,4,5,5],[3,4,5,4,0],[0,0,2,0,0],[0,3,0,0,0],[1,0,0,0,0]]', text,
                fixed = TRUE),
          identical(rvine_structure(copula_from_json(text))$matrix, rvine_structure(rv)$matrix))

# A document whose trunc_level is not the number of its trees is refused.
expect_error_like(copula_from_json(sub('"trunc_level":2', '"trunc_level":3', text, fixed = TRUE)),
                  "trunc_level")
