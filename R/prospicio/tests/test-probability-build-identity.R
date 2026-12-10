library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The build identity in provenance records (#1323): `build` names the git
# commit the library was built from, or is NULL for a release build or a
# build without git. The build decides which, so both are accepted, and each
# is checked on a record written by hand; the twin of
# python/tests/test_probability_build_identity.py.

pd <- predictive_distribution(matrix(1:6, ncol = 2), data.frame(year = c(2023, 2024)))
p <- provenance(pd)
stopifnot("build" %in% names(p),
          is.null(p$build) || (is.character(p$build) && length(p$build) == 1 &&
                                 grepl("^git:[0-9a-f]{40}$", p$build)))
back <- provenance_from_json(provenance_to_json(pd))
stopifnot(identical(back$build, p$build), identical(back, p))

doc <- function(extra = "") {
  paste0('{"format": "risk_rs.provenance", "format_version": 1, "model": "collective",',
         ' "parameters": [], "versions": [["prospicio-prob", "0.6.0"]]', extra, "}")
}
id <- "git:0123456789abcdef0123456789abcdef01234567"
stopifnot(identical(provenance_from_json(doc(paste0(', "build": "', id, '"')))$build, id),
          is.null(provenance_from_json(doc())$build),
          "build" %in% names(provenance_from_json(doc())),
          is.null(provenance_from_json(doc(', "build": null'))$build))

# The package registered its build when it loaded: registering it again
# leaves every new record as it was (a build that skipped registration at
# load would record none before and the commit after).
again <- prospicio:::register_build_rust()
stopifnot(!inherits(again, "extendr_error"),
          identical(provenance(predictive_distribution(matrix(1:4, ncol = 2),
                                                       data.frame(year = 1:2)))$build, p$build))
