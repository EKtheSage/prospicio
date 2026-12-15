library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# provenance_to_json() and provenance_from_json(): the provenance record as a
# JSON document of its own (#1321). It reads back to the list provenance()
# returns, the random number seed is text and exact above 2^53, two
# parameters of the same name keep both rows, and a bad document is refused;
# the twin of python/tests/test_probability_provenance_json.py.

# Round trip, without draws of its own and with a random number seed.
plain <- predictive_distribution(matrix(1:6, ncol = 2), data.frame(year = c(2023, 2024)))
simulated <- total(simulate_events(poisson_count(2), lognormal(7, 0.5), 100, seed = 11))
for (pd in list(plain, simulated)) {
  text <- provenance_to_json(pd)
  stopifnot(is.character(text), length(text) == 1,
            grepl("\"format\":\"risk_rs.provenance\"", text, fixed = TRUE),
            identical(provenance_from_json(text), provenance(pd)))
}
p <- provenance(simulated)
stopifnot(identical(p$seed, "11"),
          identical(p$samplers, data.frame(name = c("gamma", "hawkes_event_set"),
                                           value = c("marsaglia-tsang/2026-10", "substreams/2026-12"))))
# Pairs are data frames of two character columns, empty ones too.
p <- provenance(plain)
stopifnot(is.data.frame(p$parameters), identical(names(p$parameters), c("name", "value")),
          nrow(p$parameters) == 0, is.character(p$parameters$name),
          is.character(p$parameters$value), is.null(p$seed), is.null(p$samplers),
          "seed" %in% names(p), "samplers" %in% names(p),
          identical(p$versions$name[1], "prospicio-prob"))
expect_error_like(provenance_to_json(lognormal(7, 0.5)), "predictive_distribution")

# A record written elsewhere: the largest random number seed and two
# parameters named alike.
doc <- function(extra = "") {
  paste0('{"format": "risk_rs.provenance", "format_version": 1, "model": "collective",',
         ' "parameters": [["layer", "1m xs 1m"], ["layer", "2m xs 2m"]],',
         ' "versions": [["prospicio-prob", "0.6.0"]]', extra, "}")
}
p <- provenance_from_json(doc(', "seed": "18446744073709551615"'))
stopifnot(identical(p$seed, "18446744073709551615"),
          identical(p$parameters,
                    data.frame(name = c("layer", "layer"), value = c("1m xs 1m", "2m xs 2m"))),
          identical(p$parameters$value[p$parameters$name == "layer"], c("1m xs 1m", "2m xs 2m")))
p <- provenance_from_json(doc(', "seed": "9007199254740993"'))
stopifnot(identical(p$seed, "9007199254740993"))
# A missing optional key reads as one written null: NULL for the random
# number seed and the samplers, NA for the stream scheme and the input hash.
p <- provenance_from_json(doc())
stopifnot(is.null(p$seed), is.null(p$samplers),
          identical(p$stream_scheme, NA_character_), identical(p$input_hash, NA_character_))
stopifnot(identical(provenance_from_json(doc()),
                    provenance_from_json(doc(paste0(', "seed": null, "stream_scheme": null,',
                                                    ' "samplers": null, "input_hash": null')))))

# Bad documents.
expect_error_like(provenance_from_json("not json"), "provenance JSON")
expect_error_like(provenance_from_json(sub("risk_rs.provenance", "risk_rs.copula", doc(),
                                           fixed = TRUE)), "format")
expect_error_like(provenance_from_json(sub('"format_version": 1', '"format_version": 0', doc(),
                                           fixed = TRUE)), "format_version")
expect_error_like(provenance_from_json(doc(', "seed": -42')), "seed")
expect_error_like(provenance_from_json(doc(', "samplers": [["gamma", "a"], ["beta", "b"]]')),
                  "sorted")
