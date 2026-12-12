library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Rust writes both frozen files in validation/tests/aggregate_ipc.rs (#1389).
# Test the loaded objects as inputs too. Rebuilding from R keys or doubles
# would lose period types, the run's provenance and a large random number seed.
round_trips <- function(x) {
  path <- tempfile(fileext = ".arrow")
  on.exit(unlink(path))
  stopifnot(identical(write_ipc(x, path), path))
  text <- to_json(x)
  copies <- list(read_ipc(path), from_json(text))
  for (back in copies) {
    stopifnot(identical(to_json(back), text))
    if (S7::S7_inherits(x, predictive_distribution)) {
      stopifnot(identical(provenance(back), provenance(x)),
                identical(back@keys, x@keys),
                identical(draw_matrix(back), draw_matrix(x), num.eq = FALSE))
    } else {
      stopifnot(identical(event_counts(back), event_counts(x)))
      for (i in seq_len(x@n_sims)) {
        stopifnot(identical(events(back, i), events(x, i), num.eq = FALSE),
                  identical(event_times(back, i), event_times(x, i), num.eq = FALSE),
                  identical(event_sums_insured(back, i), event_sums_insured(x, i), num.eq = FALSE),
                  identical(aggregate_part(back, i), aggregate_part(x, i), num.eq = FALSE),
                  identical(occurrence_ids(back, i), occurrence_ids(x, i)))
      }
    }
  }
  invisible(copies)
}

e <- read_ipc(validation("reference", "rust_event_set_v1.arrow"))
for (back in round_trips(e)) {
  stopifnot(S7::S7_inherits(back, event_set),
            identical(event_counts(back), c(0, 3, 0, 2, 0)),
            identical(events(back, 4), c(-0, 5e-324), num.eq = FALSE),
            identical(event_times(back, 2), c(0.125, 0.125, 0.9)),
            identical(event_sums_insured(back, 2), c(70, 80, 1)),
            identical(occurrence_ids(back, 2), c(17, 17, NA)),
            identical(occurrence_ids(back, 4), c(NA, 2^53 - 1)),
            identical(occurrence_losses(back, 2), c(100, 0.1 + 0.2)),
            identical(event_labels(back, 2)$class, c("property", "marine", "property")),
            identical(event_labels(back, 2)$peril, c("wind", "wind", "flood")),
            identical(back@aggregate_part_labels$class, c("property", "liability")),
            identical(aggregate_part(back, 3), c(5, 6)),
            identical(aggregate_part(back, 4), c(7, -0), num.eq = FALSE),
            identical(back@input_hash, "blake3:ab"))
  for (field in c('"seed":"9007199254740993"', '"prospicio-aggregate","0.6.0"',
                  '"gamma","marsaglia-tsang/2026-10"', '"stream_scheme":"chacha20/sim-index/v1"')) {
    stopifnot(grepl(field, to_json(back), fixed = TRUE))
  }
}

pd <- read_ipc(validation("reference", "rust_predictive_distribution_v1.arrow"))
expected <- matrix(c(-0, 0.1 + 0.2, 5e-324, -2.5, 1e300, -3), ncol = 2, byrow = TRUE)
for (back in round_trips(pd)) {
  p <- provenance(back)
  stopifnot(S7::S7_inherits(back, predictive_distribution),
            identical(back@dims, c("line", "origin", "term")),
            identical(back@keys$origin, c("2019", "2020Q2")),
            identical(back@keys$term, c(-1, 3)),
            identical(draw_matrix(back), expected, num.eq = FALSE),
            identical(p$model, "collective"),
            identical(p$parameters$name[1:2], c("layer", "layer")),
            identical(p$parameters$value[1:2], c("1m xs 1m", "2m xs 2m")),
            identical(p$seed, "18446744073709551557"),
            identical(p$build, paste0("git:", strrep("a", 40))),
            identical(p$versions$value, c("0.6.0", "0.6.0")),
            identical(p$samplers$name, "gamma"),
            startsWith(p$input_hash, "blake3:ed7cae0b"),
            grepl('"period":', to_json(back), fixed = TRUE))
}

# Neither the older pyarrow file nor a version 1 event document should
# acquire the local build's provenance when changing formats.
legacy <- read_ipc(validation("reference", "predictive_distribution_v1.arrow"))
for (back in round_trips(legacy)) {
  p <- provenance(back)
  stopifnot(identical(p$seed, "18446744073709551615"), is.null(p$samplers), is.null(p$build))
}
for (v in 1:3) {
  text <- readLines(validation("reference", "artifacts", sprintf("event_set_v%d.json", v)))
  archived <- from_json(paste(text, collapse = "\n"))
  round_trips(archived)
  if (v == 1) {
    stopifnot(grepl('"seed":"18446744073709551557"', to_json(archived), fixed = TRUE),
              grepl('"versions":null', to_json(archived), fixed = TRUE))
  }
}

# Locally made runs include empty and unlabelled event sets, an optional
# column of all missing ids and the build id of this R installation.
round_trips(events_from_years(list(numeric(), numeric()), seed = 3))
local_set <- with_occurrence_ids(
  events_from_years(list(c(-0, 5e-324), numeric(), 0.1 + 0.2),
                    sums_insured = list(c(1, 1), numeric(), 2),
                    times = list(c(0, 0.75), numeric(), 1)),
  c(NA_real_, NA_real_, NA_real_)
)
round_trips(local_set)
round_trips(predictive_distribution(expected, data.frame(line = c("A", "B"))))

path <- tempfile(fileext = ".arrow")
write_ipc(e, path)
raw <- readBin(path, "raw", n = file.size(path))
raw[1] <- as.raw(0)
writeBin(raw, path)
expect_error_like(read_ipc(path), "invalid Arrow IPC file")
unlink(path)
expect_error_like(read_ipc(NA_character_), "path")
expect_error_like(write_ipc(42, path), "event_set")
expect_error_like(to_json(42), "predictive_distribution")
expect_error_like(from_json("{}"), "format")
expect_error_like(from_json(c("{}", "{}")), "one JSON string")
expect_error_like(from_json(sub('"format_version":3', '"format_version":99', to_json(e),
                               fixed = TRUE)), "format_version")

# Choose the document type from the decoded top-level format only.
escaped <- sub("risk_rs.event_set", "risk_rs\\u002eevent_set", to_json(e), fixed = TRUE)
stopifnot(identical(to_json(from_json(escaped)), to_json(e)))
embedded <- sub("{", '{"metadata":{"format":"risk_rs.event_set"},', to_json(pd), fixed = TRUE)
stopifnot(identical(to_json(from_json(embedded)), to_json(pd)))

# R doubles cannot distinguish adjacent integers at and above 2^53.
# Start with typed integer keys as a Rust or Python writer would.
small <- predictive_distribution(matrix(1:4, ncol = 2), data.frame(id = 1:2))
big <- c("9007199254740992", "9007199254740993")
text <- to_json(small)
for (i in 1:2) {
  text <- sub(sprintf('"int":%d', i), paste0('"int":', big[i]), text, fixed = TRUE)
}
for (back in round_trips(from_json(text))) {
  stopifnot(identical(back@keys$id, big))
  for (i in 1:2) {
    k <- back@keys$id[i]
    stopifnot(identical(marginal(back, list(id = k))@draws, draw_matrix(small)[, i]),
              identical(draw_matrix(select_components(back, "id", k)), draw_matrix(small)[, i, drop = FALSE]))
  }
}
literal <- predictive_distribution(matrix(1:4, ncol = 2), data.frame(id = big))
stopifnot(identical(marginal(literal, list(id = big[2]))@draws, c(3, 4)),
          grepl('"text":"9007199254740993"', to_json(from_json(to_json(literal))), fixed = TRUE))
