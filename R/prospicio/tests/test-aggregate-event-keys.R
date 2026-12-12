suppressPackageStartupMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Rust and Python can write all 64 bits. Make each JSON example from
# decimal text so R never rounds the input before the reader sees it.
check_key <- function(text, expected) {
  original <- events_from_years(list(c(1.5, 2), numeric()), seed = 42)
  doc <- sub('"seed":"42"', paste0('"seed":"', text, '"'), to_json(original), fixed = TRUE)
  years <- from_json(doc)
  path <- tempfile(fileext = ".arrow")
  on.exit(unlink(path))
  write_ipc(years, path)
  for (x in list(years, read_ipc(path))) {
    stopifnot(identical(x@seed, expected),
              identical(capture.output(print(x)), paste0("<event_set> 2 simulated years, seed ", text)),
              identical(provenance(total(x))$seed, text),
              identical(to_json(x), doc))
  }
  years
}

small <- check_key("42", 42)
last_double <- check_key("9007199254740991", 2^53 - 1)
first_text <- check_key("9007199254740992", "9007199254740992")
next_text <- check_key("9007199254740993", "9007199254740993")
largest <- check_key("18446744073709551615", "18446744073709551615")

# The read boundary does not change which keys native R calls accept.
stopifnot(identical(events_from_years(list(1), seed = last_double@seed)@seed, last_double@seed))
expect_error_like(events_from_years(list(1), seed = first_text@seed), "below 2^53")
expect_error_like(events_from_years(list(1), seed = next_text@seed), "below 2^53")

# Merged years use the first key for subsequent operations. Their
# provenance keeps all the original values, in order.
merged <- merge_event_sets(next_text, largest)
stopifnot(identical(merged@seed, next_text@seed),
          identical(vapply(provenance(total(merged))$sources, function(x) x$seed, ""),
                    c(next_text@seed, largest@seed)))
