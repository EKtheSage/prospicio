suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

a <- event_set_from_long(1, 1, 2, seed = 42)
b <- event_set_from_long(2, 3, 2, seed = 53)
stopifnot(is.null(provenance(total(a))$sources))
draws <- total(merge_event_sets(merge_event_sets(a, b), a))
record <- provenance(draws)
stopifnot(is.null(record$seed),
          identical(vapply(record$sources, function(p) p$seed, ""), c("42", "53", "42")),
          identical(provenance_from_json(provenance_to_json(draws)), record))

# Both classes point to the same occurrence in the first year.
shared <- merge_event_sets(with_occurrence_ids(a, 7),
                           with_occurrence_ids(event_set_from_long(1, 2, 2, seed = 53), 7))
original <- provenance(total(shared))
stopifnot(identical(vapply(original$sources, function(p) p$seed, ""), c("42", "53")))
for (run in list(shared, total(shared))) {
  path <- tempfile(fileext = ".arrow")
  write_ipc(run, path)
  for (copy in list(read_ipc(path), from_json(to_json(run)))) {
    stopifnot(identical(to_json(copy), to_json(run)))
    sums <- if (S7::S7_inherits(copy, event_set)) total(copy) else copy
    stopifnot(identical(provenance(sums), original))
  }
  unlink(path)
}
