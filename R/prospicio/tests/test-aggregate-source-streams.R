suppressMessages(library(prospicio))

a <- event_set_from_long(1, 1, 2, seed = 42)
b <- event_set_from_long(2, 3, 2, seed = 53)
stopifnot(is.null(provenance(total(a))$sources))
draws <- total(merge_event_sets(merge_event_sets(a, b), a))
record <- provenance(draws)
stopifnot(is.null(record$seed),
          identical(vapply(record$sources, function(p) p$seed, ""), c("42", "53", "42")),
          identical(provenance_from_json(provenance_to_json(draws)), record))
