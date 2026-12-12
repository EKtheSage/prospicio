suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

a <- event_set_from_long(1:2, c(6, 8), 2, seed = 17)
b <- event_set_from_long(1:2, c(4, 2), 2, seed = 55)
tower <- reinsurance_tower(list(xol_layer("cat", 10, 3, premium = 1)))
result <- apply_tower(tower, merge_event_sets(a, b))
p <- list(written = 1, earned = 1, paid = 1)
buyer <- deal_run_from_outwards("fund", tower, result, 10, patterns = p)
seller <- deal_run_from_tower("cover", tower, result, "cat", patterns = p)
for (deal in list(buyer, seller)) {
  book <- deal_book(deal)
  for (table in list(book_amounts(book), book_calendar(book, 2026))) {
    saved <- from_json(to_json(table))
    records <- provenance(saved)$sources
    stopifnot(identical(records, provenance(result)$sources),
              identical(vapply(records, function(x) x$seed, ""), c("17", "55")),
              identical(draw_matrix(saved), draw_matrix(table)))
  }
}
