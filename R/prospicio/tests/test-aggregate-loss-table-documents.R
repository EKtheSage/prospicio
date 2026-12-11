library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Saved documents of event loss tables and year loss tables (#1319):
# elt_to_json(), elt_from_json(), ylt_to_json() and ylt_from_json(), each
# read back to an equal table, numbers bit for bit, the twin of
# python/tests/test_aggregate_loss_table_documents.py.

# An event loss table: the columns come back identical, the deviations'
# split kept.
elt <- event_loss_table(rate = c(0.1 + 0.2, 0.05), mean = c(800 / 3, 200),
                        sd_independent = c(200 / 7, 0), sd_correlated = c(100, 0),
                        exposure = c(2000, 500))
text <- elt_to_json(elt)
stopifnot(is.character(text), length(text) == 1L,
          grepl('"format":"risk_rs.event_loss_table"', text, fixed = TRUE))
back <- elt_from_json(text)
stopifnot(inherits(back, "event_loss_table"), identical(back$columns, elt$columns),
          identical(back$expected_annual_loss, elt$expected_annual_loss),
          identical(elt_to_json(back), text))

# Unit tables: one document, the long table; read back as
# unit_event_loss_tables() returns it.
tabs <- unit_event_loss_tables(c("1", "2", "1", "3"), c("A", "A", "B", "B"),
                               rate = c(0.01, 0.05, 0.01, 0.02), mean = c(800, 200, 300, 100),
                               sd_independent = c(200, 0, 50, 30),
                               sd_correlated = c(100, 0, 40, 0),
                               exposure = c(2000, 500, 1000, 400))
utext <- elt_to_json(tabs)
stopifnot(grepl('"format":"risk_rs.unit_event_loss_tables"', utext, fixed = TRUE))
uback <- elt_from_json(utext)
stopifnot(inherits(uback, "unit_event_loss_tables"), identical(uback$columns, tabs$columns),
          identical(uback$events, tabs$events), identical(names(uback$units), c("A", "B")),
          uback$shared_events == 1, identical(uback$rolled$columns, tabs$rolled$columns),
          identical(elt_to_json(uback), utext))

# A year loss table with every optional part, read back as the arguments of
# event_set_from_ylt(), which expands it as the original columns do.
labels <- list(peril = c("wind", "quake", "wind"), class = c("a", "b", "a"))
ytext <- ylt_to_json(c(2, 1, 2), c(5, 0.1 + 0.2, 7), slots = c(9, 1, 3),
                     times = c(0.5, 0.25, 1 / 3), labels = labels, n_years = 10,
                     source_hash = "blake3:abc")
ylt <- ylt_from_json(ytext)
stopifnot(identical(ylt$years, c(2, 1, 2)), identical(ylt$losses, c(5, 0.1 + 0.2, 7)),
          identical(ylt$slots, c(9, 1, 3)), identical(ylt$times, c(0.5, 0.25, 1 / 3)),
          identical(ylt$labels, labels), identical(ylt$n_years, 10),
          identical(ylt$source_hash, "blake3:abc"),
          identical(do.call(ylt_to_json, ylt), ytext))
ev <- do.call(event_set_from_ylt, c(ylt, list(n_sims = 10)))
direct <- event_set_from_ylt(c(2, 1, 2), c(5, 0.1 + 0.2, 7), slots = c(9, 1, 3),
                             times = c(0.5, 0.25, 1 / 3), labels = labels, n_years = 10,
                             source_hash = "blake3:abc", n_sims = 10)
stopifnot(identical(events(ev, 2), events(direct, 2)), ev@input_hash == "blake3:abc")

# Without the optional parts they are absent from the document and NULL in
# the list; a table of negative losses is saved with their sign flipped.
bare <- ylt_to_json(c(3, 1), c(2.5, 4))
stopifnot(!grepl("slots|times|labels|source_hash", bare))
b <- ylt_from_json(bare)
stopifnot(is.null(b$slots), is.null(b$times), is.null(b$labels), is.null(b$source_hash),
          identical(b$n_years, 3), "slots" %in% names(b),
          identical(ylt_to_json(c(3, 1), c(-2.5, -4), losses_negative = TRUE), bare))

# A table the constructor refuses is refused with its message; so is a
# newer version and another format.
bad <- sub("\"sd_independent\":\\[[^]]*\\]", "\"sd_independent\":[1500,0]", text)
expect_error_like(elt_from_json(bad), "event row 0")
expect_error_like(elt_from_json(sub('"format_version":1', '"format_version":2', text, fixed = TRUE)),
                  "format_version 2")
expect_error_like(ylt_from_json(text), "risk_rs.year_loss_table")
expect_error_like(elt_to_json(list(columns = list())), "event_loss_table")

# R holds a whole number exactly only below 2^53: a slot at or above it is
# refused by the reader, naming the slot as written, not rounded.
big <- sub("\"slots\":\\[[^]]*\\]", "\"slots\":[9007199254740993,1,3]", ytext)
stopifnot(!identical(big, ytext))
expect_error_like(ylt_from_json(big), "slot 9007199254740993 is at or above 2^53")

# Unit tables keep the long table as stored: a later row's rate within
# rounding of its event's first is stored as the first, so the document
# reloads to identical columns.
near_rate <- unit_event_loss_tables(c("1", "1"), c("A", "B"), rate = c(0.01, 0.01 * (1 + 1e-13)),
                                    mean = c(800, 300), sd_independent = c(200, 50),
                                    sd_correlated = c(100, 40), exposure = c(2000, 1000))
stopifnot(identical(near_rate$columns$rate, c(0.01, 0.01)),
          identical(elt_from_json(elt_to_json(near_rate))$columns, near_rate$columns))
