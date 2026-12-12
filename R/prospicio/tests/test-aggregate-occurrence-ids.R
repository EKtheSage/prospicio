library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# One catastrophe occurrence across several classes (#1383): losses of a
# year with the same occurrence id are one occurrence to every layer on the
# loss basis, whose recovery is split back to the losses pro rata. The twin
# of python/tests/test_aggregate_occurrence_ids.py.

# One column of a tower's result, by kind, layer and (when labelled) class.
at <- function(r, kind, layer, class = NULL) {
  k <- r@keys
  keep <- k$kind == kind & k$layer == layer
  if (!is.null(class)) keep <- keep & k$class == class
  draw_matrix(r)[, which(keep)]
}

# A storm of property 60 and marine 40, then a property 20 of its own; then
# two storms, 80 + 70 and 90 + 30.
classes <- c("property", "marine", "property", "property", "marine", "property", "marine")
two <- with_occurrence_ids(
  with_labels(events_from_years(list(c(60, 40, 20), c(80, 70, 90, 30)), seed = 3),
              list(class = classes)),
  c(1, 1, NA, 5, 5, 6, 6)
)
stopifnot(identical(occurrence_counts(two), c(2, 2)),
          identical(occurrence_losses(two, 2), c(150, 120)),
          identical(occurrence_ids(two, 1), c(1, 1, NA)),
          identical(event_counts(two), c(3, 4)))

cat_tower <- reinsurance_tower(list(xol_layer("cat", 50, 50, aggregate_limit = 80)))
r <- apply_tower(cat_tower, two)
property <- at(r, "ceded", "cat", "property")
marine <- at(r, "ceded", "cat", "marine")
# Year 1: 50 of the storm's 100, 30 and 20.
stopifnot(near(property[1], 30, 1e-15), near(marine[1], 20, 1e-15))
# Year 2: 50 of the first storm, then the annual limit leaves 30 of the
# second, split 90 to 30.
stopifnot(near(property[2], 50 * 80 / 150 + 30 * 90 / 120, 1e-15),
          near(marine[2], 50 * 70 / 150 + 30 * 30 / 120, 1e-15))
# The rolled-up set cedes the same totals.
rolled <- apply_tower(cat_tower, events_from_years(list(c(100, 20), c(150, 120)), seed = 3))
stopifnot(identical(as.numeric(at(rolled, "ceded", "cat")), c(50, 80)),
          all(near(property + marine, at(rolled, "ceded", "cat"), 1e-15)))

# Without a shared id the result is as without ids, bit for bit.
plain <- events_from_years(list(c(60, 40, 20), c(80, 70)), seed = 3)
unique_ids <- with_occurrence_ids(plain, c(1, 2, 3, 1, 2))
stopifnot(identical(draw_matrix(apply_tower(cat_tower, plain)),
                    draw_matrix(apply_tower(cat_tower, unique_ids))))
stopifnot(is.null(occurrence_ids(with_occurrence_ids(two, NULL), 1)))

# Ids are checked.
expect_error_like(with_occurrence_ids(plain, c(1, 2)), "occurrence ids for 5 losses")
expect_error_like(with_occurrence_ids(plain, c(1, 2, 3, 4, 1.5)), "not a non-negative whole number")
expect_error_like(with_occurrence_ids(plain, c(1, 2, 3, 4, 2^53)), "not below 2^53")

# Long form and a year loss table's occurrence column.
long <- event_set_from_long(c(3, 1, 3), c(5, 1, 7), 4, occurrence_ids = c(2, NA, 2))
stopifnot(identical(occurrence_losses(long, 3), 12))
path <- tempfile(fileext = ".csv")
writeLines(c("year,slot,class,event,value", "1,1,property,77,60", "1,1,marine,77,40",
             "1,2,property,,5", "2,4,marine,9,9"), path)
ylt <- read_ylt(path, labels = "class", unique_by = "class", occurrence = "event")
stopifnot(identical(occurrence_ids(ylt, 1), c(77, 77, NA)),
          identical(occurrence_losses(ylt, 1), c(100, 5)))
writeLines(c("year,event,value", "1,2.5,1"), path)
expect_error_like(read_ylt(path, slot = NULL, occurrence = "event"), "row 1")

# The documents: a year loss table with ids is version 2 and reads back to
# them. Version 1 keeps the seven original field names in order.
text <- ylt_to_json(c(1, 1, 2), c(60, 40, 9), occurrence_ids = c(3, 3, NA))
stopifnot(grepl('"format_version":2', text, fixed = TRUE))
back <- ylt_from_json(text)
stopifnot(identical(back$occurrence_ids, c(3, 3, NA)),
          identical(names(ylt_from_json(ylt_to_json(1, 5))),
                    c("years", "losses", "slots", "times", "labels", "n_years", "source_hash")))
stopifnot(identical(occurrence_losses(do.call(event_set_from_ylt, back), 1), 100))

# Unit tables simulate the rolled table's draws, split by unit.
tabs <- unit_event_loss_tables(c("1", "2", "1", "3"), c("A", "A", "B", "B"),
                               rate = c(0.4, 0.5, 0.4, 0.3), mean = c(800, 200, 300, 100),
                               sd_independent = c(200, 0, 50, 30),
                               sd_correlated = c(100, 0, 40, 0),
                               exposure = c(2000, 500, 1000, 400))
split <- simulate_elt(tabs, 300, seed = 5)
whole <- simulate_elt(tabs$rolled, 300, seed = 5)
stopifnot(identical(split$ids, whole$ids),
          identical(occurrence_counts(split$events), event_counts(whole$events)))
for (i in seq_len(300)) {
  stopifnot(all(near(occurrence_losses(split$events, i), events(whole$events, i), 1e-14)))
}

# A per-risk layer on events caps each occurrence across classes.
risks <- with_occurrence_ids(
  with_labels(events_from_years(list(c(12, 8, 15))),
              list(class = c("property", "marine", "property"))),
  c(1, 1, 1)
)
pr <- per_risk_inuring_events(xol_layer("PR", 5, 5), risks, event_limit = 10)
stopifnot(identical(pr$ceded, 10),
          all(near(events(pr$ceded_events, 1), c(50, 30, 50) / 13, 1e-15)),
          near(occurrence_losses(pr$net, 1), 25, 1e-15))
