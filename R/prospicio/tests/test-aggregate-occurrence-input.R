library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))
# Factor codes start from one in each file and are not event ids.
x <- events_from_years(list(c(60, 40, 1)))
ids <- factor(c("77", "22", NA))
stopifnot(identical(occurrence_ids(with_occurrence_ids(x, ids), 1), c(77, 22, NA_real_)))
large <- c(2^53 - 2, 2^53 - 1, NA_real_)
stopifnot(identical(occurrence_ids(with_occurrence_ids(x, large), 1), large))
path <- tempfile(fileext = ".csv")
for (bad in c("9007199254740990.5", "7.0000000000000001", "1e-999", "abc")) {
  writeLines(c("year,event,value", "1,7,60", paste0("1,", bad, ",40")), path)
  expect_error_like(read_ylt(path, slot = NULL, occurrence = "event"), "row 2")
}
writeLines(c("year,event,value", "1,9007199254740990.0,60", "1,9007199254740991,40",
             "1,700e-1,2", "1,,1"), path)
ev <- read_ylt(path, slot = NULL, occurrence = "event")
stopifnot(identical(occurrence_ids(ev, 1), c(large[1:2], 70, NA_real_)))
unlink(path)
