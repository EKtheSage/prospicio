suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The intake report of a triangle (#1386, docs/design/triangle.md decision 7):
# validate_triangle() and triangle_report(), with the cases of
# python/tests/test_reserving_intake.py.

local({
  long <- data.frame(
    year = c(2020, 2020, 2020, 2021, 2021, 2022),
    age = c(12, 24, 36, 12, 24, 12),
    paid = c(100, 150, 170, 110, 160, 120),
    incurred = c(200, 210, 215, 190, 200, 220)
  )
  rep <- triangle_report(long, "year", "age", c("paid", "incurred"))
  stopifnot(nrow(rep$findings) == 0L)
  stopifnot(identical(names(rep$findings),
                      c("column", "origin", "age", "severity", "kind", "message")))
  stopifnot(nrow(validate_triangle(rep$triangle)) == 0L)
  tri <- triangle(long, "year", "age", c("paid", "incurred"))
  stopifnot(identical(as.data.frame(tri), as.data.frame(rep$triangle)))
})

local({
  # Two rows in one cell: a note, and the triangle sums them.
  long <- data.frame(year = c(2020, 2020, 2020, 2021), age = c(12, 24, 24, 12),
                     paid = c(100, 60, 90, 110))
  rep <- triangle_report(long, "year", "age", "paid")
  stopifnot(rep$triangle@values[1, "paid", "2020", "24"] == 150)
  f <- rep$findings
  stopifnot(nrow(f) == 1L, f$kind == "duplicate_rows", f$severity == "note",
            f$origin == "2020", f$age == 24L,
            f$message == "2 rows summed into one cell")
  stopifnot(nrow(validate_triangle(rep$triangle)) == 0L)
})

local({
  # Each warning kind, by segment.
  long <- data.frame(
    lob = c(rep("Auto", 5), rep("Home", 4)),
    year = c(2020, 2020, 2020, 2022, 2023, 2020, 2021, 2021, 2023),
    age = c(12, 24, 48, 24, 12, 48, 36, 48, 12),
    paid = c(100, 90, 120, 50, 30, 40, 20, 25, 5),
    incurred = c(100, 100, 130, 60, 35, 30, 30, 30, 6)
  )
  rep <- triangle_report(long, "year", "age", c("paid", "incurred"), keys = "lob")
  f <- rep$findings
  key <- paste(f$lob, f$column, f$origin, f$age, f$kind)
  for (want in c("Auto paid 2020 24 negative_increment",
                 "Auto paid 2020 36 interior_missing",
                 "Auto paid 2021 NA empty_origin",
                 "Home paid 2020 48 paid_above_incurred",
                 "Home paid 2021 48 valuation_after_diagonal")) {
    stopifnot(want %in% key)
  }
  stopifnot(all(f$severity == "warning"))
  stopifnot(identical(validate_triangle(rep$triangle), f))
})

local({
  # Paid and incurred under other names, only when named.
  long <- data.frame(year = c(2020, 2020), age = c(12, 24),
                     cum_paid = c(10, 30), reported = c(20, 20))
  tri <- triangle(long, "year", "age", c("cum_paid", "reported"))
  stopifnot(nrow(validate_triangle(tri)) == 0L)
  f <- validate_triangle(tri, paid = "cum_paid", incurred = "reported")
  stopifnot(nrow(f) == 1L, f$kind == "paid_above_incurred",
            f$message == "cumulative cum_paid 30 above reported 20")
  expect_error_like(validate_triangle(tri, paid = "cum_paid"), "both")
  expect_error_like(validate_triangle(tri, paid = "paid", incurred = "reported"), "paid")
})

cat("test-reserving-intake.R: all checks passed\n")
