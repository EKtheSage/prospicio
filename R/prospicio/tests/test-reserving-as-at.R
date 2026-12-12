suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

d <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
raa <- triangle(d, "origin", "development", "value")
for (year in c(1985, 1988)) {
  rows <- d$origin + d$development / 12 - 1 <= year
  want <- triangle(d[rows, ], "origin", "development", "value")
  cut <- as_at(raa, as.Date(sprintf("%d-12-01", year)))
  stopifnot(identical(cut@values, want@values),
            identical(cut@development, want@development),
            identical(as_at(raa, year)@values, cut@values))
}
expect_error_like(as_at(raa, c(1985, 1986)), "one valuation month")
