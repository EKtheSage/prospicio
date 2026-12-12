suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

d <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
                paid = c(10, 25, 5), case = c(30, 0, NA_real_))
x <- triangle(d, "year", "age", c("paid", "case"))
out <- with_linear_column(x, "incurred", c(paid = 1, case = 1))
back <- with_linear_column(out, "back", c(incurred = 1, paid = -1))
stopifnot(identical(x@columns, c("paid", "case")), out@values[1, 3, 1, 1] == 40,
          out@values[1, 3, 1, 2] == 25, is.na(out@values[1, 3, 2, 1]),
          identical(unname(back@values[1, 4, , ]), unname(x@values[1, 2, , ])))
expect_error_like(with_linear_column(x, "x", 1), "named numeric vector")
expect_error_like(with_linear_column(x, "x", c(other = 1)), "other")
