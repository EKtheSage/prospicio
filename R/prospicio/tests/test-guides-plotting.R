# Numerical and figure checks for the examples in the plotting guide.
suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# The package tarball does not include the examples or Friedland's data.
if (dir.exists(validation("data"))) {
  source("examples/reserving_plots.R")
  rows <- read.csv(validation("data", "friedland_us_auto.csv"), comment.char = "#")
  tri <- triangle(rows[nrow(rows):1, ], "origin", "development", c("paid", "reported", "premium"))
  # Friedland, chapter 7, Exhibit I, sheet 3. Apply the rounded CDFs.
  cdf <- c(1.292, 1.110, 1.051, 1.023, 1.011, 1.006, 1.003, 1.001, 1, 1)
  fit <- chain_ladder(tri, "reported", ldf = setNames(cdf, tri@development), ldf_kind = "cdf")

  raw <- triangle_data(tri, "reported")
  full <- triangle_data(tri, "reported", fit)
  observed <- raw$status == "observed"
  stopifnot(identical(unique(raw$origin), as.character(1998:2007)),
            all(unique(raw$development) == seq(12, 120, 12)),
            sum(observed) == 55, sum(raw$status == "missing") == 45,
            all(is.na(raw$value[!observed])), raw$value[91] == 48853563,
            triangle_data(tri, "paid")$value[91] == 27229969,
            all(full$status[observed] == "observed"), all(full$status[!observed] == "projected"))
  near(full$value[observed], raw$value[observed])
  near(full$value[100], 48853563 * 1.292)
  paid <- triangle_data(tri, "paid", chain_ladder(tri, "paid", tail = 1.002))
  stopifnot(sum(paid$tail) == 10, all(paid$status[paid$tail] == "projected"))

  # The XYZ history starts in calendar year 2000. A fit must leave older cells blank.
  xyz <- triangle(read.csv(validation("data", "friedland_xyz.csv"), comment.char = "#"),
                  "origin", "development", "paid")
  cells <- triangle_data(xyz, "paid", chain_ladder(xyz, "paid"))
  missing <- cells[cells$status == "missing", ]
  stopifnot(sum(cells$status == "observed") == 63, sum(cells$status == "projected") == 55,
            identical(missing$origin, c("1998", "1998", "1999")),
            identical(missing$development, c(12L, 24L, 12L)),
            all(is.na(missing$value)), cells$value[3] == 6309)

  sparse <- triangle(data.frame(year = 2020:2021, age = c(24, 12), paid = c(9, 0)),
                     "year", "age", "paid")
  gaps <- triangle_data(sparse, "paid")
  stopifnot(identical(gaps$status, c("missing", "observed", "observed", "missing")),
            gaps$value[3] == 0)
  expect_error_like(triangle_data(to_incremental(sparse), "paid"), "cumulative")

  expected <- expected_loss(tri, "reported", "premium", apriori = .65)
  ratios <- loss_ratio_data(tri, list(Development = fit, ELR = expected),
                            basis = "gross", reported = "reported")
  latest <- ratios[ratios$origin == "2007", ]
  total <- ratios[ratios$origin == "All", ]
  stopifnot(all(ratios$basis == "gross"), all(ratios$valuation == as.Date("2007-12-31")),
            all(latest$premium == 95176240), all(total$premium == 820771905),
            nrow(loss_ratio_data(tri, list(Development = fit), "net")) == 11)
  near(latest$ratio, c(48853563 * 1.292 / 95176240, .65, 48853563 / 95176240))
  near_abs(total$ratio[1], 569172456 / 820771905, 1e-9)
  near(total$ratio[3], 543481587 / 820771905)
  expect_error_like(loss_ratio_data(tri, list(Development = fit), "unspecified"), "basis")
  for (bad in c(0, -10, NA_real_)) {
    small <- triangle(data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
                                 paid = c(5, 8, 7), premium = c(10, 10, bad)),
                      "year", "age", c("paid", "premium"))
    other <- list(Development = chain_ladder(small, "paid"))
    expect_error_like(loss_ratio_data(small, other, "net"), "premium")
  }

  incomplete <- triangle(data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
                                    paid = c(10, 13, 12), reported = c(13, 14, NA),
                                    premium = c(100, 100, 120)),
                         "year", "age", c("paid", "reported", "premium"))
  methods <- list(Paid = chain_ladder(incomplete, "paid"))
  expect_error_like(loss_ratio_data(tri, methods, "net"), "origins")
  stopifnot(nrow(loss_ratio_data(incomplete, methods, "gross")) == 3)
  expect_error_like(loss_ratio_data(incomplete, methods, "gross", reported = "reported"),
                    "Reported to date")

  if (with_package("ggplot2")) {
    p <- plot_triangle(raw, "USD billions", divisor = 1e6)
    text <- ggplot2::ggplot_build(p)$data[[2]]
    stopifnot(inherits(p, "ggplot"), identical(text$label, sprintf("%.1f", raw$value[observed] / 1e6)),
              nrow(text) == 55, text$label[55] == "48.9",
              text$x[55] == 1, text$y[55] == 1,
              grepl("2007-12-31", p$labels$title), grepl("USD billions", p$labels$title))
    p <- plot_triangle(full, "USD billions", divisor = 1e6)
    text <- ggplot2::ggplot_build(p)$data[[2]]
    stopifnot(text$label[100] == "63.1*", text$x[100] == 10, text$y[100] == 1)
    p <- plot_loss_ratios(ratios)
    points <- ggplot2::ggplot_build(p)$data[[2]]
    stopifnot(inherits(p, "ggplot"), grepl("Gross", p$labels$title),
              grepl("2007-12-31", p$labels$title), nrow(points) == 33)
    near(points$y[order(points$x)], ratios$ratio[order(match(ratios$origin, c(tri@origins, "All")))])
  }
}
