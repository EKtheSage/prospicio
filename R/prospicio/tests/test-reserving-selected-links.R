suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

d <- data.frame(year = c(2023, 2023, 2024), age = c(12, 24, 12), paid = c(13, 37, 13))
tri <- triangle(d, "year", "age", "paid")
excluded <- data.frame(kind = "origin", origin = 2023)
monthly <- stats::setNames((1:13) / 13, 1:13)
fit <- chain_ladder(tri, exclude = excluded, ldf = monthly,
                    ldf_kind = "percent_developed", ldf_origin = "M")
links <- kept_links(tri, exclude = excluded, ldf = monthly,
                    ldf_kind = "percent_developed", ldf_origin = "M")
stopifnot(near_abs(as.numeric(fit@ldf), 2, 1e-12), identical(dim(links), c(2L, 1L)), !any(links))
expect_error_like(kept_links(tri, exclude = excluded, ldf = c("12" = 2),
                            ldf_kind = "ldf", ldf_weight = 0.5), "every link ratio")

raa <- triangle(utils::read.csv(validation("data", "raa.csv"), comment.char = "#"),
                "origin", "development", "value")
mask <- kept_links(raa, exclude = data.frame(kind = "origin", origin = 1981),
                   ldf = c("108" = 1.01), ldf_kind = "ldf")
stopifnot(sum(mask) == 36L, !any(mask[1, ]), !any(mask[, 9]))
