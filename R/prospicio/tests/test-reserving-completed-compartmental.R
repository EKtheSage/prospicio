suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# completed() of a compartmental fit (reserving-v02.md decision 38 item 13,
# #1247): paid and the second response from the observed cells and the
# posterior predictive cells the fit keeps, alone and over segments, on
# company 337 workers' compensation with 1997 drawn from the population.

all <- utils::read.csv(file.path("validation", "data", "clrd_wkcomp_337.csv"),
                       comment.char = "#")
long <- all[all$origin + all$development %/% 12 - 1 <= 1996, ]
y1997 <- all[all$origin == 1997 & all$development == 12, ]
y1997$paid <- NA
y1997$incurred <- NA
long <- rbind(long, y1997)
lines <- function(names) {
  parts <- lapply(names, function(n) cbind(lob = n, long))
  triangle(do.call(rbind, parts), "origin", "development", c("paid", "incurred", "premium"),
           keys = "lob")
}
gm <- gesmann_morris_priors()
quick <- list(chains = 2, tune = 200, draws = 200, n_sims = 500, seed = 3)

one <- suppressWarnings(do.call(compartmental, c(list(lines("a"), "paid", "premium", gm,
                                                      incurred = "incurred"), quick)))
paid <- completed(one)
stopifnot(
  S7::S7_inherits(paid, completed_triangle),
  identical(paid@column, "paid"),
  identical(paid@development, as.integer(12 * 1:10)),
  identical(paid@levels, c(0.05, 0.5, 0.95)),
  paid@status["1988", "108"] == "observed",
  paid@status["1988", "120"] == "projected",
  paid@latest_position[10] == 1L,
  all(paid@status["1997", ] == "projected"),
  near(unname(paid@reserves), colMeans(draw_matrix(one@reserves)), rel = 1e-9)
)
os <- completed(one, response = "outstanding", levels = c(0.25, 0.75))
stopifnot(
  identical(os@column, "outstanding"),
  identical(os@levels, c(0.25, 0.75)),
  identical(completed(one, response = "second")@column, "outstanding")
)
expect_error_like(completed(one, response = "incurred"), "second response is outstanding")
expect_error_like(completed(one, response = "premium"), "none of")

fits <- suppressWarnings(do.call(compartmental_segments,
                                 c(list(lines(c("a", "b")), "paid", "premium", gm,
                                        incurred = "incurred"), quick)))
a <- completed(fits, lob = "a")
b <- completed(fits, response = "outstanding", lob = "b")
stopifnot(identical(a@column, "paid"), identical(b@column, "outstanding"),
          length(a@origins) == 10)
expect_error_like(completed(fits, lob = "c"), "")
