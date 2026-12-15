suppressMessages(library(prospicio))

record <- reserving_versions()
stopifnot(all(c("prospicio-reserving", "prospicio-core", "prospicio-prob") %in% names(record)),
          all(record == as.character(utils::packageVersion("prospicio"))))

source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))
d <- utils::read.csv(validation("data", "raa.csv"), comment.char = "#")
raa <- triangle(d, "origin", "development", "value")
actual <- provenance(odp_bootstrap(raa, n_sims = 20)@reserves)$versions
stopifnot(all(c("prospicio-reserving", "prospicio-prob") %in% actual$name),
          all(record[actual$name] == actual$value))
