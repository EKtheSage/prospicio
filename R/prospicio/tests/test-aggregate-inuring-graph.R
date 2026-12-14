library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

layers <- list(quota_share("X", 0.5), quota_share("A", 0.1),
               quota_share("Y", 0.25), quota_share("B", 0.1))
edges <- list(c("X", "A"), c("Y", "B"))
twr <- inuring_graph(layers, edges)
stopifnot(identical(twr@layer_names, c("X", "Y", "A", "B")),
          identical(twr@inures_to, edges),
          identical(twr@stages, c(1, 1, 2, 2)),
          is.null(reinsurance_tower(layers)@inures_to),
          length(inuring_graph(layers, list())@inures_to) == 0L)
back <- tower_from_json(tower_to_json(twr))
stopifnot(identical(back@inures_to, edges),
          identical(as.numeric(tower_ceded(back, 100)), c(50, 25, 5, 7.5)))
expect_error_like(inuring_graph(layers, list(c("X", "Y"), c("Y", "X"))), "cycle")
expect_error_like(inuring_graph(layers, list(c("X", "Z"))), "unknown")
expect_error_like(inuring_graph(layers, list("X")), "pairs")
expect_error_like(inuring_graph(layers, list(c(NA_character_, "X"))), "pairs")
