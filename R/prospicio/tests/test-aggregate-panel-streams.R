suppressMessages(library(prospicio))
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Distinct loss draws, with a shared reinsurer default stream (#1395).
tower <- reinsurance_tower(list(xol_layer("cat", 10, 5)))
panel <- panel_line(reinsurer_panel(list(reinsurer("r", 0.5, 0.1))), "r", "cat", 1)
loss <- function(key) apply_tower(tower, event_set_from_long(1:32, 6:37, 32, seed = key))
first <- from_json(to_json(apply_panel(panel, loss(17), seed = 99)))
other <- panel_by_reinsurer(panel, loss(55), seed = 99)
expect_error_like(join_predictive(list(first = first, other = other), "portfolio"), "reuses seed 99")

# Matching numbers on different stream blocks remain independent.
swapped <- apply_panel(panel, loss(99), seed = 17)
invisible(join_predictive(list(first = first, swapped = swapped), "portfolio"))
