library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Reinsurer panels in JSON and on the P&L ledger (#1220): panel_to_json()
# and panel_from_json(), tower_to_json_with_panel() and
# tower_from_json_with_panel(), bit for bit on awkward floats and a driver,
# with and without a panel, and the errors; and pnl_book(panel = ) booking
# the reinsurance bad debt row on the consolidated, walk and peel faces,
# reconciled with the panel's expected credit loss and with apply_panel()
# on simulated years.
bad_debt <- "reinsurance bad debt"
faces <- c("consolidated", "walk", "peel-top-down", "peel-bottom-up")
col <- function(pd, ...) marginal(pd, list(...))@draws
# The bits of a double, so -0 and 0 differ and NaN would not pass.
bits <- function(x) writeBin(as.double(x), raw(), endian = "little")

# Floats whose shortest decimal form is long, or that sit at the edges of
# the doubles: they come back bit for bit or not at all.
awkward <- list(probability = 0.1 + 0.2, recovery = 1 / 3, collateral = 5e-324,
                correlation = 2 / 7)
driver <- c(0.1 + 0.2, 1e308, -2.5e-310, 1 / 3, -0)
awkward_panel <- function() {
  a <- reinsurer("Re A", awkward$probability, awkward$recovery,
                 collateral = awkward$collateral, correlation = awkward$correlation)
  b <- reinsurer("Re B", 1e-300, 0.4, collateral = 1 / 7)
  panel_line(reinsurer_panel(list(a, b)), c("Re A", "Re B", "Re A", "Re B"),
             c("5x5", "5x5", "10x10", "10x10"), c(1 / 3, 2 / 3, 0.1 + 0.7, 1 - (0.1 + 0.7)))
}
tower <- function() {
  reinsurance_tower(list(
    with_ceding_commission(with_deposit_premium(xol_layer("5x5", 5, 5), 2), 0.1),
    with_deposit_premium(xol_layer("10x10", 10, 10), 1)
  ))
}

# --- JSON ---------------------------------------------------------------

# A panel round-trips bit for bit, its reinsurers' fields included.
panel <- awkward_panel()
text <- panel_to_json(panel)
stopifnot(is.character(text), length(text) == 1L,
          grepl('"format":"risk_rs.panel"', text, fixed = TRUE),
          !grepl('"driver"', text, fixed = TRUE))
back <- panel_from_json(text)
stopifnot(S7::S7_inherits(back, reinsurer_panel), identical(panel_to_json(back), text))
got <- back@reinsurers[[1]]
stopifnot(identical(bits(got@probability), bits(awkward$probability)),
          identical(bits(got@recovery), bits(awkward$recovery)),
          identical(bits(got@collateral), bits(awkward$collateral)),
          identical(bits(got@correlation), bits(awkward$correlation)),
          identical(back@reinsurer_names, c("Re A", "Re B")))

# A driver round-trips bit for bit, alone and inside a tower's document.
driven <- panel_driver(awkward_panel(), driver)
dtext <- panel_to_json(driven)
stopifnot(grepl('"driver"', dtext, fixed = TRUE),
          identical(panel_to_json(panel_from_json(dtext)), dtext))
both <- tower_from_json_with_panel(tower_to_json_with_panel(tower(), driven))
stopifnot(identical(panel_to_json(both$panel), dtext))

# The panel read back applies identically.
years <- apply_tower(tower(), c(3, 8, 12, 17, 26, 40))
a <- apply_panel(panel, years, seed = 11)
b <- apply_panel(back, years, seed = 11)
stopifnot(identical(draw_matrix(a), draw_matrix(b)))

# A tower with its panel: format version 11, both read back, the plain
# reader takes the tower alone, and writing the pair again is the same.
tw <- tower()
text <- tower_to_json_with_panel(tw, panel)
stopifnot(grepl('"format_version":11', text, fixed = TRUE),
          grepl('"panel":{', text, fixed = TRUE))
both <- tower_from_json_with_panel(text)
stopifnot(identical(names(both), c("tower", "panel")),
          S7::S7_inherits(both$tower, reinsurance_tower),
          identical(tower_to_json(both$tower), tower_to_json(tw)),
          identical(panel_to_json(both$panel), panel_to_json(panel)),
          identical(tower_to_json(tower_from_json(text)), tower_to_json(tw)),
          identical(tower_to_json_with_panel(both$tower, both$panel), text))

# A tower without a panel reads back with a NULL panel, and so does a null
# panel key.
plain <- tower_to_json(tw)
stopifnot(!grepl('"panel"', plain, fixed = TRUE),
          !grepl('"format_version":11', plain, fixed = TRUE))
both <- tower_from_json_with_panel(plain)
stopifnot(is.null(both$panel), identical(tower_to_json(both$tower), plain),
          identical(names(both), c("tower", "panel")))
null_panel <- sub("}$", ',"panel":null}', plain)
stopifnot(is.null(tower_from_json_with_panel(null_panel)$panel))

# Malformed documents are refused with the Rust errors.
expect_error_like(panel_from_json("{not json"), "not a JSON document")
expect_error_like(panel_from_json(plain), "not a panel document")
expect_error_like(panel_from_json(sub('"format_version":1', '"format_version":2',
                                      panel_to_json(panel), fixed = TRUE)),
                  "version")
expect_error_like(panel_from_json(gsub('"reinsurer":"Re B"', '"reinsurer":"Re Z"',
                                       panel_to_json(panel), fixed = TRUE)), "Re Z")
expect_error_like(tower_from_json_with_panel("[1, 2"), "not a JSON document")
expect_error_like(tower_from_json_with_panel(sub("}$", ',"panel":3}', plain)),
                  "panel must be a JSON object")
expect_error_like(tower_to_json_with_panel(tw, "a panel"), "reinsurer_panel")
expect_error_like(panel_to_json(tw), "reinsurer_panel")

# --- The P&L ledger -------------------------------------------------------

n <- 40
gross <- list(1 + 39 * (seq_len(n) - 0.5) / n + ((seq_len(n) - 1) %% 3) * 0.25, rep(1 / n, n))
placed_panel <- function(correlation = 0) {
  panel_line(reinsurer_panel(list(
    reinsurer("Re A", 0.04, 0.4, correlation = correlation),
    reinsurer("Re B", 0.1, 0.25, collateral = 1.5, correlation = correlation)
  )), c("Re A", "Re B", "Re A"), c("5x5", "5x5", "10x10"), c(0.6, 0.4, 1))
}
book <- function(panel = NULL) {
  pnl_book("Book", 40, list(pnl_expense("premium", 0.1), pnl_expense("loss", 0.05)),
           panel = panel)
}
debt_mean <- function(l) {
  row <- ledger_row(l, bad_debt)
  stopifnot(all(row@values <= 0))
  -mean(row)
}

# Every face books the bad debt, the same on each; the margin is the plain
# one less the bad debt.
means <- vapply(faces, function(face) {
  got <- book_ledger(book(placed_panel(0.3)), gross, tw, face)
  without <- book_ledger(book(), gross, tw, face)
  stopifnot(bad_debt %in% ledger_sheet(got)$label,
            !(bad_debt %in% ledger_sheet(without)$label))
  d <- debt_mean(got)
  stopifnot(d > 0, near(mean(ledger_result(got)), mean(ledger_result(without)) - d, 1e-12, 1e-12))
  d
}, double(1))
stopifnot(max(means) - min(means) <= 1e-12 * max(means))

# Without the factor the row's mean is sum (1 - R) p E[(E - C)^+], the
# exposure after collateral read from panel_by_reinsurer() on the atoms'
# years.
p0 <- placed_panel(0)
by <- panel_by_reinsurer(p0, apply_tower(tw, gross[[1]]), seed = 1)
want <- sum(vapply(p0@reinsurers, function(r) {
  (1 - r@recovery) * r@probability * mean(col(by, "exposure", r@name))
}, double(1)))
stopifnot(near(debt_mean(book_ledger(book(p0), gross, tw, "walk")), want, 1e-12))

# apply_panel() on many simulated years drawn evenly from the atoms: its
# mean credit loss is the row's mean within a few standard errors.
for (rho in c(0, 0.3)) {
  pnl <- placed_panel(rho)
  after <- apply_panel(pnl, apply_tower(tw, rep(gross[[1]], 4000)), seed = 2026)
  total <- col(after, "credit_loss", "5x5") + col(after, "credit_loss", "10x10")
  se <- sd(total) / sqrt(length(total))
  got <- debt_mean(book_ledger(book(pnl), gross, tw, "consolidated"))
  stopifnot(abs(mean(total) - got) <= 4 * se)
}

# A panel read back from the tower's document books the same bad debt.
both <- tower_from_json_with_panel(tower_to_json_with_panel(tw, placed_panel(0.3)))
want <- book_ledger(book(placed_panel(0.3)), gross, tw, "walk")
got <- book_ledger(book(both$panel), gross, both$tower, "walk")
stopifnot(identical(ledger_row(got, bad_debt)@values, ledger_row(want, bad_debt)@values),
          identical(mean(ledger_result(got)), mean(ledger_result(want))))

# The panels the ledger refuses, with the Rust errors.
expect_error_like(pnl_book("Book", 40, panel = "a panel"), "reinsurer_panel")
expect_error_like(book_ledger(book(placed_panel()), gross, NULL), "panel needs a tower")
expect_error_like(book_ledger(book(panel_driver(placed_panel(), seq_len(n))), gross, tw, "walk"),
                  "driver")
stray <- panel_line(placed_panel(), "Re B", "20x20", 1)
stopifnot(inherits(try(book_ledger(book(stray), gross, tw, "walk"), silent = TRUE), "try-error"))
occ <- reinsurance_tower(list(with_deposit_premium(xol_layer("occ 2 xs 2", 2, 2), 2)))
joint <- list(c(1, 3, 6), c(0, 1, 2), c(0.5, 0.3, 0.2))
expect_error_like(book_occurrence_ledger(book(placed_panel()), joint, occ), "occurrence")
sev <- grid_distribution(1, c(0, 0.4, 0.3, 0, 0.2, 0, 0.1))
expect_error_like(book_occurrence_peel(book(placed_panel()), poisson_count(2), sev, occ, points = 64),
                  "occurrence peel")
