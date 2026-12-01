library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Reinsurer panels in JSON and on the P&L ledger (#1220): panel_to_json()
# and panel_from_json(), tower_to_json_with_panel() and
# tower_from_json_with_panel(), bit for bit on awkward floats and a driver,
# with and without a panel (a "panel": null reading as none), and the
# errors; and pnl_book(panel = ) booking its bad debt as Rust does since
# #1226: one reinsurance bad debt row on the consolidated face and a
# <cover> bad debt leg per placed cover on a walk or a peel, the legs
# summing to the row atom by atom, reconciled with the panel's expected
# credit loss and with apply_panel() on simulated years; and
# book_occurrence_ledger() and book_occurrence_peel() with a panel, what
# they take and what they refuse (a retro book on both).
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
expect_error_like(panel_from_json(sub('"format_version":1', '"format_version":3',
                                      panel_to_json(panel), fixed = TRUE)),
                  "version")
expect_error_like(panel_from_json(gsub('"reinsurer":"Re B"', '"reinsurer":"Re Z"',
                                       panel_to_json(panel), fixed = TRUE)), "Re Z")
expect_error_like(tower_from_json_with_panel("[1, 2"), "not a JSON document")
expect_error_like(tower_from_json_with_panel(sub("}$", ',"panel":3}', plain)),
                  "panel must be a JSON object")
expect_error_like(tower_to_json_with_panel(tw, "a panel"), "reinsurer_panel")
expect_error_like(panel_to_json(tw), "reinsurer_panel")


# A null panel in a document of format version 11 reads as none; a panel
# that is neither an object nor null is refused.
# The document with its panel object replaced by `value`, the object found
# by matching its braces.
with_panel_value <- function(text, value) {
  key <- '"panel":'
  start <- regexpr(key, text, fixed = TRUE) + nchar(key)
  chars <- strsplit(substring(text, start), "")[[1]]
  depth <- cumsum((chars == "{") - (chars == "}"))
  end <- start + which(depth == 0)[1] - 1
  paste0(substr(text, 1, start - 1), value, substring(text, end + 1))
}
with_null <- with_panel_value(tower_to_json_with_panel(tw, panel), "null")
stopifnot(grepl('"format_version":11', with_null, fixed = TRUE),
          grepl('"panel":null', with_null, fixed = TRUE),
          !grepl("Re A", with_null, fixed = TRUE))
both <- tower_from_json_with_panel(with_null)
stopifnot(is.null(both$panel), identical(tower_to_json(both$tower), plain))
for (value in c("3", '"panel"', "[1,2]", "true")) {
  other <- sub('"panel":null', paste0('"panel":', value), with_null, fixed = TRUE)
  expect_error_like(tower_from_json_with_panel(other), "panel must be a JSON object, or null for none")
}

# --- The P&L ledger -------------------------------------------------------

n <- 40
gross <- list(1 + 39 * (seq_len(n) - 0.5) / n + ((seq_len(n) - 1) %% 3) * 0.25, rep(1 / n, n))
covers <- c("5x5", "10x10")
# The covers a face books a bad debt leg for: a walk walks the tower's one
# stage as one cover named after its first layer, a peel peels each layer.
face_covers <- function(face) if (face == "walk") covers[1] else covers
placed_panel <- function(correlation = 0) {
  panel_line(reinsurer_panel(list(
    reinsurer("Re A", 0.04, 0.4, correlation = correlation),
    reinsurer("Re B", 0.1, 0.25, collateral = 1.5, correlation = correlation)
  )), c("Re A", "Re B", "Re A"), c("5x5", "5x5", "10x10"), c(0.6, 0.4, 1))
}
book <- function(panel = NULL, retro = NULL) {
  pnl_book("Book", 40, list(pnl_expense("premium", 0.1), pnl_expense("loss", 0.05)),
           retro = retro, panel = panel)
}
# The ledger's bad debt rows, in sheet order.
debt_rows <- function(l) grep(" bad debt$", ledger_sheet(l)$row, value = TRUE)
# The total bad debt, positive: the sum of the rows booked negative.
debt_mean <- function(l) {
  -sum(vapply(debt_rows(l), function(label) {
    row <- ledger_row(l, label)
    stopifnot(all(row@values <= 0))
    mean(row)
  }, double(1)))
}

# One reinsurance bad debt row on the consolidated face; on a walk or a
# peel a <cover> bad debt leg in each placed cover's own group (the walk's
# one stage, each layer on a peel). The same
# total on each, and the margin the plain one less the bad debt.
means <- vapply(faces, function(face) {
  got <- book_ledger(book(placed_panel(0.3)), gross, tw, face)
  without <- book_ledger(book(), gross, tw, face)
  if (face == "consolidated") {
    stopifnot(identical(debt_rows(got), bad_debt))
  } else {
    fc <- face_covers(face)
    stopifnot(setequal(debt_rows(got), paste(fc, "bad debt")),
              length(debt_rows(got)) == length(fc))
    l <- ledger_legs(got)
    stopifnot(identical(l$step[match(paste(fc, "bad debt"), l$label)], fc))
  }
  stopifnot(length(debt_rows(without)) == 0L)
  d <- debt_mean(got)
  stopifnot(d > 0, near(mean(ledger_result(got)), mean(ledger_result(without)) - d, 1e-12, 1e-12))
  d
}, double(1))
stopifnot(max(means) - min(means) <= 1e-12 * max(means))

# Atom by atom: each scenario column is the rows' values at the atoms where
# the result sits at a quantile, and there the legs of a walk or a peel sum
# to the consolidated row; and so on each atom alone.
for (rho in c(0, 0.3)) {
  b <- book(placed_panel(rho))
  con <- ledger_sheet(book_ledger(b, gross, tw, "consolidated"))
  ks <- grep("^k[0-9]+$", names(con), value = TRUE)
  stopifnot(length(ks) == 9L)
  want <- unlist(con[con$row == bad_debt, ks])
  for (face in faces[-1]) {
    s <- ledger_sheet(book_ledger(b, gross, tw, face))
    at <- s$row %in% paste(face_covers(face), "bad debt")
    stopifnot(sum(at) == length(face_covers(face)))
    near(colSums(s[at, ks, drop = FALSE]), want, 1e-12, 1e-12)
  }
  for (x in gross[[1]]) {
    one <- list(x, 1)
    want1 <- mean(ledger_row(book_ledger(b, one, tw, "consolidated"), bad_debt))
    for (face in faces[-1]) {
      l <- book_ledger(b, one, tw, face)
      near(sum(vapply(debt_rows(l), function(r) mean(ledger_row(l, r)), double(1))), want1,
           1e-12, 1e-14)
    }
  }
}

# Without the factor the bad debt's mean is sum (1 - R) p E[(E - C)^+], the
# exposure after collateral read from panel_by_reinsurer() on the atoms'
# years, on every face.
p0 <- placed_panel(0)
by <- panel_by_reinsurer(p0, apply_tower(tw, gross[[1]]), seed = 1)
want <- sum(vapply(p0@reinsurers, function(r) {
  (1 - r@recovery) * r@probability * mean(col(by, "exposure", r@name))
}, double(1)))
for (face in faces) stopifnot(near(debt_mean(book_ledger(book(p0), gross, tw, face)), want, 1e-12))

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
for (face in faces) {
  want <- book_ledger(book(placed_panel(0.3)), gross, tw, face)
  got <- book_ledger(book(both$panel), gross, both$tower, face)
  stopifnot(identical(debt_rows(got), debt_rows(want)))
  for (r in debt_rows(want)) {
    stopifnot(identical(ledger_row(got, r)@values, ledger_row(want, r)@values))
  }
  stopifnot(identical(mean(ledger_result(got)), mean(ledger_result(want))))
}

# The panels the ledger refuses, with the Rust errors.
expect_error_like(pnl_book("Book", 40, panel = "a panel"), "reinsurer_panel")
expect_error_like(book_ledger(book(placed_panel()), gross, NULL), "panel needs a tower")
expect_error_like(book_ledger(book(panel_driver(placed_panel(), seq_len(n))), gross, tw, "walk"),
                  "driver")
stray <- panel_line(placed_panel(), "Re B", "20x20", 1)
expect_error_like(book_ledger(book(stray), gross, tw, "walk"), "20x20")

# --- Occurrence covers ----------------------------------------------------

# Two excess occurrence layers, and two quota-share ones that each cede a
# fixed share of a claim.
excess <- reinsurance_tower(list(with_deposit_premium(xol_layer("O1", 5, 5), 1),
                                 with_deposit_premium(xol_layer("O2", 10, 10), 0.5)))
shares <- reinsurance_tower(list(with_deposit_premium(quota_share("O1", 0.3), 1),
                                 with_deposit_premium(quota_share("O2", 0.2), 0.5)))
# R writes s1 of O1 and s2 of O2; S, which never defaults, the rest.
tier_panel <- function(s1, s2, probability = 0.1, recovery = 0.4) {
  panel_line(reinsurer_panel(list(reinsurer("R", probability, recovery), reinsurer("S", 0, 0))),
             c("R", "R", "S", "S"), c("O1", "O2", "O1", "O2"), c(s1, s2, 1 - s1, 1 - s2))
}
probs <- c(0, 0.85^(1:30))
sev <- grid_distribution(1, probs / sum(probs))
freq <- poisson_count(2)
points <- 512
retro <- c(2, 1.1, 3, 60)

# The occurrence ledger takes a panel with the same line on every layer:
# the joint source carries the tier's total cession c, R writes half of
# each layer, so half of c, and its bad debt is p (1 - R) c / 2 at each
# atom.
joint <- list(c(10, 40), c(0, 20), c(0.5, 0.5))
even <- book(tier_panel(0.5, 0.5))
want <- 0.1 * (1 - 0.4) * 0.5 * (0.5 * 0 + 0.5 * 20)
con <- book_occurrence_ledger(even, joint, excess)
stopifnot(identical(debt_rows(con), bad_debt), near(debt_mean(con), want))
walk <- book_occurrence_ledger(even, joint, excess, face = "walk")
# The tier is one group, named after its first layer.
stopifnot(identical(debt_rows(walk), "O1 bad debt"), near(debt_mean(walk), want))
plain_walk <- book_occurrence_ledger(book(), joint, excess, face = "walk")
stopifnot(near(mean(ledger_result(walk)), mean(ledger_result(plain_walk)) - want),
          near(mean(ledger_result(con)), mean(ledger_result(walk))))
# Lines that differ across the tier are refused.
for (face in c("consolidated", "walk")) {
  expect_error_like(book_occurrence_ledger(book(tier_panel(0.5, 0.3)), joint, excess, face = face),
                    "same on every occurrence layer")
}
# A retro book buys no cover: refused, not booked without its retro.
expect_error_like(book_occurrence_ledger(book(tier_panel(0.5, 0.5), retro), joint, excess,
                                         face = "walk"),
                  "a retrospectively rated book buys no cover here")
expect_error_like(book_occurrence_ledger(book(retro = retro), joint, excess),
                  "a retrospectively rated book buys no cover here")

# The stitched peel books a bad debt that is a fixed multiple of each
# layer's recovery: beta = s p (1 - R) on quota-share occurrence layers.
lined <- tier_panel(0.6, 0.3, probability = 0.2)
without <- book_occurrence_peel(book(), freq, sev, shares, points = points)
for (face in c("peel-top-down", "peel-bottom-up")) {
  got <- book_occurrence_peel(book(lined), freq, sev, shares, face = face, points = points)
  stopifnot(ledger_is_stitched(got), setequal(debt_rows(got), c("O1 bad debt", "O2 bad debt")))
  debt <- 0
  for (k in 1:2) {
    beta <- c(0.6, 0.3)[k] * 0.2 * (1 - 0.4)
    rec <- mean(ledger_row(got, paste(c("O1", "O2")[k], "recovery")))
    leg <- mean(ledger_row(got, paste(c("O1", "O2")[k], "bad debt")))
    stopifnot(rec > 0, near(leg, -beta * rec, 1e-12, 1e-12))
    debt <- debt - leg
  }
  stopifnot(near(mean(ledger_result(got)), mean(ledger_result(without)) - debt, 1e-9))
}
# Even lines: the occurrence ledger over the joint source books the same
# mean.
even <- tier_panel(0.5, 0.5, probability = 0.2)
stitched <- debt_mean(book_occurrence_peel(book(even), freq, sev, shares, points = points))
joint <- occurrence_source(freq, sev, shares, c(points, points))
stopifnot(near(debt_mean(book_occurrence_ledger(book(even), joint, shares, face = "walk")),
               stitched, 1e-6))
# A line on an aggregate layer alone, behind an excess tier.
agg <- reinsurance_tower(list(with_deposit_premium(xol_layer("A", 15, 10), 1)))
on_a <- panel_line(reinsurer_panel(list(reinsurer("R", 0.2, 0.4))), "R", "A", 1)
got <- book_occurrence_peel(book(on_a), freq, sev, excess, agg, points = points)
rec <- mean(ledger_row(got, "A recovery"))
stopifnot(identical(debt_rows(got), "A bad debt"), rec > 0,
          near(mean(ledger_row(got, "A bad debt")), -0.2 * 0.6 * rec, 1e-12, 1e-12))

# What the stitched peel refuses, pointing to the occurrence ledger:
# collateral or a correlation, a line on an excess occurrence layer, and
# occurrence lines in front of an aggregate tower; and a retro book.
on_o1 <- function(collateral = 0, correlation = 0) {
  panel_line(reinsurer_panel(list(reinsurer("R", 0.2, 0.4, collateral = collateral,
                                            correlation = correlation))), "R", "O1", 1)
}
peel <- function(panel, tier, aggregate = NULL, retro = NULL) {
  book_occurrence_peel(book(panel, retro), freq, sev, tier, aggregate, points = points)
}
stopifnot(ledger_is_stitched(peel(on_o1(), shares)))
expect_error_like(peel(on_o1(collateral = 1), shares), "collateral or a correlation")
expect_error_like(peel(on_o1(correlation = 0.3), shares), "collateral or a correlation")
expect_error_like(peel(on_o1(), excess), "fixed share of each claim")
expect_error_like(peel(on_o1(), shares, agg), "running nets")
for (refused in list(quote(peel(on_o1(collateral = 1), shares)), quote(peel(on_o1(), excess)),
                     quote(peel(on_o1(), shares, agg)))) {
  expect_error_like(eval(refused), "occurrence_ledger")
}
expect_error_like(peel(on_o1(), shares, retro = retro),
                  "a retrospectively rated book buys no cover here")
