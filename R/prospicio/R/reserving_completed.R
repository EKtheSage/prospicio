#' @include reserving.R odp_glm.R reserving_apc.R reserving_counts.R
NULL

#' The completed triangle of a fit
#'
#' The observed cumulative cells of a triangle column and, after each
#' origin's latest age, the cells the fit projects, each row ending at the
#' fit's ultimate (design note `docs/design/reserving-v02.md`, decision 38).
#' Python's `fit.completed(triangle, column)`.
#'
#' The chain ladder and Mack fill a projected cell with
#' `latest * cdf(latest age) / cdf(age)`. The expected-loss methods
#' ([expected_loss()], [bornhuetter_ferguson()], [benktander()],
#' [cape_cod()]) let their reserve emerge by the same pattern, so a
#' Bornhuetter-Ferguson cell is
#' `latest + expected loss * (1/cdf(age) - 1/cdf(latest age))`; an origin
#' with no development left keeps its latest value. With a tail the grid
#' has one more age, one development period past the oldest, where every
#' row is at its ultimate. A cell the triangle does not observe at or
#' before an origin's latest age stays missing. A [mack_fit] also gives each
#' projected cell its Mack standard error (`prediction_error`): the
#' recursions of its `standard_error` stopped at the cell's age, so each
#' row's last cell carries the origin's standard error; it has no
#' percentiles ([mack_bootstrap()] gives those).
#'
#' A [clark_fit] ([clark_ldf()], [clark_cape_cod()]) lets each reserve
#' emerge by its growth curve, `latest + reserve * (G(age) - G(l)) /
#' (G(max) - G(l))` from the latest age `l` to its `max_age` (infinity by
#' default), so a Clark LDF cell is `latest * G(age) / G(l)`; unless
#' `max_age` is the triangle's last age the grid has one more age, one
#' development period past the oldest, holding the ultimate. Each projected
#' cell carries its standard error (`prediction_error`), the process and
#' delta-method parameter error of the emergence up to it, the last cell's
#' the origin's `standard_error`.
#'
#' A [munich_fit] ([munich_chain_ladder()]) completes paid (`response =
#' "paid"`, the default) or incurred (`response = "incurred"`) by the
#' Munich projection, both columns developed together step by step with
#' each factor corrected by the ratio's residual, each row ending at the
#' Munich ultimate; `column` is the response's column, its name by default.
#' With a tail on either column the grid has one more age. No standard
#' error per cell: the method gives none. Its bootstrap, a
#' [munich_bootstrap_fit] ([munich_bootstrap()]), completes paid or incurred
#' (`response`) as the bootstraps below, each projected cell the mean of its
#' simulated value with its standard deviation and percentiles, each row
#' ending at the latest plus the mean simulated reserve.
#'
#' From [odp_bootstrap()], [mack_bootstrap()], [bayes_odp()] (and
#' [bayes_odp_segments()]), [bayes_bf()], [bayes_bf_normalised()],
#' [bayes_hierarchical_bf()] or [meyers()] (and [meyers_segments()]), a
#' projected cell is the
#' mean of its simulated cumulative value, with its standard deviation
#' (`std_dev`) and its percentiles at `levels` (`percentiles`), a percentile
#' being the smallest simulated value with at least that share of the
#' simulations at or below it. The fit keeps them at its `cell_levels` (5%,
#' 50% and 95% by default) without the draws; other levels need the cells
#' (`cells = TRUE`), and a fit with neither has nothing to read them from.
#'
#' Over segments, name the segment by key in `...` (`lob = "a"`), as in
#' `segment()`, and give the whole triangle (or that segment's,
#' [subset()][subset.triangle]); a fit of one segment needs no key.
#' `completed_frame()` gives every segment's cells in one data frame, the
#' key columns first, then `as.data.frame()`'s columns, segment after
#' segment; on a fit of one segment it is `as.data.frame(completed(...))`.
#' This holds for the chain ladder, Mack, Clark, Munich, the expected-loss
#' methods, both bootstraps, [bayes_odp_segments()], [meyers_segments()]
#' and [compartmental_fits].
#'
#' A [chain_ladder_fit], [expected_loss_fit] or [cape_cod_fit] fitted to a
#' [latest_valuation] takes that latest valuation as `triangle`: its rows
#' run over the fit's grid (the latest values' ages and the pattern's
#' together), each origin's latest value the only observed cell, the cells
#' before it missing, and the cells after it projected as from a triangle;
#' the column is named `latest`. A [hierarchical_bf_fit] gives one program's triangle:
#' give that program's triangle, or the fit's own (a triangle or a named
#' list, as [bayes_hierarchical_bf()] takes) with `program` its label. Its
#' rows run to the fit's last age, past a thin program's own ages. Meyers'
#' models draw only each origin's ultimate, so a simulation's cells spread
#' its reserve along the pattern of its posterior draw.
#'
#' An [odp_glm_fit] or [apc_glm_fit] fills each projected cell with its
#' latest value plus the fitted future increments and gives each projected
#' cell its analytic prediction error (`prediction_error`: the delta
#' method's parameter error and the process error of the cumulative value,
#' the last cell's the reserve's). With `levels` or `n_sims` (in `...`; 10,000
#' when only `levels` is given), each projected cell is the mean of that
#' many simulations of [predict_distribution()] with `seed`, with its
#' standard deviation and percentiles; the draws are not kept.
#'
#' A [disposal_fit] ([disposal_method()]) and a [case_outstanding_fit]
#' ([case_outstanding()]) keep the completed triangles of the triangle they
#' were fitted on, so they need no triangle: `response` is `"paid"` (the
#' default), and `"counts"` for the disposal method's closed counts or
#' `"incurred"` for case outstanding development's incurred claims (the
#' projected paid plus the projected case outstanding). Each projected cell
#' is the method's own cumulative projection, and the method's step to
#' ultimate is one more age, one development period past the oldest,
#' holding the ultimate (the ultimate count for counts). They have no
#' standard error. Frequency-severity projects ultimates only and has no
#' completed triangle.
#'
#' A [paid_incurred_fit] ([paid_incurred_chain()]) completes the paid
#' triangle, or with `response = "incurred"` the incurred one: give the
#' triangle and the column (by default the response's name). Each future
#' cell is its posterior mean given the origin's latest paid and latest
#' incurred value, the last the fit's `ultimate`, with the square root of
#' its mean squared error of prediction (`prediction_error`), the last
#' cell's the origin's `std_err`; the oldest origin is settled.
#'
#' A [compartmental_fit] (and [compartmental_fits]) keeps its observed cells
#' and every posterior predictive draw, so it needs no triangle and reads
#' any `levels`: `response` is `"paid"` (the default) or the second response
#' as fitted (`"outstanding"`, or `"incurred"`; `"second"` names either),
#' its rows run to the square's last age, and an origin with no observed
#' cell is projected from its first age (`latest_position` 1, its reserve
#' its last value). Over segments, name the segment by key in `...`, as in
#' `segment()`.
#'
#' @param fit A [chain_ladder_fit], [mack_fit], [clark_fit], [munich_fit], [munich_bootstrap_fit], [paid_incurred_fit], [expected_loss_fit],
#'   [cape_cod_fit], [odp_bootstrap_fit], [mack_bootstrap_fit],
#'   [bayes_odp_fit], [bayes_odp_fits], [bayes_bf_fit],
#'   [bayes_bf_normalised_fit], [hierarchical_bf_fit], [meyers_fit],
#'   [meyers_fits], [odp_glm_fit], [apc_glm_fit], [compartmental_fit],
#'   [compartmental_fits], [disposal_fit] or [case_outstanding_fit].
#' @param triangle The [triangle] the fit was made on, or the
#'   [latest_valuation] a chain ladder or expected-loss method was fitted
#'   to; not needed for a compartmental, disposal or case outstanding fit.
#' @param column The column the fit was made on; by default the triangle's
#'   only column.
#' @param levels For a bootstrap or a Bayesian model: percentile levels, each in `[0, 1]`; by
#'   default the fit's `cell_levels` (`c(0.05, 0.5, 0.95)` from cells kept
#'   without them).
#' @param ... For a [hierarchical_bf_fit], `program`: the program's label.
#'   For a [munich_fit], [munich_bootstrap_fit] or [paid_incurred_fit], `response` (`"paid"` or
#'   `"incurred"`). For a
#'   disposal or case outstanding fit, `response`. For a
#'   compartmental fit, `response`. Over segments the segment's key values
#'   (`lob = "A"`). For an [odp_glm_fit] or [apc_glm_fit], `n_sims` and
#'   `seed`. Otherwise unused.
#' @returns A `completed_triangle` with the properties `column`, `origins`,
#'   `development` (months), `has_tail_age`, `latest_position` (from 1),
#'   `values` and `incremental` (origin x development matrices, `NA` where
#'   missing), `status` (a character matrix: `"observed"`, `"projected"` or
#'   `"missing"`), `ultimate`, `reserves`, and from a bootstrap `levels`,
#'   `n_sims`, `std_dev` (a matrix, `NA` off the projected cells) and
#'   `percentiles` (an origin x development x level array), `NULL` from a
#'   point estimate, and from Mack, Clark or an ODP or APC GLM `prediction_error` (a
#'   matrix, `NA` off the projected cells), `NULL` from the others.
#'   `as.data.frame()` gives one row per cell with a value: `origin`,
#'   `development`, `value`, `incremental`, `projected` (1 or 0), from Mack, Clark or a GLM
#'   `rmsep`, and from a bootstrap `std_dev` and one column per level
#'   (`q05`, `q50`, `q95`), `NA` on observed rows. `completed_frame()`
#'   returns that data frame for every segment, with the key columns first.
#' @examples
#' tri <- triangle(data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
#'                            paid = c(100, 150, 200)), "year", "age", "paid")
#' full <- completed(chain_ladder(tri), tri)
#' full@values
#' full@status
#' @export
completed <- S7::new_generic("completed", "fit",
                             function(fit, triangle, column = NULL, levels = NULL, ...) {
  S7::S7_dispatch()
})

#' @rdname completed
#' @param ptr Internal: an existing object to wrap.
#' @export
completed_triangle <- S7::new_class(
  "completed_triangle",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("CompletedTriangle"),
    column = S7::new_property(S7::class_character, getter = function(self) self@ptr$column()),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    development = S7::new_property(S7::class_integer,
                                   getter = function(self) self@ptr$development()),
    has_tail_age = S7::new_property(S7::class_logical,
                                    getter = function(self) self@ptr$has_tail_age()),
    latest_position = S7::new_property(S7::class_integer,
                                       getter = function(self) self@ptr$latest_position()),
    values = S7::new_property(S7::class_double,
                              getter = function(self) completed_matrix(self, self@ptr$values())),
    incremental = S7::new_property(S7::class_double, getter = function(self) {
      completed_matrix(self, self@ptr$incremental())
    }),
    status = S7::new_property(S7::class_character,
                              getter = function(self) completed_matrix(self, self@ptr$status())),
    ultimate = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$ultimate(), self@origins)
    }),
    reserves = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$reserves(), self@origins)
    }),
    levels = S7::new_property(NULL | S7::class_double, getter = function(self) self@ptr$levels()),
    n_sims = S7::new_property(NULL | S7::class_integer, getter = function(self) self@ptr$n_sims()),
    std_dev = S7::new_property(NULL | S7::class_double, getter = function(self) {
      sd <- self@ptr$std_dev()
      if (is.null(sd)) NULL else completed_matrix(self, sd)
    }),
    prediction_error = S7::new_property(NULL | S7::class_double, getter = function(self) {
      e <- self@ptr$prediction_error()
      if (is.null(e)) NULL else completed_matrix(self, e)
    }),
    percentiles = S7::new_property(NULL | S7::class_double, getter = function(self) {
      p <- self@ptr$percentiles()
      if (is.null(p)) return(NULL)
      levels <- self@levels
      # Rust gives level fastest, then development, then origin.
      a <- array(p, dim = c(length(levels), length(self@development), length(self@origins)),
                 dimnames = list(level = completed_level_names(levels),
                                 development = as.character(self@development),
                                 origin = self@origins))
      a <- aperm(a, c(3, 2, 1))
      a[is.nan(a)] <- NA_real_
      a
    })
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

# A row-major origin x development vector of a completed triangle as a
# matrix with dimnames; NaN becomes NA.
completed_matrix <- function(x, flat) {
  m <- matrix(flat, nrow = length(x@origins), byrow = TRUE,
              dimnames = list(origin = x@origins, development = as.character(x@development)))
  if (is.double(m)) m[is.nan(m)] <- NA_real_
  m
}

# The long table's names of percentile levels (q05, q50, q95, q99.5).
completed_level_names <- function(levels) {
  percent <- sub("\\.?0+$", "", sprintf("%.6f", levels * 100))
  whole <- nchar(sub("\\..*$", "", percent))
  paste0("q", strrep("0", pmax(0, 2 - whole)), percent)
}

# The fit's segment named by the key values in `...` (lob = "a"), or the
# fit itself without them.
completed_segment <- function(fit, ...) {
  if (...length()) segment(fit, ...) else fit
}

# Every segment's completed triangles of a point estimate (a
# CompletedTriangles pointer): from `triangle`, or with `diagonal` from a
# latest valuation; unless `all`, of a fit of one segment.
completed_point_all <- function(rust, diagonal, fit, triangle, column, all) {
  if (is_latest_valuation(triangle)) {
    if (is.null(diagonal)) {
      stop("a completed triangle of a latest valuation is the chain ladder's or an ",
           "expected-loss method's fitted to it", call. = FALSE)
    }
    return(reserving_result(diagonal(fit@ptr, triangle@ptr, all)))
  }
  column <- fit_column(triangle, column)
  reserving_result(rust(fit@ptr, triangle@ptr, column, all))
}

completed_point <- function(rust, diagonal = NULL) {
  function(fit, triangle, column = NULL, levels = NULL, ...) {
    if (!is.null(levels)) {
      stop("`levels` is for a bootstrap's completed triangle; a point estimate has none",
           call. = FALSE)
    }
    fit <- completed_segment(fit, ...)
    all <- completed_point_all(rust, diagonal, fit, triangle, column, FALSE)
    completed_triangle(ptr = all$get(1L))
  }
}

completed_point_frame <- function(rust, diagonal = NULL) {
  function(fit, triangle, column = NULL, levels = NULL, ...) {
    if (!is.null(levels)) {
      stop("`levels` is for a bootstrap's completed triangle; a point estimate has none",
           call. = FALSE)
    }
    all <- completed_point_all(rust, diagonal, fit, triangle, column, TRUE)
    fit_table_frame(all$long_table())
  }
}

completed_bootstrap <- function(rust) {
  function(fit, triangle, column = NULL, levels = NULL, ...) {
    column <- fit_column(triangle, column)
    levels <- if (is.null(levels)) double() else as.double(levels)
    completed_triangle(ptr = reserving_result(rust(fit@ptr, triangle@ptr, column, levels)))
  }
}

# A simulation over segments (the bootstraps, bayes_odp_segments(),
# meyers_segments()): every segment's completed triangles, unless `all` of
# a fit of one segment.
completed_simulated_all <- function(rust, fit, triangle, column, levels, all) {
  column <- fit_column(triangle, column)
  levels <- if (is.null(levels)) double() else as.double(levels)
  reserving_result(rust(fit@ptr, triangle@ptr, column, levels, all))
}

completed_simulated <- function(rust) {
  function(fit, triangle, column = NULL, levels = NULL, ...) {
    fit <- completed_segment(fit, ...)
    all <- completed_simulated_all(rust, fit, triangle, column, levels, FALSE)
    completed_triangle(ptr = all$get(1L))
  }
}

completed_simulated_frame <- function(rust) {
  function(fit, triangle, column = NULL, levels = NULL, ...) {
    all <- completed_simulated_all(rust, fit, triangle, column, levels, TRUE)
    fit_table_frame(all$long_table())
  }
}

S7::method(completed, chain_ladder_fit) <-
  completed_point(completed_chain_ladder_rust, completed_diagonal_chain_ladder_rust)
S7::method(completed, mack_fit) <- completed_point(completed_mack_rust)
S7::method(completed, paid_incurred_fit) <- function(fit, triangle, column = NULL, levels = NULL,
                                                     response = "paid", ...) {
  response <- match.arg(response, c("paid", "incurred"))
  if (is.null(column)) column <- response
  completed_triangle(ptr = reserving_result(
    completed_paid_incurred_rust(fit@ptr, triangle@ptr, as.character(column), response)))
}
S7::method(completed, clark_fit) <- completed_point(completed_clark_rust)

completed_munich_all <- function(fit, triangle, column, response, all) {
  response <- match.arg(response, c("paid", "incurred"))
  if (is.null(column)) column <- response
  reserving_result(
    completed_munich_rust(fit@ptr, triangle@ptr, as.character(column), response, all))
}

S7::method(completed, munich_fit) <- function(fit, triangle, column = NULL, levels = NULL,
                                              response = "paid", ...) {
  fit <- completed_segment(fit, ...)
  completed_triangle(ptr = completed_munich_all(fit, triangle, column, response, FALSE)$get(1L))
}
S7::method(completed, munich_bootstrap_fit) <- function(fit, triangle, column = NULL,
                                                        levels = NULL, response = "paid", ...) {
  response <- match.arg(response, c("paid", "incurred"))
  if (is.null(column)) column <- response
  levels <- if (is.null(levels)) double() else as.double(levels)
  completed_triangle(ptr = reserving_result(
    fit@ptr$completed(triangle@ptr, as.character(column), levels, response)))
}
S7::method(completed, expected_loss_fit) <-
  completed_point(completed_expected_loss_rust, completed_diagonal_expected_loss_rust)
S7::method(completed, cape_cod_fit) <-
  completed_point(completed_cape_cod_rust, completed_diagonal_cape_cod_rust)
S7::method(completed, odp_bootstrap_fit) <- completed_simulated(completed_odp_bootstrap_rust)
S7::method(completed, mack_bootstrap_fit) <- completed_simulated(completed_mack_bootstrap_rust)
S7::method(completed, bayes_odp_fit) <- completed_bootstrap(completed_bayes_odp_rust)
S7::method(completed, bayes_odp_fits) <- completed_simulated(completed_bayes_odp_segments_rust)
S7::method(completed, bayes_bf_fit) <- completed_bootstrap(completed_bayes_bf_rust)
S7::method(completed, bayes_bf_normalised_fit) <-
  completed_bootstrap(completed_bayes_bf_normalised_rust)

S7::method(completed, meyers_fit) <- completed_bootstrap(completed_meyers_rust)
S7::method(completed, meyers_fits) <- completed_simulated(completed_meyers_segments_rust)
S7::method(completed, hierarchical_bf_fit) <- function(fit, triangle, column = NULL,
                                                       levels = NULL, program = NULL, ...) {
  if (is.list(triangle) && !S7::S7_inherits(triangle)) {
    triangle <- stack_programs(triangle, column)
  }
  column <- fit_column(triangle, column)
  levels <- if (is.null(levels)) double() else as.double(levels)
  program <- if (is.null(program)) NULL else as.character(program)
  completed_triangle(ptr = reserving_result(
    completed_hierarchical_bf_rust(fit@ptr, triangle@ptr, column, program, levels)))
}

completed_glm <- function(fit, triangle, column, levels, n_sims, seed) {
  column <- fit_column(triangle, column)
  simulate <- !is.null(levels) || !is.null(n_sims)
  levels <- if (is.null(levels)) double() else as.double(levels)
  n_sims <- if (is.null(n_sims)) 10000 else as.double(n_sims)
  completed_triangle(ptr = reserving_result(completed_odp_glm_rust(
    fit@ptr, triangle@ptr, column, simulate, levels, n_sims, as.double(seed))))
}

S7::method(completed, odp_glm_fit) <- function(fit, triangle, column = NULL, levels = NULL,
                                               n_sims = NULL, seed = 0, ...) {
  completed_glm(fit, triangle, column, levels, n_sims, seed)
}

S7::method(completed, apc_glm_fit) <- function(fit, triangle, column = NULL, levels = NULL,
                                               n_sims = NULL, seed = 0, ...) {
  completed_glm(fit@odp_fit, triangle, column, levels, n_sims, seed)
}

S7::method(completed, disposal_fit) <- function(fit, triangle, column = NULL, levels = NULL,
                                                response = "paid", ...) {
  response <- match.arg(response, c("paid", "counts"))
  completed_triangle(ptr = if (response == "paid") fit@completed_paid else fit@completed_counts)
}

S7::method(completed, case_outstanding_fit) <- function(fit, triangle, column = NULL,
                                                        levels = NULL, response = "paid", ...) {
  response <- match.arg(response, c("paid", "incurred"))
  completed_triangle(ptr = if (response == "paid") fit@completed_paid else fit@completed_incurred)
}

S7::method(completed, compartmental_fit) <- function(fit, triangle, column = NULL, levels = NULL,
                                                     response = "paid", ...) {
  levels <- if (is.null(levels)) double() else as.double(levels)
  completed_triangle(ptr = reserving_result(
    completed_compartmental_rust(fit@ptr, as.character(response), levels)))
}

S7::method(completed, compartmental_fits) <- function(fit, triangle, column = NULL, levels = NULL,
                                                      response = "paid", ...) {
  conditions <- list(...)
  keys <- names(conditions)
  if (length(conditions) && (is.null(keys) || any(keys == ""))) {
    stop("the segment's conditions must be named by key, as in lob = \"auto\"", call. = FALSE)
  }
  values <- vapply(conditions, as.character, "", USE.NAMES = FALSE)
  levels <- if (is.null(levels)) double() else as.double(levels)
  completed_triangle(ptr = reserving_result(completed_compartmental_segments_rust(
    fit@ptr, as.character(keys), values, as.character(response), levels)))
}

#' @rdname completed
#' @export
completed_frame <- S7::new_generic("completed_frame", "fit",
                                   function(fit, triangle, column = NULL, levels = NULL, ...) {
  S7::S7_dispatch()
})

S7::method(completed_frame, chain_ladder_fit) <-
  completed_point_frame(completed_chain_ladder_rust, completed_diagonal_chain_ladder_rust)
S7::method(completed_frame, mack_fit) <- completed_point_frame(completed_mack_rust)
S7::method(completed_frame, clark_fit) <- completed_point_frame(completed_clark_rust)
S7::method(completed_frame, expected_loss_fit) <-
  completed_point_frame(completed_expected_loss_rust, completed_diagonal_expected_loss_rust)
S7::method(completed_frame, cape_cod_fit) <-
  completed_point_frame(completed_cape_cod_rust, completed_diagonal_cape_cod_rust)
S7::method(completed_frame, munich_fit) <- function(fit, triangle, column = NULL, levels = NULL,
                                                    response = "paid", ...) {
  fit_table_frame(completed_munich_all(fit, triangle, column, response, TRUE)$long_table())
}
S7::method(completed_frame, odp_bootstrap_fit) <-
  completed_simulated_frame(completed_odp_bootstrap_rust)
S7::method(completed_frame, mack_bootstrap_fit) <-
  completed_simulated_frame(completed_mack_bootstrap_rust)
S7::method(completed_frame, bayes_odp_fits) <-
  completed_simulated_frame(completed_bayes_odp_segments_rust)
S7::method(completed_frame, meyers_fits) <- completed_simulated_frame(completed_meyers_segments_rust)
S7::method(completed_frame, compartmental_fits) <- function(fit, triangle, column = NULL,
                                                            levels = NULL, response = "paid", ...) {
  levels <- if (is.null(levels)) double() else as.double(levels)
  fit_table_frame(reserving_result(
    completed_compartmental_all_rust(fit@ptr, as.character(response), levels))$long_table())
}
# A fit of one segment: its completed triangle's long table.
S7::method(completed_frame, S7::class_any) <- function(fit, triangle, column = NULL,
                                                       levels = NULL, ...) {
  as.data.frame(completed(fit, triangle, column, levels, ...))
}

S7::method(as.data.frame, completed_triangle) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}

S7::method(format, completed_triangle) <- function(x, max_rows = 20, max_cols = 12, ...) {
  strsplit(x@ptr$text(as.integer(max_rows), as.integer(max_cols)), "\n", fixed = TRUE)[[1]]
}

S7::method(print, completed_triangle) <- function(x, ...) {
  cat(format(x, ...), sep = "\n")
  invisible(x)
}

#' The outcome of a new diagonal: actual less expected and the claims development result
#'
#' What a reserving roll-forward reports per origin when new diagonals come
#' in, from the opening fit's [completed()] triangle and the closing
#' (refitted) one: the increment the opening fit expected, the increment
#' that came, actual less expected, the opening and closing ultimates and
#' the claims development result (`docs/design/reserving-v02.md`, decision
#' 41).
#'
#' Origins are matched by period and cells by age. Each opening origin's
#' increment runs from its opening latest age to its latest age in the
#' closing triangle; the expected increment is the opening completed
#' triangle's cell there less the opening latest value, so a method with
#' its own ultimate (Bornhuetter-Ferguson) expects its reserve to emerge by
#' its pattern. Past the opening triangle's oldest age the opening ultimate
#' is expected: 0 without a tail, the whole tail with one, in the one step.
#' An origin the closing triangle observes at no later age (the oldest one
#' when the closing triangle adds no age) has no actual: `actual` and
#' `actual_less_expected` are `NA` there and the totals of actual and
#' expected leave it out. An origin the closing triangle adds has no
#' opening ultimate and is left out.
#'
#' Signs: `actual_less_expected = actual - expected`, positive when more
#' came than expected (adverse); `cdr = opening_ultimate -
#' closing_ultimate`, negative when the ultimate rose (adverse).
#'
#' @param opening The completed triangle of the opening fit.
#' @param closing The completed triangle of a fit of the same measure on the
#'   triangle valued later.
#' @returns A `diagonal_outcome` with the properties `column`, `origins`,
#'   `opening_age` and `closing_age` (months), and per origin (named by
#'   origin) `opening_latest`, `expected`, `actual`, `actual_less_expected`,
#'   `opening_ultimate`, `closing_ultimate` and `cdr`, and `totals` (a named
#'   vector: `expected`, `actual`, `actual_less_expected`,
#'   `opening_ultimate`, `closing_ultimate`, `cdr`). `as.data.frame()` gives
#'   one row per origin.
#' @examples
#' before <- triangle(data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
#'                               paid = c(100, 150, 200)), "year", "age", "paid")
#' after <- triangle(data.frame(year = c(2020, 2020, 2021, 2021, 2022),
#'                              age = c(12, 24, 12, 24, 12),
#'                              paid = c(100, 150, 200, 280, 300)), "year", "age", "paid")
#' out <- diagonal_outcome(completed(chain_ladder(before), before),
#'                         completed(chain_ladder(after), after))
#' out@actual_less_expected
#' out@cdr
#' @export
diagonal_outcome <- function(opening, closing) {
  if (!S7::S7_inherits(opening, completed_triangle) ||
      !S7::S7_inherits(closing, completed_triangle)) {
    stop("`opening` and `closing` must be completed triangles (completed())", call. = FALSE)
  }
  diagonal_outcome_class(ptr = reserving_result(opening@ptr$diagonal_outcome(closing@ptr)))
}

# A per-origin vector of a diagonal outcome, named by origin, NaN as NA.
diagonal_outcome_vector <- function(self, v) {
  v[is.nan(v)] <- NA_real_
  stats::setNames(v, self@origins)
}

diagonal_outcome_class <- S7::new_class(
  "diagonal_outcome",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("DiagonalOutcome"),
    column = S7::new_property(S7::class_character, getter = function(self) self@ptr$column()),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    opening_age = S7::new_property(S7::class_integer, getter = function(self) {
      stats::setNames(self@ptr$opening_age(), self@origins)
    }),
    closing_age = S7::new_property(S7::class_integer, getter = function(self) {
      stats::setNames(self@ptr$closing_age(), self@origins)
    }),
    opening_latest = S7::new_property(S7::class_double, getter = function(self) {
      diagonal_outcome_vector(self, self@ptr$opening_latest())
    }),
    expected = S7::new_property(S7::class_double, getter = function(self) {
      diagonal_outcome_vector(self, self@ptr$expected())
    }),
    actual = S7::new_property(S7::class_double, getter = function(self) {
      diagonal_outcome_vector(self, self@ptr$actual())
    }),
    actual_less_expected = S7::new_property(S7::class_double, getter = function(self) {
      diagonal_outcome_vector(self, self@ptr$actual_less_expected())
    }),
    opening_ultimate = S7::new_property(S7::class_double, getter = function(self) {
      diagonal_outcome_vector(self, self@ptr$opening_ultimate())
    }),
    closing_ultimate = S7::new_property(S7::class_double, getter = function(self) {
      diagonal_outcome_vector(self, self@ptr$closing_ultimate())
    }),
    cdr = S7::new_property(S7::class_double, getter = function(self) {
      diagonal_outcome_vector(self, self@ptr$cdr())
    }),
    totals = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$totals(), c("expected", "actual", "actual_less_expected",
                                           "opening_ultimate", "closing_ultimate", "cdr"))
    })
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

S7::method(as.data.frame, diagonal_outcome_class) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}

S7::method(print, diagonal_outcome_class) <- function(x, ...) {
  cat("<diagonal_outcome> ", x@column, ": ", length(x@origins), " origins\n", sep = "")
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}
