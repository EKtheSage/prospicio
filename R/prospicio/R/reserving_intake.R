#' @include reserving.R
NULL

#' What an intake check finds in a triangle
#'
#' Lists every finding of an intake check on a [triangle()], so that a user
#' can see them all before accepting the triangle (issue #1386, design note
#' `docs/design/triangle.md` decision 7). A finding is not an error: the
#' triangle is built, and the hard errors stay errors of [triangle()].
#' Python's `Triangle.validate()`, `Triangle.from_frame_report()` and
#' `Triangle.from_long_report()`.
#'
#' Kinds (`kind`), each a `"warning"` (`severity`):
#'
#' * `"negative_increment"`: a cumulative value below the one before it in
#'   its row, or a negative incremental value.
#' * `"interior_missing"`: a cell not observed between observed cells of
#'   its row. A row that starts late is not reported, and in incremental
#'   input a missing row is a period without movement.
#' * `"empty_origin"`: an origin with no value in the segment and column.
#' * `"paid_above_incurred"`: cumulative paid above cumulative incurred in
#'   a cell, on the columns named `paid` and `incurred` (in any case), or
#'   on the columns given as `paid` and `incurred`.
#' * `"valuation_after_diagonal"`: a cell valued after the latest diagonal
#'   of its segment and column, the latest valuation at which two origins
#'   or more are observed: a stray row valued late.
#'
#' `triangle_report()` also finds the cells into which several rows with a
#' value were summed (`"duplicate_rows"`, a `"note"`, with the number of
#' rows in its message), which a built triangle no longer knows, and finds
#' a late valuation from the rows, so in incremental input too.
#'
#' @param x A [triangle()].
#' @param paid,incurred The columns compared for paid above incurred; give
#'   both or neither. By default the columns named `paid` and `incurred`,
#'   when the triangle has both.
#' @param data,origin,development,columns,keys,origin_grain,development_grain,cumulative,development_is_valuation
#'   As for [triangle()].
#' @returns `validate_triangle()`: a data.frame with one row per finding,
#'   sorted by segment, column, origin and age, and the columns: one per key,
#'   `column` (the paid column for paid above incurred), `origin` (a period
#'   label, or `NA`), `age` (months, or `NA`), `severity`, `kind` and
#'   `message`. No rows for a clean triangle. `triangle_report()`: a list of
#'   the `triangle` that [triangle()] builds and its `findings`.
#' @seealso [triangle()], [summary()][triangle_views].
#' @export
#' @examples
#' long <- data.frame(
#'   year = c(2020, 2020, 2020, 2021),
#'   age = c(12, 24, 24, 12),
#'   paid = c(100, 60, 90, 110)
#' )
#' report <- triangle_report(long, "year", "age", "paid")
#' report$findings
#' validate_triangle(report$triangle)
validate_triangle <- function(x, paid = NULL, incurred = NULL) {
  check_triangle(x)
  findings <- reserving_result(triangle_validate_rust(
    x@ptr, if (is.null(paid)) NULL else as.character(paid),
    if (is.null(incurred)) NULL else as.character(incurred)
  ))
  findings_frame(findings, x@keys)
}

#' @rdname validate_triangle
#' @export
triangle_report <- function(data, origin, development, columns, keys = NULL,
                            origin_grain = "Y", development_grain = "Y",
                            cumulative = TRUE, development_is_valuation = FALSE) {
  args <- triangle_long_args(data, origin, development, columns, keys, origin_grain,
                             development_grain, cumulative, development_is_valuation)
  out <- reserving_result(do.call(triangle_report_rust, args))
  tri <- triangle(ptr = out$triangle)
  list(triangle = tri, findings = findings_frame(out$findings, tri@keys))
}

# The findings' columns from Rust as a data.frame: one column per key, then
# the finding's columns.
findings_frame <- function(f, keys) {
  columns <- c("column", "origin", "age", "severity", "kind", "message")
  clash <- intersect(keys, columns)
  if (length(clash)) {
    stop(sprintf("key %s clashes with the %s column of the findings", clash[1], clash[1]),
         call. = FALSE)
  }
  out <- data.frame(matrix(nrow = length(f$column), ncol = 0L))
  for (k in seq_along(keys)) {
    out[[keys[k]]] <- vapply(f$segment, function(s) s[k], character(1))
  }
  out$column <- as.character(f$column)
  out$origin <- as.character(f$origin)
  out$age <- as.integer(f$age)
  out$severity <- as.character(f$severity)
  out$kind <- as.character(f$kind)
  out$message <- as.character(f$message)
  out
}
