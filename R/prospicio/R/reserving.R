# Reserving lane: the loss triangle, the chain ladder, Mack with its
# one-year view, the expected-loss methods, the ODP bootstrap and Clark's
# growth curves, over
# crates/prospicio-r/src/reserving.rs (docs/design/triangle.md,
# docs/design/reserving-v02.md). S7 classes and functions over the Rust
# objects, as in distributions.R.

#' @include distributions.R
NULL

# rust_result() for the reserving wrappers (here, in excess.R and in
# odp_glm.R), which once removed the "[prospicio_not_supported] " prefix
# itself; rust_result() does that now, for the generated wrappers' sake
# (#957).
reserving_result <- function(x, call = sys.call(-1)) rust_result(x, call = call)

# Year and month of each element of `x`: a Date, a POSIXct or whole-number
# years, which mean `month` of that year.
year_month <- function(x, arg, month) {
  if (inherits(x, "Date") || inherits(x, "POSIXt")) {
    lt <- as.POSIXlt(x)
    out <- list(year = lt$year + 1900L, month = lt$mon + 1L)
  } else if (is.numeric(x) && all(is.na(x) | x == round(x))) {
    out <- list(year = as.integer(x), month = rep(as.integer(month), length(x)))
  } else {
    stop(sprintf("%s must be Date, POSIXct or whole-number years", arg), call. = FALSE)
  }
  if (anyNA(out$year)) stop(sprintf("%s has missing values", arg), call. = FALSE)
  out
}

# First day of each (year, month).
month_start <- function(year, month) as.Date(sprintf("%04d-%02d-01", year, month))

#' Compiled engine versions for reserving results
#'
#' Record these versions when fitting a deterministic reserving model.
#' The values describe the running engine. Save them with the result to
#' preserve the original versions across upgrades.
#'
#' @return A character vector named by Rust crate.
#' @export
#' @examples
#' reserving_versions()[["prospicio-reserving"]]
reserving_versions <- function() {
  parts <- reserving_versions_rust()
  stats::setNames(parts$versions, parts$names)
}

#' Loss triangle
#'
#' A loss triangle with four axes, in chainladder-python's order: index
#' (segment, such as a line of business) x column (measure, such as paid
#' and incurred) x origin period x development age in months. Cells that
#' are not observed are `NA`; a zero is an observation.
#'
#' Segments are named by key columns such as `lob` and `state`. A triangle
#' without keys has one segment, labelled `"Total"`.
#'
#' `triangle()` builds one from a long table, one row per (keys, origin,
#' development). Origins span every period from the earliest to the latest
#' row and ages every development period from the youngest to the oldest.
#' Rows with the same (keys, origin, development) are summed, and `NA`
#' values are missing. Incremental input (`cumulative = FALSE`) follows
#' chainladder-python: a missing row is a period without movement.
#'
#' Read-only properties: `x@shape` (index, column, origin and development
#' lengths), `x@keys` (the key names), `x@index` (a data.frame with one
#' column per key and one row per segment; no columns without keys),
#' `x@columns`, `x@origins` (period labels such as `"1981"`,
#' `"2021Q3"`, `"2021H2"` or `"2021-08"`), `x@development` (ages in months),
#' `x@valuation` (the last day of the latest valuation month), `x@origin_grain`,
#' `x@development_grain`, `x@is_cumulative` and `x@values` (a 4-D array with
#' dimnames, whose index names join the key values with `" / "`).
#' `as.data.frame()` gives the long table back, with the key columns by
#' name.
#'
#' @param data A data.frame with one row per (keys, origin, development).
#' @param origin Name of the origin column: Date, POSIXct (any day in the
#'   origin period) or whole-number years.
#' @param development Name of the development column: ages in months (12,
#'   24, ...), or valuation dates when `development_is_valuation = TRUE`.
#' @param columns Names of the value columns (numeric).
#' @param keys Names of the key columns, such as `c("lob", "state")`, or
#'   `NULL` for a single segment labelled `"Total"`. Key values are stored
#'   as character and may not be `NA`; key names must differ from each other
#'   and from `columns`.
#' @param origin_grain,development_grain Length of an origin period and
#'   spacing of the development ages: `"M"` (month), `"Q"` (quarter), `"S"`
#'   (semester) or `"Y"` (year). The development grain must divide the
#'   origin grain.
#' @param cumulative Whether the values are cumulative (otherwise
#'   incremental).
#' @param development_is_valuation Whether `development` holds valuation dates (Date,
#'   POSIXct, or whole-number years meaning December of that year) instead
#'   of ages.
#' @param ptr A `Triangle` pointer; used internally.
#' @returns A `triangle` object.
#' @seealso [chain_ladder()], [mack()], [to_incremental()], [grain()],
#'   [max_age()], [subset()][subset.triangle], [aggregate()][aggregate.triangle],
#'   [as.matrix()][triangle_views], [summary()][triangle_views].
#' @export
#' @examples
#' long <- data.frame(
#'   year = c(2020, 2020, 2020, 2021, 2021, 2022),
#'   age = c(12, 24, 36, 12, 24, 12),
#'   paid = c(100, 150, 165, 110, 170, 120)
#' )
#' tri <- triangle(long, origin = "year", development = "age", columns = "paid")
#' tri
#' tri@values[1, "paid", , ]
#' tri@valuation
#'
#' # Two lines of business as a key column.
#' by_lob <- data.frame(
#'   lob = c("auto", "auto", "home"),
#'   year = c(2020, 2020, 2020),
#'   age = c(12, 24, 12),
#'   paid = c(100, 150, 40)
#' )
#' tri <- triangle(by_lob, "year", "age", "paid", keys = "lob")
#' tri@keys
#' tri@index
#' as.data.frame(tri)
triangle <- S7::new_class(
  "triangle",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("Triangle"),
    shape = S7::new_property(S7::class_integer, getter = function(self) {
      stats::setNames(self@ptr$shape(), c("index", "column", "origin", "development"))
    }),
    keys = S7::new_property(S7::class_character, getter = function(self) self@ptr$keys()),
    index = S7::new_property(S7::class_data.frame, getter = function(self) {
      parts <- self@ptr$index()
      # No keys: one segment, no columns.
      if (!length(parts)) return(data.frame(matrix(nrow = 1L, ncol = 0L)))
      as.data.frame(parts, stringsAsFactors = FALSE, optional = TRUE)
    }),
    columns = S7::new_property(S7::class_character, getter = function(self) self@ptr$columns()),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    development = S7::new_property(S7::class_integer, getter = function(self) self@ptr$development()),
    valuation = S7::new_property(S7::class_Date, getter = function(self) {
      first <- as.Date(paste0(self@ptr$valuation(), "-01"))
      seq(first, by = "month", length.out = 2)[2] - 1
    }),
    origin_grain = S7::new_property(S7::class_character, getter = function(self) self@ptr$origin_grain()),
    development_grain = S7::new_property(S7::class_character, getter = function(self) {
      self@ptr$development_grain()
    }),
    is_cumulative = S7::new_property(S7::class_logical, getter = function(self) self@ptr$is_cumulative()),
    values = S7::new_property(S7::class_double, getter = function(self) {
      triangle_array(self, self@ptr$values(), self@development)
    })
  ),
  constructor = function(data, origin, development, columns, keys = NULL,
                         origin_grain = "Y", development_grain = "Y",
                         cumulative = TRUE, development_is_valuation = FALSE,
                         ptr = NULL) {
    if (!is.null(ptr)) return(S7::new_object(S7::S7_object(), ptr = ptr))
    args <- triangle_long_args(data, origin, development, columns, keys, origin_grain,
                               development_grain, cumulative, development_is_valuation)
    ptr <- reserving_result(do.call(Triangle$from_long, args))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

# The arguments of the Rust long-table builders (`Triangle$from_long()` and
# `triangle_report_rust()`), checked, from the arguments of triangle().
triangle_long_args <- function(data, origin, development, columns, keys, origin_grain,
                               development_grain, cumulative, development_is_valuation) {
  if (!is.data.frame(data)) stop("data must be a data.frame", call. = FALSE)
  keys <- as.character(keys)
  missing_cols <- setdiff(c(origin, development, columns, keys), names(data))
  if (length(missing_cols)) {
    stop("no columns named ", toString(missing_cols), " in data", call. = FALSE)
  }
  # as.double() would turn a factor into its level codes and a character
  # column into NA with only a warning, so insist on numbers.
  numeric_column <- function(name, what) {
    x <- data[[name]]
    if (!is.numeric(x)) {
      stop(sprintf("%s column %s must be numeric, not %s", what, name, class(x)[1]), call. = FALSE)
    }
    as.double(x)
  }
  o <- year_month(data[[origin]], "origin", 1L)
  if (isTRUE(development_is_valuation)) {
    v <- year_month(data[[development]], "development", 12L)
    ages <- double()
  } else {
    v <- list(year = integer(), month = integer())
    ages <- numeric_column(development, "development")
    if (anyNA(ages)) stop("development has missing values", call. = FALSE)
  }
  key_values <- lapply(keys, function(k) {
    v <- as.character(data[[k]])
    if (anyNA(v)) stop(sprintf("key column %s has missing values", k), call. = FALSE)
    v
  })
  values <- unlist(lapply(columns, numeric_column, what = "value"))
  list(
    keys, as.character(unlist(key_values)), o$year, o$month,
    ages, v$year, v$month, isTRUE(development_is_valuation),
    as.character(columns), as.double(values),
    as.character(origin_grain), as.character(development_grain), isTRUE(cumulative)
  )
}

# A row-major (index, column, origin, development-like) vector as an R
# array with the triangle's dimnames; NaN (unobserved) becomes NA.
triangle_array <- function(x, flat, development) {
  dims <- c(length(x@ptr$index_names()), length(x@columns), length(x@origins),
            length(development))
  a <- aperm(array(flat, dim = rev(dims)), rev(seq_along(dims)))
  a[is.nan(a)] <- NA_real_
  dimnames(a) <- list(index = x@ptr$index_names(), column = x@columns,
                      origin = x@origins, development = as.character(development))
  a
}

new_triangle <- function(x, ptr) triangle(ptr = ptr)

#' Read a triangle from a CSV file or a workbook
#'
#' Reads a [triangle] from a CSV file or a sheet of an Excel workbook
#' (`.xlsx`, `.xlsm`, `.xlsb`, `.xls`) or OpenDocument spreadsheet (`.ods`),
#' in Rust: no R package for spreadsheets is needed. Python's
#' `Triangle.read_csv()` and `Triangle.read_excel()`.
#'
#' Long layout (`development` given): one row per (keys, origin,
#' development) cell, as [triangle()] takes a data frame; rows with the same
#' cell are summed. Wide layout (`development = NULL`): one row per (keys,
#' origin), every other column a development age, named by its age in
#' months (`12`, `24`, ...) unless `ages` gives them; a repeated origin is
#' an error.
#'
#' How cells are written: an origin is a year (`1988`), a date
#' (`2021-07-15` or `2021-07`, or an Excel date cell) or a period label as
#' `tri@origins` prints it (`2021Q3`, `2021H2`); an age is a whole number of
#' months; a valuation (`development_is_valuation = TRUE`) is a year (its
#' December), a date or a period label (its last month); a value is a
#' number, and an empty cell, `NA` or `NaN` is not observed. A workbook
#' sheet's used range starts with the header row. Errors name the file line
#' (CSV) or the cell and sheet (Excel) and the column.
#'
#' @param path Path to the file.
#' @param origin Name of the origin column.
#' @param development Name of the development column (long layout), or
#'   `NULL` for a wide layout.
#' @param columns Long: the measure columns, by default every column that is
#'   not the origin, the development or a key. Wide: the name of the one
#'   measure, `"values"` by default.
#' @param keys Names of the key columns, or `NULL` for one segment.
#' @param ages Wide only: the ages in months of the age columns, in column
#'   order, in place of their names.
#' @param sheet The sheet of a workbook, `NULL` for the first.
#' @param format `"auto"` (by the file extension: `.csv` and `.txt` are
#'   CSV, `.xlsx`, `.xlsm`, `.xlsb`, `.xls` and `.ods` are workbooks),
#'   `"csv"` or `"excel"`.
#' @param origin_grain,development_grain,cumulative As for [triangle()].
#' @param development_is_valuation Long only: whether `development` holds
#'   valuations instead of ages.
#' @param comment A CSV comment character, such as `"#"`, or `NULL`.
#' @returns A [triangle].
#' @seealso [triangle()], [schedule_p_triangle()].
#' @export
#' @examples
#' path <- tempfile(fileext = ".csv")
#' writeLines(c("year,12,24", "2020,100,150", "2021,110,"), path)
#' tri <- read_triangle(path, "year", columns = "paid")
#' as.matrix(tri)
read_triangle <- function(path, origin, development = NULL, columns = NULL, keys = NULL,
                          ages = NULL, sheet = NULL, format = c("auto", "csv", "excel"),
                          origin_grain = "Y", development_grain = "Y", cumulative = TRUE,
                          development_is_valuation = FALSE, comment = NULL) {
  format <- match.arg(format)
  path <- path.expand(as.character(path))
  if (format == "auto") {
    # The extension, as tools::file_ext() reads it, without importing tools.
    ext <- tolower(sub(".*\\.([[:alnum:]]+)$", "\\1", basename(path)))
    if (!grepl(".", basename(path), fixed = TRUE)) ext <- ""
    format <- if (ext %in% c("csv", "txt")) {
      "csv"
    } else if (ext %in% c("xlsx", "xlsm", "xlsb", "xls", "ods")) {
      "excel"
    } else {
      stop(sprintf('cannot tell the format of "%s" from its extension; give format = "csv" or "excel"',
                   basename(path)), call. = FALSE)
    }
  }
  ptr <- reserving_result(Triangle$read_file(
    path, format, if (is.null(sheet)) NULL else as.character(sheet),
    as.character(origin), if (is.null(development)) NULL else as.character(development),
    as.character(columns), as.character(keys), if (is.null(ages)) NULL else as.double(ages),
    as.character(origin_grain), as.character(development_grain), isTRUE(cumulative),
    isTRUE(development_is_valuation), if (is.null(comment)) "" else as.character(comment)
  ))
  triangle(ptr = ptr)
}

#' Schedule P triangles from the CAS loss reserve database
#'
#' Reads a file of the CAS loss reserve database (NAIC Schedule P, one file
#' per line such as `comauto_pos.csv`, downloaded from the CAS web site) as
#' a [triangle] with one segment per company. Python's
#' `prospicio.reserving.schedule_p()` reads the same data from the
#' `cas-schedule-p` package instead; R has no such package, so the file is
#' the user's (nothing is downloaded).
#'
#' The measures, as the calibration study reads them
#' (`validation/scripts/calibration_panel.py`): `paid` is `CumPaidLoss`,
#' `incurred` is `IncurLoss` (bulk and IBNR included), `case_incurred` is
#' `IncurLoss - BulkLoss` (Meyers' incurred), `premium` is
#' `EarnedPremNet` and `premium_direct` is `EarnedPremDIR`, in USD
#' thousands; each file's columns carry a suffix per line (`_C`, `_B`,
#' ...), found by its prefix. Ages are `DevelopmentLag * 12` months. The
#' key is `company`, the `GRCODE` as text.
#'
#' @param path Path to a CAS loss reserve database CSV file.
#' @param company Group codes (`GRCODE`) to keep, or `NULL` for every
#'   company in the file.
#' @param columns Measures among `"paid"`, `"incurred"`, `"case_incurred"`,
#'   `"premium"` and `"premium_direct"`; all five by default.
#' @param accident_years The first and last accident year.
#' @param lower Whether to keep the cells valued after the last accident
#'   year's first year-end: the lower triangle, which a study holds out as
#'   the outcome. With it, each complete company is a 10 x 10 square.
#' @returns A [triangle] keyed by `company`.
#' @seealso [read_triangle()], [triangle()].
#' @export
#' @examples
#' # A file in the database's layout, with one made-up company
#' cells <- expand.grid(DevelopmentLag = 1:3, AccidentYear = 1995:1997)
#' cells$GRCODE <- 353
#' cells$IncurLoss_C <- 1000
#' cells$CumPaidLoss_C <- 300 * cells$DevelopmentLag
#' cells$BulkLoss_C <- 300 - 100 * cells$DevelopmentLag
#' cells$EarnedPremDIR_C <- 1500
#' cells$EarnedPremNet_C <- 1400
#' path <- tempfile(fileext = ".csv")
#' write.csv(cells, path, row.names = FALSE)
#' schedule_p_triangle(path, company = 353, accident_years = c(1995, 1997))
#' unlink(path)
schedule_p_triangle <- function(path, company = NULL, columns = NULL,
                                accident_years = c(1988, 1997), lower = FALSE) {
  measures <- c(paid = "CumPaidLoss", incurred = "IncurLoss", case_incurred = NA,
                premium = "EarnedPremNet", premium_direct = "EarnedPremDIR")
  columns <- if (is.null(columns)) names(measures) else as.character(columns)
  unknown <- setdiff(columns, names(measures))
  if (length(unknown)) {
    stop(sprintf('unknown Schedule P column "%s"; use %s', unknown[1],
                 toString(sprintf('"%s"', names(measures)))), call. = FALSE)
  }
  data <- utils::read.csv(path, comment.char = "#", stringsAsFactors = FALSE)
  find <- function(prefix) {
    hit <- grep(paste0("^", prefix, "_"), names(data), value = TRUE)
    if (length(hit) != 1) {
      stop(sprintf('%s has %d columns named %s_*, not one; is it a CAS loss reserve database file?',
                   basename(path), length(hit), prefix), call. = FALSE)
    }
    data[[hit]]
  }
  for (needed in c("GRCODE", "AccidentYear", "DevelopmentLag")) {
    if (!needed %in% names(data)) {
      stop(sprintf("%s has no column %s; is it a CAS loss reserve database file?",
                   basename(path), needed), call. = FALSE)
    }
  }
  first <- accident_years[1]
  last <- accident_years[2]
  ay <- data$AccidentYear
  lag <- data$DevelopmentLag
  keep <- ay >= first & ay <= last & (isTRUE(lower) | ay + lag - 1 <= last)
  codes <- as.character(data$GRCODE)
  if (!is.null(company)) {
    company <- as.character(company)
    missing_codes <- setdiff(company, codes[keep])
    if (length(missing_codes)) {
      stop(sprintf("no rows for company %s in %s, accident years %d to %d",
                   missing_codes[1], basename(path), first, last), call. = FALSE)
    }
    keep <- keep & codes %in% company
  }
  if (!any(keep)) {
    stop(sprintf("no rows in %s, accident years %d to %d", basename(path), first, last),
         call. = FALSE)
  }
  value <- function(m) {
    if (m == "case_incurred") find("IncurLoss") - find("BulkLoss") else find(measures[[m]])
  }
  long <- data.frame(company = codes[keep], origin = ay[keep], development = 12 * lag[keep])
  for (m in columns) long[[m]] <- as.double(value(m)[keep])
  triangle(long, "origin", "development", columns, keys = "company")
}

# Last day of each "YYYY-MM" month; NA for "" or NA.
month_end <- function(ym) {
  out <- rep(as.Date(NA), length(ym))
  ok <- !is.na(ym) & nzchar(ym)
  n <- nchar(ym[ok])
  y <- as.integer(substr(ym[ok], 1, n - 3))
  m <- as.integer(substr(ym[ok], n - 1, n))
  out[ok] <- month_start(y + m %/% 12, m %% 12 + 1) - 1
  out
}

#' View, summarise and print a triangle
#'
#' `as.matrix()` gives one segment and measure of a [triangle] as an
#' origin x development matrix: origin labels as row names, ages in months
#' as column names, `NA` where a cell is not observed. Key arguments choose
#' the segment, one value each (compared as character); keys not named may
#' take any value, but the choice must leave one segment, so a triangle
#' with one segment needs none. `column` names the measure and may be left
#' out when there is only one. This is Python's
#' `Triangle.view(column=None, **keys)`.
#'
#' `summary()` gives one row per segment and measure: the key columns,
#' `column`, `n_origins` (origins with an observed value), `first_origin`
#' and `last_origin` of those, `valuation` (the last day of the latest
#' valuation with an observed value), `latest` (the sum over origins of the
#' latest cumulative value, so for an incremental triangle the sum of every
#' increment) and `cumulative`. Origins and valuation are `NA` for a
#' segment with no observed value of the measure.
#'
#' `print()` and `format()` show the grid of `as.matrix()` for a triangle
#' with one segment and one measure, and the `summary()` table otherwise,
#' with numbers rounded for reading; long tables show their first and last
#' rows around a `...`. Python prints the same text.
#'
#' `as.matrix()` is a method on base R's generic rather than a new `view()`
#' verb, which would mask `tibble::view()` once the tidyverse is attached.
#' A key named `x` or `column` cannot be chosen this way; use
#' [subset()][subset.triangle] first.
#'
#' Errors: an unknown key, value or column, a choice that matches several
#' segments, a missing `column` with several measures, or a key with the
#' name of a summary column.
#'
#' @param x,object A [triangle].
#' @param column Name of the measure, or `NULL` for the only one.
#' @param max_rows,max_cols Rows and development ages shown before the
#'   middle ones are left out; 0 for no limit.
#' @param ... For `as.matrix()`, key conditions as `key = value`. For `print()`,
#'   arguments passed to `format()`. Unused otherwise.
#' @returns `as.matrix()`: a numeric matrix. `summary()`: a data.frame.
#'   `format()`: a character vector of lines. `print()`: `x`, invisibly.
#' @name triangle_views
#' @examples
#' long <- data.frame(lob = rep(c("auto", "home"), each = 3), year = c(2020, 2020, 2021),
#'                    age = c(12, 24, 12), paid = c(100, 150, 110, 40, 60, 45))
#' tri <- triangle(long, "year", "age", "paid", keys = "lob")
#' tri
#' as.matrix(tri, lob = "auto")
#' summary(tri)
#' subset(tri, lob = "home")
S7::method(as.matrix, triangle) <- function(x, ..., column = NULL) {
  call <- sys.call()
  call[[1]] <- quote(as.matrix)
  conditions <- list(...)
  keys <- names(conditions)
  if (length(conditions) && (is.null(keys) || any(keys == ""))) {
    stop("as.matrix() conditions must be named by key, as in lob = \"auto\"", call. = FALSE)
  }
  if (any(lengths(conditions) != 1)) {
    stop("as.matrix() takes one value per key", call. = FALSE)
  }
  values <- vapply(conditions, as.character, "", USE.NAMES = FALSE)
  col <- if (is.null(column)) NULL else as.character(column)
  v <- reserving_result(x@ptr$view(as.character(keys), values, col), call = call)
  m <- matrix(v$values, nrow = length(v$origins), ncol = length(v$development), byrow = TRUE,
              dimnames = list(origin = v$origins, development = as.character(v$development)))
  m[is.nan(m)] <- NA_real_
  m
}

#' @rdname triangle_views
S7::method(summary, triangle) <- function(object, ...) {
  fixed <- c("column", "n_origins", "first_origin", "last_origin", "valuation", "latest",
             "cumulative")
  clash <- intersect(object@keys, fixed)
  if (length(clash)) {
    stop(sprintf('key "%s" clashes with the "%s" column of the summary', clash[1], clash[1]),
         call. = FALSE)
  }
  s <- object@ptr$summary()
  blank_na <- function(v) replace(v, !nzchar(v), NA_character_)
  out <- s$keys
  out$column <- s$column
  out$n_origins <- s$n_origins
  out$first_origin <- blank_na(s$first_origin)
  out$last_origin <- blank_na(s$last_origin)
  out$valuation <- month_end(s$valuation)
  out$latest <- s$latest
  out$cumulative <- rep(s$cumulative, length(s$column))
  as.data.frame(out, stringsAsFactors = FALSE, optional = TRUE)
}

#' @rdname triangle_views
S7::method(format, triangle) <- function(x, max_rows = 20, max_cols = 12, ...) {
  call <- sys.call()
  call[[1]] <- quote(format)
  text <- reserving_result(x@ptr$to_text(as.double(max_rows), as.double(max_cols)), call = call)
  strsplit(text, "\n", fixed = TRUE)[[1]]
}

#' @rdname triangle_views
S7::method(print, triangle) <- function(x, ...) {
  cat(format(x, ...), sep = "\n")
  invisible(x)
}

S7::method(as.data.frame, triangle) <- function(x, ...) {
  clash <- intersect(c(x@keys, x@columns), c("origin", "development"))
  if (length(clash)) {
    stop(sprintf('column "%s" clashes with the "%s" column of the long table', clash[1], clash[1]),
         call. = FALSE)
  }
  long <- x@ptr$to_long()
  out <- long$keys
  out$origin <- month_start(long$origin_year, long$origin_month)
  out$development <- long$development
  values <- lapply(long$values, function(v) replace(v, is.nan(v), NA_real_))
  out[long$names] <- values
  as.data.frame(out, stringsAsFactors = FALSE, optional = TRUE)
}

#' Select segments and columns of a triangle by name
#'
#' Keeps the segments whose key values match and the measure columns named:
#' `subset(tri, lob = "auto", state = c("CA", "NY"), columns = "paid")`.
#' Each key argument gives the values to keep (compared as character, as
#' keys are stored); segments must match every key argument and keep their
#' order. Columns are kept in the order given. This is Python's
#' `Triangle.select(columns=None, **keys)`.
#'
#' The method is on base R's [subset()] generic rather than a new verb, so
#' it does not mask `dplyr::filter()` or `dplyr::select()`. A key named `x`
#' or `columns` cannot be selected this way.
#'
#' Errors: a key, value or column that does not exist or is given twice, an
#' empty set of values, an unnamed argument, or a selection that matches no
#' segment.
#'
#' @param x A [triangle].
#' @param ... Key conditions as `key = values`.
#' @param columns Column names to keep, in order, or `NULL` for all.
#' @returns A [triangle].
#' @seealso [aggregate()][aggregate.triangle] to sum segments over keys.
#' @name subset.triangle
#' @examples
#' long <- data.frame(lob = rep(c("auto", "home"), each = 3), year = c(2020, 2020, 2021),
#'                    age = c(12, 24, 12), paid = 1:6, incurred = 2 * (1:6))
#' tri <- triangle(long, "year", "age", c("paid", "incurred"), keys = "lob")
#' subset(tri, lob = "home", columns = "incurred")@values
#' subset(tri, columns = c("incurred", "paid"))@columns
S7::method(subset, triangle) <- function(x, ..., columns = NULL) {
  # Name the generic in errors, not the S7-registered method.
  call <- sys.call()
  call[[1]] <- quote(subset)
  conditions <- list(...)
  keys <- names(conditions)
  if (length(conditions) && (is.null(keys) || any(keys == ""))) {
    stop("subset() conditions must be named by key, as in lob = \"auto\"", call. = FALSE)
  }
  values <- lapply(unname(conditions), as.character)
  cols <- if (is.null(columns)) NULL else as.character(columns)
  new_triangle(x, reserving_result(x@ptr$select(as.character(keys), values, cols), call = call))
}

#' Sum a triangle over keys
#'
#' Sums the segments that share the values of the `keep` keys and drops the
#' other keys: `aggregate(tri, keep = "lob")` sums states within each line,
#' and the default `keep = character()` sums every segment into one. The
#' result has the `keep` keys in the order given and its segments sorted by
#' them. Cumulative values are summed cell by cell, and a cell is observed
#' if any segment in the group observes it; an incremental triangle is
#' summed as cumulative values and returned incremental. This is Python's
#' `Triangle.group_by(keys)`.
#'
#' The method is on [stats::aggregate()], the generic this package already
#' uses for the same operation on a [predictive_distribution] (also with
#' `keep`), rather than `group_by()`, which would mask dplyr's lazy
#' grouping verb of a different meaning.
#'
#' @param x A [triangle].
#' @param keep Names of the keys to keep; unknown or repeated keys are an
#'   error.
#' @param ... Unused.
#' @returns A [triangle].
#' @seealso [subset()][subset.triangle] to select segments by key value.
#' @name aggregate.triangle
#' @examples
#' long <- data.frame(lob = c("auto", "auto", "home"), state = c("CA", "NY", "NY"),
#'                    year = 2020, age = 12, paid = c(1, 2, 3))
#' tri <- triangle(long, "year", "age", "paid", keys = c("lob", "state"))
#' aggregate(tri, keep = "lob")@index
#' as.data.frame(aggregate(tri, keep = "lob"))
#' aggregate(tri)@values[1, "paid", , ]
S7::method(aggregate, triangle) <- function(x, keep = character(), ...) {
  call <- sys.call()
  call[[1]] <- quote(aggregate)
  new_triangle(x, reserving_result(x@ptr$group_by(as.character(keep)), call = call))
}

check_triangle <- function(x) {
  if (is_latest_valuation(x)) {
    stop("a latest valuation has no link ratios: this needs a triangle; chain_ladder(), ",
         "expected_loss(), bornhuetter_ferguson(), benktander() and cape_cod() project a ",
         "latest valuation", call. = FALSE)
  }
  if (!S7::S7_inherits(x, triangle)) stop("x must be a triangle", call. = FALSE)
}

#' Incremental and cumulative triangles
#'
#' `to_incremental()` subtracts from each observed value the previous
#' observed value of its row, so the increment after a hole covers the
#' whole gap; `to_cumulative()` takes running sums of the observed
#' increments. Each returns `x` unchanged if it is already in that form.
#'
#' @param x A [triangle].
#' @returns A [triangle].
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12), paid = c(100, 150, 110))
#' tri <- triangle(long, "year", "age", "paid")
#' to_incremental(tri)@values[1, 1, , ]
#' to_cumulative(to_incremental(tri))@values[1, 1, , ]
to_incremental <- function(x) {
  check_triangle(x)
  new_triangle(x, x@ptr$to_incremental())
}

#' @rdname to_incremental
#' @export
to_cumulative <- function(x) {
  check_triangle(x)
  new_triangle(x, x@ptr$to_cumulative())
}

#' Latest diagonal of a triangle
#'
#' The latest observed value of every (index, column, origin).
#'
#' @param x A [triangle].
#' @returns A 3-D array (index x column x origin) with dimnames, `NA` where
#'   an origin has no observation.
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12), paid = c(100, 150, 110))
#' latest_diagonal(triangle(long, "year", "age", "paid"))[1, "paid", ]
latest_diagonal <- function(x) {
  check_triangle(x)
  dims <- c(length(x@ptr$index_names()), length(x@columns), length(x@origins))
  a <- aperm(array(x@ptr$latest_diagonal(), dim = rev(dims)), 3:1)
  a[is.nan(a)] <- NA_real_
  dimnames(a) <- list(index = x@ptr$index_names(), column = x@columns, origin = x@origins)
  a
}

#' Link ratios of a triangle
#'
#' Age-to-age ratios of the cumulative values. Development position `k`
#' holds the ratio from age `k` to age `k + 1`, observed only where both
#' ages are observed and the earlier value is non-zero.
#'
#' @param x A [triangle].
#' @returns A [triangle] with one development position fewer, marked as not
#'   cumulative.
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12), paid = c(100, 150, 110))
#' link_ratios(triangle(long, "year", "age", "paid"))@values[1, 1, , ]
link_ratios <- function(x) {
  check_triangle(x)
  new_triangle(x, x@ptr$link_ratios())
}

#' Change the grain of a triangle
#'
#' Coarsens the origin and development periods, as chainladder-python's
#' `grain()`. Both new grains must be multiples of the current ones, and
#' the development grain must divide the origin grain. Valuations are kept
#' every development period back from the triangle's valuation, so a
#' partial latest period keeps its exact latest diagonal.
#'
#' @param x A [triangle].
#' @param origin_grain The new origin grain: `"M"`, `"Q"`, `"S"` or `"Y"`.
#' @param development_grain The new development grain, by default the same
#'   as `origin_grain`.
#' @returns A [triangle].
#' @export
#' @examples
#' long <- data.frame(
#'   origin = as.Date(c("2020-01-01", "2020-01-01", "2020-04-01")),
#'   age = c(3, 6, 3), paid = c(10, 20, 10)
#' )
#' q <- triangle(long, "origin", "age", "paid", origin_grain = "Q", development_grain = "Q")
#' grain(q, "Y", "Q")@values[1, 1, , ]
#' grain(q, "Y")@development
grain <- function(x, origin_grain, development_grain = origin_grain) {
  check_triangle(x)
  ptr <- reserving_result(x@ptr$grain(as.character(origin_grain), as.character(development_grain)))
  new_triangle(x, ptr)
}

#' Keep the development ages up to an age
#'
#' The triangle with the development ages up to `age` months, as
#' chainladder-python's `tri[tri.development <= age]`. Every age at or
#' before `age` is kept, in every segment, measure and origin; the later
#' ages are left out, not folded into a tail. `age` need not be one of the
#' triangle's ages, and one at or past the last age returns the triangle
#' unchanged. The origins, measures (a premium column among them), grains
#' and basis (cumulative or incremental) are kept; the valuation becomes
#' the latest valuation of a kept observed cell. An origin observed only
#' at dropped ages keeps an empty row, which the fits trim when it is the
#' first or the last origin and refuse between observed origins. On a
#' cumulative triangle where every origin keeps an observed cell, the
#' result equals [triangle()] on the rows of `as.data.frame(x)` at the
#' kept ages (an origin left without cells is not in those rows); on an
#' incremental one that rebuild brings the dropped ages back as zero
#' increments, and this function does not.
#'
#' @param x A [triangle].
#' @param age The last age to keep, in months: one whole number, at or
#'   past the triangle's first age (an earlier one keeps nothing and is an
#'   error).
#' @returns A [triangle].
#' @export
#' @examples
#' long <- data.frame(
#'   year = c(2020, 2020, 2020, 2021, 2021, 2022),
#'   age = c(12, 24, 36, 12, 24, 12),
#'   paid = c(100, 150, 145, 110, 170, 120)
#' )
#' tri <- triangle(long, "year", "age", "paid")
#' max_age(tri, 24)@development
#' max_age(tri, 24)@values[1, 1, , ]
max_age <- function(x, age) {
  check_triangle(x)
  if (!is.numeric(age) || length(age) != 1 || is.na(age) || age < 0 || age != round(age)) {
    stop("`age` must be one whole number of months, 0 or more", call. = FALSE)
  }
  new_triangle(x, reserving_result(x@ptr$max_age(as.integer(age))))
}

#' Append a linear combination of triangle measures
#'
#' The new column is observed only where every term is observed, even
#' a term with a zero coefficient. The triangle keeps its original basis.
#'
#' @param x A [triangle].
#' @param name A new measure name.
#' @param terms A named numeric vector of finite coefficients. The names
#'   identify measure columns, in summation order.
#' @return A [triangle] with the new measure appended.
#' @export
#' @examples
#' d <- data.frame(year = 2020, age = 12, paid = 10, case = 5)
#' x <- triangle(d, "year", "age", c("paid", "case"))
#' with_linear_column(x, "incurred", c(paid = 1, case = 1))@values
with_linear_column <- function(x, name, terms) {
  check_triangle(x)
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name)) {
    stop("give one new column name", call. = FALSE)
  }
  if (!is.numeric(terms) || !length(terms) || is.null(names(terms)) ||
      anyNA(names(terms)) || any(!nzchar(names(terms)))) {
    stop("terms must be a named numeric vector", call. = FALSE)
  }
  ptr <- x@ptr$with_linear_column(name, names(terms), as.double(terms))
  new_triangle(x, reserving_result(ptr))
}

#' Cut a loss triangle at a valuation month
#'
#' Keep observations through the given month, across all segments and
#' measures. Origins and ages without observations are dropped. Incremental
#' values remain incremental. A cutoff before all observations is an error.
#'
#' @param x A [triangle].
#' @param valuation One Date or POSIXct value, or a year for December.
#'   The day within a month is ignored.
#' @returns A [triangle] valued at its latest retained observation.
#' @export
#' @examples
#' d <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12), paid = c(10, 15, 20))
#' as_at(triangle(d, "year", "age", "paid"), as.Date("2020-12-31"))@development
as_at <- function(x, valuation) {
  check_triangle(x)
  if (length(valuation) != 1L) stop("give one valuation month", call. = FALSE)
  v <- year_month(valuation, "valuation", 12L)
  new_triangle(x, reserving_result(x@ptr$as_at(v$year, v$month)))
}

# The single column to fit, by default the triangle's only one.
fit_column <- function(triangle, column) {
  check_triangle(triangle)
  if (!is.null(column)) return(as.character(column))
  if (length(triangle@columns) != 1) {
    stop("triangle has several columns; name the one to fit with `column`", call. = FALSE)
  }
  triangle@columns
}

# Names of per-origin values: the origin, or "segment / origin" when the
# fit has several segments. `p` is a ChainLadderFit pointer.
origin_names <- function(p) {
  if (p$n_segments() > 1) paste(p$row_segments(), p$origins(), sep = " / ") else p$origins()
}

# A long result table from Rust (keys, origin or development, values) as a
# data.frame; NaN becomes NA.
fit_table_frame <- function(t) {
  fixed <- c(if (!is.null(t$origin)) "origin", if (!is.null(t$development)) "development", t$names)
  clash <- intersect(names(t$keys), fixed)
  if (length(clash)) {
    stop(sprintf('key "%s" clashes with the "%s" column of the result', clash[1], clash[1]),
         call. = FALSE)
  }
  out <- t$keys
  if (!is.null(t$origin)) out$origin <- t$origin
  if (!is.null(t$development)) out$development <- t$development
  out[t$names] <- lapply(t$values, function(v) replace(v, is.nan(v), NA_real_))
  as.data.frame(out, stringsAsFactors = FALSE, optional = TRUE)
}

# Chain-ladder properties, read through `cl(self)`, a ChainLadderFit
# pointer. Shared by chain_ladder_fit and mack_fit.
chain_ladder_properties <- function(cl) {
  links <- function(self) {
    ages <- cl(self)$development()
    paste(ages[-length(ages)], ages[-1], sep = "-")
  }
  by_origin <- function(f) {
    S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(f(cl(self)), origin_names(cl(self)))
    })
  }
  per_age <- function(f, names) {
    S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(reserving_result(f(cl(self)), call = NULL), names(self))
    })
  }
  list(
    keys = S7::new_property(S7::class_character, getter = function(self) cl(self)$keys()),
    index = S7::new_property(S7::class_data.frame, getter = function(self) {
      parts <- cl(self)$totals_table()$keys
      if (!length(parts)) return(data.frame(matrix(nrow = 1L, ncol = 0L)))
      as.data.frame(parts, stringsAsFactors = FALSE, optional = TRUE)
    }),
    origins = S7::new_property(S7::class_character, getter = function(self) cl(self)$origins()),
    development = S7::new_property(S7::class_integer, getter = function(self) cl(self)$development()),
    ldf = per_age(function(p) p$ldf(), links),
    estimated_ldf = per_age(function(p) p$estimated_ldf(), links),
    cdf =per_age(function(p) p$cdf(), function(self) paste0(cl(self)$development(), "-Ult")),
    sigma = per_age(function(p) p$sigma(), links),
    std_err = per_age(function(p) p$std_err(), links),
    estimated_std_err = per_age(function(p) p$estimated_std_err(), links),
    selected_ldf = S7::new_property(S7::class_double, getter = function(self) {
      v <- reserving_result(cl(self)$selected_ldf(), call = NULL)
      stats::setNames(replace(v, is.nan(v), NA_real_), links(self))
    }),
    ldf_weight = per_age(function(p) p$ldf_weight(), links),
    blended_ldf = per_age(function(p) p$blended_ldf(), links),
    pattern_rescale = S7::new_property(NULL | S7::class_double, getter = function(self) {
      v <- reserving_result(cl(self)$pattern_rescale(), call = NULL)
      if (is.nan(v)) NULL else v
    }),
    pattern_tail = S7::new_property(NULL | S7::class_double, getter = function(self) {
      v <- reserving_result(cl(self)$pattern_tail(), call = NULL)
      if (is.nan(v)) NULL else v
    }),
    alpha = S7::new_property(S7::class_double, getter = function(self) cl(self)$alpha()),
    n_links = S7::new_property(S7::class_integer, getter = function(self) {
      stats::setNames(reserving_result(cl(self)$n_links(), call = NULL), links(self))
    }),
    excluded = S7::new_property(S7::class_logical, getter = function(self) {
      reserving_result(cl(self)$excluded(), call = NULL)
    }),
    tail = S7::new_property(S7::class_double, getter = function(self) {
      reserving_result(cl(self)$tail(), call = NULL)
    }),
    tail_attachment_age = S7::new_property(S7::class_integer, getter = function(self) {
      reserving_result(cl(self)$tail_attachment_age(), call = NULL)
    }),
    tail_ldf = S7::new_property(S7::class_double, getter = function(self) {
      reserving_result(cl(self)$tail_ldf(), call = NULL)
    }),
    tail_sigma = S7::new_property(S7::class_double, getter = function(self) {
      reserving_result(cl(self)$tail_sigma(), call = NULL)
    }),
    tail_std_err = S7::new_property(S7::class_double, getter = function(self) {
      reserving_result(cl(self)$tail_std_err(), call = NULL)
    }),
    latest = by_origin(function(p) p$latest()),
    ultimate = by_origin(function(p) p$ultimate()),
    reserve = by_origin(function(p) p$reserve()),
    total_ultimate = S7::new_property(S7::class_double, getter = function(self) cl(self)$total_ultimate()),
    total_reserve = S7::new_property(S7::class_double, getter = function(self) cl(self)$total_reserve())
  )
}

# A count of link ratios to keep or drop: NULL (when allowed) or a single
# whole number from 0. Whether the combination is allowed for a method is
# the library's to say.
exclusion_count <- function(x, arg, null_ok = FALSE) {
  if (null_ok && is.null(x)) return(NULL)
  if (!is.numeric(x) || length(x) != 1 || !is.finite(x) || x < 0 || x != round(x)) {
    stop(sprintf("%s must be %sa single whole number from 0", arg,
                 if (null_ok) "NULL or " else ""), call. = FALSE)
  }
  as.double(x)
}

development_args <- function(average, sigma_interpolation, n_periods = NULL, drop_high = 0,
                             drop_low = 0, args = c("n_periods", "drop_high", "drop_low"),
                             exclude = NULL, by_age = NULL) {
  list(average = match.arg(average, c("volume", "simple", "regression", "geometric")),
       sigma = match.arg(option_alias(sigma_interpolation, log_linear_aliases),
                         c("log-linear", "mack")),
       excl = list(n_periods = exclusion_count(n_periods, args[1], null_ok = TRUE),
                   drop_high = exclusion_count(drop_high, args[2]),
                   drop_low = exclusion_count(drop_low, args[3]),
                   exclude = link_exclusion_frame(exclude), by_age = age_estimators(by_age)))
}

age_estimators <- function(by_age) {
  if (is.null(by_age)) return(NULL)
  if (!is.list(by_age) || (length(by_age) > 0L &&
      (is.null(names(by_age)) || anyNA(names(by_age)) || anyDuplicated(names(by_age)) ||
       any(!grepl("^[0-9]+$", names(by_age)))))) {
    stop("by_age must be a list named by starting month", call. = FALSE)
  }
  lapply(by_age, function(x) {
    if (!is.list(x) || (length(x) > 0L &&
        (is.null(names(x)) || anyDuplicated(names(x)) ||
         any(!names(x) %in% c("average", "n_periods", "drop_high", "drop_low"))))) {
      stop("by_age entries take average, n_periods, drop_high and drop_low", call. = FALSE)
    }
    value <- function(key, default) if (key %in% names(x)) x[[key]] else default
    list(average = match.arg(value("average", "volume"),
                             c("volume", "simple", "regression", "geometric")),
         n_periods = exclusion_count(x[["n_periods"]], "n_periods", null_ok = TRUE),
         drop_high = exclusion_count(value("drop_high", 0), "drop_high"),
         drop_low = exclusion_count(value("drop_low", 0), "drop_low"))
  })
}

# The `exclude` argument as the binding takes it: NULL, or a list of
# equal-length vectors kind, origin_year, origin_month, age, valuation_year
# and valuation_month, NA where a kind does not use them. `exclude` is a
# data frame (or list) with a `kind` column ("link", "origin" or
# "valuation") and the columns its kinds need: `origin` (a year or a Date
# in the origin's period) and `age` (months) for "link", `origin` for
# "origin", `valuation` (a Date) for "valuation".
link_exclusion_frame <- function(exclude) {
  if (is.null(exclude)) return(NULL)
  if (!is.list(exclude) || is.null(exclude$kind) || !is.character(exclude$kind)) {
    stop("exclude must be NULL or a data frame with a character column `kind` ",
         "(\"link\", \"origin\" or \"valuation\")", call. = FALSE)
  }
  n <- length(exclude$kind)
  column <- function(name) {
    x <- exclude[[name]]
    if (is.null(x)) return(rep(NA, n))
    if (length(x) != n) stop(sprintf("exclude's %s must have one value per row", name), call. = FALSE)
    x
  }
  ym <- function(x, name, years_ok) {
    if (inherits(x, c("Date", "POSIXt"))) {
      lt <- as.POSIXlt(x)
      return(list(year = as.double(lt$year + 1900), month = as.double(lt$mon + 1)))
    }
    if (all(is.na(x))) return(list(year = rep(NA_real_, n), month = rep(NA_real_, n)))
    if (!years_ok || !is.numeric(x)) {
      stop(sprintf("exclude's %s must be %s", name,
                   if (years_ok) "years or Dates" else "Dates (a year would read as January)"),
           call. = FALSE)
    }
    list(year = as.double(x), month = ifelse(is.na(x), NA_real_, 1))
  }
  origin <- ym(column("origin"), "origin", TRUE)
  valuation <- ym(column("valuation"), "valuation", FALSE)
  age <- column("age")
  if (!all(is.na(age)) && !is.numeric(age)) {
    stop("exclude's age must be a number of months", call. = FALSE)
  }
  list(kind = as.character(exclude$kind), origin_year = origin$year,
       origin_month = origin$month, age = as.double(age),
       valuation_year = valuation$year, valuation_month = valuation$month)
}

#' Which link ratios the factors average
#'
#' The link ratios of one column that the development factors average, as
#' [chain_ladder()] with the same `average`, `n_periods`, `drop_high`,
#' `drop_low`, `exclude` and selected pattern keeps them. A fully selected
#' age may have no surviving links (Rust's `Development::kept_links`,
#' `docs/design/reserving-v02.md`, decision 40): a logical matrix, origins
#' by links (`"12-24"` and so on), `TRUE` where the link ratio is observed
#' and kept, `FALSE` where it is left out or not observed. An exhibit
#' strikes out the observed ones that are `FALSE`. Needs a single-segment
#' triangle.
#'
#' @inheritParams chain_ladder_fit
#' @param column The column, for a triangle with several.
#' @returns A logical matrix, origins by links.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' tri <- triangle(long, "year", "age", "paid")
#' kept_links(tri, exclude = data.frame(kind = "link", origin = 2019, age = 12))
kept_links <- function(triangle, column = NULL, average = "volume", n_periods = NULL,
                       drop_high = 0, drop_low = 0, exclude = NULL, ldf = NULL,
                       ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL,
                       ldf_underwriting = NULL, by_age = NULL) {
  column <- fit_column(triangle, column)
  args <- development_args(average, "log-linear", n_periods, drop_high, drop_low,
                           exclude = exclude, by_age = by_age)
  pattern <- ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting)
  out <- rust_result(triangle@ptr$kept_links(column, args$average, args$sigma, args$excl, pattern))
  n_links <- out$n_links
  n_origins <- if (n_links > 0) length(out$kept) / n_links else length(triangle@ptr$origins())
  ages <- triangle@ptr$development()
  origins <- triangle@ptr$origins()
  matrix(out$kept, nrow = n_origins, ncol = n_links, byrow = TRUE,
         dimnames = list(if (length(origins) == n_origins) origins else NULL,
                         if (length(ages) == n_links + 1)
                           paste0(utils::head(ages, -1), "-", utils::tail(ages, -1)) else NULL))
}

#' How an underwriting period's policies are written and earned
#'
#' The basis to which `ldf_underwriting` converts an accident-period
#' development pattern in [chain_ladder()] and the other methods that take
#' `ldf`. An underwriting period's exposure in its `t`-th accident month,
#' `e(t)`, is the writing convolved with a policy's earning by month, and
#' its share developed at age `a` from its start is `sum_t e(t) p(a - t)`,
#' `p` an accident month's (Rust's `SelectedPattern::to_underwriting_basis`).
#' The default, even writing over 12 months and 12-month policies, is the
#' parallelogram: the exposure is triangular over 24 months.
#'
#' @param writing `NULL` (the default, even writing over 12 months, an
#'   underwriting year's), or the share of the period's policies written in
#'   each month from its start, each written at an even rate through its
#'   month: finite, not negative, with a positive sum, scaled to sum to 1.
#'   The writing, its trailing zeros dropped, must be no longer than the
#'   triangle's origin period, within which its policies are written: on
#'   underwriting quarters give three months (`c(1, 1, 1)` for even
#'   writing); longer writing is an error at fit time.
#' @param policy_months Each policy's term in months, a whole number of at
#'   least 1; it earns evenly over the term.
#' @param reading How a pattern of accident periods longer than a month (an
#'   accident-year pattern) is read between its ages when they are not every
#'   month from 1 (`docs/design/reserving-v02.md`, decision 25): `"weibull"`
#'   (the default) or `"loglogistic"` fit that growth curve through the
#'   period averages (an accident year at age `a` reports the average of its
#'   twelve months) and correct it to the nearest monotone accident-month
#'   pattern whose averages are the given values exactly; increments may
#'   fall only within a span where the given pattern itself develops
#'   downward. `"ln-linear"` is the rule before this reading (linear from 0
#'   below the first age, `ln CDF` linear between ages), kept to reproduce
#'   earlier results: on a simulated parallelogram book it puts an
#'   underwriting year 31% too far developed at 12 months, where the Weibull
#'   is within 0.2% at every age. An accident-month pattern, and one given at
#'   every month, convert the same under every reading. A curve needs two or
#'   more given values.
#' @return An `underwriting_basis`: a list of `writing`, `policy_months`,
#'   `reading` and `exposure`, the share of the period's exposure in each
#'   accident month from its start, summing to 1.
#' @examples
#' b <- underwriting_basis()
#' length(b$exposure)
#' b$exposure[1] * 288
#' b$reading
#' underwriting_basis(reading = "ln-linear")$reading
#' @export
underwriting_basis <- function(writing = NULL, policy_months = 12,
                               reading = c("weibull", "loglogistic", "ln-linear")) {
  reading <- match.arg(reading)
  if (is.null(writing)) writing <- rep(1 / 12, 12)
  if (!is.numeric(writing)) stop("writing must be numeric", call. = FALSE)
  if (!is.numeric(policy_months) || length(policy_months) != 1 || is.na(policy_months)) {
    stop("policy_months must be a single number", call. = FALSE)
  }
  exposure <- reserving_result(underwriting_exposure_rust(as.double(writing),
                                                     as.double(policy_months)))
  structure(list(writing = as.double(writing), policy_months = as.double(policy_months),
                 reading = reading, exposure = exposure),
            class = "underwriting_basis")
}

#' @export
print.underwriting_basis <- function(x, ...) {
  cat(sprintf("<underwriting_basis> %d months of writing, %g-month policies, %s reading
",
              length(x$writing), x$policy_months,
              if (is.null(x$reading)) "weibull" else x$reading))
  invisible(x)
}

# A selected pattern as the binding takes it: NULL without `ldf`, or a list
# of `kind`, `ages`, `values`, `weight_ages` (NULL for one weight) and
# `weights`, `origin` (`ldf_origin`: NULL, or the grain of the origin
# periods the pattern was measured on) and `underwriting`
# (`ldf_underwriting`: NULL, or an `underwriting_basis()`). `ldf` is a named numeric vector (names are ages in months) or
# a data.frame with columns `age` and `value`; `ldf_weight` a number or a
# named numeric vector. The kind is required: age-to-age factors and factors
# to ultimate cannot be told apart.
ldf_pattern <- function(ldf, ldf_kind, ldf_weight, ldf_origin = NULL, ldf_underwriting = NULL) {
  default_weight <- is.numeric(ldf_weight) && length(ldf_weight) == 1 &&
    is.null(names(ldf_weight)) && isTRUE(ldf_weight == 1)
  if (is.null(ldf)) {
    if (!is.null(ldf_kind)) stop("ldf_kind is given without ldf", call. = FALSE)
    if (!default_weight) stop("ldf_weight is given without ldf", call. = FALSE)
    if (!is.null(ldf_origin)) stop("ldf_origin is given without ldf", call. = FALSE)
    if (!is.null(ldf_underwriting)) stop("ldf_underwriting is given without ldf", call. = FALSE)
    return(NULL)
  }
  kinds <- c("ldf", "cdf", "percent_developed")
  ldf_kind <- option_alias(ldf_kind, pattern_kind_aliases)
  if (is.null(ldf_kind)) {
    stop('ldf needs ldf_kind: "ldf" (age-to-age factors), "cdf" (factors to ultimate) or ',
         '"percent_developed"; age-to-age factors and factors to ultimate cannot be told apart',
         call. = FALSE)
  }
  if (!is.character(ldf_kind) || length(ldf_kind) != 1 || !ldf_kind %in% kinds) {
    stop(sprintf('ldf_kind must be "ldf", "cdf" or "percent_developed", got %s',
                 paste(deparse(ldf_kind), collapse = " ")), call. = FALSE)
  }
  values <- age_values(ldf, "ldf")
  if (is.numeric(ldf_weight) && length(ldf_weight) == 1 && is.null(names(ldf_weight))) {
    if (is.na(ldf_weight)) stop("ldf_weight must not be NA", call. = FALSE)
    weight <- list(weight_ages = NULL, weights = as.double(ldf_weight))
  } else {
    w <- age_values(ldf_weight, "ldf_weight")
    weight <- list(weight_ages = w$ages, weights = w$values)
  }
  if (!is.null(ldf_origin) && (!is.character(ldf_origin) || length(ldf_origin) != 1 ||
                               is.na(ldf_origin))) {
    stop('ldf_origin must be NULL or one of "M", "Q", "S" and "Y"', call. = FALSE)
  }
  if (!is.null(ldf_underwriting) && !inherits(ldf_underwriting, "underwriting_basis")) {
    stop("ldf_underwriting must be NULL or an underwriting_basis()", call. = FALSE)
  }
  underwriting <- if (is.null(ldf_underwriting)) NULL else
    list(writing = ldf_underwriting$writing, policy_months = ldf_underwriting$policy_months,
         reading = ldf_underwriting$reading)
  c(list(kind = ldf_kind, ages = values$ages, values = values$values), weight,
    list(origin = ldf_origin, underwriting = underwriting))
}

# Ages and values of a named numeric vector (names are ages in months) or a
# data.frame with columns `age` and `value`.
age_values <- function(x, arg) {
  if (is.data.frame(x)) {
    if (!all(c("age", "value") %in% names(x))) {
      stop(sprintf("%s as a data.frame needs the columns age and value", arg), call. = FALSE)
    }
    ages <- x$age
    values <- x$value
  } else if (is.numeric(x) && !is.null(names(x))) {
    ages <- suppressWarnings(as.numeric(names(x)))
    values <- unname(x)
  } else {
    stop(sprintf(paste("%s must be a named numeric vector, the names ages in months,",
                       "or a data.frame with columns age and value"), arg), call. = FALSE)
  }
  if (!is.numeric(ages) || anyNA(ages) || any(ages != round(ages)) || any(ages < 0)) {
    stop(sprintf("%s: every age must be a whole number of months", arg), call. = FALSE)
  }
  if (!is.numeric(values)) stop(sprintf("%s: every value must be a number", arg), call. = FALSE)
  list(ages = as.double(ages), values = as.double(values))
}

single_number <- function(x, arg) {
  if (!is.numeric(x) || length(x) != 1 || is.na(x)) {
    stop(sprintf("%s must be a single number", arg), call. = FALSE)
  }
  as.double(x)
}

# A single TRUE or FALSE; anything else (1, "TRUE", NA, a vector) is an error.
single_flag <- function(x, arg) {
  if (!is.logical(x) || length(x) != 1 || is.na(x)) {
    stop(sprintf("%s must be TRUE or FALSE", arg), call. = FALSE)
  }
  x
}

# NULL (not given) or a single number; a single NA is NULL.
optional_number <- function(x, arg) {
  if (is.null(x) || (length(x) == 1 && is.na(x))) return(NULL)
  single_number(x, arg)
}

# `light_refit` as Rust takes it: NULL for the model's default (model 2's
# light refit), 0 for FALSE (turned off), an empty vector for TRUE (4 chains
# of 150 warm-up and 250 kept draws), or c(chains, tune, draws).
light_refit_arg <- function(light_refit) {
  if (is.null(light_refit)) return(NULL)
  if (identical(light_refit, FALSE)) return(0)
  if (identical(light_refit, TRUE)) return(numeric(0))
  if (!is.numeric(light_refit) || length(light_refit) != 3 || anyNA(light_refit)) {
    stop("light_refit must be NULL, TRUE, FALSE or c(chains, tune, draws)", call. = FALSE)
  }
  as.numeric(light_refit)
}

# A tail property that is an age in months, or NULL when not given.
tail_age <- function(name) {
  S7::new_property(NULL | S7::class_integer, getter = function(self) self@ptr$params()[[name]])
}

#' Constant tail factor
#'
#' A given factor from the attachment age to ultimate, as
#' chainladder-python's `TailConstant`. Past the oldest age the factor is
#' spread over the following periods as `1 + x * decay^k`, the last factor
#' making up the difference; this shapes the factors past the attachment
#' ([chain_ladder_fit]'s `tail_ldf`), not the factor to ultimate. An
#' attachment before the oldest age replaces the estimated factors from
#' there. A plain number given as `tail` to [chain_ladder()] or [mack()] is
#' `tail_constant(tail)`.
#'
#' Properties: `factor`, `decay` and `attachment_age` (`NULL` for the
#' oldest age).
#'
#' @param factor Factor from the attachment age to ultimate; finite and
#'   positive (checked when the tail is fitted).
#' @param decay Share of each period's development kept in the next, from 0
#'   to 1.
#' @param attachment_age Age in months the factor attaches at (the first age
#'   at or after it), or `NULL` for the oldest age. An age at or before the
#'   youngest replaces every estimated factor (chainladder-python ignores
#'   such an attachment).
#' @returns A `tail_constant` object.
#' @seealso [tail_curve()], [tail_bondy()], [tail_log_linear()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' tri <- triangle(long, "year", "age", "paid")
#' fit <- chain_ladder(tri, tail = tail_constant(1.05, attachment_age = 36))
#' fit@ldf
#' fit@tail
#' fit@tail_ldf
tail_constant <- S7::new_class(
  "tail_constant",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReservingTail"),
    factor = S7::new_property(S7::class_double, getter = function(self) self@ptr$params()$factor),
    decay = S7::new_property(S7::class_double, getter = function(self) self@ptr$params()$decay),
    attachment_age = tail_age("attachment_age")
  ),
  constructor = function(factor = 1, decay = 0.5, attachment_age = NULL) {
    ptr <- reserving_result(ReservingTail$constant(
      single_number(factor, "factor"), single_number(decay, "decay"),
      optional_number(attachment_age, "attachment_age")
    ))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Curve-fitted tail
#'
#' A curve fitted to the estimated factors and extrapolated, as
#' chainladder-python's `TailCurve`. Factors above 1.00001 in the fit
#' period are regressed by least squares: `log(f - 1)` on the 1-based
#' development index `k` (`"exponential"`) or on `log(k)`
#' (`"inverse_power"`, a heavier tail). The fitted curve replaces the
#' factors from the attachment age on and runs `extrap_periods` periods past
#' the oldest age. The Hoerl, Sherman and growth shapes are fitted to the
#' same factors as [development_curve_fit()] fits them; chainladder-python has
#' only the first two.
#'
#' Properties: `curve`, `fit_period` (two ages, `NA` for an open end),
#' `extrap_periods` and `attachment_age` (`NULL` for the oldest age).
#'
#' @param curve `"exponential"`, `"inverse_power"`, `"hoerl"`, `"sherman"`,
#'   `"loglogistic"` or `"weibull"`, as in [development_curve_fit()].
#' @param fit_period The ages in months whose factors enter the fit, from
#'   the last age at or before the first (inclusive) to the last age at or
#'   before the second (exclusive), as chainladder-python reads them; `NA`
#'   for an open end, `NULL` fits every factor.
#' @param extrap_periods Number of periods past the oldest age the curve is
#'   extrapolated; a whole number.
#' @param attachment_age Age in months the curve attaches at (the first age
#'   at or after it), or `NULL` for the oldest age.
#' @returns A `tail_curve` object.
#' @seealso [tail_constant()], [tail_bondy()], [tail_log_linear()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' tri <- triangle(long, "year", "age", "paid")
#' chain_ladder(tri, tail = tail_curve())@tail
#' chain_ladder(tri, tail = tail_curve("inverse_power", fit_period = c(12, NA)))@tail
tail_curve <- S7::new_class(
  "tail_curve",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReservingTail"),
    curve = S7::new_property(S7::class_character, getter = function(self) self@ptr$params()$curve),
    fit_period = S7::new_property(S7::class_integer, getter = function(self) {
      p <- self@ptr$params()
      c(if (is.null(p$fit_from)) NA_integer_ else p$fit_from,
        if (is.null(p$fit_to)) NA_integer_ else p$fit_to)
    }),
    extrap_periods = S7::new_property(S7::class_integer, getter = function(self) {
      as.integer(self@ptr$params()$extrap_periods)
    }),
    attachment_age = tail_age("attachment_age")
  ),
  constructor = function(curve = c("exponential", "inverse_power", "hoerl", "sherman",
                                   "loglogistic", "weibull"), fit_period = NULL,
                         extrap_periods = 100, attachment_age = NULL) {
    curve <- match.arg(curve)
    if (is.null(fit_period)) fit_period <- c(NA, NA)
    if (length(fit_period) != 2 || !(is.numeric(fit_period) || all(is.na(fit_period)))) {
      stop("fit_period must be two ages in months, NA for an open end", call. = FALSE)
    }
    ptr <- reserving_result(ReservingTail$curve(
      curve, optional_number(fit_period[1], "fit_period"), optional_number(fit_period[2], "fit_period"),
      single_number(extrap_periods, "extrap_periods"), optional_number(attachment_age, "attachment_age")
    ))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' Bondy tail
#'
#' The (generalized) Bondy tail, as chainladder-python's `TailBondy`. Each
#' log factor from `earliest_age` on is taken as `b` times the one before
#' it, `b` fitted by least squares. The fitted factors are `f0^(b^j)` from
#' the factor `f0` at `earliest_age`, and those past the next one multiply
#' to the last fitted factor raised to `b / (1 - b)`. With the default
#' `earliest_age` (the age of the last factor) `b` is 1/2 and the tail
#' repeats the last factor: the classic Bondy method.
#'
#' The exponent is the exact least-squares optimum. chainladder-python's
#' optimizer stops early, so its generalized Bondy factors differ in about
#' the fifth significant digit.
#'
#' Properties: `earliest_age` and `attachment_age` (`NULL` for the age of
#' the last factor).
#'
#' @param earliest_age First age in months whose factor enters the fit (the
#'   last age at or before it, as chainladder-python reads it), or `NULL`
#'   for the age of the last factor.
#' @param attachment_age The factor from this age (the last age at or before
#'   it) to the next is kept and the fitted ones replace those after it;
#'   `NULL` is the age of the last factor. Not before `earliest_age`.
#' @returns A `tail_bondy` object.
#' @seealso [tail_constant()], [tail_curve()], [tail_log_linear()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' tri <- triangle(long, "year", "age", "paid")
#' fit <- chain_ladder(tri, tail = tail_bondy())
#' fit@tail
#' chain_ladder(tri, tail = tail_bondy(earliest_age = 12))@tail
tail_bondy <- S7::new_class(
  "tail_bondy",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ReservingTail"),
    earliest_age = tail_age("earliest_age"),
    attachment_age = tail_age("attachment_age")
  ),
  constructor = function(earliest_age = NULL, attachment_age = NULL) {
    ptr <- reserving_result(ReservingTail$bondy(
      optional_number(earliest_age, "earliest_age"), optional_number(attachment_age, "attachment_age")
    ))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

#' R ChainLadder's log-linear tail
#'
#' R ChainLadder's `MackChainLadder(tail = TRUE)` rule, its `tailfactor()`
#' function, with its quirks: when the third- and second-last factors
#' multiply to more than 1.0001, `log(f - 1)` is regressed on the
#' development index over the factors above 1 and the next 100
#' extrapolated factors are multiplied; otherwise the tail is 1. A tail
#' above 2 is reset to 1. The tail is a single factor to ultimate.
#'
#' @returns A `tail_log_linear` object.
#' @seealso [tail_constant()], [tail_curve()], [tail_bondy()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' m <- mack(triangle(long, "year", "age", "paid"), tail = tail_log_linear())
#' m@tail
#' m@tail_sigma
#' m@standard_error
tail_log_linear <- S7::new_class(
  "tail_log_linear",
  package = "prospicio",
  properties = list(ptr = S7::new_S3_class("ReservingTail")),
  constructor = function() S7::new_object(S7::S7_object(), ptr = ReservingTail$log_linear())
)

tail_classes <- function() list(tail_constant, tail_curve, tail_bondy, tail_log_linear)

# The ReservingTail pointer of a `tail` argument: a number (a constant
# factor) or a tail estimator.
tail_ptr <- function(tail) {
  for (cls in tail_classes()) if (S7::S7_inherits(tail, cls)) return(tail@ptr)
  if (!is.numeric(tail) || length(tail) != 1 || is.na(tail)) {
    stop("tail must be a single number, tail_constant(), tail_curve(), tail_bondy() or ",
         "tail_log_linear()", call. = FALSE)
  }
  tail_constant(tail)@ptr
}

tail_print <- function(x, ...) {
  props <- S7::props(x)
  props$ptr <- NULL
  args <- vapply(names(props), function(n) paste(n, "=", deparse(props[[n]], control = NULL)), "")
  cat(sprintf("%s(%s)\n", S7::S7_class(x)@name, paste(args, collapse = ", ")))
  invisible(x)
}
S7::method(print, tail_constant) <- tail_print
S7::method(print, tail_curve) <- tail_print
S7::method(print, tail_bondy) <- tail_print
S7::method(print, tail_log_linear) <- tail_print

#' Chain ladder
#'
#' Projects each origin's latest cumulative value to ultimate with
#' age-to-age factors estimated from the triangle and a tail factor. The
#' factors are Mack's weighted regressions: `average = "volume"` is the
#' volume-weighted chain-ladder factor (Mack's `alpha = 1`), `"simple"` the
#' mean of the link ratios (`alpha = 0`) and `"regression"` least squares
#' through the origin (`alpha = 2`). Results match R ChainLadder's
#' `MackChainLadder()` and chainladder-python
#' (`validation/reference/reserving_chainladder_r.csv`).
#'
#' Every segment of the triangle is fitted on its own. Per-origin
#' properties run over the origins of each segment in turn, like the rows
#' of `as.data.frame()`, and are named by origin, or by `"segment /
#' origin"` (key values joined by `" / "`) when there are several segments;
#' a single-segment fit has one value per origin.
#'
#' Development past the oldest age is a tail: a given factor, or one
#' estimated by [tail_constant()], [tail_curve()], [tail_bondy()] or
#' [tail_log_linear()] (`validation/reference/reserving_tails_python.csv`
#' and `reserving_tails_r.csv`). A tail attached before the oldest age
#' replaces the estimated factors from there.
#'
#' A selected development pattern (`ldf`, with `ldf_kind` and
#' `ldf_weight`) replaces, or blends with, the factors estimated from the
#' triangle at the ages it gives; the other ages stay estimated, so a
#' benchmark for the immature ages only is a partial pattern. Its values
#' are age-to-age factors (any ages but the oldest: development past it is
#' the tail's), or factors to ultimate or percents developed, which select
#' the factors between the first age and the last (`cdf[a] / cdf[next
#' age]`); one factor to ultimate (or percent developed) is the tail from
#' its age, so it is given at the oldest age, with no `tail` and
#' `ldf_weight` 1, and on a triangle observed at one age it is the whole
#' projection. A development age they skip is interpolated: between
#' two given ages `b < c`, `log(cdf)` is linear in the age, so the factor
#' from `a` to the next age `a'` is `(cdf[b] / cdf[c])^((a' - a) / (c - b))`
#' (percents developed are converted to factors to ultimate first).
#' A cumulative pattern's level at its last age selects nothing. With no
#' `tail` (1) and a last age that is the oldest, the level is the tail: a
#' constant tail factor equal to the factor to ultimate there (1 over the
#' percent developed), with no parameter error, as chainladder-python's
#' `DevelopmentConstant` keeps it; `pattern_tail` reports it. Otherwise
#' the level is rescaled to the factors and tail in use, and
#' `pattern_rescale` reports the factor that multiplies the given percents
#' developed (and divides the given factors to ultimate) to reconcile the
#' level at the last age, so that a pattern given to the oldest age with a
#' tail, rescaled, times the tail is 100%.
#' At earlier ages the rescaled values are the projection's only where the
#' links are fully selected; with a blend, read `cdf` for the percents in
#' use. With a weight `w`, the factor used is
#' `w * selected + (1 - w) * estimated`. A selected factor at or after a
#' tail's attachment age is an error. In [mack()] and the bootstraps a
#' selected factor carries no parameter error and a blended one `1 - w`
#' times the estimate's, while the process error stays the triangle's: a
#' supplied pattern lowers the reported uncertainty, and a wrong benchmark
#' is not reflected in it. Results match chainladder-python's
#' `DevelopmentConstant` (`validation/reference/reserving_patterns_python.csv`).
#'
#' Properties of the fit, per origin: `latest`, `ultimate`, `reserve`; per
#' link (named `"12-24"` and so on): `ldf` (the selected factors, which the
#' projection uses: the estimated ones or a selected pattern's, replaced by
#' the tail's from its attachment age), `estimated_ldf` (the factors as
#' estimated, before a pattern or the tail replaced any), `sigma` (with
#' unestimable ones interpolated), `std_err` (of the factors used, `1 -
#' ldf_weight` times `estimated_std_err`), `estimated_std_err`,
#' `selected_ldf` (the pattern's age-to-age factors, `NA` where it selects
#' none), `ldf_weight` (0 where none is selected) and `blended_ldf` (the
#' factors before the tail); `pattern_rescale` (`NULL` for an age-to-age
#' pattern or none) and `pattern_tail` (the tail a cumulative pattern to
#' the oldest age implies with no `tail`; `NULL` otherwise); `n_links` (how many link ratios each factor averaged, after
#' the exclusions) and `excluded` (whether `n_periods`, `drop_high` or
#' `drop_low` left out a link ratio at some age); per age: `cdf` (age to ultimate, including the tail); the
#' tail: `tail` (the factor from the oldest age to ultimate),
#' `tail_attachment_age` (the age from which `ldf` holds the tail's
#' factors; the oldest age when it replaced none), `tail_ldf` (the factors
#' past the oldest age, which multiply to `tail`: one per development
#' period of the next year and one to ultimate, or a single one for
#' [tail_log_linear()]), `tail_sigma` and `tail_std_err` (the tail's
#' variance parameter and standard error, extrapolated log-linearly; 0
#' without a tail, a factor of 1; a tail below 1 is read where a tail of
#' 1.001 would be, as chainladder-python does); and `keys`, `index` (one
#' row per segment, as a triangle's), `origins`, `development`, `alpha` (`NaN`
#' for geometric or mixed averages), `total_ultimate` and
#' `total_reserve` (summed over segments). The
#' per-link, per-age and tail properties need a single-segment fit: with
#' several segments use [development_frame()] (`ldf`, `cdf`, `sigma` and
#' `std_err`; the oldest age has the tail as its `cdf`), [totals_frame()]
#' (`tail`, `tail_sigma` and `tail_std_err`) or [segment()].
#' `as.data.frame()` gives one row per segment and origin, [totals_frame()]
#' one per segment.
#'
#' @param triangle A [triangle], with any number of segments, or, for
#'   `chain_ladder()`, a [latest_valuation] (a latest diagonal on its own).
#' @param column Name of the column to fit; by default the only one. Not
#'   given for a latest valuation.
#' @param average `"volume"`, `"simple"`, `"regression"` or `"geometric"`.
#'   `"geometric"` is the geometric mean of the link ratios: it gives the
#'   factors only, with no sigma or standard error, so [mack()] and the
#'   bootstraps reject it.
#' @param sigma_interpolation How a variance parameter that cannot be
#'   estimated (an age with a single link ratio) is filled in:
#'   `"log-linear"` (regress `log(sigma)` on age and extrapolate, the
#'   default of R ChainLadder) or `"mack"` (Mack 1993).
#' @param tail Development past the oldest age: a number, the factor from
#'   the oldest age to ultimate (1 means no tail), or a [tail_constant()],
#'   [tail_curve()], [tail_bondy()] or [tail_log_linear()].
#' @param ldf A selected development pattern (above): a numeric vector
#'   named by age in months, or a data.frame with columns `age` and
#'   `value`. `NULL` (the default) estimates every factor. Ages off the
#'   triangle's (or latest valuation's) ages are read on the pattern's own ages,
#'   `log(cdf)` linear between them, and what the pattern gives past the
#'   oldest age folds into a constant tail at full weight
#'   (`docs/design/reserving-v02.md`, decision 18). Adding one off-grid
#'   age to a sparse age-to-age pattern changes how its other factors are
#'   read: each factor then runs to the pattern's next age, not the
#'   triangle's. On RAA, `c("12" = 1.5, "18" = 1.1, "36" = 1.2)` selects
#'   1.5484 from 12 to 24 months, where `c("12" = 1.5, "36" = 1.2)` selects
#'   1.5; nothing warns of this.
#' @param ldf_kind How `ldf` is expressed: `"ldf"` (age-to-age factors),
#'   `"cdf"` (factors to ultimate)
#'   or `"percent_developed"`, each finite and positive and in any order.
#'   Required with `ldf`, since age-to-age factors and factors to ultimate
#'   cannot be told apart.
#' @param ldf_weight The weight `w` on each selected factor, from 0 (the
#'   estimate) to 1 (the selection, the default): a number for every
#'   selected factor, or a numeric vector named by age (the age that starts
#'   the factor's link), the others fully selected.
#' @param ldf_origin `NULL` (the default), or the grain (`"M"`, `"Q"`, `"S"`
#'   or `"Y"`) of the origin periods `ldf` was measured on, when it differs
#'   from the triangle's or latest valuation's: a pattern of accident months read
#'   for accident years, say. The pattern is averaged over the origin
#'   period with exposure even through it
#'   (`SelectedPattern::averaged_over_origins`), exact up to the pattern's
#'   end, with development deferred past it; a constant tail from the
#'   monthly pattern is the safer choice there. Equal to the target's
#'   grain, it changes nothing. It needs one `ldf_weight` for every
#'   factor, not one by age, and the averaged pattern cannot be weighted by
#'   age from R. With `ldf_underwriting` it is the grain of the accident
#'   periods `ldf` is converted from instead.
#' @param ldf_underwriting `NULL` (the default), or an [underwriting_basis()]
#'   to which `ldf`, an accident-period pattern, is converted for the
#'   target's underwriting periods: an underwriting year's share developed
#'   at age `a` from its start is `sum_t e(t) p(a - t)`, with `e` its
#'   exposure by accident month and `p` an accident month's
#'   (`SelectedPattern::to_underwriting_basis`). `ldf` is on accident
#'   periods of `ldf_origin`, or of the target's origin grain without it:
#'   an accident-year pattern on underwriting-year origins needs no
#'   `ldf_origin`. An accident-month pattern (`ldf_origin = "M"`) converts
#'   under any writing and term; a pattern of longer accident periods needs
#'   a policy term that is a whole multiple of them or writing even within
#'   each of them. Given at every month from 1 it is exact; at other ages
#'   (annual ones, say) it is read between them as the basis's `reading`
#'   says: by default the Weibull fitted through the period averages and
#'   corrected to the nearest monotone accident-month pattern whose averages
#'   are the given values exactly, within 0.2% of a simulated parallelogram
#'   book at every age, or by the rule above with `reading = "ln-linear"`
#'   (31% too much developed at 12 months on that book). The result runs
#'   past `ldf`'s end by the writing months plus
#'   the policy term less the accident period (12 months for an
#'   accident-year pattern under the default, 23 for an accident-month
#'   one), and a constant tail from `ldf`'s own tail is the safer choice
#'   there. The writing must be no longer than the target's origin period
#'   (the default's 12 months suit underwriting years only; on underwriting
#'   quarters give `underwriting_basis(c(1, 1, 1))`), or the fit is an
#'   error.
#' @param development For a [latest_valuation] only: a [chain_ladder_fit] (or a
#'   fit with `@chain_ladder`) whose development projects each segment, as
#'   [to_chain_ladder()] freezes it. The method then takes no `ldf`, no
#'   `tail` other than 1 and no link ratio exclusions. The source's factors
#'   are read at each origin's own age, as fitted, with no `ldf_origin`: a
#'   source fitted on another origin grain (accident quarters for a
#'   latest valuation of accident years, say) goes through [to_chain_ladder()]
#'   instead, with `ldf_origin` added to the arguments it returns, one
#'   segment at a time.
#' @param segment_map With `development`: `NULL` to take each segment's
#'   development from the source segment of the same label (a source of
#'   one segment serves every segment), or a named character vector from a
#'   segment of the latest valuation to one of the source, each label its key
#'   values joined by `" / "`.
#' @param by_age A list named by starting month, e.g.
#'   `list("12" = list(average = "simple", n_periods = 5))`. Each entry defaults to
#'   volume weighting over all periods with `drop_high` and `drop_low` both zero.
#'   Other ages use the model settings. Mack and the bootstraps accept volume,
#'   simple and regression averages.
#' @param n_periods,drop_high,drop_low Which link ratios the factor at each
#'   age averages. `n_periods` keeps the latest `n_periods` calendar
#'   diagonals (`NULL`, the default, keeps every one; an age with fewer
#'   links uses all of them). Then the `drop_high` highest and `drop_low`
#'   lowest of the kept ratios are left out, except at an age where that
#'   would leave none. Whole numbers from 0 (`n_periods` from 1); the
#'   defaults exclude nothing. [mack()], the bootstraps and the one-year
#'   views accept them (the bootstraps and views keep the link ratios that
#'   the observed triangle keeps), and [claims_development_result()]
#'   rejects any of them, even one that removes nothing. The fit's
#'   `n_links` and `excluded` report what was used.
#' @param exclude `NULL` (the default), or link ratios to leave out by name,
#'   before `n_periods` and the drops (which rank only the rest): a data
#'   frame with a `kind` column and the columns its kinds need. `"link"`
#'   leaves out one origin's link from `age` months to the next age,
#'   `"origin"` every link of `origin`, `"valuation"` every link whose
#'   starting cell is valued at `valuation` (chainladder-python's
#'   `drop_valuation`). `origin` is a year or any Date in the origin's
#'   period, `valuation` a Date; unused columns are `NA`. For example
#'   `data.frame(kind = "link", origin = 1982, age = 12)`. [mack()] and the
#'   bootstraps take the same argument, so the standard errors follow it.
#'   An exclusion that names no observed link ratio is an error, and so is
#'   an age left with none, unless `ldf` fully selects that age.
#'   [kept_links()] shows which link ratios are kept.
#' @param ptr A `ChainLadderFit` pointer; used internally.
#' @returns A `chain_ladder_fit` object.
#' @seealso [mack()] for standard errors, [segment()] for one segment.
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2020, 2021, 2021, 2022),
#'                    age = c(12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 110, 170, 120))
#' fit <- chain_ladder(triangle(long, "year", "age", "paid"), tail = 1.05)
#' fit@ldf
#' fit@reserve
#' fit@total_reserve
#' chain_ladder(triangle(long, "year", "age", "paid"), tail = tail_bondy())@tail
#'
#' # Every line of business at once.
#' by_lob <- rbind(transform(long, lob = "auto"), transform(long, lob = "home", paid = paid / 2))
#' fits <- chain_ladder(triangle(by_lob, "year", "age", "paid", keys = "lob"))
#' fits@reserve
#' as.data.frame(fits)
#' totals_frame(fits)
#'
#' # A benchmark for the immature ages only: 50% developed at 12 months and
#' # 80% at 24 select the factor 1.6 from 12 to 24; 24 to 36 stays estimated.
#' bench <- chain_ladder(triangle(long, "year", "age", "paid"),
#'                       ldf = c("12" = 0.5, "24" = 0.8), ldf_kind = "percent_developed")
#' bench@ldf
#' bench@estimated_ldf
#' bench@pattern_rescale
#' # Half credibility on the benchmark.
#' chain_ladder(triangle(long, "year", "age", "paid"), ldf = c("12" = 0.5, "24" = 0.8),
#'              ldf_kind = "percent_developed", ldf_weight = 0.5)@ldf
chain_ladder_fit <- S7::new_class(
  "chain_ladder_fit",
  package = "prospicio",
  properties = c(
    list(ptr = S7::new_S3_class("ChainLadderFit")),
    chain_ladder_properties(function(self) self@ptr)
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

#' @rdname chain_ladder_fit
#' @export
chain_ladder <- function(triangle, column = NULL, average = "volume",
                         sigma_interpolation = "log-linear", tail = 1, ldf = NULL,
                         ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL, n_periods = NULL,
                         drop_high = 0, drop_low = 0, development = NULL, segment_map = NULL,
                         exclude = NULL, by_age = NULL) {
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low,
                           exclude = exclude, by_age = by_age)
  pattern <- ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting)
  if (is_latest_valuation(triangle)) {
    if (length(by_age)) stop("by_age needs a triangle with observed links", call. = FALSE)
    return(chain_ladder_fit(ptr = latest_valuation_fit(triangle, "chain_ladder", list(), args, tail,
                                                       pattern, development, segment_map,
                                                       !is.null(column))))
  }
  no_development(development, segment_map)
  column <- fit_column(triangle, column)
  ptr <- reserving_result(triangle@ptr$chain_ladder(column, args$average, args$sigma, args$excl,
                                               tail_ptr(tail), pattern))
  chain_ladder_fit(ptr = ptr)
}

#' Mack chain ladder
#'
#' Mack's distribution-free chain ladder (Mack 1993, 1999): the chain-ladder
#' projection plus the process and parameter standard errors of each
#' origin's reserve and of the total, as R ChainLadder's
#' `MackChainLadder()`. Needs at least three development ages, and every
#' sigma estimable or fillable by `sigma_interpolation`. Every segment of
#' the triangle is fitted on its own.
#'
#' A tail other than 1 is one more development step, from the oldest age to
#' ultimate, with its own sigma and standard error, as
#' `MackChainLadder(tail = ..., tail.sigma = ..., tail.se = ...)`; unless
#' given, both are extrapolated log-linearly (R's `tail_SE`). Every origin,
#' the oldest included, then carries the tail's risk. Without a tail (the
#' default) the fit is R's `MackChainLadder(tail = FALSE)`. A tail below 1
#' follows chainladder-python: it scales the ultimates and carries the risk
#' read where a tail of 1.001 would be. R's `MackChainLadder()` ignores a
#' tail below 1 altogether.
#'
#' The fit has the properties of a [chain_ladder_fit] (and the fit itself
#' as `m@chain_ladder`), plus `alpha_by_age` (the regression exponent of each
#' link), per origin `process_risk`, `parameter_risk`
#' and `standard_error`, and `total_process_risk`, `total_parameter_risk`,
#' `total_standard_error` and `total_cv` (the total standard error over the
#' total reserve). Risks are standard errors, not variances. Its
#' `tail_sigma` and `tail_std_err` are the values used, given or
#' extrapolated. The totals' risks need a single-segment fit: with several
#' segments use [totals_frame()], which has them per segment, or
#' [segment()]. [claims_development_result()] gives Merz and Wuthrich's
#' one-year view of a single-segment fit without a tail.
#'
#' With a selected pattern (`ldf`), a selected factor is taken as known: its
#' parameter risk is `1 - w` times Mack's (none for a fully selected
#' factor), checked against R's `MackChainLadder()` on the triangle's own
#' factors (`validation/tests/reserving_patterns.rs`); the process risk
#' keeps the triangle's sigmas, around the factors used. A supplied pattern
#' therefore lowers the reported standard errors. [claims_development_result()]
#' takes the pattern too: with weights strictly between 0 and 1 its calendar
#' years need not add up to Mack's. A tail implied by a cumulative pattern
#' with no `tail` ([chain_ladder()]'s `pattern_tail`) has no parameter
#' error (`tail_std_err` 0 unless given), and its sigma is extrapolated as
#' a constant tail's unless `tail_sigma` is given.
#'
#' @inheritParams chain_ladder_fit
#' @param tail_sigma The tail's sigma (R's `tail.sigma`), or `NULL` to
#'   extrapolate it. Unused when the tail factor is 1.
#' @param tail_std_err The tail factor's standard error (R's `tail.se`), or
#'   `NULL` to extrapolate it. Unused when the tail factor is 1.
#' @returns A `mack_fit` object.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' m <- mack(triangle(long, "year", "age", "paid"))
#' m@standard_error
#' m@total_cv
#' as.data.frame(m)
#'
#' # With R ChainLadder's tail = TRUE rule.
#' mack(triangle(long, "year", "age", "paid"), tail = tail_log_linear())@total_standard_error
mack_fit <- S7::new_class(
  "mack_fit",
  package = "prospicio",
  properties = c(
    list(ptr = S7::new_S3_class("MackFit"), chain_ladder = chain_ladder_fit),
    chain_ladder_properties(function(self) self@chain_ladder@ptr),
    list(
      alpha_by_age = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$alpha_by_age()
      }),
      process_risk = S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(self@ptr$process_risk(), origin_names(self@chain_ladder@ptr))
      }),
      parameter_risk = S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(self@ptr$parameter_risk(), origin_names(self@chain_ladder@ptr))
      }),
      standard_error = S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(self@ptr$standard_error(), origin_names(self@chain_ladder@ptr))
      }),
      total_process_risk = S7::new_property(S7::class_double, getter = function(self) {
        reserving_result(self@ptr$total_process_risk(), call = NULL)
      }),
      total_parameter_risk = S7::new_property(S7::class_double, getter = function(self) {
        reserving_result(self@ptr$total_parameter_risk(), call = NULL)
      }),
      total_standard_error = S7::new_property(S7::class_double, getter = function(self) {
        reserving_result(self@ptr$total_standard_error(), call = NULL)
      }),
      total_cv = S7::new_property(S7::class_double, getter = function(self) {
        reserving_result(self@ptr$total_cv(), call = NULL)
      })
    )
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr, chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()))
  }
)

#' @rdname mack_fit
#' @export
mack <- function(triangle, column = NULL, average = "volume", sigma_interpolation = "log-linear",
                 tail = 1, tail_sigma = NULL, tail_std_err = NULL, ldf = NULL, ldf_kind = NULL,
                 ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL, n_periods = NULL, drop_high = 0, drop_low = 0,
                 exclude = NULL, by_age = NULL) {
  column <- fit_column(triangle, column)
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low,
                           exclude = exclude, by_age = by_age)
  ptr <- reserving_result(triangle@ptr$mack(
    column, args$average, args$sigma, args$excl, tail_ptr(tail),
    optional_number(tail_sigma, "tail_sigma"), optional_number(tail_std_err, "tail_std_err"),
    ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting)
  ))
  mack_fit(ptr = ptr)
}

#' Munich chain ladder: paid and incurred developed together
#'
#' The Munich chain ladder of Quarg and Mack (2004), as R ChainLadder's
#' `MunichChainLadder()` and chainladder-python's `MunichAdjustment`
#' (`docs/design/reserving-v02.md`, decision 33). Paid `P` and incurred
#' `I` are two columns of one triangle, observed at the same cells. Each
#' has Mack's volume-weighted model, and each age its ratios `q = sum P /
#' sum I` and `q_inverse = sum I / sum P` with their deviations
#' `rho_incurred` and `rho_paid` (an unestimable one extrapolated
#' log-linearly, as R does). The link-ratio residuals, regressed through
#' the origin on the ratio residuals, give the slopes `lambda_paid` and
#' `lambda_incurred`, and the projection corrects each step's factor by
#' `lambda * sigma / rho` times how far the origin's projected ratio sits
#' from its average, so the two ultimates come together. With both lambdas
#' 0 the projections are the separate chain ladders; when the ratios carry
#' no information (incurred a fixed multiple of paid) the lambdas are 0.
#' A tail is one more step with the tail's factor and sigma.
#'
#' R's `MunichChainLadder()` with its default `est.sigmaP = "log-linear"`
#' falls back to Mack's rule with a warning when the log-linear model of
#' sigma is poor, as on its `MCLpaid` and `MCLincurred`; prospicio does
#' not fall back, so give `sigma_interpolation_paid = "mack"` and
#' `sigma_interpolation_incurred = "mack"` to reproduce it there. The
#' default reproduces chainladder-python's `MunichAdjustment` on
#' `Development()`.
#'
#' The fit has per origin `latest_paid`, `latest_incurred`, `latest_ratio`,
#' `ultimate_paid`, `ultimate_incurred`, `ultimate_ratio`, `reserve_paid`
#' (paid ultimate minus latest paid), `ibnr_incurred` (incurred ultimate
#' minus latest incurred) and the separate chain ladders'
#' `chain_ladder_paid` and `chain_ladder_incurred`; the totals
#' `total_ultimate_paid` and `total_ultimate_incurred`; per age `q`,
#' `q_inverse`, `rho_paid` and `rho_incurred`; `lambda_paid`,
#' `lambda_incurred`, `n_residuals_paid` and `n_residuals_incurred` (the
#' pairs behind each lambda: fewer for a column whose sigma is 0 at a link,
#' whose residuals there are 0/0, as in R); and Mack's model of each column
#' alone as `mack_paid` and `mack_incurred` ([mack_fit]). Per-age values and
#' the lambdas need a single-segment fit: with several segments use
#' [development_frame()], [totals_frame()] or [segment()].
#' `as.data.frame()` gives one row per segment and origin.
#'
#' @param triangle A [triangle] holding both columns.
#' @param paid,incurred The paid and incurred column names.
#' @param sigma_interpolation_paid,sigma_interpolation_incurred How each
#'   column's unestimable sigma is filled in: `"log-linear"` (the default)
#'   or `"mack"` (R's `est.sigmaP` and `est.sigmaI`).
#' @param tail_paid,tail_incurred Each column's tail, as [mack()]'s `tail`
#'   (R's `tailP` and `tailI`); none by default.
#' @param terminal_sigmas Optional pair of finite non-negative sigmas for
#'   the last link, paid then incurred. Supply them only with one observed
#'   ratio at that link and no tail. For example, `c(0.1, 0.1)` reproduces
#'   the rounded Lloyd's Munich point estimates of Liu and Verrall (2010),
#'   Table 8. By default each column uses its chosen interpolation.
#' @param ptr Internal: the Rust fit.
#' @returns A `munich_fit` object.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130),
#'                    incurred = c(160, 175, 172, 171, 150, 190, 185, 200, 185, 210))
#' tri <- triangle(long, "year", "age", c("paid", "incurred"))
#' m <- munich_chain_ladder(tri)
#' m@ultimate_paid
#' m@ultimate_ratio
#' as.data.frame(m)
munich_fit <- S7::new_class(
  "munich_fit",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        p <- self@ptr
        names <- if (p$n_segments() > 1) paste(p$row_segments(), p$origins(), sep = " / ") else p$origins()
        stats::setNames(f(p), names)
      })
    }
    per_age <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        v <- rust_result(f(self@ptr), call = NULL)
        stats::setNames(v, rust_result(self@ptr$development(), call = NULL))
      })
    }
    one <- function(f, cls = S7::class_double) {
      S7::new_property(cls, getter = function(self) rust_result(f(self@ptr), call = NULL))
    }
    list(
      ptr = S7::new_S3_class("MunichFit"),
      keys = S7::new_property(S7::class_character, getter = function(self) self@ptr$keys()),
      origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
      development = one(function(p) p$development(), S7::class_integer),
      latest_paid = by_origin(function(p) p$latest_paid()),
      latest_incurred = by_origin(function(p) p$latest_incurred()),
      latest_ratio = by_origin(function(p) p$latest_ratio()),
      ultimate_paid = by_origin(function(p) p$ultimate_paid()),
      ultimate_incurred = by_origin(function(p) p$ultimate_incurred()),
      ultimate_ratio = by_origin(function(p) p$ultimate_ratio()),
      reserve_paid = by_origin(function(p) p$reserve_paid()),
      ibnr_incurred = by_origin(function(p) p$ibnr_incurred()),
      chain_ladder_paid = by_origin(function(p) p$chain_ladder_paid()),
      chain_ladder_incurred = by_origin(function(p) p$chain_ladder_incurred()),
      total_ultimate_paid = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$total_ultimate_paid()
      }),
      total_ultimate_incurred = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$total_ultimate_incurred()
      }),
      lambda_paid = one(function(p) p$lambda_paid()),
      lambda_incurred = one(function(p) p$lambda_incurred()),
      n_residuals_paid = one(function(p) p$n_residuals_paid(), S7::class_integer),
      n_residuals_incurred = one(function(p) p$n_residuals_incurred(), S7::class_integer),
      q = per_age(function(p) p$q()),
      q_inverse = per_age(function(p) p$q_inverse()),
      rho_paid = per_age(function(p) p$rho_paid()),
      rho_incurred = per_age(function(p) p$rho_incurred()),
      mack_paid = S7::new_property(S7::class_any, getter = function(self) {
        mack_fit(ptr = self@ptr$mack_paid())
      }),
      mack_incurred = S7::new_property(S7::class_any, getter = function(self) {
        mack_fit(ptr = self@ptr$mack_incurred())
      })
    )
  }),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

#' @rdname munich_fit
#' @export
munich_chain_ladder <- function(triangle, paid = "paid", incurred = "incurred",
                                sigma_interpolation_paid = "log-linear",
                                sigma_interpolation_incurred = "log-linear",
                                tail_paid = 1, tail_incurred = 1, terminal_sigmas = NULL) {
  check_triangle(triangle)
  sigma <- c("log-linear", "mack")
  ptr <- rust_result(triangle@ptr$munich_chain_ladder(
    as.character(paid), as.character(incurred),
    match.arg(option_alias(sigma_interpolation_paid, log_linear_aliases), sigma),
    match.arg(option_alias(sigma_interpolation_incurred, log_linear_aliases), sigma),
    tail_ptr(tail_paid), tail_ptr(tail_incurred), munich_sigmas_arg(terminal_sigmas)
  ))
  munich_fit(ptr = ptr)
}

munich_sigmas_arg <- function(x) {
  if (is.null(x)) return(numeric())
  if (!is.numeric(x) || length(x) != 2L || !is.null(dim(x))) {
    stop("terminal_sigmas must be a numeric pair, paid then incurred")
  }
  as.numeric(x)
}

S7::method(as.data.frame, munich_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())

S7::method(print, munich_fit) <- function(x, ...) {
  n <- x@ptr$n_segments()
  note <- if (n > 1) sprintf(", %d segments", n) else ""
  cat(sprintf("<munich_fit> total ultimate paid %s, incurred %s%s\n",
              format(x@total_ultimate_paid, digits = 10),
              format(x@total_ultimate_incurred, digits = 10), note))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}

#' Munich chain ladder bootstrap: a predictive distribution of paid and incurred
#'
#' Liu and Verrall's (2010) bootstrap of the Munich chain ladder
#' (`docs/design/reserving-v02.md`, decision 39): the predictive
#' distribution of the paid and incurred reserves that [munich_chain_ladder()]
#' projects, with the two columns' dependence kept. Each link of the
#' triangle (an origin at an age with the next age observed in both
#' columns) gives four Pearson residuals, of the paid and incurred link
#' ratios and of the ratios `I/P` and `P/I`, scaled by Liu and Verrall's
#' bias factor `sqrt((n - j) / (n - j - 1))`. A simulation draws one whole
#' quadruple, with replacement, for each link, so the paid and incurred
#' residuals of one draw come from the same origin and age; backs out
#' pseudo link ratios and pseudo ratios with the original weights;
#' re-estimates the factors, sigmas, `q`, `rho` and the two lambdas (the
#' lambdas from the drawn residuals, as the paper's step 4); and projects
#' both columns from the latest diagonal by the Munich correction with a
#' process draw of variance `sigma^2 * C` at each step (Normal by default,
#' as the paper's step 7, or `process` as [mack_bootstrap()]).
#'
#' The point estimate stays the deterministic [munich_fit] in `munich`,
#' and Mack's separate uncertainty of each column stays in its `mack_paid`
#' and `mack_incurred`. The simulated reserves are `reserves_paid` (paid
#' ultimate less latest paid) and `reserves_incurred` (incurred ultimate
#' less latest paid, the paper's incurred reserve), two
#' [predictive_distribution] objects over the origins with the same draws
#' in the same order, so `correlation` is the simulated correlation of
#' their totals. The bootstrap mean sits above the point estimate on short
#' triangles (about 4% on Quarg and Mack's paid example), from the
#' convexity of the resampled `sigma / rho`; the residuals are not centred,
#' as in the paper.
#'
#' [completed()] with `response = "paid"` or `"incurred"` gives each
#' projected cell's simulated mean, standard deviation and percentiles at
#' `cell_levels`. A tail, segments and kept cell draws are not supported:
#' a tail on either column is an error.
#'
#' @param triangle A single-segment [triangle] holding both columns.
#' @param paid,incurred The paid and incurred column names.
#' @param n_sims The number of simulations.
#' @param seed The random number generator's seed.
#' @param process The process distribution of each step, with the Munich
#'   mean and variance `sigma*^2 C`: `"normal"` (the default, as the
#'   paper), `"gamma"`, `"lognormal"`, `"residuals"` (the column's
#'   link-ratio residuals standardised to mean 0 and variance 1; a column
#'   with variance 0 at every step needs none, and a positive variance with
#'   fewer than two different residuals is an error) or `"none"`.
#' @param sigma_interpolation_paid,sigma_interpolation_incurred As
#'   [munich_chain_ladder()]: `"log-linear"` (the default) or `"mack"`, used
#'   for the fit and for each resampled sigma.
#' @param ... Reserved. Supply `terminal_sigmas` by its full name so that
#'   `t` still identifies `triangle`.
#' @param terminal_sigmas Fixed final paid and incurred sigmas as in
#'   [munich_chain_ladder()]. They apply to the fit and every resample.
#' @param cell_levels The percentile levels at which each projected cell is
#'   summarised for [completed()]; `c(0.05, 0.5, 0.95)` by default, none
#'   with `numeric(0)`.
#' @param ptr A `MunichBootstrapFit` pointer; used internally.
#' @returns A `munich_bootstrap_fit` object with `munich` (the
#'   [munich_fit]), `origins`, `development`, `reserves_paid`,
#'   `reserves_incurred`, `correlation` and the bias-adjusted residual
#'   matrices `residuals_paid`, `residuals_q_inverse`, `residuals_incurred`
#'   and `residuals_q` (origin x development, `NA` where no link). Its
#'   `resampled(picks)` gives one resample's parameters and ultimates without
#'   process error, `picks` the 0-based index of the quadruple each link
#'   draws, one per link at a factor with two or more link ratios in both
#'   columns, by development age, then origin. A quadruple that is `NA` in
#'   a residual some link needs (one from a link whose sigma or rho is 0)
#'   cannot be picked.
#' @seealso [munich_chain_ladder()], [mack_bootstrap()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2016:2021, 6:1),
#'                    age = unlist(lapply(6:1, function(n) 12 * seq_len(n))),
#'                    paid = c(100, 160, 185, 195, 199, 200, 110, 180, 200, 212, 215,
#'                             120, 185, 215, 225, 125, 200, 230, 130, 210, 140),
#'                    incurred = c(180, 205, 203, 201, 200, 200, 190, 220, 222, 220, 218,
#'                                 200, 230, 234, 232, 210, 240, 245, 220, 250, 230))
#' tri <- triangle(long, "year", "age", c("paid", "incurred"))
#' boot <- munich_bootstrap(tri, n_sims = 2000, seed = 1)
#' c(mean = mean(boot@reserves_paid), point = sum(boot@munich@reserve_paid))
#' sqrt(variance(boot@reserves_paid))
#' boot@correlation
#' as.data.frame(boot)
munich_bootstrap_fit <- S7::new_class(
  "munich_bootstrap_fit",
  package = "prospicio",
  properties = local({
    residuals <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) origin_matrix(self, f(self@ptr)))
    }
    list(
      ptr = S7::new_S3_class("MunichBootstrapFit"),
      munich = S7::new_property(S7::class_any, getter = function(self) {
        munich_fit(ptr = self@ptr$munich())
      }),
      origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
      development = S7::new_property(S7::class_integer, getter = function(self) {
        self@ptr$development()
      }),
      reserves_paid = predictive_distribution,
      reserves_incurred = predictive_distribution,
      correlation = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$correlation()
      }),
      residuals_paid = residuals(function(p) p$residuals_paid()),
      residuals_q_inverse = residuals(function(p) p$residuals_q_inverse()),
      residuals_incurred = residuals(function(p) p$residuals_incurred()),
      residuals_q = residuals(function(p) p$residuals_q()),
      resampled = S7::new_property(S7::class_function, getter = function(self) {
        function(picks) reserving_result(self@ptr$resampled(as.double(picks)))
      })
    )
  }),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   reserves_paid = predictive_distribution(ptr = ptr$reserves_paid()),
                   reserves_incurred = predictive_distribution(ptr = ptr$reserves_incurred()))
  }
)

#' @rdname munich_bootstrap_fit
#' @export
munich_bootstrap <- function(triangle, paid = "paid", incurred = "incurred", n_sims = 10000,
                             seed = 0,
                             process = c("normal", "gamma", "lognormal", "residuals", "none"),
                             sigma_interpolation_paid = "log-linear",
                             sigma_interpolation_incurred = "log-linear",
                             cell_levels = c(0.05, 0.5, 0.95),
                             ..., terminal_sigmas = NULL) {
  if (...length()) stop("Unused argument to munich_bootstrap(). Specify terminal_sigmas by name.")
  check_triangle(triangle)
  process <- match.arg(process)
  sigma <- c("log-linear", "mack")
  ptr <- reserving_result(munich_bootstrap_rust(
    triangle@ptr, as.character(paid), as.character(incurred),
    single_number(n_sims, "n_sims"), single_number(seed, "seed"), process,
    match.arg(option_alias(sigma_interpolation_paid, log_linear_aliases), sigma),
    match.arg(option_alias(sigma_interpolation_incurred, log_linear_aliases), sigma),
    cell_levels_arg(cell_levels), munich_sigmas_arg(terminal_sigmas)
  ))
  munich_bootstrap_fit(ptr = ptr)
}

S7::method(as.data.frame, munich_bootstrap_fit) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}

S7::method(print, munich_bootstrap_fit) <- function(x, ...) {
  cat(sprintf("<munich_bootstrap_fit> %d simulations, mean reserve paid %s, incurred %s\n",
              as.integer(x@reserves_paid@n_sims),
              format(mean(x@reserves_paid), digits = 10),
              format(mean(x@reserves_incurred), digits = 10)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}

# Checks that `value` is a single number and returns it as a double.
single_number <- function(value, arg) {
  if (!is.numeric(value) || length(value) != 1 || is.na(value)) {
    stop(sprintf("%s must be a single number", arg), call. = FALSE)
  }
  as.double(value)
}

# The `apriori` of an expected-loss method as Rust takes it: one number for
# every origin, an unnamed vector of one per origin in origin order, or a
# vector named by origin label ("2021", "2021Q3"), as a double vector that
# keeps its names.
apriori_arg <- function(apriori) {
  if (!is.numeric(apriori) || length(apriori) == 0 || anyNA(apriori)) {
    stop("apriori must be a number or a numeric vector, one per origin", call. = FALSE)
  }
  labels <- names(apriori)
  if (!is.null(labels) && (anyNA(labels) || any(labels == ""))) {
    stop("apriori must be named by origin for every value, or not at all", call. = FALSE)
  }
  stats::setNames(as.double(apriori), labels)
}

# The loss and exposure columns of an expected-loss method.
exposure_columns <- function(triangle, column, exposure) {
  check_triangle(triangle)
  for (arg in c("column", "exposure")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  c(column, exposure)
}

# Properties of an expected-loss fit, read through `el(self)`, an
# ExpectedLossFit pointer, and `cl(self)`, the ChainLadderFit pointer of its
# development pattern. Shared by expected_loss_fit and cape_cod_fit.
expected_loss_properties <- function(el, cl) {
  by_origin <- function(f) {
    S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(f(el(self)), origin_names(cl(self)))
    })
  }
  c(
    chain_ladder_properties(cl)[c("keys", "index", "origins", "development", "ldf", "cdf",
                                  "latest")],
    list(
      exposure = by_origin(function(p) p$exposure()),
      apriori = by_origin(function(p) p$apriori()),
      ultimate = by_origin(function(p) p$ultimate()),
      reserve = by_origin(function(p) p$reserve()),
      total_ultimate = S7::new_property(S7::class_double, getter = function(self) {
        el(self)$total_ultimate()
      }),
      total_reserve = S7::new_property(S7::class_double, getter = function(self) {
        el(self)$total_reserve()
      })
    )
  )
}

#' Expected loss, Bornhuetter-Ferguson and Benktander
#'
#' Methods that credit each origin's latest value and an expected ultimate,
#' `apriori` times the origin's exposure, by how developed the origin is.
#' With `q = 1 / cdf` the share of the ultimate developed at the origin's
#' latest age:
#'
#' * `expected_loss()`: the ultimate is `apriori * exposure`, whatever has
#'   been observed;
#' * `bornhuetter_ferguson()`: the ultimate is
#'   `latest + (1 - q) * apriori * exposure`;
#' * `benktander()`: starting from `U(0) = apriori * exposure`,
#'   `U(k) = latest + (1 - q) * U(k - 1)` for `n_iters` steps, so
#'   `n_iters = 0` is the expected loss method, 1 is Bornhuetter-Ferguson,
#'   and many iterations approach the chain ladder. The steps are summed in
#'   closed form, so a large `n_iters` is cheap; where an origin's `cdf` is
#'   below 1/2 they diverge instead.
#'
#' The development pattern is a [chain_ladder()] fit of the loss column,
#' with the same `average`, `sigma_interpolation` and `tail`. The exposure
#' (premium, say) is another column of the same triangle: each origin's
#' latest observed cumulative value in the segment fitted, which must be
#' finite and positive. Results match chainladder-python's `ExpectedLoss`,
#' `BornhuetterFerguson` and `Benktander` with
#' `sample_weight = premium.latest_diagonal`
#' (`validation/reference/reserving_expected_loss_python.csv`).
#'
#' Every segment of the triangle is fitted on its own, with its own
#' exposure. Per-origin properties run over the origins of each segment in
#' turn and are named as a [chain_ladder_fit]'s.
#'
#' Properties of the fit, per origin: `latest`, `exposure`, `apriori` (the
#' expected loss ratio), `ultimate` and `reserve` (`ultimate - latest`; the
#' method's own, not the chain ladder's); `ldf` and `cdf` of the
#' development pattern, which need a single-segment fit; `chain_ladder`
#' (the [chain_ladder_fit] of the pattern), `keys`, `index`, `origins`,
#' `development`, `total_ultimate` and `total_reserve` (summed over
#' segments). `as.data.frame()` gives one row per segment and origin with
#' `exposure`, `apriori` and `ulr` (the ultimate over the exposure, a loss
#' ratio only when the exposure is premium) after the reserve,
#' [totals_frame()] one per segment with the total `exposure` and `ulr`.
#'
#' Errors: an unknown column, an origin without an observed, finite,
#' positive exposure (naming the origin and, with keys, the segment), an
#' `apriori` that is not finite and positive, or a negative or fractional
#' `n_iters`.
#'
#' These are Python's `ExpectedLoss`, `BornhuetterFerguson` and
#' `Benktander`, whose `fit()` returns an `ExpectedLossFit`.
#'
#' @param triangle A [triangle], with any number of segments, or a
#'   [latest_valuation] (a latest diagonal on its own, which carries its
#'   exposure).
#' @param column Name of the loss column to project; not given for a
#'   latest valuation.
#' @param exposure Name of the exposure column; each origin's latest
#'   observed value is its exposure. Not given for a latest valuation.
#' @param development,segment_map For a latest valuation only: the development
#'   of another fit, segment by segment, as in [chain_ladder()].
#' @param apriori Expected loss ratio: the expected ultimate per unit of
#'   exposure; positive. One number for every origin, an unnamed vector of
#'   one per origin in origin order (oldest first, over the triangle's
#'   origins or, for a latest valuation, its origins), or a vector named by
#'   origin as fits name them (`c("2020" = 0.6, "2021" = 0.65)`, or
#'   `"2021Q3"` for quarters). Every origin fitted needs a value, and a name
#'   that is not an origin of the triangle is an error; over segments each
#'   segment takes its own origins' values. On a latest valuation an unnamed
#'   vector needs the rows oldest first, each origin once, and is otherwise
#'   an error, since the exposure is read by row: name it by origin.
#' @param n_iters Number of Bornhuetter-Ferguson steps; a non-negative whole
#'   number.
#' @param ldf,ldf_kind,ldf_weight,ldf_origin,ldf_underwriting A selected development pattern, as in
#'   [chain_ladder()]: the development pattern's factors at the ages it
#'   gives, so `cdf` and the share developed `1 / cdf` follow it.
#' @param average,sigma_interpolation,tail The development pattern, as in
#'   [chain_ladder()].
#' @param n_periods,drop_high,drop_low Which link ratios the factors average,
#'   as in [chain_ladder()].
#' @param ptr An `ExpectedLossFit` pointer; used internally.
#' @returns An `expected_loss_fit` object.
#' @seealso [cape_cod()] to estimate the apriori from the triangle,
#'   [segment()] for one segment.
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
#'                    paid = c(100, 150, 200), premium = c(250, 250, 400))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' expected_loss(tri, "paid", "premium", apriori = 0.5)@ultimate
#'
#' # The 2021 origin is a third developed (cdf 1.5): 200 + (1/3) * 0.5 * 400.
#' bf <- bornhuetter_ferguson(tri, "paid", "premium", apriori = 0.5)
#' bf@ultimate
#' bf@cdf
#' as.data.frame(bf)
#'
#' benktander(tri, "paid", "premium", apriori = 0.5, n_iters = 2)@ultimate
expected_loss_fit <- S7::new_class(
  "expected_loss_fit",
  package = "prospicio",
  properties = c(
    list(ptr = S7::new_S3_class("ExpectedLossFit"), chain_ladder = chain_ladder_fit),
    expected_loss_properties(function(self) self@ptr, function(self) self@chain_ladder@ptr)
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr, chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()))
  }
)

#' @rdname expected_loss_fit
#' @export
expected_loss <- function(triangle, column = NULL, exposure = NULL, apriori = 1,
                          average = "volume", sigma_interpolation = "log-linear", tail = 1,
                          ldf = NULL, ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL,
                          n_periods = NULL, drop_high = 0, drop_low = 0, development = NULL,
                          segment_map = NULL) {
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low)
  pattern <- ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting)
  if (is_latest_valuation(triangle)) {
    return(expected_loss_fit(ptr = latest_valuation_fit(
      triangle, "expected_loss", list(apriori_arg(apriori)), args, tail, pattern,
      development, segment_map, !is.null(column) || !is.null(exposure)
    )))
  }
  no_development(development, segment_map)
  cols <- exposure_columns(triangle, column, exposure)
  ptr <- reserving_result(triangle@ptr$expected_loss(
    cols[1], cols[2], apriori_arg(apriori), args$average, args$sigma, args$excl,
    tail_ptr(tail), pattern
  ))
  expected_loss_fit(ptr = ptr)
}

#' @rdname expected_loss_fit
#' @export
bornhuetter_ferguson <- function(triangle, column = NULL, exposure = NULL, apriori = 1,
                                 average = "volume", sigma_interpolation = "log-linear",
                                 tail = 1, ldf = NULL, ldf_kind = NULL, ldf_weight = 1,
                                 ldf_origin = NULL, ldf_underwriting = NULL, n_periods = NULL, drop_high = 0,
                                 drop_low = 0, development = NULL, segment_map = NULL) {
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low)
  pattern <- ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting)
  if (is_latest_valuation(triangle)) {
    return(expected_loss_fit(ptr = latest_valuation_fit(
      triangle, "bornhuetter_ferguson", list(apriori_arg(apriori)), args, tail,
      pattern, development, segment_map, !is.null(column) || !is.null(exposure)
    )))
  }
  no_development(development, segment_map)
  cols <- exposure_columns(triangle, column, exposure)
  ptr <- reserving_result(triangle@ptr$bornhuetter_ferguson(
    cols[1], cols[2], apriori_arg(apriori), args$average, args$sigma, args$excl,
    tail_ptr(tail), pattern
  ))
  expected_loss_fit(ptr = ptr)
}

#' @rdname expected_loss_fit
#' @export
benktander <- function(triangle, column = NULL, exposure = NULL, apriori = 1, n_iters = 1,
                       average = "volume", sigma_interpolation = "log-linear", tail = 1,
                       ldf = NULL, ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL,
                       n_periods = NULL, drop_high = 0, drop_low = 0, development = NULL,
                       segment_map = NULL) {
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low)
  pattern <- ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting)
  if (is_latest_valuation(triangle)) {
    return(expected_loss_fit(ptr = latest_valuation_fit(
      triangle, "benktander",
      list(apriori_arg(apriori), single_number(n_iters, "n_iters")), args, tail,
      pattern, development, segment_map, !is.null(column) || !is.null(exposure)
    )))
  }
  no_development(development, segment_map)
  cols <- exposure_columns(triangle, column, exposure)
  ptr <- reserving_result(triangle@ptr$benktander(
    cols[1], cols[2], apriori_arg(apriori), single_number(n_iters, "n_iters"),
    args$average, args$sigma, args$excl, tail_ptr(tail), pattern
  ))
  expected_loss_fit(ptr = ptr)
}

#' Cape Cod
#'
#' The Cape Cod (Stanard-Buhlmann) method: Bornhuetter-Ferguson with each
#' origin's apriori estimated from the triangle itself, as
#' chainladder-python's `CapeCod`
#' (`validation/reference/reserving_expected_loss_python.csv`).
#'
#' Origin `j`'s used-up exposure is `exposure[j] / cdf[j]`. Its latest value
#' is trended to the triangle's valuation by `(1 + trend)^(m[j] / 12)`,
#' `m[j]` the months from the end of the origin period to the valuation.
#' Origin `i`'s trended apriori is the sum over `j` of the trended latest
#' values weighted by `decay^|i - j|`, over the same weighted sum of used-up
#' exposures; dividing by `i`'s own trend factor gives the apriori its
#' Bornhuetter-Ferguson ultimate uses. With `decay = 1` every origin shares
#' one loss ratio; with `decay = 0` each origin keeps its own and the method
#' returns the chain ladder. The exposure and development pattern are as
#' for [bornhuetter_ferguson()]. Every segment of the triangle is fitted on
#' its own, with its own exposure and apriori, trended to the whole
#' triangle's valuation.
#'
#' The fit has the properties of an [expected_loss_fit], with `apriori` the
#' detrended apriori (chainladder-python's `detrended_apriori_`), and the
#' Bornhuetter-Ferguson fit itself as `expected_loss`; plus per origin
#' `trended_apriori` (chainladder-python's `apriori_`).
#' `trended_apriori` is at the valuation date's price level, so a treaty year
#' that incepts later needs more trend beyond it (one more year for the next
#' year).
#' `as.data.frame()` adds a `trended_apriori` column before the `ulr`.
#'
#' Errors: as [bornhuetter_ferguson()], or a `trend` that is not finite and
#' above -1, or a `decay` outside 0 to 1.
#'
#' This is Python's `CapeCod`, whose `fit()` returns a `CapeCodFit`.
#'
#' @inheritParams expected_loss_fit
#' @param trend Annual trend rate of the losses, above -1.
#' @param decay Weight `decay^|i - j|` of origin `j` in origin `i`'s
#'   apriori, between 0 and 1.
#' @param ptr A `CapeCodFit` pointer; used internally.
#' @returns A `cape_cod_fit` object.
#' @seealso [segment()] for one segment.
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
#'                    paid = c(100, 150, 200), premium = c(250, 250, 400))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' # Loss ratio (150 + 200) / (250 + 400 / 1.5) on both origins.
#' cc <- cape_cod(tri, "paid", "premium")
#' cc@apriori
#' cc@ultimate
#' cape_cod(tri, "paid", "premium", trend = 0.05, decay = 0.5)@trended_apriori
cape_cod_fit <- S7::new_class(
  "cape_cod_fit",
  package = "prospicio",
  properties = c(
    list(ptr = S7::new_S3_class("CapeCodFit"), expected_loss = expected_loss_fit,
         chain_ladder = chain_ladder_fit),
    expected_loss_properties(function(self) self@expected_loss@ptr,
                             function(self) self@chain_ladder@ptr),
    list(
      trended_apriori = S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(self@ptr$trended_apriori(), origin_names(self@chain_ladder@ptr))
      })
    )
  ),
  constructor = function(ptr) {
    el <- expected_loss_fit(ptr = ptr$expected_loss())
    S7::new_object(S7::S7_object(), ptr = ptr, expected_loss = el, chain_ladder = el@chain_ladder)
  }
)

#' @rdname cape_cod_fit
#' @export
cape_cod <- function(triangle, column = NULL, exposure = NULL, trend = 0, decay = 1,
                     average = "volume", sigma_interpolation = "log-linear", tail = 1,
                     ldf = NULL, ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL,
                     n_periods = NULL, drop_high = 0, drop_low = 0, development = NULL,
                     segment_map = NULL) {
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low)
  pattern <- ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting)
  if (is_latest_valuation(triangle)) {
    return(cape_cod_fit(ptr = latest_valuation_fit(
      triangle, "cape_cod",
      list(single_number(trend, "trend"), single_number(decay, "decay")), args, tail, pattern,
      development, segment_map, !is.null(column) || !is.null(exposure)
    )))
  }
  no_development(development, segment_map)
  cols <- exposure_columns(triangle, column, exposure)
  ptr <- reserving_result(triangle@ptr$cape_cod(
    cols[1], cols[2], single_number(trend, "trend"), single_number(decay, "decay"),
    args$average, args$sigma, args$excl, tail_ptr(tail), pattern
  ))
  cape_cod_fit(ptr = ptr)
}

#' Latest valuation: each origin's latest value on its own
#'
#' A latest valuation holds one value per origin at its own age: each origin's
#' latest cumulative value, in one or several segments, with an exposure
#' when the expected-loss methods need one. [chain_ladder()],
#' [expected_loss()], [bornhuetter_ferguson()], [benktander()] and
#' [cape_cod()] project it with a selected pattern (`ldf`) or with the
#' development of another fit (`development`), as chainladder-python's
#' `fit(source).predict(book)` does (`docs/design/reserving-v02.md`,
#' decisions 15 to 19). This is Python's `LatestDiagonal`; the name keeps
#' [latest_diagonal()], which returns a triangle's latest values, as it is.
#'
#' Each origin is given once per segment, at a positive age in months (from
#' the start of the origin period to the end of the valuation month: an
#' accident year 2024 at December 2024 is 12 months), with its latest
#' cumulative value (0 for an origin with nothing reported yet). The ages
#' may be off the pattern's grid (18 months against an annual pattern): the
#' fit reads them on the pattern's own ages, `log(cdf)` linear between
#' them. An origin older than the pattern's end is an error unless
#' `past_pattern_end` says how to develop it: `"no_development"` (a factor
#' of 1 past the end, with no `tail`; a cumulative pattern whose level at
#' its end is not 100% is then rescaled to 100% for every origin, so the
#' young origins move too) or `"tail"` (the method's `tail` continued from
#' the pattern's end at one step per origin period: a number or a
#' [tail_constant()] with no `attachment_age`, or a [tail_curve()],
#' [tail_bondy()] or [tail_log_linear()] estimated on the pattern's own
#' factors).
#'
#' Segments are named by key columns, as a [triangle]'s are, and sorted by
#' label; within a segment the origins keep the order given. Rows run
#' segment by segment in that order, as `as.data.frame()` lists them, and
#' `with_exposure()` takes its values in that order.
#'
#' A latest valuation has no link ratios, so [mack()], the bootstraps and the
#' one-year views need a triangle.
#'
#' @param data A data.frame, one row per origin and segment.
#' @param origin Name of the origin column: Dates (any day in the origin
#'   period) or whole-number years.
#' @param latest Name of the column of latest cumulative values.
#' @param age Name of the column of ages in months. Give exactly one of
#'   `age` and `valuation`.
#' @param valuation The valuation month: one Date for every row, or the
#'   name of a column of Dates. A year alone is not accepted, since it
#'   would read as January.
#' @param exposure Name of the exposure column, or `NULL`.
#' @param keys Names of the key columns, or `NULL` for one segment.
#' @param origin_grain `"M"`, `"Q"`, `"S"` or `"Y"`.
#' @param past_pattern_end `"reject"` (the default), `"no_development"` or
#'   `"tail"`.
#' @param ptr A `LatestDiagonals` pointer; used internally.
#' @returns A `latest_valuation` object, with properties `keys`, `index` (one row
#'   per segment), `origin_grain`, `origins`, `ages`, `latest`, `exposure`
#'   (`NULL` when none was given) and `past_pattern_end`.
#' @seealso [as_latest_valuation()] for a triangle's latest diagonal,
#'   [with_exposure()], [to_chain_ladder()].
#' @export
#' @examples
#' book <- data.frame(year = 2022:2024, paid = c(900, 600, 150), premium = 1000)
#' d <- latest_valuation(book, "year", "paid", valuation = as.Date("2024-12-31"),
#'                       exposure = "premium")
#' d@ages
#' chain_ladder(d, ldf = c("12" = 2, "24" = 1.25, "36" = 1), ldf_kind = "cdf")@ultimate
#' bornhuetter_ferguson(d, apriori = 0.7, ldf = c("12" = 2, "24" = 1.25, "36" = 1),
#'                      ldf_kind = "cdf")@ultimate
latest_valuation <- S7::new_class(
  "latest_valuation",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("LatestDiagonals"),
    keys = S7::new_property(S7::class_character, getter = function(self) self@ptr$keys()),
    index = S7::new_property(S7::class_data.frame, getter = function(self) {
      parts <- self@ptr$index()
      if (!length(parts)) return(data.frame(matrix(nrow = 1L, ncol = 0L)))
      as.data.frame(parts, stringsAsFactors = FALSE, optional = TRUE)
    }),
    origin_grain = S7::new_property(S7::class_character, getter = function(self) {
      self@ptr$origin_grain()
    }),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    ages = S7::new_property(S7::class_integer, getter = function(self) self@ptr$ages()),
    latest = S7::new_property(S7::class_double, getter = function(self) self@ptr$latest()),
    exposure = S7::new_property(NULL | S7::class_double, getter = function(self) {
      self@ptr$exposure()
    }),
    past_pattern_end = S7::new_property(S7::class_character, getter = function(self) {
      self@ptr$past_pattern_end()
    })
  ),
  constructor = function(data, origin, latest, age = NULL, valuation = NULL, exposure = NULL,
                         keys = NULL, origin_grain = "Y",
                         past_pattern_end = c("reject", "no_development", "tail"), ptr = NULL) {
    if (!is.null(ptr)) return(S7::new_object(S7::S7_object(), ptr = ptr))
    if (!is.data.frame(data)) stop("data must be a data.frame", call. = FALSE)
    past_pattern_end <- past_pattern_end_arg(past_pattern_end)
    keys <- as.character(keys)
    named <- c(origin, latest, if (is.character(age)) age, if (is.character(valuation)) valuation,
               exposure, keys)
    missing_cols <- setdiff(named, names(data))
    if (length(missing_cols)) {
      stop("no columns named ", toString(missing_cols), " in data", call. = FALSE)
    }
    numeric_column <- function(name) {
      x <- data[[name]]
      if (!is.numeric(x)) {
        stop(sprintf("column %s must be numeric, not %s", name, class(x)[1]), call. = FALSE)
      }
      as.double(x)
    }
    if (is.null(age) == is.null(valuation)) {
      stop("give exactly one of age (a column of ages) and valuation (a Date, or a column of ",
           "Dates)", call. = FALSE)
    }
    o <- year_month(data[[origin]], "origin", 1L)
    if (!is.null(age)) {
      ages <- numeric_column(age)
      v <- list(year = integer(), month = integer())
    } else {
      dates <- if (is.character(valuation)) data[[valuation]] else valuation
      if (!(inherits(dates, "Date") || inherits(dates, "POSIXt"))) {
        stop("give the valuation month as a Date (a year alone would read as January)",
             call. = FALSE)
      }
      if (!is.character(valuation) && length(dates) != 1) {
        stop("valuation must be one Date or the name of a column of Dates", call. = FALSE)
      }
      v <- year_month(dates, "valuation", 12L)
      ages <- double()
    }
    key_values <- lapply(keys, function(k) {
      v <- as.character(data[[k]])
      if (anyNA(v)) stop(sprintf("key column %s has missing values", k), call. = FALSE)
      v
    })
    ptr <- reserving_result(LatestDiagonals$from_long(
      keys, as.character(unlist(key_values)), o$year, o$month, ages, is.null(age), v$year,
      v$month, numeric_column(latest), if (is.null(exposure)) NULL else numeric_column(exposure),
      as.character(origin_grain), past_pattern_end
    ))
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

past_pattern_end_arg <- function(rule) {
  rules <- c("reject", "no_development", "tail")
  if (identical(rule, rules)) return("reject")
  rule <- option_alias(rule, c("none" = "no_development")) # Excel's spelling (#956)
  if (!is.character(rule) || length(rule) != 1 || !rule %in% rules) {
    stop(sprintf('past_pattern_end must be "reject", "no_development" or "tail", got %s',
                 paste(deparse(rule), collapse = " ")), call. = FALSE)
  }
  rule
}

is_latest_valuation <- function(x) S7::S7_inherits(x, latest_valuation)

#' @rdname latest_valuation
#' @param triangle A [triangle], with any number of segments.
#' @param column Name of the column whose latest values the latest valuation
#'   holds; by default the only one.
#' @details `as_latest_valuation()` takes a triangle's latest diagonal in every
#'   segment: each origin at the age of its last observed cell, with its
#'   cumulative value there, and with `exposure` that column's last
#'   observed value. `chain_ladder(as_latest_valuation(book, "paid"), development
#'   = fit)` is chainladder-python's `fit(source).predict(book)`.
#' @export
as_latest_valuation <- function(triangle, column = NULL, exposure = NULL,
                                past_pattern_end = "reject") {
  column <- fit_column(triangle, column)
  ptr <- reserving_result(LatestDiagonals$from_triangle(
    triangle@ptr, column, if (is.null(exposure)) NULL else as.character(exposure),
    past_pattern_end_arg(past_pattern_end)
  ))
  latest_valuation(ptr = ptr)
}

#' Exposure and the rule past the pattern's end of a latest valuation
#'
#' `with_exposure()` gives a [latest_valuation] its exposure, one value per row in
#' the order of `as.data.frame()`; `with_past_pattern_end()` sets how an
#' origin older than the pattern's end develops, for every segment.
#'
#' @param x A [latest_valuation].
#' @param exposure Finite positive numbers, one per row.
#' @param rule `"reject"`, `"no_development"` or `"tail"`.
#' @returns A [latest_valuation].
#' @export
#' @examples
#' d <- latest_valuation(data.frame(year = 2023:2024, age = c(24, 12), paid = c(37, 13)),
#'                       "year", "paid", age = "age")
#' with_exposure(d, c(60, 60))@exposure
#' with_past_pattern_end(d, "tail")@past_pattern_end
with_exposure <- function(x, exposure) {
  if (!is_latest_valuation(x)) stop("x must be a latest valuation", call. = FALSE)
  if (!is.numeric(exposure)) stop("exposure must be numeric", call. = FALSE)
  latest_valuation(ptr = reserving_result(x@ptr$with_exposure(as.double(exposure))))
}

#' @rdname with_exposure
#' @export
with_past_pattern_end <- function(x, rule) {
  if (!is_latest_valuation(x)) stop("x must be a latest valuation", call. = FALSE)
  latest_valuation(ptr = reserving_result(x@ptr$with_past_pattern_end(past_pattern_end_arg(rule))))
}

S7::method(as.data.frame, latest_valuation) <- function(x, ...) {
  out <- x@ptr$row_keys()
  out$origin <- x@origins
  out$age <- x@ages
  out$latest <- x@latest
  if (!is.null(x@exposure)) out$exposure <- x@exposure
  as.data.frame(out, stringsAsFactors = FALSE, optional = TRUE)
}

S7::method(print, latest_valuation) <- function(x, ...) {
  n <- x@ptr$n_segments()
  cat(sprintf("<latest_valuation> %d origins%s, origin grain %s, past the pattern's end: %s\n",
              length(x@ages), if (n > 1) sprintf(" in %d segments", n) else "",
              x@origin_grain, x@past_pattern_end))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}

#' A fit frozen as a chain ladder
#'
#' The development of a single-segment [chain_ladder_fit] as arguments of
#' [chain_ladder()] and the expected-loss methods: `ldf` (its age-to-age
#' factors, named by the age that starts each link), `ldf_kind = "ldf"` and
#' `tail` (its tail factor, a constant). Projected with them, a book gets
#' the fit's own factors to the bit; this is `ChainLadderFit::to_chain_ladder`
#' (`docs/design/reserving-v02.md`, decision 17). For a fit of several
#' segments, pick one with [segment()], or pass the whole fit as
#' `development` to project a [latest_valuation] segment by segment.
#'
#' @param fit A [chain_ladder_fit], or a fit with `@chain_ladder`.
#' @returns A list of `ldf`, `ldf_kind` and `tail`.
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12), paid = c(100, 150, 110))
#' fit <- chain_ladder(triangle(long, "year", "age", "paid"), tail = 1.1)
#' to_chain_ladder(fit)
#' book <- latest_valuation(data.frame(year = 2024, age = 12, paid = 50), "year", "paid",
#'                          age = "age")
#' do.call(chain_ladder, c(list(book), to_chain_ladder(fit)))@ultimate
to_chain_ladder <- function(fit) {
  ptr <- development_ptr(fit)
  parts <- reserving_result(ptr$to_chain_ladder())
  list(ldf = stats::setNames(parts$values, parts$ages), ldf_kind = "ldf", tail = parts$tail)
}

# The ChainLadderFit pointer of a development source: a chain_ladder_fit or
# a fit with @chain_ladder.
development_ptr <- function(fit) {
  if (S7::S7_inherits(fit, chain_ladder_fit)) return(fit@ptr)
  if (S7::S7_inherits(fit) && "chain_ladder" %in% S7::prop_names(fit) &&
      S7::S7_inherits(fit@chain_ladder, chain_ladder_fit)) {
    return(fit@chain_ladder@ptr)
  }
  stop("development must be a chain_ladder_fit, or a fit with @chain_ladder", call. = FALSE)
}

# The segment_map argument as the binding takes it: NULL, or a named
# character vector from a segment of the latest valuation to one of the
# development, each label its key values joined by " / " ("Total" without
# keys).
segment_map_arg <- function(segment_map) {
  if (is.null(segment_map)) return(NULL)
  if (!is.character(segment_map) || is.null(names(segment_map)) ||
      any(!nzchar(names(segment_map))) || anyNA(segment_map)) {
    stop("segment_map must be a named character vector: names are segments of the latest ",
         "valuation, values segments of the development", call. = FALSE)
  }
  segment_map
}

# A fit of the latest valuation `x` by `method` (a LatestDiagonals method name),
# with the method's own arguments `head` and the development arguments.
latest_valuation_fit <- function(x, method, head, args, tail, pattern, development, segment_map,
                          column_given) {
  if (column_given) {
    stop("a latest valuation holds its own latest values (and exposure): give column and exposure ",
         "only for a triangle", call. = FALSE)
  }
  development <- if (is.null(development)) NULL else development_ptr(development)
  call_args <- c(head, list(args$average, args$sigma, args$excl, tail_ptr(tail), pattern,
                            development, segment_map_arg(segment_map)))
  reserving_result(do.call(x@ptr[[method]], call_args))
}

# The plain triangle path takes no development.
no_development <- function(development, segment_map) {
  if (!is.null(development) || !is.null(segment_map)) {
    stop("development and segment_map project a latest valuation: use as_latest_valuation() ",
         "on the triangle", call. = FALSE)
  }
}

#' Claims development result: the one-year view of a Mack fit
#'
#' Merz and Wuthrich's (2008) one-year view of a [mack_fit]: the standard
#' error of the claims development result (CDR), the change in the
#' chain-ladder ultimate over a calendar year, for each origin and in
#' total, in the next calendar year and in every later one. The total
#' includes the covariance between origins. Results match R ChainLadder's
#' `CDR(MackChainLadder(x), dev = "all")`
#' (`validation/reference/reserving_cdr_r.csv`) and the totals of Table 4
#' in the paper.
#'
#' The formulas assume volume-weighted factors (`mack(average =
#' "volume")`, the default), no tail (`mack(tail = 1)`, the default: a
#' factor of exactly 1 that replaces no estimated factor), and the latest
#' values on one calendar diagonal with one new origin per period; anything
#' else is an error (R ChainLadder only warns about other factors). The fit must have a
#' single segment: use [segment()] to pick one.
#'
#' Properties, as standard errors (not mean squared errors):
#' `one_year_standard_error` per origin (R's `CDR(1)S.E.`) and
#' `total_one_year_standard_error`; `by_calendar_year`, an origin x
#' calendar year matrix whose column `k` is R's `CDR(k)S.E.`, zero once an
#' origin is fully developed, with one year per age-to-age factor (R adds a
#' last year past the run-off, always zero); `total_by_calendar_year`;
#' `run_off_standard_error` per origin and `total_run_off_standard_error`,
#' the square root of the yearly mean squared errors summed, which equals
#' Mack's standard error; and `origins`. `as.data.frame()` gives one row
#' per origin: `origin`, `cdr_1`, `cdr_2`, ... (the columns of
#' `by_calendar_year`) and `run_off`, as Python's
#' `MackFit.claims_development_result().to_frame()`.
#'
#' @param fit A single-segment [mack_fit] with volume-weighted factors.
#' @param ptr A `ClaimsDevelopmentResult` pointer; used internally.
#' @returns A `claims_development_result` object.
#' @seealso [mack()]; [odp_one_year()] simulates the one-year view of any
#'   averaging, tail or expected-loss method.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' m <- mack(triangle(long, "year", "age", "paid"))
#' cdr <- claims_development_result(m)
#' cdr@one_year_standard_error
#' cdr@total_one_year_standard_error
#' cdr@by_calendar_year
#' # The yearly run-off adds up to Mack's standard error.
#' all.equal(cdr@total_run_off_standard_error, m@total_standard_error)
#' as.data.frame(cdr)
claims_development_result <- S7::new_class(
  "claims_development_result",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("ClaimsDevelopmentResult"),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    one_year_standard_error = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$one_year_standard_error(), self@origins)
    }),
    total_one_year_standard_error = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$total_one_year_standard_error()
    }),
    by_calendar_year = S7::new_property(S7::class_double, getter = function(self) {
      years <- self@ptr$total_by_calendar_year()
      # Rust gives calendar year x origin, row-major: an origin x year matrix
      # filled by column.
      matrix(self@ptr$by_calendar_year(), nrow = length(self@origins), ncol = length(years),
             dimnames = list(origin = self@origins, calendar_year = as.character(seq_along(years))))
    }),
    total_by_calendar_year = S7::new_property(S7::class_double, getter = function(self) {
      years <- self@ptr$total_by_calendar_year()
      stats::setNames(years, seq_along(years))
    }),
    run_off_standard_error = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$run_off_standard_error(), self@origins)
    }),
    total_run_off_standard_error = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$total_run_off_standard_error()
    })
  ),
  constructor = function(fit, ptr = NULL) {
    if (is.null(ptr)) {
      if (!S7::S7_inherits(fit, mack_fit)) stop("fit must be a mack_fit", call. = FALSE)
      ptr <- reserving_result(fit@ptr$claims_development_result())
    }
    S7::new_object(S7::S7_object(), ptr = ptr)
  }
)

S7::method(as.data.frame, claims_development_result) <- function(x, ...) {
  years <- x@by_calendar_year
  out <- data.frame(origin = x@origins, stringsAsFactors = FALSE)
  for (k in seq_len(ncol(years))) out[[paste0("cdr_", k)]] <- unname(years[, k])
  out$run_off <- unname(x@run_off_standard_error)
  out
}

S7::method(print, claims_development_result) <- function(x, ...) {
  cat(sprintf("<claims_development_result> total standard error: one year %s, run-off %s\n",
              format(x@total_one_year_standard_error, digits = 10),
              format(x@total_run_off_standard_error, digits = 10)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}

#' Mack's calendar-year effect test
#'
#' Mack's (1994, appendix H) test for calendar-year effects, as R
#' ChainLadder's `cyEffTest()`: at each age the link ratios are split at
#' their median into small and large ones (one equal to the median is in
#' neither); each calendar diagonal counts its small ones `S_j` and large
#' ones `L_j`, and `Z = sum(min(S_j, L_j))` is compared with the normal
#' interval `E[Z] +- q sqrt(Var[Z])`, `q = qnorm((1 + ci) / 2)`. A diagonal
#' where small (or large) factors prevail lowers `Z`.
#'
#' On a [triangle] the test reads every observed link ratio of `column`.
#' On a single-segment [mack_fit] it reads the link ratios the fit
#' averaged: its column's, without those `n_periods`, `drop_high` and
#' `drop_low` exclude; a selected pattern (`ldf`) changes no link ratio
#' and so not the test (`docs/design/reserving-v02.md`, decision 27).
#'
#' Properties: `z`, `expected`, `variance`, `ci`, `range` (lower and
#' upper), `passes` (`TRUE` when `z` lies within the range, ends included:
#' no calendar-year effect is detected; R's print says the opposite,
#' "Calendar Year Effect: FALSE") and `test_table`, one row per calendar
#' diagonal with at least two link ratios, oldest first: `valuation` (the
#' year and month of its later cells), `S_j`, `L_j`, `Z_j`, `n`, `m`,
#' `E_Zj` and `Var_Zj`, as R's `test_table` (R's `j` is the diagonal's
#' number). `summary()` gives R's list of `Table`, `Totals` and `Range`.
#'
#' @param x A [triangle] or a single-segment [mack_fit].
#' @param column The column to test, for a triangle with several columns.
#'   Not used for a fit.
#' @param ci The interval's confidence level, strictly between 0 and 1;
#'   Mack's and R's 95% by default.
#' @param ptr A `CalendarYearTest` pointer; used internally.
#' @returns A `calendar_year_test` object.
#' @seealso [development_correlation()] for the other assumption test.
#' @export
#' @examples
#' long <- data.frame(year = rep(2016:2021, 6:1),
#'                    age = sequence(6:1) * 12,
#'                    paid = c(100, 160, 180, 186, 188, 189, 110, 170, 195, 200, 202,
#'                             120, 200, 220, 224, 130, 205, 225, 140, 215, 150))
#' tri <- triangle(long, "year", "age", "paid")
#' cy <- calendar_year_effect(tri)
#' cy
#' cy@passes
#' summary(cy)
#' # The same test on the link ratios a Mack fit averaged.
#' calendar_year_effect(mack(tri))@z
calendar_year_test <- S7::new_class(
  "calendar_year_test",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("CalendarYearTest"),
    z = S7::new_property(S7::class_double, getter = function(self) self@ptr$z()),
    expected = S7::new_property(S7::class_double, getter = function(self) self@ptr$expected()),
    variance = S7::new_property(S7::class_double, getter = function(self) self@ptr$variance()),
    ci = S7::new_property(S7::class_double, getter = function(self) self@ptr$ci()),
    range = S7::new_property(S7::class_double, getter = function(self) {
      c(lower = self@ptr$lower(), upper = self@ptr$upper())
    }),
    passes = S7::new_property(S7::class_logical, getter = function(self) self@ptr$passes()),
    test_table = S7::new_property(S7::class_data.frame, getter = function(self) {
      t <- self@ptr$table()
      data.frame(valuation = t$valuation, S_j = t$small, L_j = t$large, Z_j = t$z, n = t$n,
                 m = t$m, E_Zj = t$expected, Var_Zj = t$variance, stringsAsFactors = FALSE)
    })
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

#' @rdname calendar_year_test
#' @export
calendar_year_effect <- function(x, column = NULL, ci = 0.95) {
  ci <- single_number(ci, "ci")
  if (!S7::S7_inherits(x, mack_fit) && !S7::S7_inherits(x, triangle)) {
    stop("x must be a triangle or a mack_fit", call. = FALSE)
  }
  ptr <- if (S7::S7_inherits(x, mack_fit)) {
    reserving_result(x@ptr$calendar_year_effect(ci))
  } else {
    reserving_result(x@ptr$calendar_year_effect(fit_column(x, column), ci))
  }
  calendar_year_test(ptr = ptr)
}

S7::method(print, calendar_year_test) <- function(x, ...) {
  r <- x@range
  cat("<calendar_year_test> Mack's calendar-year effect test\n")
  cat(sprintf("Z = %s, E[Z] = %s, Var[Z] = %s\n", format(x@z), format(x@expected, digits = 10),
              format(x@variance, digits = 10)))
  cat(sprintf("%s%%-range = (%s; %s)\n", format(100 * x@ci), format(r[[1]], digits = 10),
              format(r[[2]], digits = 10)))
  cat(sprintf("Calendar year effect: %s\n", if (x@passes) "not detected" else "detected"))
  invisible(x)
}

S7::method(summary, calendar_year_test) <- function(object, ...) {
  r <- object@range
  list(
    Table = object@test_table,
    Totals = data.frame(Totals = c(object@z, object@expected, object@variance),
                        row.names = c("Z", "E[Z]", "Var[Z]")),
    Range = data.frame(Value = unname(r), row.names = c("Lower", "Upper"))
  )
}

#' Mack's development-factor correlation test
#'
#' Mack's (1994, appendix G) test for correlation between adjacent
#' development factors, as R ChainLadder's `dfCorTest()`: `T` is the
#' weighted mean of Spearman's rank correlations `T_k` of each pair of
#' adjacent link-ratio columns over the origins they share (ties take
#' average ranks), with weight `n - 1` (Mack's `I - k - 1`) and variance
#' `1 / sum(weights)`, Mack's `1 / ((I - 2)(I - 3) / 2)` on a full
#' triangle, compared with `+- q sqrt(Var[T])`, `q = qnorm((1 + ci) / 2)`.
#'
#' On a [triangle] the test reads every observed link ratio of `column`;
#' on a single-segment [mack_fit] the link ratios the fit averaged, as
#' [calendar_year_effect()] does.
#'
#' Properties: `t` (R's `T_stat`), `variance`, `ci`, `range` (lower and
#' upper), `passes` (`TRUE` when `t` lies within the range, ends included:
#' no correlation is detected) and `pairs`, one row per pair of adjacent
#' link columns with two origins in common: `age` (the age at the start of
#' the first link, in months), `n` (the origins in common), `T_k` (`NaN`
#' if a column's ranks are all tied) and `weight` (`n - 1`, or 0 where
#' `T_k` is `NaN`). `summary()` gives R's list of `Results` and `Range`,
#' with `Table`, the pairs.
#'
#' @inheritParams calendar_year_test
#' @param ci The interval's confidence level, strictly between 0 and 1;
#'   Mack's and R's 50% by default.
#' @param ptr A `DevelopmentCorrelationTest` pointer; used internally.
#' @returns A `development_correlation_test` object.
#' @seealso [calendar_year_effect()] for the other assumption test.
#' @export
#' @examples
#' long <- data.frame(year = rep(2016:2021, 6:1),
#'                    age = sequence(6:1) * 12,
#'                    paid = c(100, 160, 180, 186, 188, 189, 110, 170, 195, 200, 202,
#'                             120, 200, 220, 224, 130, 205, 225, 140, 215, 150))
#' tri <- triangle(long, "year", "age", "paid")
#' dc <- development_correlation(tri)
#' dc
#' dc@pairs
#' summary(dc)
development_correlation_test <- S7::new_class(
  "development_correlation_test",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("DevelopmentCorrelationTest"),
    t = S7::new_property(S7::class_double, getter = function(self) self@ptr$t()),
    variance = S7::new_property(S7::class_double, getter = function(self) self@ptr$variance()),
    ci = S7::new_property(S7::class_double, getter = function(self) self@ptr$ci()),
    range = S7::new_property(S7::class_double, getter = function(self) {
      c(lower = self@ptr$lower(), upper = self@ptr$upper())
    }),
    passes = S7::new_property(S7::class_logical, getter = function(self) self@ptr$passes()),
    pairs = S7::new_property(S7::class_data.frame, getter = function(self) {
      t <- self@ptr$table()
      data.frame(age = t$age, n = t$n, T_k = t$t, weight = t$weight)
    })
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

#' @rdname development_correlation_test
#' @export
development_correlation <- function(x, column = NULL, ci = 0.5) {
  ci <- single_number(ci, "ci")
  if (!S7::S7_inherits(x, mack_fit) && !S7::S7_inherits(x, triangle)) {
    stop("x must be a triangle or a mack_fit", call. = FALSE)
  }
  ptr <- if (S7::S7_inherits(x, mack_fit)) {
    reserving_result(x@ptr$development_correlation(ci))
  } else {
    reserving_result(x@ptr$development_correlation(fit_column(x, column), ci))
  }
  development_correlation_test(ptr = ptr)
}

S7::method(print, development_correlation_test) <- function(x, ...) {
  r <- x@range
  cat("<development_correlation_test> Mack's development-factor correlation test\n")
  cat(sprintf("T = %s, Var[T] = %s\n", format(x@t, digits = 10), format(x@variance, digits = 10)))
  cat(sprintf("%s%%-range = (%s; %s)\n", format(100 * x@ci), format(r[[1]], digits = 10),
              format(r[[2]], digits = 10)))
  cat(sprintf("Development factor correlation: %s\n", if (x@passes) "not detected" else "detected"))
  invisible(x)
}

S7::method(summary, development_correlation_test) <- function(object, ...) {
  r <- object@range
  list(
    Results = data.frame(Value = c(object@t, 0, object@variance),
                         row.names = c("T", "E[T]", "Var[T]")),
    Range = data.frame(Value = unname(r), row.names = c("Lower", "Upper")),
    Table = object@pairs
  )
}

#' ODP bootstrap
#'
#' Over-dispersed Poisson bootstrap of the chain ladder (England and Verrall
#' 2002), as R ChainLadder's `BootChainLadder()`: adjusted Pearson residuals
#' of the fitted chain ladder (volume-weighted by default) are resampled into pseudo triangles,
#' each is re-projected, and process error is added to every future
#' incremental value. The scale and residuals match `BootChainLadder()`
#' exactly, and the reserve distribution within Monte Carlo error
#' (`validation/reference/reserving_bootstrap_r.csv`).
#'
#' Every segment of the triangle is bootstrapped with its own residuals and
#' scale, into one joint distribution of the reserves, the segments
#' depending on each other as `dependence` says: independently by default,
#' synchronized, or rank-correlated to a Spearman matrix. The joint
#' distribution goes on to the portfolio's risk measure and its allocation
#' to the lines ([capital_allocation()]). Simulation `i` uses random stream `i` of
#' `seed` for every segment in turn, so results do not depend on the number
#' of threads.
#'
#' Properties of the fit: `chain_ladder` (the [chain_ladder_fit] the
#' bootstrap is centred on), `origins`, `development`, `fitted` (fitted
#' incremental values) and `residuals` (adjusted Pearson residuals
#' `(x - m) / sqrt(|m|) * sqrt(n / (n - p))`), both origin x development
#' matrices with `NA` where not observed, `scale` (the dispersion `phi`) and
#' `reserves`, a [predictive_distribution] of the reserve with the
#' triangle's keys and `origin` as dimensions and one component per segment
#' and origin, so `aggregate(boot@reserves, keep = "lob")` keeps the
#' dependence between segments. `mean()`, `quantile()`, [VaR()] and
#' [TVaR()] of `reserves` describe the total reserve. Columns of
#' [draw_matrix()] follow `origins`. `fitted`, `residuals` and `scale` need
#' a single-segment fit: with several segments use [segment()], or
#' [totals_frame()] for the scales.
#'
#' `cells` is `NULL` unless the fit was made with `cells = TRUE`: then a
#' [predictive_distribution] of each simulation's future incremental
#' values, as simulated with their process error, with the triangle's
#' keys, `origin` and `development` (the age in months at the end of the
#' cell's development period) as dimensions; one component per future
#' cell, each origin's cells after its latest age in age order, segment by
#' segment as `reserves`, and one row per simulation in the reserves'
#' order (under `dependence = "rank_correlation"` each segment's cells move
#' with its reserves). With a `tail` each origin has one more cell, at the
#' oldest age plus one development period, kept in every simulation even
#' when it is 0; a fully developed origin with no tail has no cell. Each
#' origin's cells sum to its reserve in every simulation, so
#' `aggregate(boot@cells, c(keys, "origin"))` gives `reserves`.
#' [reinflate_draws()] takes them as they are. [segment()] keeps its
#' segment's part of them, `NULL` when that segment has no future cell.
#'
#' @param triangle A cumulative [triangle], with any number of segments,
#'   every origin observed from the first age up to its latest.
#' @param column Name of the column to fit; by default the only one.
#' @param n_sims Number of simulations; positive.
#' @param seed Seed of the simulation streams, a non-negative whole number.
#' @param process Process error on each simulated future incremental value:
#'   `"gamma"` (mean the expected value, variance `scale * |mean|`, R's
#'   `process.distr = "gamma"`) or `"none"` for parameter error only.
#' @param tail Development past the oldest age: a number (a constant
#'   factor), [tail_constant()], [tail_curve()], [tail_bondy()] or
#'   [tail_log_linear()], as in [chain_ladder()]; 1 (no tail, as R's
#'   `BootChainLadder`) by default. An estimated tail (a curve, Bondy or
#'   the log-linear rule) is refitted on each simulation's pseudo factors,
#'   which gives its parameter error; a constant one is fixed unless
#'   `tail_std_err` is given. The step from the oldest age to ultimate is
#'   one more future increment, with mean the pseudo value at the oldest
#'   age times the tail factor less 1 and the same process error.
#'   [odp_one_year()] takes it with `bootstrap_tail = TRUE`. R's
#'   rule ([tail_log_linear()]) refitted on the ODP's pseudo factors is
#'   often exactly 1 (5.7% of simulations on RAA) and on average high
#'   (RAA's oldest origin's mean reserve 78% above the plug-in); a constant
#'   tail with `tail_std_err` has neither.
#' @param tail_std_err Standard error of a constant tail factor: each
#'   simulation draws the factor from the lognormal with the factor as mean
#'   and this standard deviation. `NULL` keeps it fixed, unlike
#'   [mack_bootstrap()], which extrapolates Mack's standard error; unused
#'   when the factor is 1, and an error with an estimated tail.
#' @param dependence How the segments of a multi-segment triangle depend on
#'   each other: `"independent"`, each resampling its own residuals;
#'   `"synchronized"`, every segment resampling the residuals of the same
#'   origins and ages in each simulation (the synchronous bootstrap of
#'   Taylor and McGuire 2007 and Kirschner, Kerley and Isaacs 2008), so the
#'   lines' parameter error takes the correlation of their residuals while
#'   process error stays independent, which needs the same origins, ages and
#'   observed cells in every segment; or `"rank_correlation"`, each segment
#'   bootstrapped independently and the segments' simulations then
#'   reordered as whole rows (Iman-Conover on the segment totals) to the
#'   Spearman matrix `spearman` and put in a random order, so that row `i`
#'   is no longer simulation `i` but any subset of rows is a fair sample.
#' @param spearman With `dependence = "rank_correlation"` only: Spearman's
#'   rho between the segments' totals, a symmetric matrix with a unit
#'   diagonal and one row and column per segment in index order. It is
#'   converted to the normal scores' correlation `2 sin(pi rho / 6)`, which
#'   must be positive definite.
#' @param ldf,ldf_kind,ldf_weight,ldf_origin,ldf_underwriting A selected development pattern, as in
#'   [chain_ladder()]. The residuals and the scale come from the triangle's
#'   own estimated factors. Each simulation then uses
#'   `w * selected + (1 - w) * pseudo` at the selected ages, so a fully
#'   selected factor is the same in every simulation (no parameter error)
#'   and a blended one moves by `1 - w` times the pseudo factor's
#'   deviation. The origins' level still moves (each simulation projects
#'   from its pseudo latest values), so even a fully selected pattern keeps
#'   part of the spread: with every factor selected and no process error,
#'   about 73% of the unblended standard deviation on RAA. This is the
#'   ODP's parameter error in the origins' levels, which a development
#'   pattern does not fix, and it is kept on purpose; [mack_bootstrap()]
#'   projects from the observed latest values and keeps only the process
#'   error. A supplied pattern lowers the reported uncertainty. With no
#'   `tail`, a cumulative pattern to the oldest age implies a constant tail
#'   (`pattern_tail` of [chain_ladder()]), the same in every simulation
#'   unless `tail_std_err` is given.
#' @param by_age A list named by starting month, e.g.
#'   `list("12" = list(average = "simple", n_periods = 5))`. Each entry defaults to
#'   volume weighting over all periods with `drop_high` and `drop_low` both zero.
#'   Other ages use the model settings. Mack and the bootstraps accept volume,
#'   simple and regression averages.
#' @param n_periods,drop_high,drop_low,exclude Which link ratios the fitted
#'   chain ladder behind [odp_bootstrap()] averages, as in [chain_ladder()]
#'   (the bootstrap has no `average`). The fitted values are back-cast with
#'   the factors under the exclusions; an incremental cell has a residual
#'   only if the link ratio it closes is kept (the first age's cells always
#'   do), and the pseudo factors average the kept links only. The drops
#'   are fixed on the observed triangle: the simulated triangles are not
#'   ranked again. The scale is the sum of the kept squared residuals over
#'   `N - p` (chainladder-python's rule), which is biased low under
#'   exclusions: on RAA with `n_periods = 3` it is about 70% of the plain
#'   scale (694 against 984), and the standard deviations are
#'   correspondingly narrow. See [odp_one_year()] for the one-year view.
#' @param cells `TRUE` to keep each simulation's future incremental values
#'   in the fit's `cells`, for [reinflate_draws()]. The reserves and
#'   patterns are the same, bit for bit, with and without them, since
#'   keeping them draws no other random number. They take `n_sims` times
#'   the number of future cells in memory (about 4 MB on RAA at 10,000
#'   simulations, 66 MB on a 40 by 40 quarterly triangle), so they are kept
#'   only when asked for. An error when no segment has a future cell (a
#'   fully developed triangle with no `tail`).
#' @param cell_levels The percentile levels, each in `[0, 1]`, at which the
#'   fit keeps each projected cell's simulated cumulative value summarised
#'   (with its mean and standard deviation) for [completed()], dropping the
#'   draws unless `cells = TRUE`; `c(0.05, 0.5, 0.95)` by default, none with
#'   `numeric(0)`. The reserves are the same at any levels. While the fit
#'   runs it holds the cells' draws to read exact percentiles.
#' @param ptr An `OdpBootstrapFit` pointer; used internally.
#' @returns An `odp_bootstrap_fit` object.
#' @seealso [chain_ladder()], [mack()]; [odp_one_year()] for the one-year
#'   view on the same bootstrap.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' boot <- odp_bootstrap(triangle(long, "year", "age", "paid"), n_sims = 2000, seed = 42)
#' boot@scale
#' boot@reserves@keys
#' mean(boot@reserves)
#' quantile(boot@reserves, 0.995)
odp_bootstrap_fit <- S7::new_class(
  "odp_bootstrap_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("OdpBootstrapFit"),
    chain_ladder = chain_ladder_fit,
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    fitted = S7::new_property(S7::class_double, getter = function(self) {
      origin_matrix(self, reserving_result(self@ptr$fitted(), call = NULL))
    }),
    residuals = S7::new_property(S7::class_double, getter = function(self) {
      origin_matrix(self, reserving_result(self@ptr$residuals(), call = NULL))
    }),
    scale = S7::new_property(S7::class_double, getter = function(self) {
      reserving_result(self@ptr$scale(), call = NULL)
    }),
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

# A bootstrap's cell_levels as the binding takes them: a numeric vector,
# possibly empty, each level in [0, 1].
cell_levels_arg <- function(levels) {
  levels <- as.double(levels)
  if (anyNA(levels) || any(levels < 0 | levels > 1)) {
    stop("`cell_levels` must each be in [0, 1]", call. = FALSE)
  }
  levels
}

# A bootstrap fit's cells: a predictive_distribution, or NULL when the fit
# kept none.
bootstrap_cells <- function(ptr) {
  cells <- ptr$cells()
  if (is.null(cells)) NULL else predictive_distribution(ptr = cells)
}

# A row-major origin x development vector as a matrix with dimnames; NaN
# (unobserved) becomes NA.
origin_matrix <- function(fit, flat) {
  m <- matrix(flat, nrow = length(fit@origins), byrow = TRUE,
              dimnames = list(origin = fit@origins, development = as.character(fit@development)))
  m[is.nan(m)] <- NA_real_
  m
}

#' @rdname odp_bootstrap_fit
#' @export
odp_bootstrap <- function(triangle, column = NULL, n_sims = 10000, seed = 0,
                          process = c("gamma", "none"), tail = 1, tail_std_err = NULL,
                          dependence = c("independent", "synchronized", "rank_correlation"),
                          spearman = NULL, ldf = NULL, ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL,
                          n_periods = NULL, drop_high = 0, drop_low = 0, cells = FALSE,
                          cell_levels = c(0.05, 0.5, 0.95), exclude = NULL, by_age = NULL) {
  column <- fit_column(triangle, column)
  process <- match.arg(process)
  dependence <- match.arg(dependence)
  excl <- development_args("volume", "log-linear", n_periods, drop_high, drop_low,
                           exclude = exclude, by_age = by_age)$excl
  ptr <- reserving_result(triangle@ptr$odp_bootstrap(column, single_number(n_sims, "n_sims"),
                                                single_number(seed, "seed"), process,
                                                tail_ptr(tail),
                                                optional_number(tail_std_err, "tail_std_err"),
                                                dependence, spearman_arg(spearman),
                                                ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting), excl,
                                                single_flag(cells, "cells"),
                                                cell_levels_arg(cell_levels)))
  odp_bootstrap_fit(ptr = ptr)
}

# `spearman` as the binding takes it: NULL, or a square numeric matrix
# flattened row-major.
spearman_arg <- function(spearman) {
  if (is.null(spearman)) {
    return(NULL)
  }
  if (!is.numeric(spearman) || !is.matrix(spearman) || nrow(spearman) != ncol(spearman)) {
    stop("spearman must be a square numeric matrix, one row and column per segment",
         call. = FALSE)
  }
  as.double(t(spearman))
}

# The settings of bayes_odp() and bayes_odp_spec() that are numbers, checked.
bayes_odp_settings <- function(intercept_sd, origin_sd, development_sd, chains, tune, draws,
                               target_accept, max_depth) {
  list(intercept_sd = single_number(intercept_sd, "intercept_sd"),
       origin_sd = single_number(origin_sd, "origin_sd"),
       development_sd = single_number(development_sd, "development_sd"),
       chains = single_number(chains, "chains"), tune = single_number(tune, "tune"),
       draws = single_number(draws, "draws"),
       target_accept = single_number(target_accept, "target_accept"),
       max_depth = single_number(max_depth, "max_depth"))
}

# The settings of meyers() and meyers_spec() that are numbers, checked.
meyers_settings <- function(logelr_mean, logelr_sd, origin_sd, development_sd, gamma_sd,
                            rho_shape, chains, tune, draws, target_accept, max_depth) {
  list(logelr_mean = single_number(logelr_mean, "logelr_mean"),
       logelr_sd = single_number(logelr_sd, "logelr_sd"),
       origin_sd = single_number(origin_sd, "origin_sd"),
       development_sd = single_number(development_sd, "development_sd"),
       gamma_sd = single_number(gamma_sd, "gamma_sd"),
       rho_shape = single_number(rho_shape, "rho_shape"),
       chains = single_number(chains, "chains"), tune = single_number(tune, "tune"),
       draws = single_number(draws, "draws"),
       target_accept = single_number(target_accept, "target_accept"),
       max_depth = single_number(max_depth, "max_depth"))
}

#' Bayesian over-dispersed Poisson chain ladder
#'
#' The Bayesian chain ladder of England and Verrall (2002, 2006): the
#' over-dispersed Poisson model of a cumulative triangle's incremental
#' values with mean `exp(c + a[w] + b[d])` (`a[1] = b[1] = 0`), normal
#' priors on the log scale (`c` centred on the log of the mean observed
#' increment, the others on 0), and the chain ladder's Pearson scale `phi`
#' (the `scale` of [odp_bootstrap()]) plugged in. The posterior is sampled
#' with NUTS, and each draw projects the future cells up to the oldest
#' observed age (no tail) with the process error of `process`, as
#' [odp_bootstrap()] does. Every origin's and every development column's
#' observed increments must sum to more than zero; negative cells are
#' allowed. One `seed` replays a fit exactly, whatever the number of
#' threads: the chains and the simulations each take a seed derived from
#' it.
#'
#' Failed MCMC diagnostics (R-hat above 1.01, bulk or tail ESS below 100
#' per chain, any divergent transition) do not fail the fit:
#' `bayes_odp()` raises one [warning()] listing them, and they stay in the
#' fit's `diagnostics`.
#'
#' Properties of the fit: `chain_ladder` (the volume-weighted
#' [chain_ladder_fit] whose latest values and scale the model uses),
#' `origins`, `development`, `scale` (the plugged-in `phi`), `reserves` (a
#' [predictive_distribution] of the reserve with dimension `origin`, one
#' component per origin, laid out as [odp_bootstrap()]'s), `diagnostics` (a
#' list of `max_rhat`, `min_ess_bulk`, `min_ess_tail`, `divergences` and
#' `warnings`), `summary` (the posterior summary as `bayes_glm_model`'s:
#' `parameter`, `mean`, `sd`, `q05`, `q50`, `q95`, `rhat`, `ess_bulk` and
#' `ess_tail`; also `summary(fit)`) and `draws` (a matrix of the posterior
#' draws of `c`, `a[2]`, ..., `b[2]`, ..., one row per draw, chain by
#' chain). [bayes_loo()] gives the PSIS-LOO of the observed increments, with
#' the normalised over-dispersed Poisson density as the pointwise term, so
#' compare it only with models of the same incremental values; it is an
#' error on a triangle with a negative increment. `as.data.frame()`,
#' [totals_frame()], [development_frame()] and [segment()] work as for
#' [odp_bootstrap()], with the `mean` and `std_dev` of the posterior
#' predictive reserve. `cells` is `NULL` unless the fit was made with
#' `cells = TRUE`, and [completed()] gives the completed triangle with each
#' projected cell's spread over the simulations, from the summary kept at
#' `cell_levels` or from the cells.
#'
#' Errors: as [odp_bootstrap()]; if the triangle has several segments; if a
#' prior standard deviation is not positive and finite or a sampler setting
#' is invalid; or if an origin's or a development column's increments do
#' not sum to more than zero.
#'
#' @param triangle A cumulative [triangle] with one segment, every origin
#'   observed from the first age up to its latest.
#' @param column Name of the column to fit; by default the only one.
#' @param intercept_sd Standard deviation of the normal prior on the
#'   intercept `c`.
#' @param origin_sd Standard deviation of the normal prior on each origin
#'   effect `a[w]`, `w >= 2`.
#' @param development_sd Standard deviation of the normal prior on each
#'   development effect `b[d]`, `d >= 2`.
#' @param process Process error on each simulated future increment:
#'   `"gamma"` (mean `mu`, variance `phi * mu`) or `"none"` for parameter
#'   error only.
#' @param chains,tune,draws NUTS chains, warm-up draws per chain and kept
#'   draws per chain.
#' @param n_sims Number of predictive simulations, independent of the number
#'   of posterior draws; positive.
#' @param seed Seed of the chains and of the simulations, a non-negative
#'   whole number.
#' @param target_accept Target mean acceptance rate of the step-size
#'   adaptation; above NUTS's usual 0.8, which on triangles such as RAA
#'   usually leaves a few divergent transitions.
#' @param max_depth Largest NUTS tree depth.
#' @param cells Whether to keep each future cell's simulated incremental
#'   value in the fit's `cells` (a [predictive_distribution] with
#'   dimensions `origin` and `development`, each origin's cells summing to
#'   its reserve in every simulation); the reserves are the same, bit for
#'   bit, with and without them. They take `n_sims` times the number of
#'   future cells in memory, and it is an error when the triangle has no
#'   future cell.
#' @param cell_levels The percentile levels, each in `[0, 1]`, at which the
#'   fit keeps each projected cell's simulated cumulative value summarised
#'   (with its mean and standard deviation) for [completed()], dropping the
#'   draws unless `cells = TRUE`; `c(0.05, 0.5, 0.95)` by default, none with
#'   `numeric(0)`. The reserves are the same at any levels.
#' @param ptr A `BayesOdpFit` pointer; used internally.
#' @returns A `bayes_odp_fit` object.
#' @seealso [odp_bootstrap()], [bayes_loo()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' fit <- bayes_odp(triangle(long, "year", "age", "paid"), n_sims = 2000, seed = 1)
#' fit@diagnostics$max_rhat
#' head(fit@summary)
#' mean(fit@reserves)
#' quantile(fit@reserves, 0.995)
bayes_odp_fit <- S7::new_class(
  "bayes_odp_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("BayesOdpFit"),
    chain_ladder = chain_ladder_fit,
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale()),
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution,
    diagnostics = S7::new_property(S7::class_list, getter = function(self) {
      self@ptr$diagnostics()
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- self@ptr$parameter_names()
      matrix(self@ptr$draws(), ncol = length(nm), byrow = TRUE, dimnames = list(NULL, nm))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

#' @rdname bayes_odp_fit
#' @export
bayes_odp <- function(triangle, column = NULL, intercept_sd = 10, origin_sd = 10,
                      development_sd = 10, process = c("gamma", "none"), chains = 4,
                      tune = 1000, draws = 1000, n_sims = 10000, seed = 0,
                      target_accept = 0.95, max_depth = 10, cells = FALSE,
                      cell_levels = c(0.05, 0.5, 0.95)) {
  column <- fit_column(triangle, column)
  process <- match.arg(process)
  k <- bayes_odp_settings(intercept_sd, origin_sd, development_sd, chains, tune, draws,
                           target_accept, max_depth)
  ptr <- reserving_result(triangle@ptr$bayes_odp(
    column, k$intercept_sd, k$origin_sd, k$development_sd, process, k$chains, k$tune, k$draws,
    single_number(n_sims, "n_sims"), single_number(seed, "seed"), k$target_accept,
    k$max_depth, single_flag(cells, "cells"), cell_levels_arg(cell_levels)))
  fit <- bayes_odp_fit(ptr = ptr)
  failed <- fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_odp: the MCMC diagnostics failed; check them before relying on the fit: ",
            paste(failed, collapse = "; "), call. = FALSE)
  }
  fit
}

#' Bayesian over-dispersed Poisson chain ladder over segments
#'
#' [bayes_odp()] fitted to every segment of a triangle column, each segment
#' with its own posterior (the same model and settings, sampled
#' independently), into one joint posterior predictive distribution of the
#' reserves laid out as [odp_bootstrap()]'s, the segments depending on each
#' other as `dependence` says. Segment `k` (in index order) takes seeds
#' derived from `seed` and `k` for its chains and its simulations, so
#' independent segments share no random numbers, and a segment's draws
#' differ from [bayes_odp()] of that segment alone. Failed MCMC diagnostics
#' raise one [warning()] listing every segment's messages, each prefixed
#' with its segment's label.
#'
#' Properties of the fit: `chain_ladder` (the volume-weighted
#' [chain_ladder_fit] of every segment), `origins`, `development`,
#' `reserves` (a [predictive_distribution] with the triangle's keys and
#' `origin` as dimensions, one component per segment and origin, so
#' `aggregate(fit@reserves, keep = "lob")` keeps the dependence between
#' segments) and `diagnostics` (a data.frame with one row per segment: the
#' key columns, `max_rhat`, `min_ess_bulk`, `min_ess_tail`, `divergences`
#' and `warnings`, the segment's messages joined by `"; "`). `scale`,
#' `summary`, `draws` and [bayes_loo()] are those of [bayes_odp_fit] and
#' need a single-segment fit: with several segments use [segment()], or
#' [totals_frame()] for the scales. `as.data.frame()`, [totals_frame()],
#' [development_frame()] and [segment()] work as for [odp_bootstrap()].
#' `cells` holds each segment's future cells with `cells = TRUE`, moving
#' with the segment's reserves under a rank correlation; [completed()]
#' needs a fit of one segment (choose it with [segment()]).
#'
#' Errors: as [bayes_odp()] for any segment (the message names the
#' segment); `dependence = "synchronized"`, before any sampling, since it
#' resamples the residuals of the same cells in every segment and a
#' posterior has no residuals to share; or a `spearman` matrix that does
#' not fit the segments.
#'
#' @inheritParams bayes_odp_fit
#' @param triangle A cumulative [triangle] with any number of segments,
#'   every origin observed from the first age up to its latest.
#' @param dependence How the segments depend on each other:
#'   `"independent"`, each segment's own posterior and simulations; or
#'   `"rank_correlation"`, the segments' simulations reordered as whole rows
#'   (Iman-Conover on the segment totals) to the Spearman matrix `spearman`
#'   and put in a random order, as [odp_bootstrap()]'s. `"synchronized"` is
#'   accepted as [odp_bootstrap()] takes it, and is an error here.
#' @param spearman With `dependence = "rank_correlation"` only: Spearman's
#'   rho between the segments' totals, as [odp_bootstrap()]'s.
#' @param ptr A `BayesOdpFits` pointer; used internally.
#' @returns A `bayes_odp_fits` object.
#' @seealso [bayes_odp()], [odp_bootstrap()].
#' @export
#' @examples
#' long <- data.frame(lob = rep(c("auto", "home"), each = 10),
#'                    year = rep(rep(2018:2021, 4:1), 2),
#'                    age = rep(c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12), 2),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130,
#'                             200, 300, 330, 340, 220, 340, 360, 240, 350, 260))
#' tri <- triangle(long, "year", "age", "paid", keys = "lob")
#' # Short chains may miss a diagnostic threshold.
#' fits <- suppressWarnings(bayes_odp_segments(tri, tune = 300, draws = 300, n_sims = 1000))
#' fits@reserves@keys
#' fits@diagnostics
#' segment(fits, lob = "home")@scale
bayes_odp_fits <- S7::new_class(
  "bayes_odp_fits",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("BayesOdpFits"),
    chain_ladder = chain_ladder_fit,
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    scale = S7::new_property(S7::class_double, getter = function(self) {
      reserving_result(self@ptr$scale(), call = NULL)
    }),
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution,
    diagnostics = S7::new_property(S7::class_data.frame, getter = function(self) {
      d <- self@ptr$diagnostics_table()
      out <- fit_table_frame(d$table)
      out$divergences <- as.integer(out$divergences)
      out$warnings <- d$warnings
      out
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- reserving_result(self@ptr$parameter_names(), call = NULL)
      matrix(reserving_result(self@ptr$draws(), call = NULL), ncol = length(nm), byrow = TRUE,
             dimnames = list(NULL, nm))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

#' @rdname bayes_odp_fits
#' @export
bayes_odp_segments <- function(triangle, column = NULL, intercept_sd = 10, origin_sd = 10,
                               development_sd = 10, process = c("gamma", "none"), chains = 4,
                               tune = 1000, draws = 1000, n_sims = 10000, seed = 0,
                               target_accept = 0.95, max_depth = 10,
                               dependence = c("independent", "rank_correlation", "synchronized"),
                               spearman = NULL, cells = FALSE,
                               cell_levels = c(0.05, 0.5, 0.95)) {
  column <- fit_column(triangle, column)
  process <- match.arg(process)
  dependence <- match.arg(dependence)
  ptr <- reserving_result(triangle@ptr$bayes_odp_segments(
    column, single_number(intercept_sd, "intercept_sd"), single_number(origin_sd, "origin_sd"),
    single_number(development_sd, "development_sd"), process, single_number(chains, "chains"),
    single_number(tune, "tune"), single_number(draws, "draws"), single_number(n_sims, "n_sims"),
    single_number(seed, "seed"), single_number(target_accept, "target_accept"),
    single_number(max_depth, "max_depth"), dependence, spearman_arg(spearman),
    single_flag(cells, "cells"), cell_levels_arg(cell_levels)))
  fit <- bayes_odp_fits(ptr = ptr)
  d <- fit@diagnostics
  failed <- d$warnings != ""
  if (any(failed)) {
    keys <- setdiff(names(d), c("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                                "warnings"))
    label <- if (length(keys)) {
      paste0(do.call(paste, c(unname(as.list(d[failed, keys, drop = FALSE])), sep = " / ")), ": ")
    } else {
      ""
    }
    warning("bayes_odp_segments: the MCMC diagnostics failed; check them before relying on ",
            "the fit: ", paste0(label, d$warnings[failed], collapse = "; "), call. = FALSE)
  }
  fit
}

#' One-year view of the Bayesian chain ladder
#'
#' The claims development result (CDR) over the coming year of
#' [bayes_odp()], by Pareto smoothed importance sampling of the posterior
#' (decision 16 of `docs/design/reserving-bayes.md`).
#' `bayes_odp_one_year()` fits the posterior and the lifetime reserves as
#' [bayes_odp()] does with the same settings. Each simulation picks a
#' posterior draw, draws the year's increments from it with `process`
#' error (the cells valued in the next twelve months, as in
#' [odp_one_year()]), reweights every posterior draw by the year's quasi
#' likelihood with the `scale` and the priors unchanged, and smooths the
#' weights (one Pareto k per simulation). Origin `w`'s CDR is
#' `E[R[w] | D0] - (X[w] + E[R'[w] | D0, X])`, with `R` the expected
#' run-off at the opening, `X` the year's payments and `R'` the expected
#' run-off after the year, each expectation the (weighted) mean over the
#' posterior draws; its mean is about zero. Every cell up to the end of the
#' year is observed and conditioned on, also for an origin that lags the
#' valuation.
#'
#' A simulation whose Pareto k is above `k_threshold` is flagged. With
#' `refit = "moment_match_then_refit"` (the default) its posterior draws
#' are first moved by affine maps to the moments the weights estimate
#' (moment matching, as `loo::loo_moment_match()`), and only a simulation
#' whose k stays above `k_threshold` is refitted with NUTS on the triangle
#' extended by its year, with the model's sampler. 14% to 26% of the
#' simulations are flagged on RAA and GenIns; matching rescues nearly all
#' of them, within 0.04 to 0.06 sd of their refits, at about 1 ms each
#' against about 26 ms for a refit, so a default run of 10,000 simulations
#' takes a few seconds in a release build. `"refit_flagged"` refits every
#' flagged simulation (one to two minutes there), and `"reweight_only"`
#' takes about a second. On RAA and GenIns
#' the standard deviation of the total CDR agrees with [odp_one_year()]'s
#' on average over seeds (with `"reweight_only"`, a ratio of 1.001 on RAA
#' and 1.006 on GenIns over 80 seeds); any single run of 10,000
#' simulations is within a few percent of it. A triangle with no cells in
#' the coming year (every origin at the last age) has a CDR of zero,
#' Pareto k of 0 and no refits.
#'
#' `bayes_odp_one_year_segments()` does the same in every segment of the
#' triangle, each segment's posterior and simulations as in
#' [bayes_odp_segments()] (segment `k`'s own seeds), into one joint CDR,
#' the segments depending on each other as `dependence` says:
#' `"independent"`, or `"rank_correlation"` by Iman-Conover on the
#' segments' total CDR, as the bootstraps' one-year view does.
#'
#' Failed MCMC diagnostics of the fit raise one [warning()] listing them,
#' and refits that failed theirs raise another (each prefixed with its
#' segment's label over segments).
#'
#' Properties of a `bayes_one_year_fit`: `fit` (the [bayes_odp_fit], the
#' [bayes_bf_fit] from [bayes_bf_one_year()], the [bayes_bf_normalised_fit] from
#' [bayes_bf_normalised_one_year()] or the [meyers_fit] from
#' [meyers_one_year()], with the posterior and lifetime reserves),
#' `chain_ladder`, `origins`,
#' `development`; per origin (named as a [chain_ladder_fit]'s) `latest`,
#' `opening_ultimate` and `opening_reserve` (the posterior mean reserve on
#' the observed triangle); `cdr`, a [predictive_distribution] of the CDR
#' with dimension `origin` (a negative value is an adverse development, and
#' `-quantile(fit@cdr, 0.005)` is the one-year loss at 99.5%); `pareto_k`
#' (one per simulation, `Inf` when too few weights differ to fit the tail),
#' `refitted` (the simulations refitted with NUTS, 1-based),
#' `moment_matched` (the simulations moment matching rescued, 1-based;
#' empty unless `refit = "moment_match_then_refit"`, when each flagged
#' simulation is in it, in `refitted` or in `unrefitted`), `unrefitted`
#' (the simulations due for a refit beyond `max_refits`, reweighted
#' instead, 1-based),
#' `refit_warnings` (how many refits had a diagnostic warning),
#' `k_threshold` and `flagged_share` (the share of simulations above it,
#' whether or not they were refitted). A `bayes_one_year_fits` has the
#' same, without `fit`, with `keys`, `index`, `scale` (the ODP's only),
#' `premium` (Meyers' only) and `diagnostics` (a data.frame as
#' [bayes_odp_segments()]'s), and with `cdr` keyed by the triangle's keys
#' and `origin`; `scale`, `premium`, `pareto_k`, `refitted`,
#' `moment_matched`, `unrefitted`, `refit_warnings` and `flagged_share` need a
#' single-segment fit: use
#' [segment()] or [totals_frame()]. `as.data.frame()` has one row per
#' segment and origin: `origin`, `latest`, `opening_ultimate`,
#' `opening_reserve`, and the `cdr_mean` and `cdr_std_dev` of the CDR;
#' [totals_frame()] one per segment, with the `scale` and the
#' `flagged_share` too.
#'
#' Errors: as [bayes_odp()] (or [bayes_odp_segments()]); a `k_threshold`
#' that is `NaN`.
#'
#' These are Python's `BayesOdp.one_year()` and
#' `BayesOdp.one_year_segments()`, which return a `BayesOneYearFit` and a
#' `BayesOneYearFits`.
#'
#' @inheritParams bayes_odp_fits
#' @param k_threshold The Pareto k above which a simulation's importance
#'   weights are not trusted (the threshold of Vehtari et al. 2024 for a
#'   few thousand draws).
#' @param refit What happens to a flagged simulation:
#'   `"moment_match_then_refit"` (the default) moves the posterior draws by
#'   affine maps to the moments the weights estimate (moment matching, as
#'   `loo::loo_moment_match()`), refitting only a simulation whose k stays
#'   above `k_threshold`; `"refit_flagged"` refits it with NUTS;
#'   `"reweight_only"` reweights it anyway (fast, biased where k is high);
#'   `"refit_all"` refits every simulation, to check the reweighting.
#' @param max_refits The most simulations refitted with NUTS: the first
#'   this many due for a refit, in simulation order; the others are
#'   reweighted as they are (as unreliable as their k says), listed in
#'   `unrefitted` and warned about. `NULL` (the default) refits every one,
#'   `0` none. In the `_segments` functions it applies to each segment, so
#'   k segments refit at most k times this many.
#' @param one_year_sims The number of one-year simulations, or `NULL` (the
#'   default) for the model's one-year default: `n_sims` for
#'   `bayes_odp_one_year()` and `bayes_bf_one_year()`, and `n_sims` capped
#'   at 2,000 for `meyers_one_year()`. The lifetime reserves keep `n_sims`.
#'   A smaller count gives the first simulations of a larger one.
#' @param ptr A `BayesOneYearFit` or `BayesOneYearFits` pointer; used
#'   internally.
#' @returns A `bayes_one_year_fit` or `bayes_one_year_fits` object.
#' @seealso [bayes_odp()], [odp_one_year()] for the ODP bootstrap's one-year
#'   view, [claims_development_result()] for Merz and Wuthrich's.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' tri <- triangle(long, "year", "age", "paid")
#' view <- bayes_odp_one_year(tri, n_sims = 1000, seed = 1, refit = "reweight_only")
#' view@opening_reserve
#' view@flagged_share
#' # The one-year view is narrower than the lifetime view.
#' c(one_year = sqrt(variance(view@cdr)), lifetime = sqrt(variance(view@fit@reserves)))
#' as.data.frame(view)
bayes_one_year_fit <- S7::new_class(
  "bayes_one_year_fit",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(f(self), origin_names(self@chain_ladder@ptr))
      })
    }
    list(
      ptr = S7::new_S3_class("BayesOneYearFit"),
      fit = S7::class_any,
      chain_ladder = S7::new_property(chain_ladder_fit, getter = function(self) {
        self@fit@chain_ladder
      }),
      origins = S7::new_property(S7::class_character, getter = function(self) {
        self@chain_ladder@origins
      }),
      development = S7::new_property(S7::class_integer, getter = function(self) {
        self@chain_ladder@development
      }),
      latest = by_origin(function(self) self@chain_ladder@ptr$latest()),
      opening_ultimate = by_origin(function(self) self@ptr$opening_ultimate()),
      opening_reserve = by_origin(function(self) self@ptr$opening_reserve()),
      cdr = predictive_distribution,
      pareto_k = S7::new_property(S7::class_double, getter = function(self) self@ptr$pareto_k()),
      refitted = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$refitted())
      }),
      moment_matched = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$moment_matched())
      }),
      unrefitted = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$unrefitted())
      }),
      refit_warnings = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$refit_warnings())
      }),
      k_threshold = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$k_threshold()
      }),
      flagged_share = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$flagged_share()
      })
    )
  }),
  constructor = function(ptr) {
    fit <- switch(ptr$model(),
      bayes_bf = bayes_bf_fit(ptr = ptr$bf_fit()),
      bayes_bf_normalised = bayes_bf_normalised_fit(ptr = ptr$bf_normalised_fit()),
      meyers = meyers_fit(ptr = ptr$meyers_fit()),
      bayes_odp_fit(ptr = ptr$fit())
    )
    S7::new_object(S7::S7_object(), ptr = ptr, fit = fit,
                   cdr = predictive_distribution(ptr = ptr$cdr()))
  }
)

#' @rdname bayes_one_year_fit
#' @export
bayes_one_year_fits <- S7::new_class(
  "bayes_one_year_fits",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(f(self), origin_names(self@chain_ladder@ptr))
      })
    }
    one <- function(class, f) {
      S7::new_property(class, getter = function(self) reserving_result(f(self@ptr), call = NULL))
    }
    list(
      ptr = S7::new_S3_class("BayesOneYearFits"),
      chain_ladder = chain_ladder_fit,
      keys = S7::new_property(S7::class_character, getter = function(self) self@chain_ladder@keys),
      index = S7::new_property(S7::class_data.frame, getter = function(self) {
        self@chain_ladder@index
      }),
      origins = S7::new_property(S7::class_character, getter = function(self) {
        self@chain_ladder@origins
      }),
      development = S7::new_property(S7::class_integer, getter = function(self) {
        self@chain_ladder@development
      }),
      latest = by_origin(function(self) self@chain_ladder@ptr$latest()),
      opening_ultimate = by_origin(function(self) self@ptr$opening_ultimate()),
      opening_reserve = by_origin(function(self) self@ptr$opening_reserve()),
      cdr = predictive_distribution,
      scale = one(S7::class_double, function(p) p$scale()),
      premium = one(S7::class_double, function(p) p$premium()),
      diagnostics = S7::new_property(S7::class_data.frame, getter = function(self) {
        d <- self@ptr$diagnostics_table()
        out <- fit_table_frame(d$table)
        out$divergences <- as.integer(out$divergences)
        out$warnings <- d$warnings
        out
      }),
      pareto_k = one(S7::class_double, function(p) p$pareto_k()),
      refitted = one(S7::class_integer, function(p) as.integer(reserving_result(p$refitted()))),
      moment_matched = one(S7::class_integer, function(p) {
        as.integer(reserving_result(p$moment_matched()))
      }),
      unrefitted = one(S7::class_integer, function(p) {
        as.integer(reserving_result(p$unrefitted()))
      }),
      refit_warnings = one(S7::class_integer, function(p) {
        as.integer(reserving_result(p$refit_warnings()))
      }),
      k_threshold = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$k_threshold()
      }),
      flagged_share = one(S7::class_double, function(p) p$flagged_share())
    )
  }),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   cdr = predictive_distribution(ptr = ptr$cdr()))
  }
)

# The settings of bayes_odp() as the one-year views pass them to Rust.
bayes_odp_run <- function(intercept_sd, origin_sd, development_sd, chains, tune, draws, n_sims,
                          seed, target_accept, max_depth) {
  list(
    priors = c(single_number(intercept_sd, "intercept_sd"), single_number(origin_sd, "origin_sd"),
               single_number(development_sd, "development_sd")),
    run = c(single_number(chains, "chains"), single_number(tune, "tune"),
            single_number(draws, "draws"), single_number(n_sims, "n_sims"),
            single_number(seed, "seed"), single_number(target_accept, "target_accept"),
            single_number(max_depth, "max_depth"))
  )
}

# One warning if any NUTS refit of a one-year view failed its diagnostics,
# and another if max_refits left simulations unrefitted; `labels` prefix
# each segment's count, `refits`, `warned` and `unrefitted` count them.
warn_refits <- function(caller, labels, refits, warned, unrefitted) {
  failed <- warned > 0
  if (any(failed)) {
    warning(caller, ": the MCMC diagnostics of NUTS refits in the one-year view failed ",
            "(R-hat, ESS or a divergence): ",
            paste0(labels[failed], warned[failed], " of ", refits[failed], " refits",
                   collapse = "; "), call. = FALSE)
  }
  left <- unrefitted > 0
  if (any(left)) {
    warning(caller, ": simulations due for a refit beyond max_refits were reweighted ",
            "instead, their reweighting as unreliable as their Pareto k (listed in ",
            "unrefitted): ", paste0(labels[left], unrefitted[left], collapse = "; "),
            call. = FALSE)
  }
}

# `max_refits` as Rust takes it: NULL for no limit, else a non-negative
# whole number.
max_refits_arg <- function(max_refits) {
  if (is.null(max_refits)) NULL else single_number(max_refits, "max_refits")
}

#' @rdname bayes_one_year_fit
#' @export
bayes_odp_one_year <- function(triangle, column = NULL, intercept_sd = 10, origin_sd = 10,
                               development_sd = 10, process = c("gamma", "none"), chains = 4,
                               tune = 1000, draws = 1000, n_sims = 10000, seed = 0,
                               target_accept = 0.95, max_depth = 10, k_threshold = 0.7,
                               refit = c("moment_match_then_refit", "refit_flagged",
                                         "reweight_only", "refit_all"),
                               max_refits = NULL, one_year_sims = NULL) {
  column <- fit_column(triangle, column)
  process <- match.arg(process)
  refit <- match.arg(refit)
  s <- bayes_odp_run(intercept_sd, origin_sd, development_sd, chains, tune, draws, n_sims, seed,
                     target_accept, max_depth)
  ptr <- reserving_result(triangle@ptr$bayes_odp_one_year(
    column, s$priors, process, s$run, single_number(k_threshold, "k_threshold"), refit,
    max_refits_arg(max_refits), optional_number(one_year_sims, "one_year_sims")))
  view <- bayes_one_year_fit(ptr = ptr)
  failed <- view@fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_odp_one_year: the MCMC diagnostics failed; check them before relying on the ",
            "fit: ", paste(failed, collapse = "; "), call. = FALSE)
  }
  warn_refits("bayes_odp_one_year", "", length(view@refitted), view@refit_warnings,
              length(view@unrefitted))
  view
}

#' @rdname bayes_one_year_fit
#' @export
bayes_odp_one_year_segments <- function(triangle, column = NULL, intercept_sd = 10,
                                        origin_sd = 10, development_sd = 10,
                                        process = c("gamma", "none"), chains = 4, tune = 1000,
                                        draws = 1000, n_sims = 10000, seed = 0,
                                        target_accept = 0.95, max_depth = 10,
                                        dependence = c("independent", "rank_correlation",
                                                       "synchronized"),
                                        spearman = NULL, k_threshold = 0.7,
                                        refit = c("moment_match_then_refit", "refit_flagged",
                                                  "reweight_only", "refit_all"),
                                        max_refits = NULL, one_year_sims = NULL) {
  column <- fit_column(triangle, column)
  process <- match.arg(process)
  dependence <- match.arg(dependence)
  refit <- match.arg(refit)
  s <- bayes_odp_run(intercept_sd, origin_sd, development_sd, chains, tune, draws, n_sims, seed,
                     target_accept, max_depth)
  ptr <- reserving_result(triangle@ptr$bayes_odp_one_year_segments(
    column, s$priors, process, s$run, single_number(k_threshold, "k_threshold"), refit,
    max_refits_arg(max_refits), optional_number(one_year_sims, "one_year_sims"),
    dependence, spearman_arg(spearman)))
  view <- bayes_one_year_fits(ptr = ptr)
  d <- view@diagnostics
  keys <- setdiff(names(d), c("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                              "warnings"))
  labels <- if (length(keys)) {
    paste0(do.call(paste, c(unname(as.list(d[, keys, drop = FALSE])), sep = " / ")), ": ")
  } else {
    rep("", nrow(d))
  }
  failed <- d$warnings != ""
  if (any(failed)) {
    warning("bayes_odp_one_year_segments: the MCMC diagnostics failed; check them before ",
            "relying on the fit: ", paste0(labels[failed], d$warnings[failed], collapse = "; "),
            call. = FALSE)
  }
  counts <- view@ptr$refit_counts()
  warn_refits("bayes_odp_one_year_segments", labels, counts$refits, counts$warned,
              counts$unrefitted)
  view
}

#' Meyers' CRC, CSR and CAY models
#'
#' Meyers' (2019, CAS Monograph 8) log-normal models of a cumulative
#' triangle `C` with premium `P`, for origins `w = 1..n` and ages
#' `d = 1..m`: `log C[w, d]` is normal with mean
#' `log P[w] + logelr + alpha[w] + beta[d] g[w]` (`alpha[1] = 0`,
#' `beta[m] = 0`) and sd `sigma[d]`, decreasing with age. `g[w]` is 1 for
#' the correlated chain ladder without its correlation between origins
#' (`"crc"`) and `(1 - gamma)^(w - 1)` for the changing settlement rate
#' (`"csr"`). The correlated accident year model (`"cay"`) keeps
#' `g[w] = 1` and adds `rho` times the previous origin's residual at the
#' same age, `log C[w - 1, d]` less its mean, to the mean of every origin
#' after the first, so neighbouring origins are correlated; Meyers fits it
#' to incurred data. The priors are those of Meyers' Stan code: `logelr`
#' normal with mean `logelr_mean` and sd `logelr_sd`, `alpha` and `beta`
#' normal around 0, `gamma` normal around 0 with sd `gamma_sd`,
#' `(1 - rho) / 2` beta with both shapes `rho_shape`, and each step of
#' `sigma[d]^2` uniform on `(1 - exp(-1e-5), 1)`.
#'
#' The ultimate is the value at the oldest age (no tail): each posterior
#' draw gives each open origin a log-normal ultimate; an origin observed at
#' the oldest age keeps its value; under `"cay"` the ultimates are drawn
#' origin by origin, each from the previous origin's residual at the oldest
#' age, observed for a closed origin and simulated otherwise.
#' The reserve is the ultimate less the latest value of the fitted column
#' (an outstanding reserve on paid data, IBNR on incurred data) and can be
#' negative. Every observed cell must be positive, and under `"cay"` every
#' observed cell after the first origin needs the previous origin's cell at
#' the same age. One `seed` replays a fit exactly, whatever the number of
#' threads: the chains and the simulations each take a seed derived from
#' it.
#'
#' Failed MCMC diagnostics (R-hat above 1.01, bulk or tail ESS below 100
#' per chain, any divergent transition) do not fail the fit: `meyers()`
#' raises one [warning()] listing them, and they stay in the fit's
#' `diagnostics`. With the defaults, all 120 fits of a seed sweep on
#' Meyers' group 353 data (paid and incurred, CRC and CSR, 30 seeds) passed
#' every threshold, and CAY on incurred passed at 199 of 200 seeds (one
#' divergent transition in 8,000 draws at the other).
#'
#' Properties of the fit: `model` (`"crc"`, `"csr"` or `"cay"`), `chain_ladder`
#' (the volume-weighted [chain_ladder_fit] the reserves are measured from),
#' `origins`, `development`, `premium` (each origin's), `ultimates` and
#' `reserves` ([predictive_distribution]s with dimension `origin`, one
#' component per origin, laid out as [odp_bootstrap()]'s reserves),
#' `diagnostics` (a list of `max_rhat`, `min_ess_bulk`, `min_ess_tail`,
#' `divergences` and `warnings`), `summary` (the posterior summary as
#' `bayes_glm_model`'s; also `summary(fit)`) and `draws` (a matrix of the
#' posterior draws of `logelr`, `alpha[2]`, ..., `beta[1]`, ..., `gamma`
#' (CSR only) or `rho` (CAY only), `sigma[1]`, ..., one row per draw, chain
#' by chain). [bayes_loo()] gives the PSIS-LOO of the observed cells with
#' Meyers' pointwise term, the normal density of `log C[w, d]` (under CAY
#' conditional on the previous origin's cell, as in Meyers' code), so
#' compare it only between CRC, CSR and CAY fits of the same column (Meyers
#' 2019, Tables 6.4, 7.3 and 8.3). `as.data.frame()`, [totals_frame()], [development_frame()] and
#' [segment()] work as for [bayes_odp()], with the `premium`, the `ulr`
#' (the chain ladder's ultimate over the premium), the `mean` and
#' `std_dev` of the posterior predictive reserve, the `ultimate_mean` and
#' `ultimate_std_dev` of the posterior predictive ultimate and `ulr_mean`,
#' the `ultimate_mean` over the premium.
#'
#' Errors: if a column is missing, the triangle has several segments or an
#' origin has a gap; if a premium is missing or not positive; if a prior
#' standard deviation or `rho_shape` is not positive and finite,
#' `logelr_mean` is not finite or a sampler setting is invalid; if an
#' observed cell is not positive; if there are no more observed cells than
#' parameters; or, under `"cay"`, if a cell lacks the previous origin's
#' cell at the same age.
#'
#' @param triangle A cumulative [triangle] with one segment, every origin
#'   observed from the first age up to its latest.
#' @param column Name of the column to fit: paid, or case incurred.
#' @param premium Name of the column with each origin's premium (its latest
#'   value, as [cape_cod()] reads exposure).
#' @param model `"crc"`, the correlated chain ladder without its
#'   correlation between origins, `"csr"`, the changing settlement rate
#'   model, or `"cay"`, the correlated accident year model.
#' @param logelr_mean,logelr_sd Mean and standard deviation of the normal
#'   prior on `logelr`, the log expected loss ratio (3.162 is Meyers'
#'   rounding of `sqrt(10)`).
#' @param origin_sd Standard deviation of the normal prior on each origin
#'   effect `alpha[w]`, `w >= 2`.
#' @param development_sd Standard deviation of the normal prior on each
#'   development effect `beta[d]`, `d < m`.
#' @param gamma_sd Standard deviation of the normal prior on `gamma`
#'   (`"csr"` only).
#' @param rho_shape Both shapes of the beta prior on `(1 - rho) / 2`
#'   (`"cay"` only); Meyers' 2 makes the prior density of `rho`
#'   proportional to `1 - rho^2`.
#' @param chains,tune,draws NUTS chains, warm-up draws per chain and kept
#'   draws per chain; with 1,000 kept draws the late `sigma[d]` sometimes
#'   miss the R-hat threshold.
#' @param n_sims Number of predictive simulations, independent of the number
#'   of posterior draws; positive.
#' @param seed Seed of the chains and of the simulations, a non-negative
#'   whole number.
#' @param target_accept Target mean acceptance rate of the step-size
#'   adaptation; at NUTS's usual 0.8 the paid fits of group 353 leave
#'   divergent transitions.
#' @param max_depth Largest NUTS tree depth.
#' @param cells Whether to keep each future cell's simulated incremental
#'   value in the fit's `cells`, as [bayes_odp()]'s: the models draw only
#'   each origin's ultimate, so a simulation's reserve is spread over the
#'   origin's future ages along the pattern of its posterior draw. The
#'   reserves are the same, bit for bit, with and without them, and it is
#'   an error when the triangle has no future cell.
#' @param cell_levels The percentile levels, each in `[0, 1]`, at which the
#'   fit keeps each projected cell summarised for [completed()], as in
#'   [bayes_odp()]; `c(0.05, 0.5, 0.95)` by default, none with
#'   `numeric(0)`.
#' @param ptr A `MeyersFit` pointer; used internally.
#' @returns A `meyers_fit` object.
#' @seealso [meyers_segments()] for several segments, [bayes_odp()], [cape_cod()],
#'   [bayes_loo()].
#' @export
#' @examples
#' long <- data.frame(year = rep(1988:1993, 6:1),
#'                    age = unlist(lapply(6:1, function(k) 12 * seq_len(k))),
#'                    paid = c(952, 1529, 2813, 3647, 3724, 3832, 849, 1564, 2202, 2432,
#'                             2468, 983, 2211, 2830, 3832, 1657, 2685, 3169, 932, 1940, 1162),
#'                    premium = rep(c(5812, 4908, 5454, 5165, 5214, 5230), 6:1))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' # Short chains may miss a diagnostic threshold.
#' fit <- suppressWarnings(meyers(tri, "paid", "premium", model = "csr", tune = 300,
#'                                draws = 300, n_sims = 2000, seed = 1))
#' head(fit@summary)
#' mean(fit@reserves)
#' quantile(fit@ultimates, 0.995)
meyers_fit <- S7::new_class(
  "meyers_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("MeyersFit"),
    model = S7::new_property(S7::class_character, getter = function(self) self@ptr$model()),
    chain_ladder = chain_ladder_fit,
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    premium = S7::new_property(S7::class_double, getter = function(self) self@ptr$premium()),
    ultimates = predictive_distribution,
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution,
    diagnostics = S7::new_property(S7::class_list, getter = function(self) {
      self@ptr$diagnostics()
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- self@ptr$parameter_names()
      matrix(self@ptr$draws(), ncol = length(nm), byrow = TRUE, dimnames = list(NULL, nm))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   ultimates = predictive_distribution(ptr = ptr$ultimates()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

# Meyers' model name in any case, as Python takes it (MeyersModel::from_name, #956).
meyers_model_arg <- function(model) {
  if (is.character(model) && length(model) == 1 && !is.na(model)) tolower(model) else model
}

#' @rdname meyers_fit
#' @export
meyers <- function(triangle, column, premium, model = c("crc", "csr", "cay"),
                   logelr_mean = -0.4, logelr_sd = 3.162, origin_sd = 3.162,
                   development_sd = 3.162, gamma_sd = 0.05, rho_shape = 2,
                   chains = 4, tune = 1000, draws = 2000, n_sims = 10000, seed = 0,
                   target_accept = 0.95, max_depth = 10, cells = FALSE,
                   cell_levels = c(0.05, 0.5, 0.95)) {
  check_triangle(triangle)
  for (arg in c("column", "premium")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  model <- match.arg(meyers_model_arg(model), c("crc", "csr", "cay"))
  k <- meyers_settings(logelr_mean, logelr_sd, origin_sd, development_sd, gamma_sd, rho_shape,
                      chains, tune, draws, target_accept, max_depth)
  ptr <- reserving_result(triangle@ptr$meyers(
    column, premium, model, k$logelr_mean, k$logelr_sd, k$origin_sd, k$development_sd,
    k$gamma_sd, k$rho_shape, k$chains, k$tune, k$draws, single_number(n_sims, "n_sims"),
    single_number(seed, "seed"), k$target_accept, k$max_depth, single_flag(cells, "cells"),
    cell_levels_arg(cell_levels)))
  fit <- meyers_fit(ptr = ptr)
  failed <- fit@diagnostics$warnings
  if (length(failed)) {
    warning("meyers: the MCMC diagnostics failed; check them before relying on the fit: ",
            paste(failed, collapse = "; "), call. = FALSE)
  }
  fit
}

#' Meyers' CRC, CSR and CAY models over segments
#'
#' [meyers()] fitted to every segment of a triangle column, each segment
#' with its own posterior (the same model and settings, sampled
#' independently) and its premium from its own `premium` column as
#' [meyers()] reads it, into joint posterior predictive distributions of
#' the ultimates and of the reserves laid out as [bayes_odp_segments()]'s,
#' the segments depending on each other as `dependence` says. Segment `k`
#' (in index order) takes seeds derived from `seed` and `k` for its chains
#' and its simulations, so independent segments share no random numbers,
#' and a segment's draws differ from [meyers()] of that segment alone.
#' Under `dependence = "rank_correlation"` each segment's ultimates move
#' with its reserves, simulation by simulation, so each row's ultimates
#' less its reserves stay the latest values. Failed MCMC diagnostics raise
#' one [warning()] listing every segment's messages, each prefixed with
#' its segment's label.
#'
#' Properties of the fit: `model`, `chain_ladder` (the volume-weighted
#' [chain_ladder_fit] of every segment), `origins`, `development`,
#' `premium` (each segment's origins in turn, in the order of `origins`),
#' `ultimates` and `reserves` ([predictive_distribution]s with the
#' triangle's keys and `origin` as dimensions, one component per segment
#' and origin, so `aggregate(fit@reserves, keep = "lob")` keeps the
#' dependence between segments) and `diagnostics` (a data.frame with one
#' row per segment: the key columns, `max_rhat`, `min_ess_bulk`,
#' `min_ess_tail`, `divergences` and `warnings`, the segment's messages
#' joined by `"; "`). `summary`, `draws` and [bayes_loo()] are those of
#' [meyers_fit] and need a single-segment fit: with several segments use
#' [segment()]. `as.data.frame()`, [totals_frame()] (with each segment's
#' total `premium` and the moments of its total ultimate),
#' [development_frame()] and [segment()] work as for [meyers()].
#'
#' Errors: as [meyers()] for any segment (the message names the segment);
#' `dependence = "synchronized"`, before any sampling, since a posterior
#' has no residuals to share; or a `spearman` matrix that does not fit the
#' segments.
#'
#' @inheritParams meyers_fit
#' @param triangle A cumulative [triangle] with any number of segments,
#'   every origin observed from the first age up to its latest.
#' @param dependence How the segments depend on each other:
#'   `"independent"`, each segment's own posterior and simulations; or
#'   `"rank_correlation"`, the segments' simulations reordered as whole rows
#'   (Iman-Conover on the segments' total reserves) to the Spearman matrix
#'   `spearman` and put in a random order, as [odp_bootstrap()]'s.
#'   `"synchronized"` is accepted as [odp_bootstrap()] takes it, and is an
#'   error here.
#' @param spearman With `dependence = "rank_correlation"` only: Spearman's
#'   rho between the segments' total reserves, as [odp_bootstrap()]'s.
#' @param ptr A `MeyersFits` pointer; used internally.
#' @returns A `meyers_fits` object.
#' @seealso [meyers()], [bayes_odp_segments()].
#' @export
#' @examples
#' paid <- c(952, 1529, 2813, 3647, 3724, 849, 1564, 2202, 2432, 983, 2211, 2830,
#'           1657, 2685, 932)
#' one <- data.frame(year = rep(1988:1992, 5:1),
#'                   age = unlist(lapply(5:1, function(k) 12 * seq_len(k))),
#'                   paid = paid,
#'                   premium = rep(c(5812, 4908, 5454, 5165, 5214), 5:1))
#' two <- one
#' two[c("paid", "premium")] <- 2 * two[c("paid", "premium")]
#' long <- rbind(cbind(lob = "auto", one), cbind(lob = "home", two))
#' tri <- triangle(long, "year", "age", c("paid", "premium"), keys = "lob")
#' # Short chains may miss a diagnostic threshold.
#' fits <- suppressWarnings(meyers_segments(tri, "paid", "premium", tune = 200, draws = 200,
#'                                          n_sims = 1000))
#' fits@reserves@keys
#' fits@diagnostics
#' segment(fits, lob = "home")@premium
meyers_fits <- S7::new_class(
  "meyers_fits",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("MeyersFits"),
    model = S7::new_property(S7::class_character, getter = function(self) self@ptr$model()),
    chain_ladder = chain_ladder_fit,
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    premium = S7::new_property(S7::class_double, getter = function(self) self@ptr$premium()),
    ultimates = predictive_distribution,
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution,
    diagnostics = S7::new_property(S7::class_data.frame, getter = function(self) {
      d <- self@ptr$diagnostics_table()
      out <- fit_table_frame(d$table)
      out$divergences <- as.integer(out$divergences)
      out$warnings <- d$warnings
      out
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- reserving_result(self@ptr$parameter_names(), call = NULL)
      matrix(reserving_result(self@ptr$draws(), call = NULL), ncol = length(nm), byrow = TRUE,
             dimnames = list(NULL, nm))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   ultimates = predictive_distribution(ptr = ptr$ultimates()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

#' @rdname meyers_fits
#' @export
meyers_segments <- function(triangle, column, premium, model = c("crc", "csr", "cay"),
                            logelr_mean = -0.4, logelr_sd = 3.162, origin_sd = 3.162,
                            development_sd = 3.162, gamma_sd = 0.05, rho_shape = 2,
                            chains = 4, tune = 1000, draws = 2000, n_sims = 10000, seed = 0,
                            target_accept = 0.95, max_depth = 10,
                            dependence = c("independent", "rank_correlation", "synchronized"),
                            spearman = NULL, cells = FALSE, cell_levels = c(0.05, 0.5, 0.95)) {
  check_triangle(triangle)
  for (arg in c("column", "premium")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  model <- match.arg(meyers_model_arg(model), c("crc", "csr", "cay"))
  dependence <- match.arg(dependence)
  ptr <- reserving_result(triangle@ptr$meyers_segments(
    column, premium, model, single_number(logelr_mean, "logelr_mean"),
    single_number(logelr_sd, "logelr_sd"), single_number(origin_sd, "origin_sd"),
    single_number(development_sd, "development_sd"), single_number(gamma_sd, "gamma_sd"),
    single_number(rho_shape, "rho_shape"), single_number(chains, "chains"),
    single_number(tune, "tune"), single_number(draws, "draws"),
    single_number(n_sims, "n_sims"), single_number(seed, "seed"),
    single_number(target_accept, "target_accept"), single_number(max_depth, "max_depth"),
    dependence, spearman_arg(spearman), single_flag(cells, "cells"),
    cell_levels_arg(cell_levels)))
  fit <- meyers_fits(ptr = ptr)
  d <- fit@diagnostics
  failed <- d$warnings != ""
  if (any(failed)) {
    keys <- setdiff(names(d), c("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                                "warnings"))
    label <- if (length(keys)) {
      paste0(do.call(paste, c(unname(as.list(d[failed, keys, drop = FALSE])), sep = " / ")), ": ")
    } else {
      ""
    }
    warning("meyers_segments: the MCMC diagnostics failed; check them before relying on ",
            "the fit: ", paste0(label, d$warnings[failed], collapse = "; "), call. = FALSE)
  }
  fit
}

#' One-year view of Meyers' CRC, CSR and CAY models
#'
#' The claims development result (CDR) over the coming year of [meyers()],
#' by Pareto smoothed importance sampling of the posterior (decision 19 of
#' `docs/design/reserving-bayes.md`). `meyers_one_year()` fits the
#' posterior and the lifetime ultimates and reserves as [meyers()] does
#' with the same settings. Each simulation picks a posterior draw, draws
#' the cumulative values of the year's cells from it (the cells valued in
#' the next twelve months, as in [odp_one_year()]), reweights every
#' posterior draw by the likelihood of those values, and smooths the
#' weights (one Pareto k per simulation). Origin `w`'s CDR is
#' `E[U[w] | D0] - E[U[w] | D0, C]`, with `U` the ultimate (the value at
#' the oldest age) and each expectation the (weighted) posterior mean of
#' the ultimate's expected value given a draw; an origin the year takes to
#' the oldest age has its value there instead of the second term. Its
#' mean is about zero. The draws are reweighted on the unconstrained scale
#' NUTS samples; the fit's posterior stays on the natural scale.
#'
#' A simulation whose Pareto k is above `k_threshold` is handled as
#' `refit` says: by default moment-matched, and refitted with NUTS only if
#' its k stays above the threshold. On Meyers' group 353 nearly every
#' simulation is flagged and matching rescues about nine in ten, so 10,000
#' simulations take 4 to 7 minutes on 16 threads, and `"refit_flagged"`
#' about 6.7 times as long. The view therefore runs at most 2,000
#' simulations by default (under a minute and a half there), whatever
#' `n_sims` (the lifetime reserves' count) is above that; `one_year_sims`
#' sets the count. Fewer simulations cost proportionally less.
#'
#' `meyers_one_year_segments()` does the same in every segment of the
#' triangle, each segment's posterior and simulations as in
#' [meyers_segments()] (segment `k`'s own seeds), into one joint CDR, the
#' segments depending on each other as `dependence` says: `"independent"`,
#' or `"rank_correlation"` by Iman-Conover on the segments' total CDR.
#'
#' Failed MCMC diagnostics of the fit raise one [warning()] listing them,
#' and refits that failed theirs raise another (each prefixed with its
#' segment's label over segments). The result is a [bayes_one_year_fit]
#' whose `fit` is the [meyers_fit] (its `as.data.frame()` adds each
#' origin's `premium` and `opening_ulr`, the opening ultimate over the
#' premium), or a [bayes_one_year_fits] with `premium`.
#'
#' Errors: as [meyers()] (or [meyers_segments()]); a `k_threshold` that is
#' `NaN`; a `one_year_sims` of 0.
#'
#' These are Python's `Meyers.one_year()` and `Meyers.one_year_segments()`.
#'
#' @inheritParams meyers_fit
#' @inheritParams meyers_fits
#' @inheritParams bayes_one_year_fit
#' @returns A `bayes_one_year_fit` or `bayes_one_year_fits` object.
#' @seealso [meyers()], [bayes_odp_one_year()], [odp_one_year()].
#' @export
#' @examples
#' long <- data.frame(
#'   year = rep(1988:1993, 6:1),
#'   age = 12 * sequence(6:1),
#'   paid = c(952, 1529, 2813, 3647, 3724, 3832, 849, 1564, 2202, 2432, 2468,
#'            983, 2211, 2830, 3832, 1657, 2685, 3169, 932, 1940, 1162),
#'   premium = rep(c(5812, 4908, 5454, 5165, 5214, 5230), 6:1))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' view <- suppressWarnings(meyers_one_year(tri, "paid", "premium", tune = 300, draws = 300,
#'                                          n_sims = 1000, seed = 1,
#'                                          refit = "reweight_only"))
#' view@fit@premium
#' c(one_year = sqrt(variance(view@cdr)), lifetime = sqrt(variance(view@fit@reserves)))
#' as.data.frame(view)
meyers_one_year <- function(triangle, column, premium, model = c("crc", "csr", "cay"),
                            logelr_mean = -0.4, logelr_sd = 3.162, origin_sd = 3.162,
                            development_sd = 3.162, gamma_sd = 0.05, rho_shape = 2,
                            chains = 4, tune = 1000, draws = 2000, n_sims = 10000, seed = 0,
                            target_accept = 0.95, max_depth = 10, k_threshold = 0.7,
                            refit = c("moment_match_then_refit", "refit_flagged",
                                      "reweight_only", "refit_all"),
                            max_refits = NULL, one_year_sims = NULL) {
  s <- meyers_args(triangle, column, premium, logelr_mean, logelr_sd, origin_sd,
                   development_sd, gamma_sd, rho_shape, chains, tune, draws, n_sims, seed,
                   target_accept, max_depth)
  model <- match.arg(meyers_model_arg(model), c("crc", "csr", "cay"))
  refit <- match.arg(refit)
  ptr <- reserving_result(triangle@ptr$meyers_one_year(
    column, premium, model, s$priors, s$run, single_number(k_threshold, "k_threshold"), refit,
    max_refits_arg(max_refits), optional_number(one_year_sims, "one_year_sims")))
  view <- bayes_one_year_fit(ptr = ptr)
  failed <- view@fit@diagnostics$warnings
  if (length(failed)) {
    warning("meyers_one_year: the MCMC diagnostics failed; check them before relying on the ",
            "fit: ", paste(failed, collapse = "; "), call. = FALSE)
  }
  warn_refits("meyers_one_year", "", length(view@refitted), view@refit_warnings,
              length(view@unrefitted))
  view
}

#' @rdname meyers_one_year
#' @export
meyers_one_year_segments <- function(triangle, column, premium, model = c("crc", "csr", "cay"),
                                     logelr_mean = -0.4, logelr_sd = 3.162, origin_sd = 3.162,
                                     development_sd = 3.162, gamma_sd = 0.05, rho_shape = 2,
                                     chains = 4, tune = 1000, draws = 2000, n_sims = 10000,
                                     seed = 0, target_accept = 0.95, max_depth = 10,
                                     dependence = c("independent", "rank_correlation",
                                                    "synchronized"),
                                     spearman = NULL, k_threshold = 0.7,
                                     refit = c("moment_match_then_refit", "refit_flagged",
                                               "reweight_only", "refit_all"),
                                     max_refits = NULL, one_year_sims = NULL) {
  s <- meyers_args(triangle, column, premium, logelr_mean, logelr_sd, origin_sd,
                   development_sd, gamma_sd, rho_shape, chains, tune, draws, n_sims, seed,
                   target_accept, max_depth)
  model <- match.arg(meyers_model_arg(model), c("crc", "csr", "cay"))
  dependence <- match.arg(dependence)
  refit <- match.arg(refit)
  ptr <- reserving_result(triangle@ptr$meyers_one_year_segments(
    column, premium, model, s$priors, s$run, single_number(k_threshold, "k_threshold"), refit,
    max_refits_arg(max_refits), optional_number(one_year_sims, "one_year_sims"),
    dependence, spearman_arg(spearman)))
  view <- bayes_one_year_fits(ptr = ptr)
  d <- view@diagnostics
  keys <- setdiff(names(d), c("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                              "warnings"))
  labels <- if (length(keys)) {
    paste0(do.call(paste, c(unname(as.list(d[, keys, drop = FALSE])), sep = " / ")), ": ")
  } else {
    rep("", nrow(d))
  }
  failed <- d$warnings != ""
  if (any(failed)) {
    warning("meyers_one_year_segments: the MCMC diagnostics failed; check them before ",
            "relying on the fit: ", paste0(labels[failed], d$warnings[failed], collapse = "; "),
            call. = FALSE)
  }
  counts <- view@ptr$refit_counts()
  warn_refits("meyers_one_year_segments", labels, counts$refits, counts$warned,
              counts$unrefitted)
  view
}

# The checked column names and the settings of meyers() as the one-year
# views pass them to Rust.
meyers_args <- function(triangle, column, premium, logelr_mean, logelr_sd, origin_sd,
                        development_sd, gamma_sd, rho_shape, chains, tune, draws, n_sims, seed,
                        target_accept, max_depth) {
  check_triangle(triangle)
  for (arg in c("column", "premium")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  list(
    priors = c(single_number(logelr_mean, "logelr_mean"), single_number(logelr_sd, "logelr_sd"),
               single_number(origin_sd, "origin_sd"),
               single_number(development_sd, "development_sd"),
               single_number(gamma_sd, "gamma_sd"), single_number(rho_shape, "rho_shape")),
    run = c(single_number(chains, "chains"), single_number(tune, "tune"),
            single_number(draws, "draws"), single_number(n_sims, "n_sims"),
            single_number(seed, "seed"), single_number(target_accept, "target_accept"),
            single_number(max_depth, "max_depth"))
  )
}

#' Bayesian Bornhuetter-Ferguson
#'
#' The Bayesian Bornhuetter-Ferguson of England, Verrall and Wuthrich (2012,
#' Model 3.1): the over-dispersed Poisson model of a cumulative triangle's
#' incremental values with mean `mu[w] * gamma[d]`, an informative gamma
#' prior on each origin's row parameter `mu[w]` with mean `apriori` times
#' the origin's exposure and coefficient of variation `cv`, a vague normal
#' prior on each `log gamma[d]` (the pattern is not normalised), and the
#' chain ladder's
#' Pearson scale `phi` (the `scale` of [odp_bootstrap()]) plugged in. The
#' posterior is sampled with NUTS, and each draw projects the future cells
#' up to the oldest observed age (no tail) with the process error of
#' `process`, as [bayes_odp()] does.
#'
#' The prior's strength moves the reserve between two limits. With
#' `cv = Inf` (a flat prior on `log mu[w]`) the model is the Bayesian chain
#' ladder, and the reserves agree with [bayes_odp()]'s within Monte Carlo
#' error. As `cv` falls to 0, `mu[w]` is fixed at the prior ultimate `m[w]`
#' and each origin's mean reserve tends to `m[w]` times the sum of the
#' future `S[d] / M[d]` (`S[d]` the observed increments of column `d`,
#' `M[d]` the prior ultimates of the origins observed there): EVW's
#' strong-prior limit, Mack's (2008) Bornhuetter-Ferguson with the raw
#' pattern. That equals the classical [bornhuetter_ferguson()] reserve
#' `(1 - 1 / cdf) * m[w]` only when the prior ultimates are the chain
#' ladder's.
#'
#' `mu[w]` is EVW's row parameter, not the origin's expected ultimate: that
#' is `mu[w]` times the sum of the `gamma[d]`, which under a tight prior is
#' `m[w]` times the sum of `S[d] / M[d]` over all columns. On EVW's
#' triangle that sum is 0.885, so the implied ultimate loss ratio is about
#' 11.5% below `apriori`.
#'
#' Every development column's observed increments must sum to more than
#' zero, and every origin's to more than `-phi / cv^2`; negative cells are
#' allowed. One `seed` replays a fit exactly, whatever the number of
#' threads. Failed MCMC diagnostics (R-hat above 1.01, bulk or tail ESS
#' below 100 per chain, any divergent transition) do not fail the fit:
#' `bayes_bf()` raises one [warning()] listing them, and they stay in the
#' fit's `diagnostics`.
#'
#' Properties of the fit: as [bayes_odp_fit]'s (`chain_ladder`, `origins`,
#' `development`, `scale`, `reserves`, `diagnostics`, `summary`, `draws`),
#' with `exposure` and `prior_ultimate` (`apriori * exposure`, the prior
#' mean of `mu[w]`, not of the expected ultimate) per origin;
#' the posterior draws are of `alpha[1]`, ..., `alpha[n]` (`log mu[w]`)
#' and `beta[1]`, ..., `beta[m]` (`log gamma[d]`). [bayes_loo()] gives the
#' PSIS-LOO of the observed increments, comparable with [bayes_odp()]'s on
#' the same column. `as.data.frame()`, [totals_frame()],
#' [development_frame()] and [segment()] work as for [bayes_odp()], with the
#' `exposure`, `prior_ultimate` and `ulr` (the chain ladder's ultimate over
#' the exposure, a loss ratio only when the exposure is premium), and after
#' the `mean` and `std_dev` the `ultimate_mean` (`latest` plus `mean`, the
#' posterior mean ultimate) and `ulr_mean` (`ultimate_mean` over the
#' exposure).
#'
#' Errors: as [bayes_odp()]; if an origin has no observed, finite, positive
#' exposure; if `apriori` is not positive and finite, `cv` is not positive
#' or `development_sd` is not positive and finite; if a development
#' column's increments do not sum to more than zero; or if an origin's sum
#' to `-phi / cv^2` or less.
#'
#' @param triangle A cumulative [triangle] with one segment, every origin
#'   observed from the first age up to its latest.
#' @param column Name of the loss column to fit.
#' @param exposure Name of the exposure column; each origin's latest
#'   observed value is its exposure, as for [bornhuetter_ferguson()].
#' @param apriori Prior mean of each origin's `mu[w]` per unit of
#'   exposure. It is the expected loss ratio only when the pattern `gamma`
#'   sums to 1 (Details).
#' @param cv Coefficient of variation of the gamma prior on each `mu[w]`
#'   (shape `1 / cv^2`, EVW's `a`); `Inf` for a flat prior.
#' @param development_sd Standard deviation of the normal prior on each
#'   `log gamma[d]`, centred on 0. With `cv = Inf`, a much vaguer prior
#'   (1,000, say) leaves divergent transitions.
#' @param process Process error on each simulated future increment:
#'   `"gamma"` (mean `mu`, variance `phi * mu`) or `"none"` for parameter
#'   error only.
#' @param chains,tune,draws NUTS chains, warm-up draws per chain and kept
#'   draws per chain.
#' @param n_sims Number of predictive simulations, independent of the number
#'   of posterior draws; positive.
#' @param seed Seed of the chains and of the simulations, a non-negative
#'   whole number.
#' @param target_accept Target mean acceptance rate of the step-size
#'   adaptation.
#' @param max_depth Largest NUTS tree depth.
#' @param cells Whether to keep each future cell's simulated incremental
#'   value in the fit's `cells`, as [bayes_odp()]'s; the reserves are the
#'   same, bit for bit, with and without them, and it is an error when the
#'   triangle has no future cell.
#' @param cell_levels The percentile levels, each in `[0, 1]`, at which the
#'   fit keeps each projected cell summarised for [completed()], as in
#'   [bayes_odp()]; `c(0.05, 0.5, 0.95)` by default, none with
#'   `numeric(0)`.
#' @param ptr A `BayesBfFit` pointer; used internally.
#' @returns A `bayes_bf_fit` object.
#' @seealso [bayes_odp()], [bornhuetter_ferguson()], [bayes_loo()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130),
#'                    premium = rep(c(200, 220, 240, 260), 4:1))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' fit <- bayes_bf(tri, "paid", "premium", apriori = 0.85, cv = 0.1, n_sims = 2000,
#'                 seed = 1)
#' fit@prior_ultimate
#' mean(fit@reserves)
#' quantile(fit@reserves, 0.995)
bayes_bf_fit <- S7::new_class(
  "bayes_bf_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("BayesBfFit"),
    chain_ladder = chain_ladder_fit,
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale()),
    exposure = S7::new_property(S7::class_double, getter = function(self) self@ptr$exposure()),
    prior_ultimate = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$prior_ultimate()
    }),
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution,
    diagnostics = S7::new_property(S7::class_list, getter = function(self) {
      self@ptr$diagnostics()
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- self@ptr$parameter_names()
      matrix(self@ptr$draws(), ncol = length(nm), byrow = TRUE, dimnames = list(NULL, nm))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

#' @rdname bayes_bf_fit
#' @export
bayes_bf <- function(triangle, column, exposure, apriori = 1, cv = 0.1, development_sd = 10,
                     process = c("gamma", "none"), chains = 4, tune = 1000, draws = 1000,
                     n_sims = 10000, seed = 0, target_accept = 0.95, max_depth = 10,
                     cells = FALSE, cell_levels = c(0.05, 0.5, 0.95)) {
  cols <- exposure_columns(triangle, column, exposure)
  process <- match.arg(process)
  ptr <- reserving_result(triangle@ptr$bayes_bf(
    cols[1], cols[2], single_number(apriori, "apriori"), single_number(cv, "cv"),
    single_number(development_sd, "development_sd"), process, single_number(chains, "chains"),
    single_number(tune, "tune"), single_number(draws, "draws"), single_number(n_sims, "n_sims"),
    single_number(seed, "seed"), single_number(target_accept, "target_accept"),
    single_number(max_depth, "max_depth"), single_flag(cells, "cells"),
    cell_levels_arg(cell_levels)))
  fit <- bayes_bf_fit(ptr = ptr)
  failed <- fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_bf: the MCMC diagnostics failed; check them before relying on the fit: ",
            paste(failed, collapse = "; "), call. = FALSE)
  }
  fit
}

#' One-year view of the Bayesian Bornhuetter-Ferguson
#'
#' The claims development result (CDR) over the coming year of
#' [bayes_bf()], by Pareto smoothed importance sampling of the posterior
#' (decisions 16 and 17 of `docs/design/reserving-bayes.md`), exactly as
#' [bayes_odp_one_year()] with this model's means `mu[w] * gamma[d]`.
#' `bayes_bf_one_year()` fits the posterior and the lifetime reserves as
#' [bayes_bf()] does with the same settings. Each simulation draws the
#' year's increments from a posterior draw with `process` error, reweights
#' every posterior draw by the year's quasi likelihood (the `scale`, the
#' priors and the prior ultimates unchanged), and takes each origin's CDR as
#' its posterior mean reserve at the opening less its payment in the year
#' and its weighted posterior mean reserve after it; a simulation whose
#' Pareto k is above `k_threshold` is moment-matched and, if that cannot
#' rescue it, refitted with NUTS, as `refit` says.
#'
#' The prior's strength moves the view between two limits. A flat prior
#' (`cv = Inf`) is the Bayesian chain ladder: on GenIns its CDR's
#' standard deviation agrees with [bayes_odp_one_year()]'s within Monte
#' Carlo error. A tight prior fixes each origin's level, so only the
#' development pattern learns from the year: on GenIns at `cv = 0.001`
#' without process error the CDR's standard deviation is the closed form of
#' England, Verrall and Wuthrich's strong-prior limit. In between it
#' narrows as the prior tightens (on GenIns with `apriori = 0.5`, the
#' total's standard deviation at `cv = 0.2` is about 70% of the flat
#' prior's, at `cv = 0.05` about 50%). There is no view over segments:
#' [bayes_bf()] fits one segment.
#'
#' Failed MCMC diagnostics of the fit raise one [warning()] listing them,
#' and refits that failed theirs raise another. The result is a
#' [bayes_one_year_fit] whose `fit` is the [bayes_bf_fit]; its
#' `as.data.frame()` adds each origin's `exposure`, `prior_ultimate` and
#' `opening_ulr` (the opening ultimate over the exposure).
#'
#' Errors: as [bayes_bf()]; a `k_threshold` that is `NaN`.
#'
#' This is Python's `BayesBf.one_year()`.
#'
#' @inheritParams bayes_bf_fit
#' @inheritParams bayes_one_year_fit
#' @returns A `bayes_one_year_fit` object.
#' @seealso [bayes_bf()], [bayes_odp_one_year()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130),
#'                    premium = rep(c(200, 220, 240, 260), 4:1))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' view <- bayes_bf_one_year(tri, "paid", "premium", apriori = 0.85, cv = 0.1,
#'                           n_sims = 1000, seed = 1, refit = "reweight_only")
#' view@fit@prior_ultimate
#' c(one_year = sqrt(variance(view@cdr)), lifetime = sqrt(variance(view@fit@reserves)))
#' as.data.frame(view)
bayes_bf_one_year <- function(triangle, column, exposure, apriori = 1, cv = 0.1,
                              development_sd = 10, process = c("gamma", "none"), chains = 4,
                              tune = 1000, draws = 1000, n_sims = 10000, seed = 0,
                              target_accept = 0.95, max_depth = 10, k_threshold = 0.7,
                              refit = c("moment_match_then_refit", "refit_flagged",
                                        "reweight_only", "refit_all"),
                              max_refits = NULL, one_year_sims = NULL) {
  cols <- exposure_columns(triangle, column, exposure)
  process <- match.arg(process)
  refit <- match.arg(refit)
  priors <- c(single_number(apriori, "apriori"), single_number(cv, "cv"),
              single_number(development_sd, "development_sd"))
  run <- c(single_number(chains, "chains"), single_number(tune, "tune"),
           single_number(draws, "draws"), single_number(n_sims, "n_sims"),
           single_number(seed, "seed"), single_number(target_accept, "target_accept"),
           single_number(max_depth, "max_depth"))
  ptr <- reserving_result(triangle@ptr$bayes_bf_one_year(
    cols[1], cols[2], priors, process, run, single_number(k_threshold, "k_threshold"), refit,
    max_refits_arg(max_refits), optional_number(one_year_sims, "one_year_sims")))
  view <- bayes_one_year_fit(ptr = ptr)
  failed <- view@fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_bf_one_year: the MCMC diagnostics failed; check them before relying on the ",
            "fit: ", paste(failed, collapse = "; "), call. = FALSE)
  }
  warn_refits("bayes_bf_one_year", "", length(view@refitted), view@refit_warnings,
              length(view@unrefitted))
  view
}

#' Bayesian Bornhuetter-Ferguson with a normalised pattern
#'
#' The Bayesian Bornhuetter-Ferguson whose prior sits on the ultimate: the
#' over-dispersed Poisson model of a cumulative triangle's incremental
#' values with mean `U[w] * p[d]`, the origin's expected ultimate `U[w]`
#' times the share `p[d]` of it that falls at age `d`, the shares summing
#' to 1 (`p[d] = exp(beta[d]) / sum(exp(beta))` with `beta[1] = 0`). The
#' informative gamma prior is on `U[w]` itself, with mean `apriori` times
#' the origin's exposure and coefficient of variation `cv`, so `apriori` is
#' the expected ultimate loss ratio and `cv` says how firmly it is held, as
#' in the classical [bornhuetter_ferguson()]. The shares have a vague normal
#' prior on their log ratios to the first age's, and the chain ladder's
#' Pearson scale `phi` (the `scale` of [odp_bootstrap()]) is plugged in. The
#' posterior is sampled with NUTS, and each draw projects the future cells
#' up to the oldest observed age (no tail) with the process error of
#' `process`, as [bayes_odp()] does.
#'
#' [bayes_bf()] (England, Verrall and Wuthrich's Model 3.1) instead leaves
#' the pattern unnormalised and puts its prior on `mu[w]`, which is not the
#' ultimate: there the level of `apriori` is cancelled by the pattern and
#' barely moves the reserve. Use this model when the a-priori loss ratio is
#' a judgment about the ultimate; use [bayes_bf()] to match England, Verrall
#' and Wuthrich's published results.
#'
#' The prior's strength moves the reserve between two limits. With
#' `cv = Inf` (a flat prior on `log U[w]`) the model is the Bayesian chain
#' ladder, and the reserves agree with [bayes_odp()]'s within Monte Carlo
#' error. As `cv` falls to 0, `U[w]` is fixed at the prior ultimate `m[w]`
#' and the shares are `S[d] / (M[d] + lambda)` (`S[d]` the observed
#' increments of column `d`, `M[d]` the prior ultimates of the origins
#' observed there, `lambda` such that they sum to 1). When the prior
#' ultimates are the chain ladder's, `lambda` is 0 and the reserve is
#' exactly the classical [bornhuetter_ferguson()] reserve
#' `(1 - 1 / cdf) * m[w]`; otherwise the shares move with the ultimates,
#' where the classical method keeps the chain ladder's pattern.
#'
#' Every development column's observed increments must sum to more than
#' zero, and every origin's to more than `-phi / cv^2`; negative cells are
#' allowed. The error names the age or origin, its number of observed
#' cells, their sum and the remedies. A column that sums to zero or less
#' has no log-linear mean, since every mean is an ultimate times a positive
#' share; [chain_ladder()] accepts the same triangle, and [bayes_odp()] and
#' [bayes_bf()] refuse it too. To drop a sparse last age, keep the ages
#' before it with [max_age()] (`max_age(tri, 108)` for a last age of 120
#' months) and carry the movement left out as a tail outside the model. A
#' falling first age is dropped by rebuilding the triangle without its
#' rows ([triangle()] on the rows of `as.data.frame(tri)` at the other
#' ages); a falling middle age has no remedy in this model. For an origin,
#' a finite `cv` below
#' the bound the error prints makes its posterior proper. One `seed`
#' replays a fit exactly, whatever the number of threads. Failed MCMC
#' diagnostics (R-hat above 1.01, bulk or tail ESS below 100 per chain, any
#' divergent transition) do not fail the fit: `bayes_bf_normalised()`
#' raises one [warning()] listing them, and they stay in the
#' fit's `diagnostics`.
#'
#' Properties of the fit: as [bayes_odp_fit]'s (`chain_ladder`, `origins`,
#' `development`, `scale`, `reserves`, `diagnostics`, `summary`, `draws`),
#' with `exposure` and `prior_ultimate` (`apriori * exposure`, the prior
#' mean of the expected ultimate) per origin, `pattern` (the posterior
#' mean of each age's share of the ultimate) and `expected_ultimate` (the
#' posterior mean of each origin's `U[w]`);
#' the posterior draws are of `alpha[1]`, ..., `alpha[n]` (`log U[w]`)
#' and `beta[2]`, ..., `beta[m]` (the log ratios of the shares to the first
#' age's). [bayes_loo()] gives the
#' PSIS-LOO of the observed increments, comparable with [bayes_odp()]'s on
#' the same column. `as.data.frame()`, [totals_frame()],
#' [development_frame()] and [segment()] work as for [bayes_odp()], with the
#' `exposure`, `prior_ultimate` and `ulr` (the chain ladder's ultimate over
#' the exposure, a loss ratio only when the exposure is premium), and after
#' the `mean` and `std_dev` the `ultimate_mean` (`latest` plus `mean`, the
#' posterior mean ultimate) and `ulr_mean` (`ultimate_mean` over the
#' exposure).
#'
#' Errors: as [bayes_odp()]; if an origin has no observed, finite, positive
#' exposure; if `apriori` is not positive and finite, `cv` is not positive
#' or `development_sd` is not positive and finite; if a development
#' column's increments do not sum to more than zero; or if an origin's sum
#' to `-phi / cv^2` or less.
#'
#' @param triangle A cumulative [triangle] with one segment, every origin
#'   observed from the first age up to its latest.
#' @param column Name of the loss column to fit.
#' @param exposure Name of the exposure column; each origin's latest
#'   observed value is its exposure, as for [bornhuetter_ferguson()].
#' @param apriori Prior mean of each origin's expected ultimate `U[w]` per
#'   unit of exposure: the expected ultimate loss ratio.
#' @param cv Coefficient of variation of the gamma prior on each `U[w]`
#'   (shape `1 / cv^2`); `Inf` for a flat prior.
#' @param development_sd Standard deviation of the normal prior on each
#'   `beta[d]` (the log ratio of the share at age `d` to the first age's),
#'   centred on 0; ignored with a `pattern_prior`.
#' @param pattern_prior A [pattern_prior()] on the triangle's ages, a normal
#'   prior on each `beta[d]` with its own mean and standard deviation in
#'   place of `development_sd` (decision 29; [industry_prior()] estimates
#'   one), or `NULL`.
#' @param process Process error on each simulated future increment:
#'   `"gamma"` (mean `mu`, variance `phi * mu`) or `"none"` for parameter
#'   error only.
#' @param chains,tune,draws NUTS chains, warm-up draws per chain and kept
#'   draws per chain.
#' @param n_sims Number of predictive simulations, independent of the number
#'   of posterior draws; positive.
#' @param seed Seed of the chains and of the simulations, a non-negative
#'   whole number.
#' @param target_accept Target mean acceptance rate of the step-size
#'   adaptation.
#' @param max_depth Largest NUTS tree depth.
#' @param cells Whether to keep each future cell's simulated incremental
#'   value in the fit's `cells`, as [bayes_odp()]'s; the reserves are the
#'   same, bit for bit, with and without them, and it is an error when the
#'   triangle has no future cell.
#' @param cell_levels The percentile levels, each in `[0, 1]`, at which the
#'   fit keeps each projected cell summarised for [completed()], as in
#'   [bayes_odp()]; `c(0.05, 0.5, 0.95)` by default, none with
#'   `numeric(0)`.
#' @param ptr A `BayesBfNormalisedFit` pointer; used internally.
#' @returns A `bayes_bf_normalised_fit` object.
#' @seealso [bayes_bf()], [bayes_odp()], [bornhuetter_ferguson()], [bayes_loo()].
#' @param common_cv The coefficient of variation of one multiplier `s`,
#'   `Gamma(1 / common_cv^2, mean 1)`, common to every origin's prior
#'   ultimate and sampled with the other parameters, so the data update it
#'   for all origins at once (`reserving-bayes.md`, decision 25). 0, the
#'   default, has no such multiplier and leaves the origins' priors
#'   independent; it needs a finite `cv`.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130),
#'                    premium = rep(c(200, 220, 240, 260), 4:1))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' fit <- bayes_bf_normalised(tri, "paid", "premium", apriori = 0.85, cv = 0.1, n_sims = 2000,
#'                 seed = 1)
#' fit@prior_ultimate
#' fit@pattern
#' mean(fit@reserves)
#' quantile(fit@reserves, 0.995)
bayes_bf_normalised_fit <- S7::new_class(
  "bayes_bf_normalised_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("BayesBfNormalisedFit"),
    chain_ladder = chain_ladder_fit,
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    scale = S7::new_property(S7::class_double, getter = function(self) self@ptr$scale()),
    exposure = S7::new_property(S7::class_double, getter = function(self) self@ptr$exposure()),
    prior_ultimate = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$prior_ultimate()
    }),
    pattern = S7::new_property(S7::class_double, getter = function(self) self@ptr$pattern()),
    expected_ultimate = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$expected_ultimate()
    }),
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution,
    diagnostics = S7::new_property(S7::class_list, getter = function(self) {
      self@ptr$diagnostics()
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- self@ptr$parameter_names()
      matrix(self@ptr$draws(), ncol = length(nm), byrow = TRUE, dimnames = list(NULL, nm))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

#' @rdname bayes_bf_normalised_fit
#' @export
bayes_bf_normalised <- function(triangle, column, exposure, apriori = 1, cv = 0.1, development_sd = 10,
                     process = c("gamma", "none"), chains = 4, tune = 1000, draws = 1000,
                     n_sims = 10000, seed = 0, target_accept = 0.95, max_depth = 10,
                     common_cv = 0, pattern_prior = NULL, cells = FALSE,
                     cell_levels = c(0.05, 0.5, 0.95)) {
  cols <- exposure_columns(triangle, column, exposure)
  process <- match.arg(process)
  pattern <- pattern_prior_args(pattern_prior)
  ptr <- reserving_result(triangle@ptr$bayes_bf_normalised(
    cols[1], cols[2], single_number(apriori, "apriori"), single_number(cv, "cv"),
    single_number(development_sd, "development_sd"), process, single_number(chains, "chains"),
    single_number(tune, "tune"), single_number(draws, "draws"), single_number(n_sims, "n_sims"),
    single_number(seed, "seed"), single_number(target_accept, "target_accept"),
    single_number(max_depth, "max_depth"), single_number(common_cv, "common_cv"),
    pattern[[1]], pattern[[2]], pattern[[3]], single_flag(cells, "cells"),
    cell_levels_arg(cell_levels)))
  fit <- bayes_bf_normalised_fit(ptr = ptr)
  failed <- fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_bf_normalised: the MCMC diagnostics failed; check them before relying on the fit: ",
            paste(failed, collapse = "; "), call. = FALSE)
  }
  fit
}

# A named list of one-segment triangles as one triangle with a segment per
# program, under the key `program`, through each one's long table.
stack_programs <- function(programs, columns) {
  if (!length(programs)) stop("no programs: the list is empty", call. = FALSE)
  nm <- names(programs)
  if (is.null(nm) || anyNA(nm) || !all(nzchar(nm))) {
    stop("every program needs a name: triangles must be a named list", call. = FALSE)
  }
  for (i in seq_along(programs)) {
    if (!S7::S7_inherits(programs[[i]], triangle)) {
      stop(sprintf("program %s is not a triangle", nm[i]), call. = FALSE)
    }
  }
  # The core's rules (#838), the same in Python: a name used twice, several
  # segments, a missing column, other grains and a column named program
  # are errors.
  triangle(ptr = reserving_result(Triangle$stack(nm, lapply(programs, function(t) t@ptr), "program",
                                                 as.character(columns))))
}

#' Hierarchical Bayesian Bornhuetter-Ferguson over programs
#'
#' `bayes_hierarchical_bf()` fits several programs, one segment of a
#' [triangle] each, pooled under an industry hyperprior on the loss ratio,
#' with the development pattern partially pooled (decision 30 of
#' `docs/design/reserving-bayes.md`). Each origin's cumulative-value
#' increments are the over-dispersed Poisson of [bayes_bf_normalised()] with
#' mean `U[c, w] * p[c, d]`, the origin's expected ultimate times the share
#' of it that falls at age `d`. The industry loss ratio `L` has a lognormal
#' prior with mean `apriori` and coefficient of variation `level_cv` (flat
#' on `log L` when `level_cv` is `NULL`, so the programs alone set the
#' level). Program `c` has loss ratio `L * s[c]` with `log s[c]` normal with
#' sd `tau` and `E[s[c]] = 1`, `tau` half-normal with scale `tau_scale`; its
#' origins' expected ultimates are gamma with mean `L * s[c] * exposure` and
#' coefficient of variation `cv`. The shared log pattern `beta[d]` is
#' normal with sd `development_sd` (or the `pattern_prior`), and each
#' program's own pattern departs from it by `omega` times a standard normal
#' per age, `omega` half-normal with scale `omega_scale`. A thin program's
#' young ages therefore move with its own data, its later ages follow the
#' shared pattern, and its loss ratio is shrunk towards `L` by as much as
#' the spread between the programs supports.
#'
#' The scale is plugged in per unit of premium, pooled over the programs
#' (`scale_per_premium`), so a program of two origins, which has no degree
#' of freedom of its own, still has a scale; the panel together must have a
#' degree of freedom. Failed MCMC diagnostics (R-hat above 1.01, bulk or
#' tail ESS below 100 per chain, any divergent transition) do not fail the
#' fit: `bayes_hierarchical_bf()` raises one [warning()] listing them, and
#' they stay in the fit's `diagnostics`. One `seed` replays a fit exactly.
#' The one-year view is [bayes_hierarchical_bf_one_year()].
#'
#' Properties of the fit: `programs` (a named list of
#' [hierarchical_bf_program], in the triangle's segment order), `ages`,
#' `scale_per_premium`, `reserves` (the joint [predictive_distribution] by
#' program and origin, paired by posterior draw), `diagnostics`, `summary`
#' (every sampled parameter), `hyperparameters` (the posterior of `level`,
#' the industry loss ratio, `tau`, the spread of the programs' loss ratios,
#' and `omega`, the spread of their patterns) and `draws`.
#' `as.data.frame()` gives one row per program: `program`, `origins`,
#' `exposure`, `latest`, `prior_ultimate` and `expected_ultimate` (summed
#' over the origins), `scale`, `loss_ratio`, `own_loss_ratio`, `shrinkage`
#' and the `mean` and `std_dev` of the program's reserve.
#'
#' Errors: as [bayes_bf_normalised()]; if the programs together have no
#' degree of freedom; if falling columns reach `1 / omega_scale` in the
#' programs' scales, jointly over the programs, or a program's falling columns
#' exceed its first age, since such a panel has no posterior. For a list of
#' triangles: an empty list, an unnamed or duplicated name, an entry that is
#' not a triangle or has several segments or lacks a column, triangles of
#' different grains or cumulative state, or a column named `program`, which
#' is the key of the stacked triangle.
#'
#' @param triangle A cumulative [triangle] with a segment per program, all
#'   on the same ages, every origin observed from the first age up to its
#'   latest. A triangle with one segment is one program. Or a named list of
#'   triangles, one program each: every one a triangle with one segment, with
#'   the `column` and the `exposure` and the same grains and cumulative
#'   state. They are stacked into a triangle with a segment per program under
#'   the key `program` (any keys they carry are dropped), and the fit equals,
#'   draw for draw, the fit of the same panel given as one triangle with that
#'   key. The names label the programs, which run in the sorted order of
#'   their names, as the segments of a triangle do, not in the list's order.
#' @param column Name of the loss column to fit.
#' @param exposure Name of the exposure column; each origin's latest
#'   observed value is its exposure.
#' @param apriori Prior mean of the industry loss ratio `L`.
#' @param level_cv Coefficient of variation of the lognormal prior on `L`,
#'   or `NULL` for a prior flat on `log L`.
#' @param cv Coefficient of variation of each origin's expected ultimate
#'   about its program's level; fixed, finite and positive.
#' @param development_sd Standard deviation of the normal prior on each
#'   shared `beta[d]`, centred on 0; ignored with a `pattern_prior`.
#' @param tau_scale Scale of the half-normal prior on `tau`, the spread of
#'   the programs' log loss ratios.
#' @param omega_scale Scale of the half-normal prior on `omega`, the spread
#'   of the programs' log share ratios.
#' @param pattern_prior A [pattern_prior()] on the triangle's ages for the
#'   shared pattern, or `NULL`.
#' @param process Process error on each simulated future increment:
#'   `"gamma"` or `"none"` for parameter error only.
#' @param chains,tune,draws NUTS chains, warm-up draws per chain and kept
#'   draws per chain.
#' @param n_sims Number of predictive simulations; positive.
#' @param seed Seed of the chains and of the simulations, a non-negative
#'   whole number.
#' @param target_accept Target mean acceptance rate of the step-size
#'   adaptation (default 0.99).
#' @param max_depth Largest NUTS tree depth.
#' @param cells Whether to keep every program's future cells' simulated
#'   incremental values in the fit's `cells` (dimensions the triangle's
#'   keys, `origin` and `development`), as [bayes_odp()]'s; the reserves are
#'   the same, bit for bit, with and without them, and it is an error when
#'   no program has a future cell.
#' @param cell_levels The percentile levels, each in `[0, 1]`, at which the
#'   fit keeps each program's projected cells summarised for [completed()],
#'   as in [bayes_odp()]; `c(0.05, 0.5, 0.95)` by default, none with
#'   `numeric(0)`.
#' @param ptr A `HierarchicalBfFit` pointer; used internally.
#' @returns A `hierarchical_bf_fit` object.
#' @seealso [bayes_bf_normalised()], [industry_prior()].
#' @export
#' @examples
#' long <- data.frame(
#'   program = c(rep("a", 6), rep("b", 3)),
#'   year = c(2021, 2021, 2021, 2022, 2022, 2023, 2022, 2022, 2023),
#'   age = c(12, 24, 36, 12, 24, 12, 12, 24, 12),
#'   paid = c(100, 150, 170, 110, 172, 130, 55, 80, 60),
#'   premium = c(250, 250, 250, 270, 270, 290, 120, 120, 130))
#' tri <- triangle(long, "year", "age", c("paid", "premium"), keys = "program")
#' fit <- bayes_hierarchical_bf(tri, "paid", "premium", apriori = 0.7, level_cv = 0.2,
#'                              chains = 2, tune = 200, draws = 200, n_sims = 500, seed = 1)
#' names(fit@programs)
#' fit@hyperparameters
#' mean(fit@reserves)
hierarchical_bf_fit <- S7::new_class(
  "hierarchical_bf_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("HierarchicalBfFit"),
    programs = S7::class_list,
    ages = S7::new_property(S7::class_integer, getter = function(self) {
      as.integer(self@ptr$ages())
    }),
    scale_per_premium = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$scale_per_premium()
    }),
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution,
    diagnostics = S7::new_property(S7::class_list, getter = function(self) {
      self@ptr$diagnostics()
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    hyperparameters = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$hyperparameters(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- self@ptr$parameter_names()
      matrix(self@ptr$draws(), ncol = length(nm), byrow = TRUE, dimnames = list(NULL, nm))
    })
  ),
  constructor = function(ptr) {
    labels <- ptr$program_labels()
    programs <- lapply(seq_along(labels), function(i) hierarchical_bf_program(ptr, i))
    names(programs) <- labels
    S7::new_object(S7::S7_object(), ptr = ptr, programs = programs,
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

#' One program of a hierarchical Bayesian Bornhuetter-Ferguson fit
#'
#' What a [hierarchical_bf_fit] says about one program, from its `programs`.
#' Per-origin properties run over the program's origins in order.
#'
#' Properties: `label` (the segment label, key values joined by " / "),
#' `key` (the key values), `origins`, `exposure`, `latest` (the latest
#' observed cumulative value), `prior_ultimate` (`apriori * exposure`),
#' `scale` (the pooled scale per premium times the program's mean premium
#' per origin), `expected_ultimate` (the posterior mean of each origin's
#' expected ultimate), `pattern` (the posterior mean share at each of the
#' fit's `ages`, summing to 1), `loss_ratio` (the posterior mean of `L *
#' s`), `own_loss_ratio` (the loss ratio of the program's own chain ladder,
#' with the factors pooled over every program past the ages it observes),
#' `shrinkage` (how far the program stays from the collective on the log
#' scale: 1 keeps its own level and 0 takes the collective's; `NaN` when its
#' own loss ratio is not positive) and `reserves` (the program's part of the
#' fit's reserves, by origin, paired with it simulation by simulation).
#'
#' @param ptr A `HierarchicalBfFit` pointer; used internally.
#' @param index The program's position, from 1; used internally.
#' @returns A `hierarchical_bf_program` object.
#' @seealso [bayes_hierarchical_bf()].
#' @export
hierarchical_bf_program <- S7::new_class(
  "hierarchical_bf_program",
  package = "prospicio",
  properties = list(
    label = S7::class_character,
    key = S7::class_character,
    origins = S7::class_character,
    exposure = S7::class_double,
    latest = S7::class_double,
    prior_ultimate = S7::class_double,
    scale = S7::class_double,
    expected_ultimate = S7::class_double,
    pattern = S7::class_double,
    loss_ratio = S7::class_double,
    own_loss_ratio = S7::class_double,
    shrinkage = S7::class_double,
    reserves = predictive_distribution
  ),
  constructor = function(ptr, index) {
    p <- reserving_result(ptr$program(as.double(index)), call = NULL)
    S7::new_object(S7::S7_object(), label = p$label, key = p$key, origins = p$origins,
                   exposure = p$exposure, latest = p$latest, prior_ultimate = p$prior_ultimate,
                   scale = p$scale, expected_ultimate = p$expected_ultimate,
                   pattern = p$pattern, loss_ratio = p$loss_ratio,
                   own_loss_ratio = p$own_loss_ratio, shrinkage = p$shrinkage,
                   reserves = predictive_distribution(
                     ptr = reserving_result(ptr$program_reserves(as.double(index)), call = NULL)))
  }
)

#' @rdname hierarchical_bf_fit
#' @export
bayes_hierarchical_bf <- function(triangle, column, exposure, apriori = 1, level_cv = NULL,
                                  cv = 0.1, development_sd = 10, tau_scale = 0.3,
                                  omega_scale = 0.5, process = c("gamma", "none"), chains = 4,
                                  tune = 1000, draws = 1000, n_sims = 10000, seed = 0,
                                  target_accept = 0.99, max_depth = 10, pattern_prior = NULL,
                                  cells = FALSE, cell_levels = c(0.05, 0.5, 0.95)) {
  if (is.list(triangle) && !S7::S7_inherits(triangle)) {
    triangle <- stack_programs(triangle, c(column, exposure))
  }
  cols <- exposure_columns(triangle, column, exposure)
  process <- match.arg(process)
  pattern <- pattern_prior_args(pattern_prior)
  priors <- c(single_number(apriori, "apriori"), single_number(cv, "cv"),
              single_number(development_sd, "development_sd"),
              single_number(tau_scale, "tau_scale"), single_number(omega_scale, "omega_scale"))
  run <- c(single_number(chains, "chains"), single_number(tune, "tune"),
           single_number(draws, "draws"), single_number(n_sims, "n_sims"),
           single_number(seed, "seed"), single_number(target_accept, "target_accept"),
           single_number(max_depth, "max_depth"))
  ptr <- reserving_result(triangle@ptr$hierarchical_bf(
    cols[1], cols[2], priors, optional_number(level_cv, "level_cv"), process, run,
    pattern[[1]], pattern[[2]], pattern[[3]], single_flag(cells, "cells"),
    cell_levels_arg(cell_levels)))
  fit <- hierarchical_bf_fit(ptr = ptr)
  failed <- fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_hierarchical_bf: the MCMC diagnostics failed; check them before relying on ",
            "the fit: ", paste(failed, collapse = "; "), call. = FALSE)
  }
  fit
}

S7::method(as.data.frame, hierarchical_bf_fit) <- function(x, ...) {
  # The core's table (#838), the same in Python; origins is a count.
  f <- fit_table_frame(x@ptr$totals_table())
  f$origins <- as.integer(f$origins)
  f
}
S7::method(summary, hierarchical_bf_fit) <- function(object, ...) object@summary
S7::method(print, hierarchical_bf_fit) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  cat(sprintf("<hierarchical_bf_fit> %d programs, %d draws in %d chains, %d simulations\n",
              length(x@programs), nrow(x@draws), as.integer(x@ptr$chains()), as.integer(r@n_sims)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s\n",
              format(d$max_rhat, digits = 4), format(d$min_ess_bulk, digits = 4),
              format(d$min_ess_tail, digits = 4), as.integer(d$divergences),
              if (length(d$warnings)) sprintf(", %d warnings", length(d$warnings)) else ""))
  h <- x@hyperparameters
  cat(sprintf("posterior mean: level %s, tau %s, omega %s\n",
              format(h$mean[1], digits = 4), format(h$mean[2], digits = 4),
              format(h$mean[3], digits = 4)))
  cat(sprintf("total reserve: posterior mean %s, sd %s\n",
              format(mean(r), digits = 10), format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, hierarchical_bf_program) <- function(x, ...) {
  cat(sprintf("<hierarchical_bf_program> %s: %d origins, loss ratio %s (own %s), shrinkage %s\n",
              x@label, length(x@origins), format(x@loss_ratio, digits = 4),
              format(x@own_loss_ratio, digits = 4), format(x@shrinkage, digits = 4)))
  invisible(x)
}

#' One-year view of the hierarchical Bayesian Bornhuetter-Ferguson
#'
#' The claims development result (CDR) over the coming year of
#' [bayes_hierarchical_bf()] for every program at once, by Pareto smoothed
#' importance sampling of the posterior (decisions 17 and 30 of
#' `docs/design/reserving-bayes.md`), as [bayes_bf_normalised_one_year()]
#' does for one triangle. `bayes_hierarchical_bf_one_year()` fits the
#' posterior and the lifetime reserves as [bayes_hierarchical_bf()] does with
#' the same settings. Each simulation draws the year's increments of every
#' program from a posterior draw with `process` error, reweights every
#' posterior draw by the year's quasi likelihood (the scales, the priors and
#' the prior ultimates unchanged), and takes each origin's CDR as its
#' posterior mean reserve at the opening less its payment in the year and its
#' weighted posterior mean reserve after it; a simulation whose Pareto k is
#' above `k_threshold` is moment-matched and, if that cannot rescue it,
#' refitted with NUTS, as `refit` says. A refit samples the whole panel.
#'
#' It is one view over the stacked programs and not one per program, because
#' a program's next diagonal moves the industry level `L`, the spreads `tau`
#' and `omega` and the shared pattern, and through them the other programs'
#' closing reserves. The CDR is one joint [predictive_distribution] with
#' dimensions `program` and `origin`, so a program's CDR is
#' `aggregate(view@cdr, "program")` and the dependence between programs is
#' kept.
#'
#' Failed MCMC diagnostics of the fit raise one [warning()] listing them, and
#' refits that failed theirs raise another. A panel whose programs stop at
#' different ages raises one more, naming the programs whose next diagonal
#' falls at development ages they have never observed: only the prior speaks
#' there, so nearly every simulation is flagged and refitted and the view is
#' expensive (or, with `refit = "reweight_only"`, approximate; `warnings`).
#'
#' Properties: `fit` (the [hierarchical_bf_fit]), per origin, program by
#' program, `program`, `origins`, `latest`, `opening_ultimate` and
#' `opening_reserve` (the posterior mean reserve on the observed triangle),
#' `cdr` (a negative value is an adverse development, and
#' `-quantile(view@cdr, 0.005)` is the one-year loss at 99.5%), `pareto_k`
#' (one per simulation, `Inf` when too few weights differ to fit the tail),
#' `refitted` (the simulations refitted with NUTS, 1-based),
#' `moment_matched` (the simulations moment matching rescued, 1-based),
#' `unrefitted` (the simulations due for a refit beyond `max_refits`,
#' reweighted instead, 1-based), `refit_warnings`, `k_threshold`,
#' `flagged_share` and `warnings` (what else the view warns of, one string
#' each, empty when the programs share their ages). `as.data.frame()` has one
#' row per program and origin:
#' `program`, `origin`, `latest`, `opening_ultimate`, `opening_reserve`, and
#' the `cdr_mean` and `cdr_std_dev` of the CDR.
#'
#' Errors: as [bayes_hierarchical_bf()]; a `k_threshold` that is `NaN`.
#'
#' This is Python's `HierarchicalBf.one_year()`.
#'
#' @inheritParams hierarchical_bf_fit
#' @inheritParams bayes_one_year_fit
#' @param one_year_sims The number of one-year simulations, or `NULL` (the
#'   default) for the model's `n_sims`, at most 2,000. The lifetime reserves
#'   keep `n_sims`. A smaller count gives the first simulations of a larger
#'   one.
#' @param light_refit The sampler of the refits: a shorter, warm-started
#'   NUTS run instead of the fit's own. `NULL` (the default) is the model's
#'   own when `refit` is left at its default, the light refit of `TRUE`
#'   below, and the fit's sampler, with its pilot run, when `refit` is given.
#'   `TRUE` takes 4 chains of 150 warm-up and 250 kept draws,
#'   `c(chains, tune, draws)` its own, and `FALSE` turns a default light
#'   refit off. Each refit scales its sampler by the opening posterior and
#'   starts at its mean, with no pilot run, and warns when its closing
#'   reserve has R-hat above 1.05, fewer than 100 effective draws or a
#'   divergence.
#' @param ptr A `HierarchicalBfOneYearFit` pointer; used internally.
#' @returns A `hierarchical_bf_one_year_fit` object.
#' @seealso [bayes_hierarchical_bf()], [bayes_bf_normalised_one_year()].
#' @export
#' @examples
#' long <- data.frame(
#'   program = c(rep("a", 6), rep("b", 3)),
#'   year = c(2021, 2021, 2021, 2022, 2022, 2023, 2022, 2022, 2023),
#'   age = c(12, 24, 36, 12, 24, 12, 12, 24, 12),
#'   paid = c(100, 150, 170, 110, 172, 130, 55, 80, 60),
#'   premium = c(250, 250, 250, 270, 270, 290, 120, 120, 130))
#' tri <- triangle(long, "year", "age", c("paid", "premium"), keys = "program")
#' view <- bayes_hierarchical_bf_one_year(tri, "paid", "premium", apriori = 0.7,
#'                                        level_cv = 0.2, chains = 2, tune = 200, draws = 200,
#'                                        n_sims = 500, seed = 1, refit = "reweight_only")
#' view@flagged_share
#' sqrt(variance(aggregate(view@cdr, "program")))
#' as.data.frame(view)
hierarchical_bf_one_year_fit <- S7::new_class(
  "hierarchical_bf_one_year_fit",
  package = "prospicio",
  properties = local({
    ints <- function(f) {
      S7::new_property(S7::class_integer, getter = function(self) as.integer(f(self)))
    }
    list(
      ptr = S7::new_S3_class("HierarchicalBfOneYearFit"),
      fit = hierarchical_bf_fit,
      program = S7::new_property(S7::class_character, getter = function(self) {
        rep(names(self@fit@programs), vapply(self@fit@programs, function(p) length(p@origins), 0L))
      }),
      origins = S7::new_property(S7::class_character, getter = function(self) {
        unlist(lapply(self@fit@programs, function(p) p@origins), use.names = FALSE)
      }),
      latest = S7::new_property(S7::class_double, getter = function(self) {
        unlist(lapply(self@fit@programs, function(p) p@latest), use.names = FALSE)
      }),
      opening_ultimate = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$opening_ultimate()
      }),
      opening_reserve = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$opening_reserve()
      }),
      cdr = predictive_distribution,
      pareto_k = S7::new_property(S7::class_double, getter = function(self) self@ptr$pareto_k()),
      refitted = ints(function(self) self@ptr$refitted()),
      moment_matched = ints(function(self) self@ptr$moment_matched()),
      unrefitted = ints(function(self) self@ptr$unrefitted()),
      refit_warnings = ints(function(self) self@ptr$refit_warnings()),
      k_threshold = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$k_threshold()
      }),
      flagged_share = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$flagged_share()
      }),
      warnings = S7::new_property(S7::class_character, getter = function(self) {
        self@ptr$warnings()
      })
    )
  }),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr, fit = hierarchical_bf_fit(ptr = ptr$fit()),
                   cdr = predictive_distribution(ptr = ptr$cdr()))
  }
)

#' @rdname hierarchical_bf_one_year_fit
#' @export
bayes_hierarchical_bf_one_year <- function(triangle, column, exposure, apriori = 1,
                                           level_cv = NULL, cv = 0.1, development_sd = 10,
                                           tau_scale = 0.3, omega_scale = 0.5,
                                           process = c("gamma", "none"), chains = 4,
                                           tune = 1000, draws = 1000, n_sims = 10000, seed = 0,
                                           target_accept = 0.99, max_depth = 10,
                                           pattern_prior = NULL, k_threshold = 0.7,
                                           refit = c("moment_match_then_refit", "refit_flagged",
                                                     "reweight_only", "refit_all"),
                                           max_refits = NULL, one_year_sims = NULL,
                                           light_refit = NULL) {
  if (is.list(triangle) && !S7::S7_inherits(triangle)) {
    triangle <- stack_programs(triangle, c(column, exposure))
  }
  cols <- exposure_columns(triangle, column, exposure)
  process <- match.arg(process)
  # Left at its default, `refit` goes as NULL, so the model's default
  # sampler of the refits applies (a refit mode given keeps the fit's own).
  refit <- if (missing(refit)) NULL else match.arg(refit)
  pattern <- pattern_prior_args(pattern_prior)
  priors <- c(single_number(apriori, "apriori"), single_number(cv, "cv"),
              single_number(development_sd, "development_sd"),
              single_number(tau_scale, "tau_scale"), single_number(omega_scale, "omega_scale"))
  run <- c(single_number(chains, "chains"), single_number(tune, "tune"),
           single_number(draws, "draws"), single_number(n_sims, "n_sims"),
           single_number(seed, "seed"), single_number(target_accept, "target_accept"),
           single_number(max_depth, "max_depth"))
  ptr <- reserving_result(triangle@ptr$hierarchical_bf_one_year(
    cols[1], cols[2], priors, optional_number(level_cv, "level_cv"), process, run,
    single_number(k_threshold, "k_threshold"), refit, max_refits_arg(max_refits),
    optional_number(one_year_sims, "one_year_sims"), pattern[[1]], pattern[[2]], pattern[[3]],
    light_refit_arg(light_refit)))
  view <- hierarchical_bf_one_year_fit(ptr = ptr)
  failed <- view@fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_hierarchical_bf_one_year: the MCMC diagnostics failed; check them before ",
            "relying on the fit: ", paste(failed, collapse = "; "), call. = FALSE)
  }
  warn_refits("bayes_hierarchical_bf_one_year", "", length(view@refitted), view@refit_warnings,
              length(view@unrefitted))
  for (message in view@warnings) {
    warning("bayes_hierarchical_bf_one_year: ", message, call. = FALSE)
  }
  view
}

S7::method(as.data.frame, hierarchical_bf_one_year_fit) <- function(x, ...) {
  # The core's table (#838), the same in Python.
  fit_table_frame(x@ptr$long_table())
}
S7::method(print, hierarchical_bf_one_year_fit) <- function(x, ...) {
  cat(sprintf("<hierarchical_bf_one_year_fit> %d programs, %d origins, %d simulations\n",
              length(x@fit@programs), length(x@origins), as.integer(x@cdr@n_sims)))
  cat(sprintf("flagged share %s, %d moment-matched, %d refitted\n",
              format(x@flagged_share, digits = 4), length(x@moment_matched), length(x@refitted)))
  cat(sprintf("opening reserve %s, CDR mean %s, sd %s\n",
              format(sum(x@opening_reserve), digits = 10), format(mean(x@cdr), digits = 6),
              format(sqrt(variance(x@cdr)), digits = 6)))
  invisible(x)
}

#' One-year view of the Bayesian Bornhuetter-Ferguson
#'
#' The claims development result (CDR) over the coming year of
#' [bayes_bf_normalised()], by Pareto smoothed importance sampling of the posterior
#' (decisions 16 and 17 of `docs/design/reserving-bayes.md`), exactly as
#' [bayes_odp_one_year()] with this model's means `exp(alpha[w]) * p[d]`.
#' `bayes_bf_normalised_one_year()` fits the posterior and the lifetime reserves as
#' [bayes_bf_normalised()] does with the same settings. Each simulation draws the
#' year's increments from a posterior draw with `process` error, reweights
#' every posterior draw by the year's quasi likelihood (the `scale`, the
#' priors and the prior ultimates unchanged), and takes each origin's CDR as
#' its posterior mean reserve at the opening less its payment in the year
#' and its weighted posterior mean reserve after it; a simulation whose
#' Pareto k is above `k_threshold` is moment-matched and, if that cannot
#' rescue it, refitted with NUTS, as `refit` says.
#'
#' The prior's strength moves the view between two limits. A flat prior
#' (`cv = Inf`) is the Bayesian chain ladder: on GenIns its CDR's
#' standard deviation agrees with [bayes_odp_one_year()]'s within Monte
#' Carlo error. A tighter prior holds each origin's ultimate more firmly,
#' so less of the year's information goes to the ultimates and the view
#' narrows (on GenIns with `apriori = 0.5`, the total's standard deviation
#' at `cv = 0.2` is about 58% of the flat prior's, at `cv = 0.05` about
#' 32%). There is no view over segments: [bayes_bf_normalised()] fits one
#' segment.
#'
#' Failed MCMC diagnostics of the fit raise one [warning()] listing them,
#' and refits that failed theirs raise another. The result is a
#' [bayes_one_year_fit] whose `fit` is the [bayes_bf_normalised_fit]; its
#' `as.data.frame()` adds each origin's `exposure`, `prior_ultimate` and
#' `opening_ulr` (the opening ultimate over the exposure).
#'
#' Errors: as [bayes_bf_normalised()]; a `k_threshold` that is `NaN`.
#'
#' This is Python's `BayesBfNormalised.one_year()`.
#'
#' @inheritParams bayes_bf_normalised_fit
#' @inheritParams bayes_one_year_fit
#' @returns A `bayes_one_year_fit` object.
#' @seealso [bayes_bf_normalised()], [bayes_odp_one_year()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130),
#'                    premium = rep(c(200, 220, 240, 260), 4:1))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' view <- bayes_bf_normalised_one_year(tri, "paid", "premium", apriori = 0.85, cv = 0.1,
#'                           tune = 500, draws = 500, n_sims = 1000, seed = 1,
#'                           refit = "reweight_only")
#' view@fit@prior_ultimate
#' c(one_year = sqrt(variance(view@cdr)), lifetime = sqrt(variance(view@fit@reserves)))
#' as.data.frame(view)
bayes_bf_normalised_one_year <- function(triangle, column, exposure, apriori = 1, cv = 0.1,
                              development_sd = 10, process = c("gamma", "none"), chains = 4,
                              tune = 1000, draws = 1000, n_sims = 10000, seed = 0,
                              target_accept = 0.95, max_depth = 10, k_threshold = 0.7,
                              refit = c("moment_match_then_refit", "refit_flagged",
                                        "reweight_only", "refit_all"),
                              max_refits = NULL, one_year_sims = NULL, common_cv = 0,
                              pattern_prior = NULL) {
  cols <- exposure_columns(triangle, column, exposure)
  process <- match.arg(process)
  refit <- match.arg(refit)
  pattern <- pattern_prior_args(pattern_prior)
  priors <- c(single_number(apriori, "apriori"), single_number(cv, "cv"),
              single_number(development_sd, "development_sd"),
              single_number(common_cv, "common_cv"))
  run <- c(single_number(chains, "chains"), single_number(tune, "tune"),
           single_number(draws, "draws"), single_number(n_sims, "n_sims"),
           single_number(seed, "seed"), single_number(target_accept, "target_accept"),
           single_number(max_depth, "max_depth"))
  ptr <- reserving_result(triangle@ptr$bayes_bf_normalised_one_year(
    cols[1], cols[2], priors, process, run, single_number(k_threshold, "k_threshold"), refit,
    max_refits_arg(max_refits), optional_number(one_year_sims, "one_year_sims"),
    pattern[[1]], pattern[[2]], pattern[[3]]))
  view <- bayes_one_year_fit(ptr = ptr)
  failed <- view@fit@diagnostics$warnings
  if (length(failed)) {
    warning("bayes_bf_normalised_one_year: the MCMC diagnostics failed; check them before relying on the ",
            "fit: ", paste(failed, collapse = "; "), call. = FALSE)
  }
  warn_refits("bayes_bf_normalised_one_year", "", length(view@refitted), view@refit_warnings,
              length(view@unrefitted))
  view
}

#' Bootstrap of Mack's model
#'
#' The lifetime view of reserve risk under Mack's model, bootstrapped as
#' England, Verrall and Wuthrich (2019, Appendix 1) describe: the link
#' ratios' residuals are resampled into pseudo factors (parameter error),
#' and every future cumulative value is drawn from the one before with
#' Mack's mean and variance (process error), to the triangle's last age, or
#' with a `tail` one more step to ultimate. An origin's reserve is its last
#' drawn value less its latest. Its standard deviation approximates
#' [mack()]'s standard error with the same tail, and by default
#' (`centre_residuals = TRUE`) its mean is the chain ladder's reserve.
#' The method, its formulas, the centring of the residuals, the tails and
#' its reference are documented once, in the
#' [Rust reference](https://docs.rs/prospicio-reserving/latest/prospicio_reserving/mack_bootstrap/index.html).
#'
#' Every segment is bootstrapped with its own Mack model and residuals,
#' into one joint distribution of the reserves, the segments depending on
#' each other as `dependence` says, as in [odp_bootstrap()]; synchronized,
#' every segment resamples the link-ratio residuals of the same origins and
#' ages. Simulation `i` uses random stream `i` of `seed` for every segment
#' in turn.
#'
#' Properties of the fit: `chain_ladder` (the [chain_ladder_fit] of Mack's
#' averaging), `mack` (the [mack_fit] on the observed triangle, with the
#' analytic standard errors), `origins`, `development`, `residuals` (an
#' origin x development matrix, `[o, k]` the residual of the link from age
#' `k` to `k + 1`, `NA` where there is none; never centred; single segment
#' only) and `reserves`, a [predictive_distribution] of the reserve with the
#' triangle's keys and `origin` as dimensions.
#'
#' `cells` is `NULL` unless the fit was made with `cells = TRUE`: then a
#' [predictive_distribution] of each simulation's future incremental
#' values, each simulated cumulative value less the one before it from the
#' observed latest value (so that they are payments), laid out as
#' [odp_bootstrap()]'s: the triangle's keys, `origin` and `development` as
#' dimensions, one component per future cell, one row per simulation in
#' the reserves' order. With a `tail` each origin has one more cell, the
#' ultimate less the value at the oldest age, at the oldest age plus one
#' development period. Each origin's cells sum to its reserve in every
#' simulation to round-off. [reinflate_draws()] takes them as they are;
#' [segment()] keeps its segment's part, `NULL` when that segment has no
#' future cell.
#'
#' This is Python's `MackBootstrap(...).fit()`, which returns a
#' `MackBootstrapFit`.
#'
#' @param triangle A cumulative [triangle], with any number of segments and
#'   any development grain, every origin observed from the first age up to
#'   its latest, with no negative value.
#' @param column Name of the column to fit; by default the only one.
#' @param n_sims Number of simulations; positive.
#' @param seed Seed of the simulation streams, a non-negative whole number.
#' @param process Process error on each next cumulative value: `"gamma"` or
#'   `"lognormal"` (negated for a negative mean) or `"normal"`, with Mack's
#'   mean and variance; `"residuals"` (the mean plus a resampled residual
#'   times the standard deviation); or `"none"` for parameter error only.
#' @param average,sigma_interpolation How Mack's model averages the link
#'   ratios and fills in a sigma behind a single link ratio, as in [mack()].
#' @param centre_residuals Subtract the residuals' mean before resampling
#'   them, so that the pseudo factors are unbiased and the mean reserve is
#'   the chain ladder's (without a tail or with a constant one); `FALSE`
#'   resamples them uncentred, as England,
#'   Verrall and Wuthrich's Appendix 1 is written.
#' @param tail Development past the oldest age, as in [mack()]: a number (a
#'   constant factor), [tail_constant()], [tail_curve()], [tail_bondy()] or
#'   [tail_log_linear()]; 1 (no tail) by default. [mack_one_year()] takes
#'   it with `bootstrap_tail = TRUE`.
#' @param tail_sigma The tail's sigma (R's `tail.sigma`), the process error
#'   of the step to ultimate, or `NULL` to extrapolate it. Unused when the
#'   tail factor is 1.
#' @param tail_std_err A constant tail factor's standard error (R's
#'   `tail.se`), or `NULL` to extrapolate it (unlike [odp_bootstrap()],
#'   which then keeps the factor fixed). Unused when the tail factor is 1,
#'   and an error with an estimated tail.
#' @param dependence,spearman How the segments depend on each other, as in
#'   [odp_bootstrap()].
#' @param ldf,ldf_kind,ldf_weight,ldf_origin,ldf_underwriting A selected development pattern, as in
#'   [chain_ladder()]. Mack's sigmas and residuals come from the triangle's
#'   own estimate; each simulation then uses `w * selected + (1 - w) *
#'   pseudo` at the selected ages, so a fully selected factor has no
#'   parameter error and a blended one `1 - w` times the pseudo factor's
#'   deviation, as [mack()] charges it; the process error is unchanged. A
#'   supplied pattern lowers the reported uncertainty. Each origin is
#'   projected from its observed latest value, so with every factor
#'   selected only the process error is left (unlike [odp_bootstrap()],
#'   which keeps the origins' level error). With no `tail`, a cumulative
#'   pattern to the oldest age implies a constant tail (`pattern_tail` of
#'   [chain_ladder()]), the same in every simulation unless `tail_std_err`
#'   is given.
#' @param by_age A list named by starting month, e.g.
#'   `list("12" = list(average = "simple", n_periods = 5))`. Each entry defaults to
#'   volume weighting over all periods with `drop_high` and `drop_low` both zero.
#'   Other ages use the model settings. Mack and the bootstraps accept volume,
#'   simple and regression averages.
#' @param n_periods,drop_high,drop_low,exclude Which link ratios the factors average,
#'   as in [chain_ladder()]. Only the link ratios that the observed
#'   triangle keeps have residuals and enter the pseudo factors (the drops
#'   are not ranked again in each simulation), so [mack()]'s standard error
#'   under the same settings is the reference for the standard deviation.
#'   `"geometric"` as the average is rejected.
#' @param cells `TRUE` to keep each simulation's future incremental values
#'   in the fit's `cells`, for [reinflate_draws()], as in
#'   [odp_bootstrap()]: the reserves are the same, bit for bit, with and
#'   without them, and it is an error when no segment has a future cell.
#' @param cell_levels The percentile levels at which the fit keeps each
#'   projected cell summarised for [completed()], as in [odp_bootstrap()];
#'   `c(0.05, 0.5, 0.95)` by default, none with `numeric(0)`.
#' @param ptr A `MackBootstrapFit` pointer; used internally.
#' @returns A `mack_bootstrap_fit` object.
#' @seealso [mack()] for the analytic standard errors, [mack_one_year()]
#'   for the one-year view on the same bootstrap, [odp_bootstrap()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' boot <- mack_bootstrap(triangle(long, "year", "age", "paid"), n_sims = 2000, seed = 42)
#' boot@reserves@keys
#' c(mean = mean(boot@reserves), chain_ladder = boot@chain_ladder@total_reserve)
#' c(sd = sqrt(variance(boot@reserves)), mack = boot@mack@total_standard_error)
#' as.data.frame(boot)
mack_bootstrap_fit <- S7::new_class(
  "mack_bootstrap_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("MackBootstrapFit"),
    chain_ladder = chain_ladder_fit,
    mack = S7::new_property(S7::class_any, getter = function(self) {
      mack_fit(ptr = self@ptr$mack())
    }),
    origins = S7::new_property(S7::class_character, getter = function(self) {
      self@chain_ladder@origins
    }),
    development = S7::new_property(S7::class_integer, getter = function(self) {
      self@chain_ladder@development
    }),
    residuals = S7::new_property(S7::class_double, getter = function(self) {
      origin_matrix(self, reserving_result(self@ptr$residuals(), call = NULL))
    }),
    reserves = predictive_distribution,
    cells = NULL | predictive_distribution
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   cells = bootstrap_cells(ptr))
  }
)

#' @rdname mack_bootstrap_fit
#' @export
mack_bootstrap <- function(triangle, column = NULL, n_sims = 10000, seed = 0,
                           process = c("gamma", "lognormal", "residuals", "normal", "none"),
                           average = "volume", sigma_interpolation = "log-linear",
                           centre_residuals = TRUE, tail = 1, tail_sigma = NULL,
                           tail_std_err = NULL,
                           dependence = c("independent", "synchronized", "rank_correlation"),
                           spearman = NULL, ldf = NULL, ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL,
                           n_periods = NULL, drop_high = 0, drop_low = 0, cells = FALSE,
                           cell_levels = c(0.05, 0.5, 0.95), exclude = NULL, by_age = NULL) {
  column <- fit_column(triangle, column)
  process <- match.arg(process)
  dependence <- match.arg(dependence)
  model <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low,
                            exclude = exclude, by_age = by_age)
  ptr <- reserving_result(triangle@ptr$mack_bootstrap(
    column, single_number(n_sims, "n_sims"), single_number(seed, "seed"), process,
    model$average, model$sigma, model$excl, isTRUE(centre_residuals), tail_ptr(tail),
    optional_number(tail_sigma, "tail_sigma"), optional_number(tail_std_err, "tail_std_err"),
    dependence, spearman_arg(spearman), ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting),
    single_flag(cells, "cells"), cell_levels_arg(cell_levels)
  ))
  mack_bootstrap_fit(ptr = ptr)
}

#' Simulated one-year view
#'
#' The claims development result (CDR) of the chain ladder or an
#' expected-loss method over the coming year, by re-reserving on the ODP
#' bootstrap ("actuary in the box": Ohlsson and Lauzeningks 2009; England,
#' Verrall and Wuthrich 2019). The coming year is every cell valued in the
#' twelve months after the segment's valuation: one per origin for an
#' annual development grain, four for a quarterly one (fewer for an origin
#' that reaches the last age). Each simulation resamples the residuals of
#' the volume-weighted chain ladder as [odp_bootstrap()] does, projects the
#' increments of those cells in turn from the origin's resampled latest
#' value with the bootstrap's process error, as [odp_bootstrap()] projects,
#' adds them to the observed latest value, appends the cells to the
#' triangle, refits `method` and records `CDR = opening ultimate - closing
#' ultimate`, so a negative CDR is an adverse development. An origin whose
#' remaining cells all fall in the year thus has its lifetime bootstrap
#' reserve as its one-year view. An origin at the last age gets no new
#' cell, an origin short of the latest diagonal develops from its own
#' latest cell (only the year's cells are appended), and a new origin
#' written in the coming year is not simulated. Unlike
#' [claims_development_result()] (Merz and Wuthrich), any averaging, tail
#' and development grain are allowed.
#'
#' `method` names one of [chain_ladder()], [expected_loss()],
#' [bornhuetter_ferguson()], [benktander()] and [cape_cod()], with the same
#' settings: `average`, `sigma_interpolation` and `tail` give the chain
#' ladder refitted (or the development pattern of the other methods),
#' `apriori` is read by the expected loss, Bornhuetter-Ferguson and
#' Benktander methods, `n_iters` by Benktander, `trend` and `decay` by Cape
#' Cod; giving a setting the method does not read is an error. The
#' expected-loss methods need `exposure`, the chain ladder takes none; each
#' origin's latest exposure is kept for the end of the year, and Cape Cod
#' trends to the valuation a year later.
#'
#' The bootstrap only drives the simulation: its factors are always
#' volume-weighted without a tail, whatever `method` refits. On that same
#' chain ladder the standard deviation of the CDR is not Merz and
#' Wuthrich's: the ODP's process variance is the scale times the mean,
#' Mack's `sigma^2` times the cumulative value. In total it is 0.62 times
#' Merz-Wuthrich on RAA, 1.37 on GenIns and 1.14 on ABC, and per origin
#' from 0.50 to 5.96 times
#' (`knowledge/findings/one-year-bootstrap-vs-merz-wuthrich.md`).
#'
#' `mack_one_year()` re-reserves the same way under Mack's process instead,
#' England, Verrall and Wuthrich's (2019, Appendix 1) bootstrap of Mack's
#' model, the pseudo factors averaged as `mack_average`. With the
#' volume-weighted chain ladder and no tail, its standard deviations are
#' Merz and Wuthrich's ([claims_development_result()]) within Monte Carlo
#' error, and by default (`centre_residuals = TRUE`) its mean is their zero.
#' The method and the effect of uncentred residuals are documented once, in
#' the [Rust reference](https://docs.rs/prospicio-reserving/latest/prospicio_reserving/mack_bootstrap/index.html).
#' Its fit has `model = "mack"`, no `scale`, and `mack`, the
#' [mack_fit] it simulates from; it needs no negative cumulative value.
#'
#' By default the bootstrap has no tail of its own: its simulation stops at
#' the oldest age, and the development past it moves only through
#' `method`'s refitted `tail`. With `bootstrap_tail = TRUE` the bootstrap
#' takes `method`'s `tail` too, drawn in each simulation as in
#' [odp_bootstrap()] or [mack_bootstrap()] (an estimated tail refitted on
#' the pseudo factors, a constant one fixed or drawn with `tail_std_err`),
#' and its step to ultimate is valued one development period after the
#' oldest age: an origin whose step falls in the coming year (with an
#' annual grain, one already at the oldest age) takes it and is closed at
#' that simulated ultimate. The step is the whole tail: a curve or a decayed
#' constant tail is taken as the product of its factors in that one step,
#' so an origin that takes it has its lifetime tail risk in the coming
#' year, an upper bound on its one-year risk. With a constant tail attached
#' at the oldest age and Mack's process, the other origins' CDR is the tail
#' factor times its value without one in distribution (simulation by
#' simulation when the factor is fixed, `tail_std_err = 0`), and the oldest
#' origin's standard deviation is [mack()]'s with the tail.
#'
#' Every segment of the triangle is bootstrapped with its own residuals and
#' scale, into one joint distribution of the CDR, the segments depending on
#' each other as `dependence` says (as in [odp_bootstrap()]); simulation `i`
#' uses random stream `i` of `seed` for every segment in turn, so results do
#' not depend on the number of threads.
#'
#' Properties of the fit: `chain_ladder` (the bootstrap's volume-weighted
#' [chain_ladder_fit]), `keys`, `index`, `origins`, `development`; per
#' origin (named as a [chain_ladder_fit]'s) `latest`, `opening_ultimate`
#' (the method's ultimate on the observed triangle) and `opening_reserve`
#' (`opening_ultimate - latest`); `scale` (the bootstrap's `phi`, which
#' needs a single-segment fit: use [totals_frame()] or [segment()]); and
#' `cdr`, a [predictive_distribution] of the CDR with the triangle's keys
#' and `origin` as dimensions and one component per segment and origin, so
#' `aggregate(fit@cdr, keep = "lob")` keeps the dependence between
#' segments. `mean()`, `quantile()`, [VaR()] and [TVaR()] of `cdr` describe
#' the total, and `-quantile(fit@cdr, 0.005)` is the one-year loss at
#' 99.5%. Columns of [draw_matrix()] follow `origins`.
#' `as.data.frame()` has one row per segment and origin: `origin`,
#' `latest`, `opening_ultimate`, `opening_reserve`, and the `cdr_mean` and
#' `cdr_std_dev` of the simulated CDR; [totals_frame()] one per segment,
#' with the ODP bootstrap's `scale` too. `model` is `"odp"` or `"mack"`.
#'
#' Errors: as [odp_bootstrap()] (or [mack()] for `mack_one_year()`) and the
#' method's own fit; a missing `exposure` for an expected-loss method or one
#' given for the chain ladder; or a refit that fails in any simulation (a
#' zero value under a simple average, say), counted in the message with one
#' of the failures.
#'
#' These are Python's `OdpBootstrap.one_year()` and
#' `MackBootstrap.one_year()`, which return a `OneYearFit`.
#'
#' @inheritParams odp_bootstrap_fit
#' @param process Process error. For `odp_one_year()`, on each simulated
#'   incremental value: `"gamma"` (mean the expected value, variance
#'   `scale * |mean|`) or `"none"` for parameter error only. For
#'   `mack_one_year()`, on each next cumulative value: `"gamma"` or
#'   `"lognormal"` (negated for a negative mean) or `"normal"`, with Mack's
#'   mean and variance; `"residuals"` (the mean plus a resampled residual
#'   times the standard deviation, which carries the residuals' mean and
#'   variance); or `"none"`.
#' @param mack_average,mack_sigma_interpolation How Mack's model in
#'   `mack_one_year()` averages the link ratios and fills in a sigma behind
#'   a single link ratio, as in [mack()].
#' @param centre_residuals For `mack_one_year()`, subtract the residuals'
#'   mean before resampling them, so that the pseudo factors are unbiased
#'   and the mean CDR is about zero (the default); `FALSE` resamples them
#'   uncentred, as England, Verrall and Wuthrich's Appendix 1 is written.
#' @param dependence,spearman How the segments depend on each other, as in
#'   [odp_bootstrap()].
#' @param column Name of the loss column; by default the only one.
#' @param method The reserving method refitted at the start and at the end
#'   of the year: `"chain_ladder"`, `"expected_loss"`,
#'   `"bornhuetter_ferguson"`, `"benktander"` or `"cape_cod"`.
#' @param exposure Name of the exposure column for the expected-loss
#'   methods; `NULL` for the chain ladder.
#' @param apriori,n_iters As in [expected_loss_fit()].
#' @param trend,decay As in [cape_cod()].
#' @param average,sigma_interpolation,tail The chain ladder or development
#'   pattern of `method`, as in [chain_ladder()].
#' @param ldf,ldf_kind,ldf_weight,ldf_origin,ldf_underwriting A selected development pattern of
#'   `method`, as in [chain_ladder()].
#' @param bootstrap_ldf Whether the bootstrap takes `method`'s selected
#'   pattern too (the default), so that its simulations blend the pseudo
#'   factors with it as [odp_bootstrap()] and [mack_bootstrap()] do;
#'   `FALSE` simulates from the triangle's own factors and applies the
#'   pattern only when `method` is refitted. With the default, a cumulative
#'   pattern to the oldest age and no `tail` implies a tail (its level
#'   there, [chain_ladder()]): the bootstrap develops past the oldest age
#'   with it in the coming year, as with `bootstrap_tail`, and closes the
#'   origins it falls on. With a `tail`, `method` rescales the pattern's
#'   level to it, and the bootstrap reads the pattern the same way: it
#'   implies no tail, and with `bootstrap_tail = FALSE` the bootstrap has
#'   none.
#' @param by_age Estimators named by starting month, as in [chain_ladder()].
#'   For example, `list("12" = list(average = "simple", n_periods = 5))`
#'   applies a five-period simple average at 12 months to the simulation
#'   and every booking. Unlisted ages keep each model's defaults.
#' @param ... Reserved. Specify `exclude` by its full name to preserve
#'   abbreviations of `exposure`.
#' @param exclude Link ratios to omit by name as in [chain_ladder()].
#'   The booking method and bootstrap share these exclusions.
#' @param n_periods,drop_high,drop_low Which link ratios the factors of
#'   `method` average, as in [chain_ladder()]. The bootstrap simulates the
#'   coming year with the same link ratios the observed triangle keeps, and
#'   `method` is fitted again on the triangle with the coming diagonal, so
#'   the window moves by one diagonal and the drops are ranked again, as
#'   next year's reserving does. The mean of the CDR is therefore not zero
#'   under exclusions. `"geometric"` as `mack_average` is rejected.
#' @param mack_n_periods,mack_drop_high,mack_drop_low Which link ratios Mack's
#'   model in `mack_one_year()` averages, as `n_periods`, `drop_high` and
#'   `drop_low` in [chain_ladder()]. They must be the same as `method`'s
#'   (`n_periods`, `drop_high`, `drop_low`) or left at their defaults, which
#'   take `method`'s; any other combination is an error naming both.
#' @param bootstrap_tail Whether the bootstrap takes `method`'s `tail` too,
#'   developing past the oldest age in the coming year (above); `FALSE` by
#'   default.
#' @param tail_sigma For `mack_one_year()` with `bootstrap_tail`, the tail's
#'   sigma (R's `tail.sigma`), or `NULL` to extrapolate it, as in
#'   [mack_bootstrap()]; an error without `bootstrap_tail`.
#' @param tail_std_err With `bootstrap_tail`, a constant tail factor's
#'   standard error: `NULL` keeps it fixed in `odp_one_year()` and
#'   extrapolates it in `mack_one_year()`, as in [odp_bootstrap()] and
#'   [mack_bootstrap()]; an error with an estimated tail or without
#'   `bootstrap_tail`.
#' @param ptr A `OneYearFit` pointer; used internally.
#' @param years With a positive number of years, simulate successive
#'   twelve-month periods for one segment. Rank correlation is unavailable
#'   for a multi-year path. See [multi_year_fit].
#'   The default `NULL` keeps the one-year view over all segments.
#' @returns A `one_year_fit` object, or a `multi_year_fit` when `years` is given.
#' @seealso [claims_development_result()] for Merz and Wuthrich's formulas,
#'   [odp_bootstrap()] and [mack_bootstrap()] for the lifetime view.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130),
#'                    premium = rep(c(250, 260, 270, 280), 4:1))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' cl <- odp_one_year(tri, "paid", n_sims = 2000, seed = 42)
#' cl@opening_reserve
#' mean(cl@cdr)
#' # The one-year view is narrower than the lifetime view.
#' c(one_year = sqrt(variance(cl@cdr)),
#'   lifetime = sqrt(variance(odp_bootstrap(tri, "paid", n_sims = 2000, seed = 42)@reserves)))
#'
#' bf <- odp_one_year(tri, "paid", "bornhuetter_ferguson", exposure = "premium", apriori = 0.7,
#'                    n_sims = 2000, seed = 42)
#' as.data.frame(bf)
#' -quantile(bf@cdr, 0.005)
#'
#' # Under Mack's process the chain ladder's one-year view is Merz and
#' # Wuthrich's, up to Monte Carlo error.
#' mk <- mack_one_year(tri, "paid", n_sims = 2000, seed = 42)
#' mk@model
#' c(simulated = sqrt(variance(mk@cdr)),
#'   merz_wuthrich = claims_development_result(mk@mack)@total_one_year_standard_error)
#'
#' # The bootstrap's own tail moves the oldest origin in the coming year.
#' tailed <- mack_one_year(tri, "paid", tail = 1.05, bootstrap_tail = TRUE, n_sims = 2000,
#'                         seed = 42)
#' as.data.frame(tailed)[1, c("origin", "cdr_std_dev")]
one_year_fit <- S7::new_class(
  "one_year_fit",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(f(self@ptr), origin_names(self@chain_ladder@ptr))
      })
    }
    list(
      ptr = S7::new_S3_class("OneYearFit"),
      model = S7::new_property(S7::class_character, getter = function(self) self@ptr$model()),
      chain_ladder = chain_ladder_fit,
      mack = S7::new_property(S7::class_any, getter = function(self) {
        mack_fit(ptr = reserving_result(self@ptr$mack(), call = NULL))
      }),
      keys = S7::new_property(S7::class_character, getter = function(self) self@chain_ladder@keys),
      index = S7::new_property(S7::class_data.frame, getter = function(self) self@chain_ladder@index),
      origins = S7::new_property(S7::class_character, getter = function(self) self@chain_ladder@origins),
      development = S7::new_property(S7::class_integer, getter = function(self) {
        self@chain_ladder@development
      }),
      latest = by_origin(function(p) p$chain_ladder()$latest()),
      opening_ultimate = by_origin(function(p) p$opening_ultimate()),
      opening_reserve = by_origin(function(p) p$opening_reserve()),
      scale = S7::new_property(S7::class_double, getter = function(self) {
        reserving_result(self@ptr$scale(), call = NULL)
      }),
      cdr = predictive_distribution
    )
  }),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()),
                   cdr = predictive_distribution(ptr = ptr$cdr()))
  }
)

#' @rdname one_year_fit
#' @export
odp_one_year <- function(triangle, column = NULL,
                         method = c("chain_ladder", "expected_loss", "bornhuetter_ferguson",
                                    "benktander", "cape_cod"),
                         exposure = NULL, apriori = 1, n_iters = 1, trend = 0, decay = 1,
                         average = "volume", sigma_interpolation = "log-linear",
                         tail = 1,
                         bootstrap_tail = FALSE, tail_std_err = NULL,
                         n_sims = 10000, seed = 0, process = c("gamma", "none"),
                         dependence = c("independent", "synchronized", "rank_correlation"),
                         spearman = NULL, ldf = NULL, ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL,
                         bootstrap_ldf = TRUE, n_periods = NULL, drop_high = 0, drop_low = 0,
                         years = NULL, by_age = NULL, ..., exclude = NULL) {
  if (...length()) stop("Unused argument to odp_one_year(). Specify exclude by name.")
  column <- fit_column(triangle, column)
  method <- match.arg(method)
  process <- match.arg(process)
  dependence <- match.arg(dependence)
  check_path_dependence(years, dependence)
  check_one_year_settings(method, exposure, c(apriori = !missing(apriori),
                                              n_iters = !missing(n_iters),
                                              trend = !missing(trend), decay = !missing(decay)))
  check_bootstrap_tail_settings(bootstrap_tail, list(tail_std_err = tail_std_err))
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low,
                           exclude = exclude, by_age = by_age)
  ptr <- reserving_result(triangle@ptr$odp_one_year(
    column, method, exposure, apriori_arg(apriori), single_number(n_iters, "n_iters"),
    single_number(trend, "trend"), single_number(decay, "decay"), args$average, args$sigma, args$excl,
    tail_ptr(tail), isTRUE(bootstrap_tail),
    optional_number(tail_std_err, "tail_std_err"), single_number(n_sims, "n_sims"),
    single_number(seed, "seed"), process, dependence, spearman_arg(spearman),
    ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting), isTRUE(bootstrap_ldf),
    optional_number(years, "years")
  ))
  if (is.null(years)) one_year_fit(ptr = ptr) else multi_year_fit(ptr = ptr)
}

#' @rdname one_year_fit
#' @export
mack_one_year <- function(triangle, column = NULL,
                          method = c("chain_ladder", "expected_loss", "bornhuetter_ferguson",
                                     "benktander", "cape_cod"),
                          exposure = NULL, apriori = 1, n_iters = 1, trend = 0, decay = 1,
                          average = "volume", sigma_interpolation = "log-linear",
                          tail = 1,
                          bootstrap_tail = FALSE, tail_sigma = NULL, tail_std_err = NULL,
                          n_sims = 10000, seed = 0,
                          process = c("gamma", "lognormal", "residuals", "normal", "none"),
                          mack_average = "volume", mack_sigma_interpolation = "log-linear",
                          centre_residuals = TRUE,
                          dependence = c("independent", "synchronized", "rank_correlation"),
                          spearman = NULL, ldf = NULL, ldf_kind = NULL, ldf_weight = 1, ldf_origin = NULL, ldf_underwriting = NULL,
                          bootstrap_ldf = TRUE, n_periods = NULL, drop_high = 0, drop_low = 0,
                          mack_n_periods = NULL, mack_drop_high = 0, mack_drop_low = 0,
                          years = NULL, by_age = NULL, ..., exclude = NULL) {
  if (...length()) stop("Unused argument to mack_one_year(). Specify exclude by name.")
  column <- fit_column(triangle, column)
  method <- match.arg(method)
  process <- match.arg(process)
  dependence <- match.arg(dependence)
  check_path_dependence(years, dependence)
  check_one_year_settings(method, exposure, c(apriori = !missing(apriori),
                                              n_iters = !missing(n_iters),
                                              trend = !missing(trend), decay = !missing(decay)))
  check_bootstrap_tail_settings(bootstrap_tail,
                                list(tail_sigma = tail_sigma, tail_std_err = tail_std_err))
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low,
                           exclude = exclude, by_age = by_age)
  model <- development_args(mack_average, mack_sigma_interpolation, mack_n_periods, mack_drop_high,
                            mack_drop_low,
                            c("mack_n_periods", "mack_drop_high", "mack_drop_low"))
  # A model with no exclusions inherits all of the booking's omissions.
  # With explicit counts, compare like for like, including the named links.
  if (!is.null(model$excl$n_periods) || model$excl$drop_high != 0 || model$excl$drop_low != 0) {
    model$excl$exclude <- args$excl$exclude
  }
  ptr <- reserving_result(triangle@ptr$mack_one_year(
    column, method, exposure, apriori_arg(apriori), single_number(n_iters, "n_iters"),
    single_number(trend, "trend"), single_number(decay, "decay"), args$average, args$sigma, args$excl,
    tail_ptr(tail), isTRUE(bootstrap_tail),
    optional_number(tail_sigma, "tail_sigma"), optional_number(tail_std_err, "tail_std_err"),
    single_number(n_sims, "n_sims"), single_number(seed, "seed"), process,
    model$average, model$sigma, model$excl, isTRUE(centre_residuals), dependence, spearman_arg(spearman),
    ldf_pattern(ldf, ldf_kind, ldf_weight, ldf_origin, ldf_underwriting), isTRUE(bootstrap_ldf),
    optional_number(years, "years")
  ))
  if (is.null(years)) one_year_fit(ptr = ptr) else multi_year_fit(ptr = ptr)
}

#' Annual and cumulative claims development results
#'
#' Simulate a single segment through `years` successive twelve-month periods.
#' Each simulation uses one set of bootstrap factors. At each year end the
#' method is refitted to the original and simulated observations to date.
#' Exposure is held fixed. The first year matches [odp_one_year()] or
#' [mack_one_year()] with the same settings. Use independent or synchronized
#' draws. Rank correlation reorders simulations across segments and is
#' unavailable for this single-segment path.
#'
#' @param ptr A `MultiYearFit` pointer used internally by the constructor.
#' @param triangle,column As in [odp_one_year()].
#' @param years A positive whole number of twelve-month periods.
#' @param ... Further arguments to [odp_one_year()] or [mack_one_year()],
#'   including the reserving method, exposure column, `by_age` estimators,
#'   `exclude` and simulation settings.
#' @returns A `multi_year_fit`. Its `cdr` and `cumulative_cdr` distributions
#'   have dimensions year (from one) and origin. A release is positive.
#'   `cdr` is the decrease in ultimate since the previous valuation.
#'   `cumulative_cdr` is the decrease since opening. `opening_ultimate` and
#'   `opening_reserve` are named by `origins`.
#' @export
multi_year_fit <- S7::new_class(
  "multi_year_fit", package = "prospicio",
  properties = list(origins = S7::class_character, opening_ultimate = S7::class_double,
                    opening_reserve = S7::class_double, cdr = predictive_distribution,
                    cumulative_cdr = predictive_distribution),
  constructor = function(ptr) {
    origins <- ptr$origins()
    S7::new_object(S7::S7_object(), origins = origins,
                   opening_ultimate = stats::setNames(ptr$opening_ultimate(), origins),
                   opening_reserve = stats::setNames(ptr$opening_reserve(), origins),
                   cdr = predictive_distribution(ptr = ptr$cdr()),
                   cumulative_cdr = predictive_distribution(ptr = ptr$cumulative_cdr()))
  }
)

#' @rdname multi_year_fit
#' @export
odp_multi_year <- function(triangle, column = NULL, years, ...) {
  odp_one_year(triangle, column, ..., years = single_number(years, "years"))
}

#' @rdname multi_year_fit
#' @export
mack_multi_year <- function(triangle, column = NULL, years, ...) {
  mack_one_year(triangle, column, ..., years = single_number(years, "years"))
}

# The bootstrap tail's settings apply only with `bootstrap_tail = TRUE`;
# without it the bootstrap has no tail and would ignore them.
check_bootstrap_tail_settings <- function(bootstrap_tail, settings) {
  for (arg in names(settings)) {
    if (!is.null(settings[[arg]]) && !isTRUE(bootstrap_tail)) {
      stop(sprintf("%s needs bootstrap_tail = TRUE", arg), call. = FALSE)
    }
  }
}

check_path_dependence <- function(years, dependence) {
  if (!is.null(years) && dependence == "rank_correlation") {
    stop("Multi-year paths use one segment and do not support rank_correlation")
  }
}

# A one-year view's method reads only its own settings (`given` says which
# were passed), and `exposure` is NULL or one column name.
check_one_year_settings <- function(method, exposure, given) {
  reads <- list(apriori = c("expected_loss", "bornhuetter_ferguson", "benktander"),
                n_iters = "benktander", trend = "cape_cod", decay = "cape_cod")
  for (arg in names(given)[given]) {
    if (!method %in% reads[[arg]]) {
      stop(sprintf('method "%s" does not use %s', method, arg), call. = FALSE)
    }
  }
  if (!is.null(exposure) && (!is.character(exposure) || length(exposure) != 1 || is.na(exposure))) {
    stop("exposure must be the name of a column", call. = FALSE)
  }
}

#' Clark's growth-curve methods
#'
#' Clark's LDF and Cape Cod methods (Clark 2003), as R ChainLadder's
#' `ClarkLDF()` and `ClarkCapeCod()` with `adol = TRUE`: a growth curve
#' `G` and either each origin's expected ultimate (`clark_ldf()`) or one
#' expected loss ratio times each origin's exposure (`clark_cape_cod()`)
#' are fitted to the incremental losses by over-dispersed Poisson maximum
#' likelihood. Ages are measured from the average date of loss, the middle
#' of the origin period, and development stops at `max_age`. Results match
#' R ChainLadder and chainladder-python
#' (`validation/reference/reserving_clark_r.csv`), except that the Weibull
#' parameter risk uses the correct second derivative of the curve, where
#' R's has an error (`knowledge/references/r-chainladder-clark.md`).
#'
#' `clark_ldf()`'s reserve is the latest value developed by the fitted
#' curve, `latest * (G(max_age) / G(age) - 1)`; `clark_cape_cod()`'s is the
#' fitted `elr * exposure * (G(max_age) - G(age))`. Process risk is the
#' square root of `scale` times the fitted reserve, parameter risk the
#' delta method on the parameter covariance (the scale times the inverse
#' Fisher information), and `standard_error` the root of their squares'
#' sum. A singular Fisher information gives `NaN` parameter risk, as R
#' gives `NA`.
#'
#' Every segment of the triangle is fitted on its own. Properties of the
#' fit, per origin (named as a [chain_ladder_fit]'s): `latest`,
#' `expected_ultimate` (the fitted `U`, or `elr * exposure`, developed to
#' infinity), `ultimate`, `reserve`, `process_risk`, `parameter_risk`,
#' `standard_error` and, for Cape Cod, `exposure` (`NULL` for the LDF
#' method); and `chain_ladder` (the volume-weighted [chain_ladder_fit] of
#' the same column), `keys`, `index`, `origins`, `development`, `method`
#' (`"ldf"` or `"cape_cod"`), `curve`, `max_age`, `origin_width` (the
#' origin period in months), `total_ultimate` and `total_reserve` (summed
#' over segments). The fitted `omega`, `theta`, `scale` (the
#' over-dispersion `sigma^2`), `elr` (Cape Cod; `NULL` for the LDF method,
#' with any number of segments), `covariance` (of the expected ultimates or
#' the ELR, then `omega` and `theta`), `n_observations` (the incremental
#' values fitted; `scale` divides by this less the number of parameters),
#' `total_process_risk`, `total_parameter_risk` and `total_standard_error`
#' need a single-segment fit: with several segments use [totals_frame()],
#' which has them per segment (except `covariance` and `n_observations`),
#' or [segment()].
#' `growth(fit, age)` gives the share of the expected ultimate developed by
#' each development age in months (`Inf` gives 1). These are Python's
#' `ClarkLdf`, `ClarkCapeCod` and `ClarkFit`.
#'
#' @param triangle A cumulative [triangle] with at least four development
#'   ages, with any number of segments.
#' @param column Name of the loss column to fit; for `clark_ldf()` by
#'   default the only one.
#' @param exposure Name of the exposure column, such as premium; each
#'   origin's latest observed value is its exposure, which must be
#'   positive.
#' @param curve The growth curve: `"loglogistic"`,
#'   `G(x) = x^omega / (x^omega + theta^omega)`, or `"weibull"`,
#'   `G(x) = 1 - exp(-(x / theta)^omega)`.
#' @param max_age Age in months at which development stops, at least the
#'   triangle's last age; `Inf` (or `NULL`) develops to infinity.
#' @param fit A `clark_fit` with one segment.
#' @param age Development ages in months, before the shift to the average
#'   date of loss.
#' @param ptr A `ClarkFit` pointer; used internally.
#' @returns `clark_ldf()` and `clark_cape_cod()`: a `clark_fit` object.
#'   `growth()`: a numeric vector, one value per age.
#' @seealso [chain_ladder()], [mack()], [segment()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2020:2024, 5:1),
#'                    age = c(12, 24, 36, 48, 60, 12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(110, 290, 370, 420, 440, 95, 300, 390, 425, 130, 320, 410,
#'                             105, 305, 120),
#'                    premium = 800)
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' ldf <- clark_ldf(tri, "paid", curve = "weibull", max_age = 120)
#' c(omega = ldf@omega, theta = ldf@theta)
#' ldf@reserve
#' ldf@total_standard_error
#' growth(ldf, c(12, 24, 120))
#'
#' cc <- clark_cape_cod(tri, "paid", "premium")
#' cc@elr
#' as.data.frame(cc)
clark_fit <- S7::new_class(
  "clark_fit",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(f(self@ptr), origin_names(self@chain_ladder@ptr))
      })
    }
    one <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) reserving_result(f(self@ptr), call = NULL))
    }
    cape_cod <- function(self) self@ptr$method() == "cape_cod"
    list(
      ptr = S7::new_S3_class("ClarkFit"),
      chain_ladder = chain_ladder_fit,
      keys = S7::new_property(S7::class_character, getter = function(self) self@chain_ladder@keys),
      index = S7::new_property(S7::class_data.frame, getter = function(self) self@chain_ladder@index),
      origins = S7::new_property(S7::class_character, getter = function(self) self@chain_ladder@origins),
      development = S7::new_property(S7::class_integer, getter = function(self) {
        self@chain_ladder@development
      }),
      method = S7::new_property(S7::class_character, getter = function(self) self@ptr$method()),
      curve = S7::new_property(S7::class_character, getter = function(self) self@ptr$curve()),
      max_age = S7::new_property(S7::class_double, getter = function(self) self@ptr$max_age()),
      omega = one(function(p) p$omega()),
      theta = one(function(p) p$theta()),
      elr = S7::new_property(getter = function(self) {
        if (!cape_cod(self)) return(NULL)
        reserving_result(self@ptr$elr(), call = NULL)
      }),
      scale = one(function(p) p$scale()),
      n_observations = S7::new_property(S7::class_integer, getter = function(self) {
        reserving_result(self@ptr$n_observations(), call = NULL)
      }),
      origin_width = S7::new_property(S7::class_double, getter = function(self) self@ptr$origin_width()),
      covariance = S7::new_property(S7::class_double, getter = function(self) {
        v <- reserving_result(self@ptr$covariance(), call = NULL)
        n <- as.integer(round(sqrt(length(v))))
        names <- c(if (cape_cod(self)) "elr" else self@origins, "omega", "theta")
        matrix(v, n, n, byrow = TRUE, dimnames = list(names, names))
      }),
      latest = by_origin(function(p) p$chain_ladder()$latest()),
      exposure = S7::new_property(getter = function(self) {
        if (!cape_cod(self)) return(NULL)
        stats::setNames(self@ptr$exposure(), origin_names(self@chain_ladder@ptr))
      }),
      expected_ultimate = by_origin(function(p) p$expected_ultimate()),
      ultimate = by_origin(function(p) p$ultimate()),
      reserve = by_origin(function(p) p$reserve()),
      process_risk = by_origin(function(p) p$process_risk()),
      parameter_risk = by_origin(function(p) p$parameter_risk()),
      standard_error = by_origin(function(p) p$standard_error()),
      total_ultimate = S7::new_property(S7::class_double, getter = function(self) self@ptr$total_ultimate()),
      total_reserve = S7::new_property(S7::class_double, getter = function(self) self@ptr$total_reserve()),
      total_process_risk = one(function(p) p$total_process_risk()),
      total_parameter_risk = one(function(p) p$total_parameter_risk()),
      total_standard_error = one(function(p) p$total_standard_error())
    )
  }),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr, chain_ladder = chain_ladder_fit(ptr = ptr$chain_ladder()))
  }
)

# Clark's `max_age` for Rust: a single number, Inf for none.
clark_max_age <- function(max_age) {
  if (is.null(max_age)) return(Inf)
  if (!is.numeric(max_age) || length(max_age) != 1 || is.na(max_age)) {
    stop("max_age must be a single number", call. = FALSE)
  }
  as.double(max_age)
}

# Excel's spellings of the loglogistic growth curve (GrowthCurve::NAMES, #956).
growth_curve_aliases <- c("log-logistic" = "loglogistic", "log_logistic" = "loglogistic")

#' @rdname clark_fit
#' @export
clark_ldf <-function(triangle, column = NULL, curve = c("loglogistic", "weibull"), max_age = Inf) {
  column <- fit_column(triangle, column)
  curve <- match.arg(option_alias(curve, growth_curve_aliases), c("loglogistic", "weibull"))
  clark_fit(ptr = reserving_result(triangle@ptr$clark_ldf(column, curve, clark_max_age(max_age))))
}

#' @rdname clark_fit
#' @export
clark_cape_cod <- function(triangle, column, exposure, curve = c("loglogistic", "weibull"),
                           max_age = Inf) {
  check_triangle(triangle)
  for (arg in c("column", "exposure")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of one column", arg), call. = FALSE)
    }
  }
  curve <- match.arg(option_alias(curve, growth_curve_aliases), c("loglogistic", "weibull"))
  ptr <- reserving_result(triangle@ptr$clark_cape_cod(column, exposure, curve, clark_max_age(max_age)))
  clark_fit(ptr = ptr)
}

#' @rdname clark_fit
#' @export
growth <- function(fit, age) {
  if (!S7::S7_inherits(fit, clark_fit)) stop("fit must be a clark_fit", call. = FALSE)
  if (!is.numeric(age)) stop("age must be numeric", call. = FALSE)
  reserving_result(fit@ptr$growth(as.double(age)))
}

#' A development curve fitted over every age
#'
#' Fits a curve to a triangle's estimated age-to-age factors over every age
#' (issue #556; design note `docs/design/reserving-v02.md`, decision 31), to
#' smooth the whole pattern: the observed factors are kept before
#' `keep_observed_until` and the curve's are used from there on. The
#' parameters match R's `lm()` and `nls()`
#' (`validation/tests/reserving_curves.rs`).
#'
#' `k` is the 1-based development index (1 for the factor from the youngest
#' age to the next), as [tail_curve()] reads it:
#'
#' * `"exponential"`: `log(f_k - 1) = a + b k`;
#' * `"inverse_power"`: `log(f_k - 1) = a + b log(k)`;
#' * `"hoerl"`: `log(f_k - 1) = a + b k + c log(k)`;
#' * `"sherman"`: `f_k - 1 = a (k + c)^(-b)` (Sherman 1984);
#' * `"loglogistic"`, `"weibull"`: Clark's growth curve `G` as percents
#'   developed at the ages `t` in months, `f_k = G(t_(k+1)) / G(t_k)`.
#'
#' The first three are least-squares lines on `log(f - 1)`, the others
#' nonlinear least squares on the factors. Every shape is fitted to the
#' estimated factors in `fit_period` above 1.00001; the residuals, the sum
#' of squares and R-squared are on the factor scale, so that
#' `development_curve_compare()` gives one table.
#'
#' * `development_curve()` fits the curve. The properties of a
#'   `development_curve_fit` are `shape`, `fit_period`,
#'   `keep_observed_until`, `parameters` (named `a`, `b`, `c` or `omega`,
#'   `theta`), `development` (the ages), by the age that starts each factor
#'   `observed` (the estimated factors), `fitted`, `residuals`
#'   (`observed - fitted`), `in_fit` and `ldf` (`observed` before
#'   `attachment`, the first position the curve replaces, 0-based, and
#'   `fitted` from it on), and `n_points`, `n_parameters`,
#'   `sum_of_squares`, `r_squared` and `adjusted_r_squared`.
#' * `development_curve_selected()` gives the fitted factors as the `ldf`,
#'   `ldf_kind` and `ldf_weight` arguments of [chain_ladder()], [mack()]
#'   and the expected-loss methods, and `development_curve_tail()` the
#'   curve's development past the oldest age for their `tail`:
#'   `do.call(chain_ladder, c(list(tri, tail = development_curve_tail(fit)),
#'   development_curve_selected(fit)))`. A selected factor carries no
#'   parameter error, so the curve lowers Mack's standard errors.
#' * `development_curve_compare()` fits several shapes to the same factors:
#'   a data.frame with one row per shape.
#'
#' These are Python's `DevelopmentCurve` and `DevelopmentCurveFit`.
#'
#' @param triangle A [triangle()] with one segment.
#' @param column The column to fit; may be omitted when the triangle has
#'   one.
#' @param shape The curve: `"exponential"`, `"inverse_power"`, `"hoerl"`,
#'   `"sherman"`, `"loglogistic"` or `"weibull"`.
#' @param shapes The shapes to compare; every shape by default.
#' @param fit_period The ages in months whose factors enter the fit, from
#'   the last age at or before the first (inclusive) to the last age at or
#'   before the second (exclusive), as [tail_curve()] reads them; `NA` for
#'   an open end, `NULL` fits every factor.
#' @param keep_observed_until The observed factors are kept before this age
#'   in months and the curve is used from the first age at or after it on;
#'   `NULL` uses the curve at every age.
#' @param average,n_periods,drop_high,drop_low How the link ratios are
#'   averaged into the factors the curve is fitted to, as in
#'   [chain_ladder()].
#' @param fit A `development_curve_fit`.
#' @param extrap_periods Number of periods past the oldest age the curve is
#'   extrapolated, as in [tail_curve()].
#' @param ptr A `DevelopmentCurveFit` pointer; used internally.
#' @returns `development_curve()`: a `development_curve_fit`.
#'   `development_curve_selected()`: a list of `ldf`, `ldf_kind` and
#'   `ldf_weight`. `development_curve_tail()`: a number.
#'   `development_curve_compare()`: a data.frame of `shape`, `n_points`,
#'   `n_parameters`, `sum_of_squares`, `r_squared` and
#'   `adjusted_r_squared`.
#' @seealso [tail_curve()], [chain_ladder()], [benchmark_curve()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2020:2024, 5:1),
#'                    age = c(12, 24, 36, 48, 60, 12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 180, 215, 228, 233, 110, 196, 236, 249, 120, 218, 259,
#'                             130, 232, 140))
#' tri <- triangle(long, "year", "age", "paid")
#' fit <- development_curve(tri, shape = "inverse_power")
#' fit@parameters
#' fit@r_squared
#' cl <- do.call(chain_ladder, c(list(tri, tail = development_curve_tail(fit)),
#'                               development_curve_selected(fit)))
#' cl@ultimate
#' development_curve_compare(tri, shapes = c("exponential", "inverse_power"))
development_curve_fit <- S7::new_class(
  "development_curve_fit",
  package = "prospicio",
  properties = local({
    by_age <- function(f) {
      S7::new_property(getter = function(self) {
        ages <- self@ptr$development()
        stats::setNames(f(self@ptr), format(ages[-length(ages)], trim = TRUE))
      })
    }
    list(
      ptr = S7::new_S3_class("DevelopmentCurveFit"),
      shape = S7::new_property(S7::class_character, getter = function(self) self@ptr$shape()),
      fit_period = S7::new_property(S7::class_double, getter = function(self) {
        p <- self@ptr$fit_period()
        p[is.nan(p)] <- NA_real_
        p
      }),
      keep_observed_until = S7::new_property(getter = function(self) {
        k <- self@ptr$keep_observed_until()
        if (is.nan(k)) NULL else k
      }),
      parameters = S7::new_property(S7::class_double, getter = function(self) {
        p <- self@ptr$parameters()
        names(p) <- switch(self@ptr$shape(),
                           loglogistic = , weibull = c("omega", "theta"),
                           c("a", "b", "c")[seq_along(p)])
        p
      }),
      development = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$development()
      }),
      observed = by_age(function(p) p$observed()),
      fitted = by_age(function(p) p$fitted()),
      residuals = by_age(function(p) p$residuals()),
      in_fit = by_age(function(p) p$in_fit()),
      ldf = by_age(function(p) p$ldf()),
      attachment = S7::new_property(S7::class_double, getter = function(self) self@ptr$attachment()),
      n_points = S7::new_property(S7::class_double, getter = function(self) self@ptr$n_points()),
      n_parameters = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$n_parameters()
      }),
      sum_of_squares = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$sum_of_squares()
      }),
      r_squared = S7::new_property(S7::class_double, getter = function(self) self@ptr$r_squared()),
      adjusted_r_squared = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$adjusted_r_squared()
      })
    )
  }),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

S7::method(print, development_curve_fit) <- function(x, ...) {
  cat(sprintf("development_curve_fit (%s): R-squared %s\n", x@shape,
              format(x@r_squared, digits = 7)))
  print(x@parameters, digits = 7)
  print(rbind(observed = x@observed, fitted = x@fitted), digits = 7)
  invisible(x)
}

curve_shapes <- c("exponential", "inverse_power", "hoerl", "sherman", "loglogistic", "weibull")

# The fit period's two ends as the binding takes them: NULL for an open end.
curve_fit_period <- function(fit_period) {
  if (is.null(fit_period)) fit_period <- c(NA, NA)
  if (length(fit_period) != 2 || !(is.numeric(fit_period) || all(is.na(fit_period)))) {
    stop("fit_period must be two ages in months, NA for an open end", call. = FALSE)
  }
  list(optional_number(fit_period[1], "fit_period"), optional_number(fit_period[2], "fit_period"))
}

#' @rdname development_curve_fit
#' @export
development_curve <- function(triangle, column = NULL, shape = curve_shapes, fit_period = NULL,
                              keep_observed_until = NULL, average = "volume", n_periods = NULL,
                              drop_high = 0, drop_low = 0) {
  shape <- match.arg(shape)
  args <- development_args(average, "log-linear", n_periods, drop_high, drop_low)
  column <- fit_column(triangle, column)
  period <- curve_fit_period(fit_period)
  ptr <- rust_result(triangle@ptr$development_curve(
    column, args$average, args$excl, shape, period[[1]], period[[2]],
    optional_number(keep_observed_until, "keep_observed_until")
  ))
  development_curve_fit(ptr = ptr)
}

#' @rdname development_curve_fit
#' @export
development_curve_selected <- function(fit) {
  if (!S7::S7_inherits(fit, development_curve_fit)) {
    stop("fit must be a development_curve_fit", call. = FALSE)
  }
  p <- fit@ptr$pattern()
  list(ldf = stats::setNames(p$values, format(p$ages, trim = TRUE)), ldf_kind = "ldf",
       ldf_weight = 1)
}

#' @rdname development_curve_fit
#' @export
development_curve_tail <- function(fit, extrap_periods = 100) {
  if (!S7::S7_inherits(fit, development_curve_fit)) {
    stop("fit must be a development_curve_fit", call. = FALSE)
  }
  rust_result(fit@ptr$tail(single_number(extrap_periods, "extrap_periods")))
}

#' @rdname development_curve_fit
#' @export
development_curve_compare <- function(triangle, column = NULL, shapes = curve_shapes,
                                      fit_period = NULL, keep_observed_until = NULL,
                                      average = "volume", n_periods = NULL, drop_high = 0,
                                      drop_low = 0) {
  if (!is.character(shapes) || length(shapes) == 0) {
    stop("shapes must be a character vector of curve shapes", call. = FALSE)
  }
  args <- development_args(average, "log-linear", n_periods, drop_high, drop_low)
  column <- fit_column(triangle, column)
  period <- curve_fit_period(fit_period)
  table <- rust_result(triangle@ptr$development_curve_compare(
    column, args$average, args$excl, shapes, period[[1]], period[[2]],
    optional_number(keep_observed_until, "keep_observed_until")
  ))
  as.data.frame(table)
}

#' Merz and Wuthrich's paid-incurred chain
#'
#' The paid-incurred chain (PIC) of Merz and Wuthrich (2010) combines a
#' paid and an incurred column of one square triangle into one ultimate per
#' origin. Log paid link ratios (and the log first paid values) are normal
#' with means `Phi_j` and standard deviations `sigma_j`, log incurred link
#' ratios normal with means `Psi_j` and standard deviations `tau_j`, and
#' both reach the same ultimate. With normal priors on `Phi` and `Psi` (by
#' default non-informative) the posterior is normal, and each origin's
#' ultimate is predicted from its latest paid and its latest incurred value
#' in closed form, `incurred_weight` the weight of the incurred side, with
#' the square root of its conditional mean squared error of prediction,
#' `std_err`, for each origin and for the total. As `tau` grows the
#' prediction becomes Hertig's paid chain ladder, as it shrinks the
#' incurred chain ladder on geometric averages.
#'
#' The defaults reproduce R ChainLadder's `PaidIncurredChain()`, with one
#' difference: ChainLadder 0.2.21 leaves out of the posterior precision the
#' terms coupling `Psi_0` with `Phi_1, ..., Phi_J`, which the newest
#' origin's incurred-paid ratio implies. `convention = "model"` (the
#' default) is the model's posterior; `convention = "r_chainladder"` is
#' ChainLadder's to its last digits
#' (`validation/reference/reserving_paid_incurred_r.csv`). On ChainLadder's
#' `USAApaid` and `USAAincurred` the model's total reserve and standard
#' error are each about 0.5% above ChainLadder's. ChainLadder reports the
#' origins after the first; here the oldest origin is included, taken as
#' settled at its last paid value with no reserve.
#'
#' `sigma_0` is the sample standard deviation of the log first paid values
#' and `sigma_j`, `tau_j` those of each period's log link ratios; the last
#' of each, with one observation, is extrapolated log-linearly
#' (ChainLadder's rule) or by Mack's rule `min(s[J-1], s[J-2], s[J-1]^2 /
#' s[J-2])` (`extrapolation = "mack"`, Merz and Wuthrich's tail paper).
#'
#' Properties of the fit, per origin: `latest` (paid), `latest_incurred`,
#' `ultimate`, `reserve`, `incurred_weight` and `std_err`; per development
#' age: `sigma`, `tau` (one fewer), `phi` and `psi` (the posterior means)
#' and `phi_sd` and `psi_sd` (the posterior standard deviations);
#' `posterior_covariance` (of `Phi_0, ..., Phi_J, Psi_0, ..., Psi_{J-1}`),
#' `origins`, `development`, `total_ultimate`, `total_reserve` and
#' `total_std_err`. `as.data.frame()`, [totals_frame()] and
#' [development_frame()] give the long tables. This is Python's
#' `PaidIncurredChain`.
#'
#' @param triangle A cumulative [triangle] with one segment, as many
#'   origins as development ages (at least four), each origin observed at
#'   exactly its ages up to the latest diagonal, every value positive.
#' @param paid,incurred Names of the paid and incurred columns.
#' @param sigma Paid standard deviations, one per development age; `NULL`
#'   estimates them.
#' @param tau Incurred standard deviations, one per development age but the
#'   last; `NULL` estimates them.
#' @param extrapolation How the last estimated `sigma` and `tau` are filled
#'   in: `"loglinear"` or `"mack"`.
#' @param convention `"model"` for the model's posterior, or
#'   `"r_chainladder"` for R ChainLadder's.
#' @param phi_mean,phi_sd Prior means and standard deviations of `Phi_0,
#'   ..., Phi_J`, one per development age; `NULL` for a non-informative
#'   prior. An infinite standard deviation leaves that parameter
#'   non-informative.
#' @param psi_mean,psi_sd The same for `Psi_0, ..., Psi_{J-1}`, one per
#'   development age but the last.
#' @param ptr A `PaidIncurredFit` pointer; used internally.
#' @returns A `paid_incurred_fit` object.
#' @seealso [mack()], [chain_ladder()].
#' @export
#' @examples
#' long <- data.frame(
#'   year = rep(2020:2023, 4:1),
#'   age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'   paid = c(100, 150, 170, 180, 110, 168, 186, 125, 180, 130),
#'   incurred = c(200, 195, 185, 181, 215, 200, 192, 240, 230, 260)
#' )
#' tri <- triangle(long, "year", "age", c("paid", "incurred"))
#' fit <- paid_incurred_chain(tri, "paid", "incurred")
#' fit@reserve
#' fit@total_std_err
#' development_frame(fit)
paid_incurred_fit <- S7::new_class(
  "paid_incurred_fit",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(f(self@ptr), self@ptr$origins())
      })
    }
    by_age <- function(f, last = TRUE) {
      S7::new_property(S7::class_double, getter = function(self) {
        ages <- self@ptr$development()
        if (!last) ages <- ages[-length(ages)]
        stats::setNames(f(self@ptr), ages)
      })
    }
    value <- function(f) S7::new_property(S7::class_double, getter = function(self) f(self@ptr))
    n_ages <- function(p) length(p$development())
    list(
      ptr = S7::new_S3_class("PaidIncurredFit"),
      origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
      development = S7::new_property(S7::class_integer, getter = function(self) {
        self@ptr$development()
      }),
      latest = by_origin(function(p) p$latest()),
      latest_incurred = by_origin(function(p) p$latest_incurred()),
      ultimate = by_origin(function(p) p$ultimate()),
      reserve = by_origin(function(p) p$reserve()),
      incurred_weight = by_origin(function(p) p$incurred_weight()),
      std_err = by_origin(function(p) p$std_err()),
      sigma = by_age(function(p) p$sigma()),
      tau = by_age(function(p) p$tau(), last = FALSE),
      phi = by_age(function(p) p$phi()),
      psi = by_age(function(p) p$psi(), last = FALSE),
      phi_sd = by_age(function(p) p$posterior_sd()[seq_len(n_ages(p))]),
      psi_sd = by_age(function(p) p$posterior_sd()[-seq_len(n_ages(p))], last = FALSE),
      posterior_covariance = S7::new_property(S7::class_double, getter = function(self) {
        p <- self@ptr
        ages <- p$development()
        names <- c(paste0("phi_", ages), paste0("psi_", ages[-length(ages)]))
        matrix(p$posterior_covariance(), length(names), length(names), byrow = TRUE,
               dimnames = list(names, names))
      }),
      total_ultimate = value(function(p) p$total_ultimate()),
      total_reserve = value(function(p) p$total_reserve()),
      total_std_err = value(function(p) p$total_std_err())
    )
  }),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

# The paid-incurred chain's R ChainLadder convention in Excel's spellings (#956).
pic_convention_aliases <- c("r" = "r_chainladder", "chainladder" = "r_chainladder",
                            "r-chainladder" = "r_chainladder")

# A numeric setting of paid_incurred_chain(): `null` for NULL, or a
# numeric vector without NA.
pic_numbers <- function(x, name, null = numeric(0)) {
  if (is.null(x)) return(null)
  if (!is.numeric(x) || anyNA(x)) stop(sprintf("%s must be numeric", name), call. = FALSE)
  as.double(x)
}

#' @rdname paid_incurred_fit
#' @export
paid_incurred_chain <- function(triangle, paid, incurred, sigma = NULL, tau = NULL,
                                extrapolation = c("loglinear", "mack"),
                                convention = c("model", "r_chainladder"),
                                phi_mean = NULL, phi_sd = NULL, psi_mean = NULL, psi_sd = NULL) {
  check_triangle(triangle)
  for (arg in c("paid", "incurred")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of one column", arg), call. = FALSE)
    }
  }
  extrapolation <- match.arg(option_alias(extrapolation,
                                         c("log-linear" = "loglinear", "log_linear" = "loglinear")),
                            c("loglinear", "mack"))
  convention <- match.arg(option_alias(convention, pic_convention_aliases),
                          c("model", "r_chainladder"))
  for (pair in list(c("phi_mean", "phi_sd"), c("psi_mean", "psi_sd"))) {
    if (is.null(get(pair[1])) != is.null(get(pair[2]))) {
      stop(sprintf("give both %s and %s, or neither", pair[1], pair[2]), call. = FALSE)
    }
  }
  ptr <- rust_result(triangle@ptr$paid_incurred_chain(
    paid, incurred, pic_numbers(sigma, "sigma", NULL), pic_numbers(tau, "tau", NULL),
    extrapolation, convention, pic_numbers(phi_mean, "phi_mean"), pic_numbers(phi_sd, "phi_sd"),
    pic_numbers(psi_mean, "psi_mean"), pic_numbers(psi_sd, "psi_sd")
  ))
  paid_incurred_fit(ptr = ptr)
}

#' A growth curve fitted to a benchmark pattern
#'
#' Fits Clark's log-logistic or Weibull growth curve `G` to a benchmark
#' pattern by weighted least squares on the percents developed (issue #637;
#' design note `docs/design/reserving-v02.md`, decision 23). The fit gives
#' the pattern at any age, a smooth pattern between the benchmark's ages and
#' a tail past its last. The parameters match `scipy.optimize.least_squares`
#' (`validation/tests/reserving_benchmark_curve.rs`).
#'
#' The fitted percent developed at age `a` is `G(c(a)) / G(c(max_age))`
#' (`G(c(max_age)) = 1` for `max_age = Inf`), as [clark_ldf()] develops a
#' latest value. Benchmark ages are development ages in months from the
#' start of the origin period, as a triangle's; `c(a)` is the age itself, or
#' with `origin_width` set Clark's age from the average date of loss,
#' `a - w / 2` at or past the width `w` and `a / 2` before it.
#'
#' * `benchmark_curve()` fits the curve. The properties of a
#'   `benchmark_curve_fit` are `curve`, `omega`, `theta`, `max_age`,
#'   `origin_width` (`NULL` without the shift), and by benchmark age, in
#'   increasing order, `ages`, `observed` (the percents developed),
#'   `weights`, `fitted` and `residuals` (`observed - fitted`), and
#'   `sum_of_squares`, the weighted sum of squared residuals.
#' * `benchmark_percent_developed()` and `benchmark_cdf()` give the fitted
#'   percent developed and factor to ultimate at any development ages.
#' * `benchmark_selected()` gives the fitted pattern at whole development
#'   ages as the `ldf`, `ldf_kind` and `ldf_weight` arguments of
#'   [chain_ladder()], [mack()] and the expected-loss methods:
#'   `do.call(chain_ladder, c(list(triangle), benchmark_selected(fit, ages)))`.
#'   Give the method no `tail`: with ages ending at the triangle's oldest,
#'   the pattern's level there is the tail, `benchmark_cdf(fit, oldest)`.
#'
#' These are Python's `BenchmarkCurve` and `BenchmarkCurveFit`.
#'
#' @param pattern The benchmark: a named numeric vector (names are ages in
#'   months, any positive numbers) of percents developed or factors to
#'   ultimate, each finite and positive; at least two ages.
#' @param kind `"percent_developed"` or `"cdf"` (factors to ultimate).
#'   Age-to-age factors give no level to fit.
#' @param curve The growth curve: `"loglogistic"`,
#'   `G(x) = x^omega / (x^omega + theta^omega)`, or `"weibull"`,
#'   `G(x) = 1 - exp(-(x / theta)^omega)`.
#' @param weights `NULL` for weight 1 at every age, or a named numeric
#'   vector (names are ages of `pattern`; an age not named gets 1) of
#'   weights, finite and not negative, on the squared residuals.
#' @param max_age Age in months at which development stops, so the pattern
#'   is 100% there, at least the benchmark's last age; `Inf` (or `NULL`)
#'   develops to infinity. A benchmark that reaches 100% needs it.
#' @param origin_width `NULL` to measure the curve's ages from the start of
#'   the origin period, or the origin period's length in months (12 for
#'   accident years) to measure them from its middle, as [clark_ldf()].
#' @param fit A `benchmark_curve_fit`.
#' @param age,ages Development ages in months; `benchmark_selected()`'s are
#'   whole, positive and each given once.
#' @param ptr A `BenchmarkCurveFit` pointer; used internally.
#' @returns `benchmark_curve()`: a `benchmark_curve_fit`.
#'   `benchmark_percent_developed()` and `benchmark_cdf()`: a numeric
#'   vector, one value per age. `benchmark_selected()`: a list of `ldf`,
#'   `ldf_kind` and `ldf_weight`.
#' @seealso [clark_ldf()], [chain_ladder()].
#' @export
#' @examples
#' bench <- c("12" = 0.30, "24" = 0.62, "36" = 0.80, "48" = 0.89, "60" = 0.94)
#' fit <- benchmark_curve(bench)
#' c(omega = fit@omega, theta = fit@theta)
#' fit@residuals
#' benchmark_percent_developed(fit, c(18, 30, 120))
#'
#' long <- data.frame(year = rep(2020:2022, 3:1), age = c(12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 110, 170, 120))
#' tri <- triangle(long, "year", "age", "paid")
#' cl <- do.call(chain_ladder, c(list(tri), benchmark_selected(fit, c(12, 24, 36))))
#' cl@ultimate
benchmark_curve_fit <- S7::new_class(
  "benchmark_curve_fit",
  package = "prospicio",
  properties = local({
    by_age <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        ages <- self@ptr$ages()
        stats::setNames(f(self@ptr), format(ages, trim = TRUE, scientific = FALSE))
      })
    }
    list(
      ptr = S7::new_S3_class("BenchmarkCurveFit"),
      curve = S7::new_property(S7::class_character, getter = function(self) self@ptr$curve()),
      omega = S7::new_property(S7::class_double, getter = function(self) self@ptr$omega()),
      theta = S7::new_property(S7::class_double, getter = function(self) self@ptr$theta()),
      max_age = S7::new_property(S7::class_double, getter = function(self) self@ptr$max_age()),
      origin_width = S7::new_property(getter = function(self) {
        w <- self@ptr$origin_width()
        if (is.nan(w)) NULL else w
      }),
      ages = S7::new_property(S7::class_double, getter = function(self) self@ptr$ages()),
      observed = by_age(function(p) p$observed()),
      weights = by_age(function(p) p$weights()),
      fitted = by_age(function(p) p$fitted()),
      residuals = by_age(function(p) p$residuals()),
      sum_of_squares = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$sum_of_squares()
      })
    )
  }),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

S7::method(print, benchmark_curve_fit) <- function(x, ...) {
  cat(sprintf("benchmark_curve_fit (%s): omega = %s, theta = %s\n", x@curve,
              format(x@omega, digits = 7), format(x@theta, digits = 7)))
  print(rbind(observed = x@observed, fitted = x@fitted), digits = 7)
  invisible(x)
}

#' @rdname benchmark_curve_fit
#' @export
benchmark_curve <- function(pattern, kind = c("percent_developed", "cdf"),
                            curve = c("loglogistic", "weibull"), weights = NULL, max_age = Inf,
                            origin_width = NULL) {
  kind <- match.arg(option_alias(kind, pattern_kind_aliases), c("percent_developed", "cdf"))
  curve <- match.arg(option_alias(curve, growth_curve_aliases), c("loglogistic", "weibull"))
  if (!is.numeric(pattern) || is.null(names(pattern))) {
    stop("pattern must be a named numeric vector, the names ages in months", call. = FALSE)
  }
  ages <- suppressWarnings(as.numeric(names(pattern)))
  if (anyNA(ages)) stop("pattern: every name must be an age in months", call. = FALSE)
  w <- NULL
  if (!is.null(weights)) {
    if (!is.numeric(weights) || is.null(names(weights))) {
      stop("weights must be NULL or a named numeric vector, the names ages in months",
           call. = FALSE)
    }
    w_ages <- suppressWarnings(as.numeric(names(weights)))
    unknown <- w_ages[is.na(w_ages) | !w_ages %in% ages]
    if (length(unknown)) {
      stop(sprintf("weights: age %s is not an age of the pattern", names(weights)[
        is.na(w_ages) | !w_ages %in% ages][1]), call. = FALSE)
    }
    w <- rep(1, length(ages))
    w[match(w_ages, ages)] <- as.double(weights)
  }
  if (!is.null(origin_width) &&
        (!is.numeric(origin_width) || length(origin_width) != 1 || is.na(origin_width))) {
    stop("origin_width must be NULL or a single number", call. = FALSE)
  }
  ptr <- reserving_result(benchmark_curve_rust(ages, as.double(unname(pattern)), kind, curve, w,
                                          clark_max_age(max_age),
                                          if (is.null(origin_width)) NULL else
                                            as.double(origin_width)))
  benchmark_curve_fit(ptr = ptr)
}

check_benchmark <- function(fit, age) {
  if (!S7::S7_inherits(fit, benchmark_curve_fit)) {
    stop("fit must be a benchmark_curve_fit", call. = FALSE)
  }
  if (!is.numeric(age)) stop("age must be numeric", call. = FALSE)
}

#' @rdname benchmark_curve_fit
#' @export
benchmark_percent_developed <- function(fit, age) {
  check_benchmark(fit, age)
  fit@ptr$percent_developed(as.double(age))
}

#' @rdname benchmark_curve_fit
#' @export
benchmark_cdf <- function(fit, age) {
  check_benchmark(fit, age)
  fit@ptr$cdf(as.double(age))
}

#' @rdname benchmark_curve_fit
#' @export
benchmark_selected <- function(fit, ages) {
  check_benchmark(fit, ages)
  values <- reserving_result(fit@ptr$pattern(as.double(ages)))
  list(ldf = stats::setNames(values, format(ages, trim = TRUE, scientific = FALSE)),
       ldf_kind = "percent_developed", ldf_weight = 1)
}

check_fit <- function(fit) {
  classes <- list(chain_ladder_fit, mack_fit, expected_loss_fit, cape_cod_fit, odp_bootstrap_fit,
                  mack_bootstrap_fit, bayes_odp_fit, bayes_odp_fits, bayes_bf_fit,
                  bayes_bf_normalised_fit, meyers_fit,
                  meyers_fits, one_year_fit, bayes_one_year_fit, bayes_one_year_fits, clark_fit,
                  compartmental_fit, compartmental_fits, compartmental_one_year_fit,
                  compartmental_one_year_fits, paid_incurred_fit, munich_fit,
                  munich_bootstrap_fit)
  if (!any(vapply(classes, function(cls) S7::S7_inherits(fit, cls), TRUE))) {
    stop("fit must be a chain_ladder_fit, mack_fit, expected_loss_fit, cape_cod_fit, ",
         "odp_bootstrap_fit, mack_bootstrap_fit, bayes_odp_fit, bayes_odp_fits, bayes_bf_fit, ",
         "bayes_bf_normalised_fit, ",
         "meyers_fit, meyers_fits, one_year_fit, bayes_one_year_fit, bayes_one_year_fits, ",
         "clark_fit, compartmental_fit, compartmental_fits, compartmental_one_year_fit, ",
         "compartmental_one_year_fits, paid_incurred_fit, munich_fit or munich_bootstrap_fit",
         call. = FALSE)
  }
}

#' Long results of a fit over every segment
#'
#' Tables of a [chain_ladder_fit], [mack_fit], [expected_loss_fit],
#' [cape_cod_fit], [odp_bootstrap_fit], [mack_bootstrap_fit],
#' [bayes_odp_fit], [bayes_odp_fits], [bayes_bf_fit], [bayes_bf_normalised_fit],
#' [meyers_fit], [meyers_fits], [one_year_fit], [bayes_one_year_fit], [bayes_one_year_fits], [clark_fit] or
#' [compartmental_fit], [compartmental_fits], [compartmental_one_year_fit] or
#' [compartmental_one_year_fits] with the triangle's key columns by name. `as.data.frame(fit)` has one row per
#' segment and origin: `origin`, `latest`, `ultimate` and `reserve` (the
#' method's own), plus for Mack `process_risk`, `parameter_risk` and
#' `standard_error`, for the expected-loss methods `exposure` and `apriori`
#' (and Cape Cod's `trended_apriori`), for the bootstraps the `mean` and
#' `std_dev` of the bootstrapped reserve (for [bayes_odp()],
#' [bayes_odp_segments()], [bayes_bf()], [bayes_bf_normalised()], [meyers()] and
#' [meyers_segments()] of the posterior predictive reserve; [bayes_bf()] and
#' [bayes_bf_normalised()] add the `exposure` and `prior_ultimate` and the
#' `ultimate_mean`, `latest` plus `mean`, [meyers()] and
#' [meyers_segments()] add the `premium` and the
#' `ultimate_mean` and `ultimate_std_dev` of the predictive ultimate, and
#' all four end with `ulr_mean`, the `ultimate_mean` over the exposure), and
#' for Clark (Cape Cod)
#' `exposure`, `expected_ultimate` and the three standard errors; for
#' [compartmental()] the `premium`, `latest_paid`, the `mean` and `std_dev`
#' of the posterior predictive reserve and the `ultimate_loss_ratio`. The
#' one-year view (and [bayes_odp_one_year()]'s) names them
#' `opening_ultimate` and `opening_reserve` and adds the `cdr_mean` and
#' `cdr_std_dev` of the claims development result. A method with an
#' exposure (the expected-loss methods, Clark's Cape Cod, [bayes_bf()],
#' [bayes_bf_normalised()], [meyers()] and [meyers_segments()], whose
#' exposure is the premium) ends its own columns with `ulr`, the table's
#' `ultimate` over the exposure (for the Bayesian fits the chain ladder's
#' ultimate), a loss ratio only when the exposure is premium; the Bayesian
#' one-year views have `opening_ulr` instead, the opening ultimate (the
#' latest value plus the posterior mean opening reserve) over the exposure,
#' and `totals_frame()` has the total ultimate over the total exposure.
#' `totals_frame()` has one row per segment with the same quantities for
#' the segment's total (for the expected-loss methods the total `exposure`,
#' for the ODP bootstrap, its one-year view, [bayes_odp()],
#' [bayes_odp_segments()], [bayes_bf()] and [bayes_bf_normalised()] also the `scale`, for
#' [bayes_odp_one_year()] the `scale` and `flagged_share`;
#' for Clark its `omega`, `theta`, `scale` and, for Cape Cod, `elr`).
#' `development_frame()` has one row per segment and age: `development`,
#' `ldf` (to the next age), `cdf` (to ultimate, with the tail), `sigma` and
#' `std_err`; the oldest age has `NA` for `ldf`, `sigma` and `std_err`. A
#' [clark_fit] has no development table of its own: use
#' `development_frame(fit@chain_ladder)` for the chain ladder's. A
#' [munich_fit]'s three tables have its own columns, paid and incurred side
#' by side (see [munich_fit]).
#'
#' `segment()` returns the fit of one segment, chosen by key values as in
#' `segment(fit, lob = "auto")` (compared as character). Keys not named may
#' take any value, so a fit with one segment needs none; a choice that
#' matches several segments is an error. For the bootstraps, the segment
#' keeps its part of the joint `reserves` (and [meyers_fits] of the joint
#' `ultimates`), and for the one-year view its
#' part of the joint `cdr`, with the same dimensions. On a [latest_valuation],
#' `segment()` returns the latest valuation of one segment.
#'
#' These are Python's `to_frame()`, `totals_frame()`,
#' `development_frame()` and `segment(**keys)`.
#'
#' @param fit A [chain_ladder_fit], [mack_fit], [expected_loss_fit],
#'   [cape_cod_fit], [odp_bootstrap_fit], [mack_bootstrap_fit],
#'   [bayes_odp_fit], [bayes_odp_fits], [bayes_bf_fit], [bayes_bf_normalised_fit],
#'   [meyers_fit], [meyers_fits], [one_year_fit], [bayes_one_year_fit], [bayes_one_year_fits], [clark_fit],
#'   [compartmental_fit], [compartmental_fits], [compartmental_one_year_fit],
#'   [compartmental_one_year_fits] or [munich_fit] (a [clark_fit] or
#'   a compartmental fit not for `development_frame()`); for `segment()`,
#'   also a [latest_valuation].
#' @param ... Key conditions as `key = value`, one value each.
#' @returns A data.frame, or for `segment()` a fit of the same class.
#' @name fit_frames
#' @examples
#' long <- data.frame(lob = rep(c("auto", "home"), each = 6),
#'                    year = c(2020, 2020, 2020, 2021, 2021, 2022),
#'                    age = c(12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 110, 170, 120, 50, 80, 85, 60, 90, 70))
#' fits <- chain_ladder(triangle(long, "year", "age", "paid", keys = "lob"))
#' totals_frame(fits)
#' development_frame(fits)
#' segment(fits, lob = "home")@ldf
NULL

#' @rdname fit_frames
#' @export
totals_frame <- function(fit) {
  check_fit(fit)
  fit_table_frame(fit@ptr$totals_table())
}

#' @rdname fit_frames
#' @export
development_frame <- function(fit) {
  check_fit(fit)
  if (S7::S7_inherits(fit, clark_fit)) {
    stop("a clark_fit has no development table; use development_frame(fit@chain_ladder)",
         call. = FALSE)
  }
  if (S7::S7_inherits(fit, compartmental_fit) || S7::S7_inherits(fit, compartmental_fits)) {
    stop("a compartmental_fit has no development table; see its paid_table and outstanding_table",
         call. = FALSE)
  }
  if (S7::S7_inherits(fit, compartmental_one_year_fit) ||
      S7::S7_inherits(fit, compartmental_one_year_fits)) {
    stop("a compartmental_one_year_fit has no development table; see the paid_table and ",
         "outstanding_table of its fit", call. = FALSE)
  }
  fit_table_frame(fit@ptr$development_table())
}

#' @rdname fit_frames
#' @export
segment <- function(fit, ...) {
  if (!is_latest_valuation(fit)) check_fit(fit)
  call <- sys.call()
  conditions <- list(...)
  keys <- names(conditions)
  if (length(conditions) && (is.null(keys) || any(keys == ""))) {
    stop("segment() conditions must be named by key, as in lob = \"auto\"", call. = FALSE)
  }
  if (any(lengths(conditions) != 1)) {
    stop("segment() takes one value per key", call. = FALSE)
  }
  values <- vapply(conditions, as.character, "", USE.NAMES = FALSE)
  ptr <- reserving_result(fit@ptr$segment(as.character(keys), values), call = call)
  S7::S7_class(fit)(ptr = ptr)
}

S7::method(as.data.frame, chain_ladder_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, mack_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, expected_loss_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, cape_cod_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, odp_bootstrap_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, mack_bootstrap_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, bayes_odp_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(summary, bayes_odp_fit) <- function(object, ...) object@summary
S7::method(as.data.frame, bayes_odp_fits) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(summary, bayes_odp_fits) <- function(object, ...) object@summary
S7::method(as.data.frame, bayes_bf_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(summary, bayes_bf_fit) <- function(object, ...) object@summary
S7::method(as.data.frame, bayes_bf_normalised_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(summary, bayes_bf_normalised_fit) <- function(object, ...) object@summary
S7::method(as.data.frame, meyers_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(summary, meyers_fit) <- function(object, ...) object@summary
S7::method(as.data.frame, meyers_fits) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(summary, meyers_fits) <- function(object, ...) object@summary
S7::method(as.data.frame, one_year_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, bayes_one_year_fit) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}
S7::method(as.data.frame, bayes_one_year_fits) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}
S7::method(as.data.frame, clark_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())
S7::method(as.data.frame, paid_incurred_fit) <- function(x, ...) fit_table_frame(x@ptr$long_table())

# A segment count for print headers when there are several.
segments_note <- function(p) {
  n <- p$n_segments()
  if (n > 1) sprintf(", %d segments", n) else ""
}

S7::method(print, chain_ladder_fit) <- function(x, ...) {
  # Each segment has its own tail.
  tail <- if (x@ptr$n_segments() > 1) "" else sprintf(", tail %s", format(x@tail))
  cat(sprintf("<chain_ladder_fit> total reserve %s%s%s\n",
              format(x@total_reserve, digits = 10), tail, segments_note(x@ptr)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(print, odp_bootstrap_fit) <- function(x, ...) {
  r <- x@reserves
  p <- x@chain_ladder@ptr
  if (p$n_segments() > 1) {
    cat(sprintf("<odp_bootstrap_fit> %d simulations%s\n", as.integer(r@n_sims), segments_note(p)))
  } else {
    cat(sprintf("<odp_bootstrap_fit> %d simulations, scale %s\n",
                as.integer(r@n_sims), format(x@scale, digits = 6)))
  }
  cat(sprintf("total reserve: chain ladder %s, bootstrap mean %s, sd %s\n",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, bayes_odp_fit) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  cat(sprintf("<bayes_odp_fit> %d draws in %d chains, %d simulations, scale %s\n",
              nrow(x@draws), as.integer(x@ptr$chains()), as.integer(r@n_sims),
              format(x@scale, digits = 6)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s\n",
              format(d$max_rhat, digits = 4), format(d$min_ess_bulk, digits = 4),
              format(d$min_ess_tail, digits = 4), as.integer(d$divergences),
              if (length(d$warnings)) sprintf(", %d warnings", length(d$warnings)) else ""))
  cat(sprintf("total reserve: chain ladder %s, posterior mean %s, sd %s\n",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, bayes_bf_fit) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  cat(sprintf("<bayes_bf_fit> %d draws in %d chains, %d simulations, scale %s\n",
              nrow(x@draws), as.integer(x@ptr$chains()), as.integer(r@n_sims),
              format(x@scale, digits = 6)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s\n",
              format(d$max_rhat, digits = 4), format(d$min_ess_bulk, digits = 4),
              format(d$min_ess_tail, digits = 4), as.integer(d$divergences),
              if (length(d$warnings)) sprintf(", %d warnings", length(d$warnings)) else ""))
  cat(sprintf("total prior ultimate %s\n", format(sum(x@prior_ultimate), digits = 10)))
  cat(sprintf("total reserve: chain ladder %s, posterior mean %s, sd %s
",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, bayes_bf_normalised_fit) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  cat(sprintf("<bayes_bf_normalised_fit> %d draws in %d chains, %d simulations, scale %s\n",
              nrow(x@draws), as.integer(x@ptr$chains()), as.integer(r@n_sims),
              format(x@scale, digits = 6)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s\n",
              format(d$max_rhat, digits = 4), format(d$min_ess_bulk, digits = 4),
              format(d$min_ess_tail, digits = 4), as.integer(d$divergences),
              if (length(d$warnings)) sprintf(", %d warnings", length(d$warnings)) else ""))
  cat(sprintf("total prior ultimate %s\n", format(sum(x@prior_ultimate), digits = 10)))
  cat(sprintf("total reserve: chain ladder %s, posterior mean %s, sd %s
",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, bayes_odp_fits) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  p <- x@chain_ladder@ptr
  cat(sprintf("<bayes_odp_fits> %d simulations%s\n", as.integer(r@n_sims),
              if (p$n_segments() > 1) segments_note(p) else
                sprintf(", scale %s", format(x@scale, digits = 6))))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s\n",
              format(max(d$max_rhat), digits = 4), format(min(d$min_ess_bulk), digits = 4),
              format(min(d$min_ess_tail), digits = 4), as.integer(sum(d$divergences)),
              if (any(d$warnings != "")) {
                sprintf(", warnings in %d segments", sum(d$warnings != ""))
              } else {
                ""
              }))
  cat(sprintf("total reserve: chain ladder %s, posterior mean %s, sd %s\n",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, meyers_fits) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  p <- x@chain_ladder@ptr
  cat(sprintf("<meyers_fits> %s, %d simulations%s\n", toupper(x@model), as.integer(r@n_sims),
              segments_note(p)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s\n",
              format(max(d$max_rhat), digits = 4), format(min(d$min_ess_bulk), digits = 4),
              format(min(d$min_ess_tail), digits = 4), as.integer(sum(d$divergences)),
              if (any(d$warnings != "")) {
                sprintf(", warnings in %d segments", sum(d$warnings != ""))
              } else {
                ""
              }))
  cat(sprintf("total ultimate: posterior mean %s, sd %s\n",
              format(mean(x@ultimates), digits = 10),
              format(sqrt(variance(x@ultimates)), digits = 10)))
  cat(sprintf("total reserve: chain ladder %s, posterior mean %s, sd %s\n",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, meyers_fit) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  cat(sprintf("<meyers_fit> %s, %d draws in %d chains, %d simulations
", toupper(x@model),
              nrow(x@draws), as.integer(x@ptr$chains()), as.integer(r@n_sims)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s
",
              format(d$max_rhat, digits = 4), format(d$min_ess_bulk, digits = 4),
              format(d$min_ess_tail, digits = 4), as.integer(d$divergences),
              if (length(d$warnings)) sprintf(", %d warnings", length(d$warnings)) else ""))
  cat(sprintf("total ultimate: posterior mean %s, sd %s
",
              format(mean(x@ultimates), digits = 10),
              format(sqrt(variance(x@ultimates)), digits = 10)))
  cat(sprintf("total reserve: chain ladder %s, posterior mean %s, sd %s
",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, mack_bootstrap_fit) <- function(x, ...) {
  r <- x@reserves
  cat(sprintf("<mack_bootstrap_fit> %d simulations%s\n", as.integer(r@n_sims),
              segments_note(x@chain_ladder@ptr)))
  cat(sprintf("total reserve: chain ladder %s, bootstrap mean %s, sd %s\n",
              format(x@chain_ladder@total_reserve, digits = 10), format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  invisible(x)
}
S7::method(print, one_year_fit) <- function(x, ...) {
  cdr <- x@cdr
  p <- x@chain_ladder@ptr
  if (p$n_segments() > 1) {
    cat(sprintf("<one_year_fit> %d simulations%s\n", as.integer(cdr@n_sims), segments_note(p)))
  } else if (x@model == "mack") {
    cat(sprintf("<one_year_fit> %d simulations of Mack's bootstrap\n", as.integer(cdr@n_sims)))
  } else {
    cat(sprintf("<one_year_fit> %d simulations, scale %s\n", as.integer(cdr@n_sims),
                format(x@scale, digits = 6)))
  }
  cat(sprintf("total opening reserve %s; claims development result mean %s, sd %s\n",
              format(sum(x@opening_reserve), digits = 10), format(mean(cdr), digits = 10),
              format(sqrt(variance(cdr)), digits = 10)))
  print(if (p$n_segments() > 1) totals_frame(x) else as.data.frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(print, bayes_one_year_fit) <- function(x, ...) {
  cdr <- x@cdr
  detail <- if (x@ptr$model() == "meyers") {
    sprintf("Meyers' %s", toupper(x@fit@model))
  } else {
    sprintf("scale %s", format(x@fit@scale, digits = 6))
  }
  cat(sprintf("<bayes_one_year_fit> %d simulations, %s\n", as.integer(cdr@n_sims), detail))
  cat(sprintf("Pareto k above %s: %s of the simulations, %d refitted%s\n",
              format(x@k_threshold), format(x@flagged_share, digits = 3), length(x@refitted),
              if (x@refit_warnings > 0) sprintf(" (%d with warnings)", x@refit_warnings) else ""))
  cat(sprintf("total opening reserve %s; claims development result mean %s, sd %s\n",
              format(sum(x@opening_reserve), digits = 10), format(mean(cdr), digits = 10),
              format(sqrt(variance(cdr)), digits = 10)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(print, bayes_one_year_fits) <- function(x, ...) {
  cdr <- x@cdr
  p <- x@chain_ladder@ptr
  cat(sprintf("<bayes_one_year_fits> %d simulations%s\n", as.integer(cdr@n_sims),
              if (p$n_segments() > 1) {
                segments_note(p)
              } else if (x@ptr$model() == "meyers") {
                ""
              } else {
                sprintf(", scale %s", format(x@scale, digits = 6))
              }))
  cat(sprintf("total opening reserve %s; claims development result mean %s, sd %s\n",
              format(sum(x@opening_reserve), digits = 10), format(mean(cdr), digits = 10),
              format(sqrt(variance(cdr)), digits = 10)))
  print(totals_frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(print, mack_fit) <- function(x, ...) {
  p <- x@chain_ladder@ptr
  if (p$n_segments() > 1) {
    cat(sprintf("<mack_fit> total reserve %s%s\n", format(x@total_reserve, digits = 10),
                segments_note(p)))
    print(totals_frame(x), row.names = FALSE)
  } else {
    cat(sprintf("<mack_fit> total reserve %s, standard error %s (CV %s)\n",
                format(x@total_reserve, digits = 10), format(x@total_standard_error, digits = 10),
                format(x@total_cv, digits = 4)))
    print(as.data.frame(x), row.names = FALSE)
  }
  invisible(x)
}
S7::method(print, paid_incurred_fit) <- function(x, ...) {
  cat(sprintf("<paid_incurred_fit> total reserve %s, standard error %s\n",
              format(x@total_reserve, digits = 10), format(x@total_std_err, digits = 10)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(print, clark_fit) <- function(x, ...) {
  p <- x@chain_ladder@ptr
  what <- sprintf("%s, %s curve", if (x@method == "ldf") "LDF" else "Cape Cod", x@curve)
  if (is.finite(x@max_age)) what <- sprintf("%s to age %s", what, format(x@max_age))
  if (p$n_segments() > 1) {
    cat(sprintf("<clark_fit> %s, total reserve %s%s\n", what, format(x@total_reserve, digits = 10),
                segments_note(p)))
    print(totals_frame(x), row.names = FALSE)
  } else {
    cat(sprintf("<clark_fit> %s, total reserve %s, standard error %s\n", what,
                format(x@total_reserve, digits = 10), format(x@total_standard_error, digits = 10)))
    print(as.data.frame(x), row.names = FALSE)
  }
  invisible(x)
}
# Prints the totals of an expected-loss fit (`name` its class) and its
# long table.
print_expected_loss <- function(x, name) {
  cat(sprintf("<%s> total ultimate %s, total reserve %s%s\n", name,
              format(x@total_ultimate, digits = 10), format(x@total_reserve, digits = 10),
              segments_note(x@chain_ladder@ptr)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(print, expected_loss_fit) <- function(x, ...) print_expected_loss(x, "expected_loss_fit")
S7::method(print, cape_cod_fit) <- function(x, ...) print_expected_loss(x, "cape_cod_fit")

#' Priors of Gesmann and Morris' compartmental model
#'
#' The priors of [compartmental()], a required argument: the rates and
#' ratios are specific to a line and a book, so the library does not choose
#' them silently. `gesmann_morris_priors()` is the paper's case study
#' (Gesmann and Morris 2020, model 1): `k_er` (3, 0.1), `k_p` (1, 0.1),
#' `rlr` (0.7, 0.2), `rrf` (0.8, 0.1), half Student-t(10) effect sds with
#' scales 0.2 and 0.1, LKJ(1), and Student-t(1, 0, 1000) on each
#' `log sigma` (effectively flat), with no effect on the rates and no
#' development effect. On company 337 the data pull the rates 5 to 9 prior
#' sds from these medians: the posterior is a compromise with the preset,
#' not a description of it. Check any set with
#' [compartmental_prior_predictive()] before fitting.
#'
#' `gesmann_morris_2_priors()` is the paper's model 2, from its code (sec.
#' 7.2.3, where it and the text disagree): model 1's rate and ratio priors;
#' origin effects on all four parameters (`RLR` and `RRF` correlated,
#' LKJ(1)) and development-year effects on all four, every effect sd half
#' Student-t(10) on the `o` scale with one scale per parameter, shared by
#' its two groups: 0.3 for `k_er` and `k_p`, 0.7 for `rlr` and 0.5 for
#' `rrf`; and `normal(log 0.2, 0.2)` on each `log sigma` (the text gives a
#' median of 0.1). Use it with [compartmental_model_2()].
#'
#' `compartmental_diffuse_priors()` is the starting point for a fit to paid
#' alone (`fitted = "paid_only"`): the paper's medians for model 1 with a
#' log-scale sd of 1 on `k_er`, `k_p`, `rlr` and `rrf`, 5 to 10 times the
#' paper's, and its effect sds and `log sigma` priors, so the data and not the
#' prior set the rates. It is refused for a fit to incurred alone
#' (`fitted = "incurred_only"`): no paid cell is fitted there, so the incurred
#' does not identify the payment rate `k_p` and its prior sets the paid
#' run-off and the reserve at every width (on company 337 -51,000 with an sd
#' of about 150,000 at a log-scale sd of 1, 203,000 at 0.3), and a `k_p` prior
#' with a log-scale sd above 0.5 is an error. For incurred alone give a `k_p`
#' prior you believe, for example one from the book's paid history or from a
#' paid-and-incurred fit of a similar book; the paper's narrow prior put the
#' reserve on company 337 26% above the fit to paid and outstanding.
#'
#' Each positive parameter `theta` (`k_er`, `k_p`, `rlr`, `rrf`) is
#' `median * exp(sd * o)` with `o ~ N(0, 1)`: a log-normal prior with that
#' median and log-scale sd. The effects live on that `o` scale.
#'
#' The hierarchy follows from the priors. `RLR` and `RRF` always vary by
#' origin, with correlated effects. `ker_effect_sd` and `kp_effect_sd` add
#' origin effects on the rates, uncorrelated with the others, and
#' `development_effect_sd` adds development-year effects on any of the four
#' parameters; `NULL` (model 1) means no such effect. A development age
#' with no observed cell takes a new effect from the population in each
#' simulation, as an origin with no cell does.
#'
#' Errors: if a prior has the wrong form or a log-normal median or sd is
#' not finite and positive. The other settings are checked by the fit.
#'
#' @param k_er,k_p `c(median = , sd = )` of the reporting rate and the
#'   payment rate, per year.
#' @param rlr,rrf `c(median = , sd = )` of the population reported loss
#'   ratio and reserve robustness factor (paid over reported).
#' @param rlr_effect_sd,rrf_effect_sd Priors on the sds of the origin
#'   effects on the `o` scale: `list(family = "student_t", nu = , scale = )`
#'   for a half Student-t or `list(family = "normal", scale = )` for a half
#'   normal.
#' @param lkj_eta LKJ shape of the correlation of the two effects (1:
#'   uniform).
#' @param log_sigma A list of two priors, on `log sigma_os` and
#'   `log sigma_pd` in that order, each
#'   `list(family = "student_t", nu = , location = , scale = )` or
#'   `list(family = "normal", mean = , sd = )`.
#' @param ker_effect_sd,kp_effect_sd Priors on the sds of origin effects on
#'   `k_er` and `k_p`, in the form of `rlr_effect_sd`; `NULL`: no such
#'   effect.
#' @param development_effect_sd Priors on the sds of development-year
#'   effects: a named list with any of `k_er`, `k_p`, `rlr` and `rrf`, each
#'   in the form of `rlr_effect_sd` (a parameter left out has no
#'   development effect); `NULL`: no development effect.
#' @returns A `compartmental_priors` list.
#' @seealso [compartmental()], [compartmental_prior_predictive()].
#' @export
#' @examples
#' p <- gesmann_morris_priors()
#' p$k_er
#' # Wider rate priors, a half-normal effect sd on RRF.
#' q <- compartmental_priors(k_er = c(median = 2, sd = 0.3), k_p = p$k_p, rlr = p$rlr,
#'                           rrf = p$rrf, rlr_effect_sd = p$rlr_effect_sd,
#'                           rrf_effect_sd = list(family = "normal", scale = 0.2),
#'                           lkj_eta = 2, log_sigma = p$log_sigma)
#' q$rrf_effect_sd
#' # Model 2's priors: effects on the rates and by development year too.
#' p2 <- gesmann_morris_2_priors()
#' p2$kp_effect_sd
#' p2$development_effect_sd$rlr
compartmental_priors <- function(k_er, k_p, rlr, rrf, rlr_effect_sd, rrf_effect_sd, lkj_eta,
                                 log_sigma, ker_effect_sd = NULL, kp_effect_sd = NULL,
                                 development_effect_sd = NULL) {
  positive <- function(x, arg) {
    if (!is.numeric(x) || length(x) != 2 || anyNA(x) || any(!is.finite(x)) || any(x <= 0)) {
      stop(sprintf("%s must be c(median = , sd = ), both finite and positive", arg), call. = FALSE)
    }
    c(median = x[[1]], sd = x[[2]])
  }
  family_of <- function(x, arg, forms) {
    if (!is.list(x) || !is.character(x$family) || length(x$family) != 1 ||
        !x$family %in% names(forms)) {
      stop(sprintf("%s must be %s", arg, paste(vapply(forms, `[[`, "", "text"), collapse = " or ")),
           call. = FALSE)
    }
    fields <- forms[[x$family]]$fields
    values <- lapply(fields, function(f) x[[f]])
    if (any(vapply(values, function(v) !is.numeric(v) || length(v) != 1 || is.na(v), TRUE))) {
      stop(sprintf("%s must be %s", arg, forms[[x$family]]$text), call. = FALSE)
    }
    c(list(family = x$family), stats::setNames(lapply(values, as.double), fields))
  }
  half <- list(
    student_t = list(fields = c("nu", "scale"),
                     text = 'list(family = "student_t", nu = , scale = )'),
    normal = list(fields = "scale", text = 'list(family = "normal", scale = )'))
  real <- list(
    student_t = list(fields = c("nu", "location", "scale"),
                     text = 'list(family = "student_t", nu = , location = , scale = )'),
    normal = list(fields = c("mean", "sd"), text = 'list(family = "normal", mean = , sd = )'))
  if (!is.list(log_sigma) || length(log_sigma) != 2) {
    stop("log_sigma must be a list of two priors: log sigma_os, then log sigma_pd", call. = FALSE)
  }
  optional <- function(x, arg) if (is.null(x)) NULL else family_of(x, arg, half)
  dev_names <- c("k_er", "k_p", "rlr", "rrf")
  dev <- NULL
  if (!is.null(development_effect_sd)) {
    if (!is.list(development_effect_sd) || !length(development_effect_sd) ||
        is.null(names(development_effect_sd)) ||
        any(!names(development_effect_sd) %in% dev_names) ||
        anyDuplicated(names(development_effect_sd))) {
      stop(paste0("development_effect_sd must be NULL or a named list with any of k_er, k_p, ",
                  "rlr and rrf, each a half prior"), call. = FALSE)
    }
    dev <- lapply(stats::setNames(dev_names, dev_names), function(n) {
      optional(development_effect_sd[[n]], paste0("development_effect_sd$", n))
    })
    dev <- dev[!vapply(dev, is.null, TRUE)]
    if (!length(dev)) dev <- NULL
  }
  structure(list(
    k_er = positive(k_er, "k_er"), k_p = positive(k_p, "k_p"), rlr = positive(rlr, "rlr"),
    rrf = positive(rrf, "rrf"),
    rlr_effect_sd = family_of(rlr_effect_sd, "rlr_effect_sd", half),
    rrf_effect_sd = family_of(rrf_effect_sd, "rrf_effect_sd", half),
    lkj_eta = single_number(lkj_eta, "lkj_eta"),
    log_sigma = list(family_of(log_sigma[[1]], "log_sigma[[1]]", real),
                     family_of(log_sigma[[2]], "log_sigma[[2]]", real)),
    ker_effect_sd = optional(ker_effect_sd, "ker_effect_sd"),
    kp_effect_sd = optional(kp_effect_sd, "kp_effect_sd"),
    development_effect_sd = dev
  ), class = "compartmental_priors")
}

#' @rdname compartmental_priors
#' @export
gesmann_morris_priors <- function() {
  cauchy <- list(family = "student_t", nu = 1, location = 0, scale = 1000)
  compartmental_priors(
    k_er = c(median = 3, sd = 0.1), k_p = c(median = 1, sd = 0.1),
    rlr = c(median = 0.7, sd = 0.2), rrf = c(median = 0.8, sd = 0.1),
    rlr_effect_sd = list(family = "student_t", nu = 10, scale = 0.2),
    rrf_effect_sd = list(family = "student_t", nu = 10, scale = 0.1),
    lkj_eta = 1, log_sigma = list(cauchy, cauchy))
}

#' @rdname compartmental_priors
#' @export
gesmann_morris_2_priors <- function() {
  half <- function(scale) list(family = "student_t", nu = 10, scale = scale)
  log_sigma <- list(family = "normal", mean = log(0.2), sd = 0.2)
  compartmental_priors(
    k_er = c(median = 3, sd = 0.1), k_p = c(median = 1, sd = 0.1),
    rlr = c(median = 0.7, sd = 0.2), rrf = c(median = 0.8, sd = 0.1),
    rlr_effect_sd = half(0.7), rrf_effect_sd = half(0.5), lkj_eta = 1,
    log_sigma = list(log_sigma, log_sigma), ker_effect_sd = half(0.3),
    kp_effect_sd = half(0.3),
    development_effect_sd = list(k_er = half(0.3), k_p = half(0.3), rlr = half(0.7),
                                 rrf = half(0.5)))
}

#' @rdname compartmental_priors
#' @export
compartmental_diffuse_priors <- function() {
  p <- gesmann_morris_priors()
  p$k_er <- c(median = 3, sd = 1)
  p$k_p <- c(median = 1, sd = 1)
  p$rlr <- c(median = 0.7, sd = 1)
  p$rrf <- c(median = 0.8, sd = 1)
  p
}

# The priors as the Rust side reads them: 31 numbers and 10 family names.
compartmental_prior_values <- function(priors, call) {
  if (!inherits(priors, "compartmental_priors")) {
    stop(errorCondition(paste0(
      "priors must be a compartmental_priors list; use gesmann_morris_priors() for the paper's ",
      "case study, or compartmental_priors()"), call = call))
  }
  half <- function(h) if (h$family == "student_t") c(h$nu, h$scale) else c(h$scale, NaN)
  real <- function(r) {
    if (r$family == "student_t") c(r$nu, r$location, r$scale) else c(r$mean, r$sd, NaN)
  }
  optional <- list(priors$ker_effect_sd, priors$kp_effect_sd,
                   priors$development_effect_sd$k_er, priors$development_effect_sd$k_p,
                   priors$development_effect_sd$rlr, priors$development_effect_sd$rrf)
  list(
    values = as.double(c(priors$k_er, priors$k_p, priors$rlr, priors$rrf,
                         half(priors$rlr_effect_sd), half(priors$rrf_effect_sd), priors$lkj_eta,
                         real(priors$log_sigma[[1]]), real(priors$log_sigma[[2]]),
                         unlist(lapply(optional, function(h) {
                           if (is.null(h)) c(NaN, NaN) else half(h)
                         })))),
    families = c(priors$rlr_effect_sd$family, priors$rrf_effect_sd$family,
                 priors$log_sigma[[1]]$family, priors$log_sigma[[2]]$family,
                 vapply(optional, function(h) if (is.null(h)) "none" else h$family, "")))
}

#' Gesmann and Morris' compartmental model
#'
#' Gesmann and Morris' (2020) hierarchical compartmental reserving model
#' with one outstanding compartment, their models 1 and 2, fitted to paid
#' and outstanding jointly with NUTS. Claims flow from exposure into outstanding
#' as they are reported, at rate `k_er`, and from outstanding into paid as
#' they settle, at rate `k_p`. For origin `i` with premium `P_i` and
#' development time `t` in years, with
#' `g(t) = (exp(-k_p t) - exp(-k_er t)) / (k_er - k_p)`,
#' `OS_i(t) = P_i RLR_i k_er g(t)` and
#' `PD_i(t) = P_i RLR_i RRF_i [(1 - exp(-k_p t)) - k_p g(t)]`, so `RLR_i` is
#' the reported loss ratio, `RRF_i` the reserve robustness factor (paid over
#' reported) and `RLR_i RRF_i` the ultimate loss ratio. `RLR` and `RRF`
#' vary by origin with correlated effects (LKJ prior on the correlation) on
#' the priors' `o` scale; the priors can add origin effects on the rates
#' and development-year effects on any of the four
#' ([compartmental_priors()]), each cell then taking its own parameters.
#' NUTS samples on a pilot run's dense scale, with the gradient from dual
#' numbers (`docs/design/reserving-compartmental.md`).
#'
#' Model 1 (the defaults) has normal outstanding and cumulative paid
#' amounts about these curves, each type with its own sigma. Model 2
#' (`compartmental_model_2()`, with [gesmann_morris_2_priors()]) has
#' log-normal outstanding and incremental paid loss ratios to premium;
#' every combination of `likelihood`, `scale` and `paid_response` is
#' built. Under `likelihood = "lognormal"` every response must be
#' positive, and under `paid_response = "incremental"` each paid cell needs
#' the paid at the age before; the fit stops with an error naming the cell
#' otherwise. `fitted = "paid_and_incurred"` fits paid and incurred, with incurred in place of
#' outstanding as the second response: the mean of an incurred cell is `RLR_i (OS(t) +
#' RRF_i PD(t))` times premium (or as a loss ratio), with the cumulative `PD` even
#' under `paid_response = "incremental"`, and `log_sigma_os` is the incurred sigma.
#' Give the incurred column as `incurred`, or an outstanding column as `outstanding`
#' and the incurred is outstanding plus paid where both are observed. The fit's
#' `outstanding` then holds the future incurred cells.
#'
#' `fitted = "paid_only"` and `fitted = "incurred_only"` fit one response
#' alone and need `rate_order = "ordered"` (an error under `"free"`): from
#' one response the means do not change under the rate swap below, and from
#' paid alone only `RLR x RRF` is identified, so the priors carry the split
#' of `RLR` and `RRF`. The model then has one sigma, `sigma_pd` or
#' `sigma_os`. Under `"paid_only"` the second column is not read
#' (`outstanding` and `incurred` may both be left out) and the fit's
#' `outstanding` is `NULL`. Under `"incurred_only"` the incurred is given as
#' for `"paid_and_incurred"` and the paid column supplies each origin's
#' latest paid only: the reserve is the expected paid at the last age less
#' the latest paid, and the future paid cells are expected values, without
#' noise, since no paid cell is fitted. Of the one-year views and the
#' backtest candidates only Python and Rust take these settings.
#' [compartmental_diffuse_priors()] is the starting point for `"paid_only"`.
#' Under `"incurred_only"` the incurred does not identify the payment rate
#' `k_p`, so its prior sets the paid run-off and the reserve at every width
#' (on company 337 the paper's narrow prior put the reserve 26% above the fit
#' to paid and outstanding): the fit refuses a `k_p` prior with a log-scale sd
#' above 0.5, so the diffuse preset is an error there, and you give a `k_p`
#' prior you believe, for example from the book's paid history or from a
#' paid-and-incurred fit of a similar book.
#'
#' `compartmental_model_2()` is `compartmental()` with model 2's
#' likelihood, scale and paid response, and a longer, finer sampler: four
#' chains of 2,000 warm-up and 8,000 kept draws with target acceptance
#' 0.999. With 87 parameters, effect sds whose posteriors pile up near 0
#' and a slowly mixing `k_p`, model 1's sampler left divergent transitions
#' or an R-hat above 1.01 on most seeds; this one passes every threshold
#' on 195 of 200 seeds on company 337. A fit takes about a minute.
#'
#' An origin with a premium and no observed cell (the papers' training
#' triangle has one) draws its effects from the population in each
#' simulation, and so does a development age with no observed cell. The
#' reserve is the paid at the square's last age less the
#' latest paid; the square runs for as many origin periods as the premium
#' column has origins, in development periods (40 quarterly ages for ten
#' annual origins). The development grain may be finer than the origin
#' grain (the triangle's own grains), and each cell's development time is
#' its age in years on every grain, so the rates are per year and an
#' incremental paid cell is the increment over one development period.
#' The coming year of `compartmental_one_year()` is the next twelve months of calendar
#' time, up to four quarterly cells per origin. One `seed`
#' replays a fit exactly: the chains and the simulations each take a seed
#' derived from it.
#'
#' The means are exactly invariant under swapping the two rates (with `RLR`
#' and `RRF` rescaled), so only the priors tell the two modes apart. Under
#' `rate_order = "free"` (the paper's priors) the fit warns when any
#' posterior draw has population rates with `k_er <= k_p`;
#' `rate_order = "ordered"` samples `k_er = k_p + exp(delta)`, the same
#' priors restricted to `k_er > k_p`. With effects on the rates, the fit's
#' `cell_rate_swaps` is the share of draws and observed cells with
#' `k_er <= k_p` (`NA` when the rates are shared).
#'
#' Fitting sub-annual data. Quarterly or monthly development cells are
#' allowed. What follows is from a study on simulated books (design note
#' decision 14, `knowledge/findings/compartmental-subannual.md`); no real
#' sub-annual triangle was available.
#'
#' * Rate priors: the rates are per year on every grain, and the paper's
#'   presets are kept as they are. Finer cells pull the preset towards the
#'   truth; a line whose first year runs much faster or slower than the
#'   preset's `k_er` of about 3 needs priors of its own.
#' * Development levels (model 2): `development_levels = "per_age"` or
#'   `"by_year"`, a choice to make with [bayes_loo()]. Where effects move by
#'   year, by-year levels agree with per-age ones on the reserve (0.10 sd apart
#'   on average in the study), win elpd in 30 of 30 quarterly books and on 10
#'   monthly books under a short sampler took 89 s against 126 s (rough times)
#'   with a worst R-hat of 1.07 against 1.62, though a median bulk ESS of 101
#'   against 114; where effects move within a year they lose 361 of elpd in 30
#'   of 30 books and widen the reserve's sd by 59%.
#' * Seasonality: there is no seasonal term. Model 1 reads a season as noise
#'   (the interval widens, by up to 54% in the sd for a 30% season, and the mean
#'   can sit nearly 1 sd off the outcome), and model 2's per-age levels do not
#'   absorb a season unless every origin starts in the same calendar quarter. A
#'   calendar-quarter factor is not built.
#' * Cumulative paid: the interval narrows as the cells get finer, right where
#'   the noise of the cells is independent and too narrow where it persists. In
#'   the study's world with persistent payment noise, at one persistence chosen
#'   by hand and fitted to no book (`PERSIST_PHI` 25, `PERSIST_RHO` 0.95; a
#'   smaller fall is expected with less, untested), the 90% interval covered
#'   88%, 70% and 56% at annual, quarterly and monthly cells and the RMSE rose
#'   from 1,623 to 2,033. A fit with cumulative paid on cells finer than a year
#'   therefore warns, asking you to check the residuals; it also warns when the
#'   fit is
#'   calibrated, since the data do not say which world they are in.
#'   `paid_response = "incremental"` keeps the interval but, in that world, ran
#'   1.3 to 2 times too wide, with a worse RMSE at quarterly and monthly grain
#'   and a failing Meyers' D at annual grain. Neither is chosen for you.
#' * Earned exposure: all of an origin's exposure starts at age 0, so
#'   sub-annual development of annual origins fits an exposure the model does
#'   not have; use quarterly origins where the data allow. On simulated books
#'   with earned premium annual origins failed Meyers' D at annual, quarterly
#'   and monthly development, and quarterly origins of the same books passed
#'   narrowly (17.8 against a critical 19.2, on a short sampler, with 3 books at
#'   the default sampler); that comparison also changes the number of origins
#'   and the effects' variance. A setting that spreads the exposure over the
#'   origin's period is not built.
#'
#' Failed MCMC diagnostics (R-hat above 1.01, bulk or tail ESS below 100
#' per chain, any divergent transition) and rate swaps do not fail the fit:
#' `compartmental()` raises one [warning()] listing them, and they stay in
#' the fit's `diagnostics`. With the defaults, 194 of 200 seeds on company
#' 337 passed every threshold for model 1, and with
#' `compartmental_model_2()`'s sampler 195 of 200 for model 2; each of the
#' others just missed one.
#'
#' Properties of the fit: `origins` (those of the premium column),
#' `premium`, `latest_paid` (0 for an origin with none),
#' `population_origins` (origins drawn from the population), `reserves` (a
#' [predictive_distribution] with dimension `origin`, laid out as
#' [odp_bootstrap()]'s), `paid` and `outstanding` (the future cells of the
#' square, dimensions `origin` and `age` in months, from the same
#' simulations), `ultimate_loss_ratio` (each origin's posterior mean
#' `RLR_i RRF_i`), `rate_swaps`, `cell_rate_swaps`, `diagnostics`,
#' `summary` (also `summary(fit)`), `draws` (a matrix of the posterior
#' draws: on the natural scale `k_er`, `k_p`, `RLR`, `RRF` (population
#' values, at a zero effect), `sigma_os`, `sigma_pd`, `RLR[o]` and
#' `RRF[o]` for each origin `o` with an observed cell, with origin effects
#' on the rates `k_er[o]` and `k_p[o]` too, and with development effects
#' `dev_ker[a]`, `dev_kp[a]`, `dev_RLR[a]` and `dev_RRF[a]` for each
#' development age `a` (months) with an observed cell, on the `o` scale;
#' then `b_ker`, `b_kp`, `b_RLR`, `b_RRF`, `tau_RLR`, `tau_RRF` (and
#' `tau_ker`, `tau_kp`), `rho` (and `tau_dev_ker`, `tau_dev_kp`,
#' `tau_dev_RLR`, `tau_dev_RRF`), `log_sigma_os` and `log_sigma_pd`, a name
#' in parentheses only when the priors have that effect), and `paid_table` and `outstanding_table` (one row per
#' future cell: `origin`, `development`, `mean`, `std_dev`, `q05`, `q50`
#' and `q95`). `as.data.frame()` has one row per origin with the `premium`,
#' `latest_paid`, the `mean` and `std_dev` of the posterior predictive
#' reserve and the `ultimate_loss_ratio`; [totals_frame()] has the totals.
#' [bayes_loo()] gives the PSIS-LOO of the observed cells, outstanding
#' first, with the full log density of each response, normal or log-normal
#' (with its `-log y` term), as brms' `log_lik`, on the response's scale
#' (compare it only with fits of the same responses), plus `n_outstanding`, `elpd_outstanding` and `elpd_paid`.
#'
#' Errors: if `fitted` is `"paid_only"` or `"incurred_only"` and
#' `rate_order` is not `"ordered"`; if a response is not positive
#' under the log-normal, or a paid cell has no paid at the age before
#' under incremental paid; if not exactly one of
#' `outstanding` and `incurred` is given (at most one under `"paid_only"`);
#' if a column is missing, the
#' triangle has several segments, or a premium is missing or not positive;
#' if a prior or sampler setting
#' is invalid; or if there are no more observed cells than parameters.
#'
#' @param triangle A cumulative [triangle] with one segment.
#' @param paid Name of the column of cumulative paid amounts.
#' @param premium Name of the column with each origin's premium (its latest
#'   value); the fit's origins are this column's.
#' @param priors A [compartmental_priors] list; required.
#' @param outstanding Name of a column of outstanding amounts.
#' @param incurred Name of a column of incurred amounts: outstanding is
#'   incurred less paid, cell by cell (the papers' outstanding on company
#'   337 is incurred with bulk and IBNR less paid). Give exactly one of
#'   `outstanding` and `incurred`, or neither under `fitted = "paid_only"`.
#' @param likelihood `"normal"` (model 1) or `"lognormal"` (model 2).
#' @param scale The response scale: `"amount"` (model 1) or `"loss_ratio"`,
#'   amounts over the origin's premium (model 2).
#' @param paid_response `"cumulative"` (model 1) or `"incremental"` (model
#'   2).
#' @param fitted `"paid_and_outstanding"`, `"paid_and_incurred"` (incurred
#'   replaces outstanding as the second response, as above), `"paid_only"` or
#'   `"incurred_only"` (one response alone, with `rate_order = "ordered"`).
#' @param rate_order `"free"` or `"ordered"`, as above.
#' @param development_levels The width of a development level, for priors with
#'   development effects (model 2): `"per_age"` (the default), one level for each age,
#'   or `"by_year"`, one for each development year (counted from the origin's start:
#'   ages 1 to 12 months, 13 to 24 and so on). Choose with [bayes_loo()]; see
#'   "Fitting sub-annual data" in [compartmental()]. The same fit at annual grain. An error for
#'   `"by_year"` with priors that have no development effects (model 1).
#' @param start Where the pilot run starts: `"data"`, a least-squares fit
#'   of the population curve (the prior centre if that fit fails, and under
#'   one response if its log posterior is below the prior centre's), or
#'   `"prior_centre"`.
#' @param chains,tune,draws NUTS chains, warm-up draws per chain and kept
#'   draws per chain.
#' @param n_sims Number of predictive simulations; positive.
#' @param seed Seed of the chains and of the simulations, a non-negative
#'   whole number.
#' @param target_accept Target mean acceptance rate (the paper's
#'   `adapt_delta`, 0.99).
#' @param max_depth Largest NUTS tree depth.
#' @param ptr A `CompartmentalFit` pointer; used internally.
#' @returns A `compartmental_fit` object.
#' @seealso [compartmental_priors()], [compartmental_prior_predictive()],
#'   [meyers()], [bayes_loo()].
#' @export
#' @examples
#' long <- data.frame(year = rep(1988:1992, 5:1),
#'                    age = unlist(lapply(5:1, function(k) 12 * seq_len(k))),
#'                    paid = c(9.6, 22.8, 33.3, 40.3, 45.1, 7.9, 19.5, 29.6, 36.8,
#'                             8.7, 24.3, 35.4, 13.3, 33.0, 11.4),
#'                    incurred = c(62.7, 64.0, 65.6, 65.3, 62.3, 62.1, 56.7, 56.6, 56.8,
#'                                 64.0, 61.5, 63.2, 73.9, 75.1, 77.1),
#'                    premium = rep(c(104.4, 88.9, 86.0, 99.3, 104.9), 5:1))
#' tri <- triangle(long, "year", "age", c("paid", "incurred", "premium"))
#' # Check the priors first: the mean paid of 1988 at 60 months over its premium.
#' paths <- compartmental_prior_predictive(tri, "premium", gesmann_morris_priors(),
#'                                         n_sims = 1000)
#' quantile(marginal(paths$paid, list(origin = "1988", age = 60)), c(0.05, 0.95)) / 104.4
#' # Short chains may miss a diagnostic threshold.
#' fit <- suppressWarnings(compartmental(tri, "paid", "premium", gesmann_morris_priors(),
#'                                       incurred = "incurred", chains = 2, tune = 150,
#'                                       draws = 150, target_accept = 0.9, n_sims = 1000))
#' head(fit@summary)
#' as.data.frame(fit)
#' # Model 2 has more parameters than this triangle has cells, so it needs a
#' # larger one: nine made-up years with an expected loss ratio of 0.7. Short
#' # chains for the example (the defaults take about a minute on company 337).
#' cells <- expand.grid(age = 12 * 1:9, year = 1988:1996)
#' cells <- cells[cells$year * 12 + cells$age <= 1997 * 12, ]
#' cells$premium <- 100 + 4 * (cells$year - 1988)
#' level <- 0.7 * (1 + 0.05 * sin(3 * cells$year))
#' cells$paid <- cells$premium * level * (1 - exp(-cells$age / 30))
#' cells$incurred <- cells$premium * level * (1 - 0.4 * exp(-cells$age / 15))
#' tri9 <- triangle(cells, "year", "age", c("paid", "incurred", "premium"))
#' fit2 <- suppressWarnings(compartmental_model_2(tri9, "paid", "premium",
#'                                                gesmann_morris_2_priors(),
#'                                                incurred = "incurred", chains = 2,
#'                                                tune = 100, draws = 100,
#'                                                target_accept = 0.8, max_depth = 6,
#'                                                n_sims = 500))
#' fit2@cell_rate_swaps
#' as.data.frame(fit2)
compartmental_fit <- S7::new_class(
  "compartmental_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("CompartmentalFit"),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    premium = S7::new_property(S7::class_double, getter = function(self) self@ptr$premium()),
    latest_paid = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$latest_paid()
    }),
    population_origins = S7::new_property(S7::class_character, getter = function(self) {
      self@ptr$population_origins()
    }),
    reserves = predictive_distribution,
    paid = predictive_distribution,
    outstanding = NULL | predictive_distribution,
    ultimate_loss_ratio = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$ultimate_loss_ratio()
    }),
    rate_swaps = S7::new_property(S7::class_integer, getter = function(self) {
      as.integer(self@ptr$rate_swaps())
    }),
    cell_rate_swaps = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$cell_rate_swaps()
    }),
    diagnostics = S7::new_property(S7::class_list, getter = function(self) {
      self@ptr$diagnostics()
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- self@ptr$parameter_names()
      matrix(self@ptr$draws(), ncol = length(nm), byrow = TRUE, dimnames = list(NULL, nm))
    }),
    paid_table = S7::new_property(S7::class_any, getter = function(self) {
      fit_table_frame(reserving_result(self@ptr$paid_table(), call = NULL))
    }),
    outstanding_table = S7::new_property(S7::class_any, getter = function(self) {
      fit_table_frame(reserving_result(self@ptr$outstanding_table(), call = NULL))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   paid = predictive_distribution(ptr = ptr$paid()),
                   outstanding = compartmental_outstanding_cells(ptr))
  }
)

# A fit's future outstanding cells, or NULL for a fit of paid alone.
compartmental_outstanding_cells <- function(ptr) {
  cells <- ptr$outstanding()
  if (is.null(cells)) NULL else predictive_distribution(ptr = cells)
}

# The settings and run of compartmental() and compartmental_prior_predictive().
compartmental_run <- function(chains, tune, draws, n_sims, seed, target_accept, max_depth) {
  c(single_number(chains, "chains"), single_number(tune, "tune"), single_number(draws, "draws"),
    single_number(n_sims, "n_sims"), single_number(seed, "seed"),
    single_number(target_accept, "target_accept"), single_number(max_depth, "max_depth"))
}

#' @rdname compartmental_fit
#' @export
compartmental <- function(triangle, paid, premium, priors, outstanding = NULL, incurred = NULL,
                          likelihood = c("normal", "lognormal"),
                          scale = c("amount", "loss_ratio"),
                          paid_response = c("cumulative", "incremental"),
                          fitted = c("paid_and_outstanding", "paid_and_incurred", "paid_only",
                                     "incurred_only"),
                          rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"), start = c("data", "prior_centre"),
                          chains = 4, tune = 1000, draws = 2000, n_sims = 10000, seed = 0,
                          target_accept = 0.99, max_depth = 10) {
  call <- sys.call()
  fitted <- match.arg(fitted)
  inputs <- compartmental_inputs(triangle, paid, premium, priors, outstanding, incurred, call,
                                 fitted)
  settings <- c(match.arg(likelihood), match.arg(scale), match.arg(paid_response),
                fitted, match.arg(rate_order), match.arg(development_levels), match.arg(start))
  ptr <- reserving_result(triangle@ptr$compartmental(
    paid, inputs$os, inputs$from, premium, inputs$p$values, inputs$p$families,
    settings, compartmental_run(chains, tune, draws, n_sims, seed, target_accept, max_depth)),
    call = call)
  fit <- compartmental_fit(ptr = ptr)
  compartmental_warnings("compartmental", fit@diagnostics$warnings)
  fit
}

# A fit's warnings. The warning of cumulative paid on cells finer than a year
# fires on healthy fits too, so it comes apart from the failed diagnostics,
# whether as an entry of its own or inside a segment's joined entry. `labels`
# name the segments.
compartmental_warnings <- function(fn, warnings, labels = "") {
  note <- "cumulative paid is fitted on .*?\\(decision 14\\)"
  labels <- rep_len(labels, length(warnings))
  notes <- regmatches(warnings, regexpr(note, warnings, perl = TRUE))
  noted <- grepl(note, warnings, perl = TRUE)
  failed <- sub("^; ", "", gsub(paste0("(; )?", note), "", warnings, perl = TRUE))
  if (any(failed != "")) {
    warning(fn, ": the MCMC diagnostics failed; check them before relying on the fit: ",
            paste0(labels[failed != ""], failed[failed != ""], collapse = "; "), call. = FALSE)
  }
  if (length(notes)) {
    warning(fn, ": ", paste0(labels[noted], notes, collapse = "; "), call. = FALSE)
  }
}

# The checked inputs shared by compartmental() and compartmental_candidate():
# the priors' wire form, the outstanding or incurred column, and which it is.
# Under fitted = "paid_only" the column is not read, so neither may be given.
compartmental_inputs <- function(triangle, paid, premium, priors, outstanding, incurred, call,
                                 fitted = "paid_and_outstanding") {
  check_triangle(triangle)
  for (arg in c("paid", "premium")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  if (missing(priors)) {
    stop(paste0("priors are required: use gesmann_morris_priors() for the paper's case study, ",
                "or compartmental_priors(), and check them with compartmental_prior_predictive()"),
         call. = FALSE)
  }
  p <- compartmental_prior_values(priors, call)
  os <- compartmental_second_column(outstanding, incurred, fitted)
  list(p = p, os = os, from = if (is.null(incurred)) "column" else "incurred")
}

# The outstanding or incurred column: exactly one of them, or at most one
# under fitted = "paid_only", which does not read it ("" when neither).
compartmental_second_column <- function(outstanding, incurred, fitted) {
  if (fitted == "paid_only" && is.null(outstanding) && is.null(incurred)) {
    return("")
  }
  if (is.null(outstanding) == is.null(incurred)) {
    stop(paste0("give exactly one of outstanding (a column of outstanding amounts) and ",
                "incurred (a column of incurred amounts); under fitted = \"paid_only\" ",
                "neither is needed"), call. = FALSE)
  }
  os <- if (is.null(incurred)) outstanding else incurred
  if (!is.character(os) || length(os) != 1 || is.na(os)) {
    stop(sprintf("%s must be the name of a column",
                 if (is.null(incurred)) "outstanding" else "incurred"), call. = FALSE)
  }
  os
}

#' @rdname compartmental_fit
#' @export
compartmental_model_2 <- function(triangle, paid, premium, priors, outstanding = NULL,
                                  incurred = NULL, rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"),
                                  start = c("data", "prior_centre"), chains = 4, tune = 2000,
                                  draws = 8000, n_sims = 10000, seed = 0, target_accept = 0.999,
                                  max_depth = 10) {
  if (missing(priors)) {
    stop(paste0("priors are required: use gesmann_morris_2_priors() for the paper's model 2, ",
                "or compartmental_priors(), and check them with compartmental_prior_predictive()"),
         call. = FALSE)
  }
  compartmental(triangle, paid, premium, priors, outstanding = outstanding, incurred = incurred,
                likelihood = "lognormal", scale = "loss_ratio", paid_response = "incremental",
                rate_order = match.arg(rate_order),
                development_levels = match.arg(development_levels), start = match.arg(start), chains = chains,
                tune = tune, draws = draws, n_sims = n_sims, seed = seed,
                target_accept = target_accept, max_depth = max_depth)
}

#' Gesmann and Morris' compartmental model over segments
#'
#' [compartmental()] fitted to every segment of a triangle, each segment
#' with its own posterior (the same model and settings, sampled
#' independently) and its premium from its own `premium` column as
#' [compartmental()] reads it, into joint posterior predictive
#' distributions of the reserves and of the future paid and outstanding
#' cells, the segments depending on each other as `dependence` says.
#' Segment `k` (in index order) takes seeds derived from `seed` and `k` for
#' its chains and its simulations, so independent segments share no random
#' numbers, and a segment's draws differ from [compartmental()] of that
#' segment alone. Under `dependence = "rank_correlation"` each segment's
#' reserves, future paid cells and future outstanding cells are reordered
#' together (one Iman-Conover reorder, ranked on the segments' total
#' reserves), so every simulation's reserve is still its paid at the
#' square's last age less the latest paid. Failed MCMC diagnostics and rate
#' swaps raise one [warning()] listing every segment's messages, each
#' prefixed with its segment's label.
#'
#' Properties of the fit: `origins`, `premium` and `latest_paid` (each
#' segment's origins in turn), `reserves`, `paid` and `outstanding`
#' ([predictive_distribution]s with the triangle's keys first among their
#' dimensions, so `aggregate(fit@reserves, keep = "lob")` keeps the
#' dependence between segments), `rate_swaps` (one count per segment) and
#' `diagnostics` (a data.frame with one row per segment: the key columns,
#' `max_rhat`, `min_ess_bulk`, `min_ess_tail`, `divergences` and
#' `warnings`, the segment's messages joined by `"; "`). `summary`, `draws`,
#' [bayes_loo()] and `paid_table` and `outstanding_table` (one row per
#' segment and future cell) are those of [compartmental_fit] and need a
#' single-segment fit for the first three: with several segments use
#' [segment()]. `as.data.frame()`, [totals_frame()] and [segment()] work as
#' for [compartmental()]. The one-year view of several segments is
#' [compartmental_one_year_segments()].
#'
#' Errors: as [compartmental()] for any segment (the message names the
#' segment); `dependence = "synchronized"`, before any sampling, since a
#' posterior has no residuals to share; or a `spearman` matrix that does not
#' fit the segments.
#'
#' @inheritParams compartmental_fit
#' @param triangle A cumulative [triangle] with any number of segments.
#' @param dependence How the segments depend on each other:
#'   `"independent"`, each segment's own posterior and simulations; or
#'   `"rank_correlation"`, the segments' simulations reordered as whole rows
#'   to the Spearman matrix `spearman`. `"synchronized"` is accepted as
#'   [odp_bootstrap()] takes it, and is an error here.
#' @param spearman With `dependence = "rank_correlation"` only: Spearman's
#'   rho between the segments' total reserves, as [odp_bootstrap()]'s.
#' @param ptr A `CompartmentalFits` pointer; used internally.
#' @returns A `compartmental_fits` object.
#' @seealso [compartmental()], [meyers_segments()].
#' @export
#' @examples
#' one <- data.frame(year = rep(1988:1992, 5:1),
#'                   age = unlist(lapply(5:1, function(k) 12 * seq_len(k))),
#'                   paid = c(9.6, 22.8, 33.3, 40.3, 45.1, 7.9, 19.5, 29.6, 36.8,
#'                            8.7, 24.3, 35.4, 13.3, 33.0, 11.4),
#'                   incurred = c(62.7, 64.0, 65.6, 65.3, 62.3, 62.1, 56.7, 56.6, 56.8,
#'                                64.0, 61.5, 63.2, 73.9, 75.1, 77.1),
#'                   premium = rep(c(104.4, 88.9, 86.0, 99.3, 104.9), 5:1))
#' two <- one
#' two[c("paid", "incurred", "premium")] <- 2 * two[c("paid", "incurred", "premium")]
#' long <- rbind(cbind(lob = "auto", one), cbind(lob = "home", two))
#' tri <- triangle(long, "year", "age", c("paid", "incurred", "premium"), keys = "lob")
#' # Short chains may miss a diagnostic threshold.
#' fits <- suppressWarnings(compartmental_segments(tri, "paid", "premium",
#'                                                 gesmann_morris_priors(),
#'                                                 incurred = "incurred", chains = 2,
#'                                                 tune = 150, draws = 150,
#'                                                 target_accept = 0.9, n_sims = 500))
#' fits@reserves@keys
#' fits@diagnostics
#' segment(fits, lob = "home")@premium
compartmental_fits <- S7::new_class(
  "compartmental_fits",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("CompartmentalFits"),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    premium = S7::new_property(S7::class_double, getter = function(self) self@ptr$premium()),
    latest_paid = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$latest_paid()
    }),
    reserves = predictive_distribution,
    paid = predictive_distribution,
    outstanding = NULL | predictive_distribution,
    rate_swaps = S7::new_property(S7::class_integer, getter = function(self) {
      as.integer(self@ptr$rate_swaps())
    }),
    diagnostics = S7::new_property(S7::class_data.frame, getter = function(self) {
      d <- self@ptr$diagnostics_table()
      out <- fit_table_frame(d$table)
      out$divergences <- as.integer(out$divergences)
      out$warnings <- d$warnings
      out
    }),
    summary = S7::new_property(S7::class_any, getter = function(self) {
      as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
    }),
    draws = S7::new_property(S7::class_any, getter = function(self) {
      nm <- reserving_result(self@ptr$parameter_names(), call = NULL)
      matrix(reserving_result(self@ptr$draws(), call = NULL), ncol = length(nm), byrow = TRUE,
             dimnames = list(NULL, nm))
    }),
    paid_table = S7::new_property(S7::class_any, getter = function(self) {
      fit_table_frame(reserving_result(self@ptr$paid_table(), call = NULL))
    }),
    outstanding_table = S7::new_property(S7::class_any, getter = function(self) {
      fit_table_frame(reserving_result(self@ptr$outstanding_table(), call = NULL))
    })
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   reserves = predictive_distribution(ptr = ptr$reserves()),
                   paid = predictive_distribution(ptr = ptr$paid()),
                   outstanding = compartmental_outstanding_cells(ptr))
  }
)

#' @rdname compartmental_fits
#' @export
compartmental_segments <- function(triangle, paid, premium, priors, outstanding = NULL,
                                   incurred = NULL, likelihood = c("normal", "lognormal"),
                                   scale = c("amount", "loss_ratio"),
                                   paid_response = c("cumulative", "incremental"),
                                   fitted = c("paid_and_outstanding", "paid_and_incurred",
                                              "paid_only", "incurred_only"),
                                   rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"),
                                   start = c("data", "prior_centre"), chains = 4, tune = 1000,
                                   draws = 2000, n_sims = 10000, seed = 0, target_accept = 0.99,
                                   max_depth = 10,
                                   dependence = c("independent", "rank_correlation",
                                                  "synchronized"),
                                   spearman = NULL) {
  call <- sys.call()
  check_triangle(triangle)
  for (arg in c("paid", "premium")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  if (missing(priors)) {
    stop(paste0("priors are required: use gesmann_morris_priors() for the paper's case study, ",
                "or compartmental_priors(), and check them with compartmental_prior_predictive()"),
         call. = FALSE)
  }
  p <- compartmental_prior_values(priors, call)
  fitted <- match.arg(fitted)
  os <- compartmental_second_column(outstanding, incurred, fitted)
  settings <- c(match.arg(likelihood), match.arg(scale), match.arg(paid_response),
                fitted, match.arg(rate_order), match.arg(development_levels), match.arg(start))
  dependence <- match.arg(dependence)
  ptr <- reserving_result(triangle@ptr$compartmental_segments(
    paid, os, if (is.null(incurred)) "column" else "incurred", premium, p$values, p$families,
    settings, compartmental_run(chains, tune, draws, n_sims, seed, target_accept, max_depth),
    dependence, spearman_arg(spearman)), call = call)
  fit <- compartmental_fits(ptr = ptr)
  d <- fit@diagnostics
  keys <- setdiff(names(d), c("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                              "warnings"))
  labels <- if (length(keys)) {
    paste0(do.call(paste, c(unname(as.list(d[, keys, drop = FALSE])), sep = " / ")), ": ")
  } else {
    ""
  }
  compartmental_warnings("compartmental_segments", d$warnings, labels)
  fit
}

#' Prior predictive check of the compartmental model
#'
#' Paths of the mean outstanding and cumulative paid of each origin of the
#' premium column at each age of the square, drawn from the priors alone
#' (Gesmann and Morris 2020, sec. 3.4): a check of a prior set before
#' [compartmental()] fits it. Each simulation draws the intercepts, the
#' effect sds, the correlation and each origin's effects. The paths are
#' means, without the likelihood's noise, which under the preset's
#' effectively flat prior on `log sigma` would swamp them. With
#' development effects in the priors, each simulation also draws each
#' development level's effects, as the fit has them (shared by the origins:
#' each age its own under `development_levels = "per_age"`, the ages of a
#' development year one under `"by_year"`), and with effects by cell and
#' `paid_response = "incremental"` the cumulative paid path is the sum of
#' the cells' mean increments. Under `rate_order = "ordered"` the rates are
#' drawn from their priors restricted to `k_er > k_p`. The seed is derived from `seed`, as the fit's
#' simulations' is.
#'
#' Errors: if a prior setting is invalid, `n_sims` is 0, or the premium column
#' is missing or not positive.
#'
#' @inheritParams compartmental_fit
#' @param n_sims Number of paths; positive.
#' @param paid_response `"cumulative"` or `"incremental"`, as in the fit to
#'   be checked; it matters only with effects by cell.
#' @param development_levels `"per_age"` or `"by_year"`, as in the fit to be
#'   checked; it matters only with development effects in the priors.
#' @returns A list of two [predictive_distribution]s, `outstanding` and
#'   `paid`, each with dimensions `origin` and `age` (months).
#' @seealso [compartmental()], [gesmann_morris_priors()],
#'   [gesmann_morris_2_priors()].
#' @export
#' @examples
#' long <- data.frame(year = rep(1988:1990, 3:1), age = c(12, 24, 36, 12, 24, 12),
#'                    premium = rep(c(104.4, 88.9, 86.0), 3:1))
#' tri <- triangle(long, "year", "age", "premium")
#' paths <- compartmental_prior_predictive(tri, "premium", gesmann_morris_priors(),
#'                                         n_sims = 1000)
#' # The mean paid of 1988 at 36 months over its premium, as the preset implies.
#' quantile(marginal(paths$paid, list(origin = "1988", age = 36)), c(0.05, 0.5, 0.95)) / 104.4
compartmental_prior_predictive <- function(triangle, premium, priors,
                                           rate_order = c("free", "ordered"), n_sims = 1000,
                                           seed = 0,
                                           paid_response = c("cumulative", "incremental"),
                                           development_levels = c("per_age", "by_year")) {
  call <- sys.call()
  check_triangle(triangle)
  if (!is.character(premium) || length(premium) != 1 || is.na(premium)) {
    stop("premium must be the name of a column", call. = FALSE)
  }
  if (missing(priors)) {
    stop("priors are required: use gesmann_morris_priors() for the paper's case study",
         call. = FALSE)
  }
  p <- compartmental_prior_values(priors, call)
  settings <- c("normal", "amount", match.arg(paid_response), "paid_and_outstanding",
                match.arg(rate_order), match.arg(development_levels), "data")
  out <- reserving_result(triangle@ptr$compartmental_prior_predictive(
    premium, p$values, p$families, settings,
    compartmental_run(4, 1000, 2000, n_sims, seed, 0.99, 10)), call = call)
  list(outstanding = predictive_distribution(ptr = out$outstanding),
       paid = predictive_distribution(ptr = out$paid))
}

S7::method(as.data.frame, compartmental_fit) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}

#' One-year view of the compartmental model
#'
#' The claims development result over the coming year of Gesmann and
#' Morris' compartmental model ([compartmental()]), by Pareto smoothed
#' importance sampling of its posterior (decision 20 of
#' `docs/design/reserving-bayes.md`). The posterior and the lifetime
#' reserves are [compartmental()]'s for the same settings. Each simulation
#' picks a posterior draw, draws the paid and outstanding of the cells
#' valued in the next twelve months from it (every origin's next diagonal),
#' reweights every posterior draw by the likelihood of those cells, and
#' smooths the weights (one Pareto k per simulation). Origin `w`'s claims
#' development result is the expected paid to the square's last age given
#' the observed cells, less the year's paid and the same expectation given
#' the year too; its mean is about zero. An origin with no observed cell
#' (1997 on the papers' triangle) and, with development effects (model 2),
#' an age with none take their effects as part of each posterior draw, so
#' the year's cells update them.
#'
#' A simulation whose k is above `k_threshold` is flagged and handled as
#' `refit` says (as [bayes_odp_one_year()]). On company 337 about four in
#' five of model 1's simulations are flagged and all of model 2's; for
#' model 1 moment matching rescues about nineteen in twenty of them, for
#' model 2 none, and a refit takes as long as a fit (for model 2 about
#' 31 s of wall time with 8 running side by side). So by default
#' (`refit = NULL`, the user's decisions of 2026-10-16 and 2026-10-21)
#' model 1 moment-matches its flagged simulations and refits with NUTS only
#' those whose k stays above the threshold, and a model with development
#' effects (model 2) refits them with the light refit (`light_refit`): a
#' warm-started NUTS run of 4 chains, 150 warm-up and 250 kept draws,
#' within about 0.03 sd of the total claims development result of a full
#' refit, at about 20 times the run time of reweighting only (about 30
#' minutes for the default 2,000 simulations on company 337).
#' `light_refit = FALSE` turns it off: model 2 then reweights its flagged
#' simulations only, which is approximate (about 0.4 sd off a refit per
#' simulation) and warns so (`approximate`). An explicit `refit` is used as
#' it is, with the fit's own sampler unless `light_refit` is given, and
#' `max_refits` a budget. The view runs `one_year_sims` simulations, by
#' default `n_sims` capped at 2,000. `compartmental_model_2_one_year()` takes model
#' 2's settings, as [compartmental_model_2()].
#'
#' Failed MCMC diagnostics of the fit raise one [warning()] listing them,
#' refits that failed theirs raise another, simulations left unrefitted by
#' `max_refits` another, and a view that reweights only (model 2 with
#' `light_refit = FALSE`) and is approximate another.
#'
#' Properties of a `compartmental_one_year_fit`: `fit` (the
#' [compartmental_fit]), `origins` (the premium column's), per origin
#' `latest_paid`, `opening_ultimate` and `opening_reserve` (the posterior
#' mean reserve on the observed triangle); `cdr`, a
#' [predictive_distribution] of the claims development result with
#' dimension `origin` (a negative value is an adverse development);
#' `pareto_k`, `refitted`, `moment_matched` and `unrefitted` (1-based),
#' `refit_warnings`, `k_threshold` and `flagged_share`, as a
#' [bayes_one_year_fit]'s; `approximate`, why the view is approximate
#' (`NULL` unless the model's default reweighted only). `as.data.frame()` has one row per origin:
#' `origin`, `premium`, `latest_paid`, `opening_ultimate`,
#' `opening_reserve`, and the `cdr_mean` and `cdr_std_dev` of the claims
#' development result; [totals_frame()] their totals and the
#' `flagged_share`.
#'
#' `compartmental_one_year_segments()` is the view of every segment of a
#' triangle, each segment as `compartmental_one_year()` views it (its own
#' premium column and outstanding cells, the same defaults, `max_refits` a
#' budget of each segment) on the seeds of [compartmental_segments()]: a
#' segment's simulations differ from `compartmental_one_year()` of that
#' segment alone. The segments' claims development results are joined by
#' row as `dependence` says, `"independent"` as drawn or `"rank_correlation"`
#' by Iman-Conover on their totals. A `compartmental_one_year_fits` has
#' `origins`, `premium`, `latest_paid`, `opening_ultimate` and
#' `opening_reserve` (each segment's origins in turn), `cdr` (a
#' [predictive_distribution] with the triangle's keys first among its
#' dimensions), `approximate`, `k_threshold`, `diagnostics` (a data.frame
#' with one row per segment, as [compartmental_fits]'s), and for a
#' single-segment fit `pareto_k`, `refitted`, `moment_matched`,
#' `unrefitted`, `refit_warnings`, `flagged_share`, `summary` and `draws`;
#' with several segments use [segment()] or [totals_frame()], which has the
#' flagged shares. Failed diagnostics, refits and an approximate view
#' each raise one [warning()], the first two naming the segments.
#'
#' Errors: as [compartmental()]; a `k_threshold` that is `NaN`;
#' `dependence = "synchronized"`, or a `spearman` matrix that does not fit
#' the segments, before any sampling.
#'
#' This is Python's `Compartmental.one_year()`, which returns a
#' `CompartmentalOneYearFit`, and `Compartmental.one_year_segments()`, which
#' returns a `CompartmentalOneYearFits`.
#'
#' @inheritParams compartmental_fit
#' @inheritParams bayes_one_year_fit
#' @param refit What happens to a flagged simulation, as in
#'   [bayes_odp_one_year()], or `NULL` (the default) for the model's own:
#'   `"moment_match_then_refit"` without development effects (model 1),
#'   `"refit_flagged"` with the light refit with them (model 2;
#'   `light_refit = FALSE` makes it `"reweight_only"`, with a warning).
#' @param one_year_sims The number of one-year simulations, or `NULL` (the
#'   default) for `n_sims` capped at 2,000. The lifetime reserves keep
#'   `n_sims`. A smaller count gives the first simulations of a larger one.
#' @param light_refit The sampler of the refits: a shorter, warm-started NUTS
#'   run instead of the fit's own. `NULL` (the default) is the model's own:
#'   the light refit for model 2 when `refit` is `NULL`, the fit's own
#'   sampler otherwise. `TRUE` takes 4 chains of 150 warm-up and 250 kept
#'   draws, `c(chains, tune, draws)` its own. `FALSE` turns model 2's default
#'   off: with `refit = NULL` the view reweights only and is approximate,
#'   with a warning. Each refit scales its sampler by the opening posterior
#'   and starts there, with no pilot run. On company 337 it comes within
#'   about 0.03 sd of the total claims development result of a full refit of
#'   model 2. A refit warns when its closing reserve has R-hat above 1.05,
#'   fewer than 100 effective draws or a divergence.
#' @param ptr A `CompartmentalOneYearFit` or `CompartmentalOneYearFits` pointer;
#'   used internally.
#' @returns A `compartmental_one_year_fit` object, or for
#'   `compartmental_one_year_segments()` a `compartmental_one_year_fits`.
#' @seealso [compartmental()], [bayes_odp_one_year()], [meyers_one_year()].
#' @export
#' @examples
#' long <- data.frame(year = rep(1988:1992, 5:1),
#'                    age = unlist(lapply(5:1, function(k) 12 * seq_len(k))),
#'                    paid = c(9.6, 22.8, 33.3, 40.3, 45.1, 7.9, 19.5, 29.6, 36.8,
#'                             8.7, 24.3, 35.4, 13.3, 33.0, 11.4),
#'                    incurred = c(62.7, 64.0, 65.6, 65.3, 62.3, 62.1, 56.7, 56.6, 56.8,
#'                                 64.0, 61.5, 63.2, 73.9, 75.1, 77.1),
#'                    premium = rep(c(104.4, 88.9, 86.0, 99.3, 104.9), 5:1))
#' tri <- triangle(long, "year", "age", c("paid", "incurred", "premium"))
#' # Short chains, and reweighting only, for the example.
#' view <- suppressWarnings(compartmental_one_year(
#'   tri, "paid", "premium", gesmann_morris_priors(), incurred = "incurred", chains = 2,
#'   tune = 150, draws = 150, target_accept = 0.9, n_sims = 500, refit = "reweight_only"))
#' view@flagged_share
#' # The one-year view is narrower than the lifetime view.
#' c(one_year = sqrt(variance(view@cdr)), lifetime = sqrt(variance(view@fit@reserves)))
#' as.data.frame(view)
compartmental_one_year_fit <- S7::new_class(
  "compartmental_one_year_fit",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(f(self@ptr), self@ptr$origins())
      })
    }
    list(
      ptr = S7::new_S3_class("CompartmentalOneYearFit"),
      fit = compartmental_fit,
      origins = S7::new_property(S7::class_character, getter = function(self) {
        self@ptr$origins()
      }),
      latest_paid = by_origin(function(p) p$latest_paid()),
      opening_ultimate = by_origin(function(p) p$opening_ultimate()),
      opening_reserve = by_origin(function(p) p$opening_reserve()),
      cdr = predictive_distribution,
      pareto_k = S7::new_property(S7::class_double, getter = function(self) self@ptr$pareto_k()),
      refitted = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$refitted())
      }),
      moment_matched = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$moment_matched())
      }),
      unrefitted = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$unrefitted())
      }),
      refit_warnings = S7::new_property(S7::class_integer, getter = function(self) {
        as.integer(self@ptr$refit_warnings())
      }),
      k_threshold = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$k_threshold()
      }),
      flagged_share = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$flagged_share()
      }),
      approximate = S7::new_property(NULL | S7::class_character, getter = function(self) {
        a <- self@ptr$approximate()
        if (length(a)) a else NULL
      })
    )
  }),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr, fit = compartmental_fit(ptr = ptr$fit()),
                   cdr = predictive_distribution(ptr = ptr$cdr()))
  }
)

#' @rdname compartmental_one_year_fit
#' @export
compartmental_one_year <- function(triangle, paid, premium, priors, outstanding = NULL,
                                   incurred = NULL, likelihood = c("normal", "lognormal"),
                                   scale = c("amount", "loss_ratio"),
                                   paid_response = c("cumulative", "incremental"),
                                   rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"),
                                   start = c("data", "prior_centre"), chains = 4, tune = 1000,
                                   draws = 2000, n_sims = 10000, seed = 0,
                                   target_accept = 0.99, max_depth = 10, k_threshold = 0.7,
                                   refit = NULL, max_refits = NULL, one_year_sims = NULL,
                                   light_refit = NULL) {
  call <- sys.call()
  check_triangle(triangle)
  for (arg in c("paid", "premium")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  if (missing(priors)) {
    stop(paste0("priors are required: use gesmann_morris_priors() for the paper's case study, ",
                "or compartmental_priors(), and check them with compartmental_prior_predictive()"),
         call. = FALSE)
  }
  p <- compartmental_prior_values(priors, call)
  if (is.null(outstanding) == is.null(incurred)) {
    stop(paste0("give exactly one of outstanding (a column of outstanding amounts) and ",
                "incurred (a column of incurred amounts)"), call. = FALSE)
  }
  os <- if (is.null(incurred)) outstanding else incurred
  if (!is.character(os) || length(os) != 1 || is.na(os)) {
    stop(sprintf("%s must be the name of a column",
                 if (is.null(incurred)) "outstanding" else "incurred"), call. = FALSE)
  }
  settings <- c(match.arg(likelihood), match.arg(scale), match.arg(paid_response),
                "paid_and_outstanding", match.arg(rate_order), match.arg(development_levels),
                match.arg(start))
  if (!is.null(refit)) {
    refit <- match.arg(refit, c("moment_match_then_refit", "refit_flagged", "reweight_only",
                                "refit_all"))
  }
  ptr <- reserving_result(triangle@ptr$compartmental_one_year(
    paid, os, if (is.null(incurred)) "column" else "incurred", premium, p$values, p$families,
    settings, compartmental_run(chains, tune, draws, n_sims, seed, target_accept, max_depth),
    single_number(k_threshold, "k_threshold"), refit, max_refits_arg(max_refits),
    optional_number(one_year_sims, "one_year_sims"), light_refit_arg(light_refit)),
    call = call)
  view <- compartmental_one_year_fit(ptr = ptr)
  compartmental_warnings("compartmental_one_year", view@fit@diagnostics$warnings)
  warn_refits("compartmental_one_year", "", length(view@refitted), view@refit_warnings,
              length(view@unrefitted))
  if (!is.null(view@approximate)) {
    warning("compartmental_one_year: ", view@approximate, call. = FALSE)
  }
  view
}

#' @rdname compartmental_one_year_fit
#' @export
compartmental_model_2_one_year <- function(triangle, paid, premium, priors, outstanding = NULL,
                                           incurred = NULL, rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"),
                                           start = c("data", "prior_centre"), chains = 4,
                                           tune = 2000, draws = 8000, n_sims = 10000, seed = 0,
                                           target_accept = 0.999, max_depth = 10,
                                           k_threshold = 0.7, refit = NULL,
                                           max_refits = NULL, one_year_sims = NULL,
                                           light_refit = NULL) {
  if (missing(priors)) {
    stop(paste0("priors are required: use gesmann_morris_2_priors() for the paper's model 2, ",
                "or compartmental_priors(), and check them with compartmental_prior_predictive()"),
         call. = FALSE)
  }
  compartmental_one_year(triangle, paid, premium, priors, outstanding = outstanding,
                         incurred = incurred, likelihood = "lognormal", scale = "loss_ratio",
                         paid_response = "incremental", rate_order = match.arg(rate_order),
                development_levels = match.arg(development_levels),
                         start = match.arg(start), chains = chains, tune = tune, draws = draws,
                         n_sims = n_sims, seed = seed, target_accept = target_accept,
                         max_depth = max_depth, k_threshold = k_threshold,
                         refit = refit, max_refits = max_refits,
                         one_year_sims = one_year_sims, light_refit = light_refit)
}

#' @rdname compartmental_one_year_fit
#' @export
compartmental_one_year_fits <- S7::new_class(
  "compartmental_one_year_fits",
  package = "prospicio",
  properties = local({
    by_origin <- function(f) {
      S7::new_property(S7::class_double, getter = function(self) {
        stats::setNames(f(self@ptr), self@ptr$origins())
      })
    }
    one <- function(class, f) {
      S7::new_property(class, getter = function(self) reserving_result(f(self@ptr), call = NULL))
    }
    list(
      ptr = S7::new_S3_class("CompartmentalOneYearFits"),
      origins = S7::new_property(S7::class_character, getter = function(self) {
        self@ptr$origins()
      }),
      premium = by_origin(function(p) p$premium()),
      latest_paid = by_origin(function(p) p$latest_paid()),
      opening_ultimate = by_origin(function(p) p$opening_ultimate()),
      opening_reserve = by_origin(function(p) p$opening_reserve()),
      cdr = predictive_distribution,
      approximate = S7::new_property(NULL | S7::class_character, getter = function(self) {
        a <- self@ptr$approximate()
        if (length(a)) a else NULL
      }),
      diagnostics = S7::new_property(S7::class_data.frame, getter = function(self) {
        d <- self@ptr$diagnostics_table()
        out <- fit_table_frame(d$table)
        out$divergences <- as.integer(out$divergences)
        out$warnings <- d$warnings
        out
      }),
      pareto_k = one(S7::class_double, function(p) p$pareto_k()),
      refitted = one(S7::class_integer, function(p) as.integer(reserving_result(p$refitted()))),
      moment_matched = one(S7::class_integer, function(p) {
        as.integer(reserving_result(p$moment_matched()))
      }),
      unrefitted = one(S7::class_integer, function(p) as.integer(reserving_result(p$unrefitted()))),
      refit_warnings = one(S7::class_integer, function(p) {
        as.integer(reserving_result(p$refit_warnings()))
      }),
      k_threshold = S7::new_property(S7::class_double, getter = function(self) {
        self@ptr$k_threshold()
      }),
      flagged_share = one(S7::class_double, function(p) p$flagged_share()),
      summary = S7::new_property(S7::class_any, getter = function(self) {
        as.data.frame(reserving_result(self@ptr$summary(), call = NULL))
      }),
      draws = S7::new_property(S7::class_any, getter = function(self) {
        nm <- reserving_result(self@ptr$parameter_names(), call = NULL)
        matrix(reserving_result(self@ptr$draws(), call = NULL), ncol = length(nm), byrow = TRUE,
               dimnames = list(NULL, nm))
      })
    )
  }),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr, cdr = predictive_distribution(ptr = ptr$cdr()))
  }
)

#' @rdname compartmental_one_year_fit
#' @param dependence How the segments depend on each other:
#'   `"independent"`, each segment's own view; or `"rank_correlation"`, the
#'   segments' claims development results reordered as whole rows to the
#'   Spearman matrix `spearman` (an Iman-Conover reorder on the segments'
#'   total results). `"synchronized"` is accepted as [odp_bootstrap()] takes
#'   it, and is an error here.
#' @param spearman With `dependence = "rank_correlation"` only: Spearman's
#'   rho between the segments' total claims development results, as
#'   [odp_bootstrap()]'s.
#' @export
compartmental_one_year_segments <- function(triangle, paid, premium, priors, outstanding = NULL,
                                            incurred = NULL,
                                            likelihood = c("normal", "lognormal"),
                                            scale = c("amount", "loss_ratio"),
                                            paid_response = c("cumulative", "incremental"),
                                            rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"),
                                            start = c("data", "prior_centre"), chains = 4,
                                            tune = 1000, draws = 2000, n_sims = 10000, seed = 0,
                                            target_accept = 0.99, max_depth = 10,
                                            dependence = c("independent", "rank_correlation",
                                                           "synchronized"),
                                            spearman = NULL, k_threshold = 0.7, refit = NULL,
                                            max_refits = NULL, one_year_sims = NULL,
                                            light_refit = NULL) {
  call <- sys.call()
  check_triangle(triangle)
  for (arg in c("paid", "premium")) {
    value <- get(arg)
    if (!is.character(value) || length(value) != 1 || is.na(value)) {
      stop(sprintf("%s must be the name of a column", arg), call. = FALSE)
    }
  }
  if (missing(priors)) {
    stop(paste0("priors are required: use gesmann_morris_priors() for the paper's case study, ",
                "or compartmental_priors(), and check them with compartmental_prior_predictive()"),
         call. = FALSE)
  }
  p <- compartmental_prior_values(priors, call)
  if (is.null(outstanding) == is.null(incurred)) {
    stop(paste0("give exactly one of outstanding (a column of outstanding amounts) and ",
                "incurred (a column of incurred amounts)"), call. = FALSE)
  }
  os <- if (is.null(incurred)) outstanding else incurred
  if (!is.character(os) || length(os) != 1 || is.na(os)) {
    stop(sprintf("%s must be the name of a column",
                 if (is.null(incurred)) "outstanding" else "incurred"), call. = FALSE)
  }
  settings <- c(match.arg(likelihood), match.arg(scale), match.arg(paid_response),
                "paid_and_outstanding", match.arg(rate_order), match.arg(development_levels),
                match.arg(start))
  dependence <- match.arg(dependence)
  if (!is.null(refit)) {
    refit <- match.arg(refit, c("moment_match_then_refit", "refit_flagged", "reweight_only",
                                "refit_all"))
  }
  ptr <- reserving_result(triangle@ptr$compartmental_one_year_segments(
    paid, os, if (is.null(incurred)) "column" else "incurred", premium, p$values, p$families,
    settings, compartmental_run(chains, tune, draws, n_sims, seed, target_accept, max_depth),
    single_number(k_threshold, "k_threshold"), refit, max_refits_arg(max_refits),
    optional_number(one_year_sims, "one_year_sims"), light_refit_arg(light_refit), dependence,
    spearman_arg(spearman)),
    call = call)
  view <- compartmental_one_year_fits(ptr = ptr)
  d <- view@diagnostics
  keys <- setdiff(names(d), c("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                              "warnings"))
  labels <- if (length(keys)) {
    paste0(do.call(paste, c(unname(as.list(d[, keys, drop = FALSE])), sep = " / ")), ": ")
  } else {
    rep("", nrow(d))
  }
  compartmental_warnings("compartmental_one_year_segments", d$warnings, labels)
  counts <- view@ptr$refit_counts()
  warn_refits("compartmental_one_year_segments", labels, counts$refits, counts$warned,
              counts$unrefitted)
  if (!is.null(view@approximate)) {
    warning("compartmental_one_year_segments: ", view@approximate, call. = FALSE)
  }
  view
}

S7::method(as.data.frame, compartmental_one_year_fits) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}
S7::method(summary, compartmental_one_year_fits) <- function(object, ...) object@summary
S7::method(print, compartmental_one_year_fits) <- function(x, ...) {
  cdr <- x@cdr
  cat(sprintf("<compartmental_one_year_fits> %d simulations%s
", as.integer(cdr@n_sims),
              segments_note(x@ptr)))
  cat(sprintf("total opening reserve %s; claims development result mean %s, sd %s
",
              format(sum(x@opening_reserve), digits = 10), format(mean(cdr), digits = 10),
              format(sqrt(variance(cdr)), digits = 10)))
  print(totals_frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(as.data.frame, compartmental_one_year_fit) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}
S7::method(print, compartmental_one_year_fit) <- function(x, ...) {
  cat(sprintf(paste0("<compartmental_one_year_fit> %d simulations, flagged share %s ",
                     "(%d moment-matched, %d refitted, %d unrefitted)\n"),
              length(x@pareto_k), format(x@flagged_share, digits = 3),
              length(x@moment_matched), length(x@refitted), length(x@unrefitted)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(as.data.frame, compartmental_fits) <- function(x, ...) {
  fit_table_frame(x@ptr$long_table())
}
S7::method(summary, compartmental_fits) <- function(object, ...) object@summary
S7::method(print, compartmental_fits) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  cat(sprintf("<compartmental_fits> %d simulations%s
", as.integer(r@n_sims),
              segments_note(x@ptr)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s
",
              format(max(d$max_rhat), digits = 4), format(min(d$min_ess_bulk), digits = 4),
              format(min(d$min_ess_tail), digits = 4), as.integer(sum(d$divergences)),
              if (any(d$warnings != "")) {
                sprintf(", warnings in %d segments", sum(d$warnings != ""))
              } else {
                ""
              }))
  cat(sprintf("total reserve: posterior mean %s, sd %s
", format(mean(r), digits = 10),
              format(sqrt(variance(r)), digits = 10)))
  print(totals_frame(x), row.names = FALSE)
  invisible(x)
}
S7::method(summary, compartmental_fit) <- function(object, ...) object@summary
S7::method(print, compartmental_fit) <- function(x, ...) {
  r <- x@reserves
  d <- x@diagnostics
  cat(sprintf("<compartmental_fit> %d draws in %d chains, %d simulations\n", nrow(x@draws),
              as.integer(x@ptr$chains()), as.integer(r@n_sims)))
  cat(sprintf("diagnostics: max R-hat %s, min bulk ESS %s, min tail ESS %s, %d divergences%s\n",
              format(d$max_rhat, digits = 4), format(d$min_ess_bulk, digits = 4),
              format(d$min_ess_tail, digits = 4), as.integer(d$divergences),
              if (length(d$warnings)) sprintf(", %d warnings", length(d$warnings)) else ""))
  cat(sprintf("total reserve: posterior mean %s, sd %s\n", format(mean(r), digits = 10),
              format(totals_frame(x)$std_dev, digits = 6)))
  print(as.data.frame(x), row.names = FALSE)
  invisible(x)
}

# The model settings of a diagonal backtest ----------------------------------

backtest_model_spec <- S7::new_class("backtest_model_spec", package = "prospicio", abstract = TRUE)

#' Models for the diagonal backtest
#'
#' Settings objects that say which models [diagonal_backtest()] fits on
#' each training triangle. They hold the settings of the model and no data:
#' the triangle, the column and the premium come from the backtest, and so
#' do the number of simulations and the seed, so these functions take the
#' settings of [bayes_odp()] and [meyers()] without `triangle`, `column`,
#' `premium`, `n_sims` and `seed`, with the same names, defaults and
#' checks.
#'
#' * `odp_glm_spec()` is the over-dispersed Poisson GLM of the incremental
#'   values with an intercept, an origin factor and a development factor
#'   (the chain ladder's model), fitted by quasi-likelihood. It has no
#'   sampler, so the backtest reports no diagnostics for it.
#' * `bayes_odp_spec()` is the Bayesian chain ladder of [bayes_odp()].
#' * `meyers_spec()` is Meyers' CRC, CSR or CAY model of [meyers()]; the
#'   backtest needs its `premium`.
#'
#' @param intercept_sd,origin_sd,development_sd Standard deviations of the
#'   normal priors of [bayes_odp()]: on the intercept, on each origin effect
#'   and on each development effect. For `meyers_spec()`, `origin_sd` and
#'   `development_sd` are those of the priors on `alpha[w]` and `beta[d]`.
#' @param process Process error of [bayes_odp()]: `"gamma"` or `"none"`.
#' @param model Meyers' model: `"crc"`, `"csr"` or `"cay"`.
#' @param logelr_mean,logelr_sd Mean and standard deviation of the normal
#'   prior on the log expected loss ratio.
#' @param gamma_sd Standard deviation of the normal prior on `gamma`
#'   (`"csr"` only).
#' @param rho_shape Both shapes of the beta prior on `(1 - rho) / 2`
#'   (`"cay"` only).
#' @param chains,tune,draws NUTS chains, warm-up draws per chain and kept
#'   draws per chain.
#' @param target_accept Target mean acceptance rate of the step-size
#'   adaptation.
#' @param max_depth Largest NUTS tree depth.
#' @returns A `bayes_odp_spec`, `meyers_spec` or `odp_glm_spec` object, to
#'   put in the `models` list of [diagonal_backtest()].
#' @seealso [diagonal_backtest()], [bayes_odp()], [meyers()].
#' @export
#' @examples
#' bayes_odp_spec(chains = 2, tune = 200, draws = 200)
#' meyers_spec(model = "csr")
#' odp_glm_spec()
odp_glm_spec <- S7::new_class(
  "odp_glm_spec",
  package = "prospicio",
  parent = backtest_model_spec,
  constructor = function() S7::new_object(S7::S7_object())
)

#' @rdname odp_glm_spec
#' @export
bayes_odp_spec <- S7::new_class(
  "bayes_odp_spec",
  package = "prospicio",
  parent = backtest_model_spec,
  properties = list(
    intercept_sd = S7::class_double, origin_sd = S7::class_double,
    development_sd = S7::class_double, process = S7::class_character,
    chains = S7::class_double, tune = S7::class_double, draws = S7::class_double,
    target_accept = S7::class_double, max_depth = S7::class_double
  ),
  constructor = function(intercept_sd = 10, origin_sd = 10, development_sd = 10,
                         process = c("gamma", "none"), chains = 4, tune = 1000, draws = 1000,
                         target_accept = 0.95, max_depth = 10) {
    process <- match.arg(process)
    k <- bayes_odp_settings(intercept_sd, origin_sd, development_sd, chains, tune, draws,
                            target_accept, max_depth)
    S7::new_object(S7::S7_object(), intercept_sd = k$intercept_sd, origin_sd = k$origin_sd,
                   development_sd = k$development_sd, process = process, chains = k$chains,
                   tune = k$tune, draws = k$draws, target_accept = k$target_accept,
                   max_depth = k$max_depth)
  }
)

#' @rdname odp_glm_spec
#' @export
meyers_spec <- S7::new_class(
  "meyers_spec",
  package = "prospicio",
  parent = backtest_model_spec,
  properties = list(
    model = S7::class_character, logelr_mean = S7::class_double, logelr_sd = S7::class_double,
    origin_sd = S7::class_double, development_sd = S7::class_double, gamma_sd = S7::class_double,
    rho_shape = S7::class_double, chains = S7::class_double, tune = S7::class_double,
    draws = S7::class_double, target_accept = S7::class_double, max_depth = S7::class_double
  ),
  constructor = function(model = c("crc", "csr", "cay"), logelr_mean = -0.4, logelr_sd = 3.162,
                         origin_sd = 3.162, development_sd = 3.162, gamma_sd = 0.05,
                         rho_shape = 2, chains = 4, tune = 1000, draws = 2000,
                         target_accept = 0.95, max_depth = 10) {
    model <- match.arg(meyers_model_arg(model), c("crc", "csr", "cay"))
    k <- meyers_settings(logelr_mean, logelr_sd, origin_sd, development_sd, gamma_sd, rho_shape,
                         chains, tune, draws, target_accept, max_depth)
    S7::new_object(S7::S7_object(), model = model, logelr_mean = k$logelr_mean,
                   logelr_sd = k$logelr_sd, origin_sd = k$origin_sd,
                   development_sd = k$development_sd, gamma_sd = k$gamma_sd,
                   rho_shape = k$rho_shape, chains = k$chains, tune = k$tune, draws = k$draws,
                   target_accept = k$target_accept, max_depth = k$max_depth)
  }
)

sampler_line <- function(x) {
  sprintf("%s chains of %s draws after %s warm-up, target_accept %s, max_depth %s",
          format(x@chains), format(x@draws), format(x@tune), format(x@target_accept),
          format(x@max_depth))
}

S7::method(print, odp_glm_spec) <- function(x, ...) {
  cat("<odp_glm_spec> over-dispersed Poisson GLM: intercept, origin factor, development factor\n")
  invisible(x)
}

S7::method(print, bayes_odp_spec) <- function(x, ...) {
  cat(sprintf("<bayes_odp_spec> prior sds %s (intercept), %s (origin), %s (development), %s process\n",
              format(x@intercept_sd), format(x@origin_sd), format(x@development_sd), x@process))
  cat(sampler_line(x), "\n", sep = "")
  invisible(x)
}

S7::method(print, meyers_spec) <- function(x, ...) {
  cat(sprintf("<meyers_spec> %s, logelr ~ N(%s, %s), origin sd %s, development sd %s",
              x@model, format(x@logelr_mean), format(x@logelr_sd), format(x@origin_sd),
              format(x@development_sd)))
  cat(switch(x@model, csr = sprintf(", gamma sd %s", format(x@gamma_sd)),
             cay = sprintf(", rho shape %s", format(x@rho_shape)), ""), "\n", sep = "")
  cat(sampler_line(x), "\n", sep = "")
  invisible(x)
}


#' Gesmann and Morris' compartmental model in the diagonal backtest
#'
#' [compartmental()]'s model as a model of [diagonal_backtest()]. Unlike the
#' other model specs it holds the data it reads, the triangle and its
#' `paid`, outstanding (or incurred) and `premium` columns, since its
#' outstanding and premium are not in the backtest's table of paid
#' increments. Put it in the `models` of [diagonal_backtest()], on the same
#' `triangle` with `paid` as the `column`, to score the paid increments of
#' the held-out diagonals beside the other models, and call
#' [compartmental_outstanding_backtest()] for a second table, the
#' held-out outstanding of the same diagonals. Both tables use **the same
#' fits**: the candidate keeps the fit of each split (one run of the
#' sampler), whichever table is asked for first.
#'
#' The settings are [compartmental()]'s, except that the backtest's `n_sims`
#' and `seed` replace the candidate's, and the sampler runs once per split
#' (the whole `chains` by `draws` posterior), so size it for the number of
#' diagonals. The held-out diagonal's outstanding and paid never reach the
#' fit. The candidate's name in the results is `"compartmental_gm1"` for
#' model 1, `"compartmental_gm2"` for model 2 (the log-normal likelihood,
#' loss ratios and incremental paid of [compartmental_model_2()]) and
#' `"compartmental"` for other settings.
#'
#' @inheritParams compartmental_fit
#' @param ptr A `CompartmentalBacktestModel` pointer; used internally.
#' @returns A `compartmental_backtest_model` object for the `models` of
#'   [diagonal_backtest()] and [compartmental_outstanding_backtest()], with
#'   properties `name` (the candidate's name in the backtest), `paid` and
#'   `premium`.
#' @seealso [diagonal_backtest()], [compartmental()].
#' @export
#' @examples
#' long <- data.frame(year = rep(1988:1992, 5:1),
#'                    age = unlist(lapply(5:1, function(k) 12 * seq_len(k))),
#'                    paid = c(9.6, 22.8, 33.3, 40.3, 45.1, 7.9, 19.5, 29.6, 36.8,
#'                             8.7, 24.3, 35.4, 13.3, 33.0, 11.4),
#'                    incurred = c(62.7, 64.0, 65.6, 65.3, 62.3, 62.1, 56.7, 56.6, 56.8,
#'                                 64.0, 61.5, 63.2, 73.9, 75.1, 77.1),
#'                    premium = rep(c(104.4, 88.9, 86.0, 99.3, 104.9), 5:1))
#' tri <- triangle(long, "year", "age", c("paid", "incurred", "premium"))
#' cand <- compartmental_candidate(tri, "paid", "premium", gesmann_morris_priors(),
#'                                 incurred = "incurred", chains = 2, tune = 150,
#'                                 draws = 150, target_accept = 0.9)
#' cand
#' \donttest{
#' paid <- diagonal_backtest(tri, "paid", list(cand), n_diagonals = 1, n_sims = 200)
#' paid@mean
#' compartmental_outstanding_backtest(cand, n_diagonals = 1, n_sims = 200)@mean
#' }
compartmental_backtest_model <- S7::new_class(
  "compartmental_backtest_model",
  package = "prospicio",
  parent = backtest_model_spec,
  properties = list(
    ptr = S7::new_S3_class("CompartmentalBacktestModel"),
    name = S7::new_property(S7::class_character, getter = function(self) self@ptr$name()),
    paid = S7::new_property(S7::class_character, getter = function(self) self@ptr$paid()),
    premium = S7::new_property(S7::class_character, getter = function(self) self@ptr$premium())
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

#' @rdname compartmental_backtest_model
#' @export
compartmental_candidate <- function(triangle, paid, premium, priors, outstanding = NULL,
                                    incurred = NULL, likelihood = c("normal", "lognormal"),
                                    scale = c("amount", "loss_ratio"),
                                    paid_response = c("cumulative", "incremental"),
                                    rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"),
                                    start = c("data", "prior_centre"), chains = 4, tune = 1000,
                                    draws = 2000, target_accept = 0.99, max_depth = 10) {
  call <- sys.call()
  inputs <- compartmental_inputs(triangle, paid, premium, priors, outstanding, incurred, call)
  settings <- c(match.arg(likelihood), match.arg(scale), match.arg(paid_response),
                "paid_and_outstanding", match.arg(rate_order), match.arg(development_levels),
                match.arg(start))
  ptr <- reserving_result(triangle@ptr$compartmental_candidate(
    paid, inputs$os, inputs$from, premium, inputs$p$values, inputs$p$families, settings,
    compartmental_run(chains, tune, draws, 1, 0, target_accept, max_depth)), call = call)
  compartmental_backtest_model(ptr = ptr)
}

#' @rdname compartmental_backtest_model
#' @export
compartmental_model_2_candidate <- function(triangle, paid, premium, priors, outstanding = NULL,
                                            incurred = NULL, rate_order = c("free", "ordered"),
  development_levels = c("per_age", "by_year"),
                                            start = c("data", "prior_centre"), chains = 4,
                                            tune = 2000, draws = 8000, target_accept = 0.999,
                                            max_depth = 10) {
  if (missing(priors)) {
    stop(paste0("priors are required: use gesmann_morris_2_priors() for the paper's model 2, ",
                "or compartmental_priors(), and check them with compartmental_prior_predictive()"),
         call. = FALSE)
  }
  compartmental_candidate(triangle, paid, premium, priors, outstanding = outstanding,
                          incurred = incurred, likelihood = "lognormal", scale = "loss_ratio",
                          paid_response = "incremental", rate_order = match.arg(rate_order),
                development_levels = match.arg(development_levels),
                          start = match.arg(start), chains = chains, tune = tune, draws = draws,
                          target_accept = target_accept, max_depth = max_depth)
}

#' Held-out outstanding of a compartmental candidate
#'
#' The second table of [compartmental_candidate()] in the diagonal backtest:
#' for each of the latest `n_diagonals` calendar diagonals, the model is
#' fitted to the cells valued before it (the outstanding of the held-out
#' diagonal is always withheld) and forecasts the outstanding of the
#' diagonal's cells, scored by the metrics of [diagonal_backtest()]. The
#' splits, `n_sims`, `seed` and `interval` are [diagonal_backtest()]'s, so a
#' backtest with the same arguments and this candidate in its `models` has
#' fitted the model already and the fits are reused. The one model of the
#' table is named after the candidate with `_outstanding`. A held-out cell
#' without an outstanding in the triangle, or without a fitted origin or
#' development age, is counted in `excluded`.
#'
#' @param candidate A [compartmental_candidate()].
#' @inheritParams diagonal_backtest
#' @returns A [backtest] object.
#' @seealso [compartmental_candidate()], [diagonal_backtest()].
#' @export
#' @examples
#' \donttest{
#' long <- data.frame(year = rep(1988:1992, 5:1),
#'                    age = unlist(lapply(5:1, function(k) 12 * seq_len(k))),
#'                    paid = c(9.6, 22.8, 33.3, 40.3, 45.1, 7.9, 19.5, 29.6, 36.8,
#'                             8.7, 24.3, 35.4, 13.3, 33.0, 11.4),
#'                    incurred = c(62.7, 64.0, 65.6, 65.3, 62.3, 62.1, 56.7, 56.6, 56.8,
#'                                 64.0, 61.5, 63.2, 73.9, 75.1, 77.1),
#'                    premium = rep(c(104.4, 88.9, 86.0, 99.3, 104.9), 5:1))
#' tri <- triangle(long, "year", "age", c("paid", "incurred", "premium"))
#' cand <- compartmental_candidate(tri, "paid", "premium", gesmann_morris_priors(),
#'                                 incurred = "incurred", chains = 2, tune = 150,
#'                                 draws = 150, target_accept = 0.9)
#' compartmental_outstanding_backtest(cand, n_diagonals = 1, n_sims = 200)@mean
#' }
compartmental_outstanding_backtest <- function(candidate, n_diagonals, n_sims = 1000, seed = 0,
                                               interval = 0.9) {
  if (!S7::S7_inherits(candidate, compartmental_backtest_model)) {
    stop("candidate must be a compartmental_candidate()", call. = FALSE)
  }
  backtest(reserving_result(candidate@ptr$outstanding_backtest(
    single_number(n_diagonals, "n_diagonals"), single_number(n_sims, "n_sims"),
    single_number(seed, "seed"), single_number(interval, "interval"))))
}

S7::method(print, compartmental_backtest_model) <- function(x, ...) {
  cat(sprintf("<compartmental_candidate> %s, paid column \"%s\", premium column \"%s\"
",
              x@name, x@paid, x@premium))
  invisible(x)
}

# The default name of a spec in a backtest, and the list the binding reads.
backtest_spec_name <- function(spec) {
  if (S7::S7_inherits(spec, odp_glm_spec)) {
    "odp"
  } else if (S7::S7_inherits(spec, bayes_odp_spec)) {
    "bayes_odp"
  } else if (S7::S7_inherits(spec, compartmental_backtest_model)) {
    spec@name
  } else {
    paste0("meyers_", spec@model)
  }
}

backtest_spec_wire <- function(spec, name) {
  run <- function(x) c(x@chains, x@tune, x@draws, 1, 0, x@target_accept, x@max_depth)
  if (S7::S7_inherits(spec, odp_glm_spec)) {
    list(name = name, kind = "odp_glm", model = "", process = "", priors = numeric(),
         run = numeric())
  } else if (S7::S7_inherits(spec, bayes_odp_spec)) {
    list(name = name, kind = "bayes_odp", model = "", process = spec@process,
         priors = c(spec@intercept_sd, spec@origin_sd, spec@development_sd), run = run(spec))
  } else if (S7::S7_inherits(spec, compartmental_backtest_model)) {
    list(name = name, kind = "compartmental", model = "", process = "", priors = numeric(),
         run = numeric(), ptr = spec@ptr)
  } else {
    list(name = name, kind = "meyers", model = spec@model, process = "",
         priors = c(spec@logelr_mean, spec@logelr_sd, spec@origin_sd, spec@development_sd,
                    spec@gamma_sd, spec@rho_shape),
         run = run(spec))
  }
}

# Diagonal backtest ------------------------------------------------------------

#' Diagonal backtest
#'
#' The retrospective validation of Meyers (2015): each model is fitted on a
#' triangle cut back to an earlier calendar diagonal and forecasts the
#' incremental values of the diagonal that came in next, and the forecast
#' is scored against what happened. This is done for the latest
#' `n_diagonals` calendar diagonals (oldest first), for every model in
#' `models`, with the same `n_sims` joint draws from `seed` for each model
#' and split, so the models share their random numbers.
#'
#' A held-out cell whose origin or development age has no training cell
#' that every model fits on cannot be forecast by a model with origin and
#' development effects (the newest origin and the oldest age on the
#' diagonal, or an age whose only training cell is a negative increment the
#' Poisson GLM drops). It is left out for every model: `excluded` counts
#' them, and `scored_rows` lists the cells that were scored.
#'
#' The metrics, per model and held-out diagonal (`scores`, and their means
#' over the diagonals in `mean`):
#'
#' * `crps`: the mean continuous ranked probability score of the cells'
#'   draws.
#' * `coverage`: the share of cells inside the central `interval` of their
#'   draws.
#' * `actual_vs_expected`: actual over expected on the diagonal's total.
#' * `total_crps`: the CRPS of the diagonal total, from the draws summed
#'   per simulation.
#' * `mean_log_density`: the mean over the scored cells of the model's
#'   held-out log density (`NA` for a model that gives none).
#' * `total_percentile`: the share of the simulated diagonal totals at or
#'   below the actual total, the probability integral transform of the
#'   diagonal: uniform over many triangles for a calibrated model.
#'
#' Meyers' own statistic, the percentile of the outcome's ultimate, is a
#' different calculation: it comes from a fit on the whole upper triangle,
#' and is the cdf of that fit's predictive total at the known outcome:
#' `cdf(total(fit@ultimates), outcome)` for [meyers()] ([cdf()], [total()]),
#' or `cdf(total(fit@reserves), outcome - latest)` for [bayes_odp()], with
#' `latest` the total of the triangle's latest diagonal.
#'
#' A Bayesian fit whose MCMC diagnostics fail (R-hat above 1.01, bulk or
#' tail ESS below 100 per chain, a divergent transition) is still scored,
#' unlike [bayes_odp()], which warns: a study over many triangles wants
#' every split and a list of the doubtful ones. `diagnostics` has one row
#' per model and split, and `warnings` lists every message. A failed fit
#' leaves NaN scores and a message for its model and split. If all fits
#' fail, the backtest raises an error. Read `warnings` for failed fits and
#' diagnostics, as neither emits an R warning.
#'
#' A [compartmental_candidate()] is scored on the paid increments here, and
#' on the held-out outstanding by [compartmental_outstanding_backtest()],
#' which reuses the fits of this backtest.
#'
#' Errors: a `models` that is not a non-empty list of [odp_glm_spec()],
#' [bayes_odp_spec()], [meyers_spec()] and [compartmental_candidate()]
#' objects; two models with the same name (checked before any fit); a
#' [compartmental_candidate()] built on another triangle or paid column than
#' `triangle` and `column`; a triangle with several segments or with fewer
#' than `n_diagonals + 1` calendar diagonals; `premium` missing for
#' [meyers_spec()], or not positive and finite; an invalid sampler setting.
#'
#' @param triangle A cumulative [triangle] with one segment.
#' @param column Name of the column to forecast.
#' @param models A list of [odp_glm_spec()], [bayes_odp_spec()],
#'   [meyers_spec()] and [compartmental_candidate()] objects. Its names are
#'   the models' names in the results; an entry without a name is called
#'   `"odp"`, `"bayes_odp"`, `"meyers_"` and the model's name
#'   (`"meyers_crc"`) or the candidate's name (`"compartmental_gm1"`). Two
#'   models cannot share a name.
#' @param n_diagonals Number of latest calendar diagonals to hold out, one
#'   split each.
#' @param premium Premium of each origin, for [meyers_spec()]: one number
#'   per origin, or the name of a column of `triangle` whose latest value
#'   per origin is taken as [meyers()] takes it. `NULL` when no model needs
#'   it.
#' @param n_sims Number of joint draws of each forecast.
#' @param seed Seed of the sampler chains and of the draws, a non-negative
#'   whole number.
#' @param interval Width of the central interval of the `coverage` metric,
#'   in (0, 1).
#' @param raw The Rust result; used internally.
#' @returns A `backtest` object with properties:
#'   `models` (the names), `metrics`, `n_splits`, `diagonals` (the calendar
#'   period held out in each split, as a label such as `"2021"`, as the
#'   `calendar` column of the cells labels it, oldest first), `scores` (a data.frame in long form: `model`, `diagonal`,
#'   `metric`, `value`), `mean` (a data.frame: `model` and one column per
#'   metric, the mean over the diagonals), `excluded` (held-out cells left
#'   out of each split), `scored_rows` (per split, the scored cells as
#'   positions in the row-major grid of origins by development ages, from
#'   1; Python's `scored_rows` count from 0), `log_densities` (a list by model of the held-out log densities of
#'   every scored cell, the splits in order and each model's values for
#'   the same cells, `NULL` where the model gives none), `diagnostics` (a
#'   data.frame: `model`, `diagonal`, `max_rhat`, `min_ess_bulk`,
#'   `min_ess_tail`, `divergences` and `n_warnings`; one row for every model
#'   and split, `NA` for a model with no sampler) and `warnings` (a
#'   data.frame: `model`, `diagonal`, `message`).
#' @seealso [odp_glm_spec()], [bayes_odp()], [meyers()].
#' @export
#' @examples
#' long <- data.frame(year = rep(2016:2021, 6:1),
#'                    age = unlist(lapply(6:1, function(k) 12 * seq_len(k))),
#'                    paid = c(952, 1529, 2813, 3647, 3724, 3832, 849, 1564, 2202, 2432,
#'                             2468, 983, 2211, 2830, 3832, 1657, 2685, 3169, 932, 1940, 1162))
#' tri <- triangle(long, "year", "age", "paid")
#' bt <- diagonal_backtest(tri, "paid", list(odp = odp_glm_spec()), n_diagonals = 2,
#'                         n_sims = 500, seed = 1)
#' bt@mean
#' bt@diagnostics
backtest <- S7::new_class(
  "backtest",
  package = "prospicio",
  properties = list(
    models = S7::class_character, metrics = S7::class_character, n_splits = S7::class_integer,
    diagonals = S7::class_character, scores = S7::class_data.frame, mean = S7::class_data.frame,
    excluded = S7::class_integer, scored_rows = S7::class_list, log_densities = S7::class_list,
    diagnostics = S7::class_data.frame, warnings = S7::class_data.frame
  ),
  constructor = function(raw) {
    models <- raw$models
    metrics <- raw$metrics
    nm <- length(models)
    nk <- length(metrics)
    ns <- as.integer(raw$n_splits)
    diagonals <- as.character(raw$diagonals)
    # Rust lays the scores out model, then metric, then split.
    values <- array(raw$scores, dim = c(ns, nk, nm))
    rows <- expand.grid(metric = seq_len(nk), split = seq_len(ns), model = seq_len(nm))
    scores <- data.frame(model = models[rows$model], diagonal = diagonals[rows$split],
                         metric = metrics[rows$metric],
                         value = values[cbind(rows$split, rows$metric, rows$model)],
                         stringsAsFactors = FALSE)
    scores$value[is.nan(scores$value)] <- NA_real_
    means <- data.frame(model = models, stringsAsFactors = FALSE)
    for (j in seq_len(nk)) {
      means[[metrics[j]]] <- vapply(seq_len(nm), function(m) {
        v <- mean(values[, j, m])
        if (is.nan(v)) NA_real_ else v
      }, numeric(1))
    }
    each <- expand.grid(split = seq_len(ns), model = seq_len(nm))
    no_nan <- function(x) replace(x, is.nan(x), NA_real_)
    count <- function(x) as.integer(no_nan(x))
    diagnostics <- data.frame(model = models[each$model], diagonal = diagonals[each$split],
                              max_rhat = no_nan(raw$max_rhat),
                              min_ess_bulk = no_nan(raw$min_ess_bulk),
                              min_ess_tail = no_nan(raw$min_ess_tail),
                              divergences = count(raw$divergences),
                              n_warnings = count(raw$n_warnings), stringsAsFactors = FALSE)
    warnings <- data.frame(model = models[as.integer(raw$warning_model) + 1L],
                           diagonal = diagonals[as.integer(raw$warning_split) + 1L],
                           message = raw$warning_message, stringsAsFactors = FALSE)
    log_densities <- raw$log_densities
    names(log_densities) <- models
    S7::new_object(S7::S7_object(), models = models, metrics = metrics, n_splits = ns,
                   diagonals = diagonals, scores = scores, mean = means,
                   excluded = as.integer(raw$excluded),
                   scored_rows = lapply(raw$scored_rows, function(r) as.integer(r) + 1L),
                   log_densities = log_densities, diagnostics = diagnostics, warnings = warnings)
  }
)

#' @rdname backtest
#' @export
diagonal_backtest <- function(triangle, column, models, n_diagonals, premium = NULL,
                              n_sims = 1000, seed = 0, interval = 0.9) {
  check_triangle(triangle)
  if (!is.character(column) || length(column) != 1 || is.na(column)) {
    stop("column must be the name of a column", call. = FALSE)
  }
  if (!is.list(models) || length(models) == 0) {
    stop("models must be a non-empty list of model specs: odp_glm_spec(), bayes_odp_spec(), ",
         "meyers_spec() or compartmental_candidate()", call. = FALSE)
  }
  for (spec in models) {
    if (!S7::S7_inherits(spec, backtest_model_spec)) {
      stop("every entry of models must be odp_glm_spec(), bayes_odp_spec(), meyers_spec() or ",
           "compartmental_candidate()", call. = FALSE)
    }
  }
  given <- names(models)
  if (is.null(given)) given <- rep("", length(models))
  given <- ifelse(is.na(given) | given == "", vapply(models, backtest_spec_name, ""), given)
  repeated <- unique(given[duplicated(given)])
  if (length(repeated)) {
    stop(sprintf("two models are named %s: name each model once, as in list(a = ..., b = ...)",
                 paste0('"', repeated, '"', collapse = ", ")), call. = FALSE)
  }
  if (is.character(premium)) {
    if (length(premium) != 1 || is.na(premium) || !premium %in% triangle@columns) {
      stop("premium must be a number per origin or the name of a column of the triangle",
           call. = FALSE)
    }
    latest <- latest_diagonal(triangle)
    if (dim(latest)[1] != 1) {
      stop("the backtest needs a triangle with one segment", call. = FALSE)
    }
    premium <- as.numeric(latest[1, premium, ])
  } else if (!is.null(premium) && (!is.numeric(premium) || !is.null(dim(premium)))) {
    stop("premium must be NULL, a numeric vector with one value per origin, or a column name",
         call. = FALSE)
  }
  if (is.null(premium) && any(vapply(models, S7::S7_inherits, NA, meyers_spec))) {
    stop("Meyers needs premium, one value per origin", call. = FALSE)
  }
  specs <- unname(Map(backtest_spec_wire, models, given))
  raw <- reserving_result(triangle@ptr$diagonal_backtest(
    column, if (is.null(premium)) NULL else as.double(premium), specs,
    single_number(n_diagonals, "n_diagonals"), single_number(n_sims, "n_sims"),
    single_number(seed, "seed"), single_number(interval, "interval")))
  backtest(raw)
}

S7::method(print, backtest) <- function(x, ...) {
  cat(sprintf("<backtest> %d model%s, %d held-out diagonal%s; mean scores:\n",
              length(x@models), if (length(x@models) == 1) "" else "s", x@n_splits,
              if (x@n_splits == 1) "" else "s"))
  print(x@mean, row.names = FALSE)
  n <- nrow(x@warnings)
  if (n) {
    cat(sprintf("%d diagnostics warning%s (see `warnings`); the splits were scored all the same\n",
                n, if (n == 1) "" else "s"))
  }
  invisible(x)
}

# The fits with reserves per simulation (`UltimateDraws` in Rust, #602).
check_draws_fit <- function(fit) {
  classes <- list(odp_bootstrap_fit, mack_bootstrap_fit, bayes_odp_fit, bayes_odp_fits,
                  bayes_bf_fit, bayes_bf_normalised_fit, meyers_fit, meyers_fits,
                  compartmental_fit, compartmental_fits)
  if (!any(vapply(classes, function(cls) S7::S7_inherits(fit, cls), TRUE))) {
    stop("fit must be an odp_bootstrap_fit, mack_bootstrap_fit, bayes_odp_fit, bayes_odp_fits, ",
         "bayes_bf_fit, bayes_bf_normalised_fit, meyers_fit, meyers_fits, compartmental_fit or ",
         "compartmental_fits", call. = FALSE)
  }
}

origin_arg <- function(origin) if (is.null(origin)) NULL else as.list(origin)

#' Ultimates and loss ratios per simulation
#'
#' Each simulation's ultimate, or its ultimate over a premium, from a fit
#' with reserves per simulation, for a tower ([apply_tower()] on a numeric
#' vector), a deal book or the cash-flow engine ([cashflow_run()]). Element
#' `i` is simulation `i` for every origin and every call, the same as row
#' `i` of the fit's `reserves` (and of `draw_matrix()` of
#' `ultimate_distribution()`), and the same again when the fit is run with
#' the same seed, so vectors built from one fit keep their dependence.
#'
#' The ultimate is the origin's latest value of the fitted column plus its
#' reserve in that simulation, on the column's basis (paid or incurred).
#' Meyers' models simulate the ultimate itself (`fit@ultimates`), and their
#' draws are those. A compartmental model's ultimate is the latest paid
#' plus its reserve: the paid at the square's last age, on the paid basis.
#'
#' `ultimate_distribution()` is the joint distribution of the ultimates,
#' with the dimensions, components and rows of `fit@reserves`, so
#' [join_predictive()] and [reorder_groups()] keep each simulation's origins together.
#'
#' @param fit An [odp_bootstrap_fit], [mack_bootstrap_fit], [bayes_odp_fit],
#'   [bayes_odp_fits], [bayes_bf_fit], [bayes_bf_normalised_fit],
#'   [meyers_fit], [meyers_fits], [compartmental_fit] or
#'   [compartmental_fits].
#' @param origin The component key: the origin's label (`"2021"`, `2021`,
#'   `"2021Q3"`) for a fit of one segment, the segment's key values then the
#'   origin (`list("Auto", 2021)`) over segments. `NULL` (the default) gives
#'   the total over every component, summed simulation by simulation.
#' @param premium The subject premium of the origin (of every origin for the
#'   total), finite and positive.
#' @returns A numeric vector, one value per simulation; for
#'   `ultimate_distribution()` a [predictive_distribution].
#' @name ultimate_draws
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2020, 2021, 2021, 2022),
#'                    age = c(12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 110, 170, 120))
#' fit <- odp_bootstrap(triangle(long, "year", "age", "paid"), n_sims = 1000, seed = 1)
#' u <- ultimate_draws(fit, 2022)
#' all.equal(u, 120 + marginal(fit@reserves, 2022)@draws)
#' q <- loss_ratio_draws(fit, 2022, premium = 200)
#' mean(q)
#' total <- ultimate_draws(fit)
NULL

#' @rdname ultimate_draws
#' @export
ultimate_draws <- function(fit, origin = NULL) {
  check_draws_fit(fit)
  reserving_result(fit@ptr$ultimate_draws(origin_arg(origin)), call = sys.call())
}

#' @rdname ultimate_draws
#' @export
loss_ratio_draws <- function(fit, origin = NULL, premium) {
  check_draws_fit(fit)
  reserving_result(fit@ptr$loss_ratio_draws(origin_arg(origin), as.double(premium)), call = sys.call())
}

#' @rdname ultimate_draws
#' @export
ultimate_distribution <- function(fit) {
  check_draws_fit(fit)
  predictive_distribution(ptr = reserving_result(fit@ptr$ultimates(), call = sys.call()))
}

# The fits with a development pattern per simulation (`DevelopmentPatterns`
# in Rust, reserving-v02.md decision 28).
check_pattern_fit <- function(fit) {
  classes <- list(odp_bootstrap_fit, mack_bootstrap_fit, bayes_odp_fit, bayes_odp_fits,
                  bayes_bf_fit, bayes_bf_normalised_fit, meyers_fit, meyers_fits,
                  compartmental_fit, compartmental_fits, new_year_fit)
  if (!any(vapply(classes, function(cls) S7::S7_inherits(fit, cls), TRUE))) {
    stop("fit must be an odp_bootstrap_fit, mack_bootstrap_fit, bayes_odp_fit, bayes_odp_fits, ",
         "bayes_bf_fit, bayes_bf_normalised_fit, meyers_fit, meyers_fits, compartmental_fit, ",
         "compartmental_fits or new_year_fit", call. = FALSE)
  }
}

segment_arg <- function(segment) {
  if (is.null(segment)) character(0) else as.character(unlist(segment))
}

pattern_matrix <- function(flat, n_col) {
  matrix(flat, ncol = n_col, byrow = TRUE)
}

#' Development patterns per simulation
#'
#' The cumulative share of the ultimate that an origin with nothing yet
#' observed would have reached at each development age, under the
#' development each simulation drew: the bootstraps' pseudo factors
#' (selected, blended and with the tail drawn as the reserves use them), or
#' the Bayesian models' column effects of the posterior draw the simulation
#' took (`docs/design/reserving-v02.md`, decision 28; for Meyers' models
#' `exp(beta_d g)`, the median value at each age over the median at the
#' oldest age of an origin after the newest, `g` its speed-up
#' `(1 - gamma)^n` in CSR and 1 in CRC and CAY; for the compartmental model
#' the ODE's expected cumulative paid at each age of the square over that at
#' its last age, of an origin with nothing observed at the population's
#' rates, with each observed age's development effects). Row `i` is simulation
#' `i` of `fit@reserves`, so it keeps the dependence with [ultimate_draws()]
#' and every other vector built from the fit.
#'
#' `pattern_draws()` gives the shares at the triangle's own ages (the
#' compartmental model's at the ages of its square, one origin period per
#' origin).
#' `monthly_pattern_draws()` gives, per simulation, the share at the end of
#' each of the first `months` months from inception, the form that
#' [cashflow_run()] takes as `paid_patterns`. On the origin's own basis
#' (`basis = NULL`, the default) a pattern of accident periods longer than a
#' month is read between its ages by a Weibull growth curve; `"origin_ln_linear"`
#' reads it log-linearly, as before decision 25. An [underwriting_basis()]
#' converts it to the pattern of a year of policies written and earned as the
#' basis says, so the terms' `written` and `earned` must describe the same
#' basis (the engine cannot check it).
#'
#' A fit with a tail reaches 1 one development period after the oldest age;
#' the Bayesian models have no tail, so their pattern reaches 1 at the oldest
#' age. Every monthly pattern ends at exactly 1, and `months` shorter than
#' the month at which a converted pattern reaches 1 is an error. A pseudo
#' factor below 1 makes a simulation's share fall, and a negative factor (which
#' Mack's bootstrap can draw) makes it negative; the cash-flow engine refuses
#' both: `monotone = "refuse"` (the default) is an error naming how many
#' simulations and the first, `"running_max"` holds each share at the
#' largest before it, capped at 1, and gives a share that is not positive the
#' next positive share, which the simulation then pays from its first age.
#' Bootstrap draws usually need `"running_max"`: at the oldest ages, where
#' one or two cells set the factor, the ODP bootstrap draws a pseudo factor
#' below 1 in some simulations, which puts the share above 1 before it falls
#' back to 1 (77 of 2,000 draws on the sample submission's paid triangle to
#' 108 months).
#' Nothing in Meyers' models keeps `beta_d` rising or below 0, so their
#' shares can fall and pass 1 (on Meyers' group 353 data a share falls in
#' nearly every simulation): use `"running_max"`, which also caps each share
#' at 1. The compartmental model's paid curve rises, so its shares do not
#' fall with cumulative paid and no development effects (model 1) or with
#' incremental paid (model 2).
#'
#' No fit knows whether its triangle is paid: a pattern from an incurred
#' triangle is an incurred pattern, and the engine reads it as paid.
#'
#' Under a growth-curve reading each simulation's curve is searched from the
#' mean pattern's, and the simulations are read on all cores, so 2,000 draws
#' at 144 months take well under a second on 16 cores (a few seconds on one).
#' The result does not depend on the number of threads; it is within about
#' `1e-9` of a share of the search from every start that
#' an [underwriting_basis()]'s conversion of a single pattern makes.
#'
#' @param fit An [odp_bootstrap_fit], [mack_bootstrap_fit], [bayes_odp_fit],
#'   [bayes_odp_fits], [bayes_bf_fit], [bayes_bf_normalised_fit], [meyers_fit],
#'   [meyers_fits], [compartmental_fit], [compartmental_fits] or a
#'   [new_year_fit][bayes_new_year] (the new year's emergence).
#' @param segment `NULL` for a fit of one segment, or the segment's key
#'   values (`"Auto"`, `c("Auto", "NSW")`) over segments.
#' @param months The number of months, a whole number of at least 1; patterns
#'   are padded with 1 past the month at which they reach it.
#' @param basis `NULL` or `"origin"` for the origin's own basis,
#'   `"origin_ln_linear"` for its log-linear reading, or an
#'   [underwriting_basis()].
#' @param monotone `"refuse"` (the default) or `"running_max"`.
#' @returns A numeric matrix with one row per simulation: for
#'   `pattern_draws()` one column per development age, named by the age in
#'   months; for `monthly_pattern_draws()` `months` columns.
#' @name pattern_draws
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2020, 2021, 2021, 2022),
#'                    age = c(12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 110, 170, 120))
#' fit <- odp_bootstrap(triangle(long, "year", "age", "paid"), n_sims = 200, seed = 1)
#' p <- pattern_draws(fit)
#' dim(p)
#' colMeans(p)
#' m <- monthly_pattern_draws(fit, 48, monotone = "running_max")
#' dim(m)
NULL

#' @rdname pattern_draws
#' @export
pattern_draws <- function(fit, segment = NULL) {
  check_pattern_fit(fit)
  segment <- segment_arg(segment)
  ages <- reserving_result(fit@ptr$pattern_ages(segment), call = sys.call())
  flat <- reserving_result(fit@ptr$pattern_draws(segment), call = sys.call())
  out <- pattern_matrix(flat, length(ages))
  colnames(out) <- format(ages, trim = TRUE, scientific = FALSE)
  out
}

#' @rdname pattern_draws
#' @export
monthly_pattern_draws <- function(fit, months, segment = NULL, basis = NULL,
                                  monotone = "refuse") {
  check_pattern_fit(fit)
  if (!is.numeric(months) || length(months) != 1 || is.na(months)) {
    stop("months must be a single number", call. = FALSE)
  }
  if (!is.null(basis) && !is.character(basis) && !inherits(basis, "underwriting_basis")) {
    stop("basis must be NULL, \"origin\", \"origin_ln_linear\" or an underwriting_basis()",
         call. = FALSE)
  }
  if (!is.character(monotone) || length(monotone) != 1) {
    stop("monotone must be \"refuse\" or \"running_max\"", call. = FALSE)
  }
  flat <- reserving_result(fit@ptr$monthly_pattern_draws(segment_arg(segment), as.double(months),
                                                    basis, monotone), call = sys.call())
  pattern_matrix(flat, as.integer(months))
}

#' Development exhibit
#'
#' Friedland's development exhibit of one column (*Estimating Unpaid Claims
#' Using Basic Techniques*, chapter 7, Exhibit I; Rust's
#' `DevelopmentExhibit`, `docs/design/reserving-v02.md`, decision 34): the
#' cumulative values, the link ratios, several averages of them, the
#' selected age-to-age factors, the factors to ultimate and the percents
#' developed.
#'
#' The selection is the chain ladder that `average` to `drop_low` describe,
#' as in [chain_ladder()]: by default the volume-weighted average of every
#' link ratio, with `ldf` to select factors. The averages are displayed
#' beside it and do not change it. By default they are Friedland's six:
#' "simple latest 5", "simple latest 3", "medial latest 5x1" (the simple
#' average of the latest five without the highest and the lowest),
#' "volume latest 5", "volume latest 3" and "geometric latest 4".
#'
#' Properties: `origins`, `ages` (months), `values` (a matrix of the
#' cumulative values, origins by ages, `NA` where not observed),
#' `link_ratios` (origins by links, `NA` where either end is not observed or
#' the earlier value is 0), `averages` (a matrix, one row per average, one
#' column per link), `selected` (the age-to-age factors the projection
#' uses, per link), `tail`, `cdf` and `percent_developed` (per age, named
#' `"12-Ult"` and so on, as a [chain_ladder()] fit's). `as.data.frame()` gives Friedland's lower half: the
#' averages, then `selected` (with the tail as its last value), `cdf` and
#' `percent_developed`, one column per link and the last `"<age>-ult"`.
#'
#' @inheritParams chain_ladder_fit
#' @param column The column, for a triangle with several.
#' @param averages `NULL` for Friedland's six averages, or a named list of
#'   averages, each a list with `average` (`"volume"`, `"simple"`,
#'   `"regression"` or `"geometric"`) and optionally `n_periods`,
#'   `drop_high` and `drop_low`, as in [chain_ladder()]. `list()` shows
#'   none.
#' @param ptr A `DevelopmentExhibit` pointer; used internally.
#' @returns A `development_exhibit` object.
#' @seealso [ultimate_exhibit()] and [select_ultimates()] for the summary of
#'   the methods' ultimates.
#' @export
#' @examples
#' long <- data.frame(year = rep(2018:2021, 4:1),
#'                    age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'                    paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130))
#' tri <- triangle(long, "year", "age", "paid")
#' ex <- development_exhibit(tri, tail = 1.05)
#' ex@link_ratios
#' ex@averages
#' ex@cdf
#' as.data.frame(ex)
#'
#' # Selected factors and two averages of one's own.
#' development_exhibit(tri, ldf = c("12" = 1.45, "24" = 1.08, "36" = 1.03), ldf_kind = "ldf",
#'                     averages = list(all = list(average = "simple"),
#'                                     latest = list(average = "volume", n_periods = 2)))@averages
#' @name development_exhibit
development_exhibit_class <- S7::new_class(
  "development_exhibit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("DevelopmentExhibit"),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    ages = S7::new_property(S7::class_integer, getter = function(self) self@ptr$ages()),
    values = S7::new_property(S7::class_double, getter = function(self) {
      exhibit_matrix(self@ptr$values(), self@ptr$origins(), as.character(self@ptr$ages()))
    }),
    link_ratios = S7::new_property(S7::class_double, getter = function(self) {
      exhibit_matrix(self@ptr$link_ratios(), self@ptr$origins(), exhibit_links(self@ptr))
    }),
    averages = S7::new_property(S7::class_double, getter = function(self) {
      exhibit_matrix(self@ptr$averages(), self@ptr$average_names(), exhibit_links(self@ptr))
    }),
    selected = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$selected(), exhibit_links(self@ptr))
    }),
    tail = S7::new_property(S7::class_double, getter = function(self) self@ptr$tail()),
    cdf = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$cdf(), paste0(self@ptr$ages(), "-Ult"))
    }),
    percent_developed = S7::new_property(S7::class_double, getter = function(self) {
      stats::setNames(self@ptr$percent_developed(), paste0(self@ptr$ages(), "-Ult"))
    })
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

# A row-major vector as a matrix with these row and column names; NaN
# (not observed, or no average) becomes NA.
exhibit_matrix <- function(values, rows, cols) {
  values <- replace(values, is.nan(values), NA_real_)
  matrix(values, nrow = length(rows), ncol = length(cols), byrow = TRUE,
         dimnames = list(rows, cols))
}

# The labels of the links between ages, without the last "<age>-ult".
exhibit_links <- function(p) utils::head(p$link_labels(), -1L)

#' @rdname development_exhibit
#' @export
development_exhibit <- function(triangle, column = NULL, average = "volume",
                                sigma_interpolation = "log-linear", tail = 1, ldf = NULL,
                                ldf_kind = NULL, ldf_weight = 1, n_periods = NULL,
                                drop_high = 0, drop_low = 0, averages = NULL) {
  column <- fit_column(triangle, column)
  args <- development_args(average, sigma_interpolation, n_periods, drop_high, drop_low)
  pattern <- ldf_pattern(ldf, ldf_kind, ldf_weight)
  friedland <- is.null(averages)
  if (!friedland && (!is.list(averages) ||
                     (length(averages) && (is.null(names(averages)) || any(names(averages) == ""))))) {
    stop("averages must be NULL or a named list of averages", call. = FALSE)
  }
  specs <- lapply(names(averages), function(name) {
    a <- averages[[name]]
    if (!is.list(a) || is.null(a$average)) {
      stop(sprintf("average %s must be a list with an `average`", deparse(name)), call. = FALSE)
    }
    development_args(a$average, "log-linear", a$n_periods,
                     if (is.null(a$drop_high)) 0 else a$drop_high,
                     if (is.null(a$drop_low)) 0 else a$drop_low)
  })
  ptr <- rust_result(triangle@ptr$development_exhibit(
    column, args$average, args$sigma, args$excl, tail_ptr(tail), pattern, friedland,
    as.character(names(averages)), vapply(specs, function(s) s$average, ""),
    lapply(specs, function(s) s$excl)
  ))
  development_exhibit_class(ptr = ptr)
}

S7::method(print, development_exhibit_class) <- function(x, ...) {
  cat(sprintf("<development_exhibit> %d origins, %d ages, %d averages, tail %s\n",
              length(x@origins), length(x@ages), nrow(x@averages), format(x@tail)))
  print(round(as.data.frame(x), 3))
  invisible(x)
}

S7::method(as.data.frame, development_exhibit_class) <- function(x, ...) {
  p <- x@ptr
  n <- length(p$link_labels())
  avg <- x@averages
  rows <- rbind(cbind(avg, rep(NA_real_, nrow(avg))),
                selected = c(x@selected, x@tail), cdf = unname(x@cdf),
                percent_developed = unname(x@percent_developed))
  colnames(rows) <- p$link_labels()
  stopifnot(ncol(rows) == n)
  as.data.frame(rows, optional = TRUE)
}

#' Ultimate exhibit
#'
#' A summary of each method's ultimate per origin beside the claims to date
#' (Friedland, chapter 15, Exhibit I, sheets 1 to 6; Rust's
#' `UltimateExhibit`, `docs/design/reserving-v02.md`, decision 34). Each
#' method's IBNR is its ultimate less reported claims and its unpaid is its
#' ultimate less paid claims. [select_ultimates()] weights the methods into
#' a selected ultimate.
#'
#' Build it from a [triangle] (`reported` and `paid` name its columns, and
#' each origin's age is its latest over them) or from the claims to date
#' (`origin`, `age`, `reported` and `paid` as vectors, one value per
#' origin). A method is a fit of one segment with `@origins` and
#' `@ultimate` ([chain_ladder()], [mack()], [expected_loss()],
#' [bornhuetter_ferguson()], [cape_cod()] and the like), whose origins must
#' be the exhibit's, or a numeric vector of ultimates per origin; `NA` where
#' a method does not project (a blank cell of the book's summaries).
#'
#' Properties: `origins`, `ages`, `reported` and `paid` (`NULL` when not
#' given), `methods`, and data frames `ultimate`, `ibnr` and `unpaid`, one
#' column per method (`ibnr` `NULL` without reported claims, `unpaid`
#' without paid).
#'
#' @param x A [triangle], or `NULL` to give the claims to date as vectors.
#' @param reported,paid With a triangle, its columns of reported and paid
#'   claims (either may be `NULL`, not both); otherwise the claims to date
#'   per origin.
#' @param methods A named list of fits or numeric vectors of ultimates.
#' @param origin Without a triangle, the origin periods: Dates or
#'   whole-number years.
#' @param age Without a triangle, each origin's age in months at the
#'   valuation date.
#' @param origin_grain Without a triangle, the length of an origin period:
#'   `"Y"`, `"S"`, `"Q"` or `"M"`.
#' @param ptr An `UltimateExhibit` pointer; used internally.
#' @returns An `ultimate_exhibit` object.
#' @seealso [select_ultimates()], [development_exhibit()].
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
#'                    reported = c(100, 150, 120), paid = c(60, 140, 50))
#' tri <- triangle(long, "year", "age", c("reported", "paid"))
#' ex <- ultimate_exhibit(tri, reported = "reported", paid = "paid",
#'                        methods = list(reported = chain_ladder(tri, "reported"),
#'                                       paid = chain_ladder(tri, "paid")))
#' ex@ultimate
#' ex@ibnr
#'
#' # From the claims to date, with a method given by its ultimates.
#' ultimate_exhibit(origin = 2020:2021, age = c(24, 12), reported = c(150, 120),
#'                  methods = list(selected = c(150, 190)))@ibnr
#' @name ultimate_exhibit
ultimate_exhibit_class <- S7::new_class(
  "ultimate_exhibit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("UltimateExhibit"),
    origins = S7::new_property(S7::class_character, getter = function(self) self@ptr$origins()),
    ages = S7::new_property(S7::class_integer, getter = function(self) self@ptr$ages()),
    reported = S7::new_property(NULL | S7::class_double, getter = function(self) {
      exhibit_claims(self@ptr$reported(), self@ptr$origins())
    }),
    paid = S7::new_property(NULL | S7::class_double, getter = function(self) {
      exhibit_claims(self@ptr$paid(), self@ptr$origins())
    }),
    methods = S7::new_property(S7::class_character, getter = function(self) self@ptr$methods()),
    ultimate = S7::new_property(S7::class_data.frame, getter = function(self) {
      exhibit_frame(self@ptr, function(m) self@ptr$ultimate(m))
    }),
    ibnr = S7::new_property(NULL | S7::class_data.frame, getter = function(self) {
      if (!length(self@ptr$reported())) return(NULL)
      exhibit_frame(self@ptr, function(m) self@ptr$ibnr(m))
    }),
    unpaid = S7::new_property(NULL | S7::class_data.frame, getter = function(self) {
      if (!length(self@ptr$paid())) return(NULL)
      exhibit_frame(self@ptr, function(m) self@ptr$unpaid(m))
    })
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

# Claims to date named by origin, or NULL when the binding returns none.
exhibit_claims <- function(values, origins) {
  if (!length(values)) NULL else stats::setNames(values, origins)
}

# One column per method of `f(method)`, rows named by origin; NaN becomes NA.
exhibit_frame <- function(p, f) {
  cols <- lapply(p$methods(), function(m) {
    v <- rust_result(f(m), call = NULL)
    replace(v, is.nan(v), NA_real_)
  })
  names(cols) <- p$methods()
  out <- as.data.frame(cols, optional = TRUE)
  if (!length(cols)) out <- data.frame(matrix(nrow = length(p$origins()), ncol = 0L))
  rownames(out) <- p$origins()
  out
}

# Each method's ultimates per origin: a fit's, after checking its origins,
# or a numeric vector.
exhibit_ultimates <- function(name, method, origins) {
  if (is.numeric(method)) {
    if (length(method) != length(origins)) {
      stop(sprintf("method %s has %d ultimates for %d origins", deparse(name), length(method),
                   length(origins)), call. = FALSE)
    }
    return(as.double(method))
  }
  fit_origins <- tryCatch(method@origins, error = function(e) NULL)
  ultimate <- tryCatch(method@ultimate, error = function(e) NULL)
  if (is.null(fit_origins) || is.null(ultimate)) {
    stop(sprintf("method %s must be a fit with @origins and @ultimate, or numeric ultimates",
                 deparse(name)), call. = FALSE)
  }
  if (!identical(as.character(fit_origins), origins)) {
    stop(sprintf("method %s has origins %s, not the exhibit's %s", deparse(name),
                 paste(fit_origins, collapse = ", "), paste(origins, collapse = ", ")),
         call. = FALSE)
  }
  as.double(unname(ultimate))
}

#' @rdname ultimate_exhibit
#' @export
ultimate_exhibit <- function(x = NULL, reported = NULL, paid = NULL, methods = list(),
                             origin = NULL, age = NULL, origin_grain = "Y") {
  if (!is.list(methods) || (length(methods) &&
                            (is.null(names(methods)) || any(names(methods) == "")))) {
    stop("methods must be a named list", call. = FALSE)
  }
  if (!is.null(x)) {
    check_triangle(x)
    if (!is.null(origin) || !is.null(age)) {
      stop("give a triangle or origin and age, not both", call. = FALSE)
    }
    column <- function(v, arg) {
      if (is.null(v)) return(NULL)
      if (!is.character(v) || length(v) != 1) {
        stop(sprintf("with a triangle, %s must be NULL or one column name", arg), call. = FALSE)
      }
      v
    }
    ptr <- rust_result(x@ptr$ultimate_exhibit(column(reported, "reported"), column(paid, "paid")))
  } else {
    if (is.null(origin) || is.null(age)) {
      stop("without a triangle, give origin and age", call. = FALSE)
    }
    ym <- year_month(origin, "origin", 1L)
    claims <- function(v) if (is.null(v)) NULL else as.double(v)
    ptr <- rust_result(UltimateExhibit$from_claims(
      ym$year, ym$month, as.character(origin_grain), as.double(age), claims(reported),
      claims(paid)
    ))
  }
  origins <- ptr$origins()
  for (name in names(methods)) {
    ptr <- rust_result(ptr$with_method(name, exhibit_ultimates(name, methods[[name]], origins)))
  }
  ultimate_exhibit_class(ptr = ptr)
}

S7::method(print, ultimate_exhibit_class) <- function(x, ...) {
  cat(sprintf("<ultimate_exhibit> %d origins, methods: %s\n", length(x@origins),
              if (length(x@methods)) paste(x@methods, collapse = ", ") else "none"))
  print(x@ultimate)
  invisible(x)
}

#' Select ultimates by weighting methods
#'
#' The selected ultimate per origin, a weighting of several methods'
#' ultimates, with its IBNR and unpaid: Friedland's selected ultimate claims
#' (chapter 15, Exhibit I, sheet 2, column (11)) and chainladder-python's
#' `VotingChainladder` (Rust's `UltimateExhibit::select`,
#' `docs/design/reserving-v02.md`, decision 34).
#'
#' Each origin's weights must be at least 0 and sum to 1 (within 1e-9);
#' they are not rescaled, unlike `VotingChainladder`, which divides by
#' their sum. A method left out has weight 0, and a method with weight 0
#' may have no ultimate (`NA`) there; a positive weight on a missing
#' ultimate is an error.
#'
#' @param x An [ultimate_exhibit()], or a named list of fits, with
#'   `triangle` and `reported` or `paid` for the claims to date.
#' @param weights A method name (that method alone), or a named list or
#'   named numeric vector of method name to one weight for every origin or
#'   a weight per origin.
#' @param by_age Instead of `weights`, a data frame with a column `age` (in
#'   months) and one column per method: each origin takes the row of the
#'   oldest age not past its own; an origin younger than every age is an
#'   error.
#' @param triangle,reported,paid With a list of fits, the triangle and its
#'   reported and paid columns, as in [ultimate_exhibit()].
#' @param total Whether to end the table with a `"total"` row (the weights
#'   `NA` there).
#' @returns A data frame, one row per origin (and the total): `origin`,
#'   `age`, `reported` and `paid` when given, `ultimate`, `ibnr` and
#'   `unpaid` when defined, and each method's weight as `weight_<method>`.
#' @seealso [ultimate_exhibit()].
#' @export
#' @examples
#' long <- data.frame(year = c(2020, 2020, 2021), age = c(12, 24, 12),
#'                    reported = c(100, 150, 120), paid = c(60, 140, 50))
#' tri <- triangle(long, "year", "age", c("reported", "paid"))
#' fits <- list(reported = chain_ladder(tri, "reported"), paid = chain_ladder(tri, "paid"))
#' select_ultimates(fits, list(reported = c(1, 0.5), paid = c(0, 0.5)),
#'                  triangle = tri, reported = "reported", paid = "paid")
#'
#' # Weights by age: the paid method alone from 24 months.
#' ex <- ultimate_exhibit(tri, reported = "reported", paid = "paid", methods = fits)
#' select_ultimates(ex, by_age = data.frame(age = c(12, 24), reported = c(1, 0),
#'                                          paid = c(0, 1)))
select_ultimates <- function(x, weights = NULL, by_age = NULL, triangle = NULL, reported = NULL,
                             paid = NULL, total = TRUE) {
  if (!S7::S7_inherits(x, ultimate_exhibit_class)) {
    if (is.null(triangle) || (is.null(reported) && is.null(paid))) {
      stop("with a list of fits, give the triangle and its reported or paid column",
           call. = FALSE)
    }
    x <- ultimate_exhibit(triangle, reported = reported, paid = paid, methods = x)
  }
  p <- x@ptr
  n <- length(p$origins())
  if (!is.null(weights) && !is.null(by_age)) {
    stop("give weights or by_age, not both", call. = FALSE)
  }
  sel <- if (!is.null(by_age)) {
    if (!is.data.frame(by_age) || is.null(by_age$age)) {
      stop("by_age must be a data frame with a column `age`", call. = FALSE)
    }
    names <- setdiff(names(by_age), "age")
    w <- as.matrix(by_age[names])
    rust_result(p$select_by_age(as.double(by_age$age), names, as.double(t(w))))
  } else if (is.character(weights) && length(weights) == 1 && is.null(names(weights))) {
    rust_result(p$select_single(weights))
  } else if (is.null(weights)) {
    stop("give weights or by_age", call. = FALSE)
  } else {
    if (is.null(names(weights)) || any(names(weights) == "")) {
      stop("weights must be a method name or a named list of weights", call. = FALSE)
    }
    cols <- lapply(names(weights), function(m) {
      w <- as.double(weights[[m]])
      if (length(w) == 1) w <- rep(w, n)
      if (length(w) != n) {
        stop(sprintf("method %s has %d weights for %d origins", deparse(m), length(w), n),
             call. = FALSE)
      }
      w
    })
    rust_result(p$select_by_origin(names(weights), unlist(cols)))
  }
  selected_frame(sel, isTRUE(total))
}

# The table of a SelectedUltimates pointer, with a total row if asked.
selected_frame <- function(s, total) {
  origins <- s$origins()
  out <- data.frame(origin = origins, age = s$ages(), stringsAsFactors = FALSE)
  add <- function(name, v) if (length(v)) out[[name]] <<- v
  add("reported", s$reported())
  add("paid", s$paid())
  out$ultimate <- s$ultimate()
  add("ibnr", s$ibnr())
  add("unpaid", s$unpaid())
  names <- s$weight_names()
  w <- matrix(s$weights(), nrow = length(origins))
  for (k in seq_along(names)) out[[paste0("weight_", names[k])]] <- w[, k]
  if (total) {
    row <- lapply(out, function(v) NA)
    row$origin <- "total"
    row$age <- NA_integer_
    for (name in intersect(c("reported", "paid", "ultimate", "ibnr", "unpaid"), names(out))) {
      row[[name]] <- sum(out[[name]])
    }
    out <- rbind(out, as.data.frame(row, stringsAsFactors = FALSE, optional = TRUE))
  }
  out
}

#' The loss ratio of a new underwriting year
#'
#' The posterior predictive of an underwriting year that is not yet in the
#' triangle, the origin after its newest, for pricing a year not yet
#' written (`docs/design/reserving-bayes.md`, decision 28). Each simulation
#' takes a posterior draw of `fit` and from it the new origin's ultimate,
#' parameter and process uncertainty both.
#'
#' For a [bayes_bf_normalised_fit] the new origin's expected ultimate is a
#' gamma with cv `cv` and mean `s * apriori * premium`, `s` the draw's
#' common multiplier (1 without `common_cv`), and its ultimate adds the
#' fit's process error. The data reach the new year only through `s`:
#' without `common_cv` the new year is the prior, `Gamma(1 / cv^2, apriori)`
#' in loss ratio, whatever the triangle says; with a vague `common_cv` (say
#' 10) the triangle sets its level. A flat prior (`cv = Inf`) is an error.
#'
#' For a [meyers_fit] the new origin's level `logelr + alpha` is drawn as
#' `level` says and its ultimate is log-normal with sd `sigma[m]` (in CAY,
#' plus `rho` times the newest origin's residual). Meyers' models have no
#' hyperparameter for the origin effects: `"exchangeable"` (the default)
#' draws the level from a Student t fitted to the draw's origin levels
#' (needs three origins); `"prior"` takes Meyers' own prior
#' `N(0, origin_sd^2)`, too wide to price on at his `origin_sd` of 3.162.
#'
#' The result's patterns are each simulation's posterior development
#' pattern: [pattern_draws()] and [monthly_pattern_draws()] take the result
#' and give the new year's emergence, row `i` simulation `i` of
#' `loss_ratio`.
#'
#' @param fit A [bayes_bf_normalised_fit] or a [meyers_fit].
#' @param premium The new year's premium (its exposure for the normalised
#'   Bornhuetter-Ferguson), finite and positive.
#' @param n_sims The number of simulations.
#' @param seed The seed of the simulations.
#' @param level For a [meyers_fit]: `"exchangeable"` or `"prior"`.
#' @returns A `new_year_fit` with `origin` (the new origin's label),
#'   `premium`, and `loss_ratio` and `ultimate`, each a
#'   [predictive_distribution] with one component.
#' @param ptr Internal: an existing object to wrap.
#' @name bayes_new_year
#' @examples
#' long <- data.frame(
#'   year = c(2020, 2020, 2020, 2020, 2021, 2021, 2021, 2022, 2022, 2023),
#'   age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12),
#'   paid = c(100, 150, 165, 170, 110, 170, 180, 120, 175, 130),
#'   premium = c(200, 200, 200, 200, 220, 220, 220, 240, 240, 260))
#' tri <- triangle(long, "year", "age", c("paid", "premium"))
#' # A short run for the help page: the defaults (4 chains of 1000 draws, 10000
#' # simulations) are for real use.
#' fit <- bayes_bf_normalised(tri, "paid", "premium", apriori = 0.85, cv = 0.1,
#'                            common_cv = 10, chains = 4, tune = 300, draws = 300,
#'                            n_sims = 200)
#' year <- bayes_new_year(fit, premium = 280, n_sims = 200, seed = 7)
#' year@origin
#' mean(year@loss_ratio)
#' dim(monthly_pattern_draws(year, 48))
NULL

#' @rdname bayes_new_year
#' @export
new_year_fit <- S7::new_class(
  "new_year_fit",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("BayesNewYear"),
    origin = S7::new_property(S7::class_character, getter = function(self) self@ptr$origin()),
    premium = S7::new_property(S7::class_double, getter = function(self) self@ptr$premium()),
    loss_ratio = predictive_distribution,
    ultimate = predictive_distribution
  ),
  constructor = function(ptr) {
    S7::new_object(S7::S7_object(), ptr = ptr,
                   loss_ratio = predictive_distribution(ptr = ptr$loss_ratio()),
                   ultimate = predictive_distribution(ptr = ptr$ultimate()))
  }
)

#' @rdname bayes_new_year
#' @export
bayes_new_year <- function(fit, premium, n_sims = 10000, seed = 0,
                           level = c("exchangeable", "prior")) {
  premium <- single_number(premium, "premium")
  n_sims <- single_number(n_sims, "n_sims")
  seed <- single_number(seed, "seed")
  level <- match.arg(level)
  if (S7::S7_inherits(fit, bayes_bf_normalised_fit)) {
    ptr <- rust_result(fit@ptr$new_year(premium, n_sims, seed), call = sys.call())
  } else if (S7::S7_inherits(fit, meyers_fit)) {
    ptr <- rust_result(fit@ptr$new_year(premium, n_sims, seed, level), call = sys.call())
  } else {
    stop("fit must be a bayes_bf_normalised_fit or a meyers_fit", call. = FALSE)
  }
  new_year_fit(ptr = ptr)
}

#' A prior on the Bayesian Bornhuetter-Ferguson's development pattern
#'
#' A normal prior on each log share ratio `beta[d] = log(p[d] / p[1])` of
#' [bayes_bf_normalised()], with its own mean and standard deviation at each
#' age after the first, in place of the model's `N(0, development_sd^2)` on
#' every age (decision 29 of `docs/design/reserving-bayes.md`). The prior's
#' ages must be the triangle's ages; [industry_prior_at_age()] cuts an
#' industry prior to a younger triangle.
#'
#' Give either `mean` (the means of `beta[2]`, ..., `beta[m]`) or `shares`
#' (one incremental share per age, from which the means are
#' `log(shares[d] / shares[1])`); `sd` has one standard deviation per age
#' after the first, each positive and finite.
#'
#' Properties: `ages`, `mean`, `sd`, and `shares` and `percent_developed`
#' (the pattern at the prior means).
#'
#' This is Python's `PatternPrior`.
#'
#' @param ages Development ages in months, increasing whole numbers.
#' @param mean Means of the log share ratios after the first age, or `NULL`
#'   when `shares` is given.
#' @param sd Standard deviations of the log share ratios after the first
#'   age.
#' @param shares Incremental shares of the ultimate, one per age, or `NULL`
#'   when `mean` is given.
#' @returns A `pattern_prior` object.
#' @seealso [industry_prior()], [bayes_bf_normalised()].
#' @export
#' @examples
#' p <- pattern_prior(c(12, 24, 36), shares = c(0.5, 0.3, 0.2), sd = c(0.1, 0.2))
#' p@mean
#' p@percent_developed
pattern_prior <- S7::new_class(
  "pattern_prior",
  package = "prospicio",
  properties = list(
    ages = S7::class_double,
    mean = S7::class_double,
    sd = S7::class_double,
    shares = S7::class_double,
    percent_developed = S7::class_double
  ),
  constructor = function(ages, mean = NULL, sd, shares = NULL) {
    if (is.null(mean) == is.null(shares)) {
      stop("give either mean or shares", call. = FALSE)
    }
    values <- if (is.null(mean)) shares else mean
    for (arg in list(list(ages, "ages"), list(values, if (is.null(mean)) "shares" else "mean"),
                     list(sd, "sd"))) {
      if (!is.numeric(arg[[1]]) || anyNA(arg[[1]])) {
        stop(sprintf("%s must be a numeric vector", arg[[2]]), call. = FALSE)
      }
    }
    out <- reserving_result(pattern_prior_rust(as.double(ages), as.double(values), as.double(sd),
                                          is.null(mean)))
    S7::new_object(S7::S7_object(), ages = out$ages, mean = out$mean, sd = out$sd,
                   shares = out$shares, percent_developed = out$percent_developed)
  }
)

# A pattern_prior from the list IndustryPriorFit$pattern() returns.
new_pattern_prior <- function(out) pattern_prior(out$ages, mean = out$mean, sd = out$sd)

S7::method(print, pattern_prior) <- function(x, ...) {
  cat(sprintf("pattern_prior(ages = %s, mean = %s, sd = %s)\n",
              paste(x@ages, collapse = ", "),
              paste(format(x@mean, digits = 6), collapse = ", "),
              paste(format(x@sd, digits = 6), collapse = ", ")))
  invisible(x)
}

# The pattern prior's ages, means and sds as the Rust methods take them:
# NULL ages for none.
pattern_prior_args <- function(prior) {
  if (is.null(prior)) return(list(NULL, numeric(0), numeric(0)))
  if (!S7::S7_inherits(prior, pattern_prior)) {
    stop("pattern_prior must be a pattern_prior() or NULL", call. = FALSE)
  }
  list(prior@ages, prior@mean, prior@sd)
}

#' An industry prior for the Bayesian Bornhuetter-Ferguson
#'
#' The prior of [bayes_bf_normalised()] estimated from other companies'
#' triangles of the same line (decision 29 of
#' `docs/design/reserving-bayes.md`, #604): the mean ultimate loss ratio,
#' its spread between companies, its spread within a company, and a pooled
#' development pattern with its spread.
#'
#' Each company's chain ladder gives its pattern and each origin's ultimate
#' loss ratio `x[c, w]` (ultimate over premium). Only origins at least
#' `min_developed` developed by the industry pattern count. With `n[c]`
#' such origins and `xbar[c]` their mean, the estimators are moments of a
#' one-way random-effects decomposition on the natural scale:
#'
#' * `apriori` is the mean of the companies' `xbar[c]`, and `apriori_se`
#'   its standard error;
#' * `within_cv` is the origins' spread about their company's mean, as a
#'   cv: with `ratio = sum((x - xbar[c])^2) / sum((n[c] - 1) * xbar[c]^2)`,
#'   `within_cv^2 = ratio / (1 - ratio / nbar)`;
#' * `between_cv` is the companies' spread about `apriori` less what the
#'   within spread adds to each mean of `n[c]` origins;
#' * `process_cv` is the part of the within spread that the chain ladder's
#'   ODP scale explains (each company's Pearson scale over its ultimates).
#'
#' `cv` is the prior's cv of an origin's expected ultimate given its
#' company: `within_cv`, or with `subtract_process = TRUE` the within spread
#' less the process part, `sqrt(within_cv^2 - process_cv^2)`. On the
#' Schedule P panel the process part is often larger than the within spread
#' (the Pearson scale is inflated by the chain ladder's misfit), which
#' leaves no structural spread, so the default keeps the whole within spread.
#' `common_cv` is `between_cv`, the cv of [bayes_bf_normalised()]'s
#' common multiplier: the program is one more company, so its level is
#' uncertain by the companies' spread and its origins share that error.
#'
#' The pattern prior is the mean and standard deviation over companies of
#' each company's log share ratio at each age; a spread below 0.01 is set to
#' 0.01 with a warning, and an age only one company reaches has the vague
#' standard deviation 10. `percent_developed` is the percent developed at each
#' age at the pattern prior's means and `percent_developed_sd` the standard
#' deviation over the companies of their own percent developed there.
#'
#' A panel of fewer than `min_companies` companies raises a warning in the
#' `report`, whose other entries are `n_companies`, `n_companies_used`,
#' `n_origins_used`, `origins_used` (per company), `companies_by_age` (the
#' number of companies observed at each age after the first) and
#' `excluded` (the companies left out and why).
#'
#' * `industry_prior()` estimates the prior from a list of triangles, one
#'   per company, with `premiums` a list of one numeric vector of premium
#'   per origin for each; or from one triangle with a segment per company
#'   (keys such as the NAIC code) and an `exposure` column.
#' * `industry_prior_at_age()` cuts the prior to a triangle whose last age
#'   is `age`: `apriori` becomes the loss ratio developed to `age`, the
#'   pattern prior keeps the ages up to it and `tail_factor` is the factor
#'   from it to ultimate, which the user applies outside the model.
#' * `bayes_bf_industry()` fits [bayes_bf_normalised()] with the prior's
#'   `apriori`, `cv`, `common_cv` and pattern prior; the other arguments are
#'   those of [bayes_bf_normalised()]. `bayes_bf_industry_one_year()` is its
#'   one-year view, as [bayes_bf_normalised_one_year()].
#'
#' Errors: fewer than two companies with an origin developed far enough; a
#' premium list whose length is not the number of triangles, or a company's
#' premium that is not one per origin; a `min_developed` outside `[0, 1]`;
#' a company whose chain ladder cannot be fitted.
#'
#' This is Python's `IndustryPrior`.
#'
#' @param triangles A list of cumulative [triangle]s, one per company, or a
#'   triangle with one segment per company.
#' @param column Name of the loss column.
#' @param premiums With a list of triangles: a list of numeric vectors, each
#'   company's premium per origin.
#' @param exposure With one triangle of segments: the name of its premium
#'   column.
#' @param min_developed Least percent developed, by the industry pattern,
#'   of an origin that counts in the loss ratio moments.
#' @param min_companies Number of companies below which the report warns.
#' @param subtract_process Whether `cv` is the within spread less the
#'   process part.
#' @param prior An `industry_prior`.
#' @param age The last age, in months, of the triangle the cut prior is for.
#' @param triangle A cumulative [triangle] of the program to fit.
#' @param ... The other arguments of [bayes_bf_normalised()] (or
#'   [bayes_bf_normalised_one_year()]).
#' @param ptr An `IndustryPriorFit` pointer; used internally.
#' @returns `industry_prior()` and `industry_prior_at_age()` an
#'   `industry_prior`; `bayes_bf_industry()` a [bayes_bf_normalised_fit];
#'   `bayes_bf_industry_one_year()` a [bayes_one_year_fit].
#' @seealso [pattern_prior()], [bayes_bf_normalised()], [layer_share_prior()].
#' @export
#' @examples
#' company <- function(level) {
#'   long <- data.frame(year = rep(2018:2021, 4:1),
#'                      age = c(12, 24, 36, 48, 12, 24, 36, 12, 24, 12))
#'   share <- c(0.4, 0.3, 0.2, 0.1)[long$age / 12]
#'   long$paid <- ave(100 * level * share, long$year, FUN = cumsum)
#'   triangle(long, "year", "age", "paid")
#' }
#' prior <- industry_prior(lapply(c(0.6, 0.8, 0.7, 0.9), company), "paid",
#'                         premiums = rep(list(rep(100, 4)), 4), min_developed = 0)
#' c(prior@apriori, prior@between_cv, prior@within_cv)
#' prior@pattern@shares
#' prior@report$warnings
industry_prior_fit <- S7::new_class(
  "industry_prior",
  package = "prospicio",
  properties = list(
    ptr = S7::new_S3_class("IndustryPriorFit"),
    apriori = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$numbers()$apriori
    }),
    apriori_se = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$numbers()$apriori_se
    }),
    between_cv = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$numbers()$between_cv
    }),
    within_cv = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$numbers()$within_cv
    }),
    process_cv = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$numbers()$process_cv
    }),
    cv = S7::new_property(S7::class_double, getter = function(self) self@ptr$numbers()$cv),
    common_cv = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$numbers()$between_cv
    }),
    tail_factor = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$numbers()$tail_factor
    }),
    pattern = S7::new_property(S7::class_any, getter = function(self) {
      new_pattern_prior(self@ptr$pattern())
    }),
    percent_developed = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$percent_developed()
    }),
    percent_developed_sd = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$percent_developed_sd()
    }),
    company_loss_ratios = S7::new_property(S7::class_double, getter = function(self) {
      self@ptr$company_loss_ratios()
    }),
    report = S7::new_property(S7::class_list, getter = function(self) self@ptr$report())
  ),
  constructor = function(ptr) S7::new_object(S7::S7_object(), ptr = ptr)
)

S7::method(print, industry_prior_fit) <- function(x, ...) {
  cat(sprintf(paste0("industry_prior(apriori = %.4f, between_cv = %.4f, within_cv = %.4f, ",
                     "cv = %.4f, companies = %d)\n"),
              x@apriori, x@between_cv, x@within_cv, x@cv, x@report$n_companies_used))
  invisible(x)
}

#' @rdname industry_prior_fit
#' @export
industry_prior <- function(triangles, column, premiums = NULL, exposure = NULL,
                           min_developed = 0.5, min_companies = 10, subtract_process = FALSE) {
  if (!is.character(column) || length(column) != 1 || is.na(column)) {
    stop("column must be the name of a column", call. = FALSE)
  }
  if (!is.logical(subtract_process) || length(subtract_process) != 1 || is.na(subtract_process)) {
    stop("subtract_process must be TRUE or FALSE", call. = FALSE)
  }
  settings <- c(single_number(min_developed, "min_developed"),
                single_number(min_companies, "min_companies"), as.double(subtract_process))
  if (S7::S7_inherits(triangles, triangle)) {
    if (!is.null(premiums)) stop("with one triangle of segments, give exposure, not premiums",
                                 call. = FALSE)
    cols <- exposure_columns(triangles, column, exposure)
    ptr <- reserving_result(industry_prior_segments_rust(triangles@ptr, cols[1], cols[2], settings))
  } else {
    if (!is.list(triangles) || !all(vapply(triangles, S7::S7_inherits, logical(1), triangle))) {
      stop("triangles must be a list of triangles or one triangle with a segment per company",
           call. = FALSE)
    }
    if (!is.null(exposure)) stop("with a list of triangles, give premiums, not exposure",
                                 call. = FALSE)
    if (!is.list(premiums)) {
      stop("premiums must be a list of numeric vectors, one per triangle", call. = FALSE)
    }
    premiums <- lapply(premiums, function(p) {
      if (!is.numeric(p) || anyNA(p)) {
        stop("each of premiums must be a numeric vector", call. = FALSE)
      }
      as.double(p)
    })
    ptr <- reserving_result(industry_prior_rust(lapply(triangles, function(t) t@ptr), column,
                                           premiums, settings))
  }
  industry_prior_fit(ptr = ptr)
}

check_industry_prior <- function(prior) {
  if (!S7::S7_inherits(prior, industry_prior_fit)) {
    stop("prior must be an industry_prior()", call. = FALSE)
  }
}

#' @rdname industry_prior_fit
#' @export
industry_prior_at_age <- function(prior, age) {
  check_industry_prior(prior)
  industry_prior_fit(ptr = reserving_result(prior@ptr$at_age(single_number(age, "age"))))
}

#' @rdname industry_prior_fit
#' @export
bayes_bf_industry <- function(triangle, column, exposure, prior, ...) {
  check_industry_prior(prior)
  bayes_bf_normalised(triangle, column, exposure, apriori = prior@apriori, cv = prior@cv,
                      common_cv = prior@common_cv, pattern_prior = prior@pattern, ...)
}

#' @rdname industry_prior_fit
#' @export
bayes_bf_industry_one_year <- function(triangle, column, exposure, prior, ...) {
  check_industry_prior(prior)
  bayes_bf_normalised_one_year(triangle, column, exposure, apriori = prior@apriori,
                               cv = prior@cv, common_cv = prior@common_cv,
                               pattern_prior = prior@pattern, ...)
}
