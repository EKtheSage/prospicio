# Guide prototypes for a single cumulative triangle with annual accident years.
# Only the two plot functions need ggplot2. See docs/guides/plotting-results.qmd.

check_plot_triangle <- function(tri) {
  if (tri@shape[1] != 1 || tri@origin_grain != "Y" || !tri@is_cumulative) {
    stop("Select one segment of a cumulative triangle with annual origins")
  }
}

# All cells in calendar order, including gaps. Supply a fit to show projections.
triangle_data <- function(tri, column, fit = NULL) {
  check_plot_triangle(tri)
  ages <- tri@development
  tail_age <- FALSE
  if (is.null(fit)) {
    values <- matrix(tri@values[1, column, , ], nrow = length(tri@origins))
    status <- ifelse(is.na(values), "missing", "observed")
  } else {
    full <- prospicio::completed(fit, tri, column)
    ages <- full@development
    tail_age <- full@has_tail_age
    values <- full@values
    status <- full@status
  }
  data.frame(
    origin = rep(tri@origins, each = length(ages)),
    development = rep(ages, length(tri@origins)),
    value = as.vector(t(values)), status = as.vector(t(status)),
    column = column, valuation = tri@valuation,
    tail = tail_age & ages == max(ages)
  )
}

# Draw amounts divided by divisor in the named unit. Keep the input values intact.
plot_triangle <- function(cells, unit, divisor = 1, digits = 1) {
  if (!is.finite(divisor) || divisor <= 0) stop("Use a finite positive divisor")
  ages <- sort(unique(cells$development))
  years <- sort(unique(cells$origin))
  labels <- as.character(ages)
  if (any(cells$tail)) labels[length(labels)] <- "Tail"
  cells$label <- paste0(sprintf("%.*f", digits, cells$value / divisor),
                        ifelse(cells$status == "projected", "*", ""))
  note <- if (any(cells$status == "projected")) "   * projected" else ""
  heading <- sprintf("Cumulative %s losses (%s) as of %s%s", cells$column[1], unit,
                     cells$valuation[1], note)
  shown <- cells[cells$status != "missing", ]
  ggplot2::ggplot(shown, ggplot2::aes(factor(development), origin)) +
    ggplot2::geom_tile(ggplot2::aes(fill = status), width = .96, height = .94, alpha = .16) +
    ggplot2::geom_text(ggplot2::aes(label = label), size = 3.1) +
    ggplot2::scale_x_discrete(limits = as.character(ages), labels = labels) +
    ggplot2::scale_y_discrete(limits = rev(years)) +
    ggplot2::labs(title = heading, x = "Development age (months)", y = "Accident year") +
    ggplot2::theme(panel.grid = ggplot2::element_blank(), legend.position = "none",
                   plot.title = ggplot2::element_text(size = 12))
}

# Divide the fits' ultimates and optional reported losses by the same earned premium.
loss_ratio_data <- function(tri, methods, basis, premium = "premium", reported = NULL) {
  check_plot_triangle(tri)
  if (!basis %in% c("gross", "net")) stop("Specify gross or net basis")
  if (!length(methods) || is.null(names(methods)) || anyNA(names(methods)) ||
      any(!nzchar(trimws(names(methods)))) || anyDuplicated(names(methods))) {
    stop("Give every method a distinct name")
  }
  years <- tri@origins
  latest <- prospicio::latest_diagonal(tri)
  earned <- latest[1, premium, ]
  if (any(!is.finite(earned) | earned <= 0)) {
    stop("Earned premium must be finite and positive in every year")
  }

  series <- list()
  for (name in names(methods)) {
    fit <- methods[[name]]
    if (!identical(fit@origins, years)) stop(name, " origins differ from the triangle")
    series[[paste(name, "ultimate")]] <- fit@ultimate
  }
  if (!is.null(reported)) series[["Reported to date"]] <- latest[1, reported, ]

  rows <- lapply(names(series), function(name) {
    losses <- series[[name]]
    if (length(losses) != length(years) || any(!is.finite(losses))) {
      stop(name, " needs one finite loss per year")
    }
    data.frame(
      origin = c(years, "All"), series = name,
      loss = c(losses, sum(losses)), premium = c(earned, sum(earned)),
      basis = basis, valuation = tri@valuation, row.names = NULL
    )
  })
  data <- do.call(rbind, rows)
  data$ratio <- data$loss / data$premium
  data
}

# Compare up to three series. The last group is the ratio of the totals.
plot_loss_ratios <- function(data) {
  labels <- unique(data$series)
  if (length(labels) > 3) stop("Show at most three series per panel")
  years <- c(sort(setdiff(data$origin, "All")), "All")
  data$series <- factor(data$series, levels = labels)
  heading <- sprintf("%s loss ratios as of %s", tools::toTitleCase(data$basis[1]), data$valuation[1])
  ggplot2::ggplot(data, ggplot2::aes(origin, ratio, colour = series, shape = series)) +
    ggplot2::geom_vline(xintercept = length(years) - .5, colour = "grey70") +
    ggplot2::geom_point(position = ggplot2::position_dodge(width = .6), size = 2) +
    ggplot2::scale_x_discrete(limits = years) +
    ggplot2::scale_y_continuous(labels = function(x) sprintf("%.0f%%", 100 * x)) +
    ggplot2::labs(title = heading, x = "Accident year", y = "Losses / earned premium",
                  colour = NULL, shape = NULL) +
    ggplot2::theme(legend.position = "bottom", legend.text = ggplot2::element_text(size = 9))
}
