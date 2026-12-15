library(prospicio)
source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))

# Check the installed help database on R versions that do not yet report
# arguments without usage in R CMD check. This includes S7 method pages.
pages <- tools::Rd_db("prospicio")
stopifnot(length(pages) > 0L)
missing_usage <- vapply(pages, function(page) {
  tags <- vapply(page, attr, character(1), "Rd_tag")
  "\\arguments" %in% tags && !("\\usage" %in% tags)
}, logical(1))
if (any(missing_usage)) {
  stop("Help pages with arguments but no usage: ",
       paste(names(pages)[missing_usage], collapse = ", "))
}
