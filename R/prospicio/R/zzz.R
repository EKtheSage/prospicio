# The package's S7 hooks (#1261). This file collates last, after every
# method registration in the other files (the `Collate` field, which
# roxygen2 writes from the `@include` tags, ends with it).
#
# S7_on_load() registers the methods this package defines on generics of
# other packages: `print`, `summary`, `mean`, `quantile`, `predict` and the
# other base and stats S3 generics. S7_on_unload() takes them out again, so
# that unloadNamespace() and pkgload::load_all() leave no stale methods.
# S7_on_build() runs once, at the top level when the package is built: it
# removes the placeholders that `S7::method<-` leaves in the namespace for
# those external generics, so the namespace does not embed copies of them.

.onLoad <- function(libname, pkgname) {
  S7::S7_on_load()
}

.onUnload <- function(libpath) {
  S7::S7_on_unload()
}

S7::S7_on_build()
