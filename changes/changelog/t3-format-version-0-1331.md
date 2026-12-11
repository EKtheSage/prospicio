### Fixes

- The readers of event sets, triangles, predictive distributions and
  reserving fits (and so of the IFRS 17 group states, which read through
  them) now refuse a document stamped `format_version` 0, as the other
  readers already did; no writer ever wrote one. They share the other
  readers' check, so a missing, 0 or newer version is refused with the
  same message, `format_version 0; this build reads 1 to 1` (#1331).
