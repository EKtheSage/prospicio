### Breaking changes

- Rust: `Provenance` has a new public field, `build: Option<String>`, so a
  struct literal of it needs `build: None` (or a value). `Provenance`'s
  `==` now compares every field but `build` (#1323).

### Distributions and probability

- `prospicio.__version__` in Python, the installed package's version
  (`importlib.metadata.version("prospicio")`); R has
  `packageVersion("prospicio")` (#1323).
- Provenance records name the build that made them when the release
  number does not: `build` is `"git:"` and the commit a Python or R
  library was built from, and none for a release build or a build without
  git. It is in Python's `provenance()` dict (`None` when absent), R's
  `provenance()` list (`NULL` when absent) and the saved documents, as the
  key `build` written only when known; no format version changes. Records
  that differ only in `build` compare equal in Rust and share streams. A
  Rust program can set its own with `provenance::set_build` (#1323).
