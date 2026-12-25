### Excel

- The add-in's panic messages no longer hold the folder paths of the
  machine that built it (#1473).
- The add-in built off Windows is linked with the linker that comes with
  Rust. Rust 1.101 with an older MinGW linker gave an add-in that
  crashed at the first bootstrap (#1473).

### Packaging

- On Windows the R package is linked with the linker that comes with
  Rust, because the one in Rtools45 breaks libraries built with Rust
  1.101 (#1473).
