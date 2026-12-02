---
type: Environment Fact
title: Building and testing the JavaScript package (WebAssembly)
description: What the wasm-bindgen build of crates/prospicio-wasm needs, how its tests run under Node, and the quirks found building it (the pinned tool, serde-wasm-bindgen ignoring unknown fields, f64 arguments converting any value, Rayon without threads, the node test runner).
tags: [environment, bindings, wasm, javascript, ci]
status: stable
stale_after: 2027-05-20T00:00:00Z
generated: { by: claude-code/cloud-session, at: 2026-11-20T06:00:00Z }
sources:
  - id: design
    resource: ../docs/design/wasm.md
    title: Design note, the JavaScript package
  - id: crate
    resource: ../crates/prospicio-wasm/Cargo.toml
    title: The binding crate's manifest, with the wasm-bindgen pin
  - id: xtask
    resource: ../xtask/src/main.rs
    title: cargo xtask wasm
  - id: session
    resource: process:cloud-session, branch claude/wasm-package (#576)
    title: First build of the package, 2026-11-20
---

# Building and testing the JavaScript package

`crates/prospicio-wasm` is the `wasm-bindgen` front end over the crates in
the WASM scope (`docs/design/wasm.md`). These are the facts found building
it.

## What a machine needs

- `rustup target add wasm32-unknown-unknown`.
- The `wasm-bindgen` command-line tool at exactly the version of the
  `wasm-bindgen` crate, which the crate's manifest pins with `=`:
  `cargo install wasm-bindgen-cli --version <pin> --locked` (about three
  minutes). It installs `wasm-bindgen` and `wasm-bindgen-test-runner`. A
  tool at another version refuses the module with a schema-version error.
- Node 20 or later on the path. Nothing from npm: there is no
  `node_modules` and no bundler in the build.

## Commands

- `cargo test -p prospicio-wasm --target wasm32-unknown-unknown` runs the
  Rust tests under Node. `.cargo/config.toml` sets the runner for that
  target to `wasm-bindgen-test-runner`.
- `cargo xtask wasm` builds the release module (fat LTO, one codegen unit:
  1.53 MB, 0.51 MB gzipped on 2026-11-20), writes the `bundler`, `node` and
  `web` glue into `target/wasm/pkg` with a `package.json`, and runs
  `crates/prospicio-wasm/js/package.test.mjs` and `completed.test.mjs`
  (#1274; it also runs `completed.example.mjs`) with `node --test`. The
  release build takes under a minute on 16 cores.
- `cargo clippy -p prospicio-wasm --target wasm32-unknown-unknown
  --all-targets -- -D warnings`. `-D warnings` reaches the workspace crates
  it depends on, built on their default features, which no other job
  lints: it found `push_combined` in `prospicio-reserving` unused without
  the `bayes` feature.
- CI's `wasm` job runs these three when the `changes` job's `wasm` output
  is true (the binding crate, a crate in the WASM scope or
  `prospicio-glm` and `prospicio-models`, which `prospicio-reserving`
  depends on unconditionally and so links into the package, the data the
  tests read, xtask, `.cargo/`, the manifests or ci.yml), on pull requests and on
  the nightly and manual runs. `cargo xtask check --changed` reads the same
  filter (`xtask/src/check.rs`) and runs them when it matches, skipping
  with a note when Node, the pinned `wasm-bindgen` or the target is missing.

## Quirks

- Assigning a property named `__proto__` to a plain object (`Reflect.set`, as
  `convert::Obj::set` does) sets the object's prototype instead of adding
  a property, so a caller's key column of that name vanished from a result.
  `Obj::own` defines an own data property (`Object.defineProperty`), which
  `convert::table` uses for every key and value column (#1274).

- **`serde-wasm-bindgen` ignores unknown fields.** Reading a JavaScript
  object into a struct, it looks up the fields the struct declares and
  never visits the others, so `#[serde(deny_unknown_fields)]` does nothing
  and a mistyped option is silently the default. The crate checks the
  object's keys against each options struct's `Fields::FIELDS` first.
- **Whole numbers arrive as integers.** A JavaScript number that is a safe
  integer is given to serde as an `i64`, so an untagged enum of a year
  (`i32`) or text, and a `u64` seed, read from plain numbers.
- **An `f64` argument converts whatever it is given.** The glue of an
  exported function's `f64` or `Option<f64>` argument converts the value as
  `Number(x)` does before Rust sees it, so `"2"` arrives as 2, `true` as 1,
  `false` and `null` as 0 (`null` as `None` for an `Option<f64>`), and only
  a `BigInt` throws (a `TypeError`). A check in Rust on the `f64` cannot
  refuse them. An argument that must be a number (a seed, a count of
  years) is taken as a `JsValue` and read with `JsValue::as_f64`, which is
  `Some` only for a number primitive; the crate throws a `js_sys::TypeError`
  for anything else, which needs a `Result<_, JsValue>` return, since a
  `JsError` is always a plain `Error`. `unchecked_param_type = "number"`
  and `unchecked_optional_param_type = "number"` keep the `.d.ts` at
  `nYears: number` and `seed?: number`; an omitted optional argument
  arrives as `undefined` (#1228).
- **A `BigInt` seed reads in an options object but not as an argument.**
  The options that `serde-wasm-bindgen` reads (`simulateEvents`) take a
  `u64` seed from a safe-integer number or from a `BigInt` up to 2^64 - 1;
  a seed argument takes a number only (#1222, #1228).
- **Typed arrays are accepted as sequences.** A `Float64Array` or
  `Uint32Array` reads into a `Vec` like a plain array.
- **A `Vec<f64>` argument converts each element.** The glue of an
  exported function's `Vec<f64>` argument copies a plain array into a
  `Float64Array`, converting each element as `Number(x)` does, so
  `["1", null, true]` arrives as `[1, 0, 1]` and `"a"` as `NaN`
  (checked under Node on `Panel.withDriver`, 2026-12-01). An argument whose
  elements must be numbers is taken as a `JsValue` and read element by
  element with `JsValue::as_f64`; `StructuralPanel`'s `industryLoss`
  does so and throws a `TypeError` naming the index (#1242).
- **A `&str` argument stringifies.** The glue of a `&str` argument
  encodes what it is given with `TextEncoder.encode`, which converts
  with `String(x)`, so `withLine(1, ...)` and `withLine(null, ...)` would
  name a reinsurer `"1"` or `"null"` and `undefined` an empty name
  (PR #1258's review). A name that must be a string is taken as a
  `JsValue` and read with `JsValue::as_string`, which is `None` for
  anything but a string primitive; `StructuralPanel.withLine` does so for
  both names and throws a `TypeError`, and reads its line as a number
  above 0 and at most 1 with a `RangeError` outside it.
- **Rayon without threads.** `wasm32-unknown-unknown` has no threads;
  Rayon's global pool then runs on the calling thread. The ODP bootstrap's
  draws and a tower's cessions equal the native ones bit for bit, since
  each simulation has its own random stream.
- **A WASM test has no file system.** The tests read the parity files of
  `validation/reference/` with `include_str!`.
- **`node --test <directory>`** in Node 22 treats the directory as a
  module and fails; the task names the test file.
- **Node's glue is CommonJS.** `wasm-bindgen --target nodejs` writes
  `require` calls, and the package is `"type": "module"`, so `node/` gets
  its own `package.json` with `"type": "commonjs"`.
- **`wasm-opt` is not used.** Binaryen is not installed in the cloud
  container or in CI; the size above is without it.
