---
type: Environment Fact
title: Building and testing the Excel XLL without Excel
description: How the 64-bit XLL cross-builds from Linux with MinGW, what it imports, and how a fake Excel under Wine exercises the C API.
tags: [environment, excel, xll, windows, wine]
status: stable
generated: { by: claude-code/cloud-session, at: 2026-11-05T12:00:00Z }
verified: { by: process:ci, at: 2026-12-15T06:27:00Z }
stale_after: 2027-06-15T00:00:00Z
sources:
  - id: probe
    resource: ../xtask/tests/xll.rs
    title: Strict XLL build with missing and failing tools
  - id: bundle
    resource: ../xtask/src/xll_tests.rs
    title: Bundle replacement and checksum tests
  - id: omitted
    resource: ../crates/prospicio-xll/tests/cat_omitted_arguments.rs
    title: Direct calls with omitted worksheet arguments
  - id: design
    resource: ../docs/design/xll.md
    title: xll.md, the XLL design note
  - id: workbook
    resource: ../crates/prospicio-xll/harness/make_workbook.py
    title: The workbook and the generated EVT examples
  - id: harness
    resource: ../crates/prospicio-xll/harness/fake_excel.c
    title: The fake-Excel smoke test
---

# Facts

* The cloud container has no MinGW or Wine by default; `apt-get install
  gcc-mingw-w64-x86-64 wine64` installs both (Ubuntu 24.04, Wine 9.0;
  checked 2026-10-15), and `rustup target add x86_64-pc-windows-gnu` adds
  the Rust target. `cargo xtask xll` sets
  `CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc`
  itself.[^design]
* The GNU-target XLL imports only system DLLs (KERNEL32, msvcrt, ntdll,
  USERENV, WS2_32, bcryptprimitives, api-ms-win-core-synch): Rust's std
  links libgcc statically, so nothing from MinGW ships with it. Release
  and stripped it was about 3.6 MB at eight functions (2026-10-15).
* Sizes on the GNU target, stripped: 11.0 MB at 68 functions
  (2026-11-04), 9.7 MB of it with `lto = "fat"` and one codegen unit
  (`opt-level = "s"` on top saved nothing more). At 114 functions
  (2026-11-05) 16.2 MB; with their 98 old names (xll.md decision 47)
  16.3 MB, 24.6 MB unstripped, 14.0 MB with LTO and 5.8 MB of that
  gzipped. Of the 13.3 MB of code the wrappers are 5% (`prospicio_xll`,
  671 KB); `rustfft` is 16%, its f64 kernels three times over (scalar
  731 KB, SSE 631 KB, AVX 828 KB); generic `core` and `alloc` code 26%;
  `prospicio-reserving` 12%; the Bayesian stack with the GLMs and the
  thread pool (`nuts-rs`, `prospicio-bayes`, `-glm`, `-models`, `faer`,
  `rayon`) about 17%. So removing functions barely shrinks it unless a
  whole engine goes. Measured with `x86_64-w64-mingw32-nm -S
  --size-sort -C` on the unstripped DLL, grouped by the first crate path
  in each symbol. `cargo xtask xll` with LTO took 5 minutes on a cloud
  container, Wine smoke test included.
* `cargo xtask xll` sets `trim-paths = "object"` (stable since Rust
  1.101). Built with thin LTO on 1.101.0, the add-in named 153 source
  files under the build machine's folders without it and none with it,
  at 19.8 MB either way (2026-12-25, #1473). To check a build: `strings -n 6
  target/xll/prospicio.xll | grep -E '/home/|/root/'` prints nothing.
* Rust 1.101 turned on native thread-local storage for
  `x86_64-pc-windows-gnu` (`has-thread-local` in the target
  specification, absent in 1.100.1). GNU ld before 2.44 writes 32-bit
  base relocations onto the TLS offsets, so a DLL that Windows does not
  load at its preferred address crashes at the first thread-local read.
  The add-in linked with ld 2.41 had 168 such relocations and died in
  `PRO.RES.ODP`. With rustc's LLD it has none and passes every
  fake-Excel check (2026-12-25, #1473). The R package had the same
  exposure under Rtools45 (ld 2.43), so `tools/rust-check.R` writes
  `src/rust-lld.specs`. The Python wheel is built with MSVC and is not
  affected.
* Ubuntu's MinGW GCC has the path of its linker built in, so
  `-fuse-ld=lld` with `-B` is accepted and ignored. A specs file with a
  `*linker:` entry works.
* In a cloud session where `TMPDIR` is set, Ubuntu 24.04's Wine 9.0
  aborts on every program with `free(): invalid pointer`. Run
  `env -u TMPDIR cargo xtask xll --strict` (2026-12-25).
* xlfRegister's macro type (its sixth argument) 0 registers a function
  that calculates on a sheet but is not listed in the Insert Function
  dialog; 1 is a listed worksheet function, 2 a command. That is
  Microsoft's xlfRegister table as remembered, and Excel-DNA registers a
  hidden function the same way
  ([its reference](../references/excel-async-udfs.md));
  `learn.microsoft.com` was not reachable from the cloud session on
  2026-11-05, and Excel 365 has not yet confirmed whether formula
  autocomplete also leaves a macro type 0 name out. The add-in registered its old names that way
  in #746 and dropped them before a release (xll.md decision 47).
* An XLL finds Excel through `GetProcAddress(GetModuleHandle(NULL),
  "MdCallBack12")`, so any host executable that exports `MdCallBack12`
  can load and drive it. `harness/fake_excel.c` does that: built with
  MinGW and run under Wine (`WINEDEBUG=-all wine fake_excel.exe
  prospicio.xll`), it checks every `xlfRegister` call and RAA's Mack
  totals through real XLOPER12 values.[^harness] Wine's first run prints a
  harmless `syswow64\rundll32.exe` warning while it creates `~/.wine`.
* Under Wine the release XLL runs `PRO.RES.ODP` on RAA with 20,000
  simulations in about 0.2 s (177 ms, checked 2026-10-16), so the
  bootstrap's 1,000,000 cap is about 10 s, the longest one recalculation
  can take.
* On GitHub's `ubuntu-24.04` runner the XLL workflow's build job (apt
  install of MinGW and Wine, the release build, the Wine smoke test, the
  workbook and the artifact) took about two minutes (checked 2026-10-16,
  PR #284). Wine runs headless there with no display. `python3 -m pip
  install` puts packages in the user site on that runner, which
  `python3 -I` leaves out, so the workbook script runs without `-I`.
  By 2026-12-04 the job took 3 to 7 minutes on pushes to `main` (runs
  47317490259, 47275557089 and 47158181878), of which `cargo xtask xll`
  with fat link-time optimization on one codegen unit was 2 to 2.6
  minutes and the rest mostly the apt install.
* `cargo xtask xll --strict` requires a successful `--version` from
  `x86_64-w64-mingw32-gcc` and, outside Windows, `wine`. Without the
  flag a local build can skip the test host when those tools are
  unavailable. A GNU cross-build still needs a working linker.[^probe]
* `cargo xtask xll bundle` builds a fresh folder beside the previous one
  and hashes the actual copy of the add-in after any signing. A failed
  workbook or checksum step leaves the previous folder in place.[^bundle]
* The workbook imports `ArrayFormula` from `openpyxl.worksheet.formula`.
  With openpyxl 3.0.10, `import openpyxl` succeeds but that import fails.
  Version 3.1.0 writes the workbook. The task checks the required import
  in `python3` and `python` before trying `uv` with `openpyxl>=3.1`.
  Versions 3.1.0 and 3.1.5 generated the same 7,014 formulas, including
  285 spilling formulas, across 38 sheets on Windows.[^workbook]
* The Windows workbook and the one from Linux XLL run 49462090868
  (`0092d52a`) agreed on every formula. Two generated Burr quantiles,
  `EVT!A499` and `EVT!A619`, differed by at most 2.3e-16. Running the
  original script on Windows reproduced the Windows values. Compare
  formulas and use a tolerance for numeric inputs across hosts.[^workbook]
  The Windows test host registered 168 functions and passed 104 checks.
  The workbook itself called 157 distinct functions.[^harness]
* A cloud session cannot download Actions logs or artifacts: both are
  served from `*.blob.core.windows.net`, which its egress proxy refuses.
  The job's steps and annotations come from the API
  (`actions/jobs/<id>`, `check-runs/<id>/annotations`).
* `harness/fake_excel.c` calls each export through a function pointer
  of a fixed arity (`Fn7`, `Fn10`, ...), so appending an argument to a
  worksheet function needs its call sites there widened too. A call with
  fewer arguments than the export takes is undefined behaviour under the
  x64 calling convention: the add-in reads stack garbage as the missing
  `XLOPER12 *` arguments. On 2026-10-29 the smoke test still passed with
  `pro_res_cl` and `pro_res_bf` called two and four arguments short, so a green
  smoke test does not prove the arities agree; `tests/catalogue.rs`
  checks `xll.rs` against `FUNCTIONS`, not the harness. Real Excel always
  passes every registered argument.[^harness]
* The Rust catalogue fills in omitted arguments with `Grid::missing()`
  before calling a worksheet function. A direct call to the same Rust
  function bypasses that step. The year loss statistics, exceedance
  curves and tower helpers accept shorter slices and return the same
  grids as the catalogue. This includes the argument counts before the
  optional occurrence column.[^omitted]
* XLOPER12 is 32 bytes on 64-bit Windows: a 24-byte value union (its
  largest member is `flow`) and the 4-byte `xltype`, padded.
