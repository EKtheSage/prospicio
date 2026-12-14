---
type: Environment Fact
title: Which Python wheels got smaller with thin LTO
description: The dedicated wheel profile reduced Linux and macOS download sizes by 11 to 20 percent at the December 2026 comparison. Windows kept the smaller standard release build.
tags: [environment, python, cargo, ci, release]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T10:36:00Z }
stale_after: 2027-06-14T00:00:00Z
sources:
  - id: before
    resource: https://github.com/EKtheSage/prospicio/actions/runs/49063437957
    title: Scheduled release rehearsal on bbc4d476
  - id: trial
    resource: https://github.com/EKtheSage/prospicio/actions/runs/49260138133
    title: Release rehearsal with the wheel profile on all four platforms at 2be89e89
  - id: workflow
    resource: ../.github/workflows/release.yml
    title: Wheel build matrix and installed wheel tests
  - id: profile
    resource: ../Cargo.toml
    title: The wheel profile
---

# Which Python wheels got smaller with thin LTO

The [standard build](https://github.com/EKtheSage/prospicio/actions/runs/49063437957)
and the [profile trial](https://github.com/EKtheSage/prospicio/actions/runs/49260138133)
used the same Python package and Rust library sources. Both identify as
0.7.0 on the development branch. The second build inherits the release
profile, strips symbols, uses thin link-time optimization (LTO) and sets
one code generation unit. Both unwind on panic, as PyO3 expects.

| Target | Standard bytes | Trial bytes | Change | Standard seconds | Trial seconds |
|---|---:|---:|---:|---:|---:|
| Linux x86_64 | 15,794,142 | 14,026,130 | −11.2% | 379 | 508 |
| Linux aarch64 | 15,846,427 | 12,680,514 | −20.0% | 243 | 269 |
| macOS universal2 | 28,651,120 | 25,610,226 | −10.6% | 1,127 | 594 |
| Windows x64 | 14,595,582 | 14,982,483 | +2.7% | 683 | 795 |

Bytes are the downloaded `.whl` file size after extracting the GitHub
artifact. Seconds are the difference between the start and end timestamps
of the maturin action. These are single runs with different cache and
runner conditions. Repeat before drawing conclusions about build speed.

Use the dedicated profile for Linux and macOS. Windows keeps `--release`.
Its unpacked extension shrank from 43,895,808 to 41,859,072 bytes, but
the compressed wheel grew. Both Windows wheels installed and ran a
frequency and a two-stage reinsurance example in separate environments.
The workflow also installed and tested each wheel on its target.

To repeat, download the `wheels-*` artifacts of two non-tagged runs and
measure each wheel directly. Read the maturin step of each job from the
Actions jobs API. Record the toolchain, source revisions and cache state
when comparing elapsed times. R, Excel and the normal Rust release build
do not select this profile.
