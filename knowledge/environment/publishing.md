---
type: Environment Fact
title: Publishing to PyPI and crates.io
description: How the crates and the Python package package for the registries, what each registry's trusted publishing needs, and the name check.
tags: [environment, release, pypi, crates-io, maturin]
status: stable
stale_after: 2027-04-07T00:00:00Z
generated: { by: claude-code/cloud-session, at: 2026-10-07T12:00:00Z }
sources:
  - id: crates-rl
    resource: https://crates.io/docs/rate-limits
    title: crates.io, rate limits
  - id: v001
    resource: https://github.com/EKtheSage/prospicio/actions/runs/37720822127
    title: Release workflow run for v0.0.1
  - id: release
    resource: ../docs/release.md
    title: docs/release.md, the release checklist
  - id: workflow
    resource: ../.github/workflows/release.yml
    title: Release workflow
  - id: crates-tp
    resource: https://crates.io/docs/trusted-publishing
    title: crates.io, Trusted Publishing
  - id: v003
    resource: https://github.com/EKtheSage/prospicio/actions/runs/38807078590
    title: Release workflow run for v0.0.3
  - id: pypi-tp
    resource: https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/
    title: PyPI, creating a project through OIDC
  - id: npm-tp
    resource: https://docs.npmjs.com/trusted-publishers
    title: npm, Trusted publishing (read 2026-11-20 from the npm/documentation repository, again 2026-11-27)
  - id: npm-stage
    resource: https://docs.npmjs.com/staged-publishing
    title: npm, Staged publishing (read 2026-11-27)
  - id: v030
    resource: https://github.com/EKtheSage/prospicio/actions/runs/45864961313
    title: Release workflow run for v0.3.0, its npm job's attempts
---

# Facts

* On 2026-10-07 `prospicio` and `prospicio-core` returned 404 from the
  PyPI JSON API and the crates.io API, so the names were free. Check
  again before the first release: `curl -s -o /dev/null -w '%{http_code}'
  https://pypi.org/pypi/prospicio/json`, and
  `https://crates.io/api/v1/crates/prospicio` (crates.io wants a
  `User-Agent`).
* `cargo publish --workspace --dry-run` (cargo 1.90+) packages every
  publishable crate in dependency order and builds each from its package
  against a temporary local registry, so it checks the workspace before
  any crate is on crates.io. All 11 crates passed on 2026-10-07; the
  packages are 11 kB to 117 kB, far under the 10 MB limit.[^release]
* Repeating a dry run for the same unpublished version can reuse old
  source from Cargo's temporary registry. On Windows with Cargo 1.98.1,
  the 0.8.0 `prospicio-prob` archive included `Grid::zero_index` and
  agreed with the checkout. The copy of `src/grid.rs` under
  `CARGO_HOME/registry/src` for that temporary registry lacked the
  method. With fresh `CARGO_HOME` and `CARGO_TARGET_DIR` directories,
  the extracted source matched the archive and all 12 crates passed
  the dry run. Use separate directories for successive candidates of
  the same version.[^release]
* A path dependency must also carry a `version` for `cargo publish`; the
  `prospicio-*` entries in `[workspace.dependencies]` repeat the workspace
  version for that reason.
* crates.io trusted publishing is set per crate and only for a crate that
  already exists, so the first upload needs an API token with the
  `publish-new` scope.[^crates-tp] PyPI instead takes a *pending publisher* for a
  project that does not exist yet, but that does not reserve the name
  until the first upload.[^pypi-tp]
* `maturin sdist` with `include = [{ path = "prospicio/**/*", format =
  "sdist" }]` copies whatever is in `python/prospicio`, including a local
  `prospicio_native.abi3.so` and `__pycache__`. Build the sdist from a
  clean checkout, as the release workflow does.[^workflow]
* `PyO3/maturin-action@v1` installs the current stable Rust in the
  manylinux container, but on a macOS or Windows runner it builds with
  the runner image's own Rust unless it is told otherwise. On 2026-12-25
  both images still had 1.100.1, below the workspace's 1.101, so
  `release.yml` runs `dtolnay/rust-toolchain@stable` first
  (#1473).[^workflow]
* The sdist holds the workspace `Cargo.toml`, `Cargo.lock` and the crates
  the Python binding depends on (not `prospicio-nn`, `prospicio-r`,
  `validation` or `xtask`), and builds a wheel on its own.
* The Python tests pass against an installed wheel when run as `pytest
  tests` from `python/`: pytest puts `python/tests` on `sys.path`, not
  `python/`, so the installed package is the one imported. The docstring
  test of `prospicio.boosting` needs LightGBM, so the wheel test installs
  the `dev` dependency group (`uv pip install --group dev`).
* The first release, v0.0.1 (2026-10-08), published to PyPI from the
  workflow at the first try. crates.io refused it twice. First with `400
  Bad Request: A verified email address is required to publish crates`:
  the account needs a verified email before any upload. Then, after five
  new crates, with `429 Too Many Requests: You have published too many new
  crates in a short period of time`, with a retry time about 10 minutes
  out: crates.io limits how fast *new* crate names are created (a burst,
  then about one every 10 minutes; versions of existing crates are not
  limited this way).[^crates-rl] An 11-crate first release therefore takes about an
  hour.[^v001]
* Rerunning a failed `cargo publish --workspace` job does not resume: it
  starts again from `prospicio-core`, which now exists, and fails on it.
  The remaining crates were published one at a time with `cargo publish
  -p <crate>` from a checkout of the tag, in dependency order
  (`-glm`, `-pricing`, `-reserving`, `-bayes`, `-nn`, then `prospicio`).[^v001]
* After v0.0.1 the `CARGO_REGISTRY_TOKEN` secret was deleted and the token
  revoked (2026-10-11). From v0.0.2 the `crates-io` job takes only the
  short-lived token from trusted publishing, so publishing any crate
  without a trusted publisher fails, a new one included; a new crate is
  published once by hand first (`docs/release.md`).
* v0.0.2 (2026-10-12) went to PyPI at the first try, but crates.io
  refused the token exchange: `400 ... The Trusted Publishing config for
  repository `EKtheSage/prospicio` does not match the environment
  `crates-io` in the JWT. Expected environments: `crates.io``. The
  crates' trusted publishers named the environment `crates.io`, the
  workflow `crates-io`; the environment must match exactly. The
  exchange fails before any upload, so after the user corrected the 11
  configs, rerunning only the failed job (`gh run rerun <id> --failed`)
  published all 11 crates. A rerun uses the workflow as of the tag, so the
  fix belongs on crates.io, not in `release.yml`.
* v0.0.3 (2026-10-15) went to PyPI (an sdist and four wheels) and all 11
  crates on crates.io at the first try.[^v003] A cloud session did the
  release PR, merged it and ran the dry run (`workflow_dispatch` through
  the GitHub API), but its `git push origin v0.0.3` came back `HTTP 403`:
  the session's git proxy lets it push only its own branch, and the GitHub
  tools it has cannot create a tag. The owner pushed the tag from their
  own machine. Plan a cloud-session release so the last step, the tag, is
  the owner's.

[^crates-rl]: crates.io, rate limits
[^v001]: Release workflow run for v0.0.1
[^v003]: Release workflow run for v0.0.3

## npm (the JavaScript package, #576)

The package `prospicio` on npm is `target/wasm/pkg`, built by `cargo xtask
wasm` from `crates/prospicio-wasm`; `release.yml`'s `npm-package` job
builds it on every run and the `npm` job publishes it on a tag. What npm's
trusted publishing needs, as its documentation stood on 2026-11-20:

- npm 11.5.1 or later and Node 22.14.0 or later; the workflow uses Node 24
  with `registry-url: https://registry.npmjs.org`, `permissions: id-token:
  write` and plain `npm publish`. No token or `NODE_AUTH_TOKEN`.
- The trusted publisher is added in an existing package's settings
  (organization or user, repository, workflow filename, optional
  environment name, allowed actions), so a new package's first version is
  published by hand. Up to 10 trusted publishers per package.
- A new trusted publisher configuration must complete its first publish
  within 2 days or it expires; npm does not check the fields when they are
  saved.
- Only cloud-hosted runners. For a workflow run through `workflow_call` or
  `workflow_dispatch`, npm checks the calling workflow's name.
- Provenance is attached automatically for a public package published
  from a public repository.
- Found on the v0.3.0 tag (2026-11-26 and 27):[^v030] a trusted publisher
  that lapsed unvalidated makes `npm publish` fail with `404 Not Found -
  PUT https://registry.npmjs.org/prospicio`; once re-added, the sign-in
  and the provenance work but a publisher created after 2026-09-03 allows
  only `npm stage publish` unless its *Allowed actions* tick `npm
  publish`, and a plain `npm publish` fails with `403 OIDC permission
  denied for this action`.[^npm-tp] The expiry applies only to a
  publisher that has never completed a publish.
- Staged publishing (npm 11.15.0 or later; Node 24 shipped 11.19.1 on
  2026-11-27): `npm stage publish` needs no 2FA and puts the version in
  the package's *Staged Packages*; a maintainer approves it there or with
  `npm stage approve <stage-id>`, with 2FA, and it goes public with the
  tag it was staged with (`latest` by default, fixed once staged).[^npm-stage]
  The user chose on 2026-11-27 to publish directly instead (`npm
  publish` ticked on the trusted publisher, as the *Allowed actions* row
  of `docs/release.md`, one-time setup, step 3, lists), so the workflow does not stage.

The name `prospicio` was free on npm on 2026-11-20 (`npm view prospicio`
returned 404). `npm pack --dry-run` on the 0.1.0 build lists 18 files, 1.6
MB packed and 5.1 MB unpacked (three copies of the 1.5 MB module, one per
target). The `npm` job is skipped until the repository variable
`NPM_PUBLISH` is `true` (`docs/release.md`, one-time setup, step 4).
