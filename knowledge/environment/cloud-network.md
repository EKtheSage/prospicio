---
type: Environment Fact
title: Cloud session network access
description: Which hosts the cloud environment reaches, which need allowlisting, and the OpenML host quirk.
tags: [environment, network, cloud, openml]
status: stable
generated: { by: claude-code/cloud-session, at: 2026-10-06T04:00:00Z }
stale_after: 2027-01-05T00:00:00Z
sources:
  - id: proxy
    resource: process:agent-proxy status endpoint ($HTTPS_PROXY/__agentproxy/status)
    title: Agent proxy status, 2026-10-05
  - id: settings
    resource: claude.ai cloud environment settings, Network access
    title: Environment "Default", Custom network access
    author: human:ekthesage
---

# Facts (2026-10-05)

* Network access is Custom with allowed domains `www.openml.org` and
  `api.openml.org`, added by the user; a running session picks up the
  change without restarting.[^settings]
* Package registries bypass the proxy: PyPI (`pypi.org`,
  `files.pythonhosted.org`), crates.io, npm, Go proxy. `pip install
  statsmodels` and `pip download bayesblend` work.[^proxy]
* `github.com` is reachable for `git clone` of public repositories.
* Bare `openml.org` is refused (CONNECT 403), though OpenML's metadata
  links to it; the same paths work on `www.openml.org` (see
  [freMTPL2](/datasets/fremtpl2.md)).
* CRAN: the user allowlisted `cloud.r-project.org` and
  `packagemanager.posit.co` on 2026-10-06, and the environment picked it up
  without a new session. Posit's binary URLs redirect to
  `rspm-sync.rstudio.com`, which stays refused, so install from source:
  `install.packages(..., repos = "https://cloud.r-project.org")`.
  `lightgbm` and `xgboost` build from source in about 15 minutes.
  On 2026-11-28 a session on the project's built-in environment found
  `cloud.r-project.org` refused (CONNECT 403), so it could not install
  `S7` and `testthat` and could not build or test the R package: the
  allowlist belongs to an environment, and a session on another one does
  not have it. R binding work then waits for an environment that allows
  CRAN, and CI checks the R side.
  Later that day the user moved the project to a default environment
  that allows `cloud.r-project.org` and `packagemanager.posit.co`. R is
  not preinstalled there: `apt-get install r-base-dev` (Ubuntu's archive,
  R 4.3.3) works, then `S7`, `testthat`, `roxygen2`, `pkgload` and
  `pkgdown` from `cloud.r-project.org` source, after
  `libuv1-dev libharfbuzz-dev libfribidi-dev libfontconfig1-dev
  libfreetype6-dev libpng-dev libtiff5-dev libjpeg-dev` for `fs`,
  `textshaping` and `ragg`; `cargo xtask generated` then runs whole.
* `www.ifrs.org` is refused (CONNECT 403, 2026-11-28), so the IFRS 17
  Illustrative Examples cannot be fetched from a cloud session; the user
  uploads the HTML instead.
* `www.federalreserve.gov` is refused (CONNECT 403, 2026-11-27), so the
  Federal Reserve's published Svensson curve (Gürkaynak, Sack and Wright,
  `feds200628.csv`), the parity target of `esg-dfa.md` validation 3, cannot
  be fetched from a cloud session. On 2026-11-29 a cloud session linked to
  the user's computer read it through the built-in browser there (a
  `fetch` of the CSV from the Board's own page) and transcribed the rows it
  needed, checked by their SHA-256 ([the dataset](/datasets/fed-svensson-gsw.md)).
* pkgdown's site build (`cargo xtask r`, last step) fails with CONNECT 403
  on a host it fetches; the R tests before it are unaffected.

[^settings]: Environment settings
[^proxy]: Agent proxy status
