---
type: Environment Fact
title: Styling the great-docs and pkgdown sites
description: Where each docs site takes a stylesheet and fonts, why great-docs' tables scrolled sideways, which selectors and variables carry each site's colours and dark mode, and how to check a stylesheet without the hour-long docs build.
tags: [environment, docs, python, r, rust, css]
status: stable
generated: { by: codex/local-session, at: 2026-12-27T10:03:00Z }
stale_after: 2027-06-27T00:00:00Z
sources:
  - id: great-docs
    resource: ../python/great-docs.yml
    title: The Python site's configuration (site.css, include_in_header)
  - id: pkgdown
    resource: ../R/prospicio/_pkgdown.yml
    title: The R site's configuration (template, bslib, light-switch)
  - id: python-css
    resource: ../python/docs-site.css
    title: The Python site's stylesheet
  - id: r-css
    resource: ../R/prospicio/pkgdown/extra.css
    title: The R site's stylesheet
  - id: docs-build
    resource: ../xtask/src/main.rs
    title: Site builds and shared assets
  - id: rust-css
    resource: ../xtask/site/rustdoc.css
    title: The Rust site's stylesheet
  - id: rust-head
    resource: ../xtask/site/rustdoc-head.html
    title: Browser icon on rustdoc pages
  - id: pkgdown-js
    resource: ../R/prospicio/pkgdown/extra.js
    title: Browser icon on pkgdown pages
---

# Styling the great-docs and pkgdown sites

Found on 2026-11-07 and 2026-11-08 with great-docs as installed in
`python/.venv` and pkgdown 2.2.1.

* **Wide tables.** great-docs wraps every table in `div.gd-table-scroll`
  (its `responsive-tables.js`) and sets `.gd-table-scroll > table { width:
  max-content; min-width: 100% }`. `max-content` lays each table out as
  wide as its longest row on one line, so the cells never wrap: the prose
  tables of the severity guide were 1,820, 1,623 and 1,558 px wide against a
  text column of at most about 850 px. Collapsing the sidebar would not have
  helped. `width: 100%` on the same selector lets them wrap; a table whose
  cells cannot wrap stays wider than the column and keeps the scroll box.
* **great-docs takes a stylesheet, not a theme file.** `site.css` in
  `great-docs.yml` (a path relative to `python/`) is copied into the build
  and listed after great-docs' own theme, so its rules win at equal
  specificity. A custom `.scss` added to `site.theme` is not copied, so the
  build cannot find it. Fonts go in `include_in_header`.
* **great-docs' colours are its own variables.** It sets `--gd-bg-primary`,
  `--gd-text-primary`, `--gd-code-bg`, `--gd-sidebar-bg`, `--gd-navbar-bg`
  and others on `html.quarto-dark, body.quarto-dark` (and the light set on
  `:root`). Reassigning those, in both modes, restyles most components at
  once. A few rules need a stronger selector: the floating sidebar
  (`body.quarto-dark #quarto-sidebar.gd-sidebar-float`) and inline code in
  dark mode (`body.quarto-dark :not(pre) > code`, a pink `#f0a0a0`). It also
  names Open Sans and Inter on `p`, headings, `.nav-link`, `.table` and the
  sidebar items, so a new face must be set on those selectors too.
* **great-docs' dark mode** follows `prefers-color-scheme` unless the
  visitor chose a mode, which it keeps in `localStorage` under
  `great-docs-theme`; `theme-init.js` sets `quarto-dark` or `quarto-light`
  on `<html>` and `data-bs-theme` before the page shows.
* **great-docs keeps sidebar sections open.** Its theme sets
  `#quarto-sidebar ul.collapse.sidebar-section { display: block !important;
  visibility: visible !important; height: auto !important }`, and its
  `sidebar-wrap.js` strips the collapse toggles only inside
  `.gd-ref-sidebar` (the reference pages). On the user guide the chevrons
  stay, so a click closed a section for Bootstrap's 0.35 s animation and the
  rule showed it again. `docs-site.css` hides
  `#quarto-sidebar ul.collapse.sidebar-section:not(.show)` with `!important`,
  a stronger selector. The R site (pkgdown) has no collapsible sidebar
  sections, and rustdoc's sidebar is its own.
* **pkgdown** loads `R/prospicio/pkgdown/extra.css` after Bootstrap, uses
  `R/prospicio/pkgdown/index.md` as the home page before the DESCRIPTION
  text (`^pkgdown$` is already in `.Rbuildignore`), and takes
  `template: light-switch: true` for a light and dark switch. Bootstrap 5.3
  puts `data-bs-theme` on `<html>` and on the navbar too, so token blocks
  must select `html[data-bs-theme=...]`; selecting any `[data-bs-theme]`
  element gives the navbar the other mode's colours.
* **Checking a stylesheet without the build.** `cargo xtask docs` executes
  the notebooks and takes about an hour. Instead, download a few live pages,
  add `<base href>` pointing at the live page and the stylesheet inline at
  the end of `<head>`, set the theme key in `localStorage` before the
  theme script runs, and screenshot them in a browser. Stylesheets loaded
  through `<base href>` are cross-origin, so `document.styleSheets` cannot
  list their rules; read the selectors from great-docs' `great-docs.scss`
  in the venv instead. The real build is checked from the `docs-site`
  artifact of CI's `docs` job.
* **Fences of several words.** The guides mark code that CI does not run
  with the info string `python no-run`. Pandoc's Markdown reader takes a
  bare info string of one word only, so on the Python site such a block
  was a paragraph (curly quotes and all) until `cargo xtask python` began
  staging it as `{.python .no-run}` (`fence_info` in `xtask/src/main.rs`).
  The source keeps the bare form, which `python/tests/test_guides.py` reads.
* **Navigation.** With `logo.show_title` enabled, great-docs 0.17 gives
  the logo and title separate links. Quarto applies `logo-href` to both
  and leaves `../index.html` unchanged on nested pages. The script in
  `include_in_header` resolves the landing page from the logo link
  (`.navbar-brand-logo`) at any depth. The title still links to the
  Python home page. A button hides `#quarto-sidebar` and widens
  `main.content` to `page-start`. The script saves that choice in
  `localStorage` under `prospicio-sidebar-hidden`. On the R site,
  `navbar: components:` in `_pkgdown.yml` takes a relative `href`.
* **Sticker and browser icon.** `cargo xtask` copies `prospicio.svg` and
  `favicon.svg` from `xtask/site/` to the root of each site. When
  `CARGO_TARGET_DIR` is set, rustdoc writes its site under that
  directory's `doc/`. The CSS can use paths relative to the stylesheet,
  including rustdoc's `theme.css` from `--extend-css`. A relative link in
  a shared HTML header resolves from the current page. To find the icon
  on nested pages, use the URL of pkgdown's `extra.js` or the
  `data-root-path` on rustdoc's `rustdoc-vars` meta tag.
* **Images on the R home page.** pkgdown 2.2.1 checks local `<img>` paths
  before `build_site()` returns. It also rejects a new output directory
  that already contains images but no `pkgdown.yml`. The R and Python
  home pages use the sticker as a decorative CSS background. This keeps
  the heading text and anchor intact, and lets `xtask` copy the shared
  images after each site builds.
* **Guides that run on the Python site.** A guide with the line
  `<!-- site: execute -->` is staged as a Quarto document (`executed` in
  `xtask/src/main.rs`) and run by great-docs' Quarto build with the
  `python3` Jupyter kernel of `python/.venv`. Quarto's last cell runs
  `%reset` and then prints a JSON line that Quarto parses; an IPython
  `post_run_cell` or `post_execute` hook that reads the cleared namespace
  fails there and prints its traceback into that cell, and the build stops
  with "Extra data: line 2 column 1". The hook in
  `docs/guides/site/figures.py` binds what it uses as default arguments.
  The run leaves Quarto's cache in `python/_freeze/` (gitignored); while
  that directory exists great-docs turns `freeze` on, so a later local
  build shows the cached output of an executed guide until it is deleted.
* **Figures that follow the mode.** One inline SVG per figure, with
  matplotlib's colours replaced by the site's CSS variables
  (`var(--p-ink)`, `var(--p-series-1)` and so on), follows the light and
  dark modes and the switch between them without a second image; Quarto's
  `renderings: [light, dark]` would need two drawings in each cell. Greys
  become `color-mix()` of the ink, so `"0.75"` stays a light grey in either
  mode.
* **Screenshots while the Browser pane is hidden.** A hidden pane paints
  nothing. Headless Edge takes one:
  `msedge --headless=new --user-data-dir=<new dir> --window-size=1200,900
  --virtual-time-budget=6000 --screenshot=<file> <url>`; great-docs reads its
  mode from `localStorage["great-docs-theme"]`, which a page on the same
  origin can set before it loads the guide in an iframe.
* **ggplot2 in the R twins.** `library(ggplot2)` after `library(prospicio)`
  masks prospicio's `layer()` (ggplot2 exports a `layer()` too; no other
  export of ggplot2 or gt clashes), and a later chunk then fails with
  "`data` must be a <data.frame>"; attach it with
  `library(ggplot2, exclude = "layer")`. Under `scale_x_log10()`,
  `geom_histogram(breaks = )` takes the edges in data units, not log10
  units. svglite quotes the face inside a single-quoted style attribute
  (`font-family: "Liberation Sans";`), so a rewrite of the face must take
  the quotes with it.
* **pkgdown's mode in a screenshot.** The R site's mode is the
  `data-bs-theme` attribute on `<html>`; a copy of the page with a script
  that sets it (and moves the element to check into `main`, since headless
  Edge does not scroll to it) shows either mode.
* **An executed R twin runs alone.** The R test harness attaches
  prospicio before it runs any twin, but the site renders each twin as its
  own article, with nothing attached. Four twins never called
  `library(prospicio)` and so failed only in the site build ("could not find
  function"). `R/prospicio/tests/test-guides.R` now fails on an executed
  twin without that line.
* **A guides-only PR never builds the site.** CI's `docs` job runs only when
  a PR touches the bindings, `python/`, `R/`, `xtask/` or `ci.yml`, so the
  first site build of a changed guide is the Pages build on `main`. Before
  merging guide changes, run `cargo xtask docs --no-tests` locally (about an
  hour on the local Windows machine) or `cargo xtask r --no-tests` for the R
  site alone.
* **matplotlib's backend in the Python harness.** On the local Windows
  machine, matplotlib in uv's CPython chooses TkAgg, whose Tcl files are not
  found, so a guide that drew figures failed now and then. The harness sets
  `MPLBACKEND=Agg` and closes each guide's figures.
* **Self-timed R twins.** `pir-portfolio-pricing.qmd` prints whether it ran
  under 15 s. Locally the unchanged twin took 15.8 s on one run and its new
  figures add about 4.7 s (ggplot2 renders each printed plot). CI's Linux
  runner passes it.
* **Checked tables.** A guide's great_tables `GT` on a block's last line, or
  a gt table as an R chunk's last value, prints in the guide tests as its
  column labels and formatted cells (`gt_text` in both harnesses), so a
  table's numbers are checked by the `text` block under it while the site
  shows the live table. Python reads the cells with great_tables'
  `_build_data("html")` (private in great_tables 1.1.0; HTML-escaped, with
  U+2212 for minus), R with `gt::extract_body(output = "grid")` (plain text,
  hidden columns left out). `fmt_scientific` writes `<sup>` markup into the
  cells, so a guide that needs scientific notation formats the strings
  itself.
