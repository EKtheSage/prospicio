---
type: Environment Fact
title: Python reference and guide links in great-docs
description: How API inventory entries and links in guides map to the rendered Python and R sites and to repository files.
tags: [environment, docs, python]
status: stable
generated: { by: codex/local-session, at: 2026-12-14T23:42:00Z }
verified: { by: process:pytest, at: 2026-12-14T23:42:00Z }
sources:
  - id: render
    resource: ../xtask/site/python_links.py
    title: Resolve links in the rendered site
  - id: tests
    resource: ../python/tests/test_docs_reference_links.py
    title: test_rendered_api_links
  - id: pricing
    resource: ../xtask/site/pricing_pages.py
    title: Keep the price function and Price class distinct
  - id: guides
    resource: ../xtask/site/guide_links.py
    title: Resolve guide destinations before rendering
  - id: guide-tests
    resource: ../python/tests/test_docs_guide_links.py
    title: Exercise staged links and numbered sections
  - id: config
    resource: ../python/great-docs.yml
    title: Python reference index
---

# Links in generated Python pages

The great-docs 0.17.0 inventory uses qualified fragments such as
`#prospicio.reserving.Triangle.from_long`. The rendered page uses
`#from_long`. A page for a class or a function needs no fragment.
On Windows a guide can also link to `reference/` from inside
`user-guide/`, one level below the site root.[^config]

Several classes define `from_long`. The inventory can send readers
from a triangle to an event set. It can even turn the time parameter
`t` in the discounting example into a link to the Pareto distribution.
After rendering, `cargo xtask python` keeps a short member name on its
own page when that section exists. Otherwise it restores plain inline
code. A qualified member such as `Tower.apply` links to the matching
section of the named class. Quarto turns the method heading
`__eq__` into `eq__` and the property heading `C` into `c`.
The method and property lists use the shorter names only when
the page has those sections.[^render]

The Python project starts in `python/`. A generated Source link needs
the full repository path `python/prospicio` to reach both the Python
modules and the native type stub. Set `source.path` in `great-docs.yml`.[^config]

On a case-insensitive filesystem, writing `pricing.Price.qmd` overwrites
`pricing.price.qmd`. Before Quarto renders the site, the pricing hook
uses the same great-docs renderer to write the class to
`pricing.Price-class.qmd` and restore the function. The normal
case-sensitive build keeps the original names.[^pricing]

The regression test exercises the generated HTML, including a guide
on Windows, and checks that running the step twice leaves the same
output. The API pass leaves authored links alone.[^tests]

# Links between guides

A source link to a Python guide uses `.md`. On the site, great-docs stages
an executed guide as `.qmd`. The same `.qmd` name in the source can mean
the guide's R twin. Leaving both destinations unchanged can send a reader
to Markdown or back to the same Python page.[^guides]

The pre-render step links to the sibling HTML page for a Python guide
and to `../../r/articles/` for an R twin. Resolve other source files from
`docs/guides/` for a guide and `examples/` for a notebook. Files use the
GitHub blob URL and directories use the tree URL.[^guides]

GitHub keeps the number in `#4-quota-share`. Quarto renders `4. Quota
share` with the ID `quota-share`. After rendering, shorten the fragment
only if the target page lacks the numbered ID and has the shorter
one. Keep a genuine numbered ID when both exist. The collected site
checks links from R articles against the same Python sections, leaving
links to other R articles alone.[^render][^guide-tests]

[^render]: xtask/site/python_links.py
[^tests]: python/tests/test_docs_reference_links.py
[^guides]: xtask/site/guide_links.py
[^guide-tests]: python/tests/test_docs_guide_links.py
[^config]: python/great-docs.yml
[^pricing]: xtask/site/pricing_pages.py
