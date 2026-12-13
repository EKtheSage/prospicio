---
type: Environment Fact
title: Python reference links in great-docs
description: How a qualified inventory entry maps to a rendered Python page and how to handle unqualified method names.
tags: [environment, docs, python]
status: stable
generated: { by: codex/local-session, at: 2026-12-13T01:44:00Z }
verified: { by: process:pytest, at: 2026-12-13T01:44:00Z }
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
modules and the native type stub. Set `source.path` in `great-docs.yml`.
The maintenance site uses `source.branch: maintenance/0.7` because line
numbers in the stub differ from those on `main`.[^config]

On a case-insensitive filesystem, writing `pricing.Price.qmd` overwrites
`pricing.price.qmd`. Before Quarto renders the site, the pricing hook
uses the same great-docs renderer to write the class to
`pricing.Price-class.qmd` and restore the function. The normal
case-sensitive build keeps the original names.[^pricing]

The regression test exercises the generated HTML, including a guide
on Windows, and checks that running the step twice leaves the same
output. Authored links keep their original markup.[^tests]

[^render]: xtask/site/python_links.py
[^tests]: python/tests/test_docs_reference_links.py
[^config]: python/great-docs.yml
[^pricing]: xtask/site/pricing_pages.py
