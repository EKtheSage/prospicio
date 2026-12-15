### Distributions and probability

- Python's `distributions.from_scipy` turns a frozen continuous SciPy law
  into a `Custom` severity for layers, pricing and compound loss. It keeps
  the law's signed or non-negative support. SciPy is optional (#1369, PR #1464).
