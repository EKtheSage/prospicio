### Reserving

- R preserves `munich_bootstrap(t = triangle)` and the `e` and `ex`
  abbreviations of `exposure` in `odp_one_year()` and `mack_one_year()`.
  Use the full names `terminal_sigmas` and `exclude` in those calls.
  Multi-year ODP and Mack paths report an error for rank correlation,
  which reorders one-year draws across segments (#1275, #1393, #1448).
