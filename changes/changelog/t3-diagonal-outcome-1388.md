### Reserving

- The outcome of a new diagonal: `CompletedTriangle::diagonal_outcome`
  compares the opening fit's completed triangle with the refitted one and
  gives, per origin and in total, the increment the opening fit expected,
  the increment that came, actual less expected, the opening and closing
  ultimates and the claims development result (opening less closing, so
  negative is adverse). It works for every fit with a completed triangle.
  Python: `CompletedTriangle.diagonal_outcome(closing)` returning
  `DiagonalOutcome`; R: `diagonal_outcome(opening, closing)` (#1388, #1411).
