### Reserving

- An intake report for a triangle (#1386, #1409): `Triangle::validate` lists
  every finding with its severity, kind, segment, column, origin and age
  (negative increments, interior missing cells, empty origins, paid above
  incurred, cells valued after the latest diagonal), and
  `Triangle::from_long_report` builds the triangle `from_long` builds and
  also reports the duplicate rows it summed. Python
  `Triangle.validate`, `Triangle.from_long_report` and
  `Triangle.from_frame_report`; R `validate_triangle()` and
  `triangle_report()`.
