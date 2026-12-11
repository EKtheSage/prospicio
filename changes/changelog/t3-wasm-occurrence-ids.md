### Bindings

- JavaScript: occurrence ids on event sets (#1383, #1407).
  `EventSet.withOccurrenceIds(ids)` makes the losses of a year with one id
  one occurrence, a storm across two classes say, so that `Tower.apply`
  reads the occurrence's total and splits its cession back pro rata, as
  the core does; `null` or `undefined` is a loss of its own, and an id is
  a whole number from 0 to `Number.MAX_SAFE_INTEGER`. With it the
  `hasOccurrenceIds` getter, `occurrenceIds(year)` and
  `occurrenceCounts()`.
