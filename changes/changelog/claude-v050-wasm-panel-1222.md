### Aggregate and reinsurance

- JavaScript: `Panel` gains `withDriver`, `applyTerm` and
  `byReinsurerTerm`, and `Tower` gains `applyTerm(events, nYears)`, which
  splits one event set into a term's years; they draw what the core draws
  for the same seed (#1222).
- `Tower::from_json_with_panel` and JavaScript's `Tower.fromJson` document
  that a `"panel"` that is `null` reads as no panel, as a missing key does,
  and that any other value that is not an object is refused; the error now
  says "the panel must be a JSON object, or null for none" (#1222).
- JavaScript (breaking): a seed given as a number (`EventSet.fromYears`,
  `Panel.apply`, `byReinsurer` and the new term methods) must be a safe
  integer, 0 to `Number.MAX_SAFE_INTEGER`; 2^53, which was accepted, now
  throws, since 2^53 + 1 reads as the same number (#1222).
