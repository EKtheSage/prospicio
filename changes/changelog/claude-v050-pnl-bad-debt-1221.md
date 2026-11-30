### Aggregate and reinsurance

- A book placed with a `Panel` now splits its reinsurance bad debt by
  cover on a walk or a peel: each cover the panel places gets a
  `<cover> bad debt` leg in its own group, its share of each reinsurer's
  expected credit loss in proportion to its exposure on the cover, the
  collateral netted across the whole tower, so a layer's share is the
  same on both peels and the legs sum to the consolidated face's
  `reinsurance bad debt` row. This replaces the single `reinsurance bad
  debt` group of #1215 on those faces. `Book::occurrence_ledger` takes a
  panel whose lines are the same across the occurrence tier, and
  `Book::occurrence_peel` one whose bad debt is a fixed multiple of each
  layer's recovery (no collateral, no correlation). (#1226)
