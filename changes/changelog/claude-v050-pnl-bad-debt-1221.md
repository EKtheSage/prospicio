### Aggregate and reinsurance

- A book placed with a `Panel` now splits its reinsurance bad debt by
  cover on a walk or a peel: each cover the panel places gets a
  `<cover> bad debt` leg in its own group, its share of each reinsurer's
  expected credit loss in proportion to its exposure on the cover, the
  collateral netted across the whole tower, so a layer's share is the
  same on both peels and the legs sum to the consolidated face's
  `reinsurance bad debt` row. `Book::occurrence_ledger` takes a panel
  whose lines are exactly the same across the occurrence tier, and
  refuses a negative or non-finite annual cession. `Book::occurrence_peel`
  takes one whose bad debt is a fixed multiple of each layer's recovery
  (no collateral, no correlation on a reinsurer that can lose anything)
  where each row stays exact: bad debt on an occurrence layer needs every
  occurrence layer to cede a fixed share of each claim, and bad debt on
  an aggregate layer books its rows at the occurrence net's own atoms, so
  each row's mean foots on a grid that loses tail mass. (#1226)

### Breaking changes

- Aggregate (Rust): on a walk or a peel, a book with a `Panel` no longer
  has the single `reinsurance bad debt` group of #1215 after the covers;
  each cover's group carries its own `<cover> bad debt` leg instead, so a
  lookup of the `reinsurance bad debt` row, or of the group, on those
  faces finds nothing (the consolidated face keeps the row). A book with a
  panel whose premium, loss or expense is labelled `reinsurance bad debt`
  or `<layer> bad debt` is refused on every face (#1226).
