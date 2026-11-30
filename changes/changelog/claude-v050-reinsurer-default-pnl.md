### Aggregate and reinsurance

- `Book::panel` places a book's annual covers with a reinsurer `Panel`, and
  `Book::ledger` with a tower then books a `reinsurance bad debt` row: the
  panel's expected credit loss at each atom of the gross source,
  `(1 - R) (E - C)^+` times each reinsurer's probability of default given
  the atom's gross-loss rank (the one-factor model averaged exactly over
  the rank interval), so the row's mean is the expected credit loss that
  `Panel::apply` simulates. On a walk or a peel it is a buy group of its
  own after the covers; on the consolidated face an obligation of the net
  position. A ledger without a panel is unchanged. (#1215)
