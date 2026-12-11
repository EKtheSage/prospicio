### Aggregate and reinsurance

- A tower document reads `null` as absent for every optional key, as it
  already did for most: the layer keys `pro_rata_time`, `allocation`,
  `ceding_commission` and `brokerage`, and a deduction's `inside_nmbf`,
  refused it, so a document written with unset options as `null` (as
  JavaScript's `JSON.stringify` writes them) now reads (#1332).
