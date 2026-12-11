### Aggregate and reinsurance

- A tower document reads `null` as absent for every optional key, as it
  already did for most: the layer keys `pro_rata_time`, `allocation`,
  `ceding_commission` and `brokerage`, and a deduction's `inside_nmbf`,
  refused it, so a document written with unset options as `null` (as
  JavaScript's `JSON.stringify` writes them) now reads (#1332).
- A tower whose layer allocates its limit pro rata (`"allocation":
  "pro_rata"`) is saved at the new tower format version 14, with or
  without a panel, so that an older build refuses the document rather
  than apply the limit in event order without an error. A build that
  reads up to version 13 refuses a document stamped 14; documents
  written before keep reading (#1329).
- A deal scale's flat commission (`DealScale::commission` set to
  `Commission::Flat`) is saved in the tower document as the deal key
  `"ceding_commission"`, at tower format version 14; it was dropped, so
  the reloaded deal had no commission. A deal with both
  `"ceding_commission"` and `"sliding_scale"` is refused (#1330).
