### Reserving

- IFRS 17 measurement in R: `ifrs17_group()`, `paa_group()` and
  `reinsurance_held()`, rolled forward a period at a time with
  `roll_forward()` (each period's reconciliations as data frames) and saved
  with `ifrs17_to_json()` and `ifrs17_from_json()` in the JSON Python's
  `Ifrs17Group`, `PaaGroup` and `ReinsuranceHeld` read and write (#982).
