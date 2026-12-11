### Distributions and probability

- Vine copulas save and reload in the copula document, `risk_rs.copula`
  version 1, as two new families: `vine` for a C- or D-vine
  (`VineCopula`: `kind`, a 0-based `order`, `trunc_level` and the pair
  copulas by tree) and `r_vine` for an R-vine (`RVineCopula`: its 1-based
  R-vine `matrix` as vinecopulib writes it, `trunc_level` and the pair
  copulas). `AnyCopula` gains `Vine` and `RVine`, both types have
  `to_json`, and the reload draws the same numbers bit for bit. Python
  `to_json()` on `VineCopula` and `RVineCopula` and `copula_from_json`
  returning them; R `copula_to_json()` and `copula_from_json()` for vines.
  Recorded output changes: `attritional_losses` with a vine copula now
  records the vine's document in its provenance parameter `copula` and in
  its input hash, where it recorded `dimension d`, so such a run's input
  hash differs from before; its draws do not change (#1318).
