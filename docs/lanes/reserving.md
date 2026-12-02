# Reserving lane

**Session:** Local. **Owns:** `crates/prospicio-reserving/`, `validation/tests/reserving*.rs`, `docs/design/triangle.md`, `docs/design/reserving-v02.md`, `docs/design/reserving-bayes.md`, `docs/design/reserving-compartmental.md`, `docs/design/reserving-excess.md`, `docs/design/reserving-ifrs17.md`, `docs/design/reserving-ifrs17-measurement.md`, `docs/design/reserving-inflation.md`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/reserving.md](done/reserving.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next
- #1246 the bootstraps keep each cell's standard deviation and percentiles by default, without keeping the draws (`reserving-v02.md` decision 38 item 7; 0.5.0)
- #1247 a completed triangle with cell percentiles from the Bayesian models, the draws only on request, one PR per model (decision 38; 0.5.0)
- #1248 a completed triangle with cell percentiles from the ODP GLM and the APC GLM (decision 38; 0.5.0)
- #1249 a completed triangle from Clark, Munich, the paid-incurred chain and the count methods, and Mack's standard error per cell (decision 38; 0.5.0)
- #1250 completed triangles over segments and for latest-diagonal fits (decision 38; 0.5.0)
- #1253 the completed triangle in Python and R (decision 38; 0.5.0)
- [bayes-completed-rest] #1247 the completed triangle from `BayesBf`, `BayesBfNormalised`, `HierarchicalBf`, Meyers' CRC, CSR and CAY, and `Compartmental` (paid and the second response; its cell tables stay), one PR per model, as `BayesOdp` does (decision 38 item 13; 0.5.0)
- [completed-1249-rest] #1249 a completed triangle from Clark, Munich (paid and incurred), the paid-incurred chain and the count methods, one PR each, after Mack's per-cell standard error (decision 38; 0.5.0)
