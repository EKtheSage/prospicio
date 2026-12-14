# Reserving lane

**Session:** Local. **Owns:** `crates/prospicio-reserving/`, `validation/tests/reserving*.rs`, `docs/design/triangle.md`, `docs/design/reserving-v02.md`, `docs/design/reserving-bayes.md`, `docs/design/reserving-compartmental.md`, `docs/design/reserving-excess.md`, `docs/design/reserving-ifrs17.md`, `docs/design/reserving-ifrs17-measurement.md`, `docs/design/reserving-inflation.md`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/reserving.md](done/reserving.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next

- [munich-paper-settings] Revisit the Lloyd's Table 9 prediction errors if the authors' spreadsheets or run settings become available. The published percentage check and the simulation comparison in decision 39 give separate reference points.
- [munich-bootstrap-tail] the Munich chain ladder bootstrap with a tail on either column, now refused (`reserving-v02.md` decision 39 item 10)
- [munich-bootstrap-segments] the Munich chain ladder bootstrap over segments and with kept cell draws (`cells`), as the other bootstraps (`reserving-v02.md` decision 39 item 10)
- [munich-bootstrap-centring] whether to centre the Munich bootstrap's residuals, which takes its mean on Quarg and Mack's paid data from 4.4% above the point estimate to 3.6%; open for the user (`reserving-v02.md` decision 39 items 7 and 10)
- [link-exclusions-bindings] `exclude` in Python and R on the expected-loss methods, the development exhibit's selection, the development curves and R's `mack_one_year()` and `odp_one_year()` (whose re-reserving method cannot take a list yet), and a `kept` mask on `DevelopmentExhibit` (`reserving-v02.md` decision 40 item 11)
