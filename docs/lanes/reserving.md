# Reserving lane

**Session:** Local. **Owns:** `crates/prospicio-reserving/`, `validation/tests/reserving*.rs`, `docs/design/triangle.md`, `docs/design/reserving-v02.md`, `docs/design/reserving-bayes.md`, `docs/design/reserving-compartmental.md`, `docs/design/reserving-excess.md`, `docs/design/reserving-ifrs17.md`, `docs/design/reserving-ifrs17-measurement.md`, `docs/design/reserving-inflation.md`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/reserving.md](done/reserving.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next

- [ifrs17-measurement] #982 IFRS 17 measurement of a group of contracts: the GMM with the CSM and the loss component, the OCI option, the PAA, reinsurance held (`reserving-ifrs17-measurement.md`, PRs 1 to 6); waits for the user's decisions on the note
- [ifrs17-add-contracts] #982 `Group::add_contracts`: contracts added within the cohort's year at a weighted-average locked-in rate (B72(b), decision 6) (`reserving-ifrs17-measurement.md`)
- [ifrs17-group-bindings] #982 IFRS 17 PR 5, the Python and R bindings of `ifrs17::Group`, `paa::PaaGroup` and `reinsurance::ReinsuranceHeld` with their JSON state, then the guide (PR 6) (`reserving-ifrs17-measurement.md`)
