# Aggregate lane

**Session:** Cloud (the Probability session). **Owns:** `crates/prospicio-aggregate/`, `crates/prospicio-pricing/`, `validation/tests/aggregate.rs`, `validation/tests/pricing.rs`, `docs/design/aggregate.md`, `docs/design/pareto.md`, `docs/design/credibility.md`, `docs/design/ratemaking.md`, `docs/design/experience-rating.md`, `docs/design/time-value.md`, `docs/design/cat-inputs.md`, `docs/design/pnl.md`, `docs/design/casualty-exposure.md`, `docs/design/reinsurer-default.md`, `docs/design/esg-dfa.md`, `crates/prospicio-esg/`, `validation/tests/aggregate_esg.rs`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/aggregate.md](done/aggregate.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next
- [signed-compound] #1368 Compound a signed severity on a two-sided FFT window, support one-sided Panjer recursion and size, check and audit signed grids in Rust, Python and R. See `docs/design/distributions.md`.

- #1319 saved documents for event loss tables and year loss tables
- #1320 saved documents for payment patterns, cash flow terms and cat bonds
- #1322 version 2 of the event set document: the library versions and the stream scheme, and one rule for a large random number seed
- #1327 `PaymentPattern::new` keeps shares that already sum to 1 within rounding
- #1328 a deal run cannot write a document that its own reader refuses (patterns checked where they are set or saved)
- #1329 a tower with pro rata limit allocation is stamped with a format version of its own
- #1330 a deal scale's flat commission is written by the tower document, or cannot be set
- #1332 the tower reader reads `null` as absent for every optional layer key
- #1344 attritional losses from a loss ratio distribution and premium by class, each class with its own payment pattern
- #1331 the event set reader refuses `format_version` 0 (the other readers are in the Probability and Reserving lanes)
- [occurrence-ids-decisions] #1383 the user's answers to the open questions of `aggregate.md`, "One occurrence across classes (#1383)" (which layers read occurrence totals, a per-risk term inside the tower, the unit split of a simulated event, string ids, `contract_years` and `merge`), and the Excel and JavaScript lanes' occurrence ids if wanted
- [occurrence-ids-front-ends] #1383 occurrence ids in Excel (an occurrence column in its year loss table readers, `totals_and_maxima` on occurrence totals) and JavaScript (`EventSet.withOccurrenceIds`), if the user wants them; they belong to those lanes
