# Aggregate lane

**Session:** Cloud (the Probability session). **Owns:** `crates/prospicio-aggregate/`, `crates/prospicio-pricing/`, `validation/tests/aggregate.rs`, `validation/tests/pricing.rs`, `docs/design/aggregate.md`, `docs/design/pareto.md`, `docs/design/credibility.md`, `docs/design/ratemaking.md`, `docs/design/experience-rating.md`, `docs/design/time-value.md`, `docs/design/cat-inputs.md`, `docs/design/pnl.md`, `docs/design/casualty-exposure.md`, `docs/design/reinsurer-default.md`, `docs/design/esg-dfa.md`, `crates/prospicio-esg/`, `validation/tests/aggregate_esg.rs`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/aggregate.md](done/aggregate.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next

- [reinsurer-default-payout] default part way through a long payout: cumulative probabilities of default over a recovery pattern (`reinsurer-default.md` decision (e)); after #980
- [reinsurer-default-setoff] premiums and commissions owed to a defaulted reinsurer set off against its recoveries (`reinsurer-default.md` decision (c)); after #980
- [reinsurer-default-structural] a structural default model: a reinsurer fails when its share of an industry loss exceeds its capital (`reinsurer-default.md` decision (g)); after #980
- [reinsurer-default-tail] a systematic factor with tail dependence (t or Clayton) for wrong-way risk (`reinsurer-default.md` decision (g)); after #980
