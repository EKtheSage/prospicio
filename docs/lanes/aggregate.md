# Aggregate lane

**Session:** Cloud (the Probability session). **Owns:** `crates/prospicio-aggregate/`, `crates/prospicio-pricing/`, `validation/tests/aggregate.rs`, `validation/tests/pricing.rs`, `docs/design/aggregate.md`, `docs/design/pareto.md`, `docs/design/credibility.md`, `docs/design/ratemaking.md`, `docs/design/experience-rating.md`, `docs/design/time-value.md`, `docs/design/cat-inputs.md`, `docs/design/pnl.md`, `docs/design/casualty-exposure.md`, `docs/design/reinsurer-default.md`, `docs/design/esg-dfa.md`, `crates/prospicio-esg/`, `validation/tests/aggregate_esg.rs`

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/aggregate.md](done/aggregate.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next

- [970-other-loops] the rest of #970: the other simulation loops it lists, each to start from a benchmark as the tower did: `simulate_events` and `simulate_events_weighted` collecting a vector per year before flattening, `EventLossTable::simulate`, `Hawkes::annual_counts` and `event_set`, and `frontier_events`, `frontier_annual` and `frontier_grid` in `prospicio-pricing` (which has no rayon yet); the first three draw from `StreamRng` by year, so a parallel split keeps their seeded numbers
- [reinsurer-default-payout] default part way through a long payout: cumulative probabilities of default over a recovery pattern (`reinsurer-default.md` decision (e)); after #980
- [reinsurer-default-setoff] premiums and commissions owed to a defaulted reinsurer set off against its recoveries (`reinsurer-default.md` decision (c)); after #980
- [reinsurer-default-structural] a structural default model: a reinsurer fails when its share of an industry loss exceeds its capital (`reinsurer-default.md` decision (g)); after #980
- [reinsurer-default-tail] a systematic factor with tail dependence (t or Clayton) for wrong-way risk (`reinsurer-default.md` decision (g)); after #980
- [reinsurer-default-pnl] a reinsurance bad debt row in the P&L ledger (`pnl.md`) from the panel's expected credit loss; after #980
- [reinsurer-default-json] the panel in the tower's JSON, so the JavaScript and Excel front ends can use it (`serial.rs`); after #980
- [earned-short-rate] short-rate cancellation and audit premium adjustments (`primary-rating.md`, decision (d)); after #981
- [retro-deductible-dividend] large deductible and dividend plans from the charge and savings (`primary-rating.md`); after #981
- [esg-dfa] #983 an economic scenario generator (Vasicek, CIR, Hull-White, Svensson, inflation) in a new crate `prospicio-esg`, a multi-year projection in `prospicio-aggregate::dfa`, and finite-time ruin and capital breach on its paths (`esg-dfa.md`, PRs 1 to 6); waits for the user's decisions on the note
- [esg-svensson-gsw] #983 the Federal Reserve's Svensson curve (Gürkaynak, Sack and Wright, `feds200628.csv`) transcribed into `validation/reference/` with its generator, its parameters against its published zero yields and a fit to them (`esg-dfa.md` validation 3); `www.federalreserve.gov` is refused from cloud sessions, so a local session or an allowlist entry first
- [esg-bindings] #983 ESG PR 5, the Python and R bindings of `prospicio-esg` and `prospicio_aggregate::dfa` (scenarios and paths as matrices of simulations by steps or years), then the guide (PR 6, the Guides lane's file with the user's go-ahead) (`esg-dfa.md`)
