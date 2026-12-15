# Design note: RNG streams

Status: **Draft for review; core implemented** · Phase 0 · Depends on: `distributions.md` (sampling by inverse transform)

## Goal

Every result is bit-identical regardless of thread count, and any single
simulation can be replayed from `(seed, stream id)`.

## What exists (Phase 0)

`prospicio_core::StreamRng::new(seed, stream)`:

- **Generator:** ChaCha20 (original 64-bit block counter, 64-bit nonce
  layout) from `rand_chacha`, pinned to an exact version in the workspace.
- **Key:** the 64-bit `seed` expanded to 256 bits with SplitMix64. We own
  this step, so a `rand_core` update cannot change it.
- **Stream:** the stream id is the ChaCha nonce. Each stream holds 2^64
  blocks (2^70 bytes).
- **Sub-streams:** `substream(k)` returns sub-stream `k` of the stream,
  which starts at block `k · 2^32` (stream allocation, item 3).
- **Uniforms:** `next_open01()` returns `(k + 0.5) / 2^53` for the top 53
  bits `k`, so values are strictly inside `(0, 1)` and safe for any quantile
  function.
- **Tests:**
  - golden values of streams and sub-streams, reproduced independently
    with Python's `cryptography` ChaCha20 by
    `validation/scripts/stream_rng_golden.py`;
  - the same results from Rayon pools of 1, 4 and 16 threads;
  - the same lognormal draws pinned in Rust, Python and R tests.

Because the construction is standard ChaCha20, any language with a ChaCha20
implementation can regenerate a stream for audit.

## Stream allocation scheme (`chacha20/sim-index/v1`)

1. **One stream per outer simulation index.** Simulation `i` uses stream
   `i` and nothing else touches it. This is the unit the Rayon outer loop
   parallelizes over.
2. **Within a simulation, draws are consumed in a documented order**, e.g.
   for the ODP bootstrap: residual resampling for every cell in
   origin-major order, then process variance per future cell. The order is
   part of the model's spec and changes only with a stability-log entry
   and a new id in the samplers record (see the stability policy), not
   with a scheme bump.
3. **Sub-streams** for models that need independent pieces within one
   simulation (for example, per-event severities when the event count is
   random). Built (2026-12-10): `StreamRng::substream(k)`, `k` a `u32`,
   returns a new generator with the same key and stream id whose block
   counter starts at `k · 2^32` (word `k · 2^36` of `rand_chacha`'s
   `set_word_pos`). That gives 2^32 sub-streams of 2^32 blocks (256 GiB,
   2^35 `u64` draws) each, so adding draws to one piece never shifts
   another. Decisions:
   - The position is absolute: it does not depend on what the parent has
     drawn, and the parent does not move, so a model can take its pieces
     from one simulation's generator in any order.
   - Sub-stream 0 is the stream's own start: `substream(0)` draws what
     `StreamRng::new(seed, stream)` draws, so a model that keeps its first
     piece on sub-stream 0 keeps that piece's draws.
   - The index is a `u32`, so the limit of 2^32 sub-streams is a type,
     not a check.
   - A sub-stream that draws past its 2^32 blocks runs on into the next
     one; the last, `k = u32::MAX`, wraps to sub-stream 0, as the 64-bit
     block counter cycles. This is documented, not checked (a check would cost a branch on
     every draw); open question 3 keeps the width under review.
   - Golden test: `rng::tests::substream_is_pinned`, reproduced
     independently by `validation/scripts/stream_rng_golden.py` (the
     `cryptography` package's 16-byte nonce is the 64-bit block counter
     then the 64-bit stream id, the same layout), which also reproduces
     `output_is_pinned`.

   Used by (2026-12-10): `Hawkes::event_set`, whose year's times come
   from sub-stream 0 (so the times and `annual_counts` are as before) and
   its losses from sub-stream 1, loss `j` of the year from that
   sub-stream's `j`-th uniform. The times take a random number of
   uniforms (a Poisson count of immigrants, then a Poisson count of
   children for each event), so before this a change of the baseline
   moved the year's losses; now a change in the process's
   parameters leaves the losses both runs have bit for bit (stability
   log). The scheme name stays `chacha20/sim-index/v1` (stability
   policy).

   Left as they are, with the reason:
   - `simulate_events`, `simulate_events_weighted` and
     `EventLossTable::simulate` draw the count from one uniform (every
     counting family samples by inverse transform) and then a fixed
     number for each loss (one; two with a tail mixture or for an event
     loss table's row pick and loss), so loss `j` already reads the same
     uniforms whatever the frequency. Checked on two frequencies over
     2,000 years, every shared loss equal bit for bit
     (`aggregate_hawkes_substreams.rs`, the last test). Moving them
     would change every pinned draw of the library for no gain.
   - `RiskProfile::simulate` (`prospicio-pricing`): the count is one
     uniform, but an event takes two or three uniforms by its band (three
     when the band has sum-insured bounds), so a change in one band's
     frequency moves the band picks and the later events' draws. A fixed
     width or a sub-stream for each event is a pricing decision, known
     and left for later.
   - The ESG scenarios with a CIR rate (`prospicio-esg`): each step's
     exact transition draws a Poisson mixture and Gamma variates by
     rejection, a variable number of uniforms, before the Gaussian shocks
     and the inflation of the same step. Known, left for later.
   - The reinsurer default panels with a t or Clayton factor: the
     factor's Gamma variate (rejection) comes before the reinsurers'
     default draws. The variable width is the sampler's, not a count's;
     known, left for later.
   - The attritional classes, the DFA's copula and cycle draws and the
     year loss table's draw have no random count before another
     component. A t or Clayton copula's sample takes a variable number of
     uniforms (its Gamma variate by rejection), so in the DFA, which draws
     a year's copula samples one after another on one stream, a change of
     the copula's parameters moves the later samples; the attritional
     classes draw one sample a simulation, so nothing follows it.
4. **Independent model components** (#1395) use a stable path per component.
   For example, `Provenance::derive_seed(run, &["attritional", "property"])`
   gives one random number seed for the property class. Call it separately
   with `&["cat"]` for catastrophe events. The component's simulation i uses
   stream i. Keep labels stable across scenarios and check for duplicate
   results before treating components as independent. Compressing a digest
   to 64 bits admits collisions.

   The v1 convention passes the string `prospicio.component.v1`, the run
   number as a u64 and then each label separately as UTF-8 to `InputHasher`.
   Read the first eight digest bytes as an unsigned little-endian integer.
   Labels are case-sensitive and receive no Unicode normalisation. Inside
   a component with a variable-width frequency draw, reserve sub-stream 0
   for the count or event times and 1 for severity, as in the Hawkes model
   above. The fixed-width event generators keep their pinned draws.
   `validation/tests/aggregate_source_streams.rs` checks the derivation
   against an independent Python BLAKE3 calculation.

## Distribution sampling

Inverse transform by default (see `distributions.md`): monotone in the
uniform, so common random numbers work across scenarios. Faster methods
(ziggurat for normals) may be added per family, each with its own sampler
id (stability policy). The Gamma's Marsaglia–Tsang sampler replaced its
inverse transform outright (2026-10-08, see the stability log): the
quantile was a bisection costing up to hundreds of microseconds a draw at
large shapes, which made the reserving bootstraps' Gamma process slow.

## Stability policy

- Output for a given `(seed, stream)` is a public contract. Golden tests in
  `prospicio-core` and `prospicio-prob` guard it.
- Two records in `Provenance` version it, and each change bumps exactly
  one of them (decided 2026-10-08, open question 4):
  - **The stream scheme** (`stream_scheme`, now `chacha20/sim-index/v1`)
    names how simulations map to streams and which uniforms a stream
    yields: generator, key expansion, uniform conversion, and the
    allocation of simulations to streams. A change to any of these bumps
    it, e.g. `…/v2`. How a model splits its simulation's stream into
    sub-streams is not the scheme's: simulation `i` still draws only from
    stream `i` (a sub-stream is a range of blocks inside it), so it is
    part of the model's draw order, versioned by a sampler id under the
    model's name. `PredictiveDistribution::join` compares seed and
    scheme, and nothing else, to refuse two independent parts that share
    random numbers (`Provenance::shares_streams`).
  - **The samplers** (`samplers`) name how those uniforms become draws:
    `(family, sampler id)` pairs sorted by family, now
    `gamma = marsaglia-tsang/2026-10` and
    `hawkes_event_set = substreams/2026-12`, from the build's table
    `prospicio_prob::provenance::SAMPLERS`, recorded by every result
    whose draws this build made (`Provenance::seed`). A result computed
    from draws it did not make records their samplers, not the build's:
    a tower on a distribution copies its source's (`draws_from`), a blend
    keeps its models' common record, and years of losses from elsewhere
    (`EventSet::from_years`) record none. A family missing from the
    table uses its first sampler: inverse transform for every
    distribution and counting family (except the inverse gamma, which
    draws as one over a Gamma variate and follows the `gamma` entry),
    the documented method for a
    copula's frailty. The `gamma` entry is the Gamma distribution's
    sampler; the Student t and Clayton copulas' Gamma variates run the
    same code but have been Marsaglia–Tsang since release, as part of
    the copulas' method, so a record without `gamma` does not change
    them. A change to a family's sampling method or to the uniforms it
    consumes gives the family a new id (`<method>/<year>-<month>`,
    adding the day for a second change in a month; ids are never
    reused), never a scheme bump.
    A change to a model's documented draw order does the same under the
    model's name (`hawkes_event_set`, 2026-12-10, the first); a model
    missing from the table draws in the order it was released with.
  - Replaying a result (`Provenance::replays_same_draws`) needs the same
    seed, scheme and samplers. A sampler change therefore stops replay
    matching without weakening `join`'s seed check.
- Every change gets a stability-log entry below and a changelog entry.
- Results made by builds from before the split (2026-10-08) carry no
  samplers (`None`, "not recorded"): they all say `chacha20/sim-index/v1`, whether their Gamma
  draws came by inverse transform (before the Gamma change) or by
  Marsaglia–Tsang (on 2026-10-08, before the split), so
  `replays_same_draws` never matches them, while `join` still refuses
  them next to a part on the same seed.
- `rand_chacha` / `rand_core` are pinned with `=`; bumping them requires
  the golden tests to pass unchanged.

## Stability log

- **2026-10-08, `Gamma::sample`**: inverse transform replaced by
  Marsaglia and Tsang (2000), with the `U^(1/shape)` boost below shape 1,
  on the same streams (`prospicio_prob::gamma::standard_gamma`, the
  sampler the Student t and Clayton copulas already used). Every Gamma
  draw changes: `Gamma::sample`, `Dist::Gamma`, and the Gamma process of
  `OdpBootstrap` and `MackBootstrap`. A draw now takes a variable number
  of uniforms (at least two; one more below shape 1), so later draws on
  the same stream move too, and draws are no longer monotone in one
  uniform. Nothing else changes: streams, uniforms, every other family,
  and code that calls `Gamma::quantile` itself. Golden test:
  `gamma::tests::sample_is_pinned`, reproduced independently by
  `validation/scripts/gamma_sampler.py`. The scheme name stays
  `chacha20/sim-index/v1`: the mapping of simulations to streams is
  unchanged, and `join` reads the scheme to detect two parts sharing
  random numbers, which a bump would hide between a part from before and
  one from after. The sampler is versioned instead as
  `gamma = marsaglia-tsang/2026-10` (next entry).
- **2026-10-08, `Provenance::samplers`**: the sampler versions split from
  the stream scheme (open question 4). No draw changes. Every seeded
  result records the build's sampler table, today
  `[("gamma", "marsaglia-tsang/2026-10")]`; `Provenance::shares_streams`
  (used by `join`) compares seed and scheme, and
  `Provenance::replays_same_draws` also the samplers. A result built
  from draws this build did not make records their samplers or none
  (towers on a distribution, blends, `EventSet::from_years`). Arrow IPC
  files carry them as an optional `samplers` key in the provenance JSON,
  strictly sorted by family (readers reject any other order); the
  format version stays `1`, because readers ignore keys they do not know
  and read a missing key as not recorded, so files written before the
  split (the golden `validation/reference/predictive_distribution_v1.arrow`
  among them) still read, with `samplers` `None`. Python and R show the
  field in `provenance()`. Tests: `provenance::tests`,
  `portfolio::tests::join_refuses_a_shared_seed_across_a_sampler_change`,
  `ipc::tests::provenance_without_samplers_reads_as_not_recorded` and
  `validation/tests/predictive.rs`.
- **2026-11-09, `prospicio_bayes::ppc::loo_pit`**: the uniforms that
  break ties move from stream 0 of the seed to stream `u64::MAX`
  (`ppc::TIE_STREAM`). `BayesGlmFit::loo_pit` passes one seed to
  `replicate`, whose draw `d` uses stream `d`, and to `loo_pit`, so the
  tie-breaking reused draw 0's stream (#831). A seeded LOO-PIT changes
  once where the observations tie with replicates (counts); without ties
  it is unchanged (`validation/tests/models.rs`, `loo_pit_matches_loo`).
  No sampler and no other result changes.
- **2026-12-10, `Hawkes::event_set`**: the losses move from the times'
  stream to sub-stream 1 of the year's stream (`StreamRng::substream`),
  loss `j` of the year from its `j`-th uniform; the times stay on
  sub-stream 0, the stream's start (#1324). Every loss of
  `Hawkes::event_set` changes (Python `Hawkes.event_set`, R
  `hawkes_event_set()`); its times, its counts and `annual_counts` do
  not, nor does any other model's draw. The event set now records the
  build's samplers (it recorded none), and the draw order is versioned as
  `hawkes_event_set = substreams/2026-12` in `SAMPLERS`. The scheme name
  stays `chacha20/sim-index/v1`: simulation `i` still draws only from
  stream `i`, so two results on the same random number seed still share
  random numbers, which `join` reads the scheme for. Because every seeded
  record lists the build's whole table, `replays_same_draws` no longer
  matches a record saved by an earlier build, for every model, not only
  Hawkes ones. Tests: `validation/tests/aggregate_hawkes_substreams.rs`
  (a change of baseline leaves the shared losses bit for bit, which
  failed before the change; the times and counts are the ones pinned
  before it; loss `j` is the severity at sub-stream 1's `j`-th uniform;
  the samplers are recorded), and the thread tests of
  `aggregate_pricing_970_threads.rs`, unchanged.

## Front ends

- Python passes `seed` and `stream` as Python ints, converted to `u64`.
- R has no 64-bit integers, so seeds arrive as doubles and must be whole
  numbers below 2^53 (enforced in `prospicio-r`).
- WASM: ChaCha20 has no OS dependencies. Parallel paths fall back to a
  sequential loop over the same streams and give identical results.

## Open questions

1. ~~**ChaCha20 vs ChaCha8/12**~~: decided 2026-10-04, ChaCha20, unless an
   alternative gives a substantial improvement. Measured on 2026-10-04
   (release build, one core): raw `u64` output is 2.1× faster with ChaCha8
   (50M draws: 0.30 s ChaCha20, 0.19 s ChaCha12, 0.14 s ChaCha8), but a
   lognormal draw by inverse transform, the typical use, is only 2.7%
   faster (10M draws: 2.16 s vs 2.10 s), because the quantile function
   costs about 30 times the generator. Not substantial; a scheme bump is
   not worth it.
2. **Philox** (counter-based, as used by NumPy and JAX) would make streams
   reproducible from NumPy directly. That is worth it only if users
   regenerate our streams in NumPy; ChaCha20 is already reproducible via
   standard crypto libraries.
3. **Sub-stream width** (`2^32 × 2^32` blocks) is an assumption about
   model sizes; confirm against the claim-level model (v0.8), the most
   draw-hungry use.
4. ~~**A sampler change and the scheme name**~~ (raised 2026-10-08 by the
   Gamma sampler): decided 2026-10-08, split the label in two.
   `stream_scheme` keeps meaning only how simulations map to streams,
   which `join` compares to refuse two independent parts on the same
   seed; a second record, `Provenance::samplers`, names the sampler
   versions (`gamma = marsaglia-tsang/2026-10`), which replay compares.
   A sampler change bumps only its sampler id, so the seed-reuse check
   never weakens. The alternatives were to keep `v1` and version samplers
   only in this note's log (no record in a result, so a saved result
   could not tell which sampler drew it), or to bump to `v2` and teach
   `join` which schemes share streams (a table that every sampler change
   would grow).
