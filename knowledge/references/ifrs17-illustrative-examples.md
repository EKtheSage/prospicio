---
type: Reference
title: IFRS 17's Illustrative Examples
description: The IFRS Foundation's worked examples accompanying IFRS 17, the parity targets of the measurement of a group of contracts (GMM, PAA, reinsurance held); Examples 1 to 3, 6 to 8, 10 to 12C and 15 were read, round to whole units at each step; ifrs17::Group matches 1, 2, 3A, 6, 7 and 8, ifrs17::paa 10 and ifrs17::reinsurance 11 and 12A to 12C in CI, and ifrs17::Group's effective yield and projected crediting allocations Example 15A and 15B.
resource: https://www.ifrs.org/content/dam/ifrs/publications/html-standards/english/2025/issued/ifrs17-ie.html
tags: [reserving, ifrs17, csm, loss-component, parity]
status: stable
verified: { by: process:ci, at: 2026-11-28T03:00:00Z }
generated: { by: claude-code/cloud-session, at: 2026-11-27T15:00:00Z }
sources:
  - id: ie
    resource: https://www.ifrs.org/content/dam/ifrs/publications/html-standards/english/2025/issued/ifrs17-ie.html
    title: IFRS Foundation, IFRS 17 Insurance Contracts, Illustrative Examples (2025 HTML edition), read on 2026-11-27 up to IE98 and on 2026-11-29 from IE113 to IE172 (a copy the user supplied)
  - id: note
    resource: ../docs/design/reserving-ifrs17-measurement.md
    title: The design note that proposes them as parity targets (#982)
---

# What it is

The examples the IASB publishes with IFRS 17, free on ifrs.org. Their
index (paragraph ranges): 1 initial recognition (IE4 to IE11), 2
subsequent measurement (IE12 to IE28; 2A favourable, 2B onerous), 3
presentation in profit or loss (IE29 to IE41), 4 and 5 separating
components, 6 further CSM features (IE56 to IE71), 7 acquisition cash
flows (IE72 to IE80), 8 the reversal of losses in an onerous group (IE81 to
IE98), 9 direct participation (IE99 to IE112), 10 the PAA (IE113 to IE123),
11 reinsurance held at initial recognition (IE124 to IE129), 12A to 12C its
subsequent measurement and onerous underlying groups (IE130 onward), 13 and
14 transfers and business combinations, 15 the systematic allocation of
insurance finance income or expense (IE152 to IE172), 16 underlying items,
17 and 18 the modified retrospective approach.[^ie]

# Figures read

* **Example 1** (three years, premium 900 at once, 5%, RA 120): outflows of
  200 a year have a present value of 545, fulfilment cash flows of -235 and
  a CSM of 235 (1A); outflows of 400 a year, 1,089, fulfilment cash flows of
  309, no CSM and a loss of 309 (1B).
* **Example 2**: the CSM of 235 accretes 12 and releases 82 (247 / 3) in
  year 1, closing at 165; in year 2, 2A accretes 8, adds 68 for future
  service and releases 121 (closing 120), and year 3 accretes 6 and releases
  126; 2B accretes 8 and loses 173 for future service, so the CSM is nil and
  a loss of 113 is recognised. Year 1's liability reconciliation: cash in
  900, finance expense 39 (27 on the present value, 12 on the CSM), current
  service -122, cash out -200, closing 617.
* **Example 3**: insurance revenue 222, 261 and 196 (3A); 3B's revenue
  totals 682 (900 + 82 - 300).
* **Example 6** (IE56 to IE71): 200 contracts, a single premium of 3,000,
  deaths at the end of each year and the account at maturity, discounted
  at the current 10% (7% from the end of year 2), the CSM accreting at the
  4% of nominal cash flows (B72(b)). Recognition: PV (404), RA 30, CSM 374.
  Year 2: the change in financial assumptions (the return falls to 7%)
  goes to finance, the discretion (61 more at maturity) adjusts the CSM at
  the locked-in 10% (55 = 61 / 1.1), and the 2 between 57 at 7% and 55 is
  finance (B97(a)): IFE 197 and 10, CSM release 107 = 213 / 394 × 198,
  closing 3,044 / 10 / 106 / 3,160. `ifrs17::Group` matches it with a
  financial revision of the opening view, the current curve and an
  accretion curve.
* **Example 10** (IE113 to IE123, the premium allocation approach): a
  10-month cover from 1 July, premium 1,220 and acquisition 20 at once,
  the acquisition expensed (59(a)), nothing discounted, half-year periods
  (60% and 40% of the coverage, then none). Revenue 732 and 488; expenses
  656 (636 of claims with their RA and the 20), 424, and 10 in the half
  year the claims settle for 1,070 (a loss of 70 on the estimate of 1,000
  less the RA of 60 released); profit 76, 64 and (10); liability 1,124,
  1,060 and nil. `ifrs17::paa` matches it exactly, with the pattern 6, 4,
  0 and the claims incurred given with their RA.
* **Example 11** (IE124 to IE129): a 30% cover of a group with outflows of
  900 and an RA of 60: recoveries 270, RA 18, premium 260 (11A: CSM a net
  gain of 28) or 300 (11B: a net cost of 12); the asset nil at recognition.
* **Examples 12A and 12B** (IE130 to IE138): just before the end of year 1
  the underlying group has fulfilment cash flows of 300 and a CSM of 100,
  the 30% cover 90 and a net-cost CSM of 25 (an asset of 115). The
  underlying outflows rise by 50 (12A: the cover's CSM 25 to 10, nothing in
  profit or loss) or by 160 (12B: the underlying CSM to nil and a loss of
  60; the cover's CSM moves by 30 to a net gain of 5 and 18 is income, an
  asset of 133).
* **Example 12C** (IE138A to IE138O): a 30% cover, premium 315, of a
  profitable group (900 in, 200 a year out) and an onerous one (210 in, 100
  a year out, a loss of 90) over three years; at the end of year 2 the
  remaining outflows rise 10%. Recognition: fulfilment cash flows 45 of net
  outflows, the CSM 45 plus the loss recovery of 27 = 72, an asset of 27
  and income of 27. Asset 228 (CSM 48, loss-recovery component 18) after
  year 1 and 120 (CSM 21, component 12) after year 2; the allocation of
  premiums paid 105, 102 and 108, the amounts recovered 108, 84 and 87.
  `ifrs17::reinsurance` matches 11 and 12A to 12C exactly, 12A and 12B set
  up as two periods with every coverage unit in the second, so nothing is
  released before the revision.
* **Example 15** (IE152 to IE172, the allocation of finance income or
  expense under the OCI option for cash flows that vary with financial
  risk, B132(a)): a single premium of 1,500, 1,890 due after three years
  (1,420 at 10%); the rate falls to 5% after year 1 and the payment is
  revised to 1,802. At current rates the present value is 1,635, 1,716 and
  1,802, a total finance expense of 215, 81 and 86. 15A's effective yield
  (revised to 7.42%) puts 142, 116 and 124 in profit or loss and (73), 35
  and 38 in OCI; 15B's projected crediting rates (8%, 8%, 3% times K =
  1.0184) put 142, 156 and 84 in profit or loss and (73), 75 and (2) in
  OCI. `ifrs17::Group` matches both to the unit with
  `FinanceAllocation::EffectiveYield` and `ProjectedCrediting`
  (`validation/tests/reserving_ifrs17_example_15.rs`); the locked-in
  allocation of B131 gives 69, 149 and 164 on the same cash flows. IE169
  sets 15B's K from the initial carrying amount over the whole duration
  (1.0184 printed, 1.01844 unrounded); the engine sets it from the carrying
  amount at the period end over the periods left (1.01837), as 15A sets its
  rate, and both round to every printed figure. 15A's printed rate of
  7.42% is not its own formula's: (1,802 / 1,562)^(1/2) - 1 is 7.408%, as
  is the unrounded (1,802 / (1,890 / 1.21))^(1/2) - 1, so the test holds
  the rate to the formula exactly and to the printed 7.42% within 0.015
  points; every amount of the example still matches to the unit.
* **Example 7**: acquisition cash flows recovered at 30 a year beside a CSM
  release of 65 a year; revenue 300 a year.
* **Example 8**, year 1 (premium 800, outflows of 400 a year, 5%, RA 240):
  fulfilment cash flows and loss of 529; the loss component's share of the
  changes 529 / 1,329 = 39.8%; finance expense 54 (33 on the LRC excluding
  the loss component, 21 on the loss component); revenue 289; a loss
  component of 359 and a liability of 903 at the end of the year.

Every figure rounds to whole units, and the examples chain on the rounded
values, so a test matches them to the unit. Examples 10 to 12C and 15 were
read on 2026-11-29 from a copy of the page the user supplied, since
`www.ifrs.org` is refused to cloud sessions; Example 8's later years, 9,
13, 14 and 16 to 18 were not read.[^note]

None of the examples in the index adds contracts to a group already
recognised, and B73 leaves the weights of a weighted-average locked-in
rate to the entity, so `Group::add_contracts` has no published figures to
match: its tests check it against the group recognised with the contracts
at once.

[^ie]: IFRS Foundation, *IFRS 17 Illustrative Examples*, 2025 edition.
[^note]: `docs/design/reserving-ifrs17-measurement.md`, decision 11.
