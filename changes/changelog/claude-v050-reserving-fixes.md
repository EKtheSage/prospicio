### Breaking changes

- Reserving: `ifrs17::Group::recognise` and
  `ifrs17::reinsurance::ReinsuranceHeld::recognise` refuse coverage units
  whose length differs from the cash flows' periods with
  `Error::LengthMismatch`, as `Group::add_contracts` already did (#1210).

### Reserving

- `Triangle::grain` marks a coarsened cell observed only if every sub-origin
  that has reported by its valuation is observed at that valuation, so a
  missing diagonal, an unobserved coarsened period or one sub-origin's
  missing cell stays missing instead of repeating the last cumulative value
  or counting as nil (a Chain Ladder reserve of 240 had become 80); a
  sub-origin with no rows or no cell yet still adds nothing (#1210).
- `ifrs17::Group::add_contracts` adds the new contracts' own measurement to
  the allocated present value, so the accumulated OCI does not jump when
  they join, and from then on accretes it at the averaged locked-in curve's
  rates times a constant: under the OCI option the finance expense in profit
  or loss stays a smooth accretion, the gap between the two measurements
  runs off over the group's life, and the periods' OCI sums to nil (B130(b))
  (#1210).
- `Separation` and `ApcGlm` check that every consecutive age and origin is one
  origin period apart, not only the first two ages (#1210).
