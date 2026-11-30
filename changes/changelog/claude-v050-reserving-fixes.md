### Breaking changes

- Reserving: `ifrs17::Group::recognise` and
  `ifrs17::reinsurance::ReinsuranceHeld::recognise` refuse coverage units
  whose length differs from the cash flows' periods with
  `Error::LengthMismatch`, as `Group::add_contracts` already did (#1210).

### Reserving

- `Triangle::grain` marks a coarsened cell observed only if a source cell was
  observed in its own development period, so a missing diagonal or an
  unobserved coarsened period stays missing instead of repeating the last
  cumulative value (a Chain Ladder reserve of 240 had become 80) (#1210).
- `ifrs17::Group::add_contracts` adds the new contracts' own measurement to
  the allocated present value, so the accumulated OCI does not jump when
  they join and the periods' OCI sums to nil over the group's life (B130(b));
  the averaged locked-in curve's effect is the next period's finance expense
  in profit or loss (#1210).
- `Separation` and `ApcGlm` check that every consecutive age and origin is one
  origin period apart, not only the first two ages (#1210).
