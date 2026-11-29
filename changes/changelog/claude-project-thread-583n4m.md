### Reserving

- `ifrs17::Group` allocates insurance finance income or expense to profit or
  loss under the OCI option for cash flows that vary with financial risk
  (B132(a)): `GroupOptions::allocation` takes a `FinanceAllocation`,
  `LockedIn` (B131, the default), `EffectiveYield` (B132(a)(i)) or
  `ProjectedCrediting` (B132(a)(ii), with `GroupOptions::crediting_rates`
  and `PeriodInputs::with_crediting_rates`); `Balances::present_value_allocated`
  is the present value at the allocation's rates and `Group::allocation_rates`
  the rates. IFRS 17 Examples 15A and 15B are matched to the unit (their OCI, a
  difference of rounded figures, within one and a half). Python's
  `Ifrs17Group` and R's `ifrs17_group()` take `allocation` and
  `crediting_rates` (#982). Breaking for struct literals of `Balances`,
  `GroupOptions` and `PeriodInputs` (new fields; use `..Default::default()`
  or the constructors); unreleased since 0.3.0.
