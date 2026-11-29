### Reserving

- `ifrs17::Group::add_contracts` adds contracts sold within the cohort's
  year to a group at a period end: they are measured at their own curve,
  and the group's locked-in curve becomes a weighted average of the two
  (B72(b), B73), read back with `Group::locked_in_curve`. In Python
  `Ifrs17Group.add_contracts` and `Ifrs17Group.locked_in_curve`, in R
  `ifrs17_add_contracts()` and the `locked_in_curve` property (#982, #1206).
