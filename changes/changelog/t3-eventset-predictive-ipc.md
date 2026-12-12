### Aggregate and reinsurance

- Save and reopen event sets as Arrow IPC files in Rust, Python and R.
  Empty years, individual losses, labels, occurrence ids, aggregate
  amounts and the original run record are retained (#1389, #1431).

### Distributions and probability

- Python and R can read and write predictive distributions as Arrow IPC
  files. R also reads and writes JSON for predictive distributions and
  event sets. Reopening a run preserves its provenance. R uses decimal
  strings for large integer keys so that adjacent identifiers remain
  separately selectable (#1389, #1431).
