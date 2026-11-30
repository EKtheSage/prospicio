### Aggregate and reinsurance

- A reinsurer panel saves to JSON: `Panel::to_json` and `Panel::from_json`
  (`"format": "risk_rs.panel"`, version 1), and in the tower's document
  with `Tower::to_json_with_panel` and `Tower::from_json_with_panel`, which
  write and read a `"panel"` key beside the stages at tower format version
  11. `Tower::to_json` writes what it wrote before, and `Tower::from_json`
  reads a version 11 document and leaves the panel out. Builds older than
  this one refuse a version 11 document. A loaded panel equals the saved
  one bit for bit and draws the same defaults (#1217).
- JavaScript: `Tower.fromJson` keeps the panel a tower's document carries
  (`tower.panel`, `withPanel`, `withoutPanel`, written back by `toJson`),
  and a new `Panel` class has `fromJson`, `toJson`, `reinsurers`, `apply`
  and `byReinsurer`, with the core's draws for the same seed (#1217).
