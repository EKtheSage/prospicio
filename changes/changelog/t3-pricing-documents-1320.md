### Pricing

- Saved documents for the inputs of a deal, each with `to_json` and
  `from_json` (format version 1, numbers bit for bit, rebuilt through the
  validated constructor): `risk_rs.payment_pattern` (`PaymentPattern`),
  `risk_rs.monthly_patterns` (`MonthlyPatterns`, the object a deal run
  nests), `risk_rs.cashflow_terms` (`CashflowTerms` with its requirements,
  funding and every other rule) and `risk_rs.cat_bond` (`CatBond`).
  `CatBond::principal_amount` and `CatBond::term_length` read the principal
  and the term. Python: `to_json` and `from_json` on `PaymentPattern`,
  `CashflowTerms` and `CatBond` (which also gains `principal` and
  `term_years`), and `monthly_patterns_to_json` and
  `monthly_patterns_from_json`. R: `payment_pattern_to_json()`,
  `cashflow_patterns_to_json()`, `cashflow_terms_to_json()` and
  `cat_bond_to_json()`, each with a `_from_json()` twin (#1320).
