# Excel lane

**Session:** Cloud (the Excel session). **Owns:** `crates/prospicio-xll/`, `docs/design/xll.md`, the `xll` task in `xtask/src/main.rs`, `.github/workflows/xll.yml`

This lane wraps other lanes' crates and changes none of them. Excel is only a front end to Rust: a calculation the crates lack goes to the owning lane first (`xll.md` decision 65)

<!-- One bullet per line. A PR edits only the bullets about its own item. This file merges with git's union driver (.gitattributes). -->

Finished items are in [done/excel.md](done/excel.md), which agents read when they need the lane's history; it is not imported into every session (#846).

## Next

- [excel-confirm-groups] in Excel 365: the four categories in Insert Function
- [excel-more-functions] further functions as the user asks, each in its group
- [excel-multi-year-commission] parked, to be discussed with the user: the expected multi-year profit commission or sliding scale, deficits carried, from a layer's annual loss on the grid; needs a calculation in `prospicio-aggregate` first (decision 65)
- [excel-completed-more] the completed triangles the core has and the sheet does not show yet (`xll.md` decision 68, after #1251): Clark's (`PRO.RES.CLARK`), the ODP GLM's (point and simulated), Munich's paid and incurred, the paid-incurred chain's and the count methods' (disposal and case outstanding), each as a `.COMPLETED` twin of its model function
- [excel-completed-bayes-models] completed triangles of the Meyers, hierarchical BF and compartmental models, which first need worksheet fits of their own (`xll.md` decision 68)
- [excel-panel-more] multi-year term towers (`Tower::apply_term`, `Panel::apply_term`), payout-period counterparty defaults (`Panel::apply_payout`), structural default (`StructuralPanel`) and Solvency II counterparty default helpers (`solvency2`) on the sheet (`xll.md` decision 69, after #1223)
- [code-signing-certificate] a code-signing certificate is the user's to buy
