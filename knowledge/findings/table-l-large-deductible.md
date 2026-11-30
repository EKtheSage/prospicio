---
type: Finding
title: On a Table L the insurer's whole expected loss under a large deductible is one reading of the charge
description: With A_D the losses held to a per-occurrence deductible and E the unlimited mean, E phi*(M / E) on a Table L of A_D is the per-occurrence excess E - E_D plus the aggregate excess E[max(A_D - M, 0)], the same as E - E_D + E_D phi_LM(M / E_D) on the limited Table M; and a participating dividend capped at D_max has the expected sliding part s E (psi(L_0 / E) - psi(L_min / E))
tags: [pricing, retrospective-rating, large-deductible, dividend, table-l]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-30T12:00:00Z }
verified: { by: process:ci, at: 2026-11-30T12:00:00Z }
sources:
  - id: retro
    resource: ../crates/prospicio-pricing/src/retro.rs
    title: prospicio_pricing::retro (InsuranceCharge, DeductiblePlan, DividendPlan)
  - id: test
    resource: ../validation/tests/pricing_retro_deductible_dividend.rs
    title: validation/tests/pricing_retro_deductible_dividend.rs
---

# Finding

A Table L keeps entry ratios on the unlimited expected loss `E` and adds
the share `k = (E - E_D) / E` that a per-occurrence limit removes to the
charge: `phi*(r) = E[max(A_D / E - r, 0)] + k`. Read at the aggregate
limit of a large deductible policy, `r = M / E`, it gives in one number
the insurer's whole expected loss:

```
E phi*(M / E) = (E - E_D) + E[max(A_D - M, 0)]
             = (E - E_D) + E_D phi_LM(M / E_D)
```

where `phi_LM` is the limited Table M (the charge of `A_D` on its own
mean `E_D`). The insured's expected reimbursement is `E (1 - phi*(M / E))`,
which is `E_D` when there is no aggregate limit (`phi*(inf) = k`) and 0 at
`M = 0` (`phi*(0) = 1`).

The savings price a participating dividend the same way:
`E[min(D_max, s max(L_0 - A, 0))] = s E (psi(L_0 / E) - psi(L_min / E))`
with `L_min = max(L_0 - D_max / s, 0)`, since the capped shortfall is the
difference of two uncapped ones.

# Evidence

The validation tests check the two forms of the insurer's loss against
each other to 1e-14 and both against direct sums over an FFT aggregate
of four expected exponential claims of mean 20, each held to 50, to
1e-12; the dividend against direct sums over the grid, a Table L and a
ten-year sample to 1e-12; and both plans against the exponential and
shape-2 gamma closed forms (`phi(r) = (1 + r) exp(-2 r)`) to 1e-13.

# Caveats

A flat dividend paid only when the losses fall below `L_0` would need
`Pr(A < L_0)`, the slope of `psi`, which a table of charges does not
expose; `DividendPlan` pays its flat part unconditionally.
