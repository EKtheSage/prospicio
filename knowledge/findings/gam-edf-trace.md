---
type: Finding
title: The GAM's edf comes from columns of the inverse Cholesky factor, 2.5 to 4.8 times faster than the full inverse, but the monotone edf must stay a direct trace
description: With A = L L^T and g_j = L^-1 e_j, (A^-1)_ij = g_i . g_j, so tr(A^-1 M) for M zero outside diagonal blocks needs one forward substitution per block column and dot products within the blocks, no back substitution. The plain edf p - tr(A^-1 S) then runs 3.5 to 4.8 times faster at p of 30 to 200, and the monotone tr(A^-1 J^T W J) 2.5 to 2.8 times. Rewriting the monotone edf as p - tr(A^-1 (S - E)) lost its digits to cancellation at smoothing parameters near 1e6, which moved GCV's path and broke a fit
tags: [models, gam, linear-algebra, performance, numerics]
status: stable
generated: { by: claude-code/local-session, at: 2026-11-29T12:00:00Z }
verified: { by: process:ci, at: 2026-11-29T12:00:00Z }
sources:
  - id: gam
    resource: ../crates/prospicio-glm/src/gam.rs
    title: prospicio_glm::gam (inverse_trace, the trial closure of Gam::fit)
  - id: test
    resource: ../validation/tests/models_metrics_glm_validation.rs
    title: gam_edf_is_pinned_across_the_triangular_trace
  - id: artifact
    resource: ../crates/prospicio-glm/src/artifact.rs
    title: gams_and_elastic_nets_round_trip_and_predict_alike (the monotone Gamma fits by GCV)
---

# The GAM's edf from columns of L^-1

Each REML, GCV or UBRE trial of `Gam::fit` needs the effective degrees of
freedom. The plain path uses `edf = p - tr(A^-1 S)` with
`A = X^T W X + S`. The monotone path uses scam's
`edf = tr(A^-1 J^T W J)` with `A = J^T W J - E + S`, where `E` is
diagonal on the monotone columns. Until `[glm-gam-edf-trace]` both
formed the full `A^-1` with `cholesky_inverse`, which runs a forward and
a back substitution for every column.

## The trace without the inverse

Write `A = L L^T` and let `g_j = L^-1 e_j` be the j-th column of `L^-1`,
which is zero above row j. Then `(A^-1)_ij = g_i . g_j`. For a matrix `M`
that is zero outside some diagonal blocks,
`tr(A^-1 M) = sum_ij (g_i . g_j) M_ji` over the pairs inside each block.
That needs one forward substitution per block column, started at row j,
and the dot products within each block. It needs no back substitution.

- On the plain path `M = S`, whose blocks are the smooths and tensors in
  the last columns. The parametric columns are skipped.
- On the monotone path `M = J^T W J` is dense, so it is one block of all
  p columns. That costs about p^3/3 operations, against about 2p^3/3 for
  the full inverse.

## The cancellation to avoid

Since `J^T W J = A - S + E`, the monotone edf equals
`p - tr(A^-1 S) + sum_c E_cc (A^-1)_cc`, which would reuse the cheaper
penalty trace. At fixed smoothing parameters near 1 it matched the full
inverse to 1e-12.

At smoothing parameters near 1e6, though, it was off by up to 100%
(2.0 against 4.0). Two terms of order p cancel to about 2 there. The
change moved GCV onto a different path, and a monotone Gamma fit in
`artifact.rs` then failed in IRLS. The direct trace sums the same terms
as the full inverse and agrees with it to 3e-15 on every trial of that
test, and to 1e-16 at a smoothing parameter of 1e6 in the pinned test.

## Timing

The timing used a release build on the local Windows machine, one
p by p SPD system with k parametric columns. It compared
`cholesky_inverse` plus the trace product with `inverse_trace`. The test
was temporary and is not committed.

| p | case | full inverse | columns of L^-1 | ratio | relative difference |
|---|---|---|---|---|---|
| 30 | dense, one block (monotone) | 16.1 us | 6.5 us | 2.47 | 2.4e-16 |
| 200 | dense, one block (monotone) | 3.46 ms | 1.24 ms | 2.79 | 1.9e-15 |
| 30 | penalty, k = 3 | 15.7 us | 4.5 us | 3.47 | 1.2e-16 |
| 200 | penalty, k = 40 | 3.56 ms | 0.74 ms | 4.82 | 1.3e-15 |

## Parity

At fixed smoothing parameters the edf values below match the full
inverse's to 1e-12 relative, pinned in
`validation/tests/models_metrics_glm_validation.rs`:

- a Poisson fit with two smooths;
- a Gaussian tensor;
- a Gaussian fit with a monotone smooth;
- a stiff monotone fit at a smoothing parameter of 1e6.

When GCV selects the smoothing parameters, the optimizer carries the
rounding into its stopping point, and the edf moved by 1.8e-8 relative.
That is well inside the 1e-5 edf tolerance of the mgcv and scam parity
tests, which still pass.
