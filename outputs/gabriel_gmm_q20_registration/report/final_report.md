# Gabriel fixed-q=20 GMM-template registration

## Technical summary

All eight fixed-q=20 GMM assignments were registered against the 1,652 Gabriel pinned contours using the frozen production registration configuration. All 13,216 checkpoints are readable; 13,212 registrations are valid, four are completed but Jacobian-invalid, and none failed. Validation status: **PASS**.

The fixed-q curve is not strictly monotonic: Dirichlet energy rises at K=5 after falling through K=4, then decreases through K=9. SVF magnitude rises at K=5 and K=8, and otherwise trends downward. These metrics describe deformation burden and do not select K or prove clustering quality.

## PCA q=20 verification

- Input: 1,652 × 400 float64 C-order flattened pinned coordinates.
- Split: 1,322 training and 330 held-out samples; seed 20260813.
- PCA fit: training shapes only; cached q=100 PCA, first 20 components used.
- Cumulative explained variance: 0.9997185629910827.
- Held-out reconstruction MSE: 2.0559899602806943e-07.
- Score matrices: training 1,322 × 20; held-out 330 × 20; full 1,652 × 20.

## Registration summary

| K | valid / invalid / failed | Dirichlet mean ± SE | Dirichlet median / P95 | SVF mean ± SE | SVF median / P95 |
|---:|---:|---:|---:|---:|---:|
| 2 | 1651 / 1 / 0 | 0.02393127 ± 0.00133084 | 0.01187101 / 0.06581941 | 0.01736198 ± 0.00027548 | 0.01526968 / 0.03477859 |
| 3 | 1652 / 0 / 0 | 0.02140678 ± 0.00124316 | 0.01072468 / 0.05789753 | 0.01627736 ± 0.00027368 | 0.01459042 / 0.03313152 |
| 4 | 1652 / 0 / 0 | 0.01405997 ± 0.00066300 | 0.00759583 / 0.04128493 | 0.01429729 ± 0.00022844 | 0.01234950 / 0.03101644 |
| 5 | 1652 / 0 / 0 | 0.01536900 ± 0.00085268 | 0.00690988 / 0.04708855 | 0.01368069 ± 0.00023781 | 0.01154454 / 0.03083839 |
| 6 | 1652 / 0 / 0 | 0.01483288 ± 0.00093890 | 0.00614517 / 0.04300560 | 0.01274325 ± 0.00022991 | 0.01073718 / 0.02848073 |
| 7 | 1651 / 1 / 0 | 0.01075448 ± 0.00060810 | 0.00566031 / 0.03024944 | 0.01147031 ± 0.00018732 | 0.01026063 / 0.02464927 |
| 8 | 1651 / 1 / 0 | 0.01018615 ± 0.00043655 | 0.00591531 / 0.03002641 | 0.01176058 ± 0.00018045 | 0.01028561 / 0.02366692 |
| 9 | 1651 / 1 / 0 | 0.00975360 ± 0.00039605 | 0.00579088 / 0.02916042 | 0.01156348 ± 0.00017113 | 0.01033303 / 0.02359339 |

## Variable-q comparison

Assignment ARI relative to the old variable-q representatives is 0.354, 0.155, 0.584, 0.291, 0.290, 1.000, 0.300, and 0.264 for K=2 through 9. K=7 is an exact reproduction because both experiments use q=20. Fixed q=20 materially raises both metrics at K=3 and K=6, modestly lowers both at K=4 and K=5, and substantially lowers Dirichlet but not SVF at K=9.

## Existing K-means comparison

The q=20 GMM population means exceed the existing K-means means at every K for both metrics. Percentage increases range from 38.5% to 100.3% for Dirichlet and from 21.4% to 43.5% for SVF. This is a downstream deformation comparison, not evidence that one clustering method is intrinsically better.

## Invalid registrations

All four invalid rows are the same target, `fx79w660a.dat` (index 513), at K=2, 7, 8, and 9. Each optimization completed and the deformed contour remained geometrically valid, but the 101×101 diagnostic grid contained non-positive Jacobians. No invalid or failed row was removed.

## Reproducibility and interpretation boundary

The Gabriel dataset, q-sensitivity cache, prior variable-q outputs, and K-means production outputs remained unchanged by content fingerprint. Templates are exact hard-cluster pointwise means in the original 200×2 pinned coordinate space. Registration uses the frozen 30×30×2 cubic B-spline SVF, RK4 with five steps, eight L-BFGS cycles, float64, and the production 101×101 diagnostics.

Total registration wall-clock time was 7.562 hours. No optimal K was selected, and no commit or push was performed.
