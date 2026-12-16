# Preregistration EXP01 (Dry-Dock), written before any scored arm run

Frozen input: `scratch/frozen_s19_tno2.npz`, SHA-256 `8412ccb87516909403d6511fb9b912e5931acb570b2ed381ec543d80a8dd6f02` (real S19 TESScut, cube 189x80x120, TNO-2 field).
Seed base 20261215; CRN: arm k sees the identical injected sources/realisation r (seed+r) as every other arm.

## A/A gate
arm0_baseline run twice on the frozen cube (vec path) must give byte-identical detection lists (drift = 0.0 in S/N, norm, counts). Failing => all later results void.
Also stock `fastsearch` vs vec path on arm0 must match (counts and TNO-2 S/N within 1e-4).

## Exp 1A: vectorized shift-and-stack
H1A: vec_stack C kernel is bit-exact vs `fastsearch.Cube.sn` (max_abs_diff == 0 on 50 velocities; rel diff reported) and >= 5x faster on the full fast+slow grid incl. time-reversed control.
keep: parity max_abs_diff <= 1e-5 AND speedup >= 5x. discard otherwise.

## Exp 1B: arms (same preprocessed cube, differ only in stacking)
arm0 baseline; arm1 winsorise z at +-3 sigma; arm2 remove top-8 temporal SVD modes of whitened residual; arm3 bilinear sub-pixel shifts + post-stack matched filter (sigma 0.8). arm4 combo only if >=2 individual arms keep.
Primary metrics (per arm): (a) control false alarms at S/N>=7 and >=5.5, raw and after 6-segment consistency; (b) injection recall curve V=20.5..22.2 (48 CRN realisations x 7 levels, local window recovery, S/N>=5.5 and seg_ok at controlled threshold) and logistic V_50 (bootstrap 200); (c) blind TNO-2 S/N, rank, ratio to max seg-passing control S/N; (d) wall-clock.
Recovery criterion: peak within 2 px of injected position, S/N >= 5.5 (matching the norm of the arm's own blind fast-grid), consistency_ok.
keep (an arm vs arm0): V_50 deeper (larger) by >= 0.10 mag with paired-bootstrap 95% CI excluding 0, AND seg-passing control count at S/N>=5.5 not larger than arm0 + 2, AND TNO-2 still recovered (seg_ok, S/N >= 5.5).
discard: V_50 not better by >=0.10 or control FAR worse by > 2 or TNO-2 lost. inconclusive: CI includes 0 with point gain >= 0.10. null: |dV50| < 0.05 and FAR unchanged.

## Exp 1C: real/bogus ML
Positives: injected TNO recoveries (S/N>=5.5, any seg status). Negatives: time-reversed control peaks S/N>=5.5. Features: peak S/N, chi2 and keep_frac of 6-segment test, flux-curve slope/linearity, neighbourhood S/N ratio, local PSF-radial moment, bright-star distance. NO velocity or position features (leak audit: velocity-only and position-only models must score ~0.5). Split: spatial quadrants (cross-fit, train 3 test 1, group by quadrant of (x0,y0)); real TNO-2 excluded from training and scored out-of-sample.
Models: HistGradientBoosting, LogisticRegression, S/N-only baseline.
keep: held-out ROC-AUC >= 0.80 AND control FAR reduction >= 30% at >=95% injected-TNO recall vs the S/N-only baseline operating point AND TNO-2 score above the median positive score... discard if AUC<0.65; null otherwise.
Caveat declared: low negative count (control peaks) limits power; report counts.
