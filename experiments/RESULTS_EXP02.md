# EXP02 results: sub-pixel stacking, post-filter and real/bogus on TESS FFI cubes

Preregistration: `experiments/prereg_exp02.md` (sha256 `2cebc9c6ebf1…`, ledger seq 8, 2026-12-16T06:45:13Z).
All compute ran on boat.dev (`bx_5pquwscp`, large, x86_64, 8 threads). The sandbox is deleted.
Machine-readable results:
- `results/exp02_test.json` (sha256 `9f56de62e9be…`, recorded in the ledger seq 19 "Test pass end" note)
- `results/exp02_train.json`
- `results/exp02_cal_frozen_ops.json`
- `results/exp02_aa_parity.json`
- `results/exp02_sensitivity.json`

## Verdicts (mechanical, from `exp02_analyze.py`, ledger seq 13–18)

| gate | test | verdict | reason (verbatim) |
|---|---|---|---|
| 1 | G1 injrec_validity | **keep** | local-vs-e2e and ePSF self-subtraction offsets within 0.20 mag (fast and slow) |
| 2 | G2 arm3_subpixel_psf | **discard** | dV50=0.734 CI=[0.647, 0.824] far_ok=False |
| 2 | G2 arm3a_bilinear_only | **discard** | dV50=0.275 CI=[0.205, 0.340] far_ok=False |
| 2 | G2 arm3b_postfilter_only | **discard** | dV50=0.841 CI=[0.759, 0.918] far_ok=False |
| 2 | G2 arm3c_winsor_subpixel_psf | **discard** | dV50=0.029 CI=[−0.005, 0.073] far_ok=False |
| 3 | G3 real_bogus_logreg | **inconclusive** | leak audit outside [0.40,0.60]: cal_velocity 0.637, cal_position 0.641, test_velocity 0.690, test_position 0.723 |

Every Gate 2 arm is discarded by the preregistered FAR-validation clause: "discard … or FAR validation fails".
Their depth gains are large and their CIs exclude zero, but the preregistered cuts let far too many false alarms through on Test.
For the record, the arm3c depth criterion would also have failed: its CI upper bound of 0.073 is above 0.05, but its point estimate of 0.029 is below 0.05, so it falls in neither the keep nor the discard band.

## Frozen tiles (`exp02_frozen_manifest.json`)

| tile_id | split | field | sector | ra | dec | gal_b° | usable deg² | shape (T,y,x) | sha256 (16) |
|---|---|---|---|---|---|---|---|---|---|
| train_crowded_cyg_s14 | train | crowded | 14 | 305.000 | 40.002 | 2.07 | 0.2937 | 121×80×120 | 45e2a3829937b67a |
| train_sparse_s003 | train | sparse | 3 | 18.463 | 0.258 | −62.09 | 0.2935 | 188×80×120 | efdb0e0dbb8a2508 |
| cal_crowded_cas_s18 | cal | crowded | 18 | 19.999 | 60.002 | −2.67 | 0.3210 | 185×80×120 | 74b27c197581a9a1 |
| cal_sparse_s042 | cal | sparse | 42 | 30.790 | 12.510 | −46.71 | 0.3084 | 166×80×120 | c9cc947f89419b82 |
| test_crowded_chaos_s19 | test | crowded | 19 | 84.848 | 30.569 | −0.29 | 0.2739 | 189×80×120 | 78e73efef17e601b |
| test_sparse_s045 | test | sparse | 45 | 135.463 | 16.912 | 36.26 | 0.3193 | 179×80×120 | 9de46ccf26b81fad |
| pc_tno2_s19 | posctrl | tno2 | 19 | 78.665 | 38.937 | 0.16 | 0.3303 | 189×80×120 | 8412ccb875169094 |
| pc_tno2_s59 | posctrl | tno2 | 59 | 82.090 | 38.871 | 2.32 | 0.2946 | 201×80×120 | e540c01149d0089b |
| pc_tno2_s73 | posctrl | tno2 | 73 | 82.928 | 38.821 | 2.84 | 0.3260 | 156×80×120 | 2b3542025d988cce |

## A/A and C parity (`exp02_aa_parity.json`, ledger seq 9)

- Build: `gcc -O3 -ffp-contract=off -fno-fast-math -shared -fPIC`.
- C kernel vs numpy reference over 50 velocities: `max_abs_diff = 0.0` with an identical finite pattern on both cal_crowded_cas_s18 and pc_tno2_s19.
- A/A (two identical runs): bit-identical detections for arm0 (1402 detections) and arm3 (175 detections).
- Overall: pass.

## Train and Cal (frozen before Test)

- **Train set:** 188 positives and 3401 negatives.
  - train_crowded_cyg_s14: 32 / 112.
  - train_sparse_s003: 156 / 3289.
  - LogReg uses per-tile weights.
- **Train AUC:** LogReg 0.99996 and HGB 1.0. The leak models score velocity 0.979 and position 0.979 on Train itself, which was an early warning for the Gate 3 audit.
- **Cal equal-FAR cuts (raw / seg):**

  | arm | raw cut | seg cut |
  |---|---|---|
  | arm0 | 12.589 | 6.790 |
  | arm3a | 9.678 | 7.606 |
  | arm3b | 6.394 | 6.256 |
  | arm3 | 6.616 | 6.224 |
  | arm3c | 6.689 | 5.943 |

- **Gate 3 thresholds (95% recall on Cal positives):** LogReg 0.830, HGB 0.960, S/N-only 5.317.
- **Integrity record:**
  - Frozen ops sha `0d529851…` and models pkl sha `b73c1dc9…` are logged at ledger seq 11.
  - The Test pass start is logged at seq 12.

## Gate 1: injection-recovery validity (keep)

| arm | regime | metric | V50 a | V50 b | d (mag) | 95% CI | n |
|---|---|---|---|---|---|---|---|
| arm3 | fast | local − e2e | 21.773 | 21.704 | +0.069 | [0.017, 0.129] | 168 |
| arm3 | slow | local − e2e | 21.042 | 21.025 | +0.017 | [0.000, 0.051] | 168 |
| arm0 | fast | local − e2e | 20.950 | 20.916 | +0.033 | [0.000, 0.084] | 168 |
| arm0 | slow | local − e2e | 20.299 | 20.237 | +0.062 | [−0.055, 0.172] | 168 |
| arm3 | fast | ePRF post − pre | 21.267 | 21.233 | +0.033 | [0.000, 0.100] | 84 |
| arm3 | slow | ePRF post − pre | 20.632 | 20.565 | +0.067 | [0.000, 0.165] | 84 |

## Gate 2: depth (pooled Test, local recovery; e2e reported)

| arm | V50 local | ΔV50 local [95% CI] | ΔV50 e2e [95% CI] | Test TR raw at cut | perm/real at cut | TNO-2 pass |
|---|---|---|---|---|---|---|
| arm0 | 20.657 | (reference) | (reference) | 651 | 379.0 | 0/3 |
| arm3a | 20.931 | +0.275 [0.205, 0.340] | +0.255 [0.178, 0.348] | 643 | 394.3 | 0/3 |
| arm3b | 21.498 | +0.841 [0.759, 0.918] | +0.843 [0.740, 0.954] | 728 | 523.5 | 3/3 |
| arm3 | 21.391 | +0.734 [0.647, 0.824] | +0.773 [0.666, 0.886] | 550 | 346.0 | 3/3 |
| arm3c | 21.420 | vs arm3: +0.029 [−0.005, 0.073] | vs arm3: +0.042 [−0.010, 0.087] | 133 | 26.0 | 3/3 |

FAR validation uses k_exp = 10 × 0.5931 = 5.93 and limit = max(2·k_exp, k_exp+3) = **11.86** TR detections. Every arm, arm0 included, is 11 to 61 times over this limit.

**ΔV50 local by stratum (vs arm0)**

| stratum | arm3a | arm3b | arm3 | arm3c − arm3 |
|---|---|---|---|---|
| crowded·fast | +0.265 | +0.946 | +0.798 | −0.033 |
| crowded·slow | +0.373 | +1.127 | +0.988 | −0.067 |
| sparse·fast | +0.287 | +0.786 | +0.720 | +0.050 |
| sparse·slow | +0.231 | +0.524 | +0.453 | +0.173 [0.087, 0.270] |

**Mechanism decomposition (pooled local)**

| component | estimate (mag) |
|---|---|
| bilinear only | +0.275 |
| post-filter only | +0.841 |
| interaction V50(3) − V50(3a) − V50(3b) + V50(0) | −0.381 [−0.465, −0.308] |

The two components are sub-additive: almost all of the arm3 gain comes from the post-filter.

**TNO-2 positive control** (S/N, rank among search detections, pass)

| sector | arm0 | arm3a | arm3b | arm3 | arm3c |
|---|---|---|---|---|---|
| S19 | 7.78 (#23) ✗ | 8.25 (#9) ✗ | 9.20 (#1) ✓ | 9.72 (#1) ✓ | 9.76 (#2) ✓ |
| S59 | 8.29 (#146) ✗ | 8.22 (#117) ✗ | 9.38 (#22) ✓ | 9.42 (#9) ✓ | 9.66 (#1) ✓ |
| S73 | 7.39 (#38) ✗ | 7.35 (#17) ✗ | 8.81 (#1) ✓ | 8.71 (#2) ✓ | 9.00 (#2) ✓ |

arm0 and arm3a fail all three sectors only because their Cal cuts (12.6 and 9.7) sit above TNO-2's S/N.

**Test TR raw counts at cut, per tile** (exploratory reading of the reported counts)

| tile | arm0 | arm3a | arm3b | arm3 | arm3c |
|---|---|---|---|---|---|
| test_crowded_chaos_s19 | 23 | 31 | 86 | 39 | 3 |
| test_sparse_s045 | 628 | 612 | 642 | 511 | 130 |

## Gate 3: real/bogus on arm3 (inconclusive)

- **Test set:** 215 positives, 2554 permutation negatives (K=4 per tile, 8 realisations), 662 TR negatives.
- **Model comparison:**

  | model | Test recall | perm FA total (per real) | TR FA |
  |---|---|---|---|
  | LogReg (primary) | 0.977 | 29 (3.63) | 18 |
  | HGB | 0.972 | 25 (3.13) | 11 |
  | S/N-only | 0.977 | 2167 (270.9) | 610 |
  | 6-segment rule | 0.926 | 133 (16.6) | 20 |

- **TNO-2 LogReg score:** 0.998 (S19), 0.999 (S59), 0.992 (S73). All are above the 0.830 threshold.
- **Leak AUCs:**
  - Cal: velocity 0.637, position 0.641.
  - Test: velocity 0.690, position 0.723.
  - All four lie outside [0.40, 0.60], so the verdict is **inconclusive** by the preregistered rule.
  - Had the leak audit passed, LogReg would have met every keep clause:
    - perm FA 29 ≤ 0.5·min(2167, 133) = 66.5;
    - TR FA 18 ≤ min(610, 20) = 20;
    - recall 0.977 ≥ 0.90;
    - TNO-2 3/3.
  - This is a counterfactual only, not a verdict.

## Sensitivity diagnostics (post-Test, labelled, no verdict change)

These checks were declared before Test in ledger seq 10, at the meta-orchestrator's request. Their results are logged at seq 20 (`exp02_sensitivity.json` sha256 `35421c870a63…`). The preregistered rules above are unchanged.

- **D1, bootstrap support:**
  - Every Gate 1 CI (4) and every all-scope Gate 2 CI (10) has 300 of 300 finite replicates, so none fall below the 95% minimum.
  - `gate1_keep_weak_support = false`. The Gate 1 keep rests on full support.
- **D2, `promotion_eligible`** (verdict keep, Gate 1 keep with full support, and for arm3c also arm3 eligible):
  - false for arm3, arm3a, arm3b, arm3c and G3. Nothing is promoted.
- **D3, cache binding:**
  - The code sha matches the prereg `code_sha256`.
  - All 45 non-smoke `ck` caches postdate the prereg.
  - All 9 star-subtraction npz files postdate the `exp02_core` mtime.
  - No Test-tile cache predates the Test-start note.
  - Result: **pass**.

## Disclosures and caveats

- pc_tno2_s19 was star-subtracted before the Test pass, but only so the C-parity check could run (seq 9). No detection or scoring on it happened before seq 12.
- The Gate 3 leak models are near-perfect on Train (0.979) and still 0.64 to 0.72 on Cal and Test. Velocity and position are confounded with real/bogus in this injection design (injections cover a bounded rate and position support, while negatives do not), so the audit cannot separate a leak from that design confound.

## Exploratory reading (labelled; no verdict)

- **Gate 2's FAR failure is a calibration-transfer failure, not a defect specific to any arm.**
  - The Cal cuts were set to equal FAR on cal_crowded_cas_s18 and cal_sparse_s042.
  - On Test, 93–98% of TR false alarms come from test_sparse_s045, for every arm including the baseline.
  - That is the same systematics-dominated sparse-field behaviour the Train diagnostic found in S3.
  - On the crowded Test tile, arm3c has 3 TR detections at its cut and arm0 has 23.
  - The next experiment should calibrate per tile or per field-systematics class, or add a per-tile systematics veto, before comparing depth again. That needs a new preregistration.
- **The depth gain is robust in sign and size across all four strata and both recovery protocols**, at +0.45 to +1.13 mag for arm3 and arm3b. It comes mostly from the matched post-filter.
- **The real/bogus classifier cuts S/N-only permutation false alarms about 75×** at equal recall. If a design without the confound (rate- and position-matched negatives) passes the leak audit, the classifier is the strongest candidate for the next gate.
