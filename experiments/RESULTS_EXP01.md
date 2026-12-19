# EXP01 results (Dry-Dock, frozen real S19 TNO-2 cube)

Frozen input sha256 `8412ccb8...f6dd6f02` (TESScut S19, 189x80x120). Prereg `prereg_exp01.md` logged at ledger seq 0 before any scored run. Host: Apple M5 Max, python RSS <= 0.57 GB. Raw: `experiments/results/*.json`; ledger `experiments/LEDGER.jsonl` (hash chain verified).

**A/A gate (arm0, 2 runs): PASS, drift 0.0** (identical detection lists, norms, counts). Vec path == stock path (118 search / 126 control at S/N>=5.5, TNO-2 S/N 7.777).

## Exp 1A vectorized stack: KEEP
Parity over 50 random velocities vs `fastsearch.Cube.sn`: max_abs_diff 0.0, max_rel_diff 0.0 (bit-exact; strict-IEEE C kernel, -ffp-contract=off); full blind outputs identical. Full fast+slow grid + time-reversed control (17,202 trials): stock 41.90 s (40.0/42.4/43.3) vs vec 2.275 s (2.21/2.40/2.22) = **18.4x**, 14 threads.

## Exp 1B arms (same preprocessed cube; 48 CRN realisations x 7 levels V=20.5..22.2, 336 injections/arm)
| arm | ctrl>=7 raw/seg | ctrl>=5.5 raw/seg | TNO-2 S/N (rank among seg-passing) | TNO-2 / max seg ctrl | V50 (95% CI) @5.5 | dV50 vs arm0 (CI) | V50 @7 | blind wall s | verdict |
|---|---|---|---|---|---|---|---|---|---|
| arm0 baseline | 41/1 | 126/10 | 7.78 (2) | 1.09 | 21.68 (21.62-21.74) | - | 21.41 | 2.63 | ref |
| arm1 winsor k=3 | 20/0 | 82/11 | 8.21 (2) | 1.29 | 21.73 (21.67-21.78) | +0.05 (0.02-0.08) | 21.46 | 1.62 | discard (gain < 0.10) |
| arm2 SVD-8 whiten | 216/1 | 565/19 | 7.80 (1) | 1.09 | 21.79 (21.71-21.86) | +0.12 (0.04-0.19) | 21.49 | 5.33 | discard (FAR +9) |
| arm3 sub-pixel+post-filter | 0/0 | 5/1 | **9.72 (1)** | **1.42** | **21.84 (21.78-21.91)** | **+0.17 (0.10-0.23)** | 21.58 | 1.25 | **keep** |
| arm4 combo | not run (needs >=2 keeps) | | | | | | | | null |
Recall curve at S/N>=5.5 and seg_ok (V=20.5,20.8,21.1,21.4,21.7,22.0,22.2): arm0 .98 1.0 .96 .83 .50 .12 .04; arm1 .98 1.0 .96 .94 .56 .12 .04; arm2 .98 1.0 1.0 .81 .73 .25 .06; arm3 .98 1.0 .96 .92 .73 .35 .06.
Caveat: arm3's control S/N tail collapses (max 6.85 vs 12.8) because sub-pixel stacking removes integer-shift aliasing structure; a fixed S/N cut is therefore not equal-FAR across arms, but arm3 wins at both 5.5 and 7 cuts and with far fewer control hits. Blind timings are vec path.

## Exp 1C real/bogus (arm0 candidates; 219 injected positives, 126 control negatives; spatial-quadrant cross-fit): INCONCLUSIVE
| model | pooled ROC-AUC | PR-AUC | control FA at 95% recall | FAR reduction vs S/N-only (98 FA) | TNO-2 OOS score |
|---|---|---|---|---|---|
| S/N only | 0.816 | 0.900 | 98 | - | - |
| S/N + existing seg rule | 0.920 | 0.959 | 57 | 42% | pass |
| HGB | 0.994 | 0.997 | 4 | 96% | 0.69 (fails 0.91 thr) |
| LogReg | 0.995 | 0.997 | 2 | 98% | 0.93 (passes 0.68 thr; 22nd pct of positives) |
Metric thresholds met, but verdict inconclusive: velocity-only leak audit AUC = 1.0 (control velocities lie in the anti-reflex cone, injections in the reflex cone; velocity/position not used as features, but features may correlate), negatives are only 126 control peaks, injections are idealised Gaussian sources (domain shift), and HGB scores TNO-2 below its own operating threshold.

## Next engineering steps
1. Adopt arm3 (and the vec kernel) in the main search; re-check on another S19/S20 field and with 2-3 further frozen cubes before claiming.
2. Make 1C leak-free: draw negatives from reflex-cone false tracks (permute-in-time / sign-matched nulls) and inject with real star-field PSF jitter; grow negatives via multiple tiles.
3. Equal-FAR comparison (calibrate each arm's threshold to the same control count) and a prereg for arm1+arm3 combo.
4. Drive injection recovery to V>=22 (recall 0.35 at 22.0 for arm3) with longer baseline/shift-stack depth.
