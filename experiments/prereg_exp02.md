# Preregistration EXP02 (Astra gates 1-3), written before any scored run

Written after: tile freezing, the frozen manifest, the Linux parity and A/A integrity gate, and a smoke test that ran on Train/Cal tiles only with tiny counts (no Test or TNO-2 tile was read by the smoke test).
Code: `experiments/exp02_core.py`, `exp02_run.py`, `exp02_analyze.py` and `vec_stack.py` (EXP02 decouples bilinear shifting from the post-stack filter).
Host: boat.dev large sandbox, linux x86_64, 8 vCPU. `libvec_stack.so` is built with `gcc -O3 -ffp-contract=off -fno-fast-math`.
The ledger `prereg` entry records the sha256 of this file and of `exp02_frozen_manifest.json`.

## Frozen tiles

Every tile is a TESScut stream of 80x120 px in 3-h bins (`stream_cut.fetch`), with Gaia DR3 G<20 star-model inputs and a bright-star mask (Tmag<8).
|b| is computed with astropy SkyCoord at the tile centre. `usable_deg2 = proj_plane_pixel_area(wcs) * (~star_mask).sum()`.

| tile_id | split | field | sector | RA | Dec | b (deg) | usable deg2 | shape (T,H,W) | sha256 |
|---|---|---|---|---|---|---|---|---|---|
| train_crowded_cyg_s14 | train | crowded | 14 | 304.9995 | 40.0021 | 2.07 | 0.2937 | 121,80,120 | 45e2a3829937b67aecd259e1bb545bc4792cc2825cec2aedd30aa11aba13a696 |
| train_sparse_s003 | train | sparse | 3 | 18.4630 | 0.2582 | -62.09 | 0.2935 | 188,80,120 | efdb0e0dbb8a2508d4d71de2e9797767114dfec502cae8f3e3563e4abcb43ee2 |
| cal_crowded_cas_s18 | cal | crowded | 18 | 19.9989 | 60.0025 | -2.67 | 0.3210 | 185,80,120 | 74b27c197581a9a19300eb44c3b74fcd01cb114e69836ed85e62da847ceec83f |
| cal_sparse_s042 | cal | sparse | 42 | 30.7901 | 12.5099 | -46.71 | 0.3084 | 166,80,120 | c9cc947f89419b826b84bf9a7be10bdfec51b5d64f167ef7f55d42c112406fc6 |
| test_crowded_chaos_s19 | test | crowded | 19 | 84.8479 | 30.5691 | -0.29 | 0.2739 | 189,80,120 | 78e73efef17e601b7cf72e620b921a811b6c3aad52f4472213e35fbfea848829 |
| test_sparse_s045 | test | sparse | 45 | 135.4630 | 16.9122 | 36.26 | 0.3192 | 179,80,120 | 9de46ccf26b81fadb13bfc008eec039cb4e8c1b6cd90eddbc4280b86628a8603 |
| pc_tno2_s19 | posctrl | tno2 | 19 | 78.6646 | 38.9369 | 0.16 | 0.3303 | 189,80,120 | 8412ccb87516909403d6511fb9b912e5931acb570b2ed381ec543d80a8dd6f02 (exp01 frozen cube reused, sha verified) |
| pc_tno2_s59 | posctrl | tno2 | 59 | 82.0895 | 38.8712 | 2.32 | 0.2946 | 201,80,120 | e540c01149d0089bf1d3b968b87a0eb24c424eab75c328ae4978da992f3fbe93 |
| pc_tno2_s73 | posctrl | tno2 | 73 | 82.9279 | 38.8205 | 2.84 | 0.3260 | 156,80,120 | 2b3542025d988cce1ba0438a11af18427e0317ad3b66b99e8766f60c967957bc |

Split checks:
- Every pair of tiles from different splits is >5 deg apart; the minimum is 8.4 deg.
- Crowded tiles have |b|<15 (Train, Cal) or |b|<10 (Test). Sparse tiles have |b|>25.

Declared caveats:
- train_crowded_cyg_s14 has only 121 bins (about 15 d of S14 coverage at this position).
- test_crowded_chaos_s19 contains the known TNO (19521) Chaos. It is a real moving object, so it counts as a `search` detection, never as a false alarm. FAR uses only controls.
- The TNO-2 tiles are positive controls only. They are never used for training, calibration or cut freezing.

## Common machinery

- **Preprocessing** (unchanged from exp01): Gaia-ePSF star subtraction → median → PCA k=12 → clean hp=15 → mask → weights → matched filter σ=0.8.
- **Gate 2 arms.** The arms differ only in what is stacked. The 6-segment test always uses the filtered `img`.

  | arm | stacked cube | shifts | post-stack filter |
  |---|---|---|---|
  | arm0_baseline | filtered img | integer | none |
  | arm3a_bilinear_only | filtered img | bilinear | none (psf 0) |
  | arm3b_postfilter_only | unfiltered res | integer | σ=0.8 |
  | arm3_subpixel_psf | unfiltered res | bilinear | σ=0.8 |
  | arm3c_winsor_subpixel_psf | res winsorised at z=±3 | bilinear | σ=0.8 |

- **blind()** (unchanged from exp01): fast regime 1-6 px/d coarse-to-fine, with coarse seeds at S/N≥4.5. Slow regime 0.15-1 px/d on the full grid, group 4. The reflex cone is ±30°.
  - Detections are collected down to an S/N floor of 4.2 and deduplicated (3 px, 0.4 px/d). Every detection gets the 6-segment test.
  - sign=+1 is the search. sign=-1 is the time-reversed (TR) control.
- **Cadence-block permutation null:** the prepared cube is reordered in time in blocks of 8 bins (1 d) with timestamps fixed, then searched with sign=+1 only. Seeds are 1000+10·tile_index+k (Train), +100 (Cal) and +200 (Test).
- **Injections** use common random numbers: each realisation injects the same sources into every arm.
  - 7 levels per realisation, V ∈ {20.0, 20.4, 20.8, 21.2, 21.6, 22.0, 22.4}, in a random order.
  - Even realisations are fast: rate area-uniform in [1.05, 4.5] px/d. Odd realisations are slow: [0.17, 0.95] px/d.
  - Angle uniform within ±28° of the tile's reflex θ0. On-chip ≥80% of bins, start position not masked, minimum separation 16 px.
  - Seeds are split×100+tile_index (train 11, cal 22, test 33), times 1000, plus r.
  - Standard PRF: Gaussian σ=0.5, injected after star subtraction (exp01 protocol).
- **Local recovery** (the exp01 `recover()` curve, kept): ±0.2 px/d window at 0.04 px/d steps, peak within 2 px of truth.
  - The norm is the arm's blind fast-regime norm for fast sources, and the robust scatter of group-1 slow-grid maps for slow sources.
  - Both norms come from the uninjected tile.
- **e2e recovery:** the injected cube goes through the full `blind()` (sign +1). Truth stays hidden until after the search.
  - Matching is greedy 1-to-1 in descending S/N, with hypot(dx,dy)≤2.5 px at tref and hypot(dvx,dvy)≤0.25 px/d.
  - The denominator is every injected source.
- **Hit definition** (both protocols): S/N ≥ the arm's frozen equal-FAR cut, with no segment requirement. Seg-passing variants are reported only.
- **V50:** a logistic fit of hit versus V, by maximum likelihood. CIs come from a paired bootstrap over realisations (300 resamples, seed 7), with percentile 95% CIs.

## Calibration: equal-FAR cuts (frozen before Test)

- For each arm, TR controls are pooled over both Cal tiles and both regimes. A_cal = 0.6294 deg² (one sector each).
- Raw cut:
  - k_raw = floor(α_raw·A_cal), with α_raw = 10 per deg² per sector.
  - cut_raw = s_(k+1) + 1e-4, where s is the descending list of raw TR control S/N values, with a floor of 4.5.
- Secondary seg cut: computed the same way on seg-passing TR controls, with α_seg = 2. It is reported only.
- Cross-check, reported: permutation controls (K=4 per tile) at the cut, per realisation, and FAR curves (4.5-7.0) per deg² for TR and permutation controls.
- **The Gate 2 primary hit threshold for each arm is its own cut_raw.**

## Counts

| phase | what |
|---|---|
| Train | arm3 e2e R=24 per Train tile; K=6 permutations per Train tile |
| Cal | TR and K=4 permutations per arm per tile; arm3 e2e ML positives R=16 per Cal tile |
| Test, Gate 2 local | R=48 per Test tile × 5 arms |
| Test, e2e | R=24 per Test tile × 5 arms, the same injections as local r<24 |
| Test, Gate 1 E-PRF | R=12 per Test tile, arm3, realisations 1000-1011 |
| Test, controls | TR plus K=4 permutations per arm per tile |
| Positive controls | TNO-2: blind per arm on S19, S59 and S73 |

## Gate 1: injection-recovery validity (arm3; arm0 reported)

Four checks, two per regime:
- (a) Paired local-vs-e2e offset d = V50_local − V50_e2e on the same Gaussian injections (Test, r<24, both tiles), per regime (fast, slow).
- (b) Empirical-PRF self-subtraction d = V50(E_post) − V50(E_pre), per regime.
  - The PRF is the per-bin Gaia-fitted ePSF (`starmodel.fit_and_subtract`, 0.5-px nodes, bilinearly sampled, normalised to unit flux).
  - E_post injects it into the star-subtracted cube. E_pre injects it into the raw flux, then refits and subtracts the star model, with the PCA reference = the median of the injected raw cube.
  - Recovery uses the local protocol at the arm3 cut.

Verdict:

| verdict | rule |
|---|---|
| keep | all four \|d\| ≤ 0.20 mag |
| discard | any 95% CI lies entirely outside [−0.20, +0.20] |
| inconclusive | otherwise, or any V50 not estimable |

## Gate 2: sub-pixel stacking and post-filter

The primary metric is the paired ΔV50 = V50(arm) − V50(arm0) under local recovery, pooled over both Test tiles and both regimes. Positive means deeper.

Also reported, without verdict use:
- the same per {crowded, sparse} × {fast, slow};
- the e2e ΔV50;
- counts at S/N≥5.5 and at the cut: search, TR, permutation, raw and seg;
- TNO-2 S/N, rank and margin over the cut in S19, S59 and S73.

FAR validation:
- k_exp = α_raw·A_test, with A_test = 0.5931 deg².
- It passes when the pooled Test TR raw count at the cut is ≤ max(2·k_exp, k_exp+3).

TNO-2 pass: a match within 3 px and 0.4 px/d of the recorded track, with S/N ≥ the arm's cut.

Rules for arm3, arm3a and arm3b, each versus arm0, with threshold 0.10:

| verdict | rule |
|---|---|
| keep | local CI lower bound > 0, point ≥ 0.10, e2e point > 0, FAR validation passes, and TNO-2 passes in ≥2/3 sectors |
| discard | CI upper bound < 0.10, point ≤ 0, or FAR validation fails |
| inconclusive | otherwise |

For arm3c the comparison is arm3c versus arm3, with threshold 0.05 and the FAR and TNO-2 checks applied to arm3c.

Mechanism decomposition, reported:
- bilinear only: ΔV50(3a)
- post-filter only: ΔV50(3b)
- interaction: V50(3) − V50(3a) − V50(3b) + V50(0), with a bootstrap CI.

## Gate 3: real/bogus on arm3

- **Selector:** positives and negatives come from the same `blind()` on arm3 cubes, keeping detections with S/N≥5.0 whose rate lies in the injection support (fast 1.0-4.55 or slow 0.12-1.0 px/d).
  - Positives are truth-matched e2e detections.
  - Primary negatives are cadence-block permutation detections (sign +1).
  - TR controls are a stress test only and are never used for training.
- **Features:** the 7 exp01 features (sn, seg_chi2, min_seg_z, max_seg_share, rel_slope, offtrack_ratio, log_star_dist). No velocity or position features.
- **Models:**
  - Primary: StandardScaler + LogisticRegression (C=1). Sample weights balance the two classes, and within each class every Train tile gets equal total weight. A development diagnostic on Train found that the S3 sparse tile is systematics-dominated, with about 1,000 fast detections at S/N≥5 in search, TR and permutation alike, so it would otherwise supply about 30 times more negatives than the crowded tile.
  - Secondary, reported: HGB (200 iterations, lr 0.05, 15 leaves).
  - Training uses Train only.
- **Thresholds:** frozen at 95% recall on Cal positives only (the 5% quantile of Cal positive scores), with no pooling of out-of-fold positives.
  - The S/N-only comparator threshold is frozen the same way.
  - The 6-segment rule is seg_ok & S/N≥5.0.
- **Leak audits:** HGB on (vx, vy) only and on (x0, y0) only, trained on Train. AUC is evaluated on Cal (frozen) and on Test.
- **Evaluated once on Test:**
  - Test recall on Test arm3 e2e positives.
  - False alarms on Test permutation negatives (K=4 per tile) and on Test TR controls, compared with S/N-only and the 6-segment rule.
  - TNO-2 LogReg score versus the threshold in all 3 sectors.

Verdict:

| verdict | rule |
|---|---|
| inconclusive | fewer than 20 Test positives or 20 Test permutation negatives |
| inconclusive | any of the 4 leak AUCs (Cal and Test; velocity and position) outside [0.40, 0.60] |
| keep | LogReg permutation FA ≤ 0.5·min(S/N-only FA, seg-rule FA), LogReg TR FA ≤ min of both comparators' TR FA, Test recall ≥ 0.90, and TNO-2 ≥ threshold in ≥2/3 sectors |
| discard | otherwise |

## Integrity

- Test tiles and TNO-2 positive-control tiles are read exactly once, in `exp02_run.py test`, after the Train models and Cal operating points are frozen and logged.
- That pass is bracketed by ledger `note` entries. Verdicts are written by `exp02_analyze.py` mechanically, from the rules above.
- Nothing is re-run after Test is read. Any later exploratory analysis is labelled as such and carries no verdict.
