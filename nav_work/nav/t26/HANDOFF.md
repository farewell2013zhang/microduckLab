# T26 handoff (design 055 §59) - image camera-step check with past-mover regions left out (user idea; offline, online only if clear)
Status: IN PROGRESS. No sub-agents, no GPU, no robot, no training. h2 c3 unchanged, net Be7f, TRUTH=v19, REALSTEP=real.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 heavy jobs.

## Design (fixed before results)
- msf26.py refine_m(): rotation-only correction of the sensors' (REALSTEP=real) step from the 160x90 grey picture, floor-carried prev,
  ITERS 2 rounds, round accepted only if confident + correction <= cap deg + masked mean-abs-diff does not grow; else sensors' step.
  - pc: phase correlation, window = Hann x softened keep-mask, weighted mean removed (mask empty -> exactly t15 stepfix.refine).
  - tile: 4x3 tiles (40x30), textured (std >= 4) and >= 80 % unmasked tiles, per-tile phase correlation (r >= 0.05); median shift,
    inliers within 1 px; accepted if >= 4 inliers and >= 60 % of usable tiles; mean of inliers.
  - Exclusion (MSF_MASK=1): end of frame i-1: previous raw net mask (pre F1 gate; replaced at each net frame, carried between) | tracker
    lock object mask (or SHOLD memory mask when no lock), at net size, carried into frame i by the sensors' step homography, dilated 3 net
    px. Mask > 60 % of the view -> sensors' step. Refined step then used everywhere (net warp/epi/history, tracker homography).
- trk_r26.py = t25/trk_r25.py + MSF flag (off = c3r). Logs out/TAG.sf_ARM.npz (truth turn, step error before/after vs the truth step).
- Arms: sf06 (T15 stepfix SF_MAXDEG=0.6, 2nd baseline), m06 / m2 / m4 (pc, mask on, cap 0.6 / 2 / 4), then tile at the best m cap.
- Checks: flags off vs c3r rows (t9b_l_s37 800 fr) 0 diffs; MSF=sf 0.6 vs MSF=pc mask off cap 0.6: 0 diffs.

## Pick rule (written before any result)
A variant passes if: AW/trk - c3r < 0 with the rec-bootstrap 95% CI excluding 0 (upper < 0), AND kept3 - c3r CI lower bound > -2,
AND vw - c3r CI upper bound < +2. Best = passing variant with the lowest AW/trk (none passes: lowest AW/trk, for tile cap + drawings).
Online only if a variant passes clearly = rule holds AND AW/trk lower on >= 9/12 recordings. Then: live sidecar (t18/trk_live17.py
lineage + MSF), 0 row diffs vs trk_r26 offline on one recording, 8 pairs fresh seeds 139+ vs c3 base (t20/run_t20.sh / t21 setup,
all FOLLOW flags, shebang line 1, skip seeds whose start is inside the no-go margin), seed bootstrap, own queue with DONE marker.

## Phase log
- 23:40 checks (res/chk26.txt, t9b_l_s37 800 fr): flags off vs c3r rows 0 diffs; MSF=sf 0.6 vs MSF=pc mask off cap 0.6 0 diffs.
- Step-error diagnostic on the same 800 fr (sfx26.py; truth step exact only when both frames' render time = a body read, ~50 % of
  pairs; between reads the truth spline itself errs): fast >= 2 deg/fr exact pairs, median imu 0.356 -> sf06 0.361, m06 0.372,
  m2 0.403, tile cap .6/2 0.343, tile no mask 0.334. Image rotation is about as noisy as the sensors (1 net px = 0.53 deg; parallax
  absorbed); mask covers only ~2-3 % of the view here. Added arm (decided before tracker results): tw = tile at the best cap with
  weighted fusion MSF_W=0.5 (rel = imu rotated by half the image correction; two ~equal-noise estimates averaged).
- 23:50 q26.sh started: R1 sf06|m06 , m2|m4 ; best m cap by pick26 ; R2 tC | twC ; R3 tables/err/blobs/fbchain/draws/bench.
- E-core bench (bench26.py, taskpolicy background, python): sf06 3.8 ms, pc+mask 4.9 ms, tile+mask 5.3 ms per frame (mean).
- 02:23 Q26 DONE: best by rule m4, NONE pass, CLEAR NONE -> no online run, no live sidecar. Design doc §59 written.

## FINAL (2026-12-13) - T26 CLOSED
| arm | vw | kept | kept3 | AW/trk | dvw [CI] n/12 | dkept3 [CI] n/12 | dAW [CI] n/12 | rule |
|---|---|---|---|---|---|---|---|---|
| c3r | 13.1 | 40.8 | 46.7 | 53.1 | | | | |
| sf06 | 11.9 | 40.6 | 46.1 | 48.3 | -1.8 [-4.7,+0.9] 7 | -0.6 [-2.6,+1.4] 6 | -4.7 [-9.7,+0.2] 9 | fail |
| m06 | 12.8 | 39.9 | 44.9 | 50.4 | -1.2 [-3.4,+1.3] 7 | -1.8 [-5.0,+1.3] 5 | -3.0 [-8.0,+2.1] 8 | fail |
| m2 | 12.2 | 38.5 | 43.7 | 41.8 | -1.4 [-4.5,+1.5] 8 | -2.9 [-6.5,+0.3] 5 | -12.3 [-20.0,-5.2] 10 | fail |
| m4 | 12.1 | 37.9 | 43.2 | 39.7 | -1.7 [-4.9,+1.5] 8 | -3.5 [-6.6,-0.4] 3 | -14.6 [-22.8,-6.3] 10 | fail |
| t4 | 12.6 | 40.0 | 45.4 | 43.2 | -0.8 [-3.2,+1.8] 7 | -1.3 [-3.2,+0.7] 3 | -9.4 [-13.2,-5.5] 10 | fail |
| tw4 | 13.4 | 40.7 | 46.2 | 45.4 | +0.3 [-2.6,+2.8] 4 | -0.5 [-2.8,+2.2] 4 | -7.7 [-11.6,-3.4] 11 | fail |
- Step error vs exact truth (fast >= 4 deg/fr, median/p90): imu 0.367/0.682; sf06 0.410, m4 0.453/0.903, t4 0.391, tw4 0.367/0.670.
  Slow 0-1: imu 0.094 -> pc 0.024, tile 0.040, tw 0.065. Static strong epi blobs c3r 15.0 % -> m4 7.5 %. Falseblob wrong frames 7269 -> 2958.
- Drawings: draw/removed_fastturn_m4_t9f12_l_s42_f3004.jpg, draw/classes_m4/wrong_falseblob_t9f1_l_s39_f6077_n94.jpg,
  draw/fbchain_m4_t9f2_l_s42_f6648_n877.jpg, draw/worse_m4_t9f12_l_s42_f2823_n70.jpg, draw/worse_aw_m4_t9f12_l_s42_f6896_n78.jpg.
- Deleted cache_* (~6.3 GB), chk/, res/*.npz. Kept res txt, draw/, logs/, out/ (rows + sf_*.npz), sc/.
