# t61b: T61b = remove the false types F1-F5 of S3 / S4 (offline mover detector, design 055) with general logic. STARTED 2026-12-26 ~18:00
Baseline NEW = V1w+W1+W2b. Rules: offline CPU, <= 2 heavy processes, no GPU / robot / commits; t58/t53/t60/t61 code never edited (copies here).
Python ~/MicroduckLab/.venvs/vision-sim/bin/python. Inputs: T61 ALL-run outputs t61/out/sets/{fresh59,sim,yard61}/NEW+S1+S2+S3+S4+OVX=0.
## Plan + expected step times
1. qdev.sh: dev ALL runs (T61 config) on probe chunks (dP, ~70 min) + old yard y60c/y60f (dY, ~60 min) in parallel (T61 dev outputs were deleted).
2. Fixes as POST-FILTERS on the S3 / S4 objects of the ALL run (pf61b.py; main objects untouched, so no detector re-run):
   F1/F2 local re-registration within the pose-error bound + out-of-view = unknown; F3 parallax disocclusion test; F4/F5 see-through /
   light test; S4 pinned-under-camera-motion rule. Dev on s280/s281 wrong frames, probe, diag59, y60c/y60f: ~4-6 h.
3. Final queue (no tuning): post-filter on fresh59 (4 twin) + sim + y61, combos, scoring (dsc61 / score61 copies), drawings, videos: ~2-3 h.
Dev / eval split: dev = probe, diag59 (s310/s321 chunk 0), twin s280/s281, y60c/y60f. Final unseen = twin s282/s283, sim 5 domains, y61 all 8.

## STATE 2026-12-26 ~23:30 (handoff at ~120k context; queue running, nothing waits on it)
Running: qdev.sh (dev ALL runs dP probe 6/11 chunks done, then dY y60c+y60f; ~2 h, 1 slot, logs/QDEV.DONE) -> q61b.sh (nohup, waits for
QDEV.DONE itself; A dev check pf on dP/dY, B final pf on fresh59/sim/yard61 (2 slots), C combos, D scoring, E types/F5, F videos,
G tables; marker logs/Q61B.DONE | Q61B.FAIL, log logs/q61b.log). Expected ~4-5 h after QDEV.DONE (DONE ~05:00 2026-12-27).
Next agent: ONE blocking wait `until [ -f logs/Q61B.DONE -o -f logs/Q61B.FAIL ]; do sleep 900; done`, then write res/t61b.md, design doc
§108 (backup already made: vision-sim/debug/design_055/track_nav_design.md.bak_t61b_2026-12-26), final report (in Chinese for the user).

## Code (t61b)
common61b.py (clip by set, ALL-run S3/S4 objects), corr61b.py (t61 corr_ + offset + best rho), pf61b.py (THE post-filter: RR / LT / PX / VD,
docstring = the rules), evalrun61b.py (= t61 evalrun61, outputs into t61b), dsc61b.py (= dsc61 + fobj list of false regions), score61b.py
(= score61, results into t61b), types61b.py (F1-F5 counts before/after + drawings), f5main.py (light-test classification of main-object
false regions = shadow-map edge count), video61b.py, tables61b.py, dev/ (viewers, sc.sh dev scorer, fo.py false-object lister).
Params frozen = pf61b.PP as of dev6 (Bw = clip(round(0.8 + 0.4 x rotation_deg), 1, 6); ring shift used only if it lowers the ring residual
to < 0.7 x unshifted and < 25; strict reference J = 1; light test per px (mult / additive white, clipped channels one-sided), LFR 0.6 +
pixel trimming of light px; disocclusion DP / ext / side; S4 view dependence: hold ended early while camera moved >= 1 cm or >= 2 deg;
S3 object kept only if >= 50 % of its judged frames survive and >= 3 survivors within 6 frames).

## Findings during dev (twin s280/s281 T61 wrong frames, diag59)
- Pose error (estimated vs true rotation, dev twin): p95 0.8 px (< 1 deg) .. 4.9 px (> 6 deg), max 9 px; T61's J was 1..4 px -> F1/F2.
- Many S4 'appeared' blobs after 10-18 deg turns do NOT match even with J = 16 although the pose error is 2-3 px and there is no motion
  blur (Laplacian variance flat vs rotation rate): view-dependent RENDER shading (screen-space AO at wall/floor seams, far-floor texture
  minification, jagged shadow maps) -> handled by the light test + S4 view-dependence rule.
- Twin jagged shadow-map edges shimmer -> S3 / S4 changes that are darkening of the same surface (gain ~0.45, chroma kept) -> light test.
- Slow movers (sim s321 boxes): a fixed +-3 px window absorbed their motion (first version lost all S3 hits there) -> window now from the
  pose-error model (1 px at low rotation).
Dev numbers (s280+s281; NEW false 0 / spill 6 / seg 21; C12 8 / 8 / 23; T61 C12_S3 55 / 53 / 37 hits 395; T61 C12_S4 583 false):
dev6 C12_S3+pf false 13 (8 of them C12 main objects) / spill 25 / seg 34 / hits 347; C12_S4+pf 11 / 32 / 25; C12_S3+S4+pf 16 / 49 / 36.
diag59 (s310 + s321 chunk 0): T61 C12_S3 0 false / spill 24 / hits 137; C12_S4 20 / 46; dev6 C12_S3+pf 0 / 23 / 136; C12_S4+pf 0 / 23 / 118.
Remaining S3 false on dev: s281 4073-75 (striped box switches from lit to near-black, gain < 0.3), 4029, 4815; most spill = 'ref miss ->
hit + small fragment' (mover found with a fragment outside the truth).
