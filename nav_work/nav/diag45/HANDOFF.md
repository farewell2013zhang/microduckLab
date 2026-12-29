# diag45 — T42 fixation verdict diagnosis (design 055, offline only, 2026-12-18)

Offline DIAGNOSIS on the 3 T42 re-runs with full frames (t34/runs/t42v_l_s{217,218,233}_frames — DO NOT delete). No twin runs,
no tracker code changes. nice -n 19, <= 2 processes, vision-sim venv python.

## Questions
A. real moving-target fixations ended still / cannot-tell: blocker class per case.
B. offline variants on the same frames: full res, longer window (up to 4 s, before+after), T43b relative test.
C. same on wrong candidates ended cannot-tell (~40, by distance): still (good) / move (bad).
D. (added by coordinator) full-frame mover search during each standing window: recall by distance and window length
   (0.5/1/1.6/3 s), false movers per window (near < 0.6 m), does it reject the wrong candidate, ms/frame half/full res.

## Plan / files
1. seg44/render44.py t42v_l_s{217,218,233} -> seg44/seg/*.seg44.npz (target mask truth).
2. pose45.py TAG -> out/TAG.pose45.npz: per frame TRUE camera pose (cv axes, portrait K f=434.56, cx 179.5, cy 319.5) from the
   render44 spline (-6 ms), EMULATED sensor pose (realstep19 model: 5 ms + N(0,2) ms delay, play AR(1) 0.2 deg tau 1 s on cam x/y,
   encoder rounding, yaw bias 0.1 deg/s), camera turn w, body speed, projected target hull area (occlusion), depth renders at
   case frames; case list (real fixations from fx42.json + live.jsonl lock points labelled with mask truth + label rule L;
   synthetic standing windows: body ~still, >= 4 still frames in 1.6 s, target moving > 0.1 m/s mask >= 40 px; stationary
   non-target points on colour edges).
3. look45.py -> out/look45_TAG.jsonl: per case variants
   E4 = online replica (half res, emulated pose, still frames w<20, 4 frames / 1.6 s, disk mask at lock point, carried when dead),
   T4 = E4 with true pose, F4 = full res, EL = long after (t0..t0+4 s), EB = long both (t0-4..t0+4), R = rel43b REL_SET (window
   1.6 s / RL 4 s), TM = truth mask as candidate (target cases), C = full res + long + rel combination summary.
4. full45.py -> D (full-frame mover search).
5. sum45.py -> res/diag45.md tables, draw/ pictures; design doc §84.
Queue: q45.sh -> logs/Q45.DONE | Q45.FAIL.

## Status
- 2026-12-18: plan written, building scripts.
- 2026-12-18: scripts pose45/depth45/look45/full45/sum45 written + dev-checked (evid s=1 == fixate42._evidence 0 diffs; homography
  convention checked photometrically; disk radius = online 'half' (HS=1) matches online ne best, replica 8/12 on s217 dev).
  DONE: q45 + q45b (long baseline) + q45c (truth-mask long baseline); sum45 -> res/diag45.md, draw/; design doc §84 appended. Finished.
