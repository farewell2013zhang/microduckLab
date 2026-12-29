# T25 handoff (design 055 §58) - form-b output prior only where the target is believed to be (offline; online only if clear)
Status: CLOSED 2026-12-12 ~23:40 (design doc §58). No sub-agents, no GPU, no robot, no training, no online run (no variant passed). h2 c3 unchanged.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 heavy jobs.

## Design (fixed before results)
- trk_r25.py = t24/trk_r24.py + GATE (t24/prior_rt24.py unchanged, FUSE=b:d:0.95 as fb60/fb30). The gate is built at the END of
  frame i-1 from the tracker state (no circularity), at net size 160x90 (INTER_AREA>0 of the full mask, dilated GDIL=2 net px ~ 8 full
  px), carried into frame i by the same net-size floor-homography step as the prior; P -> P * gate (outside the gate no prior; the
  stored next prior stays the fused p1).
  - g1: tracker lock's object mask while the lock is trusted (TR.prev_track and TR.trusted);
  - g2: g1 + SHOLD's remembered trusted target mask (TR.mem, camera-carried) while no lock exists;
  - g3: g2 but untrusted locks count too.
- Arms: g1_60 g2_60 g3_60 (T = 6 s, d 0.9870), then best of these (pick rule) at T = 3 s (d 0.9742) -> 4 replays.
- Checks (done 21:15): t9b_l_s37 800 frames: FUSE=0 GATE=g3 vs c3r rows 0 diffs; FUSE=b:0.9870:0.95 GATE=0 vs t24 fb60 rows 0 diffs.
- Evaluation as T24 (q25.sh): fin25 (vw/kept/kept3/AW-per-tracked, rec bootstrap CI, n/12) vs c3r, netsum25 (recall by speed bin,
  false blobs), err25 (err classes), stop25 + draw25s (169 stop events), fbchain25 (false-blob chains), draw25e (classes incl. longest
  stop-loss and longest false-blob run) for the final best; gatestat (how often the gate is lock / mem / none).

## Pick rule (written before any result)
A variant passes if: kept3 - c3r > 0 with the rec-bootstrap 95% CI excluding 0, AND the CI upper bound of (AW/trk - c3r) < +3 points,
AND the CI upper bound of (vw - c3r) < +3 points. Best = passing variant with the largest kept3 mean gain (none passes: largest kept3
mean gain, for the T = 3 s arm and drawings only).
Online run only if a variant passes clearly = pick rule holds AND kept3 better on >= 9/12 recordings (pick25 'CLEAR'). Then: live
sidecar t25/trk_live25.py = t18/trk_live17.py + trk_r25 gate+prior, 0 row diffs vs trk_r25 offline on one recording, 8 pairs on fresh
seeds 139+ vs c3 base (t20/run_t20.sh / t21 setup, all FOLLOW flags, shebang line 1), seed bootstrap, own queue with DONE marker.

## Phase log
- 21:20 q25.sh started (R1 g1_60 | g2_60 -> g3_60; R2 best_30; R3 tables/err/stops/fbchain/draws). Part B analysis in parallel (light).
- 21:55 Part B done (b25.py, res/b25.txt, res/b25_slow.txt, res/b25_feat.npz, res/b25_locks.json, draw/partB/).

## §58-prep notes: Part B (c3r = Be7f + h2 c3, 12 tuning recs, analysis only)
Lost moving (target visible, speed > 0.1 m/s): 5146 of 11461 visible-moving frames (missed 2277, sparse 1319, notlocked 1550).
Excess = lost frames in the region minus (frames in region x loss rate of the reference region) = what the direction could recover at best.
| direction | region (lost of visible-moving) | ref rate | excess lost-moving (all3 / recall-only) | AW frames | on-robot cost |
|---|---|---|---|---|---|
| 1 ego-motion / step-error robustness at fast turns | turn >= 2 deg/fr: 3145 of 5807 (54%) | 38.5% (<1) | 907 / 394 | false-blob births 7.4/1000 at >= 4 deg/fr vs 1.8 slow: excess 317 locks x 11 fr = **3373** of 7269 falseblob wrong frames | training-side (step-error / fast-turn augmentation, real-step data): 0 ms |
| 2 border-cut targets | cut 3152 of 6163 (51%) | 37.6% | 832 / 366 (61% overlap with turn >= 2) | - | training-side: 0 ms |
| (1') fast raw image motion | raw >= 30 px/fr: 1867 of 2886 | 37.3% (3..30) | 789 / 558 (same frames as 1 mostly) | - | - |
| 3 resolution / crop for far / small | area < 1600 px: 1280 of 1758 (73%); dist >= 3 m: 841 of 1229 (68%, 659 missed) | 53.6% / 42.1% | 337 / 416; far 324 | - | full 2x input = 4x net (~+300 ms: no); target crop 2x (~48x48 net px) ~ +16-20% net (~+15-20 ms) |
| 4 longer frame baseline (t-k) | slow movers 0.01..0.1 m/s: only 485 visible, 228 lost; every mover >0.1 m/s already >= 2 px/fr own motion | - | <= ~100 | - | 2nd epi pair + 2 input ch: ~+10-20 ms |
| low contrast | dLab < 20: 114 frames | 44% | 34 | - | - |
Other directions the data points to (not net): (a) SHOLD memory re-locks on a non-target blob: mem@-born false locks 244 locks / 4839 of
7269 falseblob wrong frames (67%); net@-born 2430. (b) close range < 1 m: 819 notlocked frames (tracker/trust chain, big targets).
(c) stopped > 1.5 s: 4053 lost frames (appearance / hold, a motion net cannot see them). False blobs: 535/570 locks born > 40 px from the
target (not its shadow/reflection), 569/570 with net light < 0.5 (light head does not flag them), 25 touch the border.
Ranking for the net: 1 ego/turn robustness (biggest on both kept and AW, zero runtime) > 2 border-cut (same frames largely, same
training fix) > 3 target crop for far/small (~330-420 frames, +15-20 ms) > 4 longer baseline (~100 frames). Outside the net, the mem@
false relock (4839 AW frames) is the largest single AW source.
- 23:25 Q25 DONE: best by rule g3_60, NONE pass, CLEAR NONE -> no online run, no live sidecar.

## FINAL (Part A)
| arm | vw | kept | kept3 | AW/trk | dkept3 [CI] n/12 | dAW [CI] | dvw [CI] | rule |
|---|---|---|---|---|---|---|---|---|
| c3r | 13.1 | 40.8 | 46.7 | 53.1 | | | | |
| g1_60 | 14.8 | 40.7 | 45.9 | 55.5 | -0.8 [-3.2,+1.4] 4 | +2.3 [+0.3,+4.6] | +1.2 [-1.2,+3.2] | fail |
| g2_60 | 14.8 | 40.8 | 46.0 | 56.9 | -0.6 [-3.1,+1.7] 4 | +3.6 [+0.9,+6.4] | +1.1 [-1.2,+3.3] | fail |
| g3_60 | 14.4 | 41.3 | 46.5 | 56.0 | -0.2 [-2.5,+2.0] 4 | +2.6 [-0.8,+6.0] | +0.7 [-1.4,+2.5] | fail |
| g3_30 | 14.6 | 41.0 | 46.2 | 55.9 | -0.4 [-3.3,+1.9] 7 | +2.5 [-0.3,+5.0] | +1.0 [-1.5,+2.9] | fail |
- Gate open on 24% of net frames (g3_60). Net recall 63.6 -> 65.6-65.7 (fb60 67.8); false blobs unchanged 1.266/fr; chains unchanged.
- Stop events 169: c3r 56, g3_60 62 (fb60 73). Wrong locks: g1 +813 (falseblob +366, slide +435), g2 +1561, g3_60 +1207.
- Reading: fb60's gain came from outside the lock (flickering not-yet-locked target blobs bridged); restricting to the lock keeps
  only the harmful half (prolonging locks, which are often wrong even when trusted). Output-prior line closed.
- E-core: gate 0.35 ms/net frame (res/time25.txt) + form b warp/fuse 3.3 ms (t24).
- Deleted cache_g* (~4.4 GB), res/*.npz, chk/. Kept res txt/json, draw/, logs/, out/, sc/.
