# T26b handoff (design 055 §60) - image camera step with past movers masked, try to remove T26's kept loss (m4 machinery)
Status: IN PROGRESS. No sub-agents, no GPU, no robot, no training. h2 c3 unchanged, net Be7f, TRUTH=v19, REALSTEP=real.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 heavy jobs.
Code: trk_r26b.py = t26/trk_r26.py + flags (all off = T26 exactly), msf26b.py = msf26.py + tex_frac / box_widen / WTable.
All variants on m4 = MSF=pc MSF_MASK=1 MSF_CAP=4.

## Variants (fixed before results)
- V1 v1: MSF_SPLIT=1 - image-corrected step only for the net input / epi / history / prior warp; the tracker homography Hm (lock carry,
  prediction, APP gate, trust/SHOLD memory warp) keeps the sensors' (IMU) step. Exclusion carry already used the sensors' step.
- V2 v2: MSF_WT=res/wt26b.json - accepted image correction scaled by w(turn bin, r0 bin): turn = sensors' step angle deg/frame, bins
  0-1/1-2/2-4/4+; r0 = first-round phase-correlation peak, tertiles. w per cell = clip(sum c.e / sum c.c, 0, 1) (least-squares gain of the
  correction rotvec c onto the true IMU error rotvec e) on exact-truth pairs of the m4r replay of the 12 tuning recs (fitw26b.py; cells with
  n < 200 take the turn-bin value).
- V3 v3: MSF_BOX=0.25 MSF_BIG=0.02 MSF_TEX=T - exclusion widened to the lock (or SHOLD memory) bbox and to the bbox of every raw-net
  component >= 2 % of the view, margin 0.25 x box side + 3 net px (recomputed each frame from the unwidened base, so it never grows by
  itself); correction skipped (sensors' step) when the unmasked textured share (|Sobel|/8 >= 6 grey/px) < T. T from fitw26b.py on m4r:
  upper edge of the contiguous lowest tex deciles whose median fix error > median IMU error (all turns, exact pairs), clipped to
  [5th, 30th] percentile of tex.
- V4 v4: union of the flags of V1..V3 that have dkept3 mean > m4r dkept3 mean AND dAW CI upper < 0; if fewer than 2 qualify, the two
  with the highest dkept3 mean among those with dAW mean < 0 (if still < 2: the two with the highest dkept3).
- m4r: T26 m4 re-run (+ MSF_LOGB=1 extra log only) - must give 0 row diffs vs t26/out m4 on all 12 recs. Off vs c3r 0 diffs (800 fr).

## Pick rule (same as T26, written before any result)
A variant passes if: AW/trk - c3r < 0 with the rec-bootstrap 95% CI excluding 0 (upper < 0), AND kept3 - c3r CI lower bound > -2,
AND vw - c3r CI upper bound < +2. Best = passing variant (v1..v4) with the lowest AW/trk (none passes: lowest AW/trk, for drawings).
Online only if a variant passes clearly = rule holds AND AW/trk lower on >= 9/12 recordings. Then: live sidecar (t18/trk_live17.py
lineage + the fix), 0 row diffs vs trk_r26b offline on one recording, 8 pairs fresh seeds 139+ vs c3 base (t20/run_t20.sh / t21 setup,
all FOLLOW flags, shebang line 1, skip seeds whose start is inside the no-go margin), seed bootstrap, own queue with DONE marker.

## Phase log
- 02:32 checks (res/chk26b.txt, t9b_l_s37 800 fr): off vs c3r 0 diffs; m4 vs T26 m4 0; MSF_LOGB vs m4 0; v1/v2/v3 smoke run, differ as expected. q26b.sh started.
- 03:58 q26b FAIL at v3: TEX parse bug (awk /^TEX/ also matched TEXBIN lines); v2 done. Fixed; q26b2.sh resumes from v3 (TEX 0.0586 = 5th-percentile clip per rule). m4r vs T26 m4: 0 diffs on all 12 recs.
- 05:42 Q26B (q26b2 + q26b3 for the draw-case fix) DONE: best by rule v1, NONE pass, CLEAR NONE -> no online run. Design doc §60 written.

## FINAL (2026-12-13) - T26b CLOSED
| arm | vw | kept | kept3 | AW/trk | dvw [CI] n/12 | dkept3 [CI] n/12 | dAW [CI] n/12 | rule |
|---|---|---|---|---|---|---|---|---|
| c3r | 13.1 | 40.8 | 46.7 | 53.1 | | | | |
| m4r | 12.1 | 37.9 | 43.2 | 39.7 | -1.7 [-4.9,+1.4] 8 | -3.5 [-6.5,-0.4] 3 | -14.6 [-22.7,-6.5] 10 | (ref, = T26 m4, 0 diffs) |
| v1 | 11.3 | 38.3 | 43.6 | 38.5 | -2.2 [-4.6,+0.2] 9 | -3.1 [-5.9,-0.6] 4 | -16.2 [-24.7,-8.3] 10 | fail |
| v2 | 12.6 | 40.2 | 45.7 | 45.7 | -1.1 [-3.1,+0.9] 6 | -1.0 [-4.2,+2.0] 3 | -6.8 [-10.8,-2.9] 10 | fail |
| v3 | 11.0 | 40.9 | 46.7 | 38.4 | -2.8 [-4.6,-1.0] 10 | +0.0 [-3.0,+2.9] 7 | -15.4 [-22.4,-8.0] 11 | fail (kept3 lower -3.0 only) |
| v4 (v1+v2+v3) | 12.6 | 40.0 | 45.8 | 45.0 | -0.8 [-2.0,+0.5] 6 | -0.8 [-2.4,+0.8] 4 | -8.1 [-12.2,-4.5] 11 | fail |
- Recall >=5 deg/fr 56.7 -> m4r 51.1, v1 50.8, v2 55.1, v3 52.1, v4 55.2. Lost-kept frames c3r 11719, m4r 12412, v3 11804.
- Board case f2823: v1 keeps the lock on the board (fixed), v3 locks a far orange post (not fixed).
- E-core ms/frame: pc+mask 4.8, v3 5.2. Deleted cache_* (~4.2 GB), chk/, res/*.npz. Kept res txt + wt26b.json, draw/, logs/, out/, sc/.
