# T22 handoff (design 055 §55) - detection net: Et13e3 vs Be7f in h2 (c3 unchanged)
Status: DONE 2026-12-12 (design §55). Offline only: Et13e3 did not pass the offline rule -> no online runs (seeds 139+ still unused).
h2 not changed. No sub-agents. No GPU, no robot. vision-rs untouched.

## Setup
- Base arm = T19/T20 c3r (vpy_t19, REALSTEP=real, Be7f cache t19/cache_real, TRUTH=v19; files t19/out, t19/truth). Not re-run; b7chk = Be7f
  through t22/trk_r22.py on 2 recs must give 0 row diffs (res/b7chk.txt).
- e3 arm = same env, NET=Et13e3 (vision-sim/models/motion_net/Et13e3/last.pt), new cache t22/cache_e3 (real step).
- Scripts: trk_r22.py (= t19/trk_r19b + NET env), rp22.sh, score_h22.py, sum22.py, fin22.py (per rec + bootstrap), net22.py / netsum22.py
  (net-level recall / false blobs by distance, turn, moving vs stopped), err22.py (wrong-lock + lost-kept classes), why22.py, draw22w.py, q22.sh.
- Same structure: state_dict keys/shapes identical, 1,965,131 params, 0.80 GMAC, same class weights (checked).
- Note: the offline c3r baseline has no STEPFIX (as T19-T21).

## Phase log
- P1 started (q22.sh): 2 lanes x 6 recs e3, then b7chk, tables, net stats, errors, drawings, E-core timing.
- P1 done (Q22 DONE). b7chk 0 row diffs on 2 recs. Tables res/table22.txt, res/fin22.txt, res/netsum22.txt, res/err22.txt, res/time22.txt, res/why22.txt.
- P2 (inline): err22 per-frame classes res/cls_*.npz, draw22e.py class drawings draw/classes_{c3r,e3}/, roc22.py operating-point sweep res/roc22.txt.
- P3: E-core timing done in the queue (tm rows deleted after; per-run means Be7f 118/96, Et13e3 103/121 ms per net frame).
- P4: online skipped (rule).

## Results (12 tuning recs, real step, TRUTH=v19; recording bootstrap 95% CI)
| arm | vw | kept | AW/trk |
|---|---|---|---|
| c3r (Be7f) | 13.1 | 40.8 | 53.1 |
| e3 (Et13e3) | 13.7 | 36.0 | 46.7 |
| e3 - c3r | +0.1 [-3.6,+3.2] 5/12 | -4.8 [-7.9,-2.2] 1/12 | -6.8 [-13.9,-0.6] 8/12 |
Net level Be7f -> Et13e3: mover recall 63.6 -> 55.5 (0/12), stopped det 38.6 -> 30.8, false blobs/frame raw 1.27 -> 0.74, gate 0.47 -> 0.26,
strong 0.20 -> 0.12 (12/12). Recall by dist 0-1/1-2/2-4/>4 m: 80.8/71.3/32.1/13.7 -> 75.9/62.7/20.7/5.5. Strong false blobs grow 13x with turn rate;
80% at > 3 deg/frame. Matched-recall sweep (roc22): Et13e3 only 10-15% fewer false blobs -> its gain is mostly a more conservative operating point.
Errors (Be7f / Et13e3): wrong-lock frames: false-blob-born 68.1/62.7%, stopped hold 15.7/16.6%, slide 16.3/20.7%.
Lost-kept frames: stopped 51.7/49.8%, missed+sparse (recall) 30.7/35.5%, tracker (notlocked+slide) 15.8/13.5%, false-blob lock 1.8/1.2%.
## Recommendation (not trained): temporal persistence in the net = extra input channel with the previous net mask warped by the camera step,
fine-tuned from Et13e3 (keeps GEOX); sim labels keep 'seen moving, now stopped' objects as target. ~0 extra on-board cost. Not: re-bias Et13e3.
## Pending user: swap net (not recommended); train the persistence-channel net (local MPS, no paid GPU).
## Drawings: draw/classes_c3r/, draw/classes_e3/ (one per class, longest run), draw/wrong_types_off_c3r/, draw/wrong_types_off_e3/.
