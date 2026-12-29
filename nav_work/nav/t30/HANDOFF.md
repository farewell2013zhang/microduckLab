# T30 handoff (design 055 §65) - offline sweep of milder noise-unit rules (keep kept3 at baseline, still cut wrong locks)
Status: IN PROGRESS (started 2026-12-15). OFFLINE only: no GPU, no robot, no training, no sub-agents, no online runs.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 replays in parallel.
Baseline c3m3 = h2 c3 + MEARN=1 MFAIL=1 MUNK=1; reference rows t29/out/*.trk_rp_c3c.jsonl (scores t29/sc). T29 arms tof / nt4 reused as references.

## Code (all new switches default off; off = trust29 = c3m3)
- trust30.py = trust29 + NUD (delay trust) + NUQT (noise rule only on ToF flat/still blobs). trk_r30.py = trk_r29 importing trust30, OUTD t30/out, prints N30.
- NUD=1|2 (with NUQ, NUQR): on a tracker net frame of the current lock during a fast turn (rot > NUQR or unknown) where the noise rule is active
  (NUQ*q99 > TE) and the lock blob's calibrated epi < TE (raw epi < NUQ*q99), the frame is UNKNOWN: no trust earned, not counted toward the
  kmax=3 rejection window (no 'untrusted' drop / 30-frame ban from it); trust can come later from a strong frame at a slower turn.
  NUD=1: every such frame (literal rule); NUD=2: only frames that would have been strong without the noise rule (raw epi < TE stays an ordinary weak frame).
  Chain strong hits / memory MUNK / ban override see the same calibrated map as NUQ (below threshold = simply not strong now; nothing rejected by it).
- NUQT=1 (with NUQ): the noise threshold only on net blobs that the newest ToF row covers and labels flat (>= 3 floor cells, no hit) or still; others keep TE.
- Smoke (t9b_l_s37 1500 rows): all off vs c3c 0 diffs; d4 and tq4 run and act (826 diffs vs nt4 each).
- Scripts: rp30.sh, fin30.py (+ KST stopped-target kept = kept on visible frames with target still >= 3 s), pick30.py (rule below), seg30.py, q30.sh.

## Arms (written before any result; arms.txt)
Stage 1 (14): mild grid on c3m3: m5a3 NUQ=0.3 NUQR=5 | m5a4 0.4/5 | m6a3 0.3/6 | m6a4 0.4/6 | m8a3 0.3/8 | m8a4 0.4/8 | m5a5 0.5/5 | m6a5 0.5/6;
delay: d4 NUQ=0.5 NUQR=4 NUD=1 | d5 NUQR=5 NUD=1 | ds4 NUQR=4 NUD=2 | ds5 NUQR=5 NUD=2; ToF-gated noise: tq4 NUQ=0.5 NUQR=4 NUQT=1 | tq3 NUQR=3 NUQT=1.
(No pruning: each arm ~10 min, the grid is cheap.)
Stage 2 (auto in the queue): t<arm> = <arm> + TOFV=0.6931:0.6931:0:3 for the up-to-2 COMB arms of stage 1:
passing arms by lowest AW; then arms with kept3 mean >= -0.3 and AW CI upper < 0 by lowest AW; then kept3 CI lower > -1 and AW CI upper < 0 by lowest AW;
if none at all, the MILD arm (highest kept3 mean among arms with AW CI upper < 0).
References (not eligible for BEST): tof (T29, TOFV only), nt4 (T29, NUQ=0.5 NUQR=4).

## Selection rule (user, stricter; written before any result)
vs c3m3 on the 12 tuning recs, recording-bootstrap 95% CI (4000 resamples, seed 0): PASS if ALL: kept3 mean >= -0.3 AND kept3 CI lower > -1;
AW/trk mean < 0 and CI upper < 0; vw CI upper < +2. BEST = passing arm with the lowest AW mean. If none passes, the MILD arm is drawn.
Also reported: wrong-born W per route (seg30), stopped-target kept (KST), E-core proxy ms (taskpolicy -b, t9b_l_s37 3000 fr) of BEST (or MILD) vs c3m3.
Output: §65 in the design doc (Chinese, §64 style); draw 3 biggest kept3 losses of BEST (or MILD), original | result; delete caches made (t29/cache tof npz, t30/chk).

## Phase log
- start: read t29 HANDOFF, §64, trust13d/14/16/17/18/27/28/29 post paths (TRUST=ev:4:1:3:30: TE 4, 1 strong of first kmax=3 known frames, else drop + ban 30).
- q30.sh queue (ToF caches -> gates full-length 0-diff off vs c3c and NUQ=0.5 NUQR=4 vs t29 nt4 -> stage 1 -> stage 2 -> fin/pick/seg/n30/timing). Marker logs/Q30.DONE|FAIL.
- 06:29 q30.sh started; 06:31 gates OK (off vs c3c 0 diffs, NUQ=0.5 NUQR=4 vs t29 nt4 0 diffs, 10597 rows each, res/gates30.txt).
- 08:01 Q30 DONE. PASS: m5a3 (BEST), m6a3, m8a3, m8a4. COMB = m5a3, m6a3 -> tm5a3 / tm6a3 both fail kept3 (-0.63 / -0.46).
  m5a3: AW -1.97 [-3.37,-0.81] 11/12, kept3 -0.28 [-0.45,-0.13], vw -0.86 [-1.80,-0.15]; wrong-born W chain/net/mem 3197/2695/459 (c3m3 3559/2762/667).
  Delay arms: few delay events (d4 ~50/rec), kept3 -1.10 (vs nt4 -1.40) -> nt4's kept3 loss is mostly chain/mem not earning, not net-lock rejection.
  Timing E-core proxy: c3m3 1.39 ms; m5a3 4.26 (with unused ToF projection) / 1.90 without ToF (T30NOTOF=1, 0 diffs vs m5a3 rows 3000).
  Draw: draw/m5a3_kept3loss_6fr_t9b_l_s42_f7030.jpg, m5a3_kept3loss_6fr_t9b_l_s37_f674.jpg, m5a3_kept3loss_5fr_t9b_l_s39_f7282.jpg (63 loss frames total).
- §65 written in the design doc. Deleted t29/cache (ToF npz), t30/chk, t30/out rows except m5a3 / tm5a3. No waiters left.
## T30 RESULT (done): BEST m5a3 = NUQ=0.3 NUQR=5 passes the stricter rule but its AW gain (-2.0) is smaller than tof alone (-2.4, kept3 -0.08);
noise-unit arms all lie on one trade line (4-7 AW points per kept3 point). Recommendation: no online run for m5a3 alone (needs ~120-480 pairs).
## NEXT STEPS (if the user wants): (a) extend delay (not-earn-now, no-reject) to chain/memory routes; (b) near-large-target trust during fast turns.
