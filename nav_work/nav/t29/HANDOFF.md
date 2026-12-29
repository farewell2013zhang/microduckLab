# T29 handoff (design 055 §64) - shared root of wrong locks in all three birth routes: epi "strong" frames on still floor/walls/objects
Status: IN PROGRESS (started 2026-12-14). No sub-agents, no GPU, no paid jobs, no robot, no training. Twin only. Net Be7f, TRUTH=v19.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 heavy jobs; one twin at a time.
Baseline c3m3 = h2 c3 + MEARN=1 MFAIL=1 MUNK=1. Offline reference rows = t28/out/*.trk_rp_c3c.jsonl (c3m3 + CHLOG, 0 diffs vs t27 m3), scores t28/sc/*rp_c3c*.

## Goal (user approved 2026-12-14)
One change for all three birth routes (tracker's own net lock trust, ACQ chain strong hits, SHOLD memory relock MUNK/trust):
"strong" judged (1) against the frame's noise level (turn, epi p99 outside raw net masks) and (2) with ToF stillness evidence
for near blobs inside the ToF footprint (outside = unknown, not evidence).

## ToF data in the tuning recordings (checked 2026-12-14)
All 12 t9/runs recordings have `tofz` in every nav row (LOG_TOF=1, ~16.7 rows/s, one per ToF frame): ToF zones in the
gravity-levelled trunk frame (x fwd, y left, origin under the trunk on the floor), robot frame, mm rounding, split by class:
zf = Floor (return at floor depth: r*down >= 0.85*above), zh = Hit h>0.02 m or TooClose, zd = NoFloor (expected floor <= 1 m, no/far return,
point = where the floor should be). Cell index and raw distance are NOT logged, but each list is in cell order and the row's `head`
(tof_pos, tof_quat, gravity, trunk_h) + `odom` give every beam (vnav tof.rs beams(): 8x8, 45 deg, row 0 top, col 0 sensor-left), so the
cell of each point is recovered by matching (t29/tof29.py, check of the recovery in res/). Camera = ToF frame (same axes, g7/cam.py) +
2.2 cm side / 1.8 cm down offset -> a cell projects to a fixed ~45 px square of the 360-wide image (rows ~140-500).
Online: the same tofz is in the live nav rows; the sidecar can read the twin tof stream or the nav log rows (decide in step 3).

## Plan
Step 1 (logging only, c3m3 rows must stay 0-diff): per lock (birth route net/chain/mem) the trust window frames: blob epi e, frame
noise unit q99 (p99 epi outside raw net mask), camera turn, strong flag; ToF on the blob: cells inside, Floor / Hit / NoFloor counts,
hit distance, free-space consistency vs earlier ToF frames (still / changed / unknown). Join with outcome (right / wrong-born, W, ON).
Step 2: variants (default off = c3m3), selection rule below. Step 3 online only if a variant passes.

## Step 2 selection rule (written before any variant result)
vs c3m3 (= t28 c3c rows) on the 12 tuning recs, recording-bootstrap 95% CI (4000 resamples, seed 0):
PASS if ALL: AW/trk mean < 0 and CI upper < 0; kept3 CI lower > -2; vw CI upper < +2.
BEST = passing arm with the lowest AW mean (another passing arm within 0.5 AW points with a higher kept3 mean wins).
Also reported: wrong-born frames per route (net / chain / mem) to see whether one route just replaces another.
## Online rule (step 3, written before any result)
24 pairs fresh seeds > 213; ADOPT only if ALL: AW/trk (v19) mean < 0 and seed-bootstrap CI upper < 0; kept3 CI lower > -3;
no extra falls / penalised collisions (sums). Also per-route wrong frames online (segl28 style). Not loosened afterwards.

## Phase log
- start: read design §46a, §51-52, §59-63, t28 HANDOFF; t29 dirs made; ToF availability checked (above).
- code: tof29.py (cell recovery by monotonic DP per class: 12 recs all points matched, res/tof_recover.txt; check drawing draw/check/tof_t9b_s37_f2560.jpg);
  still_score = free-space consistency vs ToF rows 3..10 back (beam within 1/2 spacing; 'free before' = earlier range > d + 0.15 + 0.1 d).
  evtof29.py (truth check, t9b s37): hit cells far from mover: changed 8.8% / still 56.7%; on moving mover: changed 25.8% / still 23.2% (weak per cell).
  trust29.py (NUQ / TOFV variants by calibrated epi map for all routes; T29LOG read-only), trk_r29.py, rp29.sh, score_h29 (-> t29/sc), ana29.py, cmeas29.py.
  Smoke T29LOG t9b_l_s37 1500 rows vs c3c: 0 diffs. q29a.sh started (12-rec T29LOG replay lg + full 0-diff check).
- 19:22 Q29A DONE: T29LOG replay (suffix lg) vs t28 c3c rows: 0 diffs on all 12 recs, full length (res/chk_lg.txt).

## Step 1 results (c3m3, 12 tuning recs; res/ana29_lg.txt, res/ana29b_lg.txt, res/ana29_lg.json)
Locks 1034: net 341 wrong / 181 right, chain 211 / 146, mem 38 / 35, coast/switch 11 / 71.
At the trust-earning frame (frame-weighted by W for wrong, ON for right):
| route | camera turn med (share > 3 deg/fr) | e/q99 med (share < 1) | ToF covers blob | flat | still | moved | hit dist med |
| net wrong | 4.75 (72%) | 0.54 (64%) | 54% | 28% | 3% | 15% | 0.78 m |
| net right | 0.51 (17%) | 1.18 (34%) | 67% | 46% | 9% | 11% | 1.43 |
| chain wrong | 4.58 (70%) | 0.53 (83%) | 59% | 36% | 16% | 5% | 1.33 |
| chain right | 1.98 (28%) | 0.87 (50%) | 73% | 38% | 8% | 10% | 1.60 |
| mem wrong | 3.91 (80%) | 0.62 (65%) | 41% | 9% | 3% | 6% | 0.89 |
| mem right | 2.99 (36%) | 1.02 (40%) | 29% | 23% | 2% | 2% | 1.79 |
Open-loop "not born / not trusted" increments over c3m3 (wrong-born W of 7118 / right ON of 8919; ana29b):
- noise rule alone (thr = max(4, a q99)) all frames: a=0.5 3435 / 1942 (ratio 1.8: costs targets); only when turning > 3 deg/frame: 2821 / 517 (5.5); > 4: ~2500 / ~400.
- ToF alone: still (hits consistent with earlier ToF frames) x2: 308 / 4 (clean, small; chain 300); flat (>= 3 floor cells, no hit) x2: 501 / 21;
  flat with >= 1 floor cell: 838 / 234 (small targets sit between cell centres -> floor cells around targets: needs >= 3); both ToF: 809 / 25.
  'moved' (free space before) is NOT usable: false 'moved' on still surfaces during fast turns (draw/step1/wrong_net_W230...: yellow rings on a still pillar).
- both (noise a=0.5 turn > 3 + ToF still/flat): 3066 / 529 (5.8); turn > 4: 2613 / 435 (6.0).
Drawings (original | result; green truth, magenta raw net mask, red lock, ToF dots: green floor / red hit / blue no-floor, white ring still,
yellow ring 'moved'; cyan = ToF footprint): draw/step1/wrong_net_W230_t9f1_l_s39_f6248.jpg, wrong_chain_W163_t9f1_l_s37_f2560.jpg,
wrong_mem_W151_t9b_l_s39_f1134.jpg, wrong_chain_W138_t9f12_l_s39_f378.jpg, wrong_mem_W126_t9f2_l_s42_f912.jpg; right_net_ON17_t9b_l_s39_f922.jpg,
right_net_ON18_t9b_l_s39_f7180.jpg, right_chain_ON17_t9f1_l_s37_f7896.jpg (res/draw29.txt has e/q99/turn/ToF per image).

## Step 2 arms (trust29 switches, all routes at once; default off = c3m3) - q29b.sh started 19:40
tof = TOFV=0.6931:0.6931:0:3 (flat >=3 floor cells no hit x2, still x2, moved unused); nt4 = NUQ=0.5 NUQR=4; b4 = nt4 + tof; b3 = NUQ=0.5 NUQR=3 + tof.
Queue: 4 arms (2 parallel) -> res/fin29.txt, pick29.txt (rule above), seg29_arms.txt (wrong-born W per route), n29.txt, time29.txt (E-core proxy, c3t vs b3t,
+ 0-diff check of the off path 3000 rows), cmeas29.txt (direction C measurement). Marker logs/Q29B.DONE|FAIL.
- Q29B FAIL at fin only (baseline score jsons not linked into t29/sc/out); linked, tail rerun as q29c.sh -> 19:48 Q29C DONE. All 4 arm replays complete.

## Step 2 results (12 tuning recs vs c3m3 = c3c, rec-bootstrap 95% CI, n/12 better; res/fin29.txt, pick29.txt, seg29_arms.txt, time29.txt, cmeas29.txt)
| arm | dAW/trk [CI] n | dkept3 [CI] n | dvw [CI] | wrong-born W chain / net / mem | rule |
|---|---|---|---|---|---|
| c3m3 | (AW 49.6, kept3 46.7, vw 12.7) | | | 3559 / 2762 / 667 | |
| **tof** TOFV=0.6931:0.6931:0:3 | **-2.36 [-3.70,-1.23] 11/12** | -0.08 [-0.17,-0.01] 0/12 | -0.21 [-0.44,-0.02] | 2885 / 2639 / 659 | **PASS, BEST** |
| nt4 NUQ=0.5 NUQR=4 | -6.10 [-8.18,-4.05] 12/12 | -1.40 [-2.45,-0.54] 1/12 | -1.32 [-2.52,-0.12] | 2203 / 2357 / 352 | fail (kept3 low) |
| b4 nt4 + tof | -7.15 [-9.93,-4.51] 12/12 | -1.96 [-2.90,-1.10] 0/12 | -1.26 [-2.60,+0.10] | 1935 / 2323 / 314 | fail |
| b3 NUQ=0.5 NUQR=3 + tof | -8.35 [-11.45,-5.42] 12/12 | -2.20 [-3.11,-1.35] 0/12 | -1.61 [-3.10,-0.19] | 1674 / 2324 / 295 | fail |
tof: AW frames 9241 -> 8441, kept 40.8 -> 40.7, kept3 46.7 -> 46.7 (tiny but consistent drop: 0/12 better, CI low -0.17). Gains mainly chain (-674 W), net -123;
no route substitution offline (net/mem wrong-born did not rise). The noise-unit rule (nt4/b*) is the bigger AW lever but costs kept3 (same trade as T28 nt / T19 TRG).
Cost (E-core proxy taskpolicy -b, t9b_l_s37 3000 fr, trust pre+post/frame, PYTHON reference): c3m3 1.38 / p95 7.73 ms; b3 (noise + ToF) 4.39 / p95 13.35 ms
(the ToF part = 64-cell projection + still_score loops in Python; a Rust/vectorised version should be < 0.5 ms; tof alone not timed separately).
Off path check: c3t (no flags) vs c3c 3000 rows 0 diffs.
**Direction C measurement (not built; res/cmeas29.txt)**: near (< 0.8 m) large (box >= 15% of image) target frames visible but not kept: 5065 frames;
ToF covers the target box in 95.6%, hit cells on it 51.1%, 'moving surface' (free before) only 14.5% (kept near-large frames: 9.9% - so 'moved' barely
separates and is unreliable in turns), still-only 22.1%, floor-only 44.5% (cell centres miss the target's body / its lower part). (< 1.2 m, >= 8%: 6401, 93.6% / 50.3% / 14.3%.)
=> for C, ToF presence of a near hit surface is available (~50%), but ToF motion evidence is weak; C needs another cue (e.g. "large near solid newly in front", depth vs map).

## NEXT STEPS (continuation agent; step 3 online is PRE-AUTHORISED for arm tof = TOFV=0.6931:0.6931:0:3, NUQ off)
1. trk_live29.py = t28/trk_live28.py importing trust29 (sys.path t27+t28+t29), keep T28 hooks (nraw_m, rel_now every frame on the current TR).
   ToF online: trust29._tof_cells needs (a) Tf arrays (t, cls, rng, P, O, D) built from live ToF rows and (b) fr-like pose dict.
   Live passes fr=None -> add per-frame hook `TR.fr29 = dict(i=..., sim_t=<frame sim_t>, Rc=<cam Rc cv2 axes>, C=<cam pos>)` (same pose as the
   sidecar uses for Hm) and in trust29 use `fr if fr is not None else getattr(self,'fr29',None)` in _frame29/_tof_cells (offline unchanged).
   Tf live: the nav writes tofz + head + odom per row to runs/TAG.jsonl when LOG_TOF=1 (check run_t28.sh env has LOG_TOF=1; add it to BOTH arms if not);
   simplest = sidecar tails that file each frame and appends rows via the same per-row code as tof29.rec (factor rec() row loop into rec_row(r) and keep
   a rolling window of the last ~20 rows as arrays). Only rows with t <= frame sim_t + 0.02 may be used (no future). REPLAY mode: Tf = tof29.rec(tag).
2. REPLAY 0-diff checks (full-length t9b_l_s37): tof REPLAY vs t29/out/t9b_l_s37.trk_rp_tof.jsonl; off vs t28 c3c rows. Both 'diffs 0'.
3. 24 pairs fresh seeds > 213 (mkmov from t28, skip starts < 0.3 m from no-go zones), arms t29b = c3m3, t29v = c3m3 + TOFV=0.6931:0.6931:0:3;
   run_t29.sh = t28 run_t28.sh with t28->t29 (shebang line 1, 600 s, MV=l, REC=1, TRUTH=v19, TRUST_IMPL=py, MEARN/MFAIL/MUNK=1 both arms), one twin at a time;
   mkdir truth/out first; check the queue log within 1 minute; df -h ~ before (stop < 8 GB). Online rule (above, written before results). finl/segl/drawl/tml from t28 renamed.
   Delete frames after scoring except falls / drawn ones.
4. §64 in the design doc (Chinese, §63 style): step 1 table, step 2 table, C measurement, online result, keep/delete. Delete t29/cache (ToF npz, ~small) and chk/ at the end.
Waiters: none left running by me after handback (checked).

## Step 3 online (continuation agent, 2026-12-14)
- code: tof29.rec_row (= rec loop body) + tof29.TofLive (incremental nav-log reader, complete lines only, growing arrays; update(limit_t) holds back
  rows with sim_t > limit). Check: TofLive over the whole t9b_l_s37 nav log == cached rec() arrays exactly (all 8 arrays, 8390 rows); 1.16 ms/row.
  trust29._frame29: cells from fr if given (offline unchanged) else self.fr29. trk_live29.py = trk_live28 + trust29 + per frame on the current TR:
  TR.Tf = TofLive.Tf (live: nav log OUT '.live.jsonl' -> '.jsonl'; REPLAY: t9/runs nav log released up to frame sim_t + 0.02 = offline row_at window),
  TR.K29 = K, TR.fr29 = dict(i, sim_t, Rc, C) (None without sim_t). Row field tof_ms (row reading, not in tr_ms). Only when TOFV/NUQ set.
  Smoke REPLAY 1500 fr tof vs rp_tof: 0 diffs (vs c3c 170 diffs: the arm acts). Toolchain copied t28->t29 (run_t29.sh shebang line 1, post21, finl29,
  segl29, drawl29 (tof_* names), tml29 (+tof_ms), prune29.py (keeps t29v frames only of drawl candidates / falls: disk)). Seeds (mkmov 214-248, zone >= 0.3 m):
  214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246.
- 19:54 q29d.sh started (gates -> timing tm_c3/tm_tof taskpolicy -b 3000 fr -> 24 pairs -> finl29/segl29/drawl29/tml29 -> frames deleted). Marker logs/Q29D.DONE|FAIL.
- 19:59 GATES OK (res/chk29.txt: tof live REPLAY vs rp_tof 0 diffs; off vs t28 c3c 0 diffs; offline tof re-run 0 diffs; 10597 rows each).
  E-core proxy REPLAY 3000 fr (res/time29d.txt): c3m3 tr 1.46 / p95 9.08 ms; tof tr 4.53 / p95 14.24 + ToF row reading 8.40 / p95 9.33 (Python
  monotonic DP cell recovery per nav row = log artefact; on the robot the driver gives the cell index) -> sum 12.92 / p95 22.70.
  Live first pair s214 (P-cores): tof_ms 1.14 / p95 2.72, tr 0.42 -> 0.89, out_ms median 68.4 -> 70.4, skipped 1 -> 0; ToF row available 99% of frames.
- waiter bam32booo (until Q29D.DONE|FAIL, sleep 900). After DONE: read res/finl29.txt, segl29.txt, drawl29.txt, tml29.txt; write §64; cleanup.
- 06:11 (12-15) Q29D DONE (24 pairs, 0 falls). RULE: AW/trk -4.6 [-13.5,+4.6]; kept3 +0.7 [-5.1,+6.4]; pen 0->1 (s229, home-return wall touch, not tracking) -> NOT ADOPT.
  vw19 -4.7 [-10.3,+0.5]; pooled vis-wrong v19 24.2 -> 18.0%; segl29: wrong frames chain -21%, mem -57%, net +5% (no substitution), total -19%, on +10%.
  Draw: draw/tof_longest_wronglock_t29v_l_s237_f4263_n1006.jpg, tof_longest_lostkept_t29v_l_s246_f3206_n97.jpg, tof_worse_kept3_by24.6_t29v_l_s228_f5287_n48.jpg.
  Timing tr_ms 0.41/1.89 -> 0.89/2.84 (+ToF read 2.02/4.83). Design doc §64 written. Deleted frames, chk/, cache/, rk_tof rows. No waiters left.
## T29 RESULT (done): tof NOT ADOPT by rule (right direction, CI crosses 0); h2 stays c3m3.
