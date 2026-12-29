# T28 handoff (design 055 §63) - wrong locks born from ACQ chain forces
Status: IN PROGRESS (started 2026-12-14). No sub-agents, no GPU, no paid jobs, no robot, no training. Twin only. Net Be7f, TRUTH=v19.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 heavy jobs; one twin at a time.
Baseline c3m3 = h2 c3 + MEARN=1 MFAIL=1 MUNK=1 (user adopted 2026-12-14). Offline reference rows = t27/out/*.trk_rp_m3.jsonl, scores t27/sc/*rp_m3*.
Facts (T27 §62): c3r chain-force births 355 locks, 210 wrong-born, 3526 W frames (biggest AW source). Online: t27/draw/m3_longest_wronglock_t27v_l_s163_f5738_n380.jpg
(table shadow, chain force, trusted at once, 380 fr); t27/draw/v3_longest_wronglock_t27v_l_s175_f5714_n915.jpg (plain floor beside a striped rug, 915 fr).

## Code (t28)
- trust28.py = trust27 + CHLOG=1 (read-only: per chain hit evidence kept in the chain dict, every chain force logged to out/TAG.ch_SUF.jsonl)
  + T28 variant switches (default off = c3m3).
- trk_r28.py = t27/trk_r27.py importing trust28, OUTD t28/out, scores to t28/sc.
- rp28.sh SUF "ENV": 12-rec replay + score (env = rp27 + MEARN=1 MFAIL=1 MUNK=1).

## Step 1 plan
Replay c3m3 + CHLOG=1 on the 12 tuning recs; prove 0 row diffs vs t27/out m3 rows (all 12, full length). Per chain force: chain length
(hits, span, gaps), per-hit epi mean / strong share / whole-block share / frame floor, strong frames, net light head mean, appearance vs memory
table (if any) and blob-vs-ring colour (shadow-likeness: darker than ring), size / shape stability (area CV, aspect), motion consistency
(straightness, speed CV, image travel), world foot-point travel (still-in-world evidence) and bearing change, camera turn, distance to target
(truth, diagnostic only), near target (shadow/reflection of target, truth), trusted at once (first net frame) and outcome (right/wrong-born, W, ON).
AUCs (count + frame-weighted). Drawings: 5 longest wrong + 3 typical right. Trap check: cues that point the wrong way (like T27 appearance).

## Phase log
- 07:03 step-1 code: trk_r28/trust28 (CHLOG read-only, pre28 = pre27 + hooks), smoke t9b_l_s37 1500 fr CHLOG vs t27 m3 rows 0 diffs. q28a.sh started (12-rec c3c = c3m3 + CHLOG, full 0-diff check). ch28.py / draw28.py analysis written.
- 07:04 online cases checked from t27/runs rows: s175 f5714 = chain force (tr [1,0,0,'chain'], trusted at 3rd net frame, not memory); s163 f5738 = chain force trusted at once, 4 frames after an 'untrusted' drop of a net lock on the table leg (45,283) beside it.
- 07:13 Q28A DONE: c3c (c3m3 + CHLOG) vs t27 m3 rows 0 diffs on all 12 recs, full length (res/chk_c3c.txt). Step 1 analysis: res/ch28_c3c.txt (ch28.py),
  ana28.py (noise unit, target continuity), ana28b.py (relative strong frames), loro28.py / fit28.py (combined cues, LORO), draw/step1/ (draw28.py).

## Step 1 results (c3m3, 12 tuning recs) - short
Chain-force births 357: right 146 (ON 3038), wrong 211 (W 3559). Target NOT visible at birth for 184 wrong (W 3302); 135/146 right have it visible.
Trusted at once: wrong 146/211 carrying 2912 W (82%); right 121/146. Wrong-born near the target (<40 px, part/edge) 18 (W 168); at its foot 2 (W 10).
AUC right>wrong (count / frame-weighted): camera turn mean 0.27/0.21 (= 0.73/0.79 inverted), camera travel 0.24/0.22, gaps 0.35/0.28, epi mean
0.70/0.72, epi - floor 0.69/0.73, epi relative to the frame noise unit (p99 scs outside raw net mask) 0.68/0.75, strong hits counted relative to it
0.66/0.75, still-scene strong share 0.38/0.30, texture 0.40/0.31, light head 0.46/0.40 (weak), size/shape stability 0.48-0.57 (none), straightness
0.59/0.55, world foot travel 0.58/0.52 (none), memory table LLR 0.80 (only 34 cases), target continuity (time / bearing since last trusted lock) 0.44-0.54 (none).
Traps (cues pointing the wrong way): blob darker than its ring (shadow-likeness) dL 0.41/0.37 -> right blobs are DARKER (coloured targets), a shadow
test by darkness would hit targets; texture higher on wrong (rug stripes); world foot travel does not show still-in-world for wrong chains.
Combined (LORO logistic): 11 cues AUC 0.79 / fw 0.85; 3 cues (epi/noise unit, turn, gaps) 0.77 / 0.83. At p<0.3 (3 cues, gap rate): 117 wrong (W 2229,
63%) vs 26 right (ON 324, 11%) would not be forced at that moment.
Main wrong classes (draw/step1): plain floor beside the striped rug in fast turns (large net blobs; = online s175), small still objects (cyan cube,
blue ball), slow-turn still-object chains with modest epi (W163 blue-ball shelf, rot 0.2 deg, e 5.5).

## Step 2 variants (trust28.py switches, default off = c3m3; designed from step 1)
- CSC=TH: a chain is forced only when its combined evidence p(real mover) >= TH; else no force now, the chain keeps running (and can be forced later
  when its evidence grows). p = logistic on 3 cues over the chain's hits (fit28.py): x1 = log1p(mean e/(q99+1)) - the blob's epi relative to the
  frame's still-scene noise unit (p99 of epi outside the raw net mask: how much the still scene itself "moves" from camera-step error); x2 = mean
  camera turn at the hits (sensor step); x3 = gap rate (missed net frames / (missed + hits): unknown frames are not evidence; a seen solid is seen
  continuously). Hits without an epi measure do not count; none measured -> no force. Weights: LORO (each recording uses the weights fitted on the
  other 11; res/w28.json) - offline honest; online would use 'all'. Scene reasoning: "does this blob move more than what the camera's own motion
  makes the still scene do, and was it seen as one continuous thing".
- CNT=1: a chain-born lock earns trust only from epi above the frame's noise unit (strong = e >= max(TE, q99)); the trusted-at-once wrong births
  carry 82% of chain W.
Arms: s3 = CSC=0.3; s4 = CSC=0.4; nt = CNT=1; s3t = CSC=0.3 CNT=1.
Cost: one 99th percentile of the 90x160 epi map per net frame + a few ops per steady chain (E-core proxy measured in the queue).

## Step 2 selection rule (written before any variant result)
vs c3m3 (= c3c rows) on the 12 tuning recs, recording-bootstrap 95% CI (fin28.py, 4000 resamples, seed 0). PASS if ALL: AW/trk mean < 0 and CI
upper < 0; kept3 CI lower > -2; vw CI upper < +2. BEST = passing arm with the lowest AW mean (another passing arm within 0.5 AW points with a
higher kept3 mean wins). Also reported: chain wrong-born W frames (seg28), kept. If BEST exists -> step 3 online (pre-authorised); else stop.
- 07:15 step-2 code (CSC/CNT in trust28, nraw_m/tag hooks in trk_r28; off = 0 diffs 3000 rows) + rule written; q28b.sh started (s3 s4 nt s3t, fin/pick/seg/timing), checked running after 50 s.
- 07:36 Q28B DONE. Rule: s3 PASS (BEST), s4 fail (kept3 CI low -2.80), nt fail, s3t fail. Step 3 online is pre-authorised for s3.

## Step 2 results (12 tuning recs vs c3m3 = c3c, rec-bootstrap 95% CI, n/12 better; res/fin28.txt, pick28.txt, seg28_arms.txt, time28.txt, n28.txt)
| arm | vw | kept | kept3 | AW/trk | dAW [CI] n | dkept3 [CI] n | dvw [CI] | chain wrong-born W (locks) | rule |
|---|---|---|---|---|---|---|---|---|---|
| c3m3 | 12.7 | 40.8 | 46.7 | 49.6 | | | | 3559 (211 of 357) | |
| **s3 CSC=0.3** | 11.4 | 40.0 | 45.9 | 43.6 | **-5.69 [-8.13,-3.61] 12/12** | -0.82 [-1.62,-0.17] 1/12 | -1.18 [-2.25,-0.33] | 1596 (100 of 224) | **PASS, BEST** |
| s4 CSC=0.4 | 11.1 | 39.1 | 45.0 | 42.5 | -6.79 [-8.80,-4.65] 12/12 | -1.72 [-2.80,-0.82] 0/12 | -1.49 [-2.93,-0.37] | 1033 (59 of 168) | fail (kept3) |
| nt CNT=1 | 12.5 | 38.5 | 44.3 | 44.3 | -4.87 [-6.68,-2.79] 11/12 | -2.47 [-4.07,-1.13] | -0.21 [-1.71,+1.56] | 1568 (233 of 397) | fail |
| s3t | 12.2 | 38.0 | 43.7 | 42.4 | -6.62 [-8.97,-4.11] 11/12 | -3.00 [-4.59,-1.66] 0/12 | -0.42 [-2.27,+1.54] | 791 (103 of 236) | fail |
AW frames 9241 -> 7132 (s3). Chain ON 3235 -> 3061 (s3). Vetoes total 776 (s3+s4+nt+s3t logs; per arm in res/n28.txt).
NOTE: kept3 drops slightly but consistently (1/12 better): s3 is a real trade, small enough to pass the rule (CI low -1.62 > -2).
E-core proxy (taskpolicy -b, t9b_l_s37 3000 fr, trust pre+post per frame): c3m3 1.29 / p95 7.42 ms; s3t 1.11 / p95 4.58 ms (fewer locks;
the added p99 per net frame is < 0.2 ms).

## NEXT STEPS (continuation agent, step 3 online, pre-authorised for s3)
1. trk_live28.py = t27/trk_live27.py importing trust28 (sys.path t27 + t28), plus 3 hooks:
   (a) before the epi_gate line (~l.332): `TR.nraw_m = no['mask']` (raw net mask -> frame noise unit q99);
   (b) **live passes fr=None to TR.pre/post -> trust28._frame_ctx gets no camera turn**. Set `TR.rel_now = rel` (this frame's camera step
       rotation) before TR.pre, and change trust28._frame_ctx to use fr['rel'] if fr else getattr(self,'rel_now',None) (gap -> None).
       Offline rows must stay unchanged (fr given offline). Without this, x2 = 0 online and the score is wrong.
   (c) online use CSCK=all (weights fitted on all 12 recs, res/w28.json 'all'); TR.tag not needed. Also mk_tr() re-creates TR on nav
       drops -> the hooks must be set on the new TR each frame (set them every frame, not once).
2. REPLAY 0-diff checks (full-length t9b_l_s37): CSC=0.3 CSCK=loro vs t28/out/t9b_l_s37.trk_rp_s3.jsonl (loro needs TR.tag = REPLAY tag);
   off vs t27/out m3 rows. Both must be 'diffs 0'.
3. 24 pairs on fresh seeds > 182 (mkmov, skip starts < 0.3 m from a no-go zone), arms t28b = c3m3, t28v = c3m3 + CSC=0.3 CSCK=all;
   toolchain = t27 q27f.sh / run_t27.sh copied with t27->t28 (shebang line 1, 600 s, MV=l, REC=1, TRUTH=v19, TRUST_IMPL=py, one twin at a time,
   MEARN=1 MFAIL=1 MUNK=1 in BOTH arms). mkdir truth/out before runs. Check the queue log within 1 minute. df -h ~ before, stop < 8 GB.
   Online rule (written before results): ADOPT if AW/trk (v19) mean < 0 and seed-bootstrap CI upper < 0; kept3 CI lower > -3; no extra falls /
   penalised collisions. Delete frames after scoring except falls and those drawn.
4. §63 in the design doc (Chinese, §62 style) with step 1 table (above), step 2 table, online result, keep/delete list; delete caches/npz made
   (t28/chk, sc/out of arms are small; no net caches were created in T28 - NETCACHE was t19/cache_real read-only).
Step-1 drawings: t28/draw/step1/wrong_W163_t9f1_l_s37_f2560_n163.jpg (still blue-ball shelf, slow turn), wrong_W138_t9f12_l_s39_f376_n185.jpg
(near board then plain floor by the rug), wrong_W82_t9f2_l_s39_f7076_n82.jpg (plain floor beside striped rug, fast turn), wrong_W69_t9b_l_s39_f7074_n84.jpg
(still cyan cube on the rug), wrong_W69_t9f12_l_s39_f1310_n69.jpg (big plain-floor blob by the rug); right_ON16_t9f1_l_s37_f4174_n16.jpg,
right_ON16_t9f2_l_s37_f4452_n16.jpg, right_ON16_t9f2_l_s37_f5532_n16.jpg.
- 07:40 handed back to coordinator (context limit). No waiters left running by me (Q28B waiters exited/killed).

## Step 3 online (continuation agent, 2026-12-14)
- trk_live28.py = t27/trk_live27.py importing trust28 (sys.path t27+t28) + hooks set EVERY frame on the current TR (re-created on nav drops):
  TR.nraw_m = raw net mask before the epi gate (net frames); TR.rel_now = this frame's sensors' camera step (None on gap), set before TR.pre;
  mk_tr sets TR.tag = REPLAY (CSCK=loro check). trust28._frame_ctx: fr given -> fr['rel'] (offline unchanged), fr=None -> self.rel_now.
- Smoke REPLAY 1500 fr CSC=0.3 loro vs rp_s3: 0 diffs (CSC acts first at i=1904, full length needed -> queue gates).
- Seeds (mkmov 183-213, start >= 0.3 m from zones): 183 185 186 187 188 189 191 193 194 195 196 197 198 199 202 203 204 205 206 208 209 211 212 213
  (skipped 184 190 192 200 201 207 210). Arms t28b = h2 c3 + m3, t28v = + CSC=0.3 CSCK=all. run_t28.sh (shebang line 1), 600 s, MV=l, REC=1, TRUTH=v19, TRUST_IMPL=py.
- q28c.sh: gates (full-length REPLAY t9b_l_s37: s3 loro vs rp_s3, off vs t27 m3; offline trk_r28 s3 re-run vs rp_s3; all 3 must be 0 diffs,
  res/chk28.txt) -> 24 pairs -> finl28 (res/finl28.txt), drawl28 (res/drawl28.txt, draw/s3_*), tml28 (res/tml28.txt) -> frames deleted (unless fell).
  Marker logs/Q28C.DONE|FAIL.
**ONLINE RULE (written before any online result; = finl28 RULE line):** s3 (t28v) vs c3m3 (t28b), seed-bootstrap 95% CI over the 24 pairs:
ADOPT only if ALL: AW/trk (v19) mean < 0 and CI upper < 0; kept3 CI lower > -3; no extra falls / penalised collisions (sums over 24 runs).
Else NOT ADOPT (describe the trade). Rule not loosened afterwards. Also reported: vw, in-view, tracking %, coverage, pooled vis-wrong, timing, chain births.
- 07:45 GATES OK (res/chk28.txt: s3 loro replay vs rp_s3 0 diffs; off vs t27 m3 0 diffs; offline re-run vs rp_s3 0 diffs, all 10597 rows).
- 07:57 first run t28b_l_s183 done + scored (truth/out json ok, base frames deleted). Queue q28c (pid 98380) running ~10 h; waiter b37ncm33r (until DONE/FAIL, sleep 900).
- 17:47 Q28C DONE (24 pairs, 0 falls). RULE: AW/trk -1.6 [-8.6,+6.3]; kept3 -1.4 [-6.6,+3.9]; pen 1->2 -> NOT ADOPT (all three fail). Pooled vis-wrong v19 19.8 -> 20.6%.
  segl28 (res/segl28.txt): chain births -28% (952->689), chain wrong frames only -13% while net/memory-born wrong frames rose (+1790/+695): substitution in closed loop.
  Draw: draw/s3_longest_wronglock_t28v_l_s206_f4739_n1171.jpg (plain floor chain, passed CSC), draw/s3_longest_lostkept_t28v_l_s209_f3481_n97.jpg, draw/s3_worse_kept3_by24.0_t28v_l_s211_f6240_n53.jpg.
  Timing tr_ms 0.45/2.03 -> 0.55/2.21. Design doc §63 written. Deleted frames, chk/, rk_s3 rows. No waiters left.
## T28 RESULT (done): s3 NOT ADOPT; h2 stays c3m3. Next AW target: epi strong frames on still floor/objects (common root of chain/net/memory wrong births).
