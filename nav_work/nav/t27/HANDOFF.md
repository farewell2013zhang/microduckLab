# T27 handoff (design 055 §62) - SHOLD memory relocks (mem@) onto non-target blobs
Status: IN PROGRESS (started 2026-12-13). No sub-agents, no GPU, no paid jobs, no robot, no training. Twin only. h2 c3, net Be7f, TRUTH=v19.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 heavy jobs; one twin at a time.
User-approved direction A (2026-12-13): fix SHOLD mem@ relocks onto non-target blobs without losing SHOLD's kept gain (+5.2 kept3, §57.8).
Facts: c3r false-blob wrong-lock frames 7269, of which mem@-born 4839 frames / 244 locks (§58.5). T26c online longest wrong lock
(584 fr, t26c/draw/v3_longest_wronglock_t26cv_l_s142_f5908_n584.jpg) = mem@ relock on a near still grey wall.
Prior attempts on the same relock (do not repeat): T17 MPC (position/velocity consistency; wrong relocks sit exactly at the memory
place -> AUC 0.48), T17 HSE (hold support), T18 DEC/MS (memory only from earned locks, decay; kept trade), T13d TRX NM/AI.

## Code
- trk_r27.py = t26b/trk_r26b.py, imports trust27 instead of trust18, OUTD default t27/out. NETCACHE = t19/cache_real (read-only, c3r's).
- trust27.py = trust18.Trust + (a) MEMLOG=1: read-only per-offer log of every SHOLD memory offer (out/TAG.mem_SUF.jsonl + blob masks
  out/TAG.memb_SUF.npz), (b) T27 variant switches (default off = c3r). The trust13d memory pick is factored into mem_pick(); off = same code.
- rp27.sh SUF "ENV": 12-recording replay + score (same env as t26b/rp26b.sh / c3r).

## Step 1 plan (diagnosis, before any variant)
Replay c3r with MEMLOG=1 on the 12 tuning recordings; prove 0 row diffs vs t19/out c3r rows (all 12, full length). Per mem@ offer/relock:
overlap with memory, LLR + table existed, blob area vs memory area, memory age, blob image share / floor distance / border, blob epi
mean + strong share + frame floor (p75), appearance of the memory place now, blob-vs-ring appearance, target visible + distance to blob,
memory source lock right/wrong, outcome (right = born on target; wrong-lock frames; length). Tables + AUCs (mem27.py), drawings of the 5
longest wrong and 3 typical right (draw27.py; original | result, green truth, magenta net mask, red lock).

## Phase log
- 11:19 step-1 code: trk_r27.py/trust27.py (MEMLOG read-only, mem_pick factored); smoke t9b_l_s37 1500 fr MEMLOG on vs t19 c3r 0 diffs. q27a.sh started (12-rec c3m = c3r+MEMLOG, then full 0-diff check).
- 11:25 Q27A DONE: c3m (c3r + MEMLOG) vs t19 c3r rows 0 diffs on all 12 recordings, full length (res/chk_c3m.txt).
- 11:40 step 1 analysis done (mem27.py / seg27.py / src27.py; res/mem27_c3m.txt, seg27_c3m.txt, src27_c3m.txt; draw/step1/).

## Step 1 results (c3r, 12 tuning recs)
**Correction of the T25 number:** the tracker path 'mem@' is used for EVERY forced lock (trk.set_force): ACQ chain forces AND SHOLD memory
forces. Split by the trust row tag (res/seg27_c3m.txt), wrong-born lock frames (W) by birth kind:
| birth | locks | wrong-born | W (wrong-born) | ON |
|---|---|---|---|---|
| ACQ chain force | 355 | 210 | 3526 | 3184 |
| tracker's own (net) | 516 | 337 | 2736 | 3809 |
| SHOLD memory relock | 114 | 69 | 2145 | 753 |
| coast / switch | 49 / 33 | 8 / 4 | 136 / 22 | 877 / 811 |
So T25's "mem@ 244 locks / 4839 frames" = chain + memory; true SHOLD memory relocks = 69 wrong / 2145 W (~30% of false-blob frames).
Memory relocks (114: 45 right, 69 wrong), what separates them (AUC right>wrong; frame-weighted AUC):
- memory source lock was itself wrong: 66/69 wrong relocks (99.5% of their W) come from a memory made by a WRONG trusted lock; 40/45 right
  ones from a right lock. The memory copies a wrong lock forward (source kind 'mem' = memory of a memory relock: 22 wrong / 792 W vs 6 right).
- appearance does NOT separate (inverse): LLR s AUC 0.35, s - ring 0.31, memory place now 0.35 -- the table was learned on the wrong thing
  itself, so the still thing matches it. No table: 17 right / 24 wrong (531 W). => "require positive appearance agreement" would not help.
- motion on the relocked blob separates: epi mean now AUC 0.77 (fw 0.91), e - floor 0.80 (0.92), strong share w 0.68 (0.86);
  strong frames in the first 3 net frames 0.81: ns3 = 0 -> 28 wrong (1425 W) vs 2 right (52 ON).
- trusted at once by appearance (LLR >= TAU): 77 relocks, 48 wrong carrying 1885 of 2145 W (88%).
- weak / none: overlap (inverse 0.33), size ratio 0.59, image share 0.41, age 0.55, centroid shift 0.64, floor distance 0.61 (near < 1 m:
  25 wrong / 838 W vs 4 right / 26 ON), border 1 case. Source lock strong frames 0.66, its median epi 0.75.
- Drawings (original | result at relock | result mid-segment; green truth, magenta net, red lock, cyan memory outline): draw/step1/
  wrong_W294_t9f12_l_s39_f656_n294.jpg (far floor stripe, memory of a wrong lock, trusted by appearance, 0 strong), wrong_W155_t9b_l_s39_f1130
  (memory of a near blue board, blob at the foot of a still pink ellipsoid, no table), wrong_W126_t9f2_l_s42_f912 (still orange pillar: epi
  gives strong frames, would survive any motion test), wrong_W61_t9b_l_s37_f9524, wrong_W59_t9b_l_s39_f1286; right: right_ON10_t9f2_l_s37_f3040,
  right_ON13_t9f12_l_s39_f1614, right_ON38_t9f12_l_s39_f3686.

## Step 2 variants (switches in trust27.py, default off = c3r; designed from step 1)
- m1 MEARN=1: a memory relock is never trusted at once by appearance (appearance cannot tell a copied wrong memory); it earns trust from
  motion like every other new lock (c3 TRUST: 1 strong frame in 3 net frames, else dropped 'untrusted' + 30-frame ban). Motion now on its
  blob counts at once (its first net frame), so a target that starts moving again is trusted immediately.
- m2 MEARN=1 MFAIL=1: + a memory relock that fails to earn trust ends the memory (scene reasoning: the remembered place holds a thing that
  stays still while the camera moves; a target that really stopped is the hold's job). Stops the relock/ban/relock loop on the same still thing.
- m3 MEARN=1 MFAIL=1 MUNK=1: + unknown is not evidence: a memory blob without an appearance score (no table / too small) is only offered if it
  shows motion now (blob epi mean >= TE; no epi = not offered).
Not built (step 1 says they cannot work): positive-appearance requirement, size-vs-memory gate, age decay, position consistency (T17 MPC).
On-robot cost: m1/m2 0 ms (flags only); m3 one epi mean over the candidate blob (< 0.05 ms). E-core proxy measured in the queue.

## Step 2 selection rule (written before any variant result)
vs c3r on the 12 tuning recordings, recording-bootstrap 95% CI (fin27.py, 4000 resamples, seed 0). PASS if ALL: AW/trk mean < 0 and CI upper
< 0; kept3 CI lower > -2; vw CI upper < +2. BEST = passing arm with the lowest AW mean (another passing arm within 0.5 AW points with a
higher kept3 mean wins). Also reported (not in the rule): memory-relock wrong-born W frames (seg27), stopped-target kept (stop27: target
visible, speed <= 0.1, still < 3 s). If BEST exists -> step 3 online (pre-authorised); else stop after step 2 and hand back.
- 11:28 variant code + rule written (above); smoke m3 1500 fr ran. q27b.sh started (m1|m2 -> m3, fin/pick/stop/seg/timing).
- 11:49 Q27B DONE. Rule: m1 PASS, m2 PASS, m3 PASS -> BEST m3 (MEARN+MFAIL+MUNK). Step 3 online is pre-authorised.

## Step 2 results (12 tuning recs vs c3r, rec-bootstrap 95% CI, n/12 better; res/fin27.txt, pick27.txt, stop27.txt, seg27_arms.txt, time27.txt)
| arm | vw | kept | kept3 | AW/trk | dAW [CI] n | dkept3 [CI] n | dvw [CI] | stop-kept d [CI] | memory W wrong-born | rule |
|---|---|---|---|---|---|---|---|---|---|---|
| c3r | 13.1 | 40.8 | 46.7 | 53.1 | | | | 41.1% pooled | 2145 (69 locks) | |
| m1 MEARN | 12.8 | 40.8 | 46.6 | 49.8 | -2.50 [-3.98,-1.08] 8 | -0.04 [-0.36,+0.30] 2 | -0.26 [-0.83,+0.15] | +0.34 [-0.28,+1.29] | 842 (71) | PASS |
| m2 +MFAIL | 12.8 | 40.6 | 46.5 | 49.6 | -2.73 [-4.59,-1.09] 7 | -0.12 [-0.45,+0.25] 2 | -0.29 [-0.94,+0.18] | +0.18 [-0.57,+1.29] | 708 (49) | PASS |
| **m3 +MUNK** | 12.7 | 40.8 | 46.7 | 49.6 | **-2.74 [-4.58,-1.08] 10** | +0.07 [-0.28,+0.45] 3 | -0.38 [-1.05,+0.11] | +0.71 [-0.19,+1.90] | 667 (38) | PASS, BEST |
AW frames 10677 -> 9241 (m3). Memory-relock wrong-born W -69% (2145 -> 667); chain/net births unchanged. kept/kept3 unchanged (SHOLD's
kept gain kept: memory relock ON 753 -> 564 but the target is found by other paths). E-core proxy (taskpolicy -b, t9b_l_s37 3000 fr) trust
pre+post per frame: c3 mean 1.17 / p95 6.82 ms, m3 1.22 / 6.83 ms (+0.05 ms).

## Step 3 (online) - setup done, queue RUNNING
- trk_live27.py = t26c/trk_live26c.py importing trust27 (2 lines differ). trust27: live passes fr=None -> source-frame bookkeeping guarded
  (offline unchanged). Smoke REPLAY t9b_l_s37 800 fr with m3 vs offline t27 m3 rows: 0 diffs.
- qchk27.sh (full-length REPLAY t9b_l_s37: m3 vs t27/out m3 rows; off vs t19 c3r rows) -> res/chk27.txt; q27c.sh waits for it (needs 2x 'diffs 0').
- Toolchain copied from t26c with t26c->t27 (run_t27.sh shebang line 1, post21.sh, sync/truth/conv/score/anal/types/why, truth21, score_h21,
  table_17, m17, mkmov, mover_t21). NOTE: the online summary/draw scripts are finl27.py / drawl27.py (copies of fin26c / draw26c; base t27b,
  arm t27v). The copy overwrote my step-1 drawer draw27.py (the step-1 images in draw/step1/ are done; offline fin27.py was re-made from
  t26b/fin26b.py, identical to the one that produced res/fin27.txt).
- Seeds (12 pairs): 149 150 151 152 (t26c movers, copied) + mkmov 153-164: 154 158 159 160 161 162 163 164 (153 155 156 157 skipped,
  start 0.24/0.07/0.00/0.17 m from a no-go zone). Arms t27b = h2 c3, t27v = h2 c3 + m3 (MEARN=1 MFAIL=1 MUNK=1). ~12 min per run, ~5 h.
- Online rule (written before any online result; = finl27 RULE line): ADOPT if AW/trk (v19) mean < 0 and seed-bootstrap CI upper < 0;
  kept3 CI lower > -3; no extra falls / penalised collisions (sums over the 12 runs). Else NOT ADOPT and describe the trade.
- q27c keeps the BASE frames (t27/runs/t27b_l_s*_frames, ~230 MB each) for the open-loop replay; m3 frames deleted unless it fell.

## TODO for the continuation (after logs/Q27C.DONE or FAIL)
1. Read res/finl27.txt (RULE line), res/drawl27.txt (draw paths).
2. Open-loop (scene shift vs closed loop): replay m3 AND base offline on the 12 BASE online recordings (t27/runs/t27b_l_sS) with trk_r27
   (common.load(tag, t27/runs); fresh NETCACHE per tag shared by both arms: run base first (builds cache), then m3 with the same cache).
   Steps: either logged steps (no REALSTEP) for both arms, or build rs npz with t19/realstep19.py (needs twinio.runs_of + fk_real19 for t27/runs).
   Truth: t27/truth/TAG.truth19.npz (post21 made it); score with a copy of score_h27 pointed at t27/truth + SRC_RUNS=t27/runs.
   Compare: offline tuning gain (step 2: AW -2.74, kept3 +0.07) / open-loop gain on online recordings (m3 replay - base replay) /
   closed-loop gain (finl27). Then delete t27b frames + replay caches. `df -h ~` before each batch, stop < 8 GB.
3. Design doc §62 (step 3 part), keep/delete list, final English summary.
- 12:01 §62 (steps 1-2 + step 3 setup) written to the design doc. q27c.sh running (waits for qchk27, then 24 online runs ~5 h). Handing back at ~115k context per token rule; continuation = TODO list above.
- 12:15 (continuation) score_ol27.py / rpol27.sh / q27d.sh / ol27.py written; q27d started (waits Q27C.DONE, then open-loop off/m3 replay on t27b recordings, res/ol27.txt, logs/Q27D.DONE|FAIL).
- 17:25 Q27C DONE but truth/out missing -> v19 score json not written (frames npz were). Rebuilt truth/out/TAG.score_live_v19_h.json from the score19 log H lines (kept_vis_pct); score_h21 now mkdirs. finl27 re-run: RULE AW/trk -8.5 [-17.3,+1.1], kept3 +7.5 [+1.0,+14.5] -> NOT ADOPT. q27d failed only by rpol27's last-line exit code (fixed, exit 0), restarted (logs/q27d2.out).
- 17:45 open-loop olb/olm done (res/ol27.txt): replay off diverges from online base at once (online sidecar starts at frame ~21 -> other net parity). Added F0 env to trk_r27 (default 0 = unchanged); rpol27b.sh/q27e.sh: aligned replay olb0/olm0 (start at first online frame, online prefix rows copied) -> res/ol27_0.txt.
- 21:40 Q27E DONE (res/ol27_0.txt, aligned replay). §62 items 6-11 written (design doc). Deleted: t27b frames, olcache/olcache0, ol/out, chk/. Draw images renamed v3_* -> m3_*.
## T27 RESULT (done)
Online rule: AW/trk -8.5 [-17.3,+1.1], kept3 +7.5 [+1.0,+14.5], falls/pen 0/0 -> NOT ADOPT (AW CI upper > 0). Open-loop on online base recs
(aligned): AW -1.17 [-2.63,+0.00], kept3 -0.03; offline -2.74 / +0.07. Replay-off vs online base: state same 86.7%, metrics within ~2-3 pts mean,
per-seed up to 13 AW pts (chaotic divergence: live step stream vs logged reads, 8-bit cache rounding, 1-2 nav drops). Next AW targets: ACQ chain
forces (3526 W; online longest wrong lock = chain force on a table shadow), epi strong frames on still objects. Option: +12 pairs same rule to settle m3.

## T27b (2026-12-13, 12 more online pairs) - batch job, no decisions needed
T27b rule (written before results):
 (a) Replication on the 12 NEW pairs alone: AW/trk (v19) mean < 0 and kept3 mean > 0 (same direction as the first 12).
 (b) All 24 pairs (first 12 + new 12): AW/trk mean < 0 and seed-bootstrap CI upper < 0; kept3 CI lower > -3; no extra falls / penalised collisions (sums).
 ADOPT m3 into the h2 online config only if (a) and (b) both hold; else NOT ADOPT (describe the trade). Rule not to be loosened afterwards.
Setup: same toolchain/flags as q27c.sh (run_t27.sh, 600 s, MV=l, REC=1, TRUTH=v19, arms t27b / t27v). New seeds (mkmov 165-182, zone d >= 0.3):
165 166 167 168 170 171 173 175 176 178 180 182 (skipped 169 172 174 177 179 181). q27f.sh = queue; finl27b.py = finl27 with table file
res/tableb_N_*.txt (no overwrite of res/table_t27v.txt). Frames: base deleted after scoring (unless fell); m3 frames kept only for drawl27, then deleted (unless fell).
Outputs: res/finl27b_new.txt, res/finl27b_all.txt, res/drawl27b.txt; marker logs/Q27F.DONE|FAIL.
- 2026-12-14 02:42 Q27F DONE (24 runs, 0 falls). T27b RESULT: (a) HOLDS (new 12: AW/trk -3.8 [-13.7,+6.2], kept3 +4.5 [-3.1,+11.6]); (b) FAILS (all 24: AW/trk -6.2 [-13.2,+0.9] CI upper > 0;
  kept3 +6.0 [+1.1,+10.7] ok; falls 0/0, pen 3->0) -> NOT ADOPT. Files res/finl27b_new.txt, res/finl27b_all.txt, res/drawl27b.txt, draw/v3_*. Frames all deleted (no falls). Waiters killed.
