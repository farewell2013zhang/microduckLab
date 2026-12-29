# T43b step 2: relative colour-edge motion test (design 055) - HANDOFF

Offline only (twin recordings + vision-sim held-out), no twin runs, no robot, no paid jobs.

## Target rule (written 2026-12-18 BEFORE any result of the relative test)
Measured on the same tracked frames and inputs as em43 (EMO=log replay rows == c3c / c3m3, lock masks EMOMASK, sensor pose), share of
frames per class (right = trk & on, wrong = trk & ~on; sim: unknown-truth frames left out) with verdict move / still / cannot tell.
1. Twin NEW 12 (tuning), camera turn w < 30 deg/s: wrong-lock 'move' share <= 10 % AND right-lock 'move' share at most 5 points
   below em43's on the same frames (em43 reference ~64 % from t43 logs; the recomputed em43 share on the same frames is the reference).
2. Same check on twin OLD 12 (check set) and vision-sim held-out (t31 5 domains + t34 long, sensor step S), WITHOUT retuning:
   twin OLD must meet 1.; sim must not get worse than em43 (wrong 'move' not higher, right 'move' not more than 5 points lower).
3. Also reported: turn band 30-60 deg/s, still and cannot-tell shares, ms per evaluated frame (Mac, 1 process).
4. If 1 + 2 hold: add as an option of the emo hook (default off), tell main it is ready for T42b's "change -> is it a mover" judgement.
   No online run here.
Tuning (verdict settings, evidence variants) only on NEW 12; one setting fixed before OLD / sim are evaluated.

## Files
- res43b.py, floor43b.py: task 1 (residual source with the TRUE pose); res/res43b.txt, res/floor43b.txt.
- rel43b.py: the relative test (RelMotion.evidence_rel, verdict_rel, vec); tune43b.py: post-hoc verdict from stored evidence.
- eval43b.py: offline evaluator (em43 and rel43b on the same frames); sum43b.py: tables. dbg43b.py: single-frame print.
- q1.sh: EMO=log + EMOMASK replays -> out/ (rows, masks); logs/.

## STATE at handoff (2026-12-18 10:10, context limit; a fresh agent continues)

### Task 1 done: source of the 1-5 px residual with the TRUE pose (res/res43b.txt, res/floor43b.txt; full-res px)
- Slow pairs (turn < 30): true-pose residual median 0.16 px (p90 0.58), free 3-DOF rotation fit 0.07 -> the true rotation is right;
  sensor pose 1.32 px (GUESS sensor model: play AR(1) 0.2 deg, encoder, 5 ms delay; grows to 2.5 px at lags 10-15).
- 2-8 deg turns: frames whose time has a truth read ('exact', 77 % of frames) 0.6-0.8 px; frames between the 60-120 ms truth reads
  1.7-2.4 px (cubic spline of FK between reads); exact pairs also show a constant render offset: best tau -0.1 frame (~6 ms) in 78/138
  pairs (0.64 -> 0.30 px). Offline-data issue (t19 rs_*.npz truth/real poses); fix = log cam_xmat/cam_xpos per render (T19 proposal,
  never implemented: stamps still 5 fields). Online twin tracker uses robotd 50 Hz, not this spline.
- Slow-frame false 'move' (e.g. red cube t9nf12_l_s37 f9903): robot stands (trunk still to 0.1 mm) but the head sways, true C
  moves ~3 mm over 0.6 s; the cube at ~0.2 m shifts 2.8-5.5 px. With TRUE R+t and any depth >= 0.25 m the cube residual is 0.45-0.8 px
  (still); with the SENSOR pose 2.6-6.1 px. em43's absolute test bounds depth by zmin (0.5 m / 0.7 x foot depth) -> near still
  objects + head-sway translation + sensor rotation play = 'moving'. Not frame sync, not matcher (LK floor 0.1 px).

### Task 2/3: relative test rel43b (design in rel43b.py docstring); setting REL_SET = PK 0.5, MF 0.1, NMIN 4, ANYMF 0.35 (tuned on NEW
12 only, res/grid_new_v1.txt; evidence variants base / pk5 / tm35 in res/new_v1.npz, variant index 1 = pk5).
Twin NEW 12 (tuning), res/fin_new.md, move / still / cannot-tell %:
| band | test | right | wrong |
|---|---|---|---|
| <30 | em43 | 62.8 / 11.9 / 25.2 (5878) | 24.7 / 40.3 / 34.9 (2162) |
| <30 | rel | 60.8 / 6.4 / 32.7 (5878) | 8.3 / 27.3 / 64.4 (2162) |
| 30-60 | em43 | 52.5 / 11.0 / 36.5 (1520) | 41.8 / 22.7 / 35.5 (878) |
| 30-60 | rel | 45.7 / 5.3 / 49.0 (1520) | 6.8 / 20.0 / 73.1 (878) |
-> rule 1 MET on NEW (wrong 8.3 <= 10, right -2.0 <= 5). ms/frame (Mac, under load with T42b runs): em43 25.2, rel 26.6 (p95 61).
Pictures (fin): draw/wmove_*_fin.jpg (6; largest remaining class = red cube on uniform red floor, surroundings only far edges, turn 22
deg/s), draw/rstill_*_fin.jpg (6; e.g. rstill_t9nf1_l_s42_f4466: right lock on a box target judged still - check if the target is
stopped there = correct 'still').

### Running: t43b/q3.sh (pid of zsh: check `ps aux | grep q3.sh`), marker logs/Q3.DONE | Q3.FAIL. It resumes q1.sh mask dumps
(OLD 12 at ~4 min each, then sim S 5 domains + long ~90 min), then eval43b.py old -> res/old_fin.npz and sim:DOM -> res/sim_DOM_fin.npz
(variant 0 = fin). Expected done ~13:00. Wait with ONE blocking until-loop (sleep >= 600).

### Next steps
1. Tables: `python fin43b.py "twin OLD 12" res/old_fin.npz` and `python fin43b.py "sim all" res/sim_*_fin.npz` (+ per domain, long separately);
   note fin43b recomputes the verdict post-hoc from vectors with RL.REL_SET (var 0 for these files). Check rule 2 (OLD wrong <= 10 and
   right drop <= 5; sim wrong not higher, right drop <= 5).
2. Pictures OLD: draw43b.py old res/old_fin.npz 0 "PK:0.5;MF:0.1;NMIN:4;ANYMF:0.35" 6 fin (sim pictures not implemented).
3. If met: add option to the emo hook (t43/emo43.py EMO class, default off, e.g. env EMO_REL=1 -> rel43b.RelMotion + verdict_rel with
   REL_SET, logged per frame) - do NOT touch t42/fixate42.py (T42b's); tell main it is ready for T42b's "is it a mover" judgement.
4. Design doc §82 (format like §80) in vision-sim/debug/design_055/track_nav_design.md.
