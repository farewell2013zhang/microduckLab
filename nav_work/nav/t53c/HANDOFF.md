# t53c: T53 contradiction test on T51 (design 055 §97). HANDOFF (2026-12-22, first agent) -- FINISHED, NOT ADOPTED
## FINAL (read first): full eval done (logs/QALL.DONE). res/cmp53.md = T47 | T51 | T53 table; res/eval53_{tune,held}.md (post53 via
`eval53.py post SET`; qf.sh called post53.py directly which has no main -> rerun by hand, fixed results in res/). Design §97 appended
(backup track_nav_design.md.bak_t53c). Decision: NOT adopted: held s233 false 5 frames (9634-9638, CEXT kept a leftover piece after the
box left; CSTOP delayed the stop) and held spill 37 frames / 44 blob-frames vs T47 0 / 3. Tune: false 0, spill 10 frames (T47 13),
segments 54.2 % (T47 27.1 %). Wrong frames: draw/wrong_e53/ (737: false 5, spill 47, miss 690), list res/wrong_e53.txt.
Runtime 793-996 ms/frame. No jobs or waiters running.

Rules: offline only, no NN, no monocular depth, no GPU, nothing to the robot, <= 2 heavy processes, df before batches. Python
/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. Inputs: t53/runs (fixed frames), t53/seg (1 cm truth); T51 base code is
imported from t53/e51 (read-only); T52 not used, its growth caps dropped.

## Code (all new files in t53c)
- con53.py: the contradiction test. maps(clip, F): per textured pixel, gain rho on a grid (0 + geomspace 0.03..RHOMAX 12.5 /m), exact
  static-point model u_k = rho S_k / (1 + rho Tz_k) on the rotation-compensated normal flow (ref46 rot_correct = only prediction),
  tolerance tau^2 = sig^2 + (REL|flow|)^2 + (KAP 0.3 x parallax)^2, truncated cost; rule d = gain restricted to the ring neighbours'
  gain range (x/ 1.5); contradiction = >= 3 lags of one side beyond 3 tau and 2 half px with one sign, reaching |lag| >= 4, no sign
  flips (sway); same sign before and after = frame-r glitch, not motion. body_test(): own px = body band minus contradiction
  components lying mostly outside the body (adjacent mover's edge) minus `excl` (edges shared with another contradicting body);
  see-through rule (interior texture static -> background); moving iff contradicting fraction >= 0.15 and >= 12 px.
  trim(): spill trim, border colour zones whose OTHER edges are informative for the object's own image motion U_k but static.
- seg53.py: seg51 copy + PS3 switches: CONTRA (seed veto), TRIM, CSTOP (stop needs no contradiction), OWNX (shared-edge exclusion
  between contradicting bodies of a frame), CEXT (carry kept past area/colour limits while the outline contradicts), CEN 4
  (<= 4 'cannot tell' carry frames kept only if a contradicting frame follows). Backups: seg53_r1.py / con53_r1.py = probe round 1
  state; seg53_frozen.py / con53_frozen.py = FROZEN (dev iteration 1).
- probe53.py NAME TAG A B [K=V]; prb53.py SRC TAG A B [draw] (per-frame scorer, post51 rules; SRC e47 / e51 / e53 / probe name);
  diag53.py (maps + body tests drawn), dbg1/dbg2.py (debug), qp.sh (probe round), eval53.py / post53.py (T51 eval copies writing
  t53c/out/eval53, t53c/res), qf.sh (frozen full eval), qall.sh (r2 probes -> qf), drawall53.py SRC [count] (every wrong scored
  frame drawn -> draw/wrong_SRC/), vid53.py (H.264 video).

## Results so far
Probe round 1 (logs/qp_r1.out) and round 2 = FROZEN (logs/qp_r2.out), must-pass windows, prb53 per-frame rules:
| case | T47 | T51 | T53 r2 (frozen) |
|---|---|---|---|
| c1 s218 2612-2678 found / false | 97 % / 0 | 89 % / 0 | 97 % / 0 (miss 2675 only) |
| c2 s218 7278-7353 movers | 0 | 0 | 0 |
| s217 8826-8880 false / spill frames | 0 / 0 | 19 / 30 | 0 / 0 |
| s233 6570-6590 false / spill | 0 / 0 | 1 / 13 | 0 / 0 |
| s217 7475-7487 spill | 4 | 2 | 0 |
| s218 5283-5299 spill | 9 | 0 | 0 |
| s233 6204-6214 spill | 3 | 0 | 0 |
| s233 2280-2380 rug false / spill / found | 0 / 0 / 0 % | 0 / 0 / 69 % | 0 / 0 / 78 % |
| s233 2357-2360 spin detected | no | no | NO (miss) |
| s233 2361-2368 exit | no | no | NO (miss) |
Spin/exit cause: the near box (~0.3 m, 50 % of the image) is largely parallax-consistent with a near gain (rho >= 5) on its top
edge (no realistic ToF gain bound: the twin ToF does not see the mover, using that artefact was not allowed by me); the carried
outline is a one-face fragment (IoU 0.11 at 2352-2355) and the segment stops at 2351/2355.
Dev iteration 1 (the only one): OWNX fixed s233 6577 (wall body was passing on the box's shared edges), CEXT/CEN extended tracks.

## State at writing
qall.sh running: r2 probes DONE; qf.sh = frozen full eval (tune, held, post53, drawall53) -> logs/QF.DONE | QF.FAIL, QALL.DONE.
Baseline wrong-frame counts on the same scored frames (drawall53 count): T47 false 0, spill 16 (s217 4, s218 9, s233 3), miss 1177;
T51 false 17 (s217 16, s233 1), spill 64, miss 857 (res/wrong_e47_count.txt, wrong_e51_count.txt).
Design doc backup: vision-sim/debug/design_055/track_nav_design.md.bak_t53c (section 97 not yet appended).
Next: read res/eval53_{tune,held}.md bar + logs/drawall53.log; compare with T47 (t53/e47r/eval47r_*.md) and T51 (t53/e51/res);
adopt only if false <= T47 (0) AND spill <= T47 (16 frames); write §97 + final numbers here.
