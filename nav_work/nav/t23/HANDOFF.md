# T23 handoff (design 055 §56) - temporal persistence in the motion net (prior channel)
Status: IN PROGRESS (phase log below). No sub-agents, no GPU, no robot, no twin-pixel training. h2 unchanged unless the online result clearly passes.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. Disk: `df -h ~` before every batch, stop below 8 GB.

## Design (fixed before results)
- Net: Et13e3 / Be7f structure + input channel 10 = previous NET frame's calibrated p(moving) (class weights divided out) at 160x90,
  carried into the current frame by the composed floor-plane homographies of the 2 camera steps since then (same K(R + t n^T/h)K^-1 as
  the carried previous frame; h2 runs the net every 2nd camera frame). Zero at start / after a gap. New stem weights start at 0
  (epoch 0 = start net exactly). Files: prior23.py (labels, homography, warp, spurious blobs), prior_rt.py (sequence runner).
- Labels (sim truth): SOFT DECAY. A mover is moving while 3D speed >= 0.025 m/s or it deforms (walker). After it slows below that,
  target probability q = 0.5 ** (t_still / 3 s) on 'moving', 1 - q on 'still thing' (weighted soft CE; with the class weights divided
  out the calibrated argmax flips at q = 0.5 = 3 s); q = 0 after 6 s; never-moved movers q = 0. Why soft and not hard-1-then-0:
  with a hard label the net cannot know how long the object has been still (no clock); with an exponential the best output is a fixed
  decay of its own prior per step, which one input channel can carry.
- Data: vision-sim datagen already has a 'stopgo' path (pauses 0.5-2 s at corners) but stores no per-object mask/speed, and T13c
  scenes relabel stopped movers as still after 0.6 s. New generator wrapper datagen_t23.py (datagen.py itself unchanged): 65 % of
  paths are speed-profile paths: 'stopgo2' (instant stops) / 'decel' (decelerate 0.3-2 s to 0 or a 0.003-0.02 m/s creep), holds
  70 % 0.5-5 s / 30 % 5-9 s; 25 % start still 1-4 s (never moved); stores inst mask + mover centres per frame. 150 fresh train
  scenes (gen 3600-3679, hard 2600-2669) + 8 val (3990-3993, 2990-2993), generated on the fly (gen23.sh), deleted after training.
- Training (train_t23.py = train_t13e GEOX/AUGX(E3 mild)/KD + recurrent clips): per epoch 2 clips of 32 net frames (stride 2) per T23
  scene, prior = own detached output of the previous clip step (zero at clip start, dropped p .1, spurious prior blobs p .3 on
  never-moved surfaces with unchanged labels, +-1.5 px warp jitter p .3, GEOX error also on the prior warp), plus T13e single frames
  (FRAME_STEP 6) with zero or spurious-only prior. KD to the start net only away from movers. 5 epochs, MPS, last epoch used (no
  checkpoint selection on any test set).
- Variants: Pt23e (INIT Et13e3, KD Et13e3), Pt23b (INIT Be7f, KD Be7f); same recipe and budget.

## Pick rule (written before any result)
A variant passes if ALL hold:
1. T13e generality gates vs ITS START net (Pt23e vs Et13e3, Pt23b vs Be7f), tolerance 0.005 (the T13e run_e.sh rule): twin held-out
   AP (eval_pr23, run recurrently over whole recordings) >= start - 0.005, and sim AP seq / held / real / photo_old / photo_gen each
   >= start - 0.005.
2. Replay (h2 c3 unchanged, TRUTH=v19, REALSTEP=real, 12 tuning recs): kept3 - c3r > 0 with the recording-bootstrap 95% CI excluding 0.
3. Not clearly worse: the CI of vw - c3r and of AW/trk - c3r must not lie entirely above 0.
If both pass: the larger kept3 gain. If one passes: 8 online pairs on fresh seeds 139+ vs c3 base (t21 fixed script, all FOLLOW flags,
shebang line 1), same scoring. If none: no online run.

## Phase log
- P0 2026-12-12 07:30 read docs/scripts; datagen_t23.py written and smoke-tested (57 s/scene, ~8 MB). Distribution changed once
  (long holds + never-moved start) before the real batch; first 12 scenes deleted.
- P1 gen23.sh started (4 processes).
- Metric fix: fin23.py (vw/kept/kept3/AW with CIs). Baselines: c3r kept 40.8 / kept3 46.7; e3 36.0 / 40.9 (= t22/kept3.py).
- Scripts: trk_r23.py (prior nets on the cache-miss path), rp23.sh, score_h23.py (outputs t23/sc), net23/netsum23 (+speed bins,
  stopped<3 s), err23, stop23, eval_pr23 (twin gate, recurrent), sim_eval23 (sim gate, recurrent).
- P1 gen: 4 parallel datagen processes swapped the machine (2.2 GB each) -> restarted with 2 (gen23.sh, 120 train + 8 val scenes, ~65 s/scene/process).
  chain1.sh waits for gen, then run_t23.sh Pt23e Et13e3 0 (logs/train_Pt23e.log). Pt23b next (run_t23.sh Pt23b Be7f 1), sequential (memory).
- Checks done: trk_r23 with Be7f = c3r rows (0 diffs, 1200 frames t9b_l_s37); zero-weight prior copy of Et13e3 (Xzero23, delete at end) = e3
  rows (0 diffs) and = Et13e3 in sim_eval23; eval_pr23 Be7f = t13e pr json (0 diffs). Baseline net-level with speed bins: res/netsum_base.txt.

## STATE AT HAND-OFF (2026-12-12 ~09:15) - continue from here
- Gen done: 120 train scenes data/train (deleted at the end of q23), 8 val data/val. chain1.sh is training Pt23e (logs/train_Pt23e.log).
- QUEUE: t23/q23.sh started with nohup (log logs/q23.out). Markers: logs/Q23.DONE (success) / logs/Q23.FAIL (reason inside).
  It waits for chain1, then A: train Pt23b || (replay pe = Pt23e, then gate23.sh Pt23e Et13e3); B: replay pb = Pt23b || gate23.sh Pt23b Be7f;
  C: net23 (both), netsum23 (res/netsum_e.txt Et13e3 vs Pt23e, res/netsum_b.txt Be7f vs Pt23b), fin23 (res/fin23.txt c3r vs e3/pe/pb with
  vw/kept/kept3/AW CIs; res/fin23_e3.txt), err23 (res/err23.txt), stop23 (res/stop23.txt), drawings draw/classes_{pe,pb}/ and
  draw/stops_{pe,pb}/ (paths in logs/draw_*.out, logs/draws_*.out), E-core timing res/time23.txt, rm data/train.
  Gate tables: res/gate_Pt23e.txt, res/gate_Pt23b.txt (GATE ... PASS/FAIL line). Replay arms: pe, pb (t23/out, t23/sc, caches t23/cache_Pt23{e,b}).
- Wait: ONE blocking Bash until-loop (sleep 600, timeout 600000) on the markers; no Monitor.
- Expected time: Pt23e training ~1.5 h from ~09:10, then A ~2.5 h (gate eval_pr23 full-sequence ~75 ms/frame x 100k frames is the long part), B ~2.5 h.
- REMAINING STEPS after DONE: (1) apply the pick rule above (gate PASS + RES kept3 CI > 0 + vw/aw CI not entirely > 0);
  (2) online decision: only if a variant passes -> needs a prior-capable live sidecar (copy t18/trk_live17.py, add prior_rt.PriorState like
  trk_r23.py) + t21/run_t21.sh-style runs, seeds 139+ (139-142 movers exist in t21; skip no-go starts), 8 pairs vs c3 base; else no online run;
  (3) write design doc §56 (Chinese, style of §55) and finish this HANDOFF; delete models/motion_net/Xzero23 (test copy); kill leftover waiters.
- Rust/vision-rs note for §56: the prior needs one extra input channel (stem conv 10 in) + a warpPerspective of the 160x90 previous
  calibrated p(moving) by the composed homographies (vision-rs already has the warp for the carried frame) + keeping p between net frames.

## FINAL (2026-12-12 15:20) - T23 CLOSED
- Q23 DONE 14:58. Pick rule: Pt23e gate FAIL (twin AP 0.466 < 0.502) and kept3 -10.7 [-13.9,-7.5]; Pt23b gate PASS but kept3 -5.6 [-8.0,-3.3].
  Neither passes -> no online run (seeds 139+ unused, no live prior sidecar written). h2 unchanged.
- Cause: prior stem weights stayed ~1/8 of the other channels (0.014 vs 0.115); nets just became more conservative overall (recall down in every speed/distance bin).
- Design doc §56 written. Next (proposal): prior as output-level residual logit with init w = decay; first a no-training test on cached Be7f outputs.
- Cleanup: data/, cache_Pt23{e,b}, out/, res/*.npz, Xzero23 deleted. Kept: models Pt23e/Pt23b, res/*.txt|json, sc/, draw/, logs/.
