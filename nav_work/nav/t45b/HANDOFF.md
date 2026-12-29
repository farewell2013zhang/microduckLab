# T45b — second OFFLINE round of the "stop and look" test: own-motion prediction instead of waiting (design 055, 2026-12-18)

Offline only: no twin runs, no robot, no GPU, no paid jobs, no upstream repo changes, nice -n 19, <= 2 processes,
Python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. t42v frames (t34/runs/t42v_l_s{217,218,233}_frames) KEPT.
Basis: t45/HANDOFF.md (T45 design + rule), design doc §84 (diag45), §85 (T45). Code reused from t45/grow45.py (imported, not copied).

## Why T45 failed (§85)
Body still settling during the look: camera drifts 2-7 mm in one direction -> near still things' displacement grows linearly like a mover;
start disk + uniform zone spills onto the background; tile-region re-check (own ring) loses recall.

## User decisions for this round (2026-12-18)
1. Do NOT wait for the camera to settle. Estimate own motion (rotation AND translation) and predict, per region, the displacement own
   motion would cause at the region's depth; mover = consistent one-direction growth over many frames / lags BEYOND that prediction
   (with uncertainty from depth / pose error). Never adjacent frames only.
2. Full-frame tiles are the main detector; candidate verdict = a verified tile region overlaps it. Tile regions tracked across frames ->
   multi-frame trajectories; the reference for relative motion excludes mover tiles.
3. Candidate region from the object outline (colour-edge outline), not disk + uniform zone.
   **Future online runs must log the candidate mask** (per fixation / lock birth, half-res bitmask) - missing masks forced the disk.
4. Sim: evaluate only real standing / slow-camera windows (camera moved < 3 cm in the last 1 s, turn < 30 deg/s).
Coordinator addition: overall BASELINE = tracker c3m3 (every lock accepted); E4 (fixate42 replica) = reference look test. Also report at
tracker level vs c3m3 on c3m3 lock births where data allow (share of wrong births rejected, right births rejected / delayed, births not
testable because walking / turning, estimated fk and AW/trk change as T43 did). Birth lists: births45b.py / tracker45b.py (sub-agent).

## Design (grow45b.py)
Own-motion model per frame k and lag L (past frame k-L, inside the look window, standing frames only as in T45):
- Rotation: past frame pre-warped by the SENSOR rotation (emulated realstep19 Re, as T45); the residual rotation / lens error is taken
  from the whole image's common motion: per lag a 6-parameter affine fit (IRLS) to the 8 px tile flows, after subtracting each tile's
  predicted translation parallax at its mid depth, weights down-weight tiles with wide depth intervals, mover tiles of the previous
  frame EXCLUDED (the "ring" = whole image minus movers).
- Translation: camera centre change from the emulated SENSOR pose (twin: Ce (time-shifted, realstep19 model) + AR(1) kinematic noise
  0.7 mm, tau 0.5 s, seeded; sim: setting 'S' joint_step). Uncertainty sigma_t = TN0 + TNS |dC|.
- Parallax of a still point at inverse depth rho: p_L(x) rho with p = -f (t_x - x_n t_z, t_y - y_n t_z) (t = camera move past->now in
  current camera axes), zoom of a region of radius Rr: Rr t_z rho.
- Depth interval per tile [rho_lo, rho_hi]: default [1/8 m, 1/ZNEAR] (unknown depth -> assume it may be near: unknown is not evidence);
  floor bound (below the horizon nothing lies beyond the floor) raises rho_lo; ToF (twin only: nav log `tofz`, tof29.rec, cells hit /
  floor within TOFR px of the tile, transformed odom -> world with the row's odom / truth trunk pose, ranges +-(10 % + 3 cm)) sets both.
  Sim: no ToF and no depth -> floor bound + ZNEAR only.
- Test of a region over the window: pairs (k, k-L, D, p, sigma); one inverse depth rho* in the region's interval fitted to all pairs
  (clipped least squares); residual R = D - rho* p; t45 traj_decide on R (least-squares relative trajectory, straight-line growth,
  significance, pair consistency) with allowance a = TNK f sigma_t rho_hi. 'still' additionally needs the depth band
  max |p| (rho_hi - rho_lo) < T0S (else the depth ambiguity could hide motion -> cannot tell).
Full-frame tiles (main detector): per lag tile residual vs the ego model; excess = distance of the residual from the depth band segment
  minus allowance; mover tile = excess grows with lag (>= 2 lags above max(TT0/2, TKS sigma), long/short ratio >= TGR, direction
  consistency >= TDC). Tile components tracked across frames (overlap after 1-tile dilation); each track accumulates per-frame pairs
  (median raw tile displacement after the rotation model, median p) and is VERIFIED when the region test above says 'move' with >= FVER
  frames of support.
Candidate: start point -> outline region (colour-edge closed component containing the point at half res, size-limited; fallback small
  disk r 6 half-res px), followed by the lag-1 flow (as T45). Verdict TILE = a verified track overlapping the candidate (1-tile margin);
  OWN = the region test on the candidate's colour-edge normal flow (absolute, ego model subtracted, shift + zoom);
  COMB = 'ok' if TILE or OWN 'ok'; 'rej' if OWN 'rej' and no verified track on it; else cannot tell. Old lock kept on cannot tell.

## Evaluation (same cases / starts as T45 and baselines; window 0.5 s and 1.0 s)
Twin t42v s217 / s218 (TUNING) and s233 (HELD-OUT): synthetic movers synT (110), real moving-target fixations Tm (7), wrong candidates
ended cannot-tell F (54), all wrong fixations (87), still colour-edge points synS (150); right AND wrong split by depth (<0.6, 0.6-1.5,
1.5-3, >3 m); full-frame recall (target visible + moving windows) and false movers per window at 0.5 and 1.0 s; ms / frame half res.
References on the same cases: E4 (fixate42 replica, diag45), R4 (rel43b), T45 g2 (t45 .fin).
vision-sim held-out (sim5 domains photo / simreal / simrec / style / t13c + long), STANDING lock frames only, right 'move' and wrong 'move'
for the new test vs E4 (fixate42 replica run here on the same frames, lock mask, sensor pose homography, 4 frames) vs R4 (stored rel43b).
Tracker level vs c3m3: on c3m3 births with data (sub-agent lists), apply new test / E4 / R4.
Tuning only on s217 / s218 by a small grid (variants.txt) with the T45 selection rule (select45b.py: max synT ok subject to synT still
<= 5 %, wrong cannot-tell 'move' <= 3 %, still points 'move' <= 3 % also < 0.6 m; else least excess). s233 + sim evaluated ONCE.

## PASS RULE (written 2026-12-18 BEFORE any result; same as T45 plus the E4 sim condition)
With the chosen setting / window, on held-out s233 AND pooled s217+218+233:
1. synthetic movers: ok (move) >= 70 % AND still <= 5 %.
2. wrong candidates (54 cannot-tell) AND still colour-edge points (150): 'move' <= 3 % each, also in the < 0.6 m bin.
3. full-frame recall >= 80 % of target-visible-moving windows at <= 0.2 false movers per window.
4. <= 30 ms per frame at half res (M1 Python, 1 thread).
5. vision-sim held-out standing frames: right-lock 'move' share not lower than E4 AND wrong-lock 'move' share not higher than E4
   (pooled over sim5 + long, also reported per domain).
All met -> ready for phase 2 (online). 1-3 + 5 met, 4 not -> ready pending Rust speed. Otherwise not ready (which part, pictures).

## Files
grow45b.py (library + twin case runner), sim45b.py (sim standing frames + E4 replica), sum45b.py / select45b.py (tables, rule, pictures),
q45b.sh (queue -> logs/Q.DONE | Q.FAIL), variants.txt, res/, draw/, out/.

## Status
- 2026-12-18: plan + rule written (this file) before any result.
- 2026-12-18 (agent 1, handoff at ~120k context). NO final / held-out result yet; queue NOT started; the pass rule above is unchanged.
  Done:
  * births45b.py / tracker45b.py (sub-agent): c3m3 birth lists out/births_SET.json + out/recs_SET.json for twin_new, twin_old (t9/t9n
    recordings: frames t9/runs/TAG_frames, sensor pose t19/res/rs_TAG.npz, lock masks t43b/out/*.emask_lg.npz, ToF in TAG.jsonl) and
    sim photo/simreal/simrec/style/t13c/long (step S). `summarize(births, verdicts, recs, name)`; verdict keys 'seq|lock_id'.
    Births right/wrong/standing-right/standing-wrong: twin_new 304/418/125/47, twin_old 278/562/107/99, sim_long 104/72/65/40, photo 68/4/11/1,
    style 90/35/24/3, t13c 143/43/21/5, simreal 24/0/14/0, simrec 25/0/13/0. Only ~25 % of twin births are standing (median camera turn at
    birth 62-67 deg/s) -> a perfect standing-only birth test gains at most AW/trk -1.3 (new) / -2.7 (old) / -3.5 (long) vs c3m3 (drop-only model).
    t42v runs have NO c3m3 births (online T42 runs) - the tracker-level part must use the t9/t9n + sim births.
  * ToF IS recorded in the t42v runs (`tofz`, ~8.7k rows / run); tof_world() (odom -> world with each row's odom/truth trunk pose) checked:
    floor cells' depth / floor-plane depth median 0.996 (p10 0.92, p90 1.08). Sim has NO ToF and no depth (floor bound + ZNEAR only).
  * grow45b.py written (ego model, tile_rho, tiles2, Tracks, ego_decide, outline_zone, region_abs, region_rel, twin runner) and run on
    s217 (tuning) only. sum45b.py / select45b.py / draw45b.py = t45 copies with t45b paths (+ TILE lines, T45 g2 and depth-split tables).
  Dev findings on s217 (tuning seed, not results):
  * ZNEAR 0.25 is too far: the floor at the image bottom is nearer than 0.25 m, so tile_rho gives lo = hi = 4 there -> use ZNEAR ~0.1-0.12
    (hi = max(1/ZNEAR, 1.5 lo)), and scale AST (the still test's 'cammove' block) to the new allowance.
  * region_abs at FULL res (small zones, crop flow) gives spurious 4-20 px growth on still points (periodic stripes, occlusion edges) even
    with the TRUE translation; at half res the zone flow is ~0 (DIS ultrafast smooths small objects away -> no recall). Ring-relative
    (region_rel = t45 Look.region + depth-difference interval) is now the default (OWNM 1); still false moves remain on near occlusion
    boundaries (s217 c49: near box edge vs floor, true translation 0.6 mm, residual growth 5 px) -> the residual is not explained by
    translation; suspect render timing / head pose (cf. §80.6 T43b: 1-5 px residuals with the TRUE pose) -> unresolved.
  * TILE path: few false moves (still points 0-3 %, wrong cannot-tell 0 %) but low recall: raw mover tiles on the target in only 5/14 (0.5 s)
    and 9/10 (1 s) target windows of s217, verified 2/14 and 6/10; the allowance TNK*sT*hi at unknown depth (hi = 4) is large. Next: lower
    TN0 (0.3-0.5 mm), allowance only from the per-lag pose-noise growth, TT0 / TKS as in T45; check raw-vs-verified per window.
  Partial numbers on s217 only (first version, absolute own test + ZNEAR 0.25 bug): COMB G10 synT 57 %, still points 'move' 30 %, wrong 9 %;
  ring-relative version: COMB G10 synT 46 % (13 cases with a result), still points 10 %, wrong 0-5 %. Both far from the rule.
  Next steps for a fresh agent: (1) fix ZNEAR / AST and the tile allowance, re-run s217 + s218, small grid (variants.txt: TN0, TT0, TKS,
  FVER, ZNEAR, OWNM) -> select45b.py; (2) write sim45b.py (t45/sim45.py structure, standing lock frames only, + fixate42 E4 replica: copy
  diag45/look45.py evid/fverdict/decide, homography from the sensor rel/stp + frame normal/height, 4 consecutive standing frames) and
  a births runner applying new test / E4 / R4 to standing c3m3 births -> tracker45b.summarize; (3) ONE queue q45b.sh (nice, <= 2 procs):
  grid -> select -> final s217/218/233 -> sim45b per domain -> births -> sum45b DRAW=1 -> logs/Q.DONE|Q.FAIL; (4) apply the rule,
  design doc §86, report. dbg.py / insp.py are dev helpers (case debug, per-case stats).
- 2026-12-19 (agent 2): fixes in grow45b: ZNEAR 0.1 (hi = max(1/ZNEAR, 1.5 lo)), AST 7.5, pose-noise allowance grows with the lag
  (TN0 sqrt(2(1-exp(-tau/TAUN))) + TNS |dC|), FOOT option (zone hi capped by 0.7 x floor-contact depth). Grid v1..v13 (variants.txt) on
  s217+s218 -> res/select.txt: NO variant meets the selection limits; trade-off synT ok 18-47 % vs still points 'move' 3-14 %;
  least excess = v1 G5 (synT ok 18 %, still 3 %, near 5 %, wrong 2 %) -> res/chosen.txt. FOOT had no effect (ring depth dominates).
  New files: e4_45b.py (fixate42 copy), win45b.py (generic window runner), test45b.py (new / E4 / R4 on a frame list), sim45b.py,
  births45b_run.py (-> out/bv45b_SET.json), trk45b.py (tracker level + stop-for-every-birth ceiling + sim table -> res/trk45b.md).
  Final queue q45b.sh started (fin s217/218/233 -> sim45b x6 -> births x8 -> sum45b .fin DRAW=1 -> trk45b) -> logs/Q.DONE|Q.FAIL.
- 2026-12-19 FINAL (queue DONE): chosen v1 G5. Rule NOT met (1 synT 26 / 33 %, 2 near still 4.5 % pooled, 3 recall 33 % at 0.38, 5 sim
  right 42 < E4 51); speed met (18 ms median). Tracker level: new test never says 'still' -> 0 wrong births rejected, zero change vs
  c3m3; E4 rejects 23-45 % wrong / 5-6 % right births. Tables res/t45b.fin.md, res/trk45b.md; design doc §86. ToF cache deleted
  (regenerates via tof29). Not ready for phase 2; needs per-region depth for a tighter own-motion prediction.
