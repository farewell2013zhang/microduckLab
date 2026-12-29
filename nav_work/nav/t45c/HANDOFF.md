# T45c — third OFFLINE round of the "stop and look" test: DEPTH-FREE static-object test (design 055, 2026-12-19, user approved)

Offline only: no twin runs, no robot, no GPU, no paid jobs, no upstream repo changes, nice -n 19, <= 2 processes,
Python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. t42v frames (t34/runs/t42v_l_s{217,218,233}_frames) KEPT.
Basis: t45b/HANDOFF.md (harness, sets, rule), design doc §84-§86. Code: t45b grow45b.py / win45b / test45b / sim45b / births45b_run /
trk45b / sum45b / select45b / draw45b reused (imported or copied with t45c paths); birth lists from t45b/out (births_SET, recs_SET).

## Why T45b failed (§86)
Depth unknown (0.1 m ..) -> own-motion allowance 5-40 px -> safe but blind (synT ok 26 %, never 'still'; tracker level = c3m3).

## Core idea (user 2026-12-19)
A static point's image motion is fully determined by the camera motion; depth only scales it.
1. Direction: after rotation compensation (sensor rotation + whole-image fit), a static point moves along its epipolar line (radial from
   the FOE of the camera translation); depth changes only the magnitude. Off-epipolar motion = own motion.
2. Rhythm: static displacement over time = camera translation history (sway oscillation, settling drift) x ONE constant per region
   (inverse depth). Fit that constant over all lags / frames of the window; static = small residual; mover = residual that keeps growing
   in one direction beyond what the best constant explains. Sway helps: still things sway in sync with the camera, movers do not.
3. ToF / floor only an optional prior on the constant, not required.
4. Ambiguous only when the object moves along the epipolar direction in sync with the camera translation -> cannot tell.
5. Verdicts move / still / cannot tell; 'still' must be reachable. Unknown is not evidence.

## Design (grow45c.py)
Per standing frame k and lag L (as T45b): past frame pre-warped by the SENSOR rotation, DIS half-res flow, 8 px tile flows.
- Camera translation t_L = R_k^T (C_k - C_{k-L}) from the noisy SENSOR pose (twin: emulated realstep19 Ce + AR(1) 0.7 mm tau 0.5 s, seeded,
  as T45b; sim: step-S chain); truth pose (TRUEC=1) run as the upper bound. Parallax direction per pixel p_L(x) = -f (t_x - x t_z, t_y - y t_z)
  (+ zoom Rr t_z for a region): a still point moves by rho p_L, rho = 1/depth unknown.
- Whole-image fit, depth-free: per lag an affine A_L (IRLS, mover tiles of the previous frame excluded) and per tile ONE rho_i over all lags
  and frames (alternating least squares; rho_i kept per image tile with exponential forgetting across frames). No depth interval, no ZNEAR.
  (Gauge: a common shift of all rho_i is absorbed by the affine; residual tests are gauge-invariant, so rho is NOT clipped to >= 0.)
- Region test epi_decide (candidate region and verified tile tracks): pairs (t_j, t_i, D = displacement after rotation + affine,
  p = parallax per unit rho) -> least-squares trajectories X(t) (region) and Pc(t) (unit-rho parallax track) as in t45 traj_decide;
  then ONE joint fit X(t) = b + rho Pc(t) + v t (translation + zoom channels share rho), weak prior rho ~ N(0, RHOSD^2).
  Covariance of v from the residual scatter (dof = 3J - 7) -> se of v along its worst direction (the epipolar ambiguity, Pc parallel
  to t, makes se large -> cannot tell automatically). Pose-noise allowance a = TNK f sigma_e(T) (|rho| + 2 se_rho)
  (sigma_e = AR(1) drift over T + TNS |dC|).
    move : |v| T >= max(T0, a) and Mahalanobis |v| / se >= ZT and fit residual <= PC |v| T + PF;
    still: J >= SLAG, region not at the border, edges in 2 directions, residual <= PF + RS0, and (|v| + 2 se_max) T < max(T0S, a)
           for translation and zoom;  else cannot tell.
- Full-frame tiles (main detector): per tile the same joint model over its lags in the frame plus decayed sums of past frames
  (d_L = rho p_L + v tau_L), mover tile = v significant (Mahalanobis >= TZT) and |v| tau_max beyond max(TT0, allowance), seen in >= 2 lags'
  direction; tile components tracked across frames (T45b Tracks), mover tiles excluded from the whole-image fit; track VERIFIED when
  epi_decide on its accumulated pairs says 'move' with >= FVER frames.
- Candidate: colour-edge outline region (T45b outline_zone; lock mask for births / sim), followed by the lag-1 flow. OWN = epi_decide on the
  candidate's colour-edge normal-flow pairs (T45b region_abs: absolute, minus the affine); TILE = verified track on the candidate;
  COMB = 'ok' if TILE or OWN 'ok'; 'rej' if OWN 'rej' and no verified track on it; else cannot tell.
- Noise study: on tuning seeds only, AR noise 0 / 0.7 / 1.4 mm and truth pose -> effect on rho, residual and verdict rates.

## Evaluation (identical to T45b)
Twin t42v s217 / s218 (TUNING) and s233 (HELD-OUT): synT (110), real moving fixations Tm (7), wrong cannot-tell F (54), all wrong
fixations (87), still colour-edge points synS (150); move / still / cannot-tell; right AND wrong by depth (<0.6, 0.6-1.5, 1.5-3, >3 m);
full-frame recall + false movers per window 0.5 / 1.0 s; ms / frame half res. References on the same cases: E4, R4, T45 g2, T45b v1.
vision-sim held-out standing lock frames (same rows as sim45b), new vs E4 / R4 / T45b. Tracker level vs c3m3 on standing c3m3 births
(twin_new, twin_old, sim domains): wrong births rejected, right rejected / delayed (cannot tell), fk and AW/trk change, ceilings
(standing-only perfect test; robot stops for every birth). Sensor pose = main result; truth pose = upper bound (twin look level).
Tuning ONLY on s217 / s218 (small grid variants.txt, selection rule of t45b select45b: max synT ok subject to synT still <= 5 %,
wrong cannot-tell 'move' <= 3 %, still points 'move' <= 3 % also < 0.6 m; else least excess); s233 + sim + births evaluated ONCE.

## PASS RULE (written 2026-12-19 BEFORE any result; identical to T45b)
With the chosen setting / window, on held-out s233 AND pooled s217+218+233 (sensor pose):
1. synthetic movers: ok (move) >= 70 % AND still <= 5 %.
2. wrong candidates (54 cannot-tell) AND still colour-edge points (150): 'move' <= 3 % each, also in the < 0.6 m bin.
3. full-frame recall >= 80 % of target-visible-moving windows at <= 0.2 false movers per window.
4. <= 30 ms per frame at half res (M1 Python, 1 thread).
5. vision-sim held-out standing frames: right-lock 'move' share not lower than E4 AND wrong-lock 'move' share not higher than E4.
All met -> ready for phase 2 (online). 1-3 + 5 met, 4 not -> ready pending Rust speed. Otherwise not ready.
Reported in addition (not part of the rule, it is the purpose of 'still'): tracker level wrong births rejected vs right births rejected,
and the still share on wrong candidates / still points (T45b: 0 %; E4: 35 / 45 %).

## Files
grow45c.py (library + twin case runner), win45c.py, sim45c.py, births45c_run.py, sum45c.py, select45c.py, draw45c.py, trk45c.py,
qgrid.sh (tuning grid), q45c.sh (final queue -> logs/Q.DONE | Q.FAIL), variants.txt, res/, draw/, out/.

## Status
- 2026-12-19: plan + rule written (this file) before any code / result.
- 2026-12-19 (agent 1): grow45c.py written. Dev findings on tuning seeds s217+s218 only:
  * region_abs (colour-edge normal flow, full res for small zones) gives spurious 3-25 px growth on still points while the camera moves
    only 1-3 mm (unit-rho parallax track Pn 0.3-1.5 px) -> measurement error, not parallax; candidate measurement switched to OWNM 2 =
    median of the half-res tile residuals over the zone's tiles (synS 'move' 26 -> 3 %, 'still' 12 -> 41 %).
  * many false tile movers sat at the image border (rotation pre-warp with border replicate) -> BVAL: tiles whose warped past frame
    (longest lag) leaves the image are untested; move also needs fit residual <= RMV At + PF.
  * grid (variants.txt d/e/f dev, g1-g8, h1-h4) -> select45c.py: chosen h4 G5 (OWNM 2, FVER 4, TA0 3, BVAL 1, TDEC 0.8, RS0 0.8):
    tuning synT ok 47 %, still 0 %, wrong cannot-tell move 0 %, still points move 3 % (< 0.6 m 1.7 %), recall 40 % at 0.34 false/window.
    res/chosen.txt. ToF prior NOT used (gauge: a common rho shift is absorbed by the affine; floor depth only seeds rho).
  * final queue q45c.sh started (fin / tru s217-233, noise n0 / n2 tuning, sim45c x6, births45c_run x8, sum45c DRAW, noise45c, trk45c).
- 2026-12-19 FINAL (queue DONE 01:24): chosen h4 G5. Rule NOT met: 1 synT 55 / 62 % ok, still 6.4 / 11.5 %; 2 still points move 4.0 / 6.0 %
  (> 3), wrong 0 %, near 1.5 / 0 %; 3 recall 46 % at 0.44; 4 met 13 ms; 5 right 52.1 vs E4 51.3 met, wrong 24.3 vs 22.6 not met.
  'still' now reachable: still points 49 %, wrong cannot-tell 20 %, tracker-level wrong births rejected 30 / 53 / 48 % (twin_new / old /
  sim long) at 6-8 % right. Truth pose is worse than the noisy sensor pose (drift-only translation confounds rho and v). Design doc §87.
  Tables res/t45c.fin.md, res/trk45c.md, res/noise45c.md. dev outputs out/*.{d,e,f,g,h}*.jsonl kept small (delete freely).
