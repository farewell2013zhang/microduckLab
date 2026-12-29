# T45d — OFFLINE round 4 of the "stop and look" test: SACCADE AND HOLD (head held still) + measurement fixes (design 055, 2026-12-19)

Offline only: no twin runs, no robot, no GPU, no paid jobs, no upstream repo changes, no online build; nice -n 19, <= 2 processes,
Python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. t42v frames (t34/runs/t42v_l_s{217,218,233}_frames) KEPT.
Basis: t45c/HANDOFF.md (harness, sets), t45b/HANDOFF.md (pass rule), diag46/res/diag46.md (camera not still: head tracks during the look),
design doc §84-§88. Tuning ONLY on s217 / s218; s233, vision-sim and births evaluated ONCE with the chosen setting.

## Design (grow45d.py)
Look = "saccade and hold": the head holds still for each 0.5 s hold; a quick re-centring move between holds (frames during the move are
not used). Judge only within holds.
- HOLD frames (sensor only): frame-to-frame SENSOR rotation rate < HOLDR deg/s (head encoders + IMU; a commanded hold). Hold segments =
  runs of consecutive hold frames; lags never cross a segment start.
- Candidate measurement inside a hold (camera ~still -> own-motion prediction = sensor rotation pre-warp, translation parallax negligible):
  * region tracked by masked template matching (half-res grey, zone mask, search +-SR half px per frame, coarse quarter-res first ->
    large displacement OK), chained frame to frame; region re-anchored each frame on the colour-edge outline (outline_zone at the shifted
    centre, adopted only if it overlaps the shifted zone) -> stays on the object, background pixels masked out (no tile mixing).
  * background shift at the region from DIS lag-1 tile flows OUTSIDE the dilated region and outside full-frame mover tiles, using only
    tiles consistent with the predicted (~0) own motion (|flow| < BGG), robust affine -> subtracted.
  * test per hold segment: X(t) region displacement (full px). LS X = b + v t; growth G = |v| T, z = |v| / se.
    move : G >= T0, z >= ZT, monotone (end-start along v >= MON G), residual <= PC G + PF.
    still: >= SLAG (6) frames, (|v| + 2 se) T < T0S and max |X - b| < T0S, region not at border, template textured in 2 directions,
           match score >= SCM.  else cannot tell.  Window verdict: any hold 'move' -> move; else any 'still' -> still; else cannot tell.
- Full-frame tiles: T45c Look3 / Tracks3 restricted to hold frames (lags inside the segment), whole-image fit uses only tiles consistent
  with ~0 own motion (BGG gate) -> big movers cannot take it over. COMB = look 'move' OR verified track on the candidate (as T45c).
- Windows: G5 = hold frames until 0.5 s of hold time, searched within 1.0 s from the window start; G10 = until 1.0 s of hold, within
  1.5 s (extra time = emulated re-centring). Full-frame D5 / D10 the same windows.

## Evaluation
Twin t42v s217 / s218 (TUNING) and s233 (HELD-OUT): synT 110, real moving fixations Tm, wrong cannot-tell F (54), all wrong fixations,
still points synS 150; move / still / cannot-tell; right AND wrong by depth; full-frame recall + false movers per window; ms / frame.
References on the same cases: E4, R4, T45, T45b, T45c (h4 .fin).
TWO subsets, always reported separately:
  R = REAL-STILL windows: diag46 camera truth < 1 mm and < 0.5 deg over the 0.5 s window (synT 43 / 110, synS 68 / 150; other classes
      by the same diag46 cam numbers) = direct test of the hold condition (real frames, camera really still).
  E = ALL windows with the hold EMULATED: only the sub-windows where the sensor rotation rate was low are used (the head happened to be
      still); windows without such frames -> 'none' (counted as not ok). No re-rendering possible -> E is an approximation.
vision-sim held-out standing frames (sim45b rows) and tracker level vs c3m3 on standing births (twin_new, twin_old, sim): E only
(hold emulated from the sensor rotation), + ceiling stop-for-every-birth (as T45c).
Sensor pose = main result. Tuning grid small (variants.txt), selection rule of t45b select45b on tuning seeds (E, all windows).

## PASS RULE (written 2026-12-19 BEFORE any result; identical to T45b / T45c), applied to R and to E separately
With the chosen setting / window, on held-out s233 AND pooled s217+218+233 (sensor pose):
1. synthetic movers: ok (move) >= 70 % AND still <= 5 %.
2. wrong candidates (54 cannot-tell) AND still colour-edge points (150): 'move' <= 3 % each, also in the < 0.6 m bin.
3. full-frame recall >= 80 % of target-visible-moving windows at <= 0.2 false movers per window.
4. <= 30 ms per frame at half res (M1 Python, 1 thread).
5. vision-sim held-out standing frames: right-lock 'move' share not lower than E4 AND wrong-lock 'move' share not higher than E4.
All met -> ready for phase 2 (online). 1-3 + 5 met, 4 not -> ready pending Rust speed. Otherwise not ready.
R passes (or is close) -> propose (not run) a scripted-look twin recording so the whole design can be tested on real hold frames.
Small subsets (held-out R has ~15 synT) -> also give counts, not only %.

## Files
grow45d.py (library + twin runner), win45d.py, sim45d.py, births45d_run.py, sum45d.py, select45d.py, draw45d.py, trk45d.py,
qgrid.sh, q45d.sh (final queue -> logs/Q.DONE | logs/Q.FAIL), variants.txt, res/, draw/, out/.

## Status
- 2026-12-19: plan + rule written (this file) before any code / result.
- 2026-12-19 (agent 1) dev on tuning seeds s217/s218 only (out/*.d*.jsonl, delete freely). Findings that shaped grow45d.py:
  * synthetic movers are UNTEXTURED: the outline zone interior has std ~0 -> template = zone dilated MD 7 (outline edge ring included);
    tiny / uniform start zones grown as a disk until textured (ZR 7 .. ZRM 60 half px). Near/fast targets: SR 28 half px / frame, coarse
    quarter-res search then +-3 refine.
  * edge-only templates slide along the edge (aperture): ratio < TXP 0.15 -> only the normal component of the TOTAL own motion
    (chain + anchor - background) is measured; zone shift / velocity use the projected step. Weak motion prior LAMB 0.002 px^-2,
    near-max ties (NEAR 0.02) -> nearest to the prediction.
  * the emulated SENSOR rotation drifts a few px over a hold (gyro noise, incl. roll): background shift since the hold start (one DIS of
    the rotation-warped hold-start frame) fitted as a pan/tilt/roll field (BGA 2) cancels it (still point c47: hs +4.8 px, bg -4.7 px).
  * long-lag anchor (ANCH 2): hold-start template matched near the chained position when NCC >= 0.8 -> no chain drift.
  * border flag = region within 1 px of the image border (not the search window).
  * VETO 1: a verified full-frame track on the candidate does not override a direct 'still' of the region test.
  dev numbers (tuning, d12 ~ current defaults): R synT ok 73 %, still 0, still points move 11 % (mostly full-frame tile false movers);
  E synT ok 57 % ('none' = no hold in the window counts as not ok), still points move 6 %.
- 2026-12-19: final queue q45d.sh started (qgrid 8 variants -> select45d -> fin s217/218/233 -> sim45d x6 -> births x8 -> sum45d R/E
  -> trk45d) -> logs/Q.DONE | Q.FAIL.
- 2026-12-19 FINAL (queue DONE): chosen a1 (HT0 3) G5. Rule NOT met.
  R (real-still, pooled / held-out): synT ok 67.4 / 68.8 % (29/43, 11/16), still 4.7 / 6.2 %; still points move 7.4 / 6.5 % (5/68, 2/31);
  wrong fixations: none of them real-still; recall 50 % at 0.6 false / window; 27 ms. G10: synT 74 / 78 %, still 0, still pts move 13 %.
  E (emulated, pooled): synT 53.6 % (still 6.4, none 14 %), wrong move 1.9, still points move 4.7 (near 3.0), recall 50 % at 0.6.
  sim: right 42.8 vs E4 51.3, wrong 39.6 vs E4 22.6 (fails). births: wrong rejected 4 / 12 % (twin_new / old). §89.
  Tables res/t45d.finR.md, res/t45d.finE.md, res/trk45d.md, res/rule_*.txt, res/select.txt. Pictures draw/ (104).
- Twin recording proposal (NOT run): vision-rs dev vnav-twin/src/follow.rs: in the stand-still look (head_cmd near l.2101-2145) add
  LOOKHOLD: freeze head_cmd for 0.5 s; if the candidate's predicted image position leaves the central 60 %, one re-centring move at the
  step limit, frames flagged 'move', then hold again; trunk vx = vyaw = 0 for the whole look. Sidecar frame log: add head.hold (0/1) and
  look id to the per-frame json (follow.rs l.1471). Record 3 twin runs (s217/s218 tuning + 1 new held-out seed), scripted looks at every
  standing birth; then seg44/pose45/diag45-style case extraction and rerun grow45d with hold = logged flag. Cost ~7-9 h (code 2-3 h,
  recording ~1.5 h wall, extraction 2 h, evaluation 1-2 h), CPU only.
