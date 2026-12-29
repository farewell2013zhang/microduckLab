# T41 offline labeller, part 1: slow / still camera, classical cues only (no neural network)

Written BEFORE any result (2026-12-17). User decision 2026-12-17: offline labeller first; no Be7f / SAM2 / RAFT / depth net.

## Data
- Tuning (method may be tuned here only): twin NEW set t9n{b,f1,f2,f12}_l_s{37,39,42}: frames t9/runs/TAG_frames (links to t39/runs),
  truth t38/truth/TAG.truth38.npz (v19 + T38 close-range fix + logged mover yaw), mask = t38/truth38.truth_v38(bgr, Z, i).
- Check (never tuned on): twin OLD set t9{b,f1,f2,f12}_l_s{37,39,42} (t38/truth/*.truth38.npz); vision-sim held-out domains of
  t31/sim31.py (simrec, simreal, photo, style, t13c) and t34 long (60 s) sequences, setting S (sensor-model steps).
- Sensors used by the labeller: camera steps from the SENSOR pose (twin t19/res/rs_TAG.npz Rr_cv / Cr = FK with encoder / gyro / delay
  errors; sim setting S rel / stp). Truth pose is never used by the labeller.

## Turn bands (scope)
Turn rate = sensor camera rotation, deg/s, 5-frame mean (as t40/slow40.py but from the sensor pose). Band A: < 30 deg/s; band B: < 60 deg/s.
Frames >= 60 deg/s: label "not handled" (out of scope; not scored). Both bands reported.

## Label per frame (output t41/out/TAG.lab.npz)
- `state`: 0 none (no mover in view), 1 moving, 2 stopped (a region seen moving before and/or after, identical appearance at the same
  place in between), 3 cannot-tell (to human review), 4 not handled (fast turn).
- `mask`: mover mask (one connected region, the one target of the frame) for state 1/2, stored as RLE/bbox + half-res mask.
- Static regions that were never seen moving are never labelled.

## Truth per frame (twin)
- truth-unknown: inview & (amb or unk38) -> frame excluded from all metrics.
- visible target: vis = inview & npx_v >= 40 & not unknown (as rescore38). Moving = truth speed > 0.1 m/s.
- eligible k3 = visible & (moving or still < 3 s); fair fk = k3 & visible-moving >= 15 of the last 45 frames (t36/fair36.masks).
- also report "stopped-any": visible & still >= 3 s (labeller may label them; correct, but not required).

## Metrics (slow frames of each band, scored frames only)
1. Object-level precision: labelled frames = state 1/2. A label is RIGHT if (point rule, same as c3m3 'on') its anchor point (the label pixel
   nearest to its mask centroid) lies within 25 px (full res) of a truth pixel and within truth bbox +-60 px; also reported (mask rule):
   >= 50 % of label pixels inside the truth mask dilated by 8 px. WRONG = labelled and not right. **wrong % = wrong / labelled frames;
   goal < 5 %.** Pooled over recordings + per-recording mean.
2. Recall: right-labelled / eligible frames, for k3 and fk (and moving-only, stopped < 3 s).
3. Pixel IoU (full res, label mask vs truth mask): mean over right-labelled frames, and mean over eligible frames (0 when missed).
4. cannot-tell share: state 3 / scored slow frames (and share of eligible frames that are cannot-tell).
5. Seconds per frame (wall clock, Mac M1, single process) of the labeller.
- Baseline (a): online c3m3 (t28/sc/frames_TAG_rp_c3c_v38.npz: trk = labelled, on = right) on the same frames.
- Sim: mover pixels = target + rival (sim31.truth mv); a label is right if it is on any mover (point rule / mask rule as above with the
  sim mv mask); unk frames excluded; eligible as twin (fps-scaled windows). c3m3 from t31/sc, t34 sc rows of the same sequences (setting S).

## Rules
- Variants are tried on the tuning set only; the final variant is chosen on tuning by: lowest wrong % at band A with k3 recall not lower than
  the best variant's recall - 10 points; then run once on the check sets (twin old 12, sim) without changes.
- No neural network anywhere in the labeller. No twin runs. At most one heavy CPU job.

## State / log
(filled below as work goes)
- 2026-12-17: variants v1..v6 on 3 tuning recs (README.md iteration log); v6 chosen by the rule. Final queue q41.sh running
  (tuning 12 -> res/tab_v6_tune.txt, old 12 -> res/tab_v6_old.txt, sim -> res/tab_v6_sim.txt; marker logs/q41.DONE / FAIL).
  Remaining after the queue: failure pictures (eval draws 6 wrong frames per rec into draw/v6, draw/v6old, draw/v6_sim), 1-2 clips
  (clip41.py), design doc section 78, one memory line in status-2026-12-06.md, final report.
- 2026-12-17 DONE: queue finished, tables in res/, §78 written, memory line added, clips in vid/. Next ideas: (1) end holds when the held region's surroundings change / when the target's track continues elsewhere; (2) reject parallax slivers via ToF depth or epipolar flow; (3) use ARR/DEP body evidence joined to fg fringes for textureless big boxes; (4) stops after fast turns need motion evidence from the fast span (part 2).
