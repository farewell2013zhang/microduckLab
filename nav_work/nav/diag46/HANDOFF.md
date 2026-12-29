# diag46 — why T45c misses synthetic movers while the robot stands (design 055, offline diagnosis, 2026-12-19)

Offline only: no twin/robot/GPU/paid, no upstream changes, nice -n 19, <= 2 processes, vision-sim venv python, t42v frames KEPT.
Question (user): standing trunk moves only ~0.24 mm / 0.5 s, yet T45c (t45c, §87) confirms only ~55 % of synT windows (truth pose
35-44 % ok, 26 % still on held-out). Why, per window, for 110 synT + 150 synS (diag45 cases, t45c chosen h4 G5 0.5 s)?

## Plan / files
- run46.py TAG [tru]: per synT / synS case, same window as t45c (ws, frames, allowed), chosen h4 params:
  1. camera truth: FK spline pose (render44 reads, -6 ms) per window frame: rotation / translation change and max over 0.5 / 1.0 s,
     line residual, head-frozen camera (head joints qpos 12..15 held at ws) -> head vs trunk share, head joint range, time since stop /
     since last turn > 20 deg/s, allowed frames.
  2. target truth (synT): seg44 masks (centroid, equivalent radius, visible fraction npx/hull, border), 3D box centre own image motion
     (projected with the END camera) + own zoom (outline px), camera-induced parallax at target depth, angle own vs epipolar p,
     target-pure tiles (16 px coverage >= .5). synS: depth45 depth at the point -> expected camera-induced parallax (truth / sensor error).
  3. rerun of the t45c case (reproduces .fin / .tru) + ORACLE regions: ORA = truth-mask tiles (coverage >= .5, tested),
     ORU = same without the 'tested' (edge) requirement -> epi_decide; per frame zone purity (zone tiles on target).
  -> out/TAG.d46{,tru}.jsonl
- sum46.py -> res/diag46.md (classes a/b/c/d, stats); draw46.py -> draw/.  queue q46.sh -> logs/Q.DONE | Q.FAIL.

## Status
- 2026-12-19: plan written, building run46.py.
- 2026-12-19 DONE: q46.sh + q46b.sh (base rerun with vis fix, truth pose, ALLOWALL variant) -> out/*.d46{,.tru,.aa}.jsonl (0 verdict diffs
  vs t45c .fin/.tru); sum46.py -> res/diag46.md (+ conclusion block appended by hand) + res/win46.tsv; draw46.py -> draw/ (12);
  design doc §88. Result: camera not still (head moves: 1.2 mm / 1.1 deg median, 43/110 still), target motion large (44 px median),
  failed synT a 21 / b 3 / c 25 (sensor); peering not needed; fix = hold head still during the look + fix measurement (near/large targets,
  region on target, tile dilution). Finished.
