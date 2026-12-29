# Iteration 017c: aim ahead, score the final outline

Held-out seeds 300-301. good 68.8 -> 65.4. no target in view 7.5 -> 4.9; background added 1.9 -> 0.6;
on shadow 1.5 -> 0.4; wrong place 2.4 -> 5.4; part of object 0.9 -> 4.7. Median gaze error at speed
fell from 5-7 deg to about 2.
wood_circle s300 134 -> 0 good frames, tile_fast s301 26 -> 1, walker_on_tile s300 78 -> 28;
wood_fast s301 81 -> 137, stop_and_go s301 147 -> 171.

## Why
Final outline scoring compares with memory, and memory had been learned from partial colour
outlines, so whole outlines scored worse and were refused. The test was right in form, wrong in
what it compared with. Part-of-object rose accordingly. Scoring turned off until memory is built
from whole outlines (outline_slack 1.0).

tile_fast s300: tracked a thing 60-95 deg off for 6 s at score 0.98. High score means like memory,
not right. Nothing in the loop asks whether the target is a moving body.
Frames near the target leave view at 0.58 m/s partly because of a slow start: 1.67 s to first lock.
