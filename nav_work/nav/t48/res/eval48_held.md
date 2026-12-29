# t48 evaluation, set held (t42v_l_s233); frozen detector seg48/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'PS': {'OKN': 0}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 699, chunk range 540-941 (n chunks 43, frames 6241)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 27 (44 %) |
| synT: case point covered by a mover region | 61 | 39 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 1 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 67 | 30 (45 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/7 / 7/15 / 15/26 / 5/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/5 / 8/16 / 17/30 / 5/16 |
| synT found, s233 only | 61 | 44 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 28 (46 %) |
| synT: case point covered by a mover region | 61 | 41 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 1 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 65 | 34 (52 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/7 / 7/15 / 15/26 / 6/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/4 / 8/16 / 19/30 / 7/15 |
| synT found, s233 only | 61 | 46 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=430: median / p10 / min | 0.767 / 0.370 / 0.124 |
| same, misses counted as IoU 0 (n=1016): median / p10 | 0.000 / 0.000 |
| frames with a region on a truly still target (speed < 0.05) | 2/137 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 56 / 28 |
| end error (truth last - detected last hit, frames; real stops, n=3): median / p90 | 0 / 0 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/426 (0.0 %), segments with any miss 0/28 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 430/1016 (42.3 %) |
| flags before the onset (still target, 15 frames before the segment) | 2 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 97/97 | 100.0 % |
| 1b. no region on a truly still target (frames) | 135/137 | 98.5 % |
| 2. every visible moving segment found | 28/56 | 50.0 % |
| 4. at most 2 frames missed at the stop/end | 24/28 | 85.7 % |
| 5. 0 misses on middle frames (segments) | 28/28 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled)


## worst 5 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit)

1. t42v_l_s233 t 132.30-134.40 s (frames 1984-2019, 36 frames, mask 49977 px, speed 0.25 m/s), drawn t 133.32 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/held_miss1_t42v_l_s233_f2001_t133.3.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vheld_miss1_t42v_l_s233_f2001.mp4 (h264,avc1,15/1,69; decode ok)
2. t42v_l_s233 t 547.92-549.78 s (frames 8911-8942, 32 frames, mask 5535 px, speed 0.35 m/s), drawn t 548.82 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/held_miss2_t42v_l_s233_f8926_t548.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vheld_miss2_t42v_l_s233_f8926.mp4 (h264,avc1,15/1,65; decode ok)
3. t42v_l_s233 t 151.80-153.12 s (frames 2309-2331, 23 frames, mask 2999 px, speed 0.44 m/s), drawn t 152.46 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/held_miss3_t42v_l_s233_f2320_t152.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vheld_miss3_t42v_l_s233_f2320.mp4 (h264,avc1,15/1,56; decode ok)
4. t42v_l_s233 t 595.80-596.94 s (frames 9709-9728, 20 frames, mask 741 px, speed 0.34 m/s), drawn t 596.34 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/held_miss4_t42v_l_s233_f9718_t596.3.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vheld_miss4_t42v_l_s233_f9718.mp4 (h264,avc1,15/1,53; decode ok)
5. t42v_l_s233 t 134.52-135.54 s (frames 2021-2038, 18 frames, mask 16879 px, speed 0.35 m/s), drawn t 135.00 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/held_miss5_t42v_l_s233_f2029_t135.0.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vheld_miss5_t42v_l_s233_f2029.mp4 (h264,avc1,15/1,51; decode ok)
