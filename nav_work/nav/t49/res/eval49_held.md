# t49 evaluation, set held (t42v_l_s233); frozen detector seg49/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 880, chunk range 705-1149 (n chunks 43, frames 6241)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 33 (54 %) |
| synT: case point covered by a mover region | 61 | 48 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 1 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 67 | 38 (57 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.02 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 11/15 / 18/26 / 3/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/5 / 12/16 / 21/30 / 4/16 |
| synT found, s233 only | 61 | 54 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 38 (62 %) |
| synT: case point covered by a mover region | 61 | 54 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 0 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 65 | 45 (69 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.02 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 11/15 / 20/26 / 6/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/4 / 12/16 / 25/30 / 6/15 |
| synT found, s233 only | 61 | 62 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=508: median / p10 / min | 0.869 / 0.276 / 0.000 |
| same, misses counted as IoU 0 (n=1016): median / p10 | 0.000 / 0.000 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/137 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 56 / 40 |
| end error (truth last - detected last hit, frames; real stops, n=2): median / p90 | 2 / 4 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 9/514 (1.8 %), segments with any miss 1/40 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 508/1016 (50.0 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 0 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 97/97 | 100.0 % |
| 1b. no wrong still-target flag (rule 5) (frames) | 137/137 | 100.0 % |
| 2. every visible moving segment found | 40/56 | 71.4 % |
| 4. at most 2 frames missed at the stop/end | 27/40 | 67.5 % |
| 5. 0 misses on middle frames (segments) | 39/40 | 97.5 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## all still-target flags (clusters, up to 5; video 1 s before .. 1 s after)


## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled)

1. t42v_l_s233 object 0 (chunk 2144-2394): 23 false frames, t 151.80-153.96 s (frames 2309-2345), drawn t 152.52 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/held_false1_t42v_l_s233_f2321_t152.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vheld_false1_t42v_l_s233_f2321.mp4 (h264,avc1,15/1,70; decode ok)

## worst 5 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit)

1. t42v_l_s233 t 132.30-133.92 s (frames 1984-2011, 28 frames, mask 66913 px, speed 0.24 m/s), drawn t 133.08 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/held_miss1_t42v_l_s233_f1997_t133.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vheld_miss1_t42v_l_s233_f1997.mp4 (h264,avc1,15/1,61; decode ok)
2. t42v_l_s233 t 547.92-549.54 s (frames 8911-8938, 28 frames, mask 5318 px, speed 0.54 m/s), drawn t 548.70 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/held_miss2_t42v_l_s233_f8924_t548.7.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vheld_miss2_t42v_l_s233_f8924.mp4 (h264,avc1,15/1,61; decode ok)
3. t42v_l_s233 t 138.60-139.62 s (frames 2089-2106, 18 frames, mask 2099 px, speed 0.36 m/s), drawn t 139.08 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/held_miss3_t42v_l_s233_f2097_t139.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vheld_miss3_t42v_l_s233_f2097.mp4 (h264,avc1,15/1,51; decode ok)
4. t42v_l_s233 t 297.72-298.74 s (frames 4741-4758, 18 frames, mask 2283 px, speed 1.10 m/s), drawn t 298.20 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/held_miss4_t42v_l_s233_f4749_t298.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vheld_miss4_t42v_l_s233_f4749.mp4 (h264,avc1,15/1,51; decode ok)
5. t42v_l_s233 t 433.38-434.40 s (frames 7002-7019, 18 frames, mask 2058 px, speed 0.66 m/s), drawn t 433.86 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/held_miss5_t42v_l_s233_f7010_t433.9.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vheld_miss5_t42v_l_s233_f7010.mp4 (h264,avc1,15/1,51; decode ok)
