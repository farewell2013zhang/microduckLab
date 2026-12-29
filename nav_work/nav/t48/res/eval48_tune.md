# t48 evaluation, set tune (t42v_l_s217 + t42v_l_s218); frozen detector seg48/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'PS': {'OKN': 0}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 609, chunk range 510-843 (n chunks 87, frames 12989)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 16 (33 %) |
| synT: case point covered by a mover region | 49 | 29 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 0 / 1 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 2 (33 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 62 | 21 (34 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/14 / 7/13 / 8/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/18 / 8/15 / 13/28 / 0/1 |
| synT found, s233 only | 0 | 0 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 18 (37 %) |
| synT: case point covered by a mover region | 49 | 31 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 0 / 1 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 2 (33 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 50 | 24 (48 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/14 / 7/13 / 9/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/12 / 8/15 / 15/22 / 0/1 |
| synT found, s233 only | 0 | 0 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=261: median / p10 / min | 0.804 / 0.344 / 0.123 |
| same, misses counted as IoU 0 (n=752): median / p10 | 0.000 / 0.000 |
| frames with a region on a truly still target (speed < 0.05) | 1/270 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 54 / 18 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=2): median / p10 / p90 / within +-3 | 0 / 0 / 0 / 100 % |
| end error (truth last - detected last hit, frames; real stops, n=1): median / p90 | 10 / 10 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/261 (0.0 %), segments with any miss 0/18 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 261/752 (34.7 %) |
| flags before the onset (still target, 15 frames before the segment) | 1 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 328/329 | 99.7 % |
| 1b. no region on a truly still target (frames) | 269/270 | 99.6 % |
| 2. every visible moving segment found | 18/54 | 33.3 % |
| 3. start within <= 3 frames of the truth onset | 2/2 | 100.0 % |
| 4. at most 2 frames missed at the stop/end | 14/18 | 77.8 % |
| 5. 0 misses on middle frames (segments) | 18/18 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## worst 3 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled)

1. t42v_l_s217 object 0 (chunk 2736-2834): 5 false frames, t 180.84-181.08 s (frames 2796-2800), drawn t 180.84 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/tune_false1_t42v_l_s217_f2796_t180.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vtune_false1_t42v_l_s217_f2796.mp4 (h264,avc1,15/1,38; decode ok)

## worst 3 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit)

1. t42v_l_s217 t 249.78-250.92 s (frames 3945-3964, 20 frames, mask 33472 px, speed 0.55 m/s), drawn t 250.32 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/tune_miss1_t42v_l_s217_f3954_t250.3.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vtune_miss1_t42v_l_s217_f3954.mp4 (h264,avc1,15/1,52; decode ok)
2. t42v_l_s217 t 33.00-34.02 s (frames 332-349, 18 frames, mask 6288 px, speed 0.21 m/s), drawn t 33.48 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/tune_miss2_t42v_l_s217_f340_t33.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vtune_miss2_t42v_l_s217_f340.mp4 (h264,avc1,15/1,51; decode ok)
3. t42v_l_s217 t 451.08-452.10 s (frames 7299-7316, 18 frames, mask 21533 px, speed 1.10 m/s), drawn t 451.56 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/tune_miss3_t42v_l_s217_f7307_t451.6.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t48/draw/eval/vtune_miss3_t42v_l_s217_f7307.mp4 (h264,avc1,15/1,51; decode ok)
