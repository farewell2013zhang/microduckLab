# t49 evaluation, set tune (t42v_l_s217 + t42v_l_s218); frozen detector seg49/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 755, chunk range 612-996 (n chunks 87, frames 12989)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 26 (53 %) |
| synT: case point covered by a mover region | 49 | 45 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 0 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 62 | 34 (55 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 3/14 / 10/13 / 12/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 4/18 / 12/15 / 17/28 / 1/1 |
| synT found, s233 only | 0 | 0 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 30 (61 %) |
| synT: case point covered by a mover region | 49 | 51 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 0 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 50 | 37 (74 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.01 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 4/14 / 11/13 / 14/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 5/12 / 13/15 / 18/22 / 1/1 |
| synT found, s233 only | 0 | 0 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=350: median / p10 / min | 0.806 / 0.400 / 0.123 |
| same, misses counted as IoU 0 (n=752): median / p10 | 0.000 / 0.000 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 8/270 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 54 / 30 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=2): median / p10 / p90 / within +-3 | 0 / 0 / 0 / 100 % |
| end error (truth last - detected last hit, frames; real stops, n=6): median / p90 | 1 / 4 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 1/351 (0.3 %), segments with any miss 1/30 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 350/752 (46.5 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 12 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 328/329 | 99.7 % |
| 1b. no wrong still-target flag (rule 5) (frames) | 262/270 | 97.0 % |
| 2. every visible moving segment found | 30/54 | 55.6 % |
| 3. start within <= 3 frames of the truth onset | 2/2 | 100.0 % |
| 4. at most 2 frames missed at the stop/end | 23/30 | 76.7 % |
| 5. 0 misses on middle frames (segments) | 29/30 | 96.7 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## all still-target flags (clusters, up to 5; video 1 s before .. 1 s after)

1. t42v_l_s218 t 538.50-538.92 s (frames 8753-8760, 8 frames): /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/tune_still1_t42v_l_s218_f8757.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vtune_still1_t42v_l_s218_f8757.mp4 (h264,avc1,15/1,41; decode ok)

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled)

1. t42v_l_s217 object 1 (chunk 7405-7632): 10 false frames, t 459.90-460.44 s (frames 7446-7455), drawn t 460.38 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/tune_false1_t42v_l_s217_f7454_t460.4.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vtune_false1_t42v_l_s217_f7454.mp4 (h264,avc1,15/1,43; decode ok)
2. t42v_l_s217 object 0 (chunk 6432-6516): 8 false frames, t 401.64-402.06 s (frames 6475-6482), drawn t 401.82 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/tune_false2_t42v_l_s217_f6478_t401.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vtune_false2_t42v_l_s217_f6478.mp4 (h264,avc1,15/1,41; decode ok)

## worst 3 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit)

1. t42v_l_s217 t 538.80-539.82 s (frames 8761-8778, 18 frames, mask 16489 px, speed 0.72 m/s), drawn t 539.28 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/tune_miss1_t42v_l_s217_f8769_t539.3.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vtune_miss1_t42v_l_s217_f8769.mp4 (h264,avc1,15/1,51; decode ok)
2. t42v_l_s218 t 311.16-312.18 s (frames 4964-4981, 18 frames, mask 13562 px, speed 1.04 m/s), drawn t 311.64 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/tune_miss2_t42v_l_s218_f4972_t311.6.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vtune_miss2_t42v_l_s218_f4972.mp4 (h264,avc1,15/1,51; decode ok)
3. t42v_l_s218 t 527.10-528.12 s (frames 8563-8580, 18 frames, mask 7022 px, speed 0.58 m/s), drawn t 527.58 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/tune_miss3_t42v_l_s218_f8571_t527.6.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/eval/vtune_miss3_t42v_l_s218_f8571.mp4 (h264,avc1,15/1,51; decode ok)
