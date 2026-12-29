# T47 outputs rescored with T51 scorer, set held (t42v_l_s233); T47 frozen detector (t47/seg47), saved pkl; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 634, chunk range 566-717 (n chunks 43, frames 6241)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 22 (36 %) |
| synT: case point covered by a mover region | 61 | 33 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 0 / 0 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 67 | 25 (37 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/7 / 4/15 / 13/26 / 5/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/5 / 5/16 / 15/30 / 5/16 |
| synT found, s233 only | 61 | 36 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 23 (38 %) |
| synT: case point covered by a mover region | 61 | 34 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 0 / 0 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 65 | 28 (43 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/7 / 4/15 / 13/26 / 6/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/4 / 5/16 / 16/30 / 7/15 |
| synT found, s233 only | 61 | 38 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=319: median / p10 / min | 0.693 / 0.379 / 0.195 |
| same, misses counted as IoU 0 (n=1016): median / p10 | 0.000 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 0/26 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/137 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 56 / 23 |
| end error (truth last - detected last hit, frames; real stops, n=1): median / p90 | 0 / 0 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/319 (0.0 %), segments with any miss 0/23 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 319/1016 (31.4 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 0 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 97/97 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 137/137 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 3/2097 evaluated frames, 1 events, 3 blob-frames (pass = frames without blobs) | 2094/2097 | 99.9 % |
| 2. every visible moving segment found | 23/56 | 41.1 % |
| 4. at most 2 frames missed at the stop/end | 18/23 | 78.3 % |
| 5. 0 misses on middle frames (segments) | 23/23 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 0/1 | 0.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s233: camera inside the mover box (+-2) excludes 0 run frames
t42v_l_s233: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)

## false-mover frames (object with false pixels on a frame: tag, chunk, object id, frames (f:px))


## leak events (all)

- t42v_l_s233 frames 6208-6210 (3 frames with blob), max blob 56 half px at 6208

## wrong still flags


## miss runs (>=300 px moving, no hit)

- t42v_l_s233 1984-2019 (36)
- t42v_l_s233 7021-7052 (32)
- t42v_l_s233 8402-8433 (32)
- t42v_l_s233 8911-8942 (32)
- t42v_l_s233 2309-2331 (23)
- t42v_l_s233 9709-9728 (20)
- t42v_l_s233 2021-2038 (18)
- t42v_l_s233 2055-2072 (18)
- t42v_l_s233 2089-2106 (18)
- t42v_l_s233 2343-2360 (18)
- t42v_l_s233 2587-2604 (18)
- t42v_l_s233 4741-4758 (18)
- t42v_l_s233 6968-6985 (18)
- t42v_l_s233 7002-7019 (18)
- t42v_l_s233 7191-7208 (18)
