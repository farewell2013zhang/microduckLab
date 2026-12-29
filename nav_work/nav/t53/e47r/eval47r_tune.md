# T47 outputs rescored with T51 scorer, set tune (t42v_l_s217 + t42v_l_s218); T47 frozen detector (t47/seg47), saved pkl; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 599, chunk range 533-675 (n chunks 87, frames 12989)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 12 (24 %) |
| synT: case point covered by a mover region | 49 | 22 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 0 / 1 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 2 (33 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 56 | 17 (30 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/14 / 5/13 / 6/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/18 / 6/14 / 11/24 / 0/0 |
| synT found, s233 only | 0 | 0 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 13 (27 %) |
| synT: case point covered by a mover region | 49 | 22 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 0 / 1 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 2 (33 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 47 | 19 (40 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/14 / 5/13 / 7/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/14 / 6/14 / 13/19 / 0/0 |
| synT found, s233 only | 0 | 0 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=189: median / p10 / min | 0.792 / 0.273 / 0.123 |
| same, misses counted as IoU 0 (n=669): median / p10 | 0.000 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 0/76 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/270 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 48 / 13 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=2): median / p10 / p90 / within +-3 | 2 / 0 / 4 / 50 % |
| end error (truth last - detected last hit, frames; real stops, n=1): median / p90 | 6 / 6 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/189 (0.0 %), segments with any miss 0/13 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 189/669 (28.3 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 0 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 340/340 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 270/270 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 13/3950 evaluated frames, 3 events, 17 blob-frames (pass = frames without blobs) | 3937/3950 | 99.7 % |
| 2. every visible moving segment found | 13/48 | 27.1 % |
| 3. start within <= 3 frames of the truth onset | 1/2 | 50.0 % |
| 4. at most 2 frames missed at the stop/end | 9/13 | 69.2 % |
| 5. 0 misses on middle frames (segments) | 13/13 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s217: camera inside the mover box (+-2) excludes 24 run frames
t42v_l_s217: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)
t42v_l_s218: camera inside the mover box (+-2) excludes 102 run frames
t42v_l_s218: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)

## false-mover frames (object with false pixels on a frame: tag, chunk, object id, frames (f:px))


## leak events (all)

- t42v_l_s217 frames 7480-7483 (4 frames with blob), max blob 213 half px at 7481
- t42v_l_s217 frames 7482-7483 (2 frames with blob), max blob 64 half px at 7483
- t42v_l_s218 frames 5287-5295 (9 frames with blob), max blob 181 half px at 5295

## wrong still flags


## miss runs (>=300 px moving, no hit)

- t42v_l_s217 3945-3964 (20)
- t42v_l_s217 332-349 (18)
- t42v_l_s217 7299-7316 (18)
- t42v_l_s217 7991-8008 (18)
- t42v_l_s218 1857-1874 (18)
- t42v_l_s218 4378-4395 (18)
- t42v_l_s218 4460-4477 (18)
- t42v_l_s218 4964-4981 (18)
- t42v_l_s218 8529-8546 (18)
- t42v_l_s218 9579-9596 (18)
- t42v_l_s217 8761-8777 (17)
- t42v_l_s217 161-176 (16)
- t42v_l_s217 8831-8846 (16)
- t42v_l_s218 458-473 (16)
- t42v_l_s217 8147-8159 (13)
