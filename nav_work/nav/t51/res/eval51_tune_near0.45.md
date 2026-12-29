# t51 evaluation, set tune (t42v_l_s217 + t42v_l_s218); frozen detector seg51/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0, 'ZSH': 3, 'ZSHM': 6, 'CARRYZ': 1, 'INT': 1, 'LRING': 1, 'RRMAX': 10.5, 'PKT': 1}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8, 'BANC': 1, 'LDIR': 1, 'OWNSEG': 1, 'ANCH': 1}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 776, chunk range 604-1119 (n chunks 87, frames 12989)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 28 (57 %) |
| synT: case point covered by a mover region | 49 | 51 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 1 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 79 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 60 | 35 (58 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/14 / 12/13 / 13/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 3/16 / 13/15 / 18/28 / 1/1 |
| synT found, s233 only | 0 | 0 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 30 (61 %) |
| synT: case point covered by a mover region | 49 | 55 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 1 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 79 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 49 | 36 (73 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/14 / 12/13 / 15/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 3/11 / 13/15 / 19/22 / 1/1 |
| synT found, s233 only | 0 | 0 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=389: median / p10 / min | 0.809 / 0.526 / 0.178 |
| same, misses counted as IoU 0 (n=676): median / p10 | 0.588 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 25/66 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/212 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 46 / 31 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=2): median / p10 / p90 / within +-3 | 0 / 0 / 0 / 100 % |
| end error (truth last - detected last hit, frames; real stops, n=3): median / p90 | 2 / 3 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/385 (0.0 %), segments with any miss 0/31 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 389/676 (57.5 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 14 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 338/338 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 212/212 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 21/3810 evaluated frames, 2 events, 21 blob-frames (pass = frames without blobs) | 3789/3810 | 99.4 % |
| 2. every visible moving segment found | 31/46 | 67.4 % |
| 3. start within <= 3 frames of the truth onset | 2/2 | 100.0 % |
| 4. at most 2 frames missed at the stop/end | 23/31 | 74.2 % |
| 5. 0 misses on middle frames (segments) | 31/31 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s217: near-plane clipping (+-2) excludes 128 run frames
t42v_l_s217: D_NEAR 0.45 m excludes 187 run frames (72 visible-moving, 13 visible-moving runs)
t42v_l_s218: near-plane clipping (+-2) excludes 168 run frames
t42v_l_s218: D_NEAR 0.45 m excludes 130 run frames (48 visible-moving, 9 visible-moving runs)

