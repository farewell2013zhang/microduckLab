# t51 evaluation, set held (t42v_l_s233); frozen detector seg51/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0, 'ZSH': 3, 'ZSHM': 6, 'CARRYZ': 1, 'INT': 1, 'LRING': 1, 'RRMAX': 10.5, 'PKT': 1}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8, 'BANC': 1, 'LDIR': 1, 'OWNSEG': 1, 'ANCH': 1}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 864, chunk range 700-1157 (n chunks 43, frames 6241)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 33 (54 %) |
| synT: case point covered by a mover region | 61 | 49 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 1 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 67 | 38 (57 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 11/15 / 19/26 / 2/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/5 / 11/16 / 23/30 / 2/16 |
| synT found, s233 only | 61 | 54 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 38 (62 %) |
| synT: case point covered by a mover region | 61 | 59 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 0 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 65 | 45 (69 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.02 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 11/15 / 22/26 / 4/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/4 / 11/16 / 27/30 / 5/15 |
| synT found, s233 only | 61 | 62 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=497: median / p10 / min | 0.820 / 0.517 / 0.124 |
| same, misses counted as IoU 0 (n=1007): median / p10 | 0.000 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 4/26 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/107 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 55 / 40 |
| end error (truth last - detected last hit, frames; real stops, n=2): median / p90 | 8 / 12 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 22/515 (4.3 %), segments with any miss 2/40 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 497/1007 (49.4 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 0 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 99/99 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 107/107 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 32/2055 evaluated frames, 6 events, 35 blob-frames (pass = frames without blobs) | 2023/2055 | 98.4 % |
| 2. every visible moving segment found | 40/55 | 72.7 % |
| 4. at most 2 frames missed at the stop/end | 30/40 | 75.0 % |
| 5. 0 misses on middle frames (segments) | 38/40 | 95.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s233: near-plane clipping (+-2) excludes 0 run frames
t42v_l_s233: D_NEAR 0.45 m excludes 113 run frames (24 visible-moving, 5 visible-moving runs)

