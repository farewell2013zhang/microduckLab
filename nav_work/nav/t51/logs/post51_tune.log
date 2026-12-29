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
| all fixations with target visible+moving: found | 7 | 3 (43 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 64 | 35 (55 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/14 / 12/13 / 13/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 3/20 / 13/15 / 18/28 / 1/1 |
| synT found, s233 only | 0 | 0 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 30 (61 %) |
| synT: case point covered by a mover region | 49 | 55 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 1 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 7 | 3 (43 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 53 | 36 (68 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/14 / 12/13 / 15/20 / 1/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 3/15 / 13/15 / 19/22 / 1/1 |
| synT found, s233 only | 0 | 0 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=397: median / p10 / min | 0.813 / 0.526 / 0.178 |
| same, misses counted as IoU 0 (n=716): median / p10 | 0.526 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 25/72 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/224 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 51 / 32 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=3): median / p10 / p90 / within +-3 | 0 / 0 / 0 / 100 % |
| end error (truth last - detected last hit, frames; real stops, n=4): median / p90 | 1 / 3 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/397 (0.0 %), segments with any miss 0/32 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 397/716 (55.4 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 18 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 330/330 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 224/224 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 21/3865 evaluated frames, 2 events, 21 blob-frames (pass = frames without blobs) | 3844/3865 | 99.5 % |
| 2. every visible moving segment found | 32/51 | 62.7 % |
| 3. start within <= 3 frames of the truth onset | 3/3 | 100.0 % |
| 4. at most 2 frames missed at the stop/end | 24/32 | 75.0 % |
| 5. 0 misses on middle frames (segments) | 32/32 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s217: near-plane clipping (+-2) excludes 128 run frames
t42v_l_s217: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)
t42v_l_s218: near-plane clipping (+-2) excludes 168 run frames
t42v_l_s218: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled; video 1 s before .. 1 s after)


## worst 5 leak events (largest false-pixel blob; blobs >= 30 half px outside truth dilated 3 px, grouped gap <= 2 frames; video 1 s before .. 1 s after)

1. t42v_l_s217 t 461.46-462.18 s (frames 7472-7484, 13 frames with the blob), max blob 313 half px at frame 7473: /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/tune_leak1_t42v_l_s217_f7473_t461.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/vtune_leak1_t42v_l_s217_f7473.mp4 (h264,avc1,46; decode ok)
2. t42v_l_s218 t 389.16-389.58 s (frames 6264-6271, 8 frames with the blob), max blob 257 half px at frame 6268: /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/tune_leak2_t42v_l_s218_f6268_t389.4.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/vtune_leak2_t42v_l_s218_f6268.mp4 (h264,avc1,41; decode ok)

## worst 5 wrong still flags (rule 5; frames grouped gap <= 5, largest first; video 1 s before .. 1 s after)


## worst 3 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit; video 1 s before .. 1 s after)

1. t42v_l_s217 t 22.62-23.64 s (frames 159-176, 18 frames, mask 42339 px, speed 0.45 m/s), drawn t 23.10 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/tune_miss1_t42v_l_s217_f167_t23.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/vtune_miss1_t42v_l_s217_f167.mp4 (h264,avc1,51; decode ok)
2. t42v_l_s218 t 40.80-41.70 s (frames 458-473, 16 frames, mask 501 px, speed 0.89 m/s), drawn t 41.22 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/tune_miss2_t42v_l_s218_f465_t41.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/vtune_miss2_t42v_l_s218_f465.mp4 (h264,avc1,49; decode ok)
3. t42v_l_s217 t 504.72-505.44 s (frames 8193-8205, 13 frames, mask 94552 px, speed 0.13 m/s), drawn t 505.08 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/tune_miss3_t42v_l_s217_f8199_t505.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t51/draw/eval/vtune_miss3_t42v_l_s217_f8199.mp4 (h264,avc1,46; decode ok)
