# t51 evaluation, set tune (t42v_l_s217 + t42v_l_s218); frozen detector seg51/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0, 'ZSH': 3, 'ZSHM': 6, 'CARRYZ': 1, 'INT': 1, 'LRING': 1, 'RRMAX': 10.5, 'PKT': 1}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8, 'BANC': 1, 'LDIR': 1, 'OWNSEG': 1, 'ANCH': 1}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 778, chunk range 604-1119 (n chunks 87, frames 12989)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 24 (49 %) |
| synT: case point covered by a mover region | 49 | 45 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 1 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 56 | 32 (57 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.01 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 3/14 / 11/13 / 10/20 / 0/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 4/18 / 13/14 / 15/24 / 0/0 |
| synT found, s233 only | 0 | 0 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 27 (55 %) |
| synT: case point covered by a mover region | 49 | 51 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 1 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 47 | 34 (72 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.01 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 4/14 / 11/13 / 12/20 / 0/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 5/14 / 13/14 / 16/19 / 0/0 |
| synT found, s233 only | 0 | 0 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=331: median / p10 / min | 0.822 / 0.514 / 0.000 |
| same, misses counted as IoU 0 (n=669): median / p10 | 0.000 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 21/76 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/270 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 48 / 26 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=2): median / p10 / p90 / within +-3 | 0 / 0 / 0 / 100 % |
| end error (truth last - detected last hit, frames; real stops, n=5): median / p90 | 0 / 2 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 4/334 (1.2 %), segments with any miss 1/26 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 331/669 (49.5 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 9 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 338/340 | 99.4 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 270/270 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 32/3950 evaluated frames, 3 events, 32 blob-frames (pass = frames without blobs) | 3918/3950 | 99.2 % |
| 2. every visible moving segment found | 26/48 | 54.2 % |
| 3. start within <= 3 frames of the truth onset | 2/2 | 100.0 % |
| 4. at most 2 frames missed at the stop/end | 16/26 | 61.5 % |
| 5. 0 misses on middle frames (segments) | 25/26 | 96.2 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s217: camera inside the mover box (+-2) excludes 24 run frames
t42v_l_s217: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)
t42v_l_s218: camera inside the mover box (+-2) excludes 102 run frames
t42v_l_s218: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled; video 1 s before .. 1 s after)

1. t42v_l_s217 object 3 (chunk 8641-8936): 13 false frames, t 545.22-545.94 s (frames 8868-8880), drawn t 545.94 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_false1_t42v_l_s217_f8880_t545.9.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_false1_t42v_l_s217_f8880.mp4 (h264,avc1,46; decode ok)
2. t42v_l_s217 object 1 (chunk 8641-8936): 3 false frames, t 542.88-543.48 s (frames 8829-8839), drawn t 543.18 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_false2_t42v_l_s217_f8834_t543.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_false2_t42v_l_s217_f8834.mp4 (h264,avc1,44; decode ok)

## worst 5 leak events (largest false-pixel blob; blobs >= 30 half px outside truth dilated 3 px, grouped gap <= 2 frames; video 1 s before .. 1 s after)

1. t42v_l_s217 t 545.22-545.94 s (frames 8868-8880, 13 frames with the blob), max blob 2886 half px at frame 8880: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_leak1_t42v_l_s217_f8880_t545.9.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_leak1_t42v_l_s217_f8880.mp4 (h264,avc1,46; decode ok)
2. t42v_l_s217 t 542.88-543.66 s (frames 8829-8842, 14 frames with the blob), max blob 2121 half px at frame 8842: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_leak2_t42v_l_s217_f8842_t543.7.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_leak2_t42v_l_s217_f8842.mp4 (h264,avc1,47; decode ok)
3. t42v_l_s217 t 461.46-461.70 s (frames 7472-7476, 5 frames with the blob), max blob 438 half px at frame 7472: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_leak3_t42v_l_s217_f7472_t461.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_leak3_t42v_l_s217_f7472.mp4 (h264,avc1,38; decode ok)

## worst 5 wrong still flags (rule 5; frames grouped gap <= 5, largest first; video 1 s before .. 1 s after)


## worst 3 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit; video 1 s before .. 1 s after)

1. t42v_l_s217 t 22.62-23.64 s (frames 159-176, 18 frames, mask 42339 px, speed 0.45 m/s), drawn t 23.10 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_miss1_t42v_l_s217_f167_t23.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_miss1_t42v_l_s217_f167.mp4 (h264,avc1,51; decode ok)
2. t42v_l_s217 t 492.60-493.62 s (frames 7991-8008, 18 frames, mask 76621 px, speed 1.07 m/s), drawn t 493.08 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_miss2_t42v_l_s217_f7999_t493.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_miss2_t42v_l_s217_f7999.mp4 (h264,avc1,51; decode ok)
3. t42v_l_s218 t 40.80-41.70 s (frames 458-473, 16 frames, mask 501 px, speed 0.89 m/s), drawn t 41.22 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/tune_miss3_t42v_l_s218_f465_t41.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vtune_miss3_t42v_l_s218_f465.mp4 (h264,avc1,49; decode ok)
