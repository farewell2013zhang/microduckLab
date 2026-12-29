# t53 evaluation, set tune (t42v_l_s217 + t42v_l_s218); frozen detector seg53+con53 (T51 base) {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0, 'ZSH': 3, 'ZSHM': 6, 'CARRYZ': 1, 'INT': 1, 'LRING': 1, 'RRMAX': 10.5, 'PKT': 1}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8, 'BANC': 1, 'LDIR': 1, 'OWNSEG': 1, 'ANCH': 1}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 833, chunk range 635-1116 (n chunks 87, frames 12989)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 22 (45 %) |
| synT: case point covered by a mover region | 49 | 45 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 2 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 56 | 30 (54 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 3/14 / 11/13 / 8/20 / 0/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 4/18 / 13/14 / 13/24 / 0/0 |
| synT found, s233 only | 0 | 0 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 49 | 25 (51 %) |
| synT: case point covered by a mover region | 49 | 51 % |
| synS still points 'move' (covered by a mover region) | 100 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 6 | 2 / 2 |
| all wrong fixations (F): 'move' | 77 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 3 (50 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 77 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 47 | 32 (68 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 236 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 4/14 / 11/13 / 10/20 / 0/2 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 4/14 / 13/14 / 15/19 / 0/0 |
| synT found, s233 only | 0 | 0 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=339: median / p10 / min | 0.840 / 0.519 / 0.114 |
| same, misses counted as IoU 0 (n=669): median / p10 | 0.205 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 20/76 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/270 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 48 / 26 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=2): median / p10 / p90 / within +-3 | 0 / 0 / 0 / 100 % |
| end error (truth last - detected last hit, frames; real stops, n=4): median / p90 | 0 / 6 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/337 (0.0 %), segments with any miss 0/26 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 339/669 (50.7 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 8 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 340/340 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 270/270 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 10/3950 evaluated frames, 4 events, 10 blob-frames (pass = frames without blobs) | 3940/3950 | 99.7 % |
| 2. every visible moving segment found | 26/48 | 54.2 % |
| 3. start within <= 3 frames of the truth onset | 2/2 | 100.0 % |
| 4. at most 2 frames missed at the stop/end | 20/26 | 76.9 % |
| 5. 0 misses on middle frames (segments) | 26/26 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s217: camera inside the mover box (+-2) excludes 24 run frames
t42v_l_s217: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)
t42v_l_s218: camera inside the mover box (+-2) excludes 102 run frames
t42v_l_s218: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled; video 1 s before .. 1 s after)


## worst 5 leak events (largest false-pixel blob; blobs >= 30 half px outside truth dilated 3 px, grouped gap <= 2 frames; video 1 s before .. 1 s after)

1. t42v_l_s217 t 23.10-23.22 s (frames 167-169, 3 frames with the blob), max blob 179 half px at frame 169: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/tune_leak1_t42v_l_s217_f169_t23.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vtune_leak1_t42v_l_s217_f169.mp4 (h264,avc1,36; decode ok)
2. t42v_l_s217 t 250.02-250.02 s (frames 3949-3949, 1 frames with the blob), max blob 171 half px at frame 3949: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/tune_leak2_t42v_l_s217_f3949_t250.0.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vtune_leak2_t42v_l_s217_f3949.mp4 (h264,avc1,34; decode ok)
3. t42v_l_s217 t 22.62-22.86 s (frames 159-163, 5 frames with the blob), max blob 79 half px at frame 161: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/tune_leak3_t42v_l_s217_f161_t22.7.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vtune_leak3_t42v_l_s217_f161.mp4 (h264,avc1,38; decode ok)
4. t42v_l_s217 t 465.60-465.60 s (frames 7541-7541, 1 frames with the blob), max blob 56 half px at frame 7541: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/tune_leak4_t42v_l_s217_f7541_t465.6.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vtune_leak4_t42v_l_s217_f7541.mp4 (h264,avc1,34; decode ok)

## worst 5 wrong still flags (rule 5; frames grouped gap <= 5, largest first; video 1 s before .. 1 s after)


## worst 3 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit; video 1 s before .. 1 s after)

1. t42v_l_s217 t 492.60-493.62 s (frames 7991-8008, 18 frames, mask 76621 px, speed 1.07 m/s), drawn t 493.08 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/tune_miss1_t42v_l_s217_f7999_t493.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vtune_miss1_t42v_l_s217_f7999.mp4 (h264,avc1,51; decode ok)
2. t42v_l_s217 t 543.00-543.90 s (frames 8831-8846, 16 frames, mask 685 px, speed 0.57 m/s), drawn t 543.42 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/tune_miss2_t42v_l_s217_f8838_t543.4.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vtune_miss2_t42v_l_s217_f8838.mp4 (h264,avc1,49; decode ok)
3. t42v_l_s218 t 40.80-41.70 s (frames 458-473, 16 frames, mask 501 px, speed 0.89 m/s), drawn t 41.22 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/tune_miss3_t42v_l_s218_f465_t41.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vtune_miss3_t42v_l_s218_f465.mp4 (h264,avc1,49; decode ok)
