# t53 evaluation, set held (t42v_l_s233); frozen detector seg53+con53 (T51 base) {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0, 'ZSH': 3, 'ZSHM': 6, 'CARRYZ': 1, 'INT': 1, 'LRING': 1, 'RRMAX': 10.5, 'PKT': 1}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8, 'BANC': 1, 'LDIR': 1, 'OWNSEG': 1, 'ANCH': 1}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 996, chunk range 756-1260 (n chunks 43, frames 6241)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 40 (66 %) |
| synT: case point covered by a mover region | 61 | 62 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 1 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 67 | 45 (67 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 13/15 / 22/26 / 4/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/5 / 14/16 / 25/30 / 4/16 |
| synT found, s233 only | 61 | 66 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 43 (70 %) |
| synT: case point covered by a mover region | 61 | 67 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 1 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 65 | 51 (78 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.02 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 13/15 / 23/26 / 6/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/4 / 14/16 / 27/30 / 8/15 |
| synT found, s233 only | 61 | 70 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=656: median / p10 / min | 0.854 / 0.481 / 0.031 |
| same, misses counted as IoU 0 (n=1016): median / p10 | 0.650 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 7/26 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/137 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 56 / 45 |
| end error (truth last - detected last hit, frames; real stops, n=3): median / p90 | 0 / 0 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/651 (0.0 %), segments with any miss 0/45 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 656/1016 (64.6 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 1 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 97/97 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 137/137 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 37/2097 evaluated frames, 8 events, 44 blob-frames (pass = frames without blobs) | 2060/2097 | 98.2 % |
| 2. every visible moving segment found | 45/56 | 80.4 % |
| 4. at most 2 frames missed at the stop/end | 37/45 | 82.2 % |
| 5. 0 misses on middle frames (segments) | 45/45 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s233: camera inside the mover box (+-2) excludes 0 run frames
t42v_l_s233: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled; video 1 s before .. 1 s after)

1. t42v_l_s233 object 0 (chunk 9553-9926): 5 false frames, t 591.30-591.54 s (frames 9634-9638), drawn t 591.42 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_false1_t42v_l_s233_f9636_t591.4.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_false1_t42v_l_s233_f9636.mp4 (h264,avc1,38; decode ok)
2. t42v_l_s233 object 1 (chunk 9553-9926): 5 false frames, t 591.30-591.54 s (frames 9634-9638), drawn t 591.42 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_false2_t42v_l_s233_f9636_t591.4.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_false2_t42v_l_s233_f9636.mp4 (h264,avc1,38; decode ok)

## worst 5 leak events (largest false-pixel blob; blobs >= 30 half px outside truth dilated 3 px, grouped gap <= 2 frames; video 1 s before .. 1 s after)

1. t42v_l_s233 t 166.92-167.46 s (frames 2561-2570, 10 frames with the blob), max blob 1942 half px at frame 2564: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_leak1_t42v_l_s233_f2564_t167.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_leak1_t42v_l_s233_f2564.mp4 (h264,avc1,43; decode ok)
2. t42v_l_s233 t 634.32-634.50 s (frames 10351-10354, 4 frames with the blob), max blob 662 half px at frame 10354: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_leak2_t42v_l_s233_f10354_t634.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_leak2_t42v_l_s233_f10354.mp4 (h264,avc1,37; decode ok)
3. t42v_l_s233 t 456.96-457.44 s (frames 7395-7403, 9 frames with the blob), max blob 238 half px at frame 7397: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_leak3_t42v_l_s233_f7397_t457.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_leak3_t42v_l_s233_f7397.mp4 (h264,avc1,42; decode ok)
4. t42v_l_s233 t 444.72-445.20 s (frames 7191-7199, 9 frames with the blob), max blob 211 half px at frame 7192: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_leak4_t42v_l_s233_f7192_t444.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_leak4_t42v_l_s233_f7192.mp4 (h264,avc1,42; decode ok)
5. t42v_l_s233 t 167.40-167.46 s (frames 2569-2570, 2 frames with the blob), max blob 204 half px at frame 2569: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_leak5_t42v_l_s233_f2569_t167.4.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_leak5_t42v_l_s233_f2569.mp4 (h264,avc1,35; decode ok)

## worst 5 wrong still flags (rule 5; frames grouped gap <= 5, largest first; video 1 s before .. 1 s after)


## worst 5 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit; video 1 s before .. 1 s after)

1. t42v_l_s233 t 547.92-549.54 s (frames 8911-8938, 28 frames, mask 5318 px, speed 0.54 m/s), drawn t 548.70 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_miss1_t42v_l_s233_f8924_t548.7.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_miss1_t42v_l_s233_f8924.mp4 (h264,avc1,61; decode ok)
2. t42v_l_s233 t 132.30-133.80 s (frames 1984-2009, 26 frames, mask 67761 px, speed 0.23 m/s), drawn t 133.02 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_miss2_t42v_l_s233_f1996_t133.0.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_miss2_t42v_l_s233_f1996.mp4 (h264,avc1,59; decode ok)
3. t42v_l_s233 t 297.72-298.74 s (frames 4741-4758, 18 frames, mask 2283 px, speed 1.10 m/s), drawn t 298.20 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_miss3_t42v_l_s233_f4749_t298.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_miss3_t42v_l_s233_f4749.mp4 (h264,avc1,51; decode ok)
4. t42v_l_s233 t 481.02-482.04 s (frames 7796-7813, 18 frames, mask 1432 px, speed 0.70 m/s), drawn t 481.50 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_miss4_t42v_l_s233_f7804_t481.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_miss4_t42v_l_s233_f7804.mp4 (h264,avc1,51; decode ok)
5. t42v_l_s233 t 353.22-354.18 s (frames 5666-5682, 17 frames, mask 1383 px, speed 0.48 m/s), drawn t 353.70 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/held_miss5_t42v_l_s233_f5674_t353.7.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c/draw/eval/vheld_miss5_t42v_l_s233_f5674.mp4 (h264,avc1,50; decode ok)
