# t51 evaluation, set held (t42v_l_s233); frozen detector seg51/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0, 'ZSH': 3, 'ZSHM': 6, 'CARRYZ': 1, 'INT': 1, 'LRING': 1, 'RRMAX': 10.5, 'PKT': 1}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8, 'BANC': 1, 'LDIR': 1, 'OWNSEG': 1, 'ANCH': 1}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 857, chunk range 700-1157 (n chunks 43, frames 6241)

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
| same, misses counted as IoU 0 (n=1016): median / p10 | 0.000 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 4/26 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/137 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 56 / 40 |
| end error (truth last - detected last hit, frames; real stops, n=2): median / p90 | 8 / 12 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 22/515 (4.3 %), segments with any miss 2/40 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 497/1016 (48.9 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 0 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 97/97 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 137/137 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 32/2097 evaluated frames, 6 events, 35 blob-frames (pass = frames without blobs) | 2065/2097 | 98.5 % |
| 2. every visible moving segment found | 40/56 | 71.4 % |
| 4. at most 2 frames missed at the stop/end | 30/40 | 75.0 % |
| 5. 0 misses on middle frames (segments) | 38/40 | 95.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## too near (user rule 2026-12-20)

t42v_l_s233: camera inside the mover box (+-2) excludes 0 run frames
t42v_l_s233: D_NEAR 0.0 m excludes 0 run frames (0 visible-moving, 0 visible-moving runs)

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled; video 1 s before .. 1 s after)

1. t42v_l_s233 object 1 (chunk 6499-6617): 1 false frames, t 407.88-407.88 s (frames 6577-6577), drawn t 407.88 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_false1_t42v_l_s233_f6577_t407.9.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_false1_t42v_l_s233_f6577.mp4 (h264,avc1,34; decode ok)

## worst 5 leak events (largest false-pixel blob; blobs >= 30 half px outside truth dilated 3 px, grouped gap <= 2 frames; video 1 s before .. 1 s after)

1. t42v_l_s233 t 407.88-408.24 s (frames 6577-6583, 7 frames with the blob), max blob 7314 half px at frame 6583: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_leak1_t42v_l_s233_f6583_t408.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_leak1_t42v_l_s233_f6583.mp4 (h264,avc1,40; decode ok)
2. t42v_l_s233 t 166.92-167.46 s (frames 2561-2570, 10 frames with the blob), max blob 1942 half px at frame 2564: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_leak2_t42v_l_s233_f2564_t167.1.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_leak2_t42v_l_s233_f2564.mp4 (h264,avc1,43; decode ok)
3. t42v_l_s233 t 634.20-634.50 s (frames 10349-10354, 6 frames with the blob), max blob 658 half px at frame 10354: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_leak3_t42v_l_s233_f10354_t634.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_leak3_t42v_l_s233_f10354.mp4 (h264,avc1,39; decode ok)
4. t42v_l_s233 t 444.72-445.20 s (frames 7191-7199, 9 frames with the blob), max blob 211 half px at frame 7192: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_leak4_t42v_l_s233_f7192_t444.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_leak4_t42v_l_s233_f7192.mp4 (h264,avc1,42; decode ok)
5. t42v_l_s233 t 167.40-167.46 s (frames 2569-2570, 2 frames with the blob), max blob 204 half px at frame 2569: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_leak5_t42v_l_s233_f2569_t167.4.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_leak5_t42v_l_s233_f2569.mp4 (h264,avc1,35; decode ok)

## worst 5 wrong still flags (rule 5; frames grouped gap <= 5, largest first; video 1 s before .. 1 s after)


## worst 5 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit; video 1 s before .. 1 s after)

1. t42v_l_s233 t 517.38-519.24 s (frames 8402-8433, 32 frames, mask 25959 px, speed 0.34 m/s), drawn t 518.28 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_miss1_t42v_l_s233_f8417_t518.3.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_miss1_t42v_l_s233_f8417.mp4 (h264,avc1,65; decode ok)
2. t42v_l_s233 t 547.92-549.66 s (frames 8911-8940, 30 frames, mask 5397 px, speed 0.44 m/s), drawn t 548.76 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_miss2_t42v_l_s233_f8925_t548.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_miss2_t42v_l_s233_f8925.mp4 (h264,avc1,63; decode ok)
3. t42v_l_s233 t 132.30-133.80 s (frames 1984-2009, 26 frames, mask 67761 px, speed 0.23 m/s), drawn t 133.02 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_miss3_t42v_l_s233_f1996_t133.0.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_miss3_t42v_l_s233_f1996.mp4 (h264,avc1,59; decode ok)
4. t42v_l_s233 t 297.72-298.74 s (frames 4741-4758, 18 frames, mask 2283 px, speed 1.10 m/s), drawn t 298.20 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_miss4_t42v_l_s233_f4749_t298.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_miss4_t42v_l_s233_f4749.mp4 (h264,avc1,51; decode ok)
5. t42v_l_s233 t 481.02-482.04 s (frames 7796-7813, 18 frames, mask 1432 px, speed 0.70 m/s), drawn t 481.50 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/held_miss5_t42v_l_s233_f7804_t481.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/draw/eval/vheld_miss5_t42v_l_s233_f7804.mp4 (h264,avc1,51; decode ok)
