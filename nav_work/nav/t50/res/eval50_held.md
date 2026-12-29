# t50 evaluation, set held (t42v_l_s233); frozen detector seg50/ref48 {'X': {'TRAJ2': 1, 'TNONE': 1, 'BIGZONE': 1}, 'X9': {'TRAJ3': 1, 'WINU': 2, 'BORDER': 1, 'SIZEK': 0.07, 'OWN': 2, 'JIT': 8.0, 'ZSH': 3, 'ZSHM': 6, 'CARRYZ': 1, 'INT': 1, 'LRING': 1, 'RRMAX': 10.5}, 'CX': {'CHAIN': 3}, 'PS': {'OKN': 0, 'STOPF': 1, 'LINKGAP2': 8, 'BANC': 1, 'LDIR': 1}} on ref47/ref46 BM=5, one run; windows +-2 s context, segment logic

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 878, chunk range 712-1045 (n chunks 43, frames 6241)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 33 (54 %) |
| synT: case point covered by a mover region | 61 | 48 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 1 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 67 | 38 (57 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.02 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 11/15 / 19/26 / 2/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/5 / 11/16 / 23/30 / 2/16 |
| synT found, s233 only | 61 | 54 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 61 | 38 (62 %) |
| synT: case point covered by a mover region | 61 | 56 % |
| synS still points 'move' (covered by a mover region) | 50 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 1 | 0 / 1 |
| all wrong fixations (F): 'move' | 10 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 0 | 0 (0 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 10 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 65 | 45 (69 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 122 | 0.04 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 1/7 / 11/15 / 23/26 / 3/13 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 2/4 / 11/16 / 28/30 / 4/15 |
| synT found, s233 only | 61 | 62 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=462: median / p10 / min | 0.807 / 0.476 / 0.000 |
| same, misses counted as IoU 0 (n=1016): median / p10 | 0.000 / 0.000 |
| rule (a) spin-in-place frames (|yaw| > 15 deg/s, translation <= 0.1 m/s, mask >= 40 px): detected (right) / total (misses neutral) | 4/26 |
| frames with a WRONG still-target flag (rule 5: before the start by > 3 frames or never moved; <= 3 s after a stop is OK) / still frames | 0/137 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 56 / 39 |
| end error (truth last - detected last hit, frames; real stops, n=2): median / p90 | 8 / 12 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 44/502 (8.8 %), segments with any miss 3/39 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 462/1016 (45.5 %) |
| flags before the onset (still target, 4-15 frames before the segment) | 0 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 97/97 | 100.0 % |
| 1b. no wrong still-target flag (rule 5 + rule a: spinning in place counts as moving) (frames) | 137/137 | 100.0 % |
| 1c. 0 leak blobs (false-pixel blobs >= 30 half px outside truth dilated 3 px): frames with blobs 60/2097 evaluated frames, 5 events, 60 blob-frames (pass = frames without blobs) | 2037/2097 | 97.1 % |
| 2. every visible moving segment found | 39/56 | 69.6 % |
| 4. at most 2 frames missed at the stop/end | 27/39 | 69.2 % |
| 5. 0 misses on middle frames (segments) | 36/39 | 92.3 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled; video 1 s before .. 1 s after)

1. t42v_l_s233 object 0 (chunk 2144-2394): 23 false frames, t 151.80-153.96 s (frames 2309-2345), drawn t 152.52 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_false1_t42v_l_s233_f2321_t152.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_false1_t42v_l_s233_f2321.mp4 (h264,avc1,70; decode ok)
2. t42v_l_s233 object 1 (chunk 6499-6617): 1 false frames, t 407.88-407.88 s (frames 6577-6577), drawn t 407.88 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_false2_t42v_l_s233_f6577_t407.9.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_false2_t42v_l_s233_f6577.mp4 (h264,avc1,34; decode ok)

## worst 5 leak events (largest false-pixel blob; blobs >= 30 half px outside truth dilated 3 px, grouped gap <= 2 frames; video 1 s before .. 1 s after)

1. t42v_l_s233 t 407.88-408.24 s (frames 6577-6583, 7 frames with the blob), max blob 7432 half px at frame 6583: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_leak1_t42v_l_s233_f6583_t408.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_leak1_t42v_l_s233_f6583.mp4 (h264,avc1,40; decode ok)
2. t42v_l_s233 t 151.80-153.12 s (frames 2309-2331, 23 frames with the blob), max blob 2331 half px at frame 2317: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_leak2_t42v_l_s233_f2317_t152.3.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_leak2_t42v_l_s233_f2317.mp4 (h264,avc1,56; decode ok)
3. t42v_l_s233 t 153.84-154.68 s (frames 2343-2357, 15 frames with the blob), max blob 1786 half px at frame 2343: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_leak3_t42v_l_s233_f2343_t153.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_leak3_t42v_l_s233_f2343.mp4 (h264,avc1,48; decode ok)
4. t42v_l_s233 t 634.20-634.50 s (frames 10349-10354, 6 frames with the blob), max blob 658 half px at frame 10354: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_leak4_t42v_l_s233_f10354_t634.5.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_leak4_t42v_l_s233_f10354.mp4 (h264,avc1,39; decode ok)
5. t42v_l_s233 t 444.72-445.20 s (frames 7191-7199, 9 frames with the blob), max blob 211 half px at frame 7192: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_leak5_t42v_l_s233_f7192_t444.8.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_leak5_t42v_l_s233_f7192.mp4 (h264,avc1,42; decode ok)

## worst 5 wrong still flags (rule 5; frames grouped gap <= 5, largest first; video 1 s before .. 1 s after)


## worst 5 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit; video 1 s before .. 1 s after)

1. t42v_l_s233 t 517.38-519.24 s (frames 8402-8433, 32 frames, mask 25959 px, speed 0.34 m/s), drawn t 518.28 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_miss1_t42v_l_s233_f8417_t518.3.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_miss1_t42v_l_s233_f8417.mp4 (h264,avc1,65; decode ok)
2. t42v_l_s233 t 132.30-133.80 s (frames 1984-2009, 26 frames, mask 67761 px, speed 0.23 m/s), drawn t 133.02 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_miss2_t42v_l_s233_f1996_t133.0.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_miss2_t42v_l_s233_f1996.mp4 (h264,avc1,59; decode ok)
3. t42v_l_s233 t 548.40-549.66 s (frames 8919-8940, 22 frames, mask 5602 px, speed 0.26 m/s), drawn t 549.00 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_miss3_t42v_l_s233_f8929_t549.0.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_miss3_t42v_l_s233_f8929.mp4 (h264,avc1,55; decode ok)
4. t42v_l_s233 t 297.72-298.74 s (frames 4741-4758, 18 frames, mask 2283 px, speed 1.10 m/s), drawn t 298.20 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_miss4_t42v_l_s233_f4749_t298.2.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_miss4_t42v_l_s233_f4749.mp4 (h264,avc1,51; decode ok)
5. t42v_l_s233 t 421.56-422.58 s (frames 6805-6822, 18 frames, mask 1330 px, speed 0.70 m/s), drawn t 422.04 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/held_miss5_t42v_l_s233_f6813_t422.0.png ; video /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval/vheld_miss5_t42v_l_s233_f6813.mp4 (h264,avc1,51; decode ok)
