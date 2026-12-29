# t47 evaluation (frozen detector seg47/ref47/ref46 BM=5, one run, no tuning; windows with +-2 s context, segment logic)

ms per frame (half res, M1 Python, 1 thread, nice, 2 processes in parallel; incl. ~20 DIS flows ~600 ms + bodies/segment ~30 ms): mean 611, chunk range 549-717 (n chunks 130, frames 19230)

## window 0.5 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 110 | 37 (34 %) |
| synT: case point covered by a mover region | 110 | 30 % |
| synS still points 'move' (covered by a mover region) | 150 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 7 | 0 / 1 |
| all wrong fixations (F): 'move' | 87 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 2 (33 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 87 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 129 | 45 (35 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 358 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/21 / 10/28 / 21/46 / 6/15 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/23 / 12/31 / 28/58 / 5/17 |
| synT found, s233 only | 61 | 36 % |

## window 1.0 s (context +-2 s)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 110 | 39 (35 %) |
| synT: case point covered by a mover region | 110 | 32 % |
| synS still points 'move' (covered by a mover region) | 150 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 7 | 0 / 1 |
| all wrong fixations (F): 'move' | 87 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 2 (33 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 87 | 0 (0 %) / 0.00 |
| full-frame: recall (windows with target visible+moving) | 115 | 50 (43 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 358 | 0.00 / 0.00 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/21 / 10/28 / 22/46 / 7/15 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 0/16 / 12/31 / 31/52 / 7/16 |
| synT found, s233 only | 61 | 38 % |

## outline and segment metrics (all evaluated frames counted once; truth = seg44 mask, half res)

| metric | value |
|---|---|
| outline IoU vs seg44 mask, frames hit (visible mask >= 300 px, moving > 0.1 m/s), n=553: median / p10 / min | 0.731 / 0.364 / 0.123 |
| same, misses counted as IoU 0 (n=1768): median / p10 | 0.000 / 0.000 |
| frames with a region on a truly still target (speed < 0.05) | 0/407 |
| truth mover segments (>= 5 visible-moving frames, not cut by chunk border) / detected | 110 / 39 |
| start error (detected first hit - truth onset, frames; segments with a real onset, n=2): median / p10 / p90 / within +-3 | 2 / 0 / 4 / 50 % |
| end error (truth last - detected last hit, frames; real stops, n=2): median / p90 | 3 / 5 |
| middle-frame misses (visible >= 300 px frames between first and last hit) | 0/553 (0.0 %), segments with any miss 0/39 |
| frames hit / all visible-moving frames (>= 300 px, > 0.1 m/s) | 553/1768 (31.3 %) |
| flags before the onset (still target, 15 frames before the segment) | 0 frames |

## absolute bar (no comparison; any criterion below 100 % = FAIL, discard)

| criterion | pass | rate |
|---|---|---|
| 1. 0 false movers while nothing moves (windows without a visible moving target, both window lengths) | 426/426 | 100.0 % |
| 1b. no region on a truly still target (frames) | 407/407 | 100.0 % |
| 2. every visible moving segment found | 39/110 | 35.5 % |
| 3. start within <= 3 frames of the truth onset | 1/2 | 50.0 % |
| 4. at most 2 frames missed at the stop/end | 30/39 | 76.9 % |
| 5. 0 misses on middle frames (segments) | 39/39 | 100.0 % |
| 6. outline IoU median >= 0.7 (all hit frames) | 1/1 | 100.0 % |

OVERALL: FAIL

## worst 5 false movers (object with most false frames inside the evaluated windows; PNG = original | result, downscaled)


## worst 5 misses (longest runs of visible (>= 300 px) moving (> 0.1 m/s) frames without a hit)

1. t42v_l_s233 t 132.30-134.40 s (frames 1984-2019, 36 frames, mask 49977 px, speed 0.25 m/s), drawn t 133.32 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t47/draw/eval/miss1_t42v_l_s233_f2001_t133.3.png
2. t42v_l_s233 t 434.52-436.38 s (frames 7021-7052, 32 frames, mask 6326 px, speed 0.42 m/s), drawn t 435.42 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t47/draw/eval/miss2_t42v_l_s233_f7036_t435.4.png
3. t42v_l_s233 t 517.38-519.24 s (frames 8402-8433, 32 frames, mask 25959 px, speed 0.34 m/s), drawn t 518.28 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t47/draw/eval/miss3_t42v_l_s233_f8417_t518.3.png
4. t42v_l_s233 t 547.92-549.78 s (frames 8911-8942, 32 frames, mask 5535 px, speed 0.35 m/s), drawn t 548.82 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t47/draw/eval/miss4_t42v_l_s233_f8926_t548.8.png
5. t42v_l_s233 t 151.80-153.12 s (frames 2309-2331, 23 frames, mask 2999 px, speed 0.44 m/s), drawn t 152.46 s: /Users/samsung-pc/MicroduckLab/nav_work/nav/t47/draw/eval/miss5_t42v_l_s233_f2320_t152.5.png
