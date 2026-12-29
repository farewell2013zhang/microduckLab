# t48 evaluation summary (frozen detector: T47 + TRAJ2 + TNONE + BIGZONE, OKN 0; absolute bar only, no comparison)

Full tables: res/eval48_tune.md (s217 + s218, 87 chunks, 12989 frames) and res/eval48_held.md (s233 HELD OUT, run once frozen, 43 chunks,
6241 frames). Diagnosis: res/diag48.md. Gate: res/clips48.md. Speed: 609 ms/frame (tune), 699 ms/frame (held), M1 1 thread, half res,
2 processes; ~600 ms of it are the ~20 DIS flows; bodies + segment logic ~30 ms (271 ms/frame incl. F rebuild from the raw flow cache).

## User-clip gate (T47 gate, unchanged): PASS
s218 170-174: 0/67 false frames, start 2639 = truth onset (+0), end misses 0, middle misses 0/36, IoU median 0.789 (p10 0.734).
s218 450-454.5: 0/76. Videos draw/vid48_t42v_l_s218_t170-174.mp4, draw/vid48_t42v_l_s218_t450-454.mp4 (h264 avc1 15 fps, 67 / 76 frames, full decode ok).

## Absolute bar

| criterion | tune (s217+s218) | held-out (s233) |
|---|---|---|
| 1. 0 false movers while nothing moves (windows) | 328/329 FAIL (1 window, s217 t 180.84-181.08, 5 frames) | 97/97 pass |
| 1b. no region on a truly still target (eval frames) | 269/270 FAIL | 135/137 FAIL |
| 2. every visible moving segment found | 18/54 (33 %) FAIL | 28/56 (50 %) FAIL |
| 3. start <= 3 frames from truth onset | 2/2 pass | n/a (no segment with a real onset) |
| 4. <= 2 frames missed at the stop/end | 14/18 FAIL | 24/28 FAIL |
| 5. 0 middle misses | 18/18 pass | 28/28 pass |
| 6. outline IoU median >= 0.7 | 0.804 pass | 0.767 pass |

OVERALL: FAIL on both sets. The relaxed one-body test raised recall only slightly and broke the 0-false property (1 tune window,
still-target flags in both sets).

## Drawn errors (PNG = original | result downscaled; videos 1 s before .. 1 s after, 15 fps, h264, ffprobe + full decode ok)
held-out misses: draw/eval/held_miss{1..5}_*.png, draw/eval/vheld_miss{1..5}_*.mp4 (s233 t 132.3-134.4 near 50k px box; 547.9-549.8;
151.8-153.1; 595.8-596.9; 134.5-135.5). held-out false movers off target: none; still-target flag: draw/eval/held_still_t42v_l_s233_f6843.png,
draw/eval/vheld_still_t42v_l_s233_f6843.mp4 (t 423.5-424.0, 9 frames in chunk context).
tune: draw/eval/tune_miss{1..3}_*.png + vtune_miss{1..3}_*.mp4; false mover draw/eval/tune_false1_t42v_l_s217_f2796_t180.8.png +
vtune_false1_t42v_l_s217_f2796.mp4; still flags draw/eval/tune_still_t42v_l_s217_f8850.png/.mp4, tune_still_t42v_l_s218_f6833.png/.mp4.
