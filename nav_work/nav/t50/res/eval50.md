# T50 offline reference mover detector: evaluation (frozen dev V3, 2026-12-20)
Frozen (eval50.FROZEN): T49 W2 + ZSH=3 ZSHM=6 CARRYZ=1 (leak fix) + INT + LRING + RRMAX=10.5 + BANC (user rule c) + LDIR. OWN=3, PARA, APER dropped.
Scorer: user rule (a): truth yaw rate from the mover log (render44.mover_track, which pose45 reads), +-0.1 s central difference; moving = translation > 0.1 m/s OR |yaw| > 15 deg/s;
must-find = translation-moving only; spin-only frames: detected = right, missed = neutral; leak blobs still count. Tune = s217+s218 (+ user clips), held-out = s233 (run once, frozen).
Gate (user clips): PASS. Clip 1 (t170-174): 0 false, 0 leak blobs, start 2635 = 4 frames before the translation onset 2639 but inside the box's in-place spin (spin from 2615; 89 deg/s at 2635) -> right under rule (a); middle misses 0; IoU median 0.823; end 3 frames early. Clip 2 (t450-454): nothing labelled.

## Absolute bar (any criterion < 100 % = FAIL)
| criterion | tune (s217+s218) | held-out (s233) |
|---|---|---|
| 1. 0 false movers while nothing moves (windows) | 329/329 100 % | 97/97 100 % |
| 1b. no wrong still-target flag (rule 5 + rule a) (frames) | 270/270 100 % | 137/137 100 % |
| 1c. 0 leak blobs (frames without blobs) | 3982/4005 99.4 % (5 events) | 2037/2097 97.1 % (5 events) |
| false-mover objects inside target windows | 0 | 2 (24 frames) |
| 2. every visible moving segment found | 32/54 59.3 % | 39/56 69.6 % |
| 3. start within 3 frames of the onset | 3/3 100 % | no valid onset |
| 4. <= 2 frames missed at the stop/end | 23/32 71.9 % | 27/39 69.2 % |
| 5. 0 middle misses (segments) | 31/32 96.9 % | 36/39 92.3 % |
| 6. outline IoU median >= 0.7 | pass | pass |
| rule (a) spin-only frames detected (right; misses neutral) | 25/76 | 4/26 |
| ms/frame (offline, 2 procs, flows on the fly) | 742 | 878 |
=> bar FAILS on both (recall 2/4/5, leaks 1c; held-out also 2 false objects).

## Per-error cause table (videos in /Users/samsung-pc/MicroduckLab/nav_work/nav/t50/draw/eval)
| error | where | cause |
|---|---|---|
| held false 1 + leak 2/3 | s233 2309-2357 | static red rug band right below the moving box flagged (carried/zone fill joins the textureless band whose edges are occlusion boundaries; moves with the camera turn) |
| held false 2 + leak 1 | s233 6577-6583 | near fast box (0.94 m/s): region fill leaks into the wall zone above the box (shared-boundary zone merged) |
| held leak 4 | s233 10349-10354 | not inspected (658 px blob) |
| held leak 5 | s233 7191-7199 | not inspected (211 px) |
| tune leak 1/2/4 | s218 6273-6277 | target box fills almost the whole view; fill spills to the image-border zones (12k / 8k px blobs, single frames) |
| tune leak 3 | s217 7472-7484 | detection = orange box, truth mask = floor patch below it: either the box is a static object (false) or the truth mask is wrong; needs a truth check |
| tune leak 5 | s218 6264-6271 | not inspected (257 px) |
| misses | tune 22 segs, held 17 segs | not diagnosed per case; worst listed in eval50_{tune,held}.md (near frame-filling boxes 42-68k px, small/fast far movers 500-2300 px) |
Re-score of T49 (rs49.log): every T49 still flag is OK under rule 5 + (a) (s218 8753-8760 = box spinning at 150 deg/s).
Rule (c) (ban spot after 3 s spin in place) is on but never triggered: the longest spin-in-place in tune truth is 1.3 s.
