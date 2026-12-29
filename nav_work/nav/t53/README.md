# t53 — step 1: re-render the near-plane-clipped twin frames (2026-12-20)

User-approved step 1 (status-2026-12-19): re-render old twin frames with znear 1 cm from logged truth poses, compare unclipped
re-renders with the recording first, only then build fixed frames (NEW files, originals kept) and evaluate without exclusion.

## 1a. Does a re-render reproduce the recording? (cmp53.py, logs/cmp_s*.log, draw/cmp_*.jpg)
- vision-sim venv has MuJoCo 3.17.0, the twin (microduck_rl/.venv) 3.10.0. With 3.17: grey MAD median 13.7 (floor texture
  sampling + shading differ). With the twin's 3.10.0 (rend53.py, UYVY chain as sim/camera.py, cv2 UYVY decode, rot90 k=3):
  MAD median 2.0-3.0 (s217/s218/s233), blur5 MAD 1.2-1.4, phase shift median 0.1-0.6 px, p90 1.0-2.0 px. Recording = JPEG Q92 4:2:0.
- Remaining differences: (a) pose spline error (truth reads every 60-120 ms): whole-frame shift 1-5 px on fast turns;
  (b) pushed props (ball s233 6650/9423, cylinder s218 7205) are rendered at their START pose (pushes are not logged).
  -> whole-frame replacement is NOT acceptable; only the clipped region is replaced.

## 1b. Which pixels were clipped? (scan53.py, rend/TAG.scan53.npz, rend/TAG/f*.npz)
Every frame with a known pose rendered at default znear (0.142 m) and at 1 cm (twin MuJoCo); differing pixels = clipped.
Opened 3x3, blobs >= 30 px (1-px lines/speckle = depth precision, not clipping).
- The old near plane also clipped WALLS / FURNITURE, not only the mover: s217 8661-9616 (60 s, robot right at a wall),
  7083-7105, 9801-9973 etc. Box-only clip list (t52/clip52.py) had ~90 s217 frames; fixed now: s217 1654, s218 158, s233 1.
- Camera INSIDE the mover box (mover has no collision, passes through the duck; inside53.py): s217 3213, 7817-7831;
  s218 5681-5736, 5739-5744, 5746-5753, 5762-5782; s233 none. Cannot be fixed by any render -> stays excluded (+-2).
- Frames without a known pose (first ~8 s, pok 0) cannot be re-rendered (as before).

## 1c. Fixed frames (compose53.py v2, runs/TAG_frames; other frames symlink to t34/runs)
Replaced region = clipped pixels + WHOLE mover box (where it is at 1 cm and at default) + clipped static geoms within 40 px
(seg53.py geom maps). v1 (clipped pixels only) made a false notch where the mover's own pose error disagreed with the original
edges (s218 5352) -> v2. Alignment of the render to the original: least band residual of {none, phase correlation, ECC
translation}; ring 4 px around the region replaced where original differs > 30 (leftover clip seam). JPEG Q92.
Band residual after alignment median 0.36 / 0.56 grey (s217/s218). Checks: draw/fix_*.jpg, draw/fix2_s218.jpg,
videos draw/vid53_s218_6255.mp4, vid53_s217_7470.mp4, vid53_s218_5310.mp4 (original | fixed | replaced region).

## 1d. Truth (truth53.py -> seg/TAG.seg44.npz): seg44 masks at 1 cm. |dpx|>50: s217 482 frames (383 fewer px: near walls now
occlude the box), s218 155 (all more px), s233 1.

## 1e. Evaluation (qeval.sh): T47 and T51 frozen detectors on fixed frames, T51 scorer, exclusion = camera-inside-box only.
Copies e47/ e51/ e47r/ (paths -> t53/runs, t53/seg; e51/core51 skips t48/cache flows within 30 frames of a fixed frame).
Clean chunks (no fixed frame within +-30) copied from t47/out/eval47 and t51/out/eval51 (112/130), dirty 18 chunks (3653 frames)
re-run. Results: logs/post47r_*.log, e47r/eval47r_*.md, e51/res/eval51_*.md.

## 1e results (2026-12-20 16:30; e51/res/eval51_*.md, e47r/eval47r_*.md; old = t51/res, t52/rescore47)
| | T51 tune old -> fixed | T51 held | T47 tune old -> fixed | T47 held |
|---|---|---|---|---|
| 1 no false mover while nothing moves | 330/330 -> 338/340 (99.4 %) | 97/97 unchanged | 330/330 -> 340/340 | 97/97 unchanged |
| 1c leak-free frames | 99.5 -> 99.2 % (3950 frames) | 98.5 % | 99.7 -> 99.7 % | 99.9 % |
| 2 segments found | 32/51 62.7 % -> 26/48 54.2 % | 40/56 71.4 % | 16/51 31.4 % -> 13/48 27.1 % | 23/56 41.1 % |
| 4 end <= 2 missed | 75.0 -> 61.5 % | 75.0 % | 81.2 -> 69.2 % | 78.3 % |
| 5 no middle miss | 100 -> 96.2 % | 95.0 % | 100 -> 100 % | 100 % |
| IoU median (hit) | 0.813 -> 0.822 | 0.820 | 0.791 -> 0.792 | 0.693 |
Held s233 unchanged (1 fixed frame, not in a scored window). Scored tune frames 3865 -> 3950 (clip exclusion dropped, only
camera-inside-box excluded: s217 24, s218 102 frames).
New T51 false: s217 8826-8880 (2 windows) = the background strip (curtain) beside a wall < 14 cm from the camera whose edge
sweeps fast (robot turning at the wall; in the old frames this wall was cut away and see-through). CONTROL (ctl53.py): the same
chunk with every frame fully rendered at 1 cm (no composite seams) gives the same false strip (40 vs 30 frames with >= 30 false
half px; old clipped frames 81) -> a real detector weakness (near-occluder parallax), not a fix artefact. draw/ctl_s217_8830.jpg.
T47 keeps 0 false frames on the fixed frames.
