# t46 — OFFLINE REFERENCE mover detector, no speed limit (design 055 step T46, 2026-12-19)

Offline only (no twin runs, no robot, no paid GPU, no upstream repo changes). nice -n 19, <= 2 processes,
python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. Keep t42v frames. Outputs small.

## Goal (user 2026-12-19)
An offline algorithm with no speed requirement MUST get the two user clips right:
- POS: t42v_l_s218 sim_t 170-174 (frames 2612-2686): target (orange box) visible, moving from ~171.8 s -> detected as mover
  while it moves (truth speed >= 0.05 m/s and seg44 mask visible); no false movers elsewhere in the clip.
- NEG: t42v_l_s218 sim_t 450-454.5 (frames 7278-7354): target not visible, nothing moves -> no mover reported.

## Acceptance (written before results)
A1 POS: >= 70 % of frames in 171.9-173.6 s with the target mask >= 300 px have a mover region overlapping the target mask
    (>= 30 % of the region inside the 8 px dilated mask, or >= 300 px inside); frames before 171.7 s (target still) and
    the whole clip: no mover region away from the target (region with < 10 % inside the 16 px dilated mask) in >= 95 % of frames,
    and no false region persisting >= 3 consecutive frames.
A2 NEG: no mover region in >= 95 % of frames, none persisting >= 3 consecutive frames.
Both judged with seg44 mask truth + the user's statement, plus visual check of the videos.
Step 2 (no tuning after the gate): one evaluation on all real T42 fixations (diag45 cases 'fix', 98 non-banned in s217/218/233)
and diag45 synthetic windows (synT 110, synS 150, wrong cannot-tell candidates 54), 0.5 s evaluation windows (context +-2 s);
report target found, false movers per window, by depth; compare with E4 / T45c / T45d numbers (§84-§89). ms per frame.

## Method (REVISED after user corrections 2026-12-19, binding)
User: (1) NO neural networks at all (no learned flow / depth); (2) NO depth estimation / rigid 3D scene; (3) half resolution is enough.
Human-like motion perception: the static background moves together as one smoothly varying field when the head turns / translates /
shakes; a mover = coherent region whose motion differs from its SURROUNDING background field and keeps differing in a consistent
direction over many frames (relative displacement grows with lag), while the background's own variation (parallax from small head
translation, shake) stays bounded or follows the camera rhythm.
Per reference frame r (half res 180x320), frames k = r +- L (L up to ~2 s, before and after):
1. frame k pre-warped into r by the SENSOR rotation (emulated sensor pose, diag45 pose45 Re/Ce, infinite-depth homography).
2. classical dense flow (OpenCV DIS) r -> warped k; photometric + in-image validity.
3. background field per lag: robust global affine + robust local median field (large neighbourhood, movers are a minority) ->
   relative motion d_k(x) = flow - background (the image-common motion incl. rotation-prior errors and smooth parallax cancels).
4. per textured pixel, normal component (structure tensor; uniform interior = unknown, never evidence) of d_k vs time tau_k:
   d = a * s_k + b * tau_k, s_k = camera-rhythm regressor (normal component of the translation-induced image direction from the
   sensor translation, no depth value is estimated or used); mover pixel = b significant (z) and growth |b| W >= D0 px, in windows
   centred / before / after. Along-rhythm movers with the camera drifting in one direction = cannot tell.
5. objects: mover pixels -> connected regions (colour zones filled), coherent 2D velocity; temporal persistence over ref frames.
No depth map, no 3D scene, no neural network.

## Files
- ref46.py library, dev46.py dev runs on the two clips, draw / video scripts, q46.sh queue, res/t46.md.

## Status
- 2026-12-19: plan + acceptance written; method revised per user corrections (no NN, no depth, half res); building ref46.py.
- 2026-12-19 dev findings (dev46.py on the 2 clips, step 2 frames; dev/ panels):
  * per-pixel model d_n = rot_k(x) + a(x) s_k + b tau_k: rot_k = per-lag small rotation residual (3 params, prior 1 deg) fitted jointly with
    each point's own rhythm gain a (nuisance, never used as a depth value); background-field subtraction (affine / local median) breaks
    the parallax model when the robot walks (fitted per-lag fields are not proportional to each point's rhythm) -> BG='rot'.
  * BUG found + fixed: pose45 Re has a world-yaw drift (0.1 deg/s since run start, ~45 deg at 450 s) but Ce is in the true world frame ->
    camera-frame translation direction wrong late in runs; Clip rotates Ce by the same yaw (emulated odometry frame).
  * flow error grows with displacement: sigma^2 += (REL |flow|)^2, REL 0.25 (removes walking-parallax false movers on NEG).
  * region test over ALL textured pixels of the dilated region (translation + zoom), z>=6 after CORR 16 inflation, growth >= 2 half px,
    two edge directions, sign agreement. Image ego (essential matrix) tried: worse rotations -> off.
  * state: POS target detected every frame 171.84-172.92 s, misses 173.0-173.6 (moving away, ~1-2 px/s edge motion, partly occluded);
    still-target hits 170.76-171.12 (box shadow / occlusion edge while walking+turning 100 deg/s); NEG: 4 small (<30 px) false regions
    at 450.0-451.0 (walking), none while standing.
  * next: run46.py (per-frame detection on all eval frames) + post46.py (temporal linking: confirmed = chain >= 3 frames; scoring;
    videos), q46.sh queue.
- 2026-12-19 GATE (clips, res/clips46_P3.md, detector frozen after this): added surround-ring test (region growth must differ from the
  ring's by >= max(D0, 0.5 x region growth)). POS: target hit 23/29 = 79 % of moving+visible frames 171.9-173.6 (A1 >= 70 % met), 0 false
  regions away from the target; BUT the still target is flagged 170.76-171.06 s (6 frames, box edge/shadow while the robot walks + turns
  ~100 deg/s) -> reported as unresolved. NEG: 0/76 frames with any mover (A2 met). Videos draw/vid46_t42v_l_s218_t170-174.mp4,
  draw/vid46_t42v_l_s218_t450-454.mp4 (h264, 724x640, left original | right red = detected mover, green = target truth).
- eval queue q46.sh started (logs/Q46.DONE|FAIL; out/TAG.det46.pkl resumable; post46.py eval -> res/eval46_P3.md).
  Remaining after DONE: res/t46.md short table, design doc §90.
- 2026-12-19 DONE: eval res/eval46_P3.md, table res/t46.md, design doc §90 appended. Finished.
