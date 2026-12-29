# Full-loop compute budget on the robot — draft (2026-11-17)

Goal: everything the robot needs to follow the fastest moving thing on its own board (Radxa Zero 3, RK3566: 4x Cortex-A55
1.8 GHz + NPU 0.8 TOPS INT8, one core), at the same time: walking, sensors, obstacle recognition and avoidance, tracking with
the head and with walking forward / back / turning; and from what is left, the largest network that still runs in real time.

Sources: robot repo survey (docs and source, nothing run on a board), measured duck-detector numbers, our E-core timings.

## 1. What already runs (repo)
| process | rate | cost |
|---|---|---|
| robotd: motors, walk policy (ONNX on CPU, MLP 61-512-256-128-14, ~0.2 M MAC -> well under 1 ms), safety, kinematics, odometry, gaze IK | 50 Hz | bus I/O ~5 ms per 20 ms tick (mostly waiting); CPU share NOT measured on a board |
| mediad: camera (rkisp, UYVY 720p30), H.264 on hardware, WebRTC | 30 fps | 6.1 % of a core idle with camera |
| tofd: VL53L8CX 8x8, 45 deg x 45 deg FoV | 15 Hz | ~0.5 % (head IMU +4.5 % when on) |
| duck detector (yolo11n 320x320 INT8, NPU), in mediad | 2 Hz (thermal cap) | 25.7 ms p50 / 58.4 ms p95 per frame, 20.7 ms CPU per frame (CPU letterbox included) |
No core pinning, no RT priority, no CPU budget doc. Follow / avoidance / mapping not built (roadmap M9, unstarted;
maploc in flight).

**Thermal is the binding limit, not only time:** above ~95 C the CPU drops to 408 MHz of 1800. The duck detector run
unthrottled reached 95 C; at 2 Hz the board ended at 63 C. Sustained load (CPU and NPU) must therefore stay well below
what fits in time alone; to be measured on the board (`robotctl health`: cpu_temp_c, cpu_throttle).

## 2. Our lite tracker now (M1 efficiency cores, one thread; robot estimate x1.5-2)
| part | wood_circle median (p90) | boxes room median (p90) |
|---|---|---|
| preprocess | 2-4 (6) | 1-4 (5) |
| camera motion (LK 150 pts, RANSAC, rotation fit) | 15-21 (27) | 12-20 (28) |
| change (aligned half-size difference) | 6-9 (11) | 6-10 (11) |
| candidates (incl. edge points) | 12-13 (18) | 15-16 (21) |
| target (colour, regions) | 14-15 (24) | 20 (30) |
| **total** | **64 (85)** | **65 (89)** |
-> robot ~95-130 ms per frame on one core: 7-10 fps single-threaded. Python overhead is part of it (the rotation fit's
numeric Jacobian, per-blob loops); a Rust port should be faster, by how much is a GUESS until measured.

## 3. Budget (target 15 fps = 66.7 ms per frame; 10 fps fallback)
Cores: 1 core kept free for robotd's 50 Hz loop and the system (the repo's stated aim: "a duck walks well while it is
also looking at something"); our loop gets at most 2 cores, run as a 2-stage pipeline (+1 frame latency):

| part | where | budget per frame |
|---|---|---|
| camera frame 720p -> 360x640 portrait, rotation | RGA (hardware) | ~0 CPU |
| A1 camera motion from sensors + LK check | core A | 15-25 |
| A2 change detection | core A | 6-10 |
| A3 obstacle map: ToF zones (already classified floor / hit in tof.rs) + floor contact per image column from the net's floor map + parallax of the still LK points (already tracked in A1) with odometry; 5 cm grid, 3 m around, carried by odometry | core A | 2-4 |
| B1 candidates + target follow (net mask instead of the costly regions once the net is there) | core B | 20-35 |
| B2 behaviour: head via `robot.look` (gaze IK on the robot), body via `robot.move {vx, vyaw}`: keep the target in a distance band, turn the body when the head nears its yaw limit, back off when too close (checked against the obstacle map first), avoidance by sampling (vx, vyaw) over ~1 s against the map; rules (switch 2x faster, 3 s stop hold, give up after 1 min within 1 m, never relock there, TV zones) | core B | 1-2 |
| net feeding / reading its outputs | core B | 2-5 |
| recording clips for offline learning (hardware H.264) | mediad | ~1 |
Core A ~25-40 ms, core B ~25-45 ms on the robot IF the Python numbers above hold after the Rust port with the net taking
over the outline; at the robot's x1.5-2 today they do not fit 15 fps, they fit ~10 fps.

## 4. The network: the largest that fits
Constraint per inference: time T_npu, at rate f (every frame 15 Hz, or every 2nd 7.5 Hz); NPU duty f x T_npu <= D,
where D is the thermal share to be found on the board (assume 30 % until measured; the duck detector at 2 Hz is ~3 %).
- every 2nd frame (7.5 Hz), D = 30 %: T_npu <= 40 ms; D = 50 %: <= 66 ms.
- every frame (15 Hz), D = 30 %: T_npu <= 20 ms.
Speed per MAC from the one point we have (yolo11n 320x320 ~0.8 GMAC, 25.7 ms p50 incl. CPU parts): ~0.03-0.08 GMAC/ms
-> T_npu 40 ms ~ 1.2-3.2 GMAC per inference. The surface net now is 0.17 GMAC (90x160, 53 k params): 7-19x room.
Plan: a family of the same net at several widths / input sizes (e.g. 0.2, 0.5, 1, 2, 4 GMAC); train the largest few;
choose by measured NPU time at sustained temperature on the board (rknn toolkit needs Linux: conversion and timing wait
for the board, or a Linux machine). Until then, the CPU ONNX fallback for development.
Input: the frame plus the frame before carried by the sensors' camera step (motion visible to the net); output: moving
solid / floor / object / light per pixel at 1/2 or 1/4 size.

## 5. Order
1. Training data in simulation labelled from the TRUTH (user 2026-11-17): new procedural scenes (seeds 1000+), moving solids /
   floor / still objects from segmentation; the 40 existing runs never used. Real robot later: offline baseline as teacher.
2. Net family trained on them on the M1 (no GPU cost); pixel accuracy against the truth on unseen worlds.
3. Lite tracker with the net mask instead of colour regions; lock / outline against baseline 039 on unseen seeds; E-core time.
4. Obstacle map + behaviour (follow, turn, back off, avoid) in the robot repo's apartment scene, closed loop in sim.
5. Rust port; board measurements (CPU per part, NPU time per net size, temperature over 10 min) decide the net size.

## Open
- robotd's real CPU share and the walk policy's time on the board (the repo has `policy-rehearsal` to measure it).
- Sustained temperature with our loop + NPU duty; whether a heatsink / fan is fitted.
- Camera: IMX219 ~62 deg HFOV on the Zero 3W (mounted 90 deg) vs the sim camera.
