# Online lite pipeline — design draft (2026-11-16)

Goal: the robot's online vision at 10–15 fps on its own RK3566 (4× Cortex-A55 + NPU), no external computer.
Budget: ≤ 50–65 ms per frame on the M1's efficiency cores (proxy; robot ≈ E-core × 1.5–2), all parts together.
The present pipeline (baseline 039: 1.2–2.8 s/frame on E-cores) becomes the offline teacher, run during rest.

## Measured part costs (E-cores, 360×640 unless noted)
| part | ms |
|---|---|
| grey + blur | 0.4 |
| previous frame aligned by H + difference (360×640 / 180×320) | 1.7 / 1.2 |
| background-model compare, colour, + components | 13.9 (grey, 180×320: est. 2–4) |
| 200 features found | 7.6 |
| LK flow, 200 points | 2.9 |
| camera motion by RANSAC | 0.3 |
| current follower (OpenCV MIL) | 109 — too slow, replaced |
| surface net on CPU (90×160) | 36 — moves to the NPU |

## Parts and budget (E-core ms)
1. Preprocess: grey, blur, a 180×320 copy — 1
2. Camera motion: features kept and tracked with LK (new ones found only every few frames or where too few), RANSAC
   homography checked against the head kinematics / IMU — 4–6
3. Change detection: (a) previous frame aligned by camera motion, difference; (b) difference to the environment's
   learned still background for this head pose (once learned) — 3–5
4. Candidates: changed blobs, each carrying sparse LK points; a candidate is a solid when its points move together
   (one rigid / affine motion explains them), its outline persists and its texture is carried over several frames;
   rain, running water, smoke (points not carried, outlines not persisting) never become candidates — 3–6
5. Target follow: LK points on the target, motion predicted; outline from the change mask within where it can be
   (contiguity), refreshed from the NPU net; replaces the MIL follower — 3–5
6. NPU student net (surface: floor / object / light; later solid / boundary), every 2nd–3rd frame — CPU ≈ 1–2
   (feeding and reading), NPU time in parallel
7. Obstacle map: ToF zones (already classified on the robot: floor / hit), parallax of tracked still points,
   floor plane; 5 cm grid around the robot (2–3 m), carried by odometry — 1–2
8. Rules: switch to a ~2× faster rival, 3 s stop hold, give up after 1 min within 1 m of a centre (never relock while
   it stays), TV zones ignored, back off when too close (obstacle map first) — < 1
9. Recording for offline learning: periodic short clips even when nothing moves; event clips with a daily quota;
   repeated false alarms at one place keep few examples — < 1
Total ≈ 20–35 ms CPU on E-cores → robot ≈ 30–70 ms → 15 fps plausible, 10 fps with margin.

## Offline (during rest / charging, on the robot)
Present pipeline and slower ones as the teacher on stored clips (whole resolution, many frames, past and future):
moving / still per pixel, which parts move together, solid or not. Environment model updates (statistics, no
network): still background per head pose, floor, reflective and light-changing places, false-motion zones (TV),
furniture / walkable map. Student net trained on CPU (small), kept only if better on a fixed validation set;
every update archived for rollback.

## Language
Prototype each part in Python and time it on E-cores; the final online code in Rust (the robot's software is
Rust: tofd, kinematics ToF classification, odometry, duck-detect on the NPU). The offline teacher may stay Python
if the robot's system allows it (to check when the robot arrives).

## First day (no environment model yet)
Change detection is only (a): aligned frame differencing, as the old blob path; candidates must still pass the
solid test over several frames. Expect a low lock rate at first; learning brings it up.

## Order
1. Prototype parts 1–5 in Python on recorded sim runs; time on E-cores; measure lock / wrong-lock against the
   truth on the same seeds as baseline 039 (rooms 310/320/321 and the tuning worlds).
2. Environment model (still background per head pose) from earlier recordings of the same room: its effect on
   same-coloured still things.
3. Obstacle map (part 7) in the robot repo's apartment scene.
4. Recording + offline teacher + student update loop, simulated over many days.
5. Port the online parts to Rust.

## Open
- Head-pose-indexed background in a moving robot: pose drift; compare with the sensors' own pose estimate.
- The NPU's real speed for our net (duck-detect's duck-bench measures it on a real board).
- Python and its packages on the robot's OS.
