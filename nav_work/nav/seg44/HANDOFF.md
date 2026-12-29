# seg44 — segmentation truth for twin runs (design 055, 2026-12-18)

Goal: replace the projected truth box (TRUTH=v19: box-colour pixels inside the projected outline) by an offline MuJoCo
segmentation render of the target from the logged poses. Reason: near the target the projected box is huge (w>360 or h>640,
~37 % of kept3 frames in t34s/t42f) and the colour test is unreliable there (§79 4b).

## Plan
1. render44.py TAG: scene_apartment.xml + the twin mover body (mocap box, size/rgba from t34/mover_l_sSEED.json, as body_server.py
   build_world). Per frame (index = truth19 frame index, render sim time = truth19 sim_t = stamps file):
   - robot qpos = cubic spline of the twin truth reads (jsonl cs: st, trunk, q, tq[:14]; every 60-120 ms) at sim_t (t15/fk_real.py logic);
   - mover pose = linear interp of TAG.mover.txt (sim_t x y yaw, 20 ms) at sim_t;
   - head_camera with the twin's 180 deg turn (sim/camera.py), 640x360 segmentation, rotated to the 360x640 portrait image;
   - frames whose near-plane-clipped box projection misses the image are not rendered (empty mask);
   - free props (obj_/ball_) at their start pose (their pushed positions are not logged) -> small occlusion error possible.
   Output seg44/seg/TAG.seg44.npz: npx (mask px), bbox of mask, projected box bbox (clipped geometry, for hidden-target scoring),
   cropped packbits masks. No rival in twin runs (one mover).
2. Alignment check on saved frames (t42v_l_s217/s218 full frames): original | mask outline, measure offset of mask edge vs
   visible box-colour edge (px). Draw every misaligned frame to seg44/draw/.
3. rescore44.py ARM.. : visible / on / kept3 / fk / AW-per-tracked with mask truth, side by side with old v19 box truth,
   plus label rule (user): a stopped target is a target only if seen moving >= 0.5 s in the 3 s before the stop and stopped < 3 s.
   Arms t34s, t42f (24 seeds, t42b/q42b.sh), t42g if logs/Q42B.DONE exists.
4. design doc §83.

## Rules / checks
- nice -n 19, ONE process, MUJOCO/OMP threads 1; never start twin/duck-sim; do not touch t42b files or t34/runs being written.
- on (mask) = tracking & a target mask px within 25 px of the track point; hidden (npx<40) target: inside projected box bbox + 10 px.
- visible = mask >= 40 px. No cannot-tell frames with mask truth.

## Status 2026-12-18 17:40 — done for t34s / t42f (queue q44.sh, logs/Q44.DONE)
Files: render44.py (segmentation render), align44.py (alignment check), rescore44.py, q44.sh; seg/TAG.seg44.npz (48 runs, 32 MB);
res/align44.txt + align44_sum.txt, res/rescore44.txt + rescore44_ARM.json; draw/ (ok_* examples, mis_* = every misaligned frame).
Findings while building:
- render offset: the twin frame shows the pose ~6 ms BEFORE its stamp sim time (full-frame phase shift median 0.13 px at -6 ms vs 0.31 at 0,
  p90 2.3 vs 4.5) -> render44 default SEG_OFF_MS=-6. Portrait = np.rot90(render, 3).
- first truth read comes ~8 s after the first frame (robot getting up): those frames (~135/run) have no pose -> pok=0, cannot-tell.
- cv2.phaseCorrelate with a window modifies its inputs in place (pass copies). Two mujoco.Renderer in one process (or RGB/segmentation
  toggling on one) garbles renders on this Mac: masks are rendered alone in render44 (0 retries in 48 runs); align44's RGB panel is garbled
  on some frames (those have phase response < 0.2 and are left out of the full-frame stats).
- Target edge vs box colour (102 frames with mask, 2 runs): best shift median 1.0 px, p90 2.2, IoU median 0.96. 7 flagged: 3 are the colour
  test's fault (table side / static box counted as box colour), 4 are 2-8 px shifts during fast turns (spline between 60-120 ms reads).
t42g (when t42b/logs/Q42B.DONE exists):  cd ~/MicroduckLab/nav_work/nav/seg44 && ./q44.sh   (skips existing npz, adds t42g, rewrites res/rescore44.txt)
