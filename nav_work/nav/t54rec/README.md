# t54rec: fresh held-out twin recordings (2026-12-22), 5 runs, znear 1 cm

Twin camera near plane = 1 cm (microduck_rl dev/local camera.py `model.vis.map.znear = 0.01 / model.stat.extent`, in the code the twin ran; near frames
of t54a show solid boxes at 1-5 cm, no see-through). Truth seg rendered at 1 cm (seg54.py = render44 with SEG44_ZNEAR_M=0.01, as t53/truth53.py).
Seeds 270-276 never used before (used up to 262). All runs 600 s explore time, ~10.2-11.2k frames, JPEG Q92, all frames kept.
Robot start (e/start.py seed): 270 centre (0.07,-0.07), 271 NE (1.79,2.50), 272 SW (-2.66,-2.20), 275 SE (1.94,-1.96), 276 E (2.33,0.33)
(old: s217 (-0.42,1.32), s218 (-3.52,-0.04), s233 (1.50,-2.21)). Mover keys are read by body_server (mover_l_sNNN.json, copies also in t34/mover_l_sNNN.json).

| tag | mover | behaviour | light | robot |
|---|---|---|---|---|
| t54a_l_s270 | 0.70x0.40x0.30 m tan box rgba .74 .52 .26 (floor-like) | 0.15-0.5 m/s, 70 % legs followed by 2-8 s stop, yaw 90 deg/s | default | normal (FOLLOW, tracker sidecar, as t42v) |
| t54b_l_s271 | 0.25x0.12x0.18 m denim-textured box (tex/fabric__denim_fabric_03.png, rep 4) | 0.8-1.5 m/s fast, 30 % stops 1-4 s, yaw 260 deg/s, leash 3 m (stays near robot) | dim warm (scale .55, head .6, tint 1 .9 .75) | normal |
| t54c_l_s272 | 0.30x0.30x0.50 m tall dark box | 0.4-0.9 m/s, EVERY leg followed by 60-150 s stop (false-alarm test) | bright cool, sun dir turned (scale 1.4, tint .85 .95 1.1) | normal |
| t54d_l_s275 STILL | 0.45x0.20x0.25 m floor-coloured box (.76 .54 .27) | 0.3-1.0 m/s, every leg then a 30-120 s stop | default | stands (vx=vyaw=0), head fixed, no tracking (FOLLOW=0) |
| t54e_l_s276 PEER | 0.35x0.25x0.30 m green box | 0.3-0.8 m/s, every leg then a 60-200 s stop (few passes) | default | stands, head scans (below) |
Mover legs are planned live (goals 1-6 m from the mover, within leash of the robot, smooth yaw-limited body, T39), so "along the line of sight" and
"enters/crosses/leaves" happen by chance, they are not scripted. Not varied: scene layout (one apartment scene; no lighting beyond the mover-file "light" key).

## Counts (stats54.py, truth = mover log: moving = >0.1 m/s or >15 deg/s turn; segment = run >= 1 s, gaps < 1 s merged)
| tag | frames | duration s | mover mask >= 30 px | moving frames | moving segments | segments with >= 8 visible frames | longest still period |
|---|---|---|---|---|---|---|---|
| t54a_l_s270 | 10633 | 639 | 2244 (21.1 %) | 8098 (76 %) | 36 | 24 | 8 s |
| t54b_l_s271 | 11195 | 672 | 2157 (19.3 %) | 7537 (67 %) | 73 | 36 | 7 s |
| t54c_l_s272 | 10533 | 632 | 1006 (9.6 %) | 1077 (10 %) | 9 | 3 | 115 s |
| t54d_l_s275 STILL | 10159 | 609 | 58 (0.6 %) | 976 (9.6 %) | 10 | 2 | 107 s |
| t54e_l_s276 PEER | 10314 | 619 | 531 (5.1 %) | 776 (7.5 %) | 5 | 4 | 185 s |
(+1 index.txt per frames dir.) Caveats: s270 has 386 frames where the box fills > 50 % of the image (robot walks into / beside the mover, which has no
collision; camera inside the box possible, as in the old runs: not excluded here, see t53 inside53.py). STILL has few mover views (head fixed, mover
mostly out of view: 2 usable moving segments); PEER 4. These two are mostly a static-scene / residual-motion test, not a mover test.
Runs: 0 falls in all (log_*.txt). STILL/PEER seg: truth19 files are "lite" (only sim_t, key lite=1; truth_17/truth21 need follow rows).

## STILL / PEER mode (code change, vision-rs branch dev, uncommitted: vnav-twin/src/main.rs)
Flag `STILL54=still|peer` (unset = unchanged behaviour). Overrides the commands at the point where robot.move / robot.head are written: robot.move 0,0,0 (velstand
stands, balance controller, servo jitter and sensor model untouched, no camera freezing); head: still = head_yaw 0, head_pitch 0.3 constant; peer =
head_yaw 15 deg * sin(2pi 0.3 Hz t), head_pitch 0.3 rad + 8 deg * sin(2pi 0.4 Hz t), neck_pitch 0.28 rad * (0.5-0.5 cos(2pi 0.25 Hz t)) (STILL54_PEER=yaw_deg,yaw_hz,pitch_deg,pitch_hz,neck_rad,neck_hz).
Also the explore loop no longer goes "home" and ends early when STILL54 is set (waits until EXPLORE_S). Binary: nav_work/target_t54 (built from vision-rs dev HEAD + this patch;
the normal runs used target_t42). Side sway / lean: not possible in the twin without large changes (velstand does not move sideways/backwards, vy ignored);
the only translation source is the head/neck geometry (lever arm of the camera).

## Measured residual camera motion (meas54.py, head camera pose from logged trunk pose + joints, 15 Hz, t >= 40 s; logged pose is sampled ~50-120 ms and spline-interpolated, so
sub-0.1 mm / sub-0.02 deg values are at the resolution limit)
- STILL (t54d, 8732 samples): frame-to-frame translation median/p90 0.07/0.11 mm, rotation 0.02/0.04 deg; 1 s window peak-to-peak 0.26/0.31 mm, 0.08/0.11 deg;
  5 s window 0.53/0.59 mm, 0.14/0.16 deg; over the whole 580 s: position spread about the median 13/24 mm median/p90 (slow drift, 50 x 16 mm horizontal, height 0).
  So the twin's standing sway is almost nil; "natural residual sway" is far smaller than a real robot's (the twin has no payload/floor compliance noise beyond the controller).
- PEER (t54e, 8866 samples): frame-to-frame 1.6/2.3 mm, 1.5/2.2 deg; 1 s window p2p 20/27 mm, 17/25 deg; 5 s window p2p 33/34 mm, 32/34 deg.
  Camera translation baseline from the scans ~ 33 mm (5 s window, p2p); the neck_pitch term seems to add nothing (same value with neck 0.15 rad in the smoke test and 0.28 rad in the run),
  so the baseline is the head yaw/pitch lever arm only. Parallax is small (3 cm) compared with a walking robot.
- (for scale, normal run t54a 40-200 s: frame-to-frame 5.4/19 mm, 3.8/8.3 deg.)

## Layout and evaluation
- t54rec/runs/TAG_frames/NNNNNN.jpg + index.txt (upright 360x640), TAG.jsonl (robotd/body log, "cs" rows = trunk pose + joints), TAG.mover.txt (sim_t x y yaw mode, 20 ms), stamps_TAG.txt, TAG.sync.json, logs.
- t54rec/seg/TAG.seg44.npz (sim_t, pok, npx, mb, pb, front, rend, off, bits; same keys as t53/seg), t54rec/truth/TAG.truth19.npz (sim_t [+ box truth for the 3 normal runs]).
- Same file naming as t53/runs and t53/seg; tags t54a_l_s270 t54b_l_s271 t54c_l_s272 t54d_l_s275 t54e_l_s276.
- Re-check: `~/MicroduckLab/.venvs/vision-sim/bin/python t54rec/stats54.py TAG...`; `... t54rec/meas54.py TAG [t0 t1]`.
- Evaluation: the t53 e47/e51 scripts hardcode TAGS ['t42v_l_s217','t42v_l_s218','t42v_l_s233'], t53/runs, t53/seg and need diag45/out/TAG.pose45.npz + TAG.cases45.json
  (diag45/pose45.py TAG; reads t34/runs and seg44/seg, fixation-case lists: not produced here). To evaluate: add the new tags to TAGS/SETS in a copy of eval51.py
  (e.g. SETS held2=[...]), point the run/seg paths to t54rec/runs and t54rec/seg (symlink t53/runs/TAG* -> t54rec/runs/TAG* and t53/seg/TAG.seg44.npz is the least invasive),
  and run diag45/pose45.py for the tags (needs seg44/seg/TAG.seg44.npz: symlink t54rec/seg there; pose45 reads the same-named files from t34/runs). Not run by me.
## Process notes
Queue t54rec/q54.sh (record -> post -> seg -> move; trap EXIT writes FAIL; watchdog kills a run with no frame in 150 s). Incidents: first queue died on a zsh unmatched glob after
t54a's seg (files moved by hand); s271 hung once because MuJoCo rejects JPEG mover textures (now PNG copy in t54rec/tex). Disk used: runs 1.6 GB, seg 2.7 MB, truth 20 MB.
