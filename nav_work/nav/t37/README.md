# T37: breakdown of ALL c3m3 wrong-lock frames on the twin (offline diagnosis only, 2026-12-16)

No new tracker runs, no GPU, no training. Base: c3m3 replay rows `t29/out/TAG.trk_rp_c3c.jsonl` + scores `t28/sc/frames_TAG_rp_c3c_v19.npz`,
12 tuning recordings (t9b/t9f1/t9f2/t9f12 x s37/39/42). W = tracked & not on target (AW). Tracked 18644, W 9241 = 49.6 % (rec-mean 50.4 %).

Scripts (all in t37/):
- `ana37.py`: per-frame facts -> `res/fr37_TAG.npz`. Visibility reason (truth), lock birth route (segl29 logic), born wrong vs slid,
  MuJoCo ray cast of the lock pixel through `scene_apartment.xml` (truth camera pose `t19/res/rs_TAG` Rt_cv/Ct; robot geoms excluded;
  alignment checked by eye on two frames), surface edge flag (3x3 grid over the lock box), near-target flag (40 px / 0.5 m), raw-net
  false-blob chain under the lock (diag33 logic, long = >= 23 net frames), net px in the lock box, camera turn rate, time since target last visible.
- `sum37.py`: tables -> `res/sum37.md`, `res/sum37.json`, `res/seg37.json` (wrong segments). `ext37.py`: combined oracles, turn gates, hold.
  `ws37.py`: world-static lock cue (realistic pose Rr_cv/Cr and truth). `conf37.py`: target-absent false-lock rate, confirmation delay.
  `defer37.py`: deferred birth during fast turns. `union37.py`: OR of three gates. `draw37.py img|vid`: pictures and clips.
- Run order: ana37 -> ext37 (runs sum37) -> ws37 -> conf37 -> defer37 -> union37 (each appends to res/sum37.md) -> draw37.

## Main numbers (shares of W; % of tracked = share x 0.496)

| breakdown | classes |
|---|---|
| target visibility | **not visible 86.8 %** (behind camera 43.6, out of view 36.0, occluded 4.2, cannot-tell 3.0), visible 13.2 % |
| birth route | ACQ chain force 60.2 %, own net birth 35.2 %, memory relock 4.7 % |
| start | **born wrong 73.4 %**, slid off a correct lock 26.6 % |
| primary class (what it is on) | furniture/prop/landmark 29.7, SHOLD hold left behind 16.5, near target (slide/part/shadow) 13.1, plain floor 12.1, long false-blob chain (>= 23 net frames, still object) 11.2, wall 9.0, floor boundary 7.4, none 1.1 |
| surface under the lock (all W) | floor 35.0 (incl. floor boundaries 11.0), furniture/prop 43.3, wall 20.5, mirror 0 |
| net under the lock | no net px in box 46.2, false blob chain < 23 27.8, false blob >= 23 12.1, net px next to the target 13.9 |
| camera turn at lock birth | **>= 60 deg/s 58.8 %**, 30-60 13.4, 10-30 12.7, < 10 15.1 (births >= 60 deg/s: 379 wrong vs 117 right) |
| time since target last visible | visible now 13.2, <= 2 s 22.7, 2-5 s 11.2, 5-10 s 11.0, 10-30 s 24.8, > 30 s / never 17.1 |
| segments | 826 wrong segments, median 4 frames; segments >= 1 s (19.5 %) carry 68.6 % of W, >= 3 s (6.4 %) 38.0 %, >= 10 s 5.9 %; longest 10 % carry 50.4 % |

Target-absent time dominates: the target is not visible in 84 % of all frames (103373 / 123474), and 7.8 % of those frames carry a false lock.
48.6 % of tracked frames are while the target is not visible (88.6 % of them wrong). For AW/trk < 5 % at today's 9403 on-target frames W must
be < 495, i.e. about 19x fewer wrong frames.

## Oracle removal (frames become untracked)

| removed perfectly | AW/trk pooled (rec-mean) |
|---|---|
| none (base) | 49.6 (50.4) |
| one primary class: furniture/prop / hold / near / floor / longchain / wall / floor boundary | 40.9 / 45.1 / 46.1 / 46.4 / 46.6 / 47.2 / 47.7 |
| all W while target not visible | **11.5 (12.8)** |
| all W while target behind / out of view | 16.7 (17.9) |
| born-wrong W / slid W | 20.8 / 41.9 |
| chain-route W | 28.1 (30.1) |
| W segments >= 1 s | 23.6 (25.3) |
| hold W | 44.6 |

Even removing every target-absent wrong frame leaves 11.5 %: the visible-target wrong frames (mostly slides next to the target) must also fall to about half.

## Earlier attempts, frame-wise against c3m3 W (share of each class no longer wrong; new wrong frames)

| arm | near | hold | longchain | floor_e | floor | wall | object | all removed | new W |
|---|---|---|---|---|---|---|---|---|---|
| T28 s3 chain gate | 8 % | 42 % | 21 % | 28 % | 25 % | 12 % | 22 % | 23.3 % | 43 |
| T29 tof | 1 % | 12 % | 16 % | 9 % | 22 % | 2 % | 5 % | 9.0 % | 28 |
| T29 nt4 noise unit | 11 % | 35 % | 33 % | 27 % | 34 % | 16 % | 21 % | 25.1 % | 54 |
| T34 tv5 static memory | 8 % | 2 % | 16 % | 2 % | 6 % | 3 % | 8 % | 6.8 % | 238 |
| T30 d4 | 10 % | 35 % | 33 % | 26 % | 32 % | 14 % | 19 % | 23.8 % | 313 |

All earlier gates cut at most a quarter, spread over all classes; none targets the turn-born or the target-absent case directly.

## "No lock without motion evidence for k s"

The tracker already drops a lock after <= 3 s without net px in its box (no tracked frame has > 3 s since support).
Lock-level rule (net px in the lock box): k = 2 s removes 3.5 % of W (fk 64.3 -> 64.1), k = 1 s 14.0 % (fk 61.5), k = 0.5 s 22.7 % (fk 57.8; AW 46.6).
Frame-level rule (no raw blob anywhere): <= 8.2 % of W. **It does not remove most target-absent frames**: 55 % of target-absent wrong frames
have net px in the lock box and 75 % have a raw blob somewhere in the frame; the false locks are evidence-backed (false blobs) and short.
Confirmation delay (lock reported after D s) is also poor: D = 0.33 s removes 29.5 % W but fk 57.0; right locks are short too.

## Gates and cues checked (estimates; frames dropped become untracked)

| rule | W removed | fk (base 64.3) | AW/trk |
|---|---|---|---|
| deferred birth: lock born at turn >= 60 deg/s not reported until turn < 30 | 38.4 % | 58.2 | 40.6 |
| same 90 / 30 | 15.4 % | 62.1 | 46.6 |
| whole lock dropped if born at turn >= 60 | 58.8 % | 51.9 | 33.5 |
| world-static lock (realistic pose, 0.67 s: world ray rate < 3 deg/s and foot speed < 0.08 m/s) | 27.2 % | 58.7 | 45.1 |
| hold rows after the camera turned > 22.5 deg since the hold began | 7.8 % | 62.9 | 48.5 |
| OR of nt4 + world-static + deferred birth 60/30 (`union37.py`; nt4's own on losses counted) | 70.3 % | 52.2 | 27.9 |

World-static cue AUC (on > wrong) 0.66, 0.72 against moving-target frames; foot speed AUC 0.71; realistic and truth pose give the same.
Turn rate now: on-target median 20 deg/s, wrong 50 deg/s; P(wrong | tracked) 0.45 at < 10 deg/s, 0.64 at 60-90, 0.74 at >= 90.

## Pictures (draw/, middle frame of the longest segment of each class; left original, right green truth / magenta raw net mask / red lock)

- `object_t9f1_l_s37_f2641.png`: camera still, target behind the camera; chain-forced lock on the dark red strip of a cabinet next to a still blue ball the net flickers on.
- `hold_t9f12_l_s37_f1888.png`: SHOLD hold point left on the top edge of a near wall after the target went behind the camera; net blob on the edge.
- `near_t9b_l_s37_f7705.png`: lock slid from the target onto a still red cube next to it (target just out of view); net mask covers the cube (chain 65).
- `floor_t9f2_l_s39_f7116.png`: lock on a lit floor band at a yellow/green floor junction; large net blob on the floor; target behind the camera.
- `longchain_t9f1_l_s39_f6360.png`: lock on the top edge of a purple panel against the wall (chain 71 net frames); target out of view.
- `wall_t9f1_l_s42_f2517.png`: lock box on a wall/floor corner with no net px (kept), target occluded.
- `floor_e_t9b_l_s37_f7155.png`: lock on a table-leg foot next to the still red cube (net on the cube), target behind the camera, still.

## Clips (vid/, H.264 avc1 720x718, segment -2 s .. +2 s, checked by extracting frames)

- `w37_t9f1_l_s39_f6246-6475.mp4` (230 wrong frames): after a turn in the purple-carpet room an own net lock is born on the top edge of a purple panel (big persistent net blob) and is kept ~15 s while the target is behind / out of view; it ends on a dark furniture corner beside a green ball.
- `w37_t9f1_l_s37_f2560-2722.mp4` (163): camera still (0 deg/s), target behind the camera; a chain-forced lock sits on the small red strip of a cabinet beside a blue ball for ~11 s while the net flickers on ball and strip.
- `w37_t9b_l_s39_f1134-1284.mp4` (151): a memory (SHOLD) relock lands on the foot/shadow of a big pink landmark on the purple carpet and stays ~10 s while the target is behind / out of view.

## Candidate directions (not implemented), ranked by estimated AW reduction and fk cost

1. **Turn-aware acquisition**: no new lock (any route) while the camera turns >= 60 deg/s; defer to the first frame < 30 deg/s, with search turns made
   as turn-then-fixate so the net sees still frames. Estimate -38 % W (AW 49.6 -> 40.6) at fk -6.1 (upper bound: right mid-turn births are only
   delayed in reality; offline proxy, needs a behaviour run later).
2. **Multi-cue lock score for every route** (not only the chain): T28 3 cues (epi / noise unit, turn, gap rate) + chain length + the new world-static
   cue (realistic pose, AUC 0.66-0.72), LORO-fitted. Single cues remove 23-38 % W at 2-3 wrong per right frame; a plain OR of nt4 + world-static +
   deferred birth removes 70 % W (AW 27.9) but costs fk -12.1; a fitted score should sit between (guess: 45-55 % W, AW ~30-35, fk -5). Can be
   evaluated fully offline from existing logs.
3. **World-anchored SHOLD hold**: keep the hold point in world coordinates and drop it once it leaves the view; hold rows are 18 % of W and 81 % of
   them have the target behind / out of view. Proxy -7.8 % W at fk -1.4; oracle hold removal AW 44.6.

None of these alone reaches < 5 %: that needs ~19x fewer target-absent false locks (oracle "no wrong lock while the target is absent" still
leaves 11.5 %), i.e. far fewer false net blobs during camera motion (detection-net precision, the direction already set) plus slide fixes.
