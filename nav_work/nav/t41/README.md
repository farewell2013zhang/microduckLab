# T41 offline labeller part 1 (slow camera, no neural network) - decisions and iteration log

Code: lab41.py (pass1 cue maps, pass2 regions / tracks / labels / stopped holds), eval41.py (metrics, HANDOFF definitions),
sim41.py (vision-sim held-out runner), draw41.py (original | result | cue map), wrongs41.py (largest wrong segments),
clip41.py (H.264 clips), q2.sh / p2var.sh (variant runs), q41.sh (final queue). Outputs out/VAR/TAG.{p1,lab}.npz, res/ev_VAR_TAG.npz.

## Method (final variant v6 = lab41.py defaults)
- Work at half resolution (320 x 180). Camera steps from the SENSOR pose (twin rs_TAG Rr_cv/Cr; sim setting S rel/stp integrated).
- Neighbours of frame t: t +- {6, 12, 24, 48} frames (0.36-2.9 s at 16.7 fps; scaled by fps), used only if their turn < 90 deg/s,
  same sim segment, camera moved <= 1.5 cm (parallax), rotation between <= 30 deg. Alignment: infinite homography K A_t A_s^T K^-1
  from the sensor rotation, refined by LK features + RANSAC homography when that agrees within 12 px. Global gain normalisation.
- Bounded Lab difference (L weight 0.6) against the 5x5 min/max envelope of the warped neighbour (+-2 px tolerance); warp-border 4 px invalid.
- Per side the 2nd-smallest difference (two frames of a side must agree). fg = differs from past AND future (both sides REQUIRED per
  pixel: one-sided pixels cannot tell a ghost from an object). Frames with no neighbour on one side -> cannot-tell.
- ARR = differs from both far-past frames (24, 48) and equals the future; DEP mirror (stored; used to refine stopped masks).
- Light: shadow/highlight-like change (L ratio 0.30-0.93 or 1.07-2.5, chroma change < 10) where the background texture shows through
  (7x7 NCC > 0.6, background variance > 20) -> removed; same on a textureless background -> 'amb' (kept as region evidence, counted
  in the region's solid share).
- Regions: open 3x3, close 5x5, components >= 40 px (half res), thickness (max distance transform) >= 4.5 px (thin bands = edge
  misalignment / parallax at depth edges). Frames with > 35 % fg -> cannot-tell.
- Tracks: link to regions of the last 3 processed frames by rotation-warped overlap >= 0.15. Mover track: >= 5 frames, the region's
  world direction moves >= 2 deg or its area changes x1.3 (looming), solid share >= 0.3, two-sided on >= 50 % of its frames.
- One target per frame: the region of the highest-scoring mover track (frames x sqrt(median area)). Transient regions in unconfirmed
  tracks (>= 80 px, >= 3 frames) -> cannot-tell.
- Stopped (bidirectional): from each mover track's last region forward and its first region backward, the region is warped by the camera
  and held while it stays identical (bounded diff < 10 on >= 80 % of its pixels) to the FIRST held frame (not the previous frame: slow
  drift of a uniform object passed frame-to-frame checks), <= 20 s, until a fast turn. A hold starts only if the region differs from the
  same place BEFORE the track began (forward) / AFTER it ended (backward), median over <= 3 reference frames within 30 frames, camera
  moved <= 3 cm: an object that arrived must differ there, a ghost of the passing mover does not. No usable reference -> no hold.

## Iteration log (tuning: t9nb_l_s37, t9nf2_l_s42, t9nf12_l_s39; band < 30 deg/s; wrong % | k3 recall | stopped<3 recall)
- v1 one-sided pixels allowed, DC 4 cm, consecutive-frame hold: 41.6 | 64.7 | 37.9 (1 rec). Wrong: border strips, parallax slivers at
  near depth edges, holds on ghosts / after the target left.
- v2 + warp-border erosion, DC 1.5 cm, thickness >= 3, hold needs ARR support: 14.1 | 44.6 | 18.2.
- v3 + both sides required per pixel, thickness 4.5: 5.9 | 37.9 | 9.4 (holds almost never start: ARR misses textureless slow arrivals).
- v4 hold support = ARR or colour model + colour grow: 30.0 | 53.0 | 28.7 (holds drift with a uniform object leaving, or sit on a ghost /
  look-alike background). v4b colour only, no grow: 19.7 | 49.8 | 20.8. v5 'pre' support: 31.2; v5g0 (no grow) 25.8 | 55.0 | 42.7.
- v6 = v5g0 + hold compared with the first held frame: 7.4 | 45.6 | 26.7; v6c colour support 6.4 | 42.8 | 12.0; v6g (grow) 6.3 | 43.9 | 19.4.
- Rule (HANDOFF): lowest wrong with k3 >= best k3 (55.0) - 10 -> v6.

## Known misses (v6, tuning, moving k3 frames missed: 576 none + 166 cannot of 1575)
Textureless large / near boxes moving along the line of sight or slowly: the box overlaps itself in every neighbour, only fringes differ
(ARR shows the body, fg does not); small / far / partly occluded targets (< 2000 px, thin); targets at the image border.
Pictures: draw/sheet_v6miss.jpg (original | result | cue map; green truth, red label; cue: fg red, amb yellow, light cyan, ARR blue, DEP magenta).
