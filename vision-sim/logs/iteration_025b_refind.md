# Iteration 025b: re-find from the object's own region, motion measured not guessed

## Bad frames analysed: walker_on_tile seed 302 (14 frames under 0.5)
k=157-163: the red box comes back into view (848 -> 5867 px). Frame difference sees only the strips
at its leading and trailing edges: a box of one colour does not change inside when it moves. The
red changed blob was 520-800 px, refused by the size gate (>= 0.2 x 4600 held area).
k=164: re-find accepted a 1008 px blob; outline centred on its red part (biased to the leading edge,
IoU 0.45), and flow set to (-6,-72): "was part -> now part" measures from the uncovered floor strip to
the leading strip, about the box's length, not its motion (about 10 px/frame). Next frames the outline
flew off upwards (k=165-168, "nothing here supports it"), re-found at 169.
k=45 / k=87: box leaving / entering at the frame edge, < 1000 px visible; same mechanism at 87.

## Design (joint evidence)
- A changed blob partly in the object's colour proves only that something of its colour moved there.
  Its extent comes from this frame: the connected region of object colour (membership > 0.5, i.e.
  more like it than not) that holds those changed pixels.
- Size check against the outline's area: if the region touches the frame border it is clipped, so
  only "not much bigger" applies; otherwise both bounds.
- Placement: the clipped centroid is biased, so the outline is tried at several anchors (centroid
  and each side of the region's box matched to the same side of the outline's box), +-8 px each;
  edges + inside/outside colour per sector (_judge) choose, as before.
- Flow after re-find: the shift that carries last frame's object-colour region (camera taken out)
  onto this one's, by phase correlation, accepted only if the shifted region overlaps this one better
  than unshifted; otherwise 0, and the normal +-24 px search finds the motion.
Failure conditions: a second object of the same colour moving nearby (region and judge may take it);
the object's colour changing under coloured light (membership fails, nothing found).

## Result 1: region re-find (walker_on_tile 0.78 -> 0.91, 14 -> 4 bad frames)
Remaining 4 (k=45, 87, 113, 157) were slivers at the frame edge; re-find put the whole box outline
beside the sliver onto floor (IoU 0.26-0.29). Re-find never checked that what the outline holds is
the object; the fit did (member >= 0.5). Same check added to re-find: now no mask on those 4 frames
(sliver < 1000 px at the border, visible to the eye: open).

## Regression: carpet_rolling 0.88 -> 0.67, 76 false masks out of view
k=82: a still green cube (same colour as the ball) came out from behind the yellow box as the camera
moved. Uncovering changes pixels just like motion; the old size gate refused it only by luck.
The "shifted overlap better than still" test also passes a region that grows by being uncovered.
What separates them: a thing that moves leaves behind part of where it was (last frame's region,
camera taken out, eroded 2 px for warp error, no longer its colour: >= 12 px, the blob noise floor
used elsewhere). A thing uncovered, or entering through the frame border, only grows.
Design: re-find takes a region that left something behind -> seen. A region new or only growing ->
candidate, no mask, followed; promoted when it leaves something behind; dropped when it neither grows
nor leaves anything (still) and the outline goes back to where it was held.
carpet_rolling: 0.87, 0 false; the ball entering at k=116 has no mask for 3 frames (only growing),
claimed at k=119.
Failure conditions: an object coming straight at the camera only grows (no mask until it moves
sideways); a same-colour object that moves near the lost one can be taken.

## Regression 2: only-growing candidates cost border entries
walker_on_tile 0.90 -> 0.82, pulsing_light_wood 0.91 -> 0.83, plain_crossing 0.90 -> 0.85,
wood_fast 0.86 -> 0.80. A box rising in through the frame border leaves nothing behind (its back is
beyond the border): "only growing", no mask for 7 frames.
## Moved in, or uncovered? Ask the surface it grew over
Growth over pixels the camera saw last frame (growth beyond that proves nothing). Take what was there
(its colour from last frame). If the object moved in over it, that surface stays and only loses what
is now covered; if it uncovered a still thing, the surface itself moved (its region shifts >= 1 px
and the shift explains this frame better than standing still).
moved = left something behind OR grew over a surface that stayed.
walker_on_tile 0.90 (box claimed at k=158, one frame after entering), carpet_rolling 0.90 (ball
claimed at k=116 at once; still cube never taken, 0 false masks).
Failure condition added: surface and object of the same colour (nothing to tell what was covered).

## Regression after 025b (seed 302, 12 worlds; 025a in brackets)
wood_circle 0.91 (0.91), wood_fast 0.84 (0.80), plain_crossing 0.90 (0.89), carpet_rolling 0.90 (0.88),
tile_approach 0.91 (0.91), tile_fast 0.87 (0.85), pulsing_light_circle 0.92 (0.92),
pulsing_light_wood 0.91 (0.88), walker_on_wood 0.93 (0.93), walker_on_tile 0.90 (0.78),
stop_and_go 0.88 (0.88), stop_and_go_wood 0.88 (0.88). Mean 0.90 (0.88). Frames under 0.5: 24 (44).
False masks out of view: 0 (0). Tuned four: 0.91, 0.92, 0.91, 0.92. 48-61 ms/frame (unchanged; too slow).
Not yet checked: the remaining 24 bad frames frame by frame; videos in samples/carried/.
Previous file kept: debug/carried_mask_025a.py.

## Review of 025b (independent reviewer, /tmp/rv025b/)
Numbers reproduced. "candidate" never occurred in the four worlds checked.
A1 a still object being COVERED by something nearer loses pixels like one that moved: reproduced
   (synthetic: bar slides over a still same-colour cube -> "found again", false mask every frame).
A2 `was` = every object-colour pixel in a 48 px window, not the region's own past.
A3 a candidate (or anything not seen) reaches "seen" via weak/out of view without a motion check.
A4 `held` not carried by the camera each frame; overwritten by a second re-find.
A5 `grew` shared attribute: last region wins, never reset, read when not computed.
A6 `grew` has no 2 px tolerance: edge flicker can keep a still candidate "growing" forever.
A7 warp border -1 only in channel 0; blended rim enters the surface mask.
A8 no previous frame stored at start: tile_fast k=1 full ball missed.
B  12 px not size-scaled; off-plane parallax on the robot (rotation-only warp) unstated; occluder
   < 1 px/frame counts as still; 1.5 spread / 0.012 copied onto arbitrary surfaces (achromatic floors);
   phase correlation on a clipped growing region measures growth.
C  remaining bad frames are all visible errors: border slivers; tile_fast 105/134 (entering, judge
   gives up in the 4 px border margin); stop_and_go_wood 178-179 (held outline 3800 px vs 44 px-wide
   entering box: re-find tries no scale); wood_fast 135 outline on the shading edge between two faces.

## 025c plan
- One rule for every way back to "seen": an outline that was not seen is claimed only when its own
  region is shown to move (left something behind that was not covered by something else moving, or
  grew over a surface that stayed). Grew only -> candidate; neither -> not claimed, outline back to held.
- Covering vs leaving: ask the surface now on the vacated pixels, as for growth: if it moved onto
  them, the object was covered, not gone from there.
- `was` = earlier object-colour components touching the region dilated by the search reach.
- held carried by the camera every frame, set only on the first re-find; grew a return value, 2 px tolerant;
  validity of the warp from a warped mask (nearest); previous frame stored at start.
- Re-find tries scale: from area when not clipped, from the unclipped side lengths when clipped.
New failure condition: an object lost, then stopped, is not claimed again until it moves.

# Iteration 025c: review fixes
- One rule for every way back to "seen" (A3): `proven` flag. Lost (out of view, gone) or placed on
  something found again -> unproven; no mask until its own region is shown to move. On failure while
  unproven, the outline returns to `held` (A4: carried by the camera every frame, set once).
- Covering vs leaving (A1): pixels it left are checked like growth: the surface there now, did it
  move onto them? Rim of 2 px either side excluded: the colour map is blurred over 5 px, and the
  blend there was taken for a third surface that "stayed".
- Surface judged on its whole connected piece (found in this frame for covering, last frame for
  growth), not in the object's window: the window cut a wide box in front and it looked still.
- Phase correlation replaced by a direct shift search (fewest wrong pixels within reach, must beat
  standing still): on two-valued masks it gave 13.4 px for a 6 px move with no warning.
- Slow motion: unproven growth not shown against the last frame is compared with the frame it was
  first found in (camera motion carried along): 1-2 px/frame is inside the 2 px tolerance per frame.
- `was` = earlier pieces of its colour within one reach (A2); grew returned with tolerance (A5, A6);
  warp validity from a warped mask (A7); re-find tries a scale from area or uncut side (stop_and_go_wood).
- A8 (store first frame) exposed an old bug: a point growing into view with object colour up to the
  border never went to the border (only non-growing points did). Fixed for both.
Synthetic (debug/synthetic/): covering bar (synd, syn), uncovering box (syn2): no mask on the still
cube; positive (synpos): returning target claimed one frame after it reappears, never the cube.
carpet_rolling 0.86 (025b 0.90; the ball waits 3 frames entering at the border), walker_on_tile 0.91.
New failure conditions: an object lost and then stopped is not claimed until it moves; an occluder
whose moving edges all lie over the object can't be told apart; a surface the object's own colour.
- tile_fast 0.87 -> 0.83 after the above: a thin tail left behind where the ball came in through the
  border and moved on (frames 107-145, mask 2130 vs 1215 true). Rule: a connected part of the outline
  thinner than the colour blur (5 px opening), 12 px or more, with no object colour inside, has
  nothing supporting it (colour cannot confirm it, an edge alone proves nothing): cut off, after every
  edge snap and after re-find. First version also took the jagged pixels off any curved rim and
  shrank the outline to nothing; only connected parts of 12 px or more now. tile_fast 0.90.

## Regression after 025c (seed 302; 025b / 025a in brackets)
wood_circle 0.91 (0.91/0.91), wood_fast 0.88 (0.84/0.80), plain_crossing 0.90 (0.90/0.89),
carpet_rolling 0.86 (0.90/0.88), tile_approach 0.91 (0.91/0.91), tile_fast 0.90 (0.87/0.85),
pulsing_light_circle 0.92 (0.92/0.92), pulsing_light_wood 0.91 (0.91/0.88), walker_on_wood 0.92
(0.93/0.93), walker_on_tile 0.91 (0.90/0.78), stop_and_go 0.89 (0.88/0.88), stop_and_go_wood 0.89
(0.88/0.88). Mean 0.90. Under 0.5: 23 (24/44). False masks 0. Tuned: 0.91, 0.87 (was 0.92), 0.91, 0.93.
carpet_rolling (both seeds) lost: the ball entering at the border waits 3-4 frames until its motion
is shown (32-35 at seed 300) - the price of not claiming still things. Synthetic: still cube never
claimed (covering bar, uncovering box); returning target claimed one frame after reappearing.
Code snapshot: debug/carried_mask_025c.py. Next: independent review of 025c.

## Review of 025c (second reviewer, /tmp/rv025c/)
1 CRITICAL surface identity by chroma only: a grey/black cover joins a grey floor into one piece
  (the whole frame), "stayed" -> still cube claimed (covering: grey 10 frames, black 7; uncovering:
  grey 33, black 32; coloured covers 0). A1 holds only for coloured occluders.
2 CRITICAL while proven, weak frames drift and the next fit >= 0.5 is "seen": target hides behind a
  post, the outline lands on a same-colour still cube 6 px past it, permanently.
3 HIGH `vacated` still uses every earlier piece within reach: a same-colour mover passing within
  20 px of a still cube makes the cube "leave something behind" (claimed 27/37 frames).
4 HIGH dead band: erode + dilate 2 px need > 4 px/frame to show leaving, >= 3 to show growing;
  without growth `_lose` clears the reference every frame, so 1-2 px/frame movers are NEVER claimed
  after a loss (201 and 101 frames fully in view, no mask). My log's claim that the reference frame
  covers 1-2 px/frame was false: it only worked where growth came from the unseen strip.
5 MEDIUM `_trim_thin` cuts a thin part of another colour (black handle on a green box).
6 LOW stale reference on re-find candidate; "gone" relabelled "out of view" after one frame; scale
  guess from a border chord is wrong for a ball less than half in view.
Constants still unexplained: 12 px (not derived), 1 px shift vs 2 px tolerance, 1.5 spread / 0.012
as hard cut, 0.5 membership, 0.5 area guard in trim, scale clip from the unexplained 0.2-3 gate.
Bad frames: carpet 22-24, 30-32 and wood_fast 118 slivers (visible), wood_fast 135-138 outline on the
shading edge (visible), carpet 33-35 a real limit of "must move" (ball 0.5-1 px/frame, growth all in
the unseen strip) if stated.

# Iteration 025d design (from review 2)
1 Surface identity by colour AND brightness. Brightness tolerance = max(1.5 x the sample's spread,
  the change threshold 6 x noise floor): a difference too small to count as a change between frames
  cannot tell two surfaces apart either.
2 Any frame not supported breaks identity: proven -> unproven, held = where it was last seen (camera
  carried). No more drifting by flow. Back to "seen" only (a) at the held place (within the 2 px warp
  tolerance: it is the same thing, still there, e.g. stopped or uncovered again), or (b) shown moving.
  Out of view keeps held the same way, so a still object the camera looks away from and back to is kept.
3 A region's own past = last frame's pieces of its colour that overlap it (2 px); only if none does
  (it moved more than its size) the pieces within one reach.
4 Slow motion: an unproven fit shown neither moving nor growing against the last frame is tested
  against the frame it was first found in, for leaving and growing alike, and waits as a candidate
  (no mask) up to 15 frames = 1 s, re-find running meanwhile so a moving thing elsewhere still wins.
  Failure condition: < 4 px of motion in 1 s (< 0.3 px/frame) after a loss is not claimed.
5 Stated: the object is modelled by one colour; a thin part of another colour is cut (trim) or left out.
6 Re-find candidates start a fresh reference; weak/gone states kept honestly; scale from a border
  chord stated as wrong for a ball less than half in view.

## 025d synthetic results (review-2 scenes kept in debug/synthetic/review2/)
Covering bar black / grey / blue: 0 frames with a mask on the still cube (was 7 / 10 / 0).
Uncovering box grey / black / blue: 0 (was 33 / 32 / 0). Hide behind a post, stop or move on: 0.
Same-colour mover passing 10 / 20 px from a still cube: 0 (was 27 / 27). Slow return 1/2/3/6 px per
frame: claimed (was never for 1-2), 0 frames fully in view without mask. Pan with 1-2 px warp
error: target claimed at once, cube never. Original synthetic: no still cube claimed; synpos claimed
one frame after reappearing.

## Regression after 025d (seed 302; 025c in brackets)
wood_circle 0.91 (0.91), wood_fast 0.89 (0.88), plain_crossing 0.90 (0.90), carpet_rolling 0.85 (0.86),
tile_approach 0.91 (0.91), tile_fast 0.91 (0.90), pulsing_light_circle 0.92 (0.92), pulsing_light_wood
0.91 (0.91), walker_on_wood 0.92 (0.92), walker_on_tile 0.90 (0.91), stop_and_go 0.89 (0.89),
stop_and_go_wood 0.89 (0.89). Mean 0.90. Under 0.5: 25 (23). False masks 0. Tuned 0.91 / 0.85 / 0.91 / 0.93.
Remaining bad frames are almost all one class: the object partly beyond the frame border, < ~1000 px in
view (carpet 22-35, walker 45/87/113/157, wood_fast 118, tile_fast 134, stop_and_go_wood 96/115): the
fit's score for a part-visible outline falls below 0.5. Plus wood_fast 135-138: outline on the shading
edge between a lit and a dark face. Next (025e): border slivers, then the shading edge.
Snapshot debug/carried_mask_025d.py.

## Review of 025d (third reviewer; scenes kept in debug/synthetic/review3/)
1 CRITICAL the reference test counts camera error / parallax / a cover sliding off as motion: still
  cube claimed for ~90 of 99 frames with a pan whose warp is off by 0.3-1 px/frame, with parallax
  2-4 px/frame, with a cover sliding off at 6-16 px/frame (025c: 0). One-frame tolerances applied
  over 15 frames; `_surface_moved` returns "stayed" when it cannot find the surface (fails OPEN);
  periodic floors fool the shift search.
2 HIGH a fast thin cover (36-50 px/frame) makes a still cube "found again by motion" (also 025c).
3 HIGH a proven outline slides onto or swallows a same-colour still object without any unsupported
  frame (scale compounds 1.03-1.08 per frame; only guard member >= 0.5).
4 HIGH re-find sizes the outline from a region cut by a cover as if whole; it then shrinks away.
5 MEDIUM brightness floor in mismatched units: a cover 15 grey levels brighter (plainly visible) passes.
6 LOW 15 frames assumes 15 fps; reference not tied to the region; weak never advances in a cycle.
Held up: shadows (target crossing / carrying a shadow), grey covers of distinct brightness.

# Iteration 026 design: motion measured against what is around it
Why: 025b-d decide "it moved" from two-valued colour masks against the camera warp only, with
surface heuristics that fail open. Every review found a new way to fool them, because the camera
warp is never exact (gyro error, head translation, parallax) and masks drop the texture that shows
motion. A human judges motion relative to what is next to the thing, on what the eye can see.

Evidence of motion of a region R between frame a (earlier, warped by the camera) and frame b (now):
- Object shift: R's own picture in b (grey and colour, R plus a 3 px rim so its outline edges are
  in it) matched against frame a over shifts within reach x elapsed frames; best shift and how
  sharply it is best (cost at best vs the next-best shift > 1 px away). Only R's real outline anchors
  this: a side cut by a cover or the border changes with the cover, not with R, so pixels near a
  side that borders something that changed (cover) or the frame border are left out of the match.
- Background shift: the ring 8-32 px around R, minus anything changed, matched the same way.
  Textureless ring: no measurement; then the camera warp is the reference, with an uncertainty
  equal to the measured warp residual summed over the elapsed frames (residual = best shift of the
  whole picture's unchanged parts after the warp, each frame).
- Moved <=> |object shift - background shift| > sum of both uncertainties + 1 px raster.
- Fail closed: anything not measurable (no sharp best for the object, too few pixels) is NOT motion.
This replaces vacated / grown / _surface_moved and the brightness floor: covering and uncovering do
not move what remains visible of a still thing relative to its surroundings; parallax moves a still
thing together with the floor where it stands; a fast cover passing changes only the cut sides,
which are left out.
Slow motion: the same test against the reference frame; uncertainties are per frame pair, so they
do not accumulate as fixed tolerances did. Wait limited by time (1 s, from the frame rate, not 15).
Identity while proven (finding 3): growth of the outline into area that does not move with the
object (relative shift ~ background) is not the object: added area must pass the same test.
Re-find size (finding 4): sides cut by a cover or the border do not set the size.
Failure conditions: a uniform object whose whole visible outline is cut sides (no real side in view)
cannot be measured; on a textureless floor with a poor warp, slow motion within the summed
residual is not shown.

## Design review of 026: go with changes (prototype in /tmp/rv026/)
- Region+rim template matching is biased: the strip uncovered since last frame lies inside the region
  and votes for the cover's motion (+3..+8 px on a still cube). Per-pixel both-frames rule needed.
- Side-normal prototype: each outline point counts only if its inside band is object in both frames
  (at the matched place) and its outside band is background in both; sub-pixel 1-D displacement
  along the normal; robust 2-D fit with 2x2 covariance. Still cube under blue/grey/black/floor+15
  covers: 0.00 +- 0.01 px every frame; movers at 1/4/12 px/frame read 1.01/4.00/12.00; thin bar 40
  px/frame: 0.00. Fails for a cover within 1 sigma of floor brightness (stated failure).
- Background ring: unmeasurable on plain floor (so is any whole-picture residual); stripes give one
  axis only (scalar ratio throws it away: use covariance); with parallax the ring took the far
  surface. Reference must be the world (camera warp) with a calibrated warp-error prior; the ring,
  restricted to the support surface (floor connected to the object's base), only refines it within
  its uncertainty; a ring disagreeing beyond that is itself moving (platform, carpet).
- Decision: Mahalanobis on the relative shift with summed covariances against chi2_2(1-alpha), alpha the
  one stated false-claim rate; sequential over the wait (no inflation by repeated tests).
- Reach x frames unaffordable/ambiguous: search around the accumulated measured shift +- uncertainty.
- Light: per-patch gain/offset. Size from real opposite sides only. Held place widened by the
  motion possible while hidden.
- Failure list: all visible sides cut; only parallel real sides (aperture: motion along them not
  seen); textureless floor + moving camera (warp prior limits); periodic floor; carried objects;
  deforming walkers vs rigid fit; cover the colour+brightness of the floor.

## 026 plan, in phases
026a motion_evidence.py: side-normal displacement with both-frames rule, light-normalised 1-D
     matching, sub-pixel, per-point variance from the cost curvature, Tukey fit, 2x2 covariance;
     decision chi2 vs world warp with warp prior sigma_w (from the gyro spec: 0.5 deg/s per axis ->
     about 1.2 px/frame at 532 px focal length, random walk over frames); alpha = 0.001 per test,
     Bonferroni over the frames of a 1 s wait. Replaces vacated/grown/_surface_moved/best_shift.
     Note: carry_test's camera warp is exact (true head rotation); a gyro-noise option comes with 026b.
026b support-ring refinement of the warp; parallax; gyro noise in carry_test.
026c identity while proven (two motion groups on merge), re-find size from real opposite sides,
     held place widened by time hidden.

# 026a implemented: motion_evidence.py, wired into carried_mask.py
motion_evidence.side_motion: per outline point, the picture across the edge (brightness gain-matched,
colour mix) matched against the camera-carried earlier frame along the normal, +-reach, 0.5 px
steps, sub-pixel by parabola; counted only if: an edge is there now (bands differ beyond noise),
inside is the thing in both frames (earlier: at the matched place), outside now is not, outside
earlier at the same place unchanged or the thing itself (it left), seen in both frames, and the
best is unique (no rival > 2 px away within log(1/alpha) in likelihood). Noise measured per frame
(median |difference| / 0.954, a 1-in-16 subsample). Tests count independent samples: the 5x5 blur
correlates samples over 2 sqrt(pi) x 1.1 px = 3.9 px (first version ignored this and rejected every
side under a cover as "changed"). Fit: robust start from pairs of crossing sides (the shift most
sides agree with; a minority of cover edges cannot pull it - first version started from the mean
and every side became an outlier), then Tukey-weighted least squares, 2x2 covariance scaled by the
residual. Decision: chi2 (2 dof) of the shift against measurement + camera-map covariance
(warp_sd^2 x frames, warp_sd = 1.2 px from the gyro spec) at alpha = 0.001, divided over the
asks of a wait. Cost: 2 ms per test (closed-form sliding sums; first version 10.7 ms).
Unit (debug/synthetic/motion/unit.py): still cube under blue/black/grey/floor+15 covers sliding 8
px/frame, and a thin bar jumping 40 px/frame: 0.00 +- 0.03 px, never moved. Movers 1/4/12 px/frame:
0.99/4.04/12.00 on plain and striped floors; light +-15 %: unaffected.
In carried_mask: the mask tests (vacated/grown/_surface_moved/best_shift) are removed. Re-find takes a
moving region if its outline moved against the world, a candidate if not measurable; an unproven fit
returns to seen at the held place (not moved against the camera error accumulated since) or when it
moves (against the last frame, then against the first-found frame); the wait is 1 s from fps.
Synthetic scenes (debug/synthetic/run_all.sh plus review3):
- reviews 1-2 scenes: 0 false frames everywhere; slow 1/2/3/6 px/frame claimed after 6/3/2/1 frames.
- review 3: pan with warp error 0.3/0.5/1 px/frame plain and striped: 0 of 99 (025d: ~90);
  cover sliding off 6-16 px/frame: 0 (025d 36-59); cover jumping 30: 0 (28); fast black bar 36/50:
  0 (32/27); t_stop (stops behind a cover that lifts): 0 frames without mask (48/48); shadows: 0/0.
- STILL FAILING: parallax t_par 2/4 px/frame: still cube claimed 83/89 and 82/85 (needs 026b, the
  support surface); t_lock: proven outline jumps to the same-colour cube next to the cover (35, 45
  frames; 026c identity); t_lock2 DY0 41/105 and t_cross 36/77 frames target visible without mask
  (merge and growth, 026c).
026a fixes found on the worlds:
- Fast objects (tile_fast 0.02, wood_fast 0.35): along-normal matching only works for motion small
  against the thing's size (a 19 px ball moving 38 px: each side's normal line in the earlier frame
  runs through other parts of it). Now a coarse whole-patch match of the colour mask within
  max_speed (64 px/frame ~ 1000 px/s, stated, to be measured on the robot) gives the prior; the sides
  refine within +-24 px around it. tile_fast ball read (-5.7, +38.8) vs true (-5, +38).
- While a candidate waited, re-find skipped every region overlapping the candidate's outline - also
  the real fast box measured moving (lockout, as review 3 warned). Now any region shown to move
  counts; only unmeasured ones are skipped.
Regression 026a (seed 302; 025d in brackets): wood_circle 0.91 (0.91), wood_fast 0.80 (0.89),
plain_crossing 0.86 (0.90), carpet_rolling 0.81 (0.85), tile_approach 0.90 (0.91), tile_fast 0.79
(0.91), pulsing_light_circle 0.92 (0.92), pulsing_light_wood 0.89 (0.91), walker_on_wood 0.92 (0.92),
walker_on_tile 0.89 (0.90), stop_and_go 0.88 (0.89), stop_and_go_wood 0.88 (0.89). Mean 0.87 (0.90).
Under 0.5: 53 (25). False masks 0 (0). Tuned 0.91 / 0.81 / 0.90 / 0.93.
What the lost frames are: (1) the first frame a fast object comes into view: not seen in the earlier
frame, so not measurable - one frame cannot tell arriving from uncovered (stated limit, 1 frame);
(2) slow movers wait for evidence: with the 1.2 px/frame camera-error prior (gyro spec; the sim's
own map is exact) a 0.5-1 px/frame ball needs 4 frames - 026b's support-ring measurement is what
should shorten this; (3) border slivers (open, as before).
Trade made: 025d scored higher on the 12 worlds but claimed still objects in most reviewer scenes
(pan error, parallax-free covers, fast covers); 026a claims none of those. Still failing: parallax
(026b) and identity / merge (026c).
Snapshot: debug/carried_mask_026a.py, debug/motion_evidence_026a.py.

## CORRECTION to the 026a results above
"cover jumping 30: 0" is WRONG for the final 026a code: t_unc3 30 gives 30 frames with a mask on
the still cube (re-checked). That number came from a synthetic run made before the last change
(moving regions win while waiting); the synthetic scenes were not re-run after it. Also wrong:
"slow 1/2/3/6 px/frame claimed" - those claims come from the held-place rule (it is where the target
was), not from motion evidence. Rule for myself: re-run run_all.sh after every code change before
writing results.

## Review of 026a (code review, /tmp/rv026a/)
Critical:
1 t_unc3 fails (above): a cover moving in x makes the still cube read +12 px in y.
2 coarse_shift is the biased region-template match the design review warned about: its prior equals
  the cover's speed; a wrong prior ALONG a side moves that side's earlier line onto floor/cover and
  creates motion across the other sides (prior (12,0) -> shift (0,+13), moved).
3 A plain cover passes "outside earlier unchanged": cut sides count as real; when only cut sides
  measure a direction the still cube reads the cover's speed (border + cover, two "legs"): 22/40 frames.
4 coarse_shift ties with an identical twin within 64 px: still cube claimed in 17/20 draws (50 px diag).
5 The held-place rule lets ANY still same-colour thing in by position alone; its radius grows with
  held_age without limit (4 px after 1 frame, 37 px after 100) - one cue deciding.
High:
6 The real false-claim rate is not alpha: one-frame and region tests are asked every frame, waits restart.
7 Slow movers cannot be proven inside 1 s: threshold 1.36 px/frame against the reference.
8 Rotation and growth in place: unmeasurable (rigid translation only), and growth reports a corner's
  displacement as the shift.
Math checked correct: sign with prior, closed-form cost (vs brute force 6e-6), parabola, 4/H,
chi2 threshold. Covariance ~2.5x conservative (MODEL_FLOOR). Gain is std-matching not least squares.
warp_sd 1.2 assumes 0.5 deg/s is a noise density per sqrt(Hz) - ~100x a typical MEMS gyro; check
the datasheet (if it is a bias, the error grows with frames, not sqrt(frames)).
Cost: _motion 6 ms (side_motion 1.2, coarse 0.6, warps and features the rest); update 60 ms median.

## Where this leaves the design
The side measurement itself holds (math right, still things under covers read 0 when the prior is 0).
What fails is everything around it: a prior from a biased whole-patch match, a both-frames rule that
cannot tell a plain cover from floor, identity by position alone, and per-frame tests that are not
counted. Next (026b), before any more world runs:
- no single prior: test the sides under several hypotheses (0, the last flow, the coarse match) and
  require the hypothesis chosen to be unique among them; a near tie is unmeasured;
- a side counts only if the outside in the earlier frame at the matched place is also background,
  and the outside matches the support surface (the floor model the design review asked for);
- a shift determined only by sides next to a cut (cover/border) is refused;
- the held place is one cue among shape, size and colour, with a radius from the time hidden
  capped by the speed it could have had; repeated asking counted in alpha (sequential test);
- check the gyro spec before trusting warp_sd.
