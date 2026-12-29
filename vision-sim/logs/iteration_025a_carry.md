# Iteration 025 step a: carrying a mask

carried_mask.py, debug/carry_test.py, started from the true outline, head on a fixed sweep, so locking
and head control are out of it. Videos samples/carried_*.mp4, IoU against rendered truth.

| Version | wood_circle | carpet_rolling | tile_approach | walker_on_wood |
|---|---|---|---|---|
| Points, regions replace mask | 0.57 then 0 | 0.70 then 0 | 0.67 then 0 | 0.88 all through |
| Outline fit, regions replace | same | same | same | same |
| Outline fit, regions only add | 0.87, last 0.10 | 0.80, then 0.05 | 0.79, then 0 | 0.75, last 0.17 |
| Outline fit, no regions | 0.85, mid 0.40, last 0.72 | 0.74, then 0.02 | 0.64, then 0 | 0.81, last 0.03 |

Frame print on wood_circle: flow within 2-3 px of truth; the first fault was regions replacing the
mask and losing a piece each frame.
Carrying alone is not enough: every run is lost, at 1.6-4.5 s, at flows of 2-4 px. Motion-only
tracking accumulates error with nothing to correct it. Near a frame edge in carpet_rolling.
Open: small steady errors, no correction from what is seen in this frame. Not reviewed yet.

## Review corrected this log
"Error accumulates at 2-4 px flow" was wrong. The reviewer ran an instrumented copy, 4 worlds,
70-110 frames, and added true-centroid flow; even with true flow IoU falls to 0.26-0.39.
- The mask never changes size: wood_circle truth grows 716 -> 2902 px, mask 712 -> 1114.
- It is clipped at the frame edge and never recovers: carpet_rolling 35 px against truth 1800.
- The outline fit mostly returns None: 78/109, 64/69, 103/109 frames. Slow objects overlap their own
  last edges, which are removed as "not new"; half-missing rims exceed the 4 px limit.
- LK is not validated: tile jumped [-15,-21] against true [0.7,-6]. Otherwise it was the real tracker.
- The test printed no area, so "flow at loss" misled.
Carrying is a prediction only. Each frame must be corrected from this frame's evidence.

## Corrected each frame from outline evidence
carried_mask.py rewritten: canvas beyond the frame, position and size searched, each try judged per
sector on edge nearness and inside/outside colour. Started from truth; head on a fixed sweep.
wood_circle IoU 0.44, 87 of 180 under 0.5; carpet_rolling 0.55, mask gone (area 0) after leaving
frame; tile_approach 0.50, area too large; walker_on_wood 0.78, none under 0.5. 91 ms a frame on M1.
Motion against background not in the score yet. Under review.

## Review findings, then polygon outline snapped to edges
Review: repeated nearest-neighbour warps shred the outline while keeping area (float polygon took wood
0.44 -> 0.88); stale flow carried the mask off; no gone state; colour learned from wrong masks; truth was the
score's own peak, so search and shape were at fault, not the score.
Built: polygon outline, search by position and size, each point moved to this frame's edge if inside
and outside support it, neighbours agree, flow decays when weak, colour learned only from strong frames.
Results from true start, fixed head sweep: wood_circle 0.91 (none under 0.5), carpet_rolling 0.82
(10 under), tile_approach 0.74 (14 under), walker_on_wood 0.50 (73 under, was 0 before). 55 ms.
Next: why the walker got worse, remaining bad frames.

## Shade-free colour (review 3)
Walker cause: one mean Lab colour made the dark top face "outside", so the outline sat on the crease
between faces. Tile: out of view, 41 frames "seen" on floor stripes, as the score is additive. The
test hid false masks while the object was out of view.
Built: rg chromaticity (median, 90th-percentile spread) for inside/outside; region must hold object
colour; points near the border may move; nothing output unless seen; test counts false masks.
Failure condition: grey and white objects have no chroma.
Review 3 follow-up: edge search clamped off-frame samples onto the border row, pinning the outline
there when the box re-entered at the top (tile 4765 px vs 2688 true). Off-frame samples now dropped.

## Re-find by motion
When lost, look where something moved since the last frame (camera taken out), of about the object's
size, near where it was heading, in its colour; accept only a strong outline fit. A first, looser
version (any moving place in its colour) re-found white and grey things for a white ball: carpet 0.65,
75 false masks. Tightened: carpet 0.87 (7 under 0.5), tile 0.86 (4), walker 0.87, wood 0.91; no false
masks out of view. These four runs have been tuned on; untested elsewhere.

## Review 4: eight untouched worlds, seed 302
wood_fast 0.09, walker_on_tile 0.11, plain_crossing 0.35, pulsing_light_wood 0.37, tile_fast 0.41,
stop_and_go_wood 0.86, stop_and_go 0.88, pulsing_light_circle 0.91. No false masks out of view.
The four tuned runs do not generalize. Causes: an outline started at the frame edge never grows (the
score never asks if object colour continues outside; size steps of 6% vs 33% growth); re-find sized
the object from its in-frame area, 0 when out of view; re-find zeroed the motion; fast objects beyond
the 24 px reach; thresholds unexplained, and frame difference under pulsing light measures light.
Changes: outline points move outward while object colour continues outside, up to the next real edge;
size from the polygon; re-find keeps the displacement; difference threshold from measured noise.

## Growth tied to change, stopping at the first edge
Growing on colour alone pushed the ball outline into a brown floor of similar chroma (wood 0.91 -> 0.12).
Growth now needs colour continuing AND change since the last frame, and stops at the first real edge.
wood 0.91, carpet 0.90, walker 0.90, tile 0.37. Tile frames: approaching box covered only in a corner
of its front face; after leaving half out of view at 4.7 s the fully visible box at 7.3 s is never found.

## Review 5: the outline crossed itself
A bump at a corner folded back after resampling; folded points' "outward" normals pointed into the box,
growth pushed them 26 px, the polygon crossed itself; fillPoly left the loop unfilled, nothing repaired
it, and the corrupted shoelace area (8523 vs 2725 true) refused the right re-find candidate.
Fix: a polygon that crosses itself is rebuilt from its outer boundary; re-find sizes the object from
the filled area. Reviewer's copy: wood 0.91, carpet 0.90, tile 0.90, walker 0.90.
Seed 302, before this fix: mean 0.71 over twelve worlds; plain_crossing 0.88, wood_fast 0.40,
tile_fast 0.29, pulsing_light_wood 0.23, walker_on_tile 0.21, walker_on_wood 0.54.
After the fix: tuned four 0.90-0.91. Seed 302 twelve worlds mean about 0.74, no false masks: wood_circle
0.91, pulsing_light_circle 0.92, carpet_rolling 0.89, pulsing_light_wood 0.89 (was 0.23), tile_approach 0.89,
stop_and_go 0.88, plain_crossing 0.88, stop_and_go_wood 0.87, walker_on_wood 0.54, walker_on_tile 0.51,
wood_fast 0.40, tile_fast 0.29. Left: fast objects and deforming walkers.

## Review 6: fast objects and walkers
tile_fast: moves 39 px/frame vs 24 px reach; re-find put the outline at the middle of a difference blob
spanning old and new position; flow after re-find from the whole jump. wood_fast: out of view, the
prediction kept moving the outline 370 px below the frame and inflating it, so the returning box was
too far and scored too low. Walkers: the frame border was treated as a real edge; points beyond the
frame were never checked and swallowed floor (walker_on_wood 30825 px vs 16875).
Ported from the reviewer: re-find centres on the part of the blob that is object colour now, flow from
old part to new part; out of view the outline is held where it left; points beyond the frame come back
to the border if the border is not object colour; a point whose inside is not object searches inward
for the first edge with object inside; object colour on both sides to the border goes to the border.
Reviewer's copy, seed 302: wood_fast 0.80, tile_fast 0.85, walker_on_wood 0.93, walker_on_tile 0.78,
others unchanged; tuned four 0.91-0.92.
Open: new unexplained thresholds (0.4, 0.5, 0.6, 60 px, 12 px) and border rules resting mostly on colour.
Ported copy, run here (seed 302): wood_circle 0.91, wood_fast 0.80, plain_crossing 0.89, carpet_rolling 0.88,
tile_approach 0.91, tile_fast 0.85, pulsing_light_circle 0.92, pulsing_light_wood 0.88, walker_on_wood 0.93,
walker_on_tile 0.78, stop_and_go 0.88, stop_and_go_wood 0.88; mean 0.88; frames under 0.5: 44 of which
walker_on_tile 14, wood_fast 6, carpet_rolling 6; no false masks out of view. Tuned four 0.91-0.92.
Matches the reviewer's copy. 49-61 ms/frame. Next: walker_on_tile's 14 bad frames, frame by frame.
