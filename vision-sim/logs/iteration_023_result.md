# Iteration 023 result: edge outline, the best version so far

Watershed from seeds; candidate outline judged on closure and inside/outside difference; surface
network as prior. About 32 minutes. Now the default. videos_v2 and samples updated.

Held-out, seeds 300-301 (seen before):
| | keep | surface | edges |
|---|---|---|---|
| lock | 70.4 | 70.4 | 76.6 |
| outlined | 68.3 | 52.8 | 74.1 |
| wrong frames | 8.5 | 14.5 | 9.6 |
| worst lock | 5.6 | 24.4 | 22.2 |
good frames 74.1; background added 14.2 -> 0.3.
Six of twelve worlds now about 95 lock and outline. Weak: pulsing_light_wood 43/28, walker_on_tile
22/52, walker_on_wood 40/65, tile_fast s300 57. Standard seeds 100-102: rolling 33/87/88,
low_contrast 23, two_objects s102 34, fast 86/64/72.

## Correction, found by the user watching the videos
"Background added 0.3%" was misleading: frames whose huge outline moved the centre off the object
counted as wrong place. About 10% of outlines were more than half not the object.
Fixed: (1) a region touching the frame edge skipped the size and shape clues; a thing leaving the
frame only gets smaller, so that now applies to smaller regions only. (2) size weighed 0.1 in the
product, so a 2.5x jump cost only 20%; now 0.3. (3) each tracked frame's own points tested against
camera motion, as a clue. (4) relearning needs a confirmed moving candidate and may not swell.

## Edge regions wired into the tracker (samples/tracked)
Partial objects: highlight and shading edges cut a ball in two; each face of a box is its own closed
region; only one was taken. Fix: touching regions that move together are one object.
Still surfaces flagged: motion of about a pixel passed. Fix: lock only after several frames of
consistent direction. Reflection chosen under a walker: among regions moving together take the top.

Seven-run check after common fate, steady motion and top-of-stack: pulsing_light_wood 88/86, walker_on_tile
66/66, wood_fast 95/93, carpet_rolling 97/90, plain_crossing 73/69, wood_circle 94/73. Picked runs,
not an evaluation. Tracker cost now 44-130 ms a frame on the M1.

## Later fixes on the six-run check
Merging used bounding boxes, so an object took in its shadow: outlines must really touch.
A partial lock wrote a small memory, which then refused the whole object (1887 px vs 423). Memory is
now corrected when a region holds all the earlier outline, is an object and moves with the target.
Clearing the trusted memory there let a bad relock in, so it is updated, not cleared.
