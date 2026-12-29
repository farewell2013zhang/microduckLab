# Iteration 025 design: the target is a carried mask. NOT BUILT. Awaiting review.

Replaces iteration 024, which review rejected (iteration_024_review.md).

## Idea
The target is one mask that persists from frame to frame, not a region chosen afresh.

## Each frame, with a target
1. Carry: warp the mask by camera motion (H) plus the target's own flow.
2. Inherit: closed regions overlapping the carried mask by most of their own area become members,
   whatever way edges cut the object this frame. Membership belongs to the mask, not to regions.
3. Neighbours: for each region or pixel band touching the mask but not in it, measure pixels against
   the previous frame warped by H, and against the same warped by H plus target flow.
   - Fits "stayed" better, with texture: outside the object.
   - Fits "came along" better, with texture: inside.
   - Flat, fits both: unknown. Unknown is neither for nor against.
   Unknown pixels enclosed by the mask's own moving outer edge are taken as inside, which is how a
   flat ball's interior belongs.
4. Outer edge: what fraction of the outline moved with the target against the warped previous edges.
5. Covered and uncovered: pixels at the leading side should have been background before; pixels at
   the trailing side should now match the background layer. Actually measured, unlike today.
6. Shadow or reflection: floor lines passing through the region, darker copy of the floor, ToF on the
   floor, network not calling it an object: together, not any one.
7. Update the mask from 2-6. Grow and shrink are reversible: pixels keep a running vote over frames,
   they are not added for good.

## Memory
Nothing is written to long memory, and old _start and relearning cannot run for this area, until the
mask has held through several frames AND every change in its size, shape and colour has a stated
reason: nearer or further (ToF, contact point), turning (gradual), light (hue kept).
A part that stays stable is not proof of a whole: stability only counts if the outer edge test
passes around the entire mask.

## No target
Candidate masks start from regions confirmed moving over consecutive frames and run the same steps.
Fastest stable candidate, topmost among those moving together, becomes the target.

## Remove
The 3x area gate on merging, the "unread" merge on contact plus prior, one-frame _sees_more_of_it
writes, and the colour path writing outlines to memory.

## Failure conditions, recorded
| Case | Result | Decision |
|---|---|---|
| Same colour neighbour with no edge between | Cannot separate at rest | Motion separates when it moves; accepted |
| Very slow object | No clear "came along" evidence | Holds as unknown; waits |
| Walker: stance foot still | Foot voted outside for a while | Accepted; it rejoins when it moves; mask stays on the body |
| Rolling textured ball, turning box | Surface points differ from outer motion | Outer edge decides, not inner points |
| Walking: parallax on still things | H is rotation only | Open: needs translation |
| Two objects meet, then part | Mask holds both | Votes shrink it as they separate; to test |
| Object leaves its shadow behind on a wall | Shadow cue weak | To test |

## Check frame by frame, then watch the video
walker_on_wood s301, tile_approach s300, carpet_rolling s300, wood_circle s300, pulsing_light_wood s301.
Overlay: mask, truth, each neighbour's vote, first memory write, area / true area.
