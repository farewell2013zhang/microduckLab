# Iteration 021: motion judged from points inside regions

scene_tracker.py. Points on object regions are followed one frame; excess beyond the camera's motion
means unexplained. A region with both kinds of point is cut in two. A trail counts as moving after 4
frames of mostly unexplained points. Short test only, seven runs.

| Run | Lock | Outlined | Wrong | Lock starts | Reasons |
|---|---|---|---|---|---|
| static s0 | 0 | 0 | 0 | 0 | |
| static_scan s1 | 0 | 0 | 0 | 0 | |
| carpet_rolling s300 | 89 | 86 | 1 | 7 | hidden 11 |
| stop_and_go s300 | 77 | 37 | 0 | 15 | hidden 35 |
| wood_circle s300 | 58 | 18 | 0 | 15 | hidden 52, faint 10 |
| tile_fast s300 | 28 | 25 | 0 | 7 | hidden 12 |
| walker_on_wood s300 | 1 | 0 | 35 | 28 | hidden 43, faint 17 |

No false locks, wrong frames near zero except the walker. Costs: the target keeps dropping out of
match and returning, and "hidden" fires far too often, usually when it merges with something behind
it, not when anything hides it. Unmatched frames report no outline, so scores fall.

Next: when the target's region grew, cut the old target out of it using prediction and memory, which
is the SAM 2 idea of letting last frame's mask guide this one. Deforming shape fails matching.

## Added: looking for a lost object inside other regions
Fault found by the user: a whole region was compared with a whole object, so an object merged into a
bigger region failed to match and was called hidden. Prediction is only where the search starts.
Now every trail with no region of its own is looked for, by its own colour pixels and mask, inside
nearby larger regions, then cut out. Only if that fails is it faint, hidden or out of view.
