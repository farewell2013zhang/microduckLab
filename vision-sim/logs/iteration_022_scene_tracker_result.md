# Iteration 022: SceneTracker full evaluation

Held-out seeds 300-301 against the keep-the-target version (runs_keep). Took about 15 minutes.
good 68.8 -> 25.2; lock 70.4 -> 46.7; outlined 68.3 -> 21.9; wrong frames 8.5 -> 19.5.
Frames: before first lock 7.8 -> 24.9, wrong place 2.4 -> 10.8, background added 1.9 -> 10.5, part of
object 0.9 -> 15.4; no target out of view 8.3 -> 2.3; on shadow 1.5 -> 0; on reflection 0.9 -> 0.
Best: stop_and_go, carpet s301, standard rolling 96-98. Worst: two_objects, fast about 0.

Short test of seven runs looked much better than this. Those runs were not representative: seven
picked runs are not an evaluation, and two_objects and fast were not among them.

## Why
- Slow to start: 4 frames of mostly unexplained points on a region; smooth objects have few points.
- Outline after cutting from a merged region is last frame's shape, often wrong; found-inside copies
  the old mask, so part of object and background both rose.
- Walker: matching fails as the shape changes, then it locks onto still objects.
Old tracker stays the default. SceneTracker stays an experiment, --scene.
