# The net predicts on colour boundaries — design draft (2026-11-17, user's proposal)

## Why
Dense net + colour-region fill (design 042, net A): the fill brings back plain objects (walker 0.06 -> 0.66 IoU) but
also blows every false seed up into a whole region (still white box, shadows): on average IoU 0.38-0.59 -> 0.33-0.44.
The fill needs to know, at each colour boundary, *whether it is a moving solid's outline and on which side the solid
is*; a seed pixel cannot tell that.

## What the net outputs (same net family, same cost; only heads and loss change)
At every pixel (the NPU computes dense maps anyway), read only on colour-boundary pixels:
1. boundary kind (4 classes): moving solid's outline / movers' light outline (shadow, reflection) / other boundary
   (still things, texture) / no boundary;
2. ownership: a unit vector pointing into the moving solid (meaningful only on its outline);
3. kept: the dense classes (sky / moving / floor / still / robot) and light, for comparison and for the floor map.

Labels from the truth, from the scenes already made (no regeneration): a moving-solid outline pixel is a class-1
pixel with a 4-neighbour of another class (and that neighbour); ownership = the direction of the gradient of the
smoothed moving mask; light outline = border of the light bit. Loss: cross-entropy on the boundary kind over colour-
edge pixels and true outlines (balanced as before, divided out at use), cosine loss on ownership over true outlines.

## Filling (CPU, online)
In a window around the target (while tracking) or around the net's outline evidence (while looking):
1. colour edges: gradient beyond chi2(alpha, 6) units of the window's median (as before); regions between them;
2. each region's border pixels vote with the net: an outline pixel whose ownership points into the region says
   "inside", pointing away says "outside"; weight = log-odds of "moving outline" against the rest;
3. a region is the mover's when the inside votes outweigh the outside ones (sum of log-odds > 0); no votes: unknown,
   not taken; light outlines vote for nothing (shadows have no owner); a region reaching the window's inner edge is
   unknown. A still white box has no moving outline around it -> no votes -> not filled; the background next to the
   mover sees ownership pointing away -> not filled.
No new thresholds: argmax / log-odds > 0, chi2 at alpha as before.

## Online limits (design 042 budget, robot = RK3566, 15 fps target, 10 fps fallback)
- Net on the NPU every 2nd frame (7.5 Hz), duty <= ~30 % until the board's temperature says otherwise; between net
  frames the outline is carried by the lite tracker (LK points + camera step) - the fill runs on net frames only.
- Extra output channels: boundary 4 + ownership 2 (~6 more at 180x320 INT8 = ~0.35 MB per inference read back):
  NPU time ~unchanged (the 1x1 heads are tiny), CPU read ~1 ms.
- CPU fill only inside windows (the target's, or the few strongest outline clusters while looking), never the whole
  frame: today 2.3-2.8 ms per frame on an M1 P-core in Python (dense refine) -> robot est. x10-20 = 25-50 ms in
  Python, too much; in Rust and window-only: target <= 5 ms on the robot (to measure after the port). The budget's
  core B (target follow 20-35 ms) must hold it.
- INT8 on the NPU: ownership as two channels (cos, sin) survives quantisation; to check with the rknn toolkit.
- Latency: the net's frame is 1-2 frames old when used: the filled outline is carried by the camera step and the
  target's own flow (as the lite tracker carries its mask).

## Evaluation (the 40 runs, never trained on)
Boundary AP (moving outline), ownership accuracy (angle < 45 deg), filled IoU / precision / recall, light share,
CPU ms of the fill; against net A dense (0.38 / 0.47 / 0.59 IoU) and dense + region fill (0.33 / 0.41 / 0.44) at
the same size (A: 90x160 width 8, 0.2 GMAC), then the larger sizes.

## Cost to try
Code ~1 h (labels on the fly, heads, loss, fill, eval); training at A's size ~40 min; evaluation ~20 min.
