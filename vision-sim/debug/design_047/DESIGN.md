# Design 047 — progressive completion of the target (user 2026-11-19)

Goal: lock the right object even on one piece of it; grow and trim its outline over the following frames from
evidence accumulated per colour region; bounded CPU per frame. Replaces design 044's per-net-frame full outline
(boundary.target_outline over the box padded by 2x its size: ~23 ms E-core per net frame, net:target p90 40 ms).

## State carried with the target
- M: the target's mask (as now), carried each frame by the camera's step and the target's own motion.
- E: an evidence map (float, log-odds "this pixel belongs to the target"), same size as the target's window,
  carried exactly like M (with the target's motion). Evidence lives on pixels, not region ids (regions are cut anew
  each frame and their ids change). A region still in the world is carried away from its place under the target's
  motion, so its evidence does not pile up: only what moves with the target accumulates coherently.

## Each frame (net frames and in-between frames)
1. Band: the colour regions met by a band around M's outline. Band half-width = the target's own motion this frame
   + 2 px (the 5x5 Gaussian blur's radius: an edge is located only to that). Colour edges (design 044's thin Canny)
   are computed only on the band's bounding boxes, cut into at most Q pieces per frame in rotation (round robin
   around the outline), Q from the CPU budget (below). A region reaching the edge of the computed piece is open:
   no evidence this frame (unknown).
2. Evidence per region (log-likelihood ratio, target vs other), added to E over the region's pixels:
   a. Points: the LK points already followed this frame that lie in the region (target points, candidate points; no
      extra LK call). Each point's own motion r against two hypotheses: moves with the target N(own, s2) / still
      N(0, s2); s2 the LK noise unit from the background points' residuals this frame (already computed for the
      camera). LLR = (|r|^2 - |r - own|^2) / (2 s2), summed over points. Undefined when |own| <= STILL_PX (the
      hypotheses coincide): no evidence.
   b. Plain region (no points), net frames only: its border's mean equal-prior log-odds of 'moving' from the net
      (design 044's measure), counted once per net frame - the same evidence 044 used, now accumulated, not decided
      in one frame. Light (mean p(light) > 1/2): no evidence.
   c. Nothing measurable: nothing added (unknown is not evidence).
3. Decision per region from the mean of E over it:
   - join M when mean E >= log((1 - ALPHA) / ALPHA) (ALPHA = 0.001: 6.9), and it touches M (one connected object);
   - leave M when mean E <= -log((1 - ALPHA) / ALPHA);
   - else unchanged.
   Regions inside M are checked too (in the same rotation): a still box merged earlier is trimmed when its evidence
   turns negative.
4. M kept one connected region holding the target's points (NET_CONNECTED as now).

## Lock
- Acquisition unchanged (netBb14): the first M is the net's blob; one piece of the object is enough.
- The tracker point = M's centre, so it moves to the object's centre as M completes.

## Budget
- Q (pieces per frame) fixed per run, chosen so that the completion step's median on an E-core is <= 10 ms per frame
  (the present net:target is 26 ms per net frame). Reported with every timing run.
- The full design-044 outline is not run any more (NET_REFINE off under NET_GROW).

## Flag and evaluation
- NET_GROW=1 on top of netBb14's flags (NET_REFINE replaced).
- 40 runs (compare2) + figure scenes (figure_score) + E-core timing (room_wood_ball_s310, taskpolicy background).
- Adopt only if lock and not-object frames are no worse than netBb14 in all three groups and the target step is
  faster; outline may lag a few frames after a lock (late completion is not a failure; wrong pixels are).
