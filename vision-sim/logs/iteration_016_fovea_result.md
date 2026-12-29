# Iteration 016: full resolution GrabCut, grey matching off, union outline

Measured on held-out worlds seeds 300-301 (already seen) and standard scenes seeds 100-102.
Took 32 minutes alongside data generation.

| | Simple merge | With fovea |
|---|---|---|
| Mean lock, held-out | 75.1 | 67.8 |
| Mean outlined | 69.6 | 65.9 |
| Worst lock | 32.8 | 0.0 |

Standard scenes improved (crossing s2 41 -> 87, circle s2 69 -> 96). Held-out fell, mostly tile_fast
(58/52 -> 0/12) and wood_fast s300 (75 -> 23). One bad lock decides a whole run, so two seeds are
too few to rank versions that differ by a few points.

## Where the frames went (held-out, all frames)
good 66.3; no target with object out of view 9.3; no target with object in view 9.2; before first
lock 7.8; wrong place 2.5; background added 1.9; on shadow 1.6; on reflection 0.9; part of object 0.5.

## Conclusions
- 26% of frames have no target at all; only 8% are wrong targets. Losing it costs more than picking
  wrongly. This is the opposite of where recent work went.
- After a loss the head leaves on a search, so the object goes out of view and stays out.
- Next: stay with the target (iteration 017).
