# Iteration 019: single-frame surface network

User's design: one frame says what a thing is; many frames say whether it moves. Surface: background,
object (moving or still), floor, robot. Over it: shade, reflection. Colour frame only.

Validation (random floors, 6000 samples): w16 15158 params object 0.74 floor 0.86 shade 0.14
reflection 0.43; w32 53350 params object 0.82 floor 0.91 shade 0.20 reflection 0.54.

Held-out worlds, 12 worlds, never trained on, seeds new to the net:
w16 objects 0.83, floor 0.95, target covered 93%, found 99%, 3 ms M1.
w32 objects 0.89, floor 0.97, target covered 97%, found 100%, 6 ms M1.
Walkers, which the multi-frame net missed (IoU 0.31), covered 91-99%.

Caution: simulated objects are flat coloured, hard edged and sit on simple floors, so telling object
from floor is far easier here than in a real room. Expect a real drop.

Plan (iteration 020), to be shown first:
- object map per frame from w32
- move or not from multi-frame evidence inside each object region
- outline = object region at the target, not colour; memory learned from whole outlines
- final outline scoring back on
