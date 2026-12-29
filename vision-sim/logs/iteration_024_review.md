# Independent review of iteration 024 design

Verdict: do not build as written.
- Walker: stance foot still, legs pass the hips, so motion and relative position vote against one
  object. Same for a turning box, rolling textured ball, approaching object.
- Lock at 3 frames and memory written at once beat any accumulation; the hold leaks through _start;
  _proven_region can pick a part; _confirm_memory compares looks with each other, so a stable part
  is trusted; _sees_more_of_it overwrites trusted memory on one frame.
- No identity for A and B across frames: Canny splits may differ per frame, pairing is many to one.
- Rows 1 and 2 are one measurement. Row 3 not really measured (background None). Row 4 unreliable at
  highlights. Object and shadow move alike, so separation rests on the network alone.
- rotation-only homography: walking parallax moves still things.
- Gates left in place: area >= 3x blocks a small part taking the body; "unread" merges on contact and prior.
Proposed: lock a group, carried by flow and H; new regions overlapping it inherit membership; test
neighbours by pixels against the warped previous frame or background layer (textured static: out;
flat: unknown); floor lines through it as a shadow cue with the network; no memory writes or restart
until the group has held for a stated reason; grow and shrink reversible.
Not checked by the reviewer: frames, videos, network shadow behaviour, any live run.
