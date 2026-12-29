# Iteration 022b: surface network inside the old tracker

Held-out seeds 300-301 against runs_keep. About 29 minutes.
good 68.8 -> 56.3; lock 70.4 -> 70.4, worst 5.6 -> 24.4; outlined 68.3 -> 52.8; wrong 8.5 -> 14.5.
Frames: background added 1.9 -> 14.2, wrong place 2.4 -> 6.8, out of view 8.3 -> 4.7.
tile_fast 6/12 -> 86/86, wood_fast s300 31 -> 76. plain_crossing s301 72 -> 28, pulsing_light_wood
82/68 -> 42/58, walker_on_tile s300 44 -> 24.
Standard: low_contrast s100 26 -> 84, rolling 95; outlines fall to about 60.

Why: finding improved, outlines worse. The network's object class includes still things, so the
union takes in what the target touches, up to 2.5 times its area. The outline must come from edges
and motion, with the network as a seed (iteration 023).
