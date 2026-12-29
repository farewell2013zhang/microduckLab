# Iteration 020: objects first, motion from frames, a reason for every loss

Design from the user. scene_tracker.py, the old tracker stays for comparison.
1. Single-frame network gives a first division into object regions: a prior, a place to start.
2. Regions are followed through frames, compensated for camera motion.
3. What camera motion, rotation and light cannot explain is a moving candidate. Light changes
   brightness, not position, so it never counts.
4. With a target, match it among the new frame's regions first.
5. Not matched: find out why before anything else.
   out_of_view: predicted outside the picture: follow it with the head.
   hidden: predicted point inside a larger region: keep predicting.
   faint: neither: the network missed it, use NanoTrack nearby.
6. Gone only after about 3 s of none of this working.

| Limit | Fails when | Decision |
|---|---|---|
| Regions are connected pixels | Two objects touching | Open: split by motion and memory later |
| Travel 25 px means moving | Slow, or far object | Open, to measure |
| Larger region at predicted point means hidden | Object passes in front of target | Accepted for now |
| Depends on the network | Real objects unlike the simulated ones | Calibrate on real pictures |
