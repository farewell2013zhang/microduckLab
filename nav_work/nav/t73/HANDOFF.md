# t73 HANDOFF (T73, design 055 §123 written), 2026-12-30. ROUND DONE.

## Result: T73r1 NOT adopted; T72 stays baseline. Report: res/t73.md (main table, add/remove, outline check, must-checks, next step).
- Dev r1 = T72 on dev (no r2). Final untuned: false2 2 = T72; spill2 win 302 -> 311, all 453 -> 471; miss/hits unchanged; bird 22/22;
  46 -> 95 ms/frame. Adds 92 % right on truth, removes mostly wrong (57/74).
- Outline check: res/outline_check73.json (56 sampled: adds 29/5/2, removes 3/2/15 right/mixed/wrong), drawings draw/outline/.
- Must-checks: draw/must (region graphs, with T72 column + truth), draw/lost (orig | T72 | T73), changed frames draw/fresh59, draw/sim.
- Bedroom box does not loom (res/bedroom_truth_area.txt).
- Videos: draw/videos/s9100_20_60_T72_vs_T73.mp4, draw/videos/bedroom_carpet_walker_s310_50_100_T72_vs_T73.mp4 (h264 avc1 yuv420p, decode ok).

## Code
- rco73.py (step), draw73.py (now with env T72D column + truth), oc73.py (outline check), qpost.sh (post steps), q73m.sh / qbase.sh /
  q73sc.sh / q73dsc.sh, score73*, mktab73, falseall73. Outputs kept: out/final_T72ns, out/final_T73r1 (dbg_*.pkl region graphs).
- Intermediates deleted (out/dev, out/diag, out/repro, scoring draw dirs). Design doc backup track_nav_design.md.bak_t73_2026-12-30.

## Next candidate
Region correspondence inside the detector (additions only) for camouflaged / same-colour misses (s283 cylinder, bedroom blue box 68-84,
T72 lost-hit frames); region graph once per frame for speed.
