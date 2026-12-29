# t61: T61 item 1 (offline mover detector, design 055): motion evidence PROPOSES movers (S1 contradiction-cluster seeds / bounded gain,
# S2 body without a colour zone, S3 compensated local-change seeds) + smooth backyard animals (y61 render). HANDOFF -- STARTED 2026-12-25
Baseline NEW = V1w+W1+W2b (t59/evalrun59.py). Rules: offline CPU (+ Blender EEVEE for the render), <= 2 heavy processes, no GPU-paid jobs /
robot / commits; t58 / t53 / t59 / t60 files never edited (t61 copies, flags default off). Python ~/MicroduckLab/.venvs/vision-sim/bin/python.

## Plan + expected step times (written before the work)
1. plan61.py (= plan60 with smooth animal transitions) + bk61.py (= bk60 + fold/flap wing blend column): ~1 h build + check.
2. y61 render 8 x 1500 frames (seeds 601-608, same configs): 1 Blender slot ~2-2.5 h (in the background while developing with the other slot).
3. Development of S1/S2/S3 (flags in t61/seg61.py, seeds61.py) on: diag59 cases (sim real s310 f55-105, s321 f44-82), t58 probe chunks of
   tune/seen233 (incl. s233 2280-2380), full tune + seen233 for the pick, old-t60 yard y60c + y60f (the only 2 yard sequences used for dev).
   ~5-8 h (detector ~1 s/frame).
4. Final queue (no tuning): candidate on twin fresh t59 (26.7k chunk frames), sim held-out 64 seq (10.7k), NEW + candidate on y61 (12k each):
   ~61k frames x ~1.1 s / 2 slots = ~9-10 h; scoring + drawings + videos ~1.5 h.

## Added 2026-12-25 23:00 (coordinator): S4 "appeared object" (user rule)
A connected blob >= 50 full-res px (= 13 half-res px; the detector works at half res, so S4MIN = 13 half px) that has NO correspondence in the
previous frames and then stays (no move / change / disappearance) counts as a mover and is held like a stopped target (3 s hold).
Correspondence test = corr61.py (shared with S3): static warp (sensor rotation pre-warp + detector per-lag rotation residual om) + the whole
epipolar parallax segment rho 0..12.5 /m + a +-J px window for the ego-motion error (J from the measured per-lag background residual sigma,
2.5 sigma, 1..3 px, +1 without om) + photometric tolerance (5x5 patch, exposure gain removed). Unknown (out of view / border / smear) is
never evidence; disocclusion check against the parallax difference of the blob's ring depths. Persistence N (default 8 frames) picked on dev
data. S4 is evaluated alone and in combination with S1-S3, same gates / final evaluation; drawings of S4 detections and rejections (reasons).

## Code (t61)
plan61.py, bk61.py (render; res/smooth_check.txt), q61r.sh (render queue), seeds61.py (SB / S1 / S2 / S3 / S4 + linking), corr61.py
(correspondence test), seg61.py (t58 seg53 + hooks), evalrun61.py CFG K NW NAME ROOT TAGS (CFG = NEW[+SB][+S1][+S2][+S3][+S4]),
dsc61.py (twin / sim scorer NEW vs candidate incl. refl class), score61.py (yard scorer = score60 + refl class), cmpk.py (pkl diff).
ID check: evalrun61 NEW on s310 chunk 0 == t59 NEW pkl bit-exact (0 of 167 frames differ).
Render: 12 min per sequence (1 slot) -> y61 done ~00:05.

## Timeline (actual)
Render y61: 22:27 -> 00:20 (1.9 h, 1 slot, 12-15 min / sequence), conv ok; smooth check res/smooth_check.txt.
Dev (one slot during the render, two after): diag59 cases 22:37-23:26; probe S1+S2 / ALL + old yard 23:30-01:35; SB probe 01:35-02:30;
dev round 4 (S4 fixes) 02:30-03:40; dev round 5 (OVX=0 + combos = final pipeline) 03:45-05:00.
FINAL queue q61.sh "NEW+S1+S2+S3+S4+OVX=0" started 05:03 2026-12-26. Expected: fresh59 ALL ~6 h, sim ALL ~2.4 h, yard NEW ~1 h, yard ALL
~1.5 h on 2 slots -> eval done ~16:00; combos + scoring + drawings ~1-1.5 h -> logs/Q61.DONE ~17:30.
Variants scored (combo61 of the single ALL run): C12 = NEW+S1+S2, C12_S3, C12_S4, C12_S3+S4; yard also NEW.

## Dev results (tune/seen233 probe = 11 t58 probe chunks of s217/s218/s233 incl. s233 2280-2380, 2381 frames; diag59 cases; old yard y60c + y60f)
See res/t61.md "Development". Choice: S1 (contradiction-cluster seeds, with BVEL coherence) + S2 kept; SB (bounded gain) NOT kept (probe: spill 4->1
but 2 segments lost / hits 305->277 = trades spill for misses); S3 kept as a variant (probe false 0, spill 4->7, segments 21->25; old yard 6/28
segments, 5 false frames); S4 kept as a variant only to be evaluated (probe 137 false frames after 3 fix rounds: disocclusion slivers next to
near static edges, floor next to undetected movers, rug highlights; held 3 s each) - not adoptable as built.

## Scoring addition (coordinator / user 2026-12-26, added while the final queue ran; detector queue untouched)
Fixed before any final result: a FALSE region lying within max(16 half px, 0.5 x max(truth bbox w, h)) of the truth mask in the same frame
(truth >= 40 half px) counts as SPILL ("a mover is there"). Extra columns false2 / spill2 in dsc61.py (twin / sim) and score61.py (yard);
the old false / spill are kept. S4 false frames (regions of combo id >= 10000 in C12_S4) are split by a fixed rule (dsc61.s4group):
beside_mover (the rule above) | disocclusion_sliver (min side of the rotated bbox <= 6 px or elongation >= 3) | light_highlight (rest).
Counts + example drawings go into res/t61.md. (Dev check on the probe: C12_S4 false 137 -> false2 127; groups 11 / 112 / 23.)

## FINISHED 2026-12-26 ~17:30
q61.sh DONE 16:47; its scoring pass produced empty dsc tables (REFN unset) -> q61s.sh re-ran scoring only (DONE 16:53), detector outputs
untouched. Results: res/t61.md section 4, res/t61_tables.txt; design doc §107 (backup track_nav_design.md.bak_t61_2026-12-26).
Verdict: nothing adopted, NEW stays. C12_S3 finds 13/16 yard animal visits (NEW 0) and segments 85 -> 179 pooled, but false 2 -> 267 and
major spill 237 -> 496 pooled (twin mostly) -> trades false/spill for misses -> user decision. C12 worse on false/spill; S4 not adoptable.
Videos: draw/yard61_C12_S3/video_*.mp4, draw/yard61_C12_S3+S4/video_*.mp4, draw/videos/*.mp4.
