# T49 result: absolute bar, tune vs held-out (frozen = dev W2; s233 run once, frozen)

Frozen: X9 TRAJ3=1 WINU=2 BORDER=1 SIZEK=0.07 OWN=2 JIT=8; CX CHAIN=3; PS STOPF=1 LINKGAP2=8 (+ T48 base TRAJ2/TNONE/BIGZONE, OKN=0).
No NN, no depth/rigid 3D, half res, offline. Details: res/eval49_tune.md, res/eval49_held.md; gate res/clips49.md.

| criterion | tune (s217+s218) | held-out (s233) |
|---|---|---|
| 1. 0 false movers while nothing moves (windows) | 328/329 (99.7 %) FAIL | 97/97 (100 %) pass |
| 1b. no wrong still-target flag (rule 5, frames) | 262/270 (97.0 %) FAIL (s218 8753-8760, still box behind table) | 137/137 (100 %) pass |
| 2. every visible moving segment found | 30/54 (55.6 %) FAIL | 40/56 (71.4 %) FAIL |
| 3. start <= 3 frames from onset | 2/2 (100 %) pass | no real onsets in the windows (n=0) |
| 4. <= 2 frames missed at the end | 23/30 (76.7 %) FAIL | 27/40 (67.5 %) FAIL |
| 5. 0 middle misses (segments) | 29/30 (96.7 %) FAIL | 39/40 (97.5 %) FAIL |
| 6. outline IoU median >= 0.7 | 0.806 pass | 0.869 pass |
| OVERALL | FAIL | FAIL |

Other: frames hit / visible-moving 350/752 (46.5 %) tune, 508/1016 (50.0 %) held. Full-frame false movers per window 0.00-0.01 tune,
0.02 held (one object: s233 2309-2345 red rug, inside windows that also hold the moving target, so not counted in criterion 1).
ms/frame (M1 Python, 1 thread, 2 processes, nice, incl. ~20 DIS flows): tune 755, held 880 (dev cached-flow stage ~440).
User clips (gate): s218 t170-174 found, 0 false frames, start -2 frames, 0 middle misses, IoU 0.878 (end misses 7);
s218 t450-454 nothing flagged (0/76 false frames). GATE PASS.
T48 re-scored under rule 5 (rs48.py): T48 wrong still flags tune 0 (s218 8762 now OK), held 0 (s233 8356-8357 now OK).
