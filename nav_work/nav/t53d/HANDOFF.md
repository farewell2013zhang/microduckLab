# t53d: T53b = T53 (t53c) - CEXT + border-zone trim + object-level test + face growth (design 055 §98). HANDOFF 2026-12-22 -- FINISHED, NOT ADOPTED
Rules: offline only, no NN / monocular depth / GPU / robot; <= 1 heavy process while t54rec records (2 after REC.DONE); df before batches.
Python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. Inputs t53/runs + t53/seg, scorer = t53c post53 copy (post51 rules).
t53c / t47 / t51 / t53 untouched (t53c and t53/e47 code only imported read-only by evalrun.py).

## Changes (all switches in seg53.PS3 / con53.CP; FROZEN = seg53_frozen.py / con53_frozen.py; probe round 1 state = *_p1.py)
1. CEXT=0 (carry past area/colour limits while contradicting: source of the T53 held false s233 9634-9638). Seed veto + trim kept.
2. TRIMB=1: trim border now counts the image edge (cv2 erode used to treat outside as foreground, so zones touching only the image
   edge were never candidates); zones cut by the image edge also use their interior texture as own evidence.
3. OBJ=1: con53.obj_test = object-level test: the outline's own edges (edge normal along the outline normal; T-junction lines
   dropped) together must fit ONE smooth static gain field (inverse depth affine in x,y = exact for a plane, x/1.5 slack),
   RANSAC 80 + refit; needs >= 2 edge orientations else 'cannot tell'; moving iff >= 15 % / 12 px contradict; see-through kept.
   Used in the stop rule (CSTOP: moving = body_test OR obj_test) -> one static-looking edge cannot end a segment.
4. GROW=1: con53.grow: an adjacent colour zone joins a MOVING outline if its own edges (shared band 9 px excluded) contradict
   at object level and its points are not >= 90 % consistent. Dev iteration 1 (the only one): colour reference reset to the grown
   outline (w233 6577 had lost the track because the added face broke the colour check).
Generality: 1 = no carry without continuity (a leftover piece cannot inherit the box's evidence); 2 = the image edge is an outline
border like any other, cut zones keep their interior as evidence; 3 = rigid-body argument (one edge = one number per lag, always
fittable; several orientations pin the motion), no case thresholds; 4 = ownership by co-motion of a zone's OTHER edges.

## Results
Probes (logs/qp_p1.out, logs/qp_p2.out = FROZEN): see §98 table. p2: c1 97 %/0 false, c2 0 movers, s217 curtain 0 false, s233 6577
window 100 % 0 spill, spill probes 0/0/0, s233 9625-9645 0 false (CEXT gone), s233 2280-2390 no rug BUT spill 2326-2337 (grown static
zone carried) and spin 2357-2360 1/4, exit 2361-2368 0/7. p1 (before the colour reset) had spin 4/4, exit 4/7, no spill, but lost
s233 6577 (4/21 found + 3 spill frames). The one allowed dev iteration traded one must-pass for the other.
Full eval (res/sets/cmp_tune.md, cmp_seen233.md): false 0 / 0 (T53 held 5 -> 0); spill frames tune 18 (T47 13, T53 10), seen held
35 (T47 3, T53 37); found 52.1 % / 78.6 %; IoU 0.853 / 0.892. Border trim (2) did NOT remove s233 2561-2570 / 7191-7199 / 7395-7403.
New spill = GROW adding big wall / back zones cut by the image edge (s217 3945-3949 16k px, s217 7311-7313, s218 4380-4388 6k px):
obj_test falsely 'contradicts' on static zones whose outline mixes depths (occluders) or is cut by the image edge.
Runtime 627-969 ms/frame tune, 701-1326 seen held (M1, 1 thread).
Clean held-out (t54rec): REC.DONE not present at freeze -> NOT run. One command when ready (inputs must be in diag45/out
{pose45,cases45,depth45}, t53/seg/TAG.seg44.npz, t53/runs/TAG_frames + TAG.mover.txt; preflight checks this):
  cd t53d && nohup ./evalset.sh clean54 2 "T47 T53 T53b" TAG1 TAG2 ... &   -> logs/SET_clean54.DONE, res/sets/cmp_clean54.md
## Files
evalrun.py (DET T47|T53|T53b runner, own process each), postset.py (scorer + drawings), drawset.py, cmpset.py, evalset.sh, qp.sh, qall.sh,
probe53.py / prb53.py / diag53.py / vid53.py, dev/tobj.py (obj_test check), dev/showtrk.py.
Wrong frames: draw/sets/tune_T53b/wrong/ (list res/sets/wrong_tune_T53b.txt), draw/sets/seen233_T53b/wrong/ (wrong_seen233_T53b.txt),
probe errors draw/p2_*.jpg, draw/p1_*.jpg. Videos (H.264, ffprobe + full decode 0 errors): draw/vid53_{spin_exit,after_leave,userclip_t170}.mp4,
draw/sets/*/v*.mp4 (worst cases).
## Next (suggested)
T53 with ONLY CEXT=0 (change 1) is the clean candidate (removes the held false, should keep T53's tune spill 10). Grow must be gated by
the trim's own test (never add a zone trim would remove; zone 9 at s233 2329 was grown by obj_test and trimmed as 100 % static) and
must not judge image-edge-cut / mixed-depth zones by one smooth field. Border trim needs a diagnosis on its own (not done: hygiene).
No jobs or waiters of this agent are running.
