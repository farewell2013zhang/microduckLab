## FOURTH AGENT FINAL (2026-12-20): qp2 DONE, bookkeeping finished -- READ THIS FIRST
No jobs running. res/dev52.md has 'V2 final'; design doc section 96 appended (backup .bak_t52_1212). V2 NOT adopted: dev false 5 windows (T47 0), spill 164-170 blob-frames/set (T47 13), FOUND 15/16, MISS 16/38, IoU 0.691.
Probes: rug2 false 0 miss 39; c1_2 false 23; c2_2 clean; b218_2 spill 25; b217_2 spill 11 (T47 4). Req 1-2 NOT met (all MISS 2357-2366), 3-4 met.
Videos verified (h264/avc1, full decode 0 errors): draw/vid52_{rug2 101, c1_2 67, c2_2 76, b218_2 51, b217_2 61} frames (.mp4).
Next: decision by coordinator; no code change made, held-out not run, nothing frozen.
# t52: "explain the video" selection layer on T51 (design 055, T52 phase 1). HANDOFF (2026-12-20, first agent, handed off at coordinator request)

## BINDING RULES ADDED BY THE COORDINATOR (2026-12-20)
1. Error priority (lexicographic): a still thing marked moving is the WORST error; spill blobs (a mover's outline spilling onto still
   background) come second; misses come last.
2. Baseline: T47 stays the baseline (0 false frames, 18 spill frames when rescored with the T51 scorer, t52/rescore47/). T52 must have
   no more false frames AND no more spill frames than T47 before recall counts at all.

## THIRD AGENT (2026-12-20): dev V1 (dev52.py V1) and qp1.sh were STOPPED by coordinator decision as disqualified by its probes (rug1 4 false + 33 spill, c1 40 false); no V1 dev numbers. qp2.sh no longer waits for QP1.
## THIRD AGENT HAND-OFF (2026-12-20, at coordinator request, ~145k context) -- READ THIS FIRST
RUNNING: qp2.sh (pid 10422, nohup, logs/qp2.nohup), uses the V2 defaults below. Marker: /Users/samsung-pc/MicroduckLab/nav_work/nav/t52/logs/QP2.DONE
  or logs/QP2.FAIL. Stages: 5 probes (rug2 s233 2280-2380, c1_2, c2_2, b218_2, b217_2 -> logs/qp2_p.out SUMMARY lines, logs/p_*_2.txt), then
  measure52 (rug2 2357-2366, rug2 2340-2370, rug1 2340-2370), then videos draw/vid52_{rug2,c1_2,c2_2,b218_2,b217_2}.mp4 (logs/qp2_draw.out:
  ffprobe + full decode result), then dev V2 (dev52b.py V2 -> logs/d_V2.log; LAST dev iteration). At hand-off the first probe was still running
  (no SUMMARY yet). No waiter is running.
PROBE RESULTS SO FAR (third-agent probes, logs/p_t3*.txt; scorer: FALSE = outline < 10 % on truth+8 px, LEAK = blob >= 30 px outside truth+3 px):
  | window | config | FALSE | LEAK frames | IoU med | MISS | T47 (false / spill) |
  | s233 2340-2380 | t2e (before) | 4 | 16 | 0.895 | 4 | 0 / 0 (T47 finds nothing here) |
  | s233 2340-2380 | t3a left-view + own-overlap | 0 | 16 | 0.895 | 5 | 0 / 0 |
  | s233 2340-2380 | t3b + mean-colour rim peel | 0 | 10 | 0.915 | 5 | 0 / 0 |
  | s233 2340-2380 | t3f = V2 DEFAULTS (near+chroma peel + caps) | 0 | 6 | 0.837 | 17 (carry lost after ~2354) | 0 / 0 |
  | c1 s218 2612-2678 | t3c1 (= t3b code) | 15 | 38 | 0.226 | 8 | 0 / 0 |
  | c1 | t3c1e (near+chroma+caps, GROW 1.35 vs pred only) | 0 | 25 | 0.779 | 22 | 0 / 0 |
  | c1 | t3c1j (mean peel + caps) | 27 | 24 | 0.462 | 9 | 0 / 0 |
  | c2 s218 7278-7353 | t3c2f = V2 defaults | 0 | 0 | - | 0 | 0 / 0 |
  b217/b218 not probed with V2 defaults yet (qp2 does it; T47 b217 spill 4, b218 0).
  Spill at s233 2357-2366 (t3b, peel): 121-524 px -> 0-204 px per frame. With defaults (t3f) these frames are MISSES (carry lost), so
  requirements 1 and 2 (spin 2357-2360, exit 2361-2366) are NOT met with the defaults; req 3 (no false after exit) met; req 4 unchanged (met).
  Remaining spill causes: (a) s233: light floor stripe at the box's lower-left corner (2358-2360) and a 3 px light-wall strip along the pillar edge
  (2365); (b) c1: floor patch + moving SHADOW at the box base (2644-2660, 270-990 px) and a band left of the still box during the 150 deg/s spin
  (2629-2635): own-minus-static is clearly negative there (-0.2..-0.7) because the static model fails in c1 (textured static residual 0.23-0.38 per
  px vs 0.07-0.21 on s233; draw/spill52_t3c1d_*.png), so neither the energy test nor the covered/revealed test can cut it.
  Ablations (t3g GROW off, t3h chroma off, t3i anchor cap off, t3j mean peel + caps): the s233 carry loss after 2351 comes from BOTH the growth cap
  and the nearest-colour peel; the mean peel brings c1 false frames back. Chosen by error priority: defaults (0 false everywhere probed).
WHAT I CHANGED (backups ex52b.py.bak_t3, seg52b.py.bak_t3):
  - stopped dev V1 + qp1.sh (disqualified, coordinator decision 1); qp2.sh no longer waits for QP1.
  - seg52b.py: inview_frac() 'left the view' stop (VIEWF 0.25, unclipped prediction); accepted outline must overlap the predicted outline by
    >= OWNOV 0.5 of its own area; anchor: keep = seed union, area <= ANCF 1.5 x seed; carry growth cap area <= GROW 1.35 x max(pred, last) + GADD 300.
  - ex52b.py: frame_data stores raw prewarped image Ikr; peel() in prune (2-px rings x PEEL 6: colour on the background side of the edge (PMODE
    'near' = nearest colour within PR 14 px; 'mean' = t3b form) AND raw covered/revealed test gives own no advantage (PEV 4); run in raw and
    chroma (PCHR 1, shadow-invariant)); best_hyp(amax) cap.
  - new tools: spill52.py NAME A B (blob side / zone / own-static per spill blob + draw/spill52_NAME_f.png). Design doc backed up:
    vision-sim/debug/design_055/track_nav_design.md.bak_t52_1212 (no section appended yet).
EXACT NEXT STEPS:
  1. ONE blocking waiter on logs/QP2.DONE|QP2.FAIL (pgrep loops self-match: wait on the marker files or on the pid with ps -p).
  2. Read logs/qp2_p.out SUMMARY lines, logs/m_rug2_*.txt, logs/qp2_draw.out (video paths, avc1, decode ok), tail -15 logs/d_V2.log.
  3. Fill res/dev52.md: dev bar per criterion (false, spill, found) V2 next to T47 (0 / 13 / FOUND 16/16), probe table V2 vs T47, requirements
     1-4 with numbers (expected: 1-2 NOT met with defaults (misses), 3 met, 4 met), cause of each failure (see above), speed (~3.1-3.4 s/frame on
     object frames). Mark V1 dev as stopped/disqualified.
  4. Append §96 draft to the design doc (backup exists). Do not freeze, do not run held-out s233 outside 2280-2380.
## THIRD AGENT STATE (older note) (2026-12-20 ~12:45): qp2.sh STARTED (nohup, logs/qp2.nohup, marker logs/QP2.DONE|FAIL): 5 V2 probes
   (rug2/c1_2/c2_2/b218_2/b217_2) -> measures -> videos draw/vid52_*_2.mp4 (logs/qp2_draw.out) -> dev V2 (logs/d_V2.log).
   V2 code changes by the third agent (backups ex52b.py.bak_t3, seg52b.py.bak_t3): seg52b: 'left the view' stop (inview_frac < VIEWF 0.25),
   accepted outline must overlap the predicted outline by >= OWNOV 50 % of its own area, anchor cap (keep = seed union, area <= ANCF 1.5 x
   seed), growth cap (area <= GROW 1.35 x max(pred, last) + GADD 300). ex52b: peel() rim peel in prune (nearest-colour side of the edge,
   raw + chroma, covered/revealed raw test, PEV 4, PEEL 6 x 2 px rings), PMODE 'near' (mean = t3b form).
   Probe rounds (logs/p_t3*.txt): t3a left-view+ownov: s233 FALSE 4->0. t3b + mean peel: LEAK 16->10, IoU 0.915; c1 (t3c1) FALSE 15
   LEAK 38 (runaway outlines in the camera spin). caps (t3d/t3c1d): c1 FALSE 0 LEAK 27, s233 carry lost after 2351 (MISS 17).
   near+chroma peel (t3e/t3c1e): s233 0/4, c1 0/25; t3f (cap vs last outline): s233 0/6, c2 0/0. Ablations t3g-t3j: s233 loss after
   2351 is caused by BOTH the caps and the nearest-colour peel; mean peel brings c1 FALSE back (27, t3c1j). Chosen by error priority:
   defaults (near+chroma+caps). Design doc backup: vision-sim/debug/design_055/track_nav_design.md.bak_t52_1212.
## STATE (2026-12-20, second agent, handed off at ~120k context)
- qp1.sh: probes + videos DONE (draw/vid52_{rug1,c1_1,c2_1,b218_1,b217_1}.mp4: h264 avc1, frame counts 101/67/76/51/61, full decode ok,
  logs/qp1_draw.out). dev V1 (dev52.py V1 -> logs/d_V1.log) STILL RUNNING, NO WAITER (the second agent's waiter was stopped at hand-off).
  Marker logs/QP1.DONE | QP1.FAIL. Check: ps aux | grep '[d]ev52'.
- V1 probes already break rule 2 (rug1 FALSE 4 + LEAK 33, c1_1 FALSE 40, b218 LEAK 28, b217 LEAK 24 vs T47 0/0, 0/0, 0/0, 0/4): V1 is out.
- T47 on the dev windows computed: rescore47/dev47.py (+ dev47.pkl): 0 false, 13 unique spill frames (15 blob-frames), FOUND 16/16, MISS 0/38.
  `dev47.py RANGE tag a b` scores any window (probe windows in res/dev52.md).
- V2 code written (ex52b.py, seg52b.py, probe52b.py, dev52b.py; V1 files untouched): face join (edge-agreement), energy part pruning,
  static veto with track occlusion, max gain after pruning, mirrored own motion at unknown lags, gap fill off, KEEPD growth band.
  Interactive probes t2d/t2e/t2f (s233 only, logs/p_t2*.txt): spin 2357-2361 IoU 0.94-0.98 (req 1 outline found), exit 2363-2365 IoU
  0.94/0.71/0.83 with edges within 5 px (req 2 partly), BUT FALSE 2367-2370 (outline on grey wall after the box left) and leaks 60-520 px.
- res/dev52.md = INTERIM report (method, T47 tables, V1 probes, V2 interim requirement table, failure causes). dev V2 NOT run (1 dev
  iteration left). qp2.sh WRITTEN, NOT STARTED (V2 probes 5 windows -> measures -> videos -> waits for QP1 -> dev V2).

## Code (t52)
- ex52.py: the layer. frame_data (12 lags +-1,2,3,4,6,8, rotation-prewarped images, DIS flows from t48 cache or computed, high-pass
  images HP=4 so the shading change of a turning face is not judged); static_fit = depth-free STATIC model per pixel
  (flow_k = per-lag rotation residual + a(p) s_k(p), a = own nuisance gain shared by all lags, s_k = sensor translation direction);
  bg_field (a from outside H, filled from around by normalised convolution); obj_field_nc (own field = smooth field of H's own flow,
  affine extrapolation outside H, lag unknown if < NFIT valid px or < SPREAD of H's extent); energy(H) = per-pixel mean robust
  photometric residual (own for H, static for the rest; pixels covered by H moved at lag k not judged at k; own-unknown lags keep the
  static cost = cannot tell) + WBEH behind consistency (background behind H at r-k vs r+k, only near support) + LAMB contrast-weighted
  boundary + MU; gain = E(static) - E(H). Candidates: seeds (T51 bodies / carried outline / short-lag evidence component) -> graph cut
  on colour superpixels (zones x 12 px grid, networkx BK) with unary own-static (occlusion-aware), NITER GrabCut-like refits, zone snap.
  best_hyp: Occam = smallest candidate within max(OCC, OCCF*|best|) of the best gain. obj_field (homography+ECC) kept, unused (OWN='nc').
- seg52.py: T51 objects (SG.run, frozen eval51 config) -> anchor = seed frame with max gain (none > 0 -> object VETOED) -> carry +-1
  (outline moved by its own field + sensor rotation, hypotheses regenerated, every frame re-checked: pos gain>0 / ct cannot tell
  (dgain > -GNEG) / miss; stop NMISS misses or NCT ct in a row; gap fill <= 2).
- probe52.py NAME TAG A B (per-frame table: status, gain, hypothesis, IoU, leaks, energies of every T51 strict body -> rug vs box),
  draw52.py NAME (video), dev52.py (= t51 dev51 with seg52; XP/PS2 overrides KEY=VAL), qp1.sh (probes + videos + dev V1).

## Probe results so far (interactive probes, s233, before the qp1 queue; numbers)
- Static model + high-pass photometric: the TRUTH box outline beats static at 2330-2360 (gain +131..+827; 2305-2325 small box ~-10..-50
  = cannot tell at this level, T51 strict seeds carry it there); 2365 (box leaving right, only backward lags) = cannot tell (-117).
- RUG T51 bodies 2352-2357: gain -11..-39 (never beat static) -> requirement 4 direction works: the rug is not an explanation.
- From the rug seed alone, graph cuts recover the whole box at 2355 (IoU 0.93-0.98) when the frame is processed on its own.
- OPEN PROBLEM: in the carry, the outline shrinks to one face of the near spinning box (2348-2356 IoU 0.5 -> 0.1): the own field fitted
  on one face does not explain the other (shaded) face, and candidates are tied to the carried outline. Leaks 40-1100 px next to the
  box (wall above the box, floor at the base) on most frames 2340-2351: the energy gives slightly larger regions slightly higher gain.
- Speed ~3.5-4 s/frame on object frames (M1, Python), T51 part ~0.9 s/frame.
## Queue (running at handoff; leave it, read its results)
qp1.sh (nohup, logs/qp1.nohup): probes rug1 (s233 2280-2380), c1_1, c2_1 (user clips), b218_1 (s218 6250-6300), b217_1 (s217 7440-7500)
-> logs/p_*.txt (SUMMARY last line), out/p_*.pkl; videos draw/vid52_*.mp4 (logs/qp1_draw.out has ffprobe + decode check); then dev
V1 (logs/d_V1.log, summary like t51). Marker /Users/samsung-pc/MicroduckLab/nav_work/nav/t52/logs/QP1.DONE | logs/QP1.FAIL.
1 of 2 dev iterations used by this run. Check: ps aux | grep '[p]robe52\|[d]ev52'.
Last interactive carry probe s233 2344-2356 (code state as in the queue minus the last 'keep may grow' change): MISS 0, FALSE 0,
LEAK 9/13 frames (blobs 39-1020 px), IoU 2344 0.82, 2345 0.82, 2346 0.55, 2347 0.69, 2348 0.48, 2349 0.54, 2350 0.27, 2351 0.42,
2352 0.22, 2353 0.22, 2354-2356 0.10; median 0.425; T51 rug bodies 2352-2356 gain -11, -21, -25, -20, -18 (rejected).
## Exact next steps (second agent's view)
0. Start ONE waiter on logs/QP1.DONE|FAIL; when done: tail -14 logs/d_V1.log, fill the V1 column of res/dev52.md (false / spill / found
   vs T47 0 / 13 / 16+0).
1. Fix the V2 false frames s233 2367-2370 BEFORE dev V2 (worst error): add a 'left the view' stop: when the mirrored-motion prediction
   of the outline keeps < 25 % of its last accepted area in view (or the last outline touched the border and moved toward it), stop the
   carry; and require the accepted outline to overlap the PREDICTED outline (not its 15 px band) by >= 50 % of its own area. Re-probe
   s233 2340-2380 (probe52b.py NAME t42v_l_s233 2340 2380) until FALSE 0; also check c1 (s218 2612-2678) where V1 had 40 false frames.
2. Then start qp2.sh (nohup ./qp2.sh > logs/qp2.nohup 2>&1 &) and ONE waiter on logs/QP2.DONE|FAIL. dev V2 = last dev iteration.
3. Then finish res/dev52.md (V2 column, probe tables, videos draw/vid52_*_2.mp4 from logs/qp2_draw.out) and the §96 draft.
## Fix ideas (in order)
1. Carry: regenerate candidates from the WHOLE previous outline's colour zones (zsnap of the warped outline) + per-face own fields
   (two-layer own model: affine per connected face zone) so a second face is explained; do not let the cut shrink below the warp
   unless the dropped part is explained better by static.
2. Leaks: per-pixel Occam (drop superpixels of the chosen outline whose own-minus-static cost >= 0 and that lie at its border).
3. Then dev iteration 2; write res/dev52.md (template: method, probe tables, dev bar, failures with cause).

## Open questions
- Is the gain of a small far box (s233 2305-2325, -10..-50 = cannot tell) enough? Currently T51 strict seeds carry it; the layer only
  re-checks. Should 'cannot tell' frames be kept in a segment, and for how long (NCT=4, CTEND=2 now)?
- The energy favours slightly larger outlines (spills): is an area/Occam term acceptable for near frame-filling objects (an area prior
  of 0.02/px killed the near box at 2355; current Occam rule = smallest candidate within max(30, 10 %) of the best gain)?
- Behind-consistency (requirement 3) is only judged within ~3 px of known background gain (bg fsc <= 3): with a near box covering
  30 % of the image the background behind it has no reliable static gain; how strict must requirement 3 be there?
- Speed 3.5-4 s/frame on object frames; fine offline, but dev runs take hours.
