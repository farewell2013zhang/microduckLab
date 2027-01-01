# t80 HANDOFF - SESSION 5 (2027-01-01): BOUNDARY STEP v5 (bt5) per user questions on bt4 s233 f2306; NO evaluation runs
STATE: qbt5.sh (R=bt5) DONE 11:24 -> draw/bt5/<tag>/, draw/bt5/cases/ (4 case crops, rows bt4 code V5=0 / bt5), res/bt5_table.md.
Backups of session-4 code: bnd80_s4.py.bak, bt80_s4.py.bak, det80b_s4.py.bak. bnd80 P['V5']=1 switches all session-5 changes
(BNDP env override, e.g. BNDP=V5=0 reproduces bt4). Diagnostic tools: dg80.py (dump frame pkl), crop80.py, path80.py (where two px
connect), cv80.py (curve keep decisions, DBG records), cases80.py.
Causes found (s233 f2306):
1 tan patch/pillar: pillar-tan curve end (74,36) is a staircase tip (2 own neighbours); 1-px gap to the junction (72,35); the JG
  junction-gap step skipped it because 'done' = >= 2 neighbours; its tangent ray passed diagonally through the 8-connected curve.
  Fix: end closed only if another curve/completion touches it; supercover ray; + 'path' completion along colour-step px (C>=GCL 1.0,
  <= GPR 10 px). Closed here by the T junction gap.
2 far ball (r~3 px): d=3 side points cross the whole ball; C1 <= 2.8 at its bottom (ramp subtraction 2*1.5*min slope, TU 8.5 inflated
  by clutter in the 15x15 window). Fix: two-pass TU (median of fine spread excluding px within 2 px of pass-1 long kept curves) +
  small-blob closure detector (centre vs 8 ring sectors, >= BLS 4 units and >= BJ 4 JND) -> ball own region.
3 table legs: leg brown vs blue differ ~60 dE but C1/CR <= 2.7: same clutter-inflated TU + d=3 crossing the 2-3 px leg; line contrast
  formula |c-mid|-|A-B|/2 under-rates colour lines. Fix: two-pass TU, thin-structure C0 at d=1.5 where the 3-px side point is on
  another edge, line contrast = distance to segment A-B, ridge px between two step flanks >= 1.5 px dropped (thin object keeps a region).
4 crooked line: pillar base (x141-178, y162->158, contrast only 1-4 L*): NMS runs 10/14/6/5 px (1.5 px bend); sub-pixel peaks linear
  (rms ~0.2). Fix: fit_straight (DP on sub-pixel chain, TLS fit, rasterise when rms<=0.5, max<=1.1) -> runs 10/10/10.
Later fixes in session 5: thin C0 only when the OUTER sides (+-3 px) differ (LSD 0.5; grout stays a line, no sliver regions); ridge
drop decided per line curve (LDF 0.7) and only when its sides differ; 'path' completion only to ANOTHER curve ahead of the end (own-
curve targets made small loops on tiles / paving). Closure rule (CLS) never fired on the test frames (blobs do the job).
bt5 vs bt4: stab s233 .95/.94, s321 .86/.88, y60c .74/.72, y60f .81/.81, others equal; oncurve+texture-outline = 1.000 (oncv < 1 only
by texture-zone outline share onz); curve px inside a region (new metric) y60c .62 (bt4 .67), y60f .39 (.45), s321 .106 (.101),
s310 .090 (.088). Side effect: sunlit floor bands near the s233 ball now kept as curves (visible bands).
WAITING for user review of bt5. Tried and rejected: TU = 25 % quantile (TUQ) -> shading bands on green box / floor everywhere.
Speed: 0.14 s/frame (bt4 0.07): two passes + blobs.

# t80 HANDOFF - SESSION 4 (2027-01-01): BOUNDARY STEP v4 (bt4) per user feedback on bt3; NO evaluation runs
STATE: bt4 DONE (qbt.sh R=bt4, 10:26-10:31): draw/bt4/<tag>/ (6 png each) + res/bt4_table.md (mkbt.py). Reported to parent; WAITING for user.
bt4: oncurve 1.000 all clips; stab >= old except yard (y60c .72 vs .82, y60f .81 vs .85); yard pot still merges.
Then report to parent and WAIT for user review. Backups of session-3 code: bnd80_s3.py.bak, det80b_s3.py.bak, bt80_s3.py.bak.

## Session 4 changes (bnd80 SEG=3 default; det80b regions() VISB=1 uses it; all params declared in bnd80.P with comments)
- Visibility: CIE units (L*0..100); unit floor = max(sensor noise, JND 2.3 dE, Weber WF=8 % -> dL*=WF(L*+16)/3) (ASSUMPTION, declared);
  thin lines floor x LATT 0.5 (integrated line contrast); TU eroded over TUE=7 px (a smooth side next to texture keeps its own unit);
  TV 3.0; every curve needs median CTR >= CMIN 1.5 (falls to CMINL 1.0 for straight curves >= 40 px), sig = med x sqrt(min(Leff/4, 16));
  curves < LMIN 6 px need 2 TV unless they touch a kept curve; faint curves (>= 0.7 of the rule) kept if the previous frame's kept
  curves (warped by the static law, det80b warp_curves) cover >= 60 % (temporal support).
- Soft edges: step curves with fine/coarse contrast ratio < SOFT 0.45 and coarse < 2 TV = SHADOW-EDGE CANDIDATES (Ed['SH']), no boundary.
- Completion only with evidence (user): 'T' (end meets another curve at >= 30 deg within 8 px; or junction gap <= 3 px), 'line'
  (straight / cocircular end pairs <= 14 px; tangent extension meeting a collinear curve; corner = two tangent rays meeting <= 14 px),
  'border' (end <= 6 px from frame). Ends include staircase tips (2 touching neighbours).
- Regions (segment3): 4-connected components of non-barrier px; barrier = kept curves + completions + texture-zone outline minus
  texture-zone interior edges (zones = visible-curve density >= 0.3 in 9x9, closed, >= 120 px); barrier px / pockets < 8 px assigned
  by a watershed restricted to them. No watershed meeting lines, no G2 cuts, no region-level propagation (it kept/invented lines).
- bt80.py: col 4 kept curves + completion by evidence type + shadow candidates + open ends (cyan squares); col 5 boundaries coloured by
  support (visible curve / completion type / texture outline / none), interior texture edges magenta, curves inside a region grey;
  new metric oncv = fraction of region-boundary px within 1 px of a visible curve or completion (onv / onc split).
- Seen on tests: s217 f3912 box face dashes gone, checker = one region, wall faint line kept; s233 f2306 pillar/floor shading lines
  gone, blue box closed after junction-gap fix; yard y60c pot STILL merges (pot base on the lit side has no kept curve; noisy paving
  raises the unit), most paving joints not kept (fragmented in stone noise).

# t80 HANDOFF (T80, design 055 §130) - SESSION 3 (2027-01-01): COLOUR-BOUNDARY STEP (user priority change)
STATE: Q80 dev run (det80 n80) STOPPED by user priority change (processes gone, logs/Q80.FAIL written, out/dev/n80 deleted). No dev
scores. User: FIRST make colour boundaries right, report stage-1 boundary drawings + numbers, WAIT for user feedback before any
evaluation run. Then continue det80b hints / dev gate.

## Session 3 RESULT (boundary step, reported to parent 2027-01-01 ~10:00; WAITING FOR USER FEEDBACK, no evaluation runs)
- Current bnd80 (final of session 3): steps and lines use the unit of the SMOOTHER side (side spread + TU at that side point,
  TU = RK 2 x median over RWK 15 px of the sigma-1 colour spread); the step contrast is reduced by the ramp the smaller side slope
  predicts (shading); ridge (Hessian RS 0.8) lines for grout; curve significance = median contrast x sqrt(Leff/L0) >= TV 2.5;
  endpoint bridging (tangent over GT 5 px, up to GB 10 px); no hysteresis (it added texture bristles). Regions SEG=2 = zone markers
  (dist > MR 3 px from kept curves and coarse gradient G2 < ZG 1 texture unit; thin zones dist > 1.5 px) + E-guided watershed; curves
  extended to the image border (BB 6). SEG=1 (superpixel visibility merging, VF) kept as option; it leaked through gaps and left
  slivers. det80b VISB=1 path uses segment(Lab, E, G2).
- Run bt3 (qbt.sh R=bt3): drawings draw/bt3/<tag>/*.png (6 per clip), metrics res/bt3_table.md.
- Seen by eye: tiles s321 = all grout lines found, wall speckle / wood grain gone, boxes and post outlined; wood s310 = plank lines
  and faint joints found, ball its own region, some invented wiggly region boundaries on far planks where lines fade; twin s281 =
  floor clean, box separated, some junction gaps; yard y60c = edges good (pot outline, faces, paving joints partly dashed) but REGIONS
  LEAK: pot merged with grass / floor through contour gaps (pot rim vs hedge has no kept curve) -> main open problem (region closure
  through gaps; ideas: larger MR where curves are long and collinear, bridge between endpoint pairs (not only to curves), coarse-scale
  colour zone cut calibrated per smoother side).
- New stability (carried boundary px within 1 px) is lower than old on twin (0.80 vs 0.88-0.94) and yard (0.70-0.75 vs 0.82-0.85),
  equal on tiles / wood; new visible fraction higher everywhere (0.91-0.98). Speed new 0.08-0.11 s/frame (old 0.23-0.61).
- det80b contact-cut / hints / aperture code untested on dev (waiting; continue after user feedback on boundaries).
- qbt.sh is not running; no waiters of T80 left.

## Session 3 work
- bnd80.py (NEW): visible boundaries. Rules (user 2027-01-01, binding): a boundary exists where the boundary itself (edge band / thin
  line) clearly differs from at least one side, judged integrated ALONG the contour against the surrounding texture spread at a scale
  above the texture element; side colours equal or not does not matter (grout between identical tiles IS a boundary); no merge across a
  significant line; shading ramps are not boundaries; noise stays out; temporally consistent.
  Implementation: steps = Di Zenzo gradient at s=1 (NMS localisation), contrast |L_s(p+dn)-L_s(p-dn)| minus the ramp the side slopes
  predict, over (side spread + TU + NF), TU = RK x median over RWK=21 px of the fine (sigma 1) colour spread = surface repeatability
  (clutter does not raise it, dense texture does); lines = Hessian ridge/valley at RS=0.8, centre vs side mean minus half the side
  step, same unit; curves = 8-connected candidates, significance = median contrast x sqrt(Leff/L0), Leff = min(px, main-axis extent)
  (wiggly curves count little), keep >= TV=2.5 (steps also if median CTR_2 >= TV). Regions = 4 px grid watershed superpixels, greedy
  merge of pairs whose shared boundary has < VF=0.7 of px within 1 px of a kept curve, tiny < 8 px to most similar neighbour, then
  snap (core + watershed on E-guided image). det80b PR VISB=1 uses it (regions(): bnd80 + propagate with visible-edge support +
  smooth_bnd); VISB=0 = old reg75 path.
- bt80.py SET TAG A B STEP OUTDIR: old vs new drawings (6 columns, 2 rows: original clean | old raw reg75 | old refined+propagated //
  new visible edges | new regions | new mean-colour fill + truth) + metrics json (boundary px/frame, fraction visible (3x3 max CTR >=
  TV), stability = fraction of boundary px carried to g+1 by the static law (nearest tile homography after pose rotation) within 1 px).
- qbt.sh (R=bt1): bt80 on 8 dev clips (s321, s310, s280, s281, s233, s217, y60c s603, y60f s606) -> draw/bt1/<tag>/, logs/qbt_bt1.log,
  markers logs/QBT.DONE / QBT.FAIL.
- det80b.py also got (before the priority change, untested on dev): contact-step cuts (hint a, contact_cuts), floating-face join +
  outer-boundary hints (boundary_hints, floor flood FLC), aperture test on motion_split pieces (APF), prevlab = pre-cut/split labels +
  union of moving derived pieces. Test s321 60-74 (draw/st1_d/, draw80b.py): the moving front face is cut from the back boxes and found
  moving as one region (t 3.2 px/f). det80b_v1.py.bak = version before these.
- RENDER BUG (user): vs59rea_boxes_tile_cardboard_s321 from f63, grey box shape at the right corner of the rightmost cardboard box keeps
  changing outline (z-fighting). s321 is a DEV clip (simdev), not final (finals = all sim except DEV2). Do not tune on that corner.
- No dev carpet / photo-texture clip exists (all carpet/photo sim clips are FINAL sets) -> boundary drawings cover tiles, wood, twin,
  dP, yard only.

## (session 2 text below)
# t80 HANDOFF (T80 region-correspondence main detector, design 055 §130) - STAGE 3 DEV RUN (session 2, 2027-01-01)
RUNNING: q80.sh (nohup, restarted 09:06 with balanced split simdev+dY+tw s280 | dP+tw s281; tw merged from twa/twb before scoring) = det80 on dev simdev+dY | dP+tw (2 procs, out/dev/n80), then q80dsc.sh n80 -> res/dev_n80.txt,
then stage-1 drawings draw/st1_n80/<tag>/ (WATCH s310 90-130, s321 55-80, s280 2450-2480, s281 8500-8530, s233 2300-2340).
Markers logs/Q80.DONE / logs/Q80.FAIL; log logs/q80_n80.log, det logs logs/det_n80_*.log. Expected ~5 h (1.15 s/frame, ~29k frames).
Stage gate: compare res/dev_n80.txt vs ../t78/res/dev_b76.txt (rules below, item f). If clearly worse -> diagnose, report, no finals.

## Session 2 changes (det80.py; backup of session-1 code det80_s1.py.bak)
- refine() (REF=1): weak small blobs (< SBA=120 px, enclosed >= SBE=0.6, boundary step < WST=3 noise units) merged into surround;
  watershed edge snapping of a <= 2 px band (cores = 5x5 / 3x3 uniform windows); 2 passes of 3x3 majority on boundary px with weak
  gradient (< GWK=2 x local noise). Drawing panel 2 = raw reg75 boundaries, panel 3 = refined (draw/st1_b/ on s321 55-80): floor noise
  blobs gone, tile edges straighter; grout strips stay thin regions (real).
- ring static law (item b done): static_law() picks among tile homographies + global + ring-fitted affine by the RING cost (dilate 8
  minus dilate 2, textured px); fallback own cost when ring < 30 px. law_cost uses the same law.
- speed (item c): pass 1 lags +-2, +-8; pass 2 (+-4, +-16) only for regions with a moving lag or a testable unknown; fast static path
  (cs <= FSK=1.3 x frame median static cost with sep >= DSH -> static, no search; flat -> unknown 'flat'); lag-8 search around the
  lag-2 result (scaled, radius 6); step-3 grid. 1.15 s/frame (reg75/tex69 alone 0.4 s -> 0.4 s/frame target infeasible without
  replacing the region layer; matching 0.46, pairs 0.19).
- motion_split() (item a, SPL=1): non-moving region sharing >= SPLMIN=6 px with a moving region -> watershed pieces (SPG=9 px grid seeds,
  only within 2 SPG of the mover) matched under the neighbour's law vs static at all lags (DJ); m / s / u per piece; only applied when a
  piece moves. On s321 f66 the front face is still not recovered (uniform face, horizontal motion along horizontal edges = aperture,
  same-colour boxes behind) - inherent hard case, the top strip + sides are found.
- old atom SPLIT removed (never fired).

## User feedback 2027-01-01 (binding, via parent) and state of its implementation
1. Drawings: col 1 clean (no truth), truth only in col 5, legend states each column. DONE in draw80.py (q80.sh uses it for st1_n80).
2. Temporal region consistency: DONE as first version in det80b.py (NOT det80.py: the running queue spawns det80.py per family, do not
   edit det80.py until Q80 DONE). propagate(): previous frame's final regions carried by their own median flow (after rotation prewarp)
   -> predicted labels; fusion classes = predicted x current: slivers (< 4 MINA) go to the largest class of their CURRENT region only
   (transitive sliver chains merged the whole scene in v1); a current boundary inside a predicted region is kept only if its step
   >= WST (unmeasured step = keep; v2 bug default 0 merged wall + boxes); a predicted boundary inside a current region kept only if the
   3x3-max gradient / local noise median >= GS=2.5. PR PROP=1, GS. F.prev set in run_chunk, reset per chunk.
   Test s321 55-80: draw/st1_c/ (f70): floor tiles now whole and stable over frames, raw noise lines gone. Open problems seen:
   (i) motion_split pieces (scalloped watershed pieces on the back box and the purple post) are propagated and kept because wood grain
   'supports' them -> do NOT propagate non-moving split pieces (store F.prev before motion_split, adding only the union of moving pieces
   as one region), or require support along the piece boundary as a colour STEP (stats step), not raw gradient;
   (ii) one false moving piece on the post (t 0.0,-1.0) from the split;
   (iii) moving box front face still merged with the back boxes in one region (item 3 below is the intended fix).
   Speed det80b ~1.5 s/frame (propagation adds ~0.15 s: per-region loop + extra stats()).
3. Single-frame split/join hypotheses (weak priors, confirmed by multi-frame correspondence, general): NOT STARTED. Plan:
   (a) ground-contact line: for each region touching the floor region(s) (floor = large static region(s) at the image bottom under the
   ground-plane law), its bottom contact polyline; along one region, a step (vertical discontinuity >= 3 px over <= 2 px horizontally)
   in the contact line = two objects at different depths -> cut the region along the vertical through the step (snap to the nearest
   colour edge / T-junction) into two hypotheses, each matched separately (region correspondence decides);
   (b) floating face (no floor contact) sharing a long straight aligned edge (>= 0.6 of its width, collinear fit residual <= 1 px) with
   a face below -> same-object hypothesis (join prior, e.g. box top face + front face), and separation from regions touched only
   across a depth step;
   (c) T-junctions / long straight smooth contours as outer-boundary hints (reg75 border ownership already computes T-junction counts).
   Motion then confirms: hypotheses only change which pieces are matched/grouped, never create a mover without correspondence. No finals run. Design doc NOT yet backed up / appended (do at the end: .bak_t80_2027-01-01, §130).

## Brief essentials (from parent, 2027-01-01)
New main detector = colour-boundary regions + region correspondence at lags 2/4/8/16 both directions + motion laws + grouping +
persistence; T78b outputs only as extra candidate source (SEED). Rules 1-10 of the brief are binding (no NN, no per-pixel voting, unknown
never evidence, motion grows with lag, 3 s hold, one-object rule, shadows lowest cost, generality, numbers declared).
Baseline T78b (= T78n4): outputs deleted; use T76 outputs ../t76/out/final_T76 (near-identical) for drawings / SEED and the T78b numbers
in ../t78/res/t78_main_table.md (false2 2/2, spill2 303/450, miss 2046, hits 4825/155, bird 22/22, re-acq 21/0, flicker .154/.193).
Dev sets ONLY for tuning: tw (t59a_l_s280, t59b_l_s281; chunks ../t62/out/dev/base/tw/main1/C12_S3+S4), simdev
(vs59rea_room_wood_ball_s310, vs59rea_boxes_tile_cardboard_s321; chunks ../t61e/out/final/sim/main1/C12_S3+S4), dP (t42v_l_s217/s233),
dY (y60c_l_s603, y60f_l_s606). bedroom s310, s9100, twin s283 are FINAL clips: never tune on them (drawings of them only in stage 4).
Scoring: copy ../t78/q78dsc.sh (dev) and q78sc.sh / falseall78.py / mktab78.py / flick78.py / cls78.py (finals) into t80 and redirect
D=$N/t80. det80 output pkls have the same format as the old chain (frames {f: [(id, packbits)]}, held id + 100000), so dsc61e /
score78 / heldchk64 read them directly. ~37.7k final frames.

## Code (t80)
- det80.py: detector. Env IN (chunk dir defining tag_a_b chunks), OUT, ONLY=a-b (restrict frames), WATCH + DBG80 (debug pkls), PR=K=V.
  Steps: regions = reg75.hyp (tiny pieces merged) + stats(); pair(): rotation-prewarp of g+k (pose), DIS flow, tile homographies
  (TYxTX=5x3 overlapping tiles, RANSAC), noise unit tau; match_region(): batched cost (cv2.remap sampling, edge-weighted capped Lab
  distance / tau; outside band weight BWO=0 now - the outside band dominated costs of movers), static = min over nearby tile laws + 1 px
  slack + aperture check (2 px), translation = step-2 grid up to VMAX=8 px/frame x |k| (cap 40) at the first lag of each side, then
  2x previous +-3 px, + region median flow candidate, 0.5 px refine; similarity from region flow (LMEDS) refined in scale.
  region_law(): linear fit d(k) = v k over measured lags, needs NMV=2 moving lags, both sides, residual <= RF, |v| 16 >= 2.5 px.
  SPLIT step (finer scale = tex69 atoms) when best cost >> frame floor - did NOT fire on the failure case (see below).
  Grouping: union-find (velocity agreement or bounded relative displacement = deforming part), unknown joins by evidence (law_cost) or
  enclosure. run_chunk(): per-chunk linking (IoU after rotation warp + own shift), confirmation NCF=3 of CFW=8, hold 3 s by regions
  (coverage HC, colour hist HCOL, ends 'slid'). SEED=1 path written, untested.
- draw80.py SET TAG DBGPKL OUTDIR [CHUNKDIR]: stage-1 panels original | regions | laws (grey static / red moving / blue unknown) +
  frame groups with law + v | output (yellow, held cyan) + truth green; legend in each panel.

## Speed
reg75 0.36 s/frame, pairs 0.17 s, matching ~2 s/frame after widening the search (26 frames 70 s) -> far too slow for 37.7k frames
(needs <= ~0.4 s/frame for a ~4 h final run). Ideas: match only lags 2/8 (+-) first and 4/16 only for regions not clearly static;
NP 500 -> 250; grid search on a 2x downsampled image; skip regions whose static cost is at the frame floor at +-2 and +-8 with good sep.

## Stage-1 findings (dev clip vs59rea_boxes_tile_cardboard_s321 f55-80, drawings draw/st1_tst/*.png)
1. Camera turns ~10 deg/s to keep the box centred; after the rotation prewarp the box moves ~3 px/frame. The top face strip and a right
   edge sliver are found MOVING with the right law (t 3.2,0.0 px/f); the front face is judged STATIC.
2. Cause (verified): reg75 merges the moving box's front face with the two static cardboard boxes behind it into ONE region (area 3711,
   bbox x65-144 y93-176; tex69 atoms merge them too: single atom 92). The merged region is mostly static -> static verdict.
   Under-segmentation of same-colour touching objects is inherent to single-frame segmentation; the split must come from motion.
3. Fixed on the way: outside band weight (BWO 0.5 -> 0), search range (was +-6 px at lag 2 = implementation limit), bilinear speed.
4. Open worry: static law = min over several tile homographies lets a mover-contaminated tile explain a mover (chicken-egg at first
   detection). Planned: fit the static law on the region's RING (dilate 8 minus dilate 2, RANSAC on flow of textured ring px), use
   tiles only as fallback, and choose among candidates by ring cost, not by the region's own cost.

## NEXT (planned order)
a. Motion-driven split (rule 6 'split adjacent regions that move differently'): pass 2 per frame - regions ADJACENT to a moving region
   (long shared boundary) and not moving themselves are split into compact-watershed pieces (cv2.watershed on the colour gradient with
   grid markers every ~10 px inside the region; pieces follow colour edges) and the pieces are matched; pieces moving on a law compatible
   with the neighbour form new regions; the rest stays. Cost bounded (only near movers).
b. Ring-fitted static law (item 4 above).
c. Speed work (see Speed).
d. Stage-1 drawings on all 4 dev clip families (simdev ball s310 + boxes s321, tw s280/s281 events, dP s233 2280-2380), check whole
   faces / laws / groups.
e. Stage 2: persistence check (tracks, hold 3 s, slid ends), SEED from ../t76 dev outputs (need dev T76 outputs: ../t78/out/dev has
   f78 / g78 dev outputs of T78 that can serve as seed for dev).
f. Stage 3: dev rules file res/dev_rules.txt BEFORE running (suggest: false <= b76 dev, major spill <= b76 + 2, hits >= 0.9 b76 on
   tw/simdev/dP; dY false <= b76 + 1) using ../t78/res/dev_b76.txt numbers; queue q80.sh (ONE nohup script, DONE/FAIL marker, df check,
   1 heavy run at a time since T79 runs in parallel); if clearly worse on dev -> report back with diagnosis, no finals.
g. Stage 4 finals + drawings + videos (bedroom s310 50-100, twin s283 4780-4900, a flicker clip, s9100 f20-45), res/t80.md, design
   doc §130, cleanup (out/tst*, draw/st1_tst after use).
