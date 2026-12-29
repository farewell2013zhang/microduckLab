# diag59: why NEW (V1w+W1+W2b) misses the ball (A) and spills onto the static box (B). 2026-12-25
This was diagnosis only. No detector code or parameter was changed, nothing was tuned, and nothing was committed. Only one nice-10 CPU process ran at a time.

## Method
- `run59d.py TAG A B W0 W1` re-runs NEW in-process on the stored chunk 0-166. The setup is copied from evalrun59.py: CEXT=0, V1=1 V1U=0 V1A=1, W1=1, CP W2=2, and per-sequence K.
  Read-only wrappers record every stage: build_F, fill_body50, verify, frame_bodies, con53.maps (both W2 variants), seed_excl, body_test, add_gate,
  carried_static, carry50, and the final tracks.
- **ID check: both re-runs reproduce t59/out/sets/sim/NEW/*.pkl bit-exactly.** 0 of 167 frames differ, and the logs are identical. This holds for both tags.
- Analysis scripts:
  - `ana59.py` (case A frame table, out/…_table.txt)
  - `fitA.py` (re-fits the per-pixel seed test in variants)
  - `flowA.py` (does the flow follow the ball?)
  - `occA.py` (zones and invalid matches)
  - `anaB.py` / `fillB.py` / `tempB.py` (case B)
  - `riskA.py` (con-cluster risk)
  - `draw59d.py` (panels and videos)
- Data: out/*.diag.pkl (1.5 GB, can be deleted; a re-run takes 3 min for A and 6 min for B).

## Case A: miss, vs59rea_room_wood_ball_s310, f55-105 (ball 0.23 m/s, ~265 truth px)
Scene: the robot turns about 10 deg/s and keeps the ball near the image centre (truth centroid (90,160) throughout). The camera translation is tiny: 2 cm per 2 s.
After rotation compensation, the ball slides about 100 half-px over 30 frames (3.3 px/frame) across a floor that is static.
The flow follows the ball correctly: the median D/(n.u_true) is 0.95-1.1 at all lags (flowA). So the flow is not the problem.

Causal chain, frame by frame (full table in out/vs59rea_room_wood_ball_s310_table.txt):
1. **Stage 1 seed pixels (ref46.fit_pixels, t53/e51/ref46.py:255-294) lose the ball.** Every pixel is fitted as dn_k = a·S_k + b·tau_k, where the rhythm gain a is free (any sign, any size; ref46.py:276-278).
   The camera translation is steady, so on the ball's pixels S_k is collinear with tau_k: the median |corr(S,tau)| is 0.96-1.00 in every window.
   The ball's own motion b·tau is therefore absorbed into a·S. Doing that needs a ≈ 150 1/m (a point 7 mm from the camera), and a < 0 (behind the camera) on 30-70 % of the ball's pixels.
   - z ≥ Z0=5 holds on only 0-14 ball pixels in most frames (f55-65, f73-98). Regions need ≥ RMIN=10 mover pixels (ref46.py:339), so no seed region forms.
   - Same data with a = 0: 82-215 ball pixels reach z ≥ 5, against 3-37 elsewhere in the frame. With a ≥ 0: 33-166 ball pixels.
2. **Frames where seeds do form (f66-72, 76-81, 92-95, 99-105) die in fill_body50 (t53/e51/ref51.py:379-438).** The shaded sphere is not a colour zone: 255-268 of its 263-270 pixels are colour-edge pixels (l1 ≥ ZE=6, ref47.py:47).
   A body is built only from zones that pass, and the result is discarded at ref51.py:429 when no zone passes.
   - f99-105: the seed regions are good (regs ok, z 8.7-13.8, grel 3-22 px), but fill returns no body, and frame_bodies drops them (ref51.py:341).
   - f66-69: fill joins a neighbouring floor/table-shadow zone instead. The bodies are 50-292 px with only 24-44 px on the ball.
     At f66 that body is strict, and the contradiction veto (seg53.py:89/107, con53.body_test) correctly rejects it: "contradicting px 0.00 (0) < 0.15", i.e. it is floor.
     f67-72 fail traj / win.
3. Only one strict body exists in the chunk (f66, and that one is floor). An object needs strict bodies on ≥ NSEED=3 linked frames (seg53.py:136), so no object forms and NEW outputs nothing.
4. Rules that are **not** the cause:
   - W2b: con under both rotation models covers 213/380 ball pixels at f66 and 175/366 at f83, about the same as the free-rotation map.
   - V1w ownership: seed_excl excluded 0 pixels at f66.
   - W1: never reached.
   - min size: the body was there; it was the wrong zone.
5. **The contradiction evidence exists but is never used to seed.** con53.maps bounds the gain (0 ≤ rho ≤ RHOMAX=12.5) and requires agreement with the neighbours. With those bounds it flags 46-57 % of the ball's tested pixels as contradicting:
   - floor side (lower half) 75-101/165-179, backdrop side 97-115/191-201, i.e. both sides;
   - only 4-54 contradicting pixels elsewhere in the frame;
   - the largest W2b con cluster on the ball has median 204 px; elsewhere the median is 3 px (max 84; ≥ 12 px in 38/167 frames).
   - On the ball's pixels the tolerance tau is 0.8-7 px against a frame median of 0.5-5. It is inflated by REL·|flow| because the ball's own flow is large, and it still does not hide the motion.
   In NEW, con53 can only veto seeds (seg53.py:86-109), trim, or decide stops. It never proposes a region.
6. T47 (t59/out/sets/sim/T47) also outputs nothing in the whole chunk. It has the same seed stage.

**The user's evidence (the covered floor shifts beyond parallax).** The ball moves about 100 px against the floor in 2 s, while the parallax bound for 2 cm of translation is below 1 px. The evidence is overwhelming here, and con53 already sees it, but only as residual normal flow on the ball's own edges.
**Explicit occlusion / disocclusion is not used anywhere.** Floor pixels that the ball covers fail the photometric check (ph ≥ PHOTO=28) or fall out of bounds, and they are simply dropped (V=False, core51._valid). No module turns a pattern of invalid matches into evidence.
occA shows this pattern exists: in the 2-8 px band in front of the ball, 11-54 pixels are invalid at lags 3-6 on the leading side and about 0 on the trailing side. It is mixed in with the frame's out-of-view losses at long lags, which reach 30-70 % because of the 10 deg/s turn.
The closest existing signals:
- con53 `con` on the outline (the ball's edges move beyond any bounded static gain);
- ref51.side_test (SIDE=0, off: the leading and trailing outline both move);
- ref51.owned_across (OWN=3, off: the outside texture across an edge);
- core51 CHAIN=3 direct-vs-chained disagreement (disf, read only by RELMAX, which is off).

**Proposed general fix A (not built).**
- (a) Add a second seed source: connected clusters of W2b contradiction pixels (con53 with bounded gain and neighbour agreement), with coherent residual motion across lags (body_test with BVEL). They then go through the same verify / contra / NSEED linking as ref46 seeds.
  Equivalently, constrain the gain in fit_pixels to physical depths, 0 ≤ a ≤ RHOMAX plus the neighbour range, instead of leaving it free.
- (b) In fill_body50, when no colour zone passes, build the body from the seed cluster itself: closed fill of the contradiction cluster plus the edge pixels that move with it, instead of returning None. Objects that are all edge (small, shaded or textured) then still get a body.
- Risk:
  - more false seeds wherever con53 contradicts by itself: floor reflections (already the sim seq/held failure), shadows next to movers, pose glitches, and the inflated noise unit during fast turns;
  - in case B the largest con cluster away from the mover has median 46 px (max 417), mostly floor streaks beside the box.
  - (b) can grow bodies into textured backgrounds next to the mover.
  - Must be checked on twin + sim held-out, together with the false / major-spill counts.

## Case B: spill then miss, vs59rea_boxes_tile_cardboard_s321, f44-82 (box 0.17 m/s, ~1700 truth px)
NEW has objects 0 (seeds 4-15) and 1 (seeds 33-71). From f44 on both carry the same mask, so the output is the same region twice.

Causal chain (out/vs59rea_boxes_tile_cardboard_s321_tableB.txt, fillB / tempB output):
1. **Where the spill comes from: the mover's own colour zone leaks.** The moving box and the static box behind and to its left are both brown cardboard, and the edge between them falls below ZE=6 in places (ref47.zones, 4-connected).
   - f54: one strict seed body already includes a small separate zone (zone 8, 87 px, 81 off truth; with 8 / against 5 ≥ ZWITH 0.6, ref51.py:410-415).
   - From f55 the leak is inside the mover's main face zone (zone 9 at f55: 1230 px, 112 off truth; f60: 1410 px, 307 off; f62: 1489 px, 379 off).
   - fill_body50 joins that zone because its boundary votes with the mover (with 31-89, against 1-34). verify is strict and the contradiction veto passes, both carried by the mover's own edges. So the seed bodies themselves contain the spill (f55 207/223 px, f57 347, f61 466, f62 544).
2. **Admission into the track, seg53 forward carry from anchor 34:**
   - carry50 snaps every zone that is ≥ 50 % inside the warped mask (ref47.py:304): zone 9 is 1106/1230 inside at f55.
   - The strict seed then refines the outline by union (seg53.py:165: IoU ≥ 0.5 and union ≤ 1.25 × area).
   - The continuity checks pass: f55 ar 1.30 (AR 0.6-1.6), cd 4.8 (LABD 18), ci 0.75 (CIOU 0.4) (seg53.py:172).
   - The robust similarity fit inside the mixed mask reports a scale of 1.02-1.04 at f60-63, so the warped mask itself grows.
   - Result: the spill grows 10 → 224 (f55) → 286 → 352 → 372 → 405 → 452 → 498 → 544 → 619 px (f63).
   - It looks sudden at f55 only because the scorer counts blobs of ≥ 30 px. In the output it grows steadily.
3. **Why no gate removes it:**
   - All zone gates work on whole colour zones, and the leak is inside the mover's largest zone.
   - W1 carried_static skips the largest zone (con53.py:378, `if z == zmax`); its W1 candidates appeared only at f46, 54 and 6, 18, 19.
   - add_gate skips zones already ≥ 50 % covered by the warped mask (con53.py:336).
   - trim skips zones > 0.5 × area (con53.py:258).
   - Judged as its own region with the same con53.classify() that W1 uses, the spill sub-region is **STATIC on every frame f55-63**: informative entries 1235-2776, far above TINF=20.
   - At pixel level the spill's tested pixels are 78-94 % `cons` and 5-20 % `con`. The true mover part classifies as unknown, not static (e.g. f60 inf 950). The evidence is there; the granularity hides it.
4. **The temporal contradiction, which is what the user is pointing at:**
   - At the onset, 206 of the 224 spill pixels, mapped into f54 as static background (rotation warp), fall outside f54's output. They did not move, yet they are new. That is exactly the user's contradiction.
   - After f55 the carried spill confirms itself: only 1-41 of ~300-600 spill pixels fall outside the previous output.
   - No existing logic compares new pixels with the previous or next frame's region pixel by pixel. carry checks only whole-region continuity: area ratio, mean Lab colour, and IoU with its own warped mask (seg53.py:166-172; ref47.carry is a similarity warp plus zone snapping).
   - A one-time admission check at f55 would have stopped it. Checking neighbour frames later is useless, because the neighbours are already contaminated.
5. **Why everything is lost from f64:**
   - At f63-65 the mover's face zone merges with the large static box behind it (zone 5: 2893-3385 px, 1715-2292 off truth). Only 38-45 % of that zone lies inside the warped mask, so it is not snapped.
   - The only zone that is snapped is the static-box zone that the spill had carried along (zone 8, 450 px, fully inside). The snap at f64 is 640 px, of which 11 are on truth and 629 off.
   - ar = 0.30 is below AR 0.6 and below CEAR 0.4 (the CEN unknown tail), and CEXT is 0 in NEW. The result is "track lost at 64" (seg53.py:172-185), and the forward loop breaks.
   - Clean strict seeds return at f67-71 (1422-1505 px, 0-25 px spill). LINKGAP2=8 links them into object 1 (seg53.py:126-133), but an object's output is only its single carry chain from one anchor (seg53.py:146-189). Nothing re-anchors after a loss, so f64-79 output nothing.
   - The spill likely caused this (not re-run): without the carried static zone, the f64 snap would probably have been empty, which falls back to the warped mask (ref47 carry `if snap.sum() == 0: snap = wm`) instead of a 30 % static box.
6. T47 outputs nothing in f0-96 of this tag: no spill, but a miss over the whole range. Its only object is f97-166.

**Proposed general fix B (not built).**
- (1) **Sub-zone static removal (W1 at pixel or sub-zone level).** Split every output zone, including the largest, by the residual verdict of its pixels: connected parts whose own edges classify() as static under the object's motion U are removed, with W1's adjacent-frame confirmation kept. In this case the evidence is positive and huge on every frame.
- (2) **Temporal admission check in carry.** Pixels of the new outline at g that were outside the output at f−1 are admitted only if their back-projection under the static hypothesis (rotation warp + bounded parallax) is not consistent. In other words, the new pixels must have moved there with the object, or be newly uncovered object pixels. Static-consistent new pixels are background.
  - It must run at admission, not as a later neighbour comparison.
- (3) **Re-anchor after a loss.** When a track is lost and the same object has ≥ NSEED later strict seeds, start a new carry from them. This recovers f67-79 here even without (1) and (2).
- Risks:
  - (1)/(2) can under-segment a mover whose own sub-parts look static: edges parallel to the motion, faces during pure approach, or slow movers near the parallax tolerance. They must remove only on positive static evidence (unknown stays), and rotation or zoom of the mover can make true parts look non-rigid.
  - (2) can delay growth when an occluded part of the mover is uncovered. Uncovered texture has no history; that must count as unknown, not static.
  - (3) can extend false tracks by re-seeding them. It needs the same NSEED / contra gates and the ban rules.

## Drawings and videos (t59/diag59/draw/)
Panels: green = truth, magenta outline + hatch = NEW output.
- A: original | seed pixels as coded (yellow) + seed regions + bodies, with the reject rule | same test with gain a = 0 | con53 W2b con (orange) / cons (blue).
  diag59_A_vs59rea_room_wood_ball_s310_f60.png, _f66.png, _f69.png, _f83.png, _f100.png; video diag59_A_vs59rea_room_wood_ball_s310_f55-105.mp4 (4 fps, 0 decode errors).
- B: original | output + spill (cyan) + strict seeds | mover's colour zone (blue fill) + carried warped mask (white) | con53 px + classify of spill / mover + temporal check.
  diag59_B_vs59rea_boxes_tile_cardboard_s321_f52.png, _f54.png, _f55.png, _f60.png, _f63.png, _f64.png, _f67.png; video diag59_B_vs59rea_boxes_tile_cardboard_s321_f44-82.mp4 (4 fps, 0 decode errors).
