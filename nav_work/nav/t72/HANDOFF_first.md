# t72 HANDOFF (T72, design 055 §122), 2026-12-30. First agent, handed back at about 120k context. Nothing is running. No final run yet.

## Task (from the coordinator; see the brief) - one direction: verify detector objects by their own motion
A object-level edge-motion verification (+ s283 4836-4860 diagnosis); B recent-motion guard in oos71 (+ hold trace); C MRG split fix or
disable (+ the user's extra case sim vs59hld_camo_wood_s304 g67: 337 px removed, all on truth = whole central front face of the brown box,
jagged before/after outlines; explain why the pre-split T70 region was already jagged/partial: hold, tex69 or detector mask; put it in the C
drawings and the B lost-hit trace). Cuts and outlines must follow real colour boundaries; if MRG cannot be made boundary-following this
round, DISABLE it (hold70 flag MRG=0; note MRG also does the merge part - check the flag split in t70lib.merge_split / hold70).

## Done
- Identity: t71/oos71.py (P71=WSBD=1) + t70/hold70.py (T70 flags) reproduce t71/out/det71b and final_T71b bit-exactly on sim
  pulsing s303 + boxes s320 (334 frames, 0 diffs, det and final). oos72.py with P72=VE=0,GB=0 = det71b on those 2 clips (334 frames) and
  on twin s283 (7221 frames), 0 diffs. Tool: cmpdir72.py A B TAG...
- s283 diagnosis (diagnew72.py = NEW detector per-frame stages, t58 seg53/con53 with the t59 evalrun59 NEW setup; pictures
  diag/new_t59d_l_s283_<f>.jpg 4834-4856 = original | bodies (red strict+contradicting, orange strict vetoed, yellow ok) | contradicting px;
  log diag/new_s283.log):
  * Cause of the static beige wall patch 4847-4864: the strict seed bodies at 4851-4853 are ONE merged body of 11.5-12.3 k px = cylinder
    (truth 4.2-4.5 k px) + the beige wall patch to its right + a wall strip on its left. It contradicts (fcon 0.17-0.23) only through the
    cylinder's left edge. Object 0 is anchored at 4851; the t57 V1A anchor gate (seg53 track_obj -> con53.add_gate) keeps the LARGEST colour
    zone of the anchor body (the uniform wall patch, ~4.1 k px, larger than any single shading zone of the cylinder) as the trusted core and
    re-adds the other zones only on their OWN contradiction px; the cylinder zones have 0 own textured px (their band is shared with the rest
    of the body), so they are refused ('4851 anchor add_gate zone 1/3/6 ... own px 0 -> not added'). The carried object is the wall patch.
  * Cause of the cylinder miss (already at 4840 while the camera turns): at 4840 the cylinder is merged with the same wall patch into one
    8001 px 'ok' body (not strict); its contradicting px (cylinder left edge only) are 0.08 of the merged body's 1213 textured px < BFRAC 0.15,
    so the body does not contradict; at 4838-4839 the cylinder alone contradicts (fcon 0.19-0.30) but is not strict (ref47 verify fails).
    In short: a static same-brightness neighbour merged into the mover's body dilutes the body-level evidence, and the size-based core choice
    picks the static part. Fix in this direction (NOT done, detector change, needs a NEW re-run): choose the anchor core by own motion
    (zone holding the body's contradicting px / moving outline edges), and split bodies whose zones' outlines move differently. Not fixable in
    oos72 except by dropping the wall patch (A).
- lib72.py (A): stat_maps2 (= lib71.stat_maps + extra returns) and edge_verify(): outline cut into 12-px segments; colour proposes (segment
  median contrast across the outline >= ECK*tau); motion keeps: whole-segment normal profile (t=-4..4) matched to the static-hypothesis
  projection of frame g+-2/4/8/16 (direct sampling, fitted ring inverse depth) for shifts d=-12..12; one inverse-depth offset fitted for the
  whole outline (own static parallax); static = all matched |d| <= 1.5 with lag >= 8; moving = |d(long)| >= 2.5 growing linearly with lag on
  a side (or single lags on both sides), no one-sided static side; contact zone (other objects OUTSIDE the mask, 8 px) and border untested.
  Object: moving if >= 20 px and >= 0.3 of tested; static if moving < 8, static >= 24 px, >= 0.5 of the colour candidates, normals span >= 30 deg.
  probe72.py draws draw/A/<tag>_<f>.jpg (green static, red moving, yellow unknown, grey no colour edge).
- oos72.py: oos71 (WSBD=1) decisions unchanged + own measures (outline verdict, both-sides per-px change bd, CRM, tex69 descriptor) +
  pass 2 per object: MV = outline moving or bd >= 0.2 or CRM moving; GB guard: an oos71 ws/wsb drop is refused if MV within 3 s (time T)
  unless slipped (source lost: the duplicate object o' it covered at the last MV frame has separated; or appearance cc > SLC); VE: drop if
  outline static-verified (or unknown with static and no moving within +-3 frames) and not guarded / slipped. DBG72=1 logs per-region measures.
- Probe p2 (twin s282+s283 and 4 sim clips; logs res/p2_oos_tw_dbg.jsonl, res/p2_oos_sim_dbg.jsonl):
  * s282: VE drops the panel object 0 at 3521-3535 ('source 1 lost' = the ball object 1 separated; 3533-3535 appearance cc 2.7) - the target.
    Also 3508/3511/3512 (panel+ball, appearance cc 1.03-1.14, marginal) and obj 1 at 3496-3499 (no MV yet) -> hit risk: raise SLC (1.5?)
    and check hits.
  * s283: the wall patch outline is static only at 4850/4851/4853 and 'moving' at 4847 and 4856 (the right box-fold edge during the fast
    camera turn; pose error grows with lag), CRM moving at 4859-4860 -> GB keeps 4857/4858 (T71b had dropped them: 2 frames back as spill).
    Next fix: per-neighbour common residual shift from background (ring) colour edges matched the same way (ego-motion residual), subtract
    it from the object's segment displacements before the static/moving verdicts.
  * B: s9007 131 and s9101 149 are now kept by GB (last MV 123 / 146, bd 1.0). s304 pulsing 67 (obj 10009, ~100 px) is never MV by our
    tests (bd 0, outline unknown) -> still dropped. s282 3608 not checked yet.
- B hold trace (s304 67): hold70 does try to fill the gap: forward hold from 66 is refused at once 'static anchor bg 103/112' (and the
  backward one from 68 'static anchor bg 127/127'); other gaps 'anchor mostly static both sides'. That is the T65/T66 anchor gate at hold
  START, which runs before the STP 3 s counter, so the user's stop rule (static evidence must not end a hold before 3 s, only a slip) is
  bypassed for single-frame gaps: a hold bug w.r.t. the rule. Not changed yet (option: under STP, skip the start-anchor static refusal when
  the object had measured motion within 3 s and no slip).
- C: NOT started. Cases: t71/draw/mrg/sim/vs59seq_walker_on_wood_s300_144.jpg (19 px at the blue box's dark face edge) and
  t71/draw/mrg/sim/vs59hld_camo_wood_s304_67.jpg (user). MRG code: t70/t70lib.py merge_split (MP params, LAG=4); the recorder
  t71/mrglog71.py + t71/mrgdraw71.py; T70 pickles were deleted (re-run t71/q71m.sh-style recorder into t72/out if needed, ~12 min).

## Next steps
1. A: add the background-edge residual-shift compensation; SLC 1.5; re-probe s282 3490-3540, s283 4840-4870 (draw/A), then DEV only.
2. C: diagnose s300 g144 + camo_wood s304 g67 (colour boundary? why cut; why the T70 region was jagged), then fix (split only along tex69/
   colour boundaries with testable edges moving differently on both sides) or set MRG split off; recheck >= 40 splits or report disabled.
3. Dev r1 (<= 2): out/dev/det_r1 via oos72 on t62 dev base (tw s280+s281, dP s217+s233, dY, simdev s310+s321) like t71/q71r3.sh step (2),
   then a copy of t71/q71d.sh with D=t72 (it writes score70 output into t70: redirect / move, never write into t70/t71).
4. One untuned final (copy t71/q71fb.sh with D=t72, DETD) vs T71b; false_all with dsc70b/score70b (move outputs out of t70);
   table via a copy of t71/mktab71.py; target clips s282 3520-3536, s283 4849-4856, s320 5-9, s303 162-163; bird must stay 22/22.
5. Drawings (original | T71b | T72) of every changed error frame (t71/draw71.py COLS=...), A/B/C drawings; videos s282 3490-3540 and
   s283 4830-4870 (t66/video61e.py, libx264 yuv420p, decode check, never overwrite).
6. res/t72.md, update this file, design doc backup .bak_t72_2026-12-30 + §122. Delete intermediates. No git commit.

## Extra C cases from the user (coordinator, received at handoff; NOT yet diagnosed). Drawings in t71/draw/mrg/sim/
- vs59hld_camo_wood_s304 g67 (above): also one of the T71b lost-hit frames -> include in the B trace (oos71 dropped obj 10009 at 67 'ws';
  the hold start-anchor gate refused the gap; check how MRG and oos71 interact there).
- vs59rea_boxes_tile_cardboard_s310 g163: T70 region inside the moving front box broken into jagged vertical strips along the cardboard
  grain and spilling onto the box behind; MRG cut 325 px (62 on truth); the real boundary between the boxes is a straight edge.
- vs59phg_s9106 g115: small smooth ball joined to a marble floor patch below-left. Say why it joins at all (colour distribution and
  smoothness differ completely); cover/reveal or floor shadow motion?
- vs59phg_s9100 g40: big textured stone ball rolls; MRG removed 4816 px, 4506 on the ball (upper-right half), kept the floor-shadow spill.
  Check rolling (surface texture moves differently from the outline) and the dark lower side merging with the dark shadow.
  Raw x2 frame t72/user/s9100_f40_raw_x2.png - DO NOT DELETE t72/user.
- User expectations: outlines = long smooth arcs / straight lines on colour or texture boundaries; ball vs shadow separated by the
  see-through test (wood grain continues through the shadow); region interiors = tex69 texture-statistics regions, not pixel fragments;
  jagged cuts along texture grain never accepted as object boundaries. If MRG cannot satisfy this: disable it (MRG split off) and write in
  res/t72.md what a boundary-following region-outline step would need (candidate next round).
