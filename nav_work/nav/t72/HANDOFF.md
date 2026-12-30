# t72 HANDOFF (T72, design 055 §122), 2026-12-30, second agent. ROUND DONE: final + ablations finished, res/t72.md written (recommend adopt T72),
# design doc §122 appended (backup track_nav_design.md.bak_t72_2026-12-30). Nothing running. Read res/t72.md first.

## Code state (all in t72; t70/t71 untouched)
- lib72.py: A2 = ego residual shift: resid_shift() 2-D common shift of textured ring px (outside all objects) per neighbour frame (grid +-12 step 2,
  refine 1/0.5/0.25, kept if it improves the zero-shift cost by >= 10 %); segment verdict computed raw AND residual-corrected (d - rs.n): static if
  either is static, moving only if both move (EP RS=1 default). EP SMIN 24 -> 36 (dev r2: obj 2 s233 9725-9730 true mover dropped on 24 static px).
- oos72.py: SLC 1.0 -> 1.5; MVS=1 (a static-verified outline overrides bd / CRM as own-motion evidence; s283 4847 CRM 'moving' came from the
  cylinder passing the wall patch); VE window rule for 'unknown' only if the outline has no moving segment; pickles carry drop72 {f: [oi]} =
  VE drops + slipped guard drops. GB (recent-motion guard) flag GB=1 (P72="GB=0" = guard off).
- hold72.py = hold70 + STA (user stop rule at hold START: static-anchor refusals skipped when the object moved (hold motion test) within 3 s on the
  side the hold comes from and the anchor colour matches (<= LABD); last_mov = that frame -> STP 3 s counter + slip test decide) + VEB (a hold
  stops at a frame oos72 dropped the same object; 'oos72 drop' is counter-evidence for RQ) + MSPL (0 = MRG split off via MP MSMIN huge, merge kept).
  Final flags: V70 + STA=1,VEB=1 (MSPL=1, split kept: dev r1b split-off was +5 major spill on simdev, all else equal).
- mrglog72.py (recorder incl. zone evidence), mrgcase72.py (draw/C user cases), mrgchk72.py (>= 40 split recheck from final recorder pkls),
  gbclass72.py (guard-keep classes truth / touch / away + drawings draw/gb_keep), cases72.py (per-frame objects vs truth), mktab72.py,
  falseall72.py, score72(b).py (= t70 scorers writing into t72), q72d.sh, q72fb.sh (T72 uses mrglog72), q72f.sh (final + GB-off ablation T72nb).

## Probes / dev (results)
- p4 (twin s282/s283 + 4 sim + dP s233, final flags): s282 panel 3519-3532 dropped (T71b 0:6340/0 px on truth), not re-held (VEB); ball held 3533-3537
  on truth; s282 3605-3609 held ball on truth (3608 case fixed; without VEB an STA backward hold filled 3606-3609 with a 3.9 k px panel region);
  s283 wall 4847-4850 dropped (4859-4860 remain: CRM moving + outline unknown); s304 pulsing 67 now a hit (re-acquired 300000 225/224 px);
  s9007 131, s9101 149 kept by GB (on truth). camo_wood s304 67 unchanged (detector miss + MRG split of the front face).
- dev (T71b dev r2 in t71/res/dev_r2.txt): r2 = final flags: tw 3/7/0/315 (T71b 314), simdev 0/36/0/213 (=), dP 4/18/0/333/22 (327/22), dY =,
  s233 2280-2380 0 false/spill; s233 7649-7653 and 2354 now hits (T71b miss). r1 (SMIN 24) lost 22 dP hits (VEB stop at a wrong VE drop).
- C cause per user case (draw/C/<tag>_<g>.jpg, mrgcase72 log): MRG split = per tex69 palette zone, static if nbg >= 0.6 at lag 4 while another
  zone moves. Uniform or self-similar zones of a moving object (box face, cardboard, stone ball) match the static hypothesis (aperture: untestable
  counted as static) -> cuts follow palette zones / grain, not object boundaries. s300 144: 19 px dark edge zone of the blue box (8 on truth),
  no object boundary; camo s304 67: whole uniform front face zone (337 px, all truth, nbg 0.94), cut along the face fold (real colour edge, not an
  object edge), detector missed 67, pre-split held region was fine; s310 163: cardboard grain strips (zones 10/11/50 on the front box nbg 0.74-1.0)
  + the held region had spilled onto the box behind (zones 5-8, 0 truth, correct removal); s9106 115: detector miss, the HOLD's tex snap grew the
  held ball into a dark marble zone of the same palette colour touching the ball's shaded bottom (palette colour, not texture statistics);
  MRG removed it correctly (291 px, 21 truth); s9100 40: detector miss, held region = ball's dark lower half + floor shadow in ONE palette zone
  (zone 10, 3551 px, no colour boundary ball/shadow); the rolling ball's upper zones nbg 0.92-1.0 at lag 4 -> 4506 truth px removed, shadow kept
  (order: the shadow zone was last and the 'keep >= 0.3' guard stopped it).

## Final outputs kept
out/det72 (oos72 output), out/final_T72 (T72 final incl. MRG recorder pkls mrg_*.pkl), res/ (tables, false_all, gb_keep_final, mrg_check72,
dev_r1/r1b/r2, T71b copies), draw/ (C, mrg, gb_keep, fresh59, sim changed frames, videos), user/ (keep). Ablation outputs T72g / T72ns and dev /
probe pickles deleted (their scores stay in res/). HANDOFF_first.md = the first agent's handoff.
