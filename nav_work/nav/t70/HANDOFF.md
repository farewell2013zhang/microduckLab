# t70 HANDOFF (T70, design 055 §120), 2026-12-29. First agent, handed back at about 120k context. Queue 1 was running at handoff.

## User corrections during the round (from the coordinator)
- STEP 0 (bird zoom sheet and video, bird_stop.md) was CANCELLED: none were made.
- Item 4 (false_all) was done FIRST: res/false_all.md, logs/FALSEALL.DONE. It covers T61e, T62, T63, T65, T66c and T69.
- Item 3 is a defined fix (flag STP): with unknown motion, the 3 s still counter runs from the last positive motion (that was already the
  'still' rule). Positive static evidence starts or continues the counter but does not end the hold at once. The hold ends at once only if it
  has positively slipped off the object. There is no 6 s bound.

## Findings
- BUG IN T69 CODE: t69/hold69.py (r2) is NOT the code that made final_T69. Its T69 block `HP.update(..., RQV=0, ...)` overwrote the T68
  parameter RQV=0.5, which is the velocity term of the RQ search radius in reacquire. So with T69 flags, r2 differs from r1 (y61c: ncand 14 vs
  17, and the bird chain from 167 is lost). The T69v / dev r2 results were run with the T68 RQV changed as well (RQV=1).
  * hold70 is built from t69/hold69_r1.py (= final_T69 code). y61c output is bit-identical to final_T69.
  * mk_hold70 asserts that the new flag names do not collide.
- Bird 'static after stop bg 39/53' at 201 (trace, T69 flags):
  * Last positive motion measurement: CRV (cover/reveal, lag 3) at 200 (switch 0.20 vs far 0.01). CRV fired every 2nd frame from 180 to 200;
    moving() was last positive at 183.
  * At 201, STOPCK used vlast = 1.27 px/frame, a ONE-step template jitter (the real track speed is about 0.1 px/frame). That gave
    L_ = 10 -> evidence frames 190 and 185.
  * The bird stood exactly there at 178-190 and has walked away radially by only 1-2 px since. So the 'background before arrival' frames show
    the bird itself: the far-lag prediction landed on the bird. Not the border, and not a light effect.
  * Truth: the bird moves at 199-205 (0.8-1.45 m/s, gait pauses at 194/198/202), stops at 206, distance 3.92 -> 4.05 m.
- STP fix on y61c alone: the 167 chain is held 39 frames (to the 'border' end, about 206) instead of 33. Two evidence frames were refused.
- CRM on camo_wood s304 alone: the backward hold from 23 drops from 17 to 3 frames ('no own motion'). CRM said 'static' or 'unknown' at
  16-20, where CRV had said 'moving' at 6-12. The real mover chain (98 backward) stays held.
  * Saturated fast movers (u4 > u8) were 'unknown' at first. The rule was then relaxed: moving if the strip grows with lag OR is unexplained
    at every lag.

## Built
- t70lib.py:
  * crm(): many-lag cover/reveal against the boundary's own static parallax. One inverse depth is fitted for the object zone and one for the
    ring, jointly over lags 2/4/8. Band px that no static depth explains count as own motion.
  * merge_split(): MRG. Moving touching tex69 regions are merged after 3 consecutive frames. Static regions inside the mask are split off
    when another region of the mask moves.
  * ST counters, and TRC (trace).
- stp70_block.py:
  * stp_frames(): evidence frames must be shown free of the object; its own known mask, warped to g, must overlap < SOV = 0.2.
  * slip_cc(): region statistics vs the stored tex model; slip if cc > SLC = 1.
  * STP also uses the 8-frame track speed instead of the one-step vlast.
- mk_hold70.py -> hold70.py. Flags: CRM, MRG, STP (+SLC, SOV), all default off (= hold69_r1). TR70=file is a per-frame trace (debug).
- dsc70.py / score70.py (mk_score70.py): ALLF=1 scores all chunk frames. DRAWX draws the false frames outside the windows.
- falseall70.py -> res/false_all.md.
- q70a.sh / q70b.sh: false_all queues.
- q70d.sh / q70f.sh: dev / final, copies of the q69 scripts. The q70f runtime line was fixed and now has CRM / MRG ms and the T70 counters.
- mktab70.py: reference T69, plus a false_all section. Output res/t70_main_table.md.
- q70q1.sh = queue 1.

## Queue 1 (q70q1.sh; logs/q1.log; markers logs/Q1.DONE | logs/Q1.FAIL)
1. dev r0 = T69 flags (diff vs t69 res/dev_r1.txt -> logs/r0_diff.txt), then dev r1 = T70.
2. Finals: T70 (CRM+MRG+STP, CRV off), T70c (CRM+STP), T70s (T69+STP).
3. false_all of the finals -> res/false_all_with_T70.md; extra T70 frames drawn into draw/false_all_T70.
4. mktab70 -> res/t70_main_table.md; res/bird_final.txt.
5. Pictures draw/final_probe/*_T69_vs_T70.jpg (camo_wood 0-30, bird 140-212, s321 boxes, y61h 745).
6. Videos draw/videos/{yard_y61c_s603_bird_140_212,sim_camo_wood_s304_0_60}_T69_vs_T70.mp4.

## Next steps (for whoever resumes)
- Read logs/q1.log, res/dev_r0.txt, res/dev_r1.txt, res/t70_main_table.md, res/false_all_with_T70.md and res/runtime_T70*.txt.
- Check the acceptance list vs T69:
  * wrong held regions down (camo_wood gone);
  * false and false_all not worse;
  * major rate not worse;
  * hits within -0.5 %;
  * bird not worse;
  * s233 passes.
  Use T70c / T70s for attribution: MRG alone = T70 vs T70c.
- One more dev iteration is allowed (max 2).
- Draw wrong held regions: res/hc_wrong_T70_*.json; the t69 drawing tool was draw/wrongheld via cmp65.
- Write res/t70.md, back up the design doc (.bak_t70_2026-12-29), append §120.
- Cleanup: delete out/dev and the non-chosen out/final_*; keep the summary logs.

## FINISHED 2026-12-29 (same agent)
- Queue 1 DONE.
  * dev r0 = t69 r1 (only the run names differ).
  * dev r1 T70: simdev major 41 -> 36, all else equal; s233 passes.
  * Finals T70 / T70c / T70s done.
- QC (false2 / spill2, all variants) DONE: res/false_all.md, plus the pooled section in res/t70_main_table.md.
- T70 meets every acceptance item vs T69:
  * wrong held 53 -> 39;
  * false 5 = 5, false_all 52 -> 38;
  * major rate 6.4 %;
  * hits +3;
  * bird 22 of 22;
  * s233 passes.
- res/t70.md written; design §120 appended (backup .bak_t70_2026-12-29).
- Cleanup: out/dev, out/final_T70c and out/final_T70s were deleted; out/final_T70 is kept. No waiter shells are left.
