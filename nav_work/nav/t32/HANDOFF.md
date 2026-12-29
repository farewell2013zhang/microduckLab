# T32 HANDOFF — 039 (vision-sim baseline tracker) as a slow background check for h2 (c3m3)
Started 2026-12-15. Offline only: no GPU, no robot, no training, no sub-agents, no online twin runs.
Work dir nav_work/nav/t32. PY=~/MicroduckLab/.venvs/vision-sim/bin/python.

## Plan
Step 1: run 039 (vision-sim tracker.py MotionTracker + FlowParsing + BackgroundLayer + SurfaceNet single_w32, flags of baseline 039)
on twin tuning recordings as a "check" = k consecutive frames started at check time from a seed (h2 lock / truth first box / previous check).
Note: 039's net is SurfaceNet (models/single_w32: object/floor/light, single frame), not netBb18. Arms: net=SurfaceNet | Be7f (moving prob) | none.
Step 2 (only if step 1 is not a fundamental failure): delayed use inside h2 replay (t29/trk_r29 lineage), N x L sweep.

## Rule (user-approved evaluation split; written before any result)
Useful if, for some (N, L) feasible on the robot: twin 12 recs kept3 diff CI lower > 0 AND twin AW/trk diff CI upper < +2;
and no sim domain clearly worse (per domain kept3 CI lower > -2, AW CI upper < +2). Large changes of behaviour proxies
(tracking %, time to first lock, relock time) = closed-loop risk, flagged.

## Phase log
- coordinator addition: three nets for the check: surface (039 orig), be7f (motion prob as object map + light head), none (object_map=None, light off); report which part carries stopped holding
- 10:37 q32a launched (step-1 checks, 12 recs x 3 nets, NS=6, K=16, WARM=4, seed cut with motion_marks off); s37 f2866: close huge target (130k px) cannot be cut by 039 at all
- interim (s39 surface): stopped visible targets on twin are mostly close & big (35k-108k px of 230k); 039's cut (crop_radius 70, max_half 80) cannot
  take them -> seg_fail. Prepared chk32x.py / chk32sx.py with SCALE env (frames + K scaled, VS_SCALE set; outputs suffix _h50/_h25) for a second queue.
- 039 cost P-core 1 thread (surface): ~0.42 s/frame med, 0.77 p90 (sim median was 0.26 s); check of 20 frames ~9 s.
- 11:50 q32b launched (waits q32a; half-res twin checks; sim sanity simrec+20 t13c)
- 11:52 new agent took over. Found q32b.sh (launched 11:50, waits for Q32A; half-res SCALE=0.5 all 3 nets on 12 recs, then sim sanity full-res simrec 22 + t13c 20, NS=2). Adopted as step-1b queue, not restarted.
  interim ana32 (9 recs): S1/truth held on truth 24% (surface) / 24% (be7f) / 21% (none); ~half seg_fail. Nets make almost no difference.
- 13:04 Q32A DONE (12/12). res/ana32_full.txt, res/ana32b_full.txt. S1/truth (72 stopped-visible checks): held on truth surface 21 (29%) / be7f 19 / none 19;
  wrong 9/10/13; lost 10/11/9 (drops mostly 'shadow'); seg_fail 32/32/31. By truth size: 0-10k held 10/7/7 of 23 (wrong 5/7/7); 10-40k 9/10/10 of 23; >40k 2/2/2 of 26 (seg_fail 23-24).
  Where h2 c3m3 is NOT on at window end (n=56): 039 holds 18 (surface) / 15 / 14, wrong 7/7/10. Net arms ~equal -> net does not carry holding; colour model + edges do.
  S1/h2 seed: 039 held 5-7/23 where h2 itself on at end 15/23. S2 (h2 wrong locks): 039 'no mover' (still/seg_fail) 61-64%. S3 (h2 on mover): false alarm 21%.
  cost full res P-core 1T: 348-382 ms/frame med, check 20 frames 7.5-8.3 s med.
- 12:30 added E39_EDGE env (use_edge_regions, default 1) to e39.py and E39_SFX suffix to chk32x/chk32sx (defaults unchanged) for an edge-regions ablation.
- q32a DONE: res/ana32_full.txt. Full res, 12 recs: stopped target truth-seeded held 24/24/30 % (be7f/none/surface), >40k px 2-3/29 (cut fails),
  0-10k: held 7-11/25, wrong 6-7, lost 6-9 (belief 'shadow'); 039 calls 10-20 of 78-84 stopped targets 'mov'. S2 (c3m3 wrong locks) still/seg_fail 60-63 %,
  but S1 stopped targets give the same answer ~55-65 % and true movers (S3) 22-24 % -> not discriminative. Nets ~identical -> cut/hold = colour GrabCut + edges.
  Drawings draw/chk_*_surface.jpg (e.g. chk_S2_mov_t9b_l_s37_f10122: 039 cuts a blob of plain floor and calls it moving; chk_S1_lost_t9f1_l_s37_f7183: cuts one face of a near box, drops it as shadow).
  Cost P-core 1T med 0.34 s/frame, check 20 frames med 7.4 s / p90 15.4 s.
- 13:15 proceed-to-step-2 criterion (fixed before half-res results): in some setting (net x scale), on S1/truth checks where h2 is NOT on at window end,
  039 held >= 30% of n AND held/(held+wrong) >= 75%, AND on S1/h2 seeds held/(held+wrong) >= 75% (a real seed comes from h2, not truth).
  Full res best (surface): h2-off held 18/56 = 32%, 18/(18+7) = 72%; S1/h2 7/(7+?) -> fails narrowly.
- 13:20 q32c.sh launched (waits for Q32B): SCALE=0.25 surface (_h25) + SCALE=0.5 surface E39_EDGE=0 (_h50_noedge) on 12 recs; log logs/q32c.log
- 13:36 Q32B: half-res part done 12/12; sim part FAILED (xargs -I line too long) -> q32d.sh (waits Q32C; runs32.sh per seq, simrec 22 + t13c 20, full res 3 nets). q32c started 13:37.
- 13:40 CONFLICT: another agent is still active in t32: at 13:39:40 it overwrote q32c.sh / logs/q32c.log and launched its own q32c (pid 19832: sim sanity
  (xargs -I failed again: "command line cannot be assembled") then E-core timing chk32x t9b_l_s39 NS=2 -> this OVERWRITES chk/t9b_l_s39_surface.jsonl and _h50).
  I killed MY q32c (quarter + noedge, 3/12 recs done: chk/t9b_*_surface_h25, _h50_noedge) and MY q32d (sim) to keep <= 2 runs. Backup of all step-1
  outputs before the overwrite: chk_bak/ (full + _h50 for 12 recs, 3 nets). Use chk_bak for analysis.
  Half-res result (res/ana32_h50.txt, res/ana32b_h50.txt): S1/truth surface held 24/72 (33%), wrong 15, lost 12, seg_fail 21; h2-off n=56: held 15
  (tracking at end 8), wrong 12 -> criterion not met (needs held>=30% and held/(held+wrong)>=75%). Cost h50 P-core 82-103 ms/frame, check 1.7-2.2 s.
  Partial (t9b, 3 recs, n=18): quarter held 6 wrong 4; noedge held 4 wrong 2 lost 6 (full 4/3, h50 4/3) -> too few to conclude.
  Draw (original | h2 c3m3 | 039; green truth, red h2 lock, blue 039 end mask): draw/chk_*_surface.jpg, draw/chk_*_surface_h50.jpg (24 images).
  Stopped and handed back to the coordinator because two agents are writing the same files.
