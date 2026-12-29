# t62 HANDOFF (T62 miss reduction, design 055 §112) started 2026-12-27 ~09:00
Baseline T61e C12_S3+S4. Code copied from t61e (paths re-pointed to t62): pf61e.py, dsc61e.py, score61e.py (writes t62/res/sets), draw61d.py ...
Dev baseline re-made: dev/devrun.sh base -> out/dev/base (= T61e r2 exactly: tw 3/7/30, dP 0/4/23, dY 5/6) res/dev_base.txt.
Step 1 diagnosis code (t62/diag): miss62.py (per moving frame properties + final / raw ALL / NEW hit), cats62.py (categories), tab62.py (table),
pfwhy62.py (post-filter reason for raw-hit misses), stage62.py (detector stage from DUMP=1 dumps), evalrun62.py (= evalrun61 + DUMP hooks,
output identical: s310 0 frames differ).
Rows: diag/rows_{tw,dP,dY,simdev}.json. Dev moving 1943, hit 789, missed 1154 (973 no raw hit = detector stage, 181 post-filter/combo).
Queue q62d.sh (instrumented dump of 40 dev chunks, ~12k frames, 2 slots, started 09:35) -> logs/Q62D.DONE | FAIL; dumps in out/sets/dump_*/.
Next: stage62.py on the dumps -> stage table; draw representative misses; pick 2-3 fixes.
2026-12-27 10:40: partial stage (tw, 11 chunks): body not strict 84 (verify win/allwin fail: free gain), con53 veto 51 (fcon < 0.15: 38,
see-through 13), no evidence 29, not linked 15, fill failed 10; s310: body not strict 55 (con density on body band median 0.35).
Post-filter losses (pfwhy): S3 'unknown see-through, no coherent translation' 68 (close-up / border), S4 view-dependent 17, glued 17.
Fixes built (seg62.py, flags default 0, evalrun62 tokens): CPOS (non-strict body + coherent con53 contradiction fcon >= 0.35 -> strict seed),
CVR (strict body vetoed only by fcon < 0.15 kept if ncon >= 40 and BVEL coherent at BFRAC 0.05). common61b ALLDIR env for pf61e.
q62r1.sh (chained after Q62D): CPOS+CVR detector on the 40 chunks + s310/s321 -> pf -> combo -> scores vs base -> logs/Q62R1.DONE.

## STATE AT HANDBACK (2026-12-27 ~11:50, context limit reached)
### Step 1 diagnosis (dev only: twin s280+s281, probe dP, old yard dY, sim real s310+s321) -- DONE except dY y60f stage
- res/miss_table_pre.txt = category x stage table (baseline T61e C12_S3+S4). Moving 1943, hit 789 (40.6 %), missed 1154.
  Primary categories (cats62 priority order): small < 300 px 336 (29 %; dY birds 211, s310 ball 76), border / partly hidden 308 (27 %),
  close-up >= 5000 px at the border 252 (22 %), fast camera 118 (10 %), other 51, entering view 49, slow 24, tracked 8, start/stop 8, low contrast 0.
  Stages of all misses: body not strict 335 (verify win/allwin fail = free per-pixel gain absorbs motion; tw 231, s310 55, dP 27, dY 22),
  post-filter S3 124 + S4 40 + main 6 (pfwhy: 'unknown see-through, no coherent translation' 68, S4 view-dependent 17, glued 17),
  no evidence 146 + 52 with '[bounded gain would seed]' (yard small animals mostly), con53 veto 88 (fcon < 0.15: 64, see-through 23),
  fill failed 49, not linked (NSEED) ~35, object not covering ~27, not dumped 221 (dY y60f 152 still dumping; dP 61 = chunk mismatch?, check).
- Drawings: draw/miss_baseline/ (4 per category, title = properties + stage), diag/dbg/ (con53 veto examples: s280 1388 cylinder at border,
  con only on its own outline, fcon 0.12 with 75 con px).
- CPOS potential (diag/cpos_pot.py): body-not-strict frames with con density >= 0.2 on the body band: tw 81/231, s310 50/55.
### Running now (NOT a single queue yet)
- q62r1.sh (nohup) = dev round 1 CPOS+CVR: detector (DUMP=1) on the 40 chunks of diag/dumpchunks.txt + s310 / s321, then pf61e (ALLDIR),
  combo C12_S3+S4, scores vs base on common frames (out/dev/r1/sc_*.json, res/sets/score61_devY_devr1_C12_S3+S4.json), miss62 rows
  diag/rows_<set>_r1.json, stage diag/stage_tw_r1.json. Marker logs/Q62R1.DONE | logs/Q62R1.FAIL, log logs/q62r1.log. ~3 h (started 11:40).
  Worker B starts after the standalone dY y60f dump process ends (evalrun62 dump_dY y60f, out/sets/dump_dY; then run
  stage62 for dY again: python diag/stage62.py diag/stage_dY.json diag/rows_dY.json out/sets/dump_dY/NEW+S1+S2+S3+S4+OVX=0).
- q62d.sh was stopped by hand (its s218 step ran every s218 tune chunk because CHUNKS was empty; not needed).
### Next steps
1. After Q62R1.DONE: compare r1 vs base (false / spill / hit / seg on common frames; dY visits), miss table after (STAGE=... tab62 on
   rows_*_r1), check new false (logs 'CPOS seed' / 'CVR keep' tell which rule made a seed). If false grows, raise CPF / CVN or require
   >= 2 linked CPOS frames; if good, consider third fix (yard small: S3MIN / blob test with surface-noise baseline; or pf S3 coherent test
   for border/close-up objects).
2. Final queue (untuned): detector CFG NEW+S1+S2+S3+S4+OVX=0+CPOS+CVR (evalrun62, roots: fresh59 t59 tags t59c_l_s282 t59d_l_s283,
   sim t59 64 tags from t59/logs/simtags.txt, yard t61 y61a..h) ~36k frames ~10 h on 2 slots; then pf61e with ALLDIR into out/final/<set>,
   combos, scoring as t61e/q61e.sh (dsc61e / score61e with DRAW into t62/draw/<set>_<variant>/), mktab, videos (s310 55-105, yard bird),
   res/t62.md, design §112 (backup track_nav_design.md.bak_t62_2026-12-27 first).

## 2026-12-27 12:30 (agent 2)
- Prepared: q62f.sh CFG (final untuned queue: detector fin_* on s282+s283 / sim 64 / yard y61 / s233 chunk 2144 -> pf61e -> combo C12_S3+S4 ->
  dsc61e / score61e T62_C12_S3+S4 with drawings + FRJ -> s233 check -> mktab62.py -> res/t62_main_table.md), marker logs/Q62F.DONE|FAIL.
  mktab62.py (tested: reproduces T61e pooled 5/261/122, 12 visits), draw_new62.py (new-hit sample, original | T61e | T62).
- Waiting on Q62R1 (background until-loop).
- 16:30 r1 DONE (common frames vs base): tw false 1->39, spill 5->49, hit 266->284, seg 28->32 of 67; simdev hit 133->71 (s310/s321 LOST
  hits, CPOS seeds 214 there); dP 0/4->0/9 spill, hit 308->314; dY visits 5 = base. All new tw false (s280 8953-65, s281 3860-4123,
  8640-57) come from CPOS chunks/frames, not CVR. s233 2280-2380: 0 false, +5 hit frames (2356-2360, CVR keep at 2356).
  => CPOS dropped. r2 = CVR only (q62r2.sh, running since 16:30): reruns only the 18 chunks where CVR fired, others linked to baseline ALL.
- 18:52 r2 (CVR only; first try failed: two parallel workers shared run name r2_tw/r2_dY -> dev dir collision, re-run with distinct
  worker grouping) common frames vs base: tw 1/5/28 hit 266->270, simdev 0/23->22 hit 133=133, dP 0/4 hit 308->309, dY 5 visits = base.
  s233 2280-2380 0 false (2356 newly hit). CVR safe but small.
- r3 = pf-only TCB (pf61e env TCB=1: border/close-up aware coherent test, shift search on the common valid zone): identical to r2. Debug
  (TCBA=0 on all TC drops): the TC-dropped S3 objects on missed frames (s281 7996-8004, 8341, 8502-8507) are fragments whose shape changes
  wildly frame to frame (IoU 0.05-0.3 at any shift), not border-cut objects -> no safe region-translation test; TCB kept OFF (final_pf.env TCB=0).
- dY stage split with y60f (logs/stage_dY.log): no evidence 172, body not strict 49, bounded gain would seed 36, S3/S4 only 14.
- 19:05 FINAL queue started: q62f.sh NEW+S1+S2+S3+S4+OVX=0+CVR -> logs/Q62F.DONE|FAIL (~10 h). After it: draw_new62.py samples,
  videos (video61e.py: s310 55-105 T61e vs T62, yard visit), res/t62.md, design §112 (backup first).
- 2026-12-28 02:52 FINAL DONE. Pooled false/major/seg/visits/hit(twin+sim)/spill rate: T61e 5/261/122/12/3412/7.6 %, T62 6/267/124/12/3463/7.7 %.
  Acceptance NOT met (gains +1.5 % hits, +2 segments, visits =). New false s282 9321-22 = CVR keep on shadow-map staircase. s233 passes.
  Report res/t62.md, table res/t62_main_table.md, drawings draw/*_T62_C12_S3+S4/ + draw/new_hits_T62/, videos draw/videos/ (4, 0 errors),
  design §112 appended (backup track_nav_design.md.bak_t62_2026-12-27). Cleanup: deleted dev/run_*, out/sets/r1_*, out/dev/r1, r3, jobs.
  T62 COMPLETE.

## 2026-12-28 diag/m3 (main session, diagnosis only): why the 3 user-asked miss clips are missed -> diag/m3/README.md
Sim balls s300/s321: body never the whole ball (two-rim con clusters / floor-joined bodies) -> fragment fit se huge, ring contains own ball,
floor-dominated strict bodies glued; S3 fragments dropped by pf (pose error / no coherent translation, kept fraction < 1/2).
Yard bird: 2 hops (evidence but body not strict on a 70 px bird), then walks straight away (0.5-0.9 deg in 2 s) -> needs appearance hold.
evalrun62.py: added DUMPX (read-only) block; backup diag/m3/evalrun62.py.bak.
