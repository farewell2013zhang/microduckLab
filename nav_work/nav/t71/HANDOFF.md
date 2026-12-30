# t71 HANDOFF (T71, design 055 §121), 2026-12-30. First agent, handed back at about 120k context. Queues were running at handoff.

## Done
- Identity check: t70/hold70.py with the T70 flags on the t61e C12_S3+S4 input reproduces t70/out/final_T70 bit-exactly
  (sim s320 + s303: 334 frames, 0 diffs). A full-final identity check also runs in q71m (see below).
- T71 does NOT copy hold70. It adds one step BEFORE the hold, on the detector output: oos71.py (lib71.py). hold70 runs unchanged on its output.
- Diagnosis of the 4 clips (draw/diag/<tag>_<f>.jpg = original | NEW | C12_S3 | C12_S4 | C12_S3+S4 det | T70 final;
  draw/probe/<tag>_<f>.jpg = bg66 per-px maps (BG green / MOV red / UNK yellow)). Tools: diag71.py, probe71.py, dbg71.py.
  In all 4 clips the false region is already in the NEW detector output (NEW = C12_S3 = C12_S4 = S3+S4 = T70 final). S3, S4, combo and the hold add nothing.
  * twin s282 3500-3536: detector object 0 started on the ball at 3467 (seeds until 3502). The ball moves away in front of the same-blue static panel. Object 0's
    carried mask slides onto the panel: at 3500-3511 it is panel + ball; from 3512 it is the panel alone, until 'end' 3536, 34 frames with no seed.
    The ball gets a new object 1 from 3496. The panel is uniform, the same colour as the ball, and the ball covers / reveals it on both sides.
    Per-px test at lag 8/16: about 0.2-0.9 static, about 0 clearly different. The rest is in the 'cannot tell' band (tau..1.6 tau), so mostly UNKNOWN.
    A photometric-offset fix (PHO, ring median offset) made it worse and is off (lib71.PHO = 0).
  * twin s283 4848-4858: the detector region is a static beige wall patch beside the cylinder (the cylinder itself is missed). Both sides static
    >= 0.96 at lags 8/16, CRM static/unknown -> tier A drops 4850-4858 (4849 not yet checked).
  * sim s320 5-14: the detector region is the big static olive box behind the moving small box. Clip start: the past side is only frame 0 and differs;
    future side 0.85-0.96 static. Tier B drops 10-12 only (5 has CRM 'moving'). 5-9 stay.
  * sim s303 158-166: object 6 = a static orange floor patch (static on both sides, ~1.0). Tier B drops 158, 161, 162, 163. Object 5 = the moving floor
    reflection of the cylinder (kept, moving).
- oos71.py rules (flags in P71; defaults WS=1, WSB1=1, SP=1, LAGS=(8,16)):
  * tier A 'ws': every available side static >= 0.95 of its testable px, <= 0.02 different, >= 0.6 testable, longest lag >= 8, and CRM not 'moving'.
  * tier B 'wsb': px static on >= 1 side >= 0.95, different on both sides <= 0.02, and CRM 'static' in >= 1 direction and 'moving' in none.
  * SP 'split': tex69 sub-regions; moving = >= 0.2 of its px differ on BOTH sides; static = every side >= 0.9 static at lag >= 16. Static parts
    are removed only if a moving part exists; keep = the piece with the most moving px, >= 0.3 of the region. Untestable px are never removed.
  * Known theory limit: with a fixed lag, a slow / stopped mover that covers itself looks static. Tier A needs BOTH sides; tier B needs CRM 'static'.
    Stopped targets whose detector frames are dropped should be carried by the hold70 STP stop-hold; check hits / bird.
- Quick test on s282/s283 chunks (out/tin -> out/tout): 9 ws (s283), 10 splits in s282 3609-3623 (object 3; NOT yet drawn or checked).

## Running at handoff
- q71m.sh (logs/Q71M.DONE|FAIL, logs/q71m.log): the T70 hold on all finals with the MRG recorder (mrglog71.py) -> out/mrg70/mrg_{fresh59,sim,yard61}.pkl
  (tag, g, before / after masks packed, rem / add). It also checks that the outputs are identical to final_T70 ('repro frames N diff 0' in q71m.log).
  Use these pickles for the MRG check (>= 40 splits stratified by dataset, plus all splits in the 4 target clips). There is no object id;
  draw before | after with t71 tools.
- q71q1.sh (logs/Q1.DONE|FAIL, logs/q1.log): waits for q71m, then:
  * oos71 on the dev detector outputs -> out/dev/det_r1, dev r1 (q71d.sh = q70d with IN = det, refs unchanged) -> res/dev_r1.txt;
  * oos71 on the finals -> out/det71, final T71 (q71f.sh) -> res/sets, res/hc_*, res/rq_*, res/runtime_T71.txt;
  * false_all T71 (res/fa, draw/false_all_T71), falseall71.py T70 T71 -> res/false_all.md + res/fa/pooled.json, res/bird_final.txt.
  The T70 reference files are copied into res/fa and res/sets.
  NOTE: the final runs right after dev r1 with no decision in between. That is allowed (untuned). If dev r1 shows a regression, a dev r2 and a final
  re-run are still within the budget (max 2 dev iterations).

## Next steps
1. When Q1 is done:
   - read res/dev_r1.txt and compare with t70/res/dev_r1.txt (tw 3/7/0/314/31, simdev 0/36/0/213/2, dP 4/18/0/334/22, dY 0 false vm 44, s233 pass);
   - read the oos71 event logs out/dev/det_r1/oos_*.jsonl and out/det71/oos_*.jsonl (counts ws / wsb / split);
   - read res/false_all.md, res/fa/pooled.json and res/bird_final.txt (the bird must stay 22/22).
2. Main table: copy t70/mktab70.py to t71 and set R7 / variants to T70 vs T71. Needed: old false, false2, spill2, false_all, exclusive false_all,
   major / minor rate, hits +/-, miss, bird, wrong held, re-acq, ms/frame (oos71 time: out/det71/*/time71_*.txt).
3. Draw every changed error frame, original | T70 | T71, under draw/<set>/ (diag71.py takes EXTRA=T71=out/final_T71/<set>).
   Also draw a sample of the ws / wsb / split events on hit frames: they are the risk of lost hits.
4. MRG check from out/mrg70 (>= 40 splits, stratified; all in the target clips). Count the wrong splits.
5. Videos (original | T70 | T71, libx264 yuv420p, decode check, never overwrite): s283 4830-4870 and s303 150-170 (or s282 3490-3540).
6. Write res/t71.md and update this file. Back up the design doc as track_nav_design.md.bak_t71_2026-12-30, then append §121. No git commit.
7. Cleanup: out/tin, out/tout, out/repro, out/dev; out/mrg70 (after the MRG check); keep out/final_T71 + out/det71 (or delete det71 after the tables).
   Kill any leftover waiters (pgrep -f q71).

## FINISHED 2026-12-30 (second agent)
- q71m DONE: the T70 rerun with the MRG recorder = final_T70 (36300 frames, 0 diff). Q1 DONE: dev r1, final T71 (r1).
- Dev r1 lost hits: tw 314 -> 305, dP 334 -> 326. 30 of 31 twin-dev drops were the true mover (tier B with one side fully static and the
  other clearly different = the mover's own start / stop / looming).
- Dev r2 = oos71 flag WSBD=1 (tier B refused if a side with >= 0.6 testable has > WSD different): tw 314 (= T70), dP 327, rest =, s233 pass.
  oos71_r1.py = the r1 code copy; oos71.py has WSBD (default 0, so r1 is reproducible).
- Final T71b (untuned, out/final_T71b, out/det71b) vs T70:
  * false2 2 = 2; false_all 38 -> 26;
  * spill2 334 -> 328 / 542 -> 515;
  * hits -5, bird 22/22;
  * +9.4 ms/frame.
  Recommended for adoption. Full report: res/t71.md; table res/t71_main_table.md (mktab71.py T70 T71 T71b).
- Fixes made on the way:
  * score70(b) writes into t70: the t70 dY dev r1 files were restored from res/t70_devY_backup;
  * the T71 false_all was redone with dsc70b / score70b (q71q1 had used dsc70 / score70, which have no false2 lists).
- MRG check: 30 of 42 T70 MRG splits are wrong (they cut the mover's own interior). oos71 splits: 20 right, 2 mixed, 1 wrong.
- Stopped-target residual: 4 real mover frames dropped on finals and not carried by the hold; 7 dP dev frames. This is the next fix.
- Design doc §121 appended (backup .bak_t71_2026-12-30).
- Cleanup: out/tin, tout, repro, mrg70, dev, final_T71 (r1) and det71 (r1) were deleted. Kept: out/final_T71b, out/det71b and res/* (the allf dumps,
  oosrisk_*.json, mrg_sample.json). mktab71 would need out/det71 for the r1 oos71 timing (now gone; the table is already written).
  No q71 processes are left. No git commit.
