# t68 HANDOFF (T68 re-acquisition RQ + gated deformable DG on T66c, design 055 §118), 2026-12-29 - COMPLETE, NOT adopted
- Code: hold68.py (= hold67 + flags RQ / DG, default off; RQ=0,DG=0 identical to T66c). Variants: T68a = SHO=1,RQ=1; T68b = SHO=1,DH=1,DG=1;
  T68 = both. Tools: q68d.sh (dev), q68f.sh (final), q68q1.sh / q68q2.sh (queues), score68.py, rqchk68.py, rqsum68.py, mktab68.py, drawrq68.py.
- Dev 2 rounds (r1 = template-only candidate score; r2 = multi-cue cost after the bird probe showed a tile-edge lock). r2: 0 wrong
  re-acquisitions, 0 wrong held, tw hits 310 -> 338, dY 44 -> 49 / 58, s233 ok.
- Final untuned (false / major / hits / rate / bird / wrong held sim+twin+yard / re-acq right/wrong), vs T66c 5/294/4639/6.5 %/0 of 22/39:
  T68a 7/331/4853/7.0 %/8 of 22/81/50-16; T68b 5/295/4689/6.5 %/0/107 (-95 hits lost); T68 11/335/4929/7.0 %/8/201/64-24. s233 passes.
  -> none adopted; T66c stays the baseline. T68a is the best candidate (+214 hits, 0 lost).
- Main failure causes: wrong re-acquisitions on stop_and_go / pulsing light / walker_on_tile / twin s283; photo_gen s9100 contact-shadow
  spill on one re-acquired chain (+37 major); bird miss after 190 = false T65 'light' verdict (counter-evidence, so no dormancy).
- Report res/t68.md, table res/t68_main_table.md, lost lists res/lost_vs_T66c.json, re-acq res/rq_final_*.json + res/rqwrong_*.json, hold
  logs res/holdlogs/, runtime res/runtime_T68*.txt, dev res/dev_r*.txt.
- Kept: out/final_T68a. Deleted: dev / probe / final_T68b / final_T68 outputs, dev drawings. No jobs running.
