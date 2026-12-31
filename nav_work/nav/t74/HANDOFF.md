# t74 HANDOFF (T74, design 055 §124 written), 2026-12-31. ROUND DONE.

## Result: T74a / T74b / T74 NOT adopted; T72 stays baseline. Report: res/t74.md (main table, targets, add + proposal checks, next step).
- T74a (rco74 outline adds, own-evidence rule + boundary classes by motion after the user correction) = T72 on every scored column.
- T74b (prop74 detector proposals): recall up a lot (miss 2064 -> 1609, bedroom box 68-84 17/17, s283 cylinder 11/25) but false2 2 -> 183,
  spill2 302 -> 751, wrong held 38 -> 390 (sim); 355 ms/frame. T74 = T74b.
- Full table res/t74_main_table.md; changed frames res/changed74_list_T74*.txt, drawn in draw/changed_T74 (original | T72 | T74).
- Checks: res/outline_check_T74a.json / _T74.json (draw/outline_*), res/prop_check_T74b.json (draw/prop_T74b), targets draw/targets,
  region graphs draw/must74 (s9100 g41 with edges by motion), draw/propgraph. Videos in draw/videos (h264 avc1 yuv420p, decode ok).
- T72 repro bit-exact (qrepro.sh). Dev scores res/dev_*.txt (r1, r2), res/dev/*.json.

## Code
prop74.py (proposals; MODE=dedupe), rco74.py, drawp74.py, draw74.py, pv74.py, oc74.py, pc74.py, qdev.sh, qfin.sh, qpost.sh,
q74sc.sh, q74dsc.sh, score74*.py, mktab74.py, falseall74.py. Kept: out/final_T74a, out/final_T74b, out/final_T74, out/pf (logs + dbg pkls).
Intermediates deleted. Design doc backup track_nav_design.md.bak_t74_2026-12-30. No waiters left running.
