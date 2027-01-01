# t78 HANDOFF (T78, design 055 §128), 2026-12-31 - ROUND COMPLETE
Nothing is running. Results: res/t78.md (main table, ablations, classes, targets, bird guard, recommendation), res/t78_main_table.md,
res/dev_rules.txt + res/dev_g78.txt (pre-registered rules, dev gate PASS after the PER dev fix), design doc §128 appended
(backup track_nav_design.md.bak_t78_2026-12-31).
Code: cov78.py (cover test), prop78.py (COV), hold78.py (GLS, TSF), post78.py (STC, PER), q78.sh (queue), covpanel78.py, birdiou78.py.
Kept: out/final/{T78, T78n2, h_T78}, out/final/pf/{prop*.jsonl, cand*.jsonl, dbg_fresh59.pkl}, res/proplogs, draw/{fresh59, sim,
classes_T78, cover_panels, videos}. Removed: dumps, relinked props, ablation hold/post outputs except n2, work dirs.
Open: s9003 f81-108 (TSF second hold ends 'reanchor' at the same track's earlier proposals), s283 baseboard band not removed by STC, bedroom s310.
