# t79 HANDOFF (T79, design 055 §129), 2027-01-01 - ROUND COMPLETE
Nothing is running. Results: res/t79.md (main table, items, classes, targets, bird IoU, recommendation), res/t79_main_table.md,
res/dev_rules.txt (+ dev result, G1 PASS), res/dev_f79.txt / res/dev_f78b.txt, design doc §129 (backup track_nav_design.md.bak_t79_2027-01-01).
Code: cov79.py (static_law, static_region_pp, body_law), post79.py (STC TP/TPV/PPL, PER PST), hold79.py (OWNX), birdiou79.py (fixed),
mktab79.py (+IoU, targets), draw79.py (legend), q79.sh (queue), diag/ (dstc, ttp, tstc, tlaw, flkdec).
Kept: out/final/{T78b, T79, T79n4, h_T79}, out/final/pf/*.jsonl, draw/{changed, classes_T79, videos}. Removed: scorer drawings,
ablation outputs n1/p2/n3, holds h_T78b/h_T79n3, prop outputs, work dirs.
Recommended config (T79n4): prop PP=EIN=1,TL=1,SCV=1,HUG=1,PRS=1,TN=3,COV=1; hold H76+GLS=1,TSF=1,OWNX=1; post79 QP=TP=1,TPV=1.
