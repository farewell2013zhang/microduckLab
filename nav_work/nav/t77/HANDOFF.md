# t77 HANDOFF (T77, design 055 §127), 2026-12-31 - ROUND COMPLETE

Nothing is running. Results: res/t77.md (main table, classes, targets, flicker, recommendation), res/t77_main_table.md (full tables),
res/dev_gate.txt (SCV option (a) dev gate PASS), design doc §127 appended (backup track_nav_design.md.bak_t77_2026-12-31).
- SCV static law = RANSAC homography of the surroundings' DIS flow (prop77.py surround_h, SPL=2 default; SPL=1 pose plane kept, failed on yard;
  SCC=0 cover test off). q77.sh now has variant q0n3 (TN3 + post TCW0) and gate77.py; TN=3 / TCW=0 fixed.
- Re-acq scores re-run after copying hold logs into out/final/<variant>/<set>/ (queue artifact: rq 0 otherwise).
- Kept: out/final/{T77,T77n3,h_T77,h_T77n3}, res/proplogs (prop + candidate logs), draw/{fresh59,sim,yard61,classes_T77,videos}, scorer draws of T77/T77n3.
- Recommendation: not T77 as built (MRC loses the yard bird); T77n3 is the candidate; parent decides.
