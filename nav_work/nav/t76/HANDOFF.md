# t76 HANDOFF (T76, design 055 §126), 2026-12-31 - ROUND COMPLETE (second agent)

## Result
res/t76.md (recommendation + main table + class split + IoU + targets + outline-change audit), res/t76_main_table.md, res/t76_step1.md (T75 classes).
Recommendation: adopt T76 as baseline (parent decides): false =, spill2 +4 (3 (a) own shadow, 1 (c) small contact band), miss -19 win / -46 all,
0 lost hits (PRA=0 removed all T75 reanchor losses), IoU >= T72 in every set, 154.7 vs 46.0 ms/frame. Neither user target fixed.
Design doc: §126 appended; backup track_nav_design.md.bak_t76_2026-12-31.

## Files kept
- Code: prop76.py, hold76.py (GRM, PRA flags), cls76.py, diag76.py (outline-change audit wrapper of hold76), q76.sh, q76diag.sh, scorers.
- out/final_T76 (final chunks), out/pf/*.jsonl (prop / cand / oos logs), out/diag/*.jsonl (moving() audit + hold logs T76 / T72).
- draw/sim (49 changed frames original | T72 | T76), draw/classes_T75, draw/classes_T76, draw/targets, draw/outline_change, draw/verify,
  draw/videos/bedroom_carpet_walker_s310_50_100_T72_vs_T76.mp4, draw/videos/twin_s283_4780_4900_T72_vs_T76.mp4 (H.264 avc1 yuv420p, decode ok).
- Deleted: prop d0/d1/d2, dbg pkls, dev chunks, scorer all-frame drawings, diag hold chunks.

## Next round (not started)
1. moving() on regions matched in both frames (user rule 2026-12-31; 61 flips of 2907, 0 scored errors now).
2. prop76 verify: scale growing with lag as motion evidence; relax 'huge' for a growing accepted track (s283 second entry 4837-4896).
3. bedroom s310: column stage marks no moving column on most frames; TMIN counts proposals (STRIDE 2) -> count frames spanned.
No processes or waiters left running.
