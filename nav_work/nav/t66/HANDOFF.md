# t66 HANDOFF (T66 light / reflection / own-shadow tests on the T65 hold, design 055 §116), 2026-12-29
- Built bg66.py (gain see-through verdict per Lab channel vs far-lag static floor prediction; own-shadow zones + px band; seeded k-means;
  rhof virtual-depth option), hold66.py (hold65 + LT2 light2 per held frame with satellite support, LANC light anchors, VSP virtual-static
  motion veto; variant flags DROPC / SHC = T66b), full66.py, spill66.py, q66d.sh (dev), q66f.sh + qall66.sh (final), mktab66.py.
- Dev 2 rounds (r2 = final, HP defaults). Final untuned (false/major/osh/hits/rate/wrong held sim): T65 6/313/30/4717/6.8 %/180 ->
  T66 6/320/13/4683/7.0 %/40; T66b 5/317/10/4683/7.0 %/40; seeded ref T65s 6/298/32/4642/6.6 %/167; ablation T66ns (no shadow step)
  5/297/13/4639/6.6 %/39. s233 passes. Acceptance: all met except major spill rate (+0.2 pt, from the shadow step changing the carried template).
- Finding: T65 outputs depend on the cv2 k-means RNG state (s321 floor band 0 vs 640 px by tag order) -> T66 seeds k-means.
- Report res/t66.md, table res/t66_main_table.md, pictures draw/final_probe/, draw/probe/, wrong frames draw/<set>_T66_C12_S3+S4/,
  videos draw/videos/*_T65_vs_T66.mp4 (avc1, 0 decode errors). Runtime T66 7.35 ms/frame (+1.44 vs T65s).
- Kept: out/final_T66, hold logs of every variant in res/holdlogs. Deleted: dev / probe / T65s / T66b / T66ns outputs and drawings.
- T66c (HP SHO=1, own-shadow removal on the output mask only, carry = T65-style; q66c.sh, mktab66c.py, newwr66c.py): hold events = T66ns
  1063/1063. Final untuned false/major/osh/hits/rate/wrong held sim: T65s 6/298/32/4642/6.6 %/167 -> T66c 5/294/13/4639/6.5 %/39; T66bc
  4/291/10/4639/6.4 %/39. s233 passes. Acceptance vs T65s ALL MET -> T66c = new working baseline (7.18 ms/frame; T66bc 10.71, optional).
  Table res/t66c_main_table.md, report res/t66.md "T66c", pictures draw/c_probe/. Kept out/final_T66c (out/final_T66 deleted).
- Dev note: simdev s310 room_wood_ball 98-123 spills again under T66c (T66's shadow-free carry also kept a cast-shadow band out).
  No jobs running. T66c COMPLETE.
