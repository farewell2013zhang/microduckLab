# t67 HANDOFF (T67 deformable hold on T66c, design 055 §117), 2026-12-29 - COMPLETE, NOT adopted
- Code: hold67.py (= hold66 + DeformHold / scale_motion / gradual update; flags DH (default 0), DHB, DUA, UPD, WS, DHFL, DPG, DPW).
  DH=0 reproduces T66c exactly (dev r0).
  Tools: score67.py (score61e + per-frame yard hit dump 'vmh'), q67d.sh (dev), q67f.sh / qall67.sh (final), mktab67.py, dhsum67.py,
  crops.py (zoomed truth-centred crops), anchors_near.py, dbg_hold.py / dbg_flow.py (debug).
- Dev r1 (SHO=1,DH=1): tw 3/7/0/328 (T66c 310), simdev 0/37/0/213, dP 0/5/0/330 (325), dY hit 48 (44), 0 wrong held, s233 ok.
- Final untuned T67 vs T66c: false 5/5, major 355/294 (rate 7.5 vs 6.5 %, all from photo_gen 34 -> 93), hits 4892/4639 (twin+sim +248 -4,
  yard 133/124), wrong held sim 149/39, bird y61c 170-206 0 of 22. s233 passes. Runtime 9.60 vs 7.18 ms/frame.
  -> NOT adopted. T66c stays the baseline.
- Report res/t67.md, table res/t67_main_table.md, lost/new lists res/lost_vs_T66c.json, hold logs res/holdlogs/T67_*, runtime res/runtime_T67.txt.
- Kept: out/final_T67. Deleted: dev / probe outputs. No jobs running.
