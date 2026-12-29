# t65 HANDOFF (T65 hold + continuous self-verification, design 055 §115), 2026-12-29
- Built bg65.py (item 4: per-px static background before/after + epipolar parallax + colour-zone separation / snap), hold65.py (hold64 +
  items 1-4 behind flags MOVE/STOPCK/PXMOV/ST/ANC/BGK, variant BGC = item 4 on confirmed regions), probe65.py, cmp65.py, bgsum65.py,
  q65d.sh + qdev65.sh (dev), q65f.sh + qall65.sh + qc65.sh (final), mktab65.py.
- Dev 2 rounds (r2 = final, HP defaults). Final untuned: T61e 5/261/122/12/3526/7.6 % -> T65 6/313/128/12/4717/6.8 %
  (false/major/segments/visits/hits/spill rate), hits +1178/-0, s233 passes -> ACCEPTANCE MET, T65 recommended as new baseline.
  T65c 4/314/127/12/4649/6.9 % (-36 lost hits) not better than T65.
- Unknown frames s300 white ball 0/155, s321 red ball 0/157. Runtime T65 5.6 ms/frame (move 1.1, light 1.5, bg held 0.9, anchors 1.4).
- Report res/t65.md, table res/t65_main_table.md, pictures draw/final_probe/, wrong frames draw/<set>_T65_C12_S3+S4/, videos draw/videos/*_T61e_vs_T65*.mp4.
- Outputs kept: out/final_T65 (T65c outputs deleted, hold logs in res/holdlogs). No jobs running. T65 COMPLETE.
