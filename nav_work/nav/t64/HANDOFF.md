# t64 HANDOFF (T64 appearance hold + multi-anchor, design 055 §114), 2026-12-29
- Built hold64.py (post step on T61e C12_S3+S4 outputs), heldchk64.py, sheet64.py, q64d.sh (dev), q64f.sh + qall64.sh (final), mktab64.py.
- Probes: s300 ball held 15-166, s321 ball 42-125, s283 cylinder 1159-1192; yard bird not held (posture change after the hop; unstable rr).
- Dev r1 -> r2 (border stop, unstable-object refusal, partial mismatch). Final = r2 config (HP default); late variant T64b = VMIN=0.3,TRIM=1.
- FINAL: T61e 5/261/122/12/3412/7.6 % -> T64 93/629/131/12/4846/13.0 % (false/major/seg/visits/hit/spill rate); T64b 84/632/131/12/4811/13.1 %.
  s233 passes. NOT adopted (false + spill). T61e stays the baseline. Report res/t64.md, table res/t64_main_table.md, design §114.
- Cleanup done (probe/dev/T64b outputs deleted, hold logs kept in res/holdlogs). No jobs running. T64 COMPLETE.
