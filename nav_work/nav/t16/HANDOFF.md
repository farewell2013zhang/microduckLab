# T16 handoff (2026-12-09) — design 055 §49
Round: all-wrong metric + per-OBJECT evidence (OBJ) + post-slide guard (PSG).

## Code (Python, flags default off; flags off = T14 c3 rows 0 diffs on t9b_l_s37 + t9f12_l_s42, and c3 re-run on all 12 recs = identical metrics)
- trust16.py = t14/trust14.Trust subclass. OBJ=o:NW:ZT:LIFE[:RD[:LK]], PSG=p:P[:A] (see docstring). Counters in LWSTAT line of trk logs.
- m16.py off DIR BASE VAR... | live DIR BASE,ARM SEEDS : vw%, kept, AW (all wrong-lock frames), AW/trk, invisible-wrong, seed bootstrap.
- rp16.sh SUF "ENV" (offline replay+score, 12 tuning recs), chk16.sh SUF "ENV" REC (row diff vs t14 c3), sw16a/b/c.sh sweeps.
- draw16.py: INV=1 draws longest wrong segments while target NOT visible.
- Online ready but NOT run: bt16.sh "SEEDS" with XARM="..." (arms t16c = c3, t16x = c3 + XARM), movers t16/mover_l_s{106,108,109,110,111,112,113,114}.json (107/116/117 skipped: robot start in no-go margin). why16.py/why_16.py paths fixed to t16.

## Results (logs/m16_off_t14.txt, m16_live_t14.txt, m16_sw16a/b/c.txt)
- Baseline c3: offline vw 13.0 / kept 44.1 / AW 54.7% of tracked; online (t14c) 37.5 / 42.9 / AW 87.0%.
- o7v best AW 50.9% (9/12) but kept 43.4 (3/12); no variant better on AW and kept -> no online eval. Not adopted.
- Draws: draw/wrong_types_off_c3/inv_*, draw/wrong_types_off_o7v/{inv,fresh,slide,relock}_*.
## Next
ACQ chain offers (39% of invisible-wrong) and memory/hold (31%) need object evidence; memory appearance relock onto static look-alikes.
