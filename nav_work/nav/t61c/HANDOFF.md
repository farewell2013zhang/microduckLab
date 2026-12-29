# t61c HANDOFF (T61c, design 055 §109) started 2026-12-26 ~23:00
Code: pf61c.py (THE post-filter; docstring = rules; imports t61c/pf61b.py copy for RR/rereg), lost61c.py (yard visits lost T61->T61b,
res/lost_yard61.txt + draw/lost_yard61/), dev/devrun.sh (dev runs r1 MAINFR=0, r2 MAINFR=1 -> res/dev_r*.txt), q61c.sh (final queue),
video61c.py, dsc61b/score61b/tables61b copies writing into t61c.
Finding (item 2): the 4 lost yard visits were rejected by LT (30 of 39 hit frames), pose error 3, PX 2, object rule 4 -> LT replaced by ST.
Dev (s280+s281 / dP / dY), frozen r2 (MAINFR=1): C12_S3 m1 false 4 / spill 14 / seg 32 (T61b 13/25/34, NEW 0/6/21); dP 0/4/25 (NEW 0/4/21);
dY visits 5/6, 0 false (T61b 3/6).
Final queue DONE 2026-12-26 23:49; res/t61c.md and design §109 written. Nothing running.
(.bak_t61c_2026-12-26). After DONE: res/t61c.md + design §109 + report (Chinese for the user).
