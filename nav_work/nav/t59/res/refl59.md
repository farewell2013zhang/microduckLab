# T59 re-count with user rule 2026-12-25: a mover's own shadow / floor reflection is neither false nor spill (own lower class "refl")
Script refl59.py (test: blob wholly below the mover, >=60 % of its columns inside the mover's columns +-4 px, width <=1.6x, top within 4 mover heights). Old counts reproduced exactly (false_old / spill_major_old).
| set | false T47/NEW | major spill T47/NEW | refl frames T47/NEW | found T47/NEW |
|---|---|---|---|---|
| twin fresh (4 rec) | 75 / 1 | 149 / 69 | 1 / 0 | 24/110 / 43/110 |
| sim seq | 0 / 0 | 0 / 0 | 0 / 102 | 0/13 / 4/13 |
| sim held | 0 / 0 | 0 / 0 | 33 / 151 | 1/16 / 6/16 |
| sim real | 0 / 0 | 124 / 160 | 1 / 0 | 12/21 / 19/21 |
| sim photo_old | 13 / 0 | 18 / 0 | 15 / 0 | 6/25 / 9/25 |
| sim photo_gen | 0 / 1 | 11 / 8 | 0 / 0 | 2/19 / 5/19 |
NEW remaining: false s282 f3536 (grew onto same-colour armchair), false s9103 f76 (mover at 2.6 m/s, region offset onto background strip); sim real major spill 160 > 124 (growth into adjacent look-alike static box).
Verdict (user 2026-12-25: NEW better overall on twin and sim): NEW adopted as baseline.
