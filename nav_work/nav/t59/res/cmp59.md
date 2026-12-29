# T59: T47 (old reference) vs NEW = V1w+W1+W2b (T58), confirmation on unseen data, no tuning

false = scored frames with a false object; spill = frames with spill blobs (major / minor by minor58); found = truth moving segments found (post51 bar row 2); IoU = outline IoU median on hit frames; newly missed = moving segments T47 found and NEW missed entirely

| set | false T47 / NEW | spill major T47 / NEW | spill minor T47 / NEW | segments found T47 / NEW | frames hit T47 / NEW | IoU T47 / NEW | newly missed by NEW | ms/frame T47 / NEW | check |
|---|---|---|---|---|---|---|---|---|---|
| twin fresh pooled (4 rec) | 75 / 1 | 149 / 69 | 0 / 0 | 24/110 (21.8 %) / 43/110 (39.1 %) | 298/1618 / 471/1618 | 0.515 / 0.561 | 1 (reverse 19, of 131) | 626 (26711 fr) / 950 (26711 fr) | WORSE: false 1 |
| twin t59a_l_s280 | 16 / 0 | 19 / 6 | 0 / 0 | 9/37 (24.3 %) / 17/37 (45.9 %) | 102/543 / 207/543 | 0.626 / 0.545 | - | 626 (26711 fr) / 950 (26711 fr) | PASS |
| twin t59b_l_s281 | 0 / 0 | 0 / 0 | 0 / 0 | 1/23 (4.3 %) / 4/23 (17.4 %) | 4/344 / 50/344 | 0.541 / 0.252 | - | 626 (26711 fr) / 950 (26711 fr) | PASS |
| twin t59c_l_s282 | 0 / 1 | 62 / 53 | 0 / 0 | 13/30 (43.3 %) / 17/30 (56.7 %) | 174/415 / 177/415 | 0.461 / 0.804 | - | 626 (26711 fr) / 950 (26711 fr) | WORSE: false 1 |
| twin t59d_l_s283 | 59 / 0 | 68 / 10 | 0 / 0 | 1/20 (5.0 %) / 5/20 (25.0 %) | 18/316 / 37/316 | 0.000 / 0.578 | - | 626 (26711 fr) / 950 (26711 fr) | PASS |
| sim seq (10 seq) | 0 / 102 | 0 / 102 | 0 / 0 | 0/13 (0.0 %) / 4/13 (30.8 %) | 1/989 / 205/989 | nan / 0.635 | 0 (reverse 6, of 19) | 604 (10674 fr) / 1199 (10674 fr) | WORSE: false 102, major spill > T47 |
| sim held (12 seq) | 33 / 151 | 33 / 151 | 0 / 0 | 1/16 (6.2 %) / 6/16 (37.5 %) | 107/1178 / 447/1178 | 0.692 / 0.515 | 0 (reverse 7, of 24) | 604 (10674 fr) / 1199 (10674 fr) | WORSE: false 151, major spill > T47 |
| sim real (18 seq) | 0 / 0 | 125 / 160 | 4 / 4 | 12/21 (57.1 %) / 19/21 (90.5 %) | 401/1836 / 1054/1836 | 0.751 / 0.649 | 0 (reverse 14, of 33) | 604 (10674 fr) / 1199 (10674 fr) | WORSE: major spill > T47 |
| sim photo_old (12 seq) | 28 / 0 | 33 / 0 | 0 / 0 | 6/25 (24.0 %) / 9/25 (36.0 %) | 151/772 / 170/772 | 0.834 / 0.691 | 4 (reverse 7, of 31) | 604 (10674 fr) / 1199 (10674 fr) | PASS |
| sim photo_gen (12 seq) | 0 / 1 | 11 / 8 | 0 / 0 | 2/19 (10.5 %) / 5/19 (26.3 %) | 48/665 / 125/665 | 0.842 / 0.332 | 1 (reverse 5, of 30) | 604 (10674 fr) / 1199 (10674 fr) | WORSE: false 1 |
| sim all pooled (64 seq) | 61 / 254 | 202 / 421 | 4 / 4 | 21/94 (22.3 %) / 43/94 (45.7 %) | 707/5440 / 2001/5440 | 0.748 / 0.620 | - | 604 (10674 fr) / 1199 (10674 fr) | WORSE: false 254, major spill > T47 |

## adoption check (NEW: 0 false and major spill <= T47 on every set)

- twin fresh pooled (4 rec): WORSE: false 1
- sim seq (10 seq): WORSE: false 102, major spill > T47
- sim held (12 seq): WORSE: false 151, major spill > T47
- sim real (18 seq): WORSE: major spill > T47
- sim photo_old (12 seq): PASS
- sim photo_gen (12 seq): WORSE: false 1
- sim all pooled (64 seq): WORSE: false 254, major spill > T47
