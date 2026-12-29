# t46 evaluation (one run, no tuning after the clip gate; PERS=3)

ms per frame (half res, M1 Python, 1 thread, incl. ~20 DIS flows): median 584, p90 632

## window 0.5 s (context +-1.8 s of frames before/after each frame)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 110 | 82 (75 %) |
| synT: case point covered by a mover region | 110 | 40 % |
| synS still points 'move' (covered by a mover region) | 150 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 7 | 4 / 5 |
| wrong candidates, E4 cannot-tell: 'move' | 23 | 0 (0.0 %) |
| all wrong fixations (F): 'move' | 87 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 4 (67 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 87 | 2 (2 %) / 0.02 |
| full-frame: recall (windows with target visible+moving) | 129 | 100 (78 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 358 | 0.13 / 0.07 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 12/21 / 25/28 / 37/46 / 8/15 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 16/23 / 28/31 / 48/58 / 8/17 |
| synT found, s233 only | 61 | 69 % |

## window 1.0 s (context +-1.8 s of frames before/after each frame)

| set | n | result |
|---|---|---|
| synT: target found (region on the target mask) | 110 | 91 (83 %) |
| synT: case point covered by a mover region | 110 | 51 % |
| synS still points 'move' (covered by a mover region) | 150 | 0 (0.0 %) |
| real moving fixations (Tm) candidate 'move' / target found | 7 | 4 / 5 |
| wrong candidates, E4 cannot-tell: 'move' | 23 | 0 (0.0 %) |
| all wrong fixations (F): 'move' | 87 | 0 (0.0 %) |
| all fixations with target visible+moving: found | 6 | 4 (67 %) |
| all fixations without a visible moving target: windows with any false mover / false per window | 87 | 2 (2 %) / 0.02 |
| full-frame: recall (windows with target visible+moving) | 115 | 103 (90 %) |
| full-frame: false movers per window (all windows) / near < 0.6 m | 358 | 0.16 / 0.10 |
| synT found by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 14/21 / 26/28 / 39/46 / 12/15 |
| full-frame recall by target distance <0.6 / 0.6-1.5 / 1.5-3 / >3 m | | 13/16 / 29/31 / 48/52 / 13/16 |
| synT found, s233 only | 61 | 80 % |

Comparison (diag45/T45c/T45d, 0.5 s, from design doc §84-§89): synT ok E4 28 %, R4 59 %, T45 60 %, T45c 55 %, T45d real-still 67 % / emulated 54 %;
still points move E4 6 %, T45c 4.0 %, T45d 5 %; wrong cannot-tell move E4 1.9 %, T45c 0 %; full-frame recall / false per window DA 80 % / 0.61,
T45 52 % / 0.23, T45c 46 % / 0.44, T45d 50 % / 0.6 (DA / T45x = online-style tests on standing frames; t46 = offline reference).
