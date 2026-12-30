# T71 final (untuned) main table: T70, T71, T71b (candidate T71b vs T70)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T70 | 2 | 2 | 334 | 542 | 2224 | 5 | 38 |
| T71 | 2 | 2 | 326 | 504 | 2231 | 4 | 25 |
| T71b | 2 | 2 | 328 | 515 | 2229 | 4 | 26 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T70 | T71 | T71b |
|---|---|---|---|
| twin s282+s283 | 1/77/0/0+0/27 of 55, hit 308, miss 455 | 1/73/0/0+0/27 of 55, hit 303, miss 460 | 1/74/0/0+0/27 of 55, hit 305, miss 458 |
| sim seq | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/6/0/4+205/15 of 15, hit 1012, miss 17 |
| sim held | 1/14/0/9+264/18 of 18, hit 1020, miss 168 | 1/14/0/9+242/18 of 18, hit 1019, miss 169 | 1/14/0/9+242/18 of 18, hit 1019, miss 169 |
| sim real (nodev) | 0/155/4/0+1/19 of 19, hit 1598, miss 110 | 0/153/4/0+1/19 of 19, hit 1598, miss 110 | 0/153/4/0+1/19 of 19, hit 1598, miss 110 |
| sim photo_old | 0/7/0/0+0/16 of 27, hit 383, miss 413 | 0/7/0/0+0/16 of 27, hit 382, miss 414 | 0/7/0/0+0/16 of 27, hit 382, miss 414 |
| sim photo_gen | 2/34/1/0+4/9 of 22, hit 292, miss 379 | 1/32/1/0+4/9 of 22, hit 292, miss 379 | 1/33/1/0+4/9 of 22, hit 292, miss 379 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T70 (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (hold + oos71) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T70 | 5 | 293 | 5 | 4613 / 155 | 2224 | 6.35 % | 0.11 % | +0 / -0; +0 / -0 | 22 of 22 | 39 / 0 / 0 | 16 / 0 (283 / 0) | 25.89 (25.89 + 0.00) |
| T71 | 4 | 285 | 5 | 4606 / 155 | 2231 | 6.19 % | 0.11 % | +0 / -7; +0 / -0 | 22 of 22 | 39 / 0 / 0 | 16 / 0 (283 / 0) | 35.39 (26.54 + 8.85) |
| T71b | 4 | 287 | 5 | 4608 / 155 | 2229 | 6.23 % | 0.11 % | +0 / -5; +0 / -0 | 22 of 22 | 39 / 0 / 0 | 16 / 0 (283 / 0) | 35.30 (26.69 + 8.61) |

## Changed frames T70 -> T71b over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T70 had, T71b not) | new (T71b has, T70 not) |
|---|---|---|
| false | 12 | 0 |
| false2 | 0 | 0 |
| spill2 | 27 | 0 |
| major | 27 | 0 |
| miss | 0 | 7 |

## The 4 target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T70 | T71 | T71b |
|---|---|---|---|---|
| twin s282 3520-3536 | 17 | 17 / 0 / 17 / 17 / 4 / 13 | 14 / 0 / 14 / 14 / 4 / 13 | 15 / 0 / 15 / 15 / 4 / 13 |
| twin s283 4849-4856 | 8 | 8 / 0 / 8 / 8 / 8 / 0 | 1 / 0 / 1 / 1 / 8 / 0 | 1 / 0 / 1 / 1 / 8 / 0 |
| sim s320 5-9 | 5 | 5 / 0 / 5 / 5 / 0 / 5 | 5 / 0 / 5 / 5 / 0 / 5 | 5 / 0 / 5 / 5 / 0 / 5 |
| sim s303 162-163 | 2 | 2 / 0 / 2 / 2 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
