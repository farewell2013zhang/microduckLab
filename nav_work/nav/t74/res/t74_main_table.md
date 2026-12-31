# T72 final (untuned) main table: T72, T74a, T74b, T74 (candidate T74 vs T72)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T72 | 2 | 2 | 302 | 453 | 2064 | 2 | 5 |
| T74a | 2 | 2 | 302 | 453 | 2064 | 2 | 5 |
| T74b | 183 | 298 | 751 | 1154 | 1609 | 221 | 351 |
| T74 | 183 | 298 | 751 | 1154 | 1609 | 221 | 351 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T72 | T74a | T74b | T74 |
|---|---|---|---|---|
| twin s282+s283 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 40/138/0/3+3/34 of 55, hit 412, miss 353 | 40/138/0/3+3/34 of 55, hit 412, miss 353 |
| sim seq | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 33/53/0/11+453/15 of 15, hit 1010, miss 19 | 33/53/0/11+453/15 of 15, hit 1010, miss 19 |
| sim held | 1/14/0/9+242/18 of 18, hit 1171, miss 51 | 1/14/0/9+242/18 of 18, hit 1171, miss 51 | 8/33/0/9+564/18 of 18, hit 1163, miss 49 | 8/33/0/9+564/18 of 18, hit 1163, miss 49 |
| sim real (nodev) | 0/136/4/0+1/19 of 19, hit 1606, miss 102 | 0/136/4/0+1/19 of 19, hit 1606, miss 102 | 15/247/4/0+149/19 of 19, hit 1644, miss 64 | 15/247/4/0+149/19 of 19, hit 1644, miss 64 |
| sim photo_old | 0/7/0/0+0/16 of 27, hit 383, miss 413 | 0/7/0/0+0/16 of 27, hit 383, miss 413 | 24/97/0/0+31/23 of 27, hit 607, miss 189 | 24/97/0/0+31/23 of 27, hit 607, miss 189 |
| sim photo_gen | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 18/141/1/0+23/15 of 22, hit 426, miss 253 | 18/141/1/0+23/15 of 22, hit 426, miss 253 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 83/0/0/1+1/24 of 77, hit 155, miss 682, visits 12 | 83/0/0/1+1/24 of 77, hit 155, miss 682, visits 12 |

## Per-set per-frame recall hit / (hit + miss) (windowed)

| set | T72 | T74a | T74b | T74 |
|---|---|---|---|---|
| twin s282+s283 | 346/763 = 45.3 % | 346/763 = 45.3 % | 412/765 = 53.9 % | 412/765 = 53.9 % |
| sim seq | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1010/1029 = 98.2 % | 1010/1029 = 98.2 % |
| sim held | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1163/1212 = 96.0 % | 1163/1212 = 96.0 % |
| sim real (nodev) | 1606/1708 = 94.0 % | 1606/1708 = 94.0 % | 1644/1708 = 96.3 % | 1644/1708 = 96.3 % |
| sim photo_old | 383/796 = 48.1 % | 383/796 = 48.1 % | 607/796 = 76.3 % | 607/796 = 76.3 % |
| sim photo_gen | 289/671 = 43.1 % | 289/671 = 43.1 % | 426/679 = 62.7 % | 426/679 = 62.7 % |
| yard y61 | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T72 (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (prop + oos + hold + rco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T72 | 2 | 261 | 5 | 4807 / 155 | 2064 | 5.43 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (469 / 0) | 46.03 (31.52 + 14.51) |
| T74a | 2 | 261 | 5 | 4807 / 155 | 2064 | 5.43 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (469 / 0) | 99.36 (99.36 + 0.00) |
| T74b | 221 | 709 | 5 | 5262 / 155 | 1609 | 13.47 % | 0.10 % | +529 / -74; +0 / -0 | 22 of 22 | 390 / 26 / 35 | 30 / 3 (249 / 22) | 355.20 (355.20 + 0.00) |
| T74 | 221 | 709 | 5 | 5262 / 155 | 1609 | 13.47 % | 0.10 % | +529 / -74; +0 / -0 | 22 of 22 | 390 / 26 / 35 | 30 / 3 (249 / 22) | 418.93 (418.93 + 0.00) |

## Changed frames T72 -> T74a over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T72 had, T74a not) | new (T74a has, T72 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 0 | 0 |
| major | 0 | 0 |
| miss | 0 | 0 |

## Changed frames T72 -> T74b over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T72 had, T74b not) | new (T74b has, T72 not) |
|---|---|---|
| false | 0 | 346 |
| false2 | 0 | 296 |
| spill2 | 5 | 706 |
| major | 5 | 707 |
| miss | 911 | 89 |

## Changed frames T72 -> T74 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T72 had, T74 not) | new (T74 has, T72 not) |
|---|---|---|
| false | 0 | 346 |
| false2 | 0 | 296 |
| spill2 | 5 | 706 |
| major | 5 | 707 |
| miss | 911 | 89 |

## Target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T72 | T74a | T74b | T74 |
|---|---|---|---|---|---|
| twin s283 4836-4860 | 25 | 0 / 0 / 2 / 2 / 22 / 2 | 0 / 0 / 2 / 2 / 22 / 2 | 2 / 0 / 11 / 11 / 13 / 11 | 2 / 0 / 11 / 11 / 13 / 11 |
| sim bedroom s310 60-90 | 31 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 10 / 9 / 0 / 31 | 0 / 0 / 10 / 9 / 0 / 31 |
| sim bedroom s310 68-84 | 17 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 2 / 2 / 0 / 17 | 0 / 0 / 2 / 2 / 0 / 17 |
| sim s320 66-74 | 9 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 |
| sim s9106 85-88 | 4 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 |
| twin s283 1134-1137 | 4 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 |
| twin s283 4847 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 1 / 1 / 0 / 1 | 0 / 0 / 1 / 1 / 0 / 1 |
| twin s282 3100 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 |
| twin s282 3316-3317 | 2 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 2 / 2 / 0 / 2 | 0 / 0 / 2 / 2 / 0 / 2 |
| sim walker_on_tile s303 95 | 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 |
| sim cardboard s310 164-165 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
| sim camo_wood s304 78-79 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
