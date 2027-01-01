# T78 final (untuned) main table: T76, T78, T78n1, T78n2, T78n3, T78n4 (candidate T78n4 vs T76)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T76 | 2 | 2 | 306 | 457 | 2045 | 2 | 5 |
| T78 | 2 | 2 | 309 | 466 | 1968 | 2 | 5 |
| T78n1 | 2 | 2 | 313 | 466 | 1968 | 2 | 5 |
| T78n2 | 2 | 2 | 316 | 472 | 1968 | 2 | 5 |
| T78n3 | 2 | 2 | 308 | 465 | 1984 | 2 | 5 |
| T78n4 | 2 | 2 | 303 | 450 | 2046 | 2 | 5 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T76 | T78 | T78n1 | T78n2 | T78n3 | T78n4 |
|---|---|---|---|---|---|---|
| twin s282+s283 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/76/0/1+4/29 of 55, hit 369, miss 394 | 0/78/0/1+4/29 of 55, hit 369, miss 394 | 0/76/0/1+4/29 of 55, hit 369, miss 394 | 0/75/0/1+4/29 of 55, hit 353, miss 410 | 0/72/0/0+3/27 of 55, hit 346, miss 417 |
| sim seq | 1/6/0/4+206/15 of 15, hit 1012, miss 17 | 1/6/0/4+206/15 of 15, hit 1012, miss 17 | 1/5/0/4+211/15 of 15, hit 1012, miss 17 | 1/6/0/4+208/15 of 15, hit 1012, miss 17 | 1/6/0/4+206/15 of 15, hit 1012, miss 17 | 1/6/0/4+196/15 of 15, hit 1012, miss 17 |
| sim held | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/11/0/9+242/18 of 18, hit 1171, miss 51 | 1/13/0/9+242/18 of 18, hit 1171, miss 51 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/11/0/9+242/18 of 18, hit 1171, miss 51 | 1/10/0/9+242/18 of 18, hit 1171, miss 51 |
| sim real (nodev) | 0/139/4/0+1/19 of 19, hit 1607, miss 101 | 0/137/4/0+1/19 of 19, hit 1634, miss 75 | 0/139/5/0+1/19 of 19, hit 1634, miss 75 | 0/141/4/0+1/19 of 19, hit 1634, miss 75 | 0/137/4/0+1/19 of 19, hit 1634, miss 75 | 0/136/4/0+1/19 of 19, hit 1606, miss 102 |
| sim photo_old | 0/8/0/0+0/17 of 27, hit 401, miss 395 | 0/10/0/0+0/18 of 27, hit 429, miss 367 | 0/10/0/0+0/18 of 27, hit 429, miss 367 | 0/10/0/0+0/18 of 27, hit 429, miss 367 | 0/10/0/0+0/18 of 27, hit 429, miss 367 | 0/8/0/0+0/17 of 27, hit 401, miss 395 |
| sim photo_gen | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/30/0/0+3/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/30/0/0+3/9 of 22, hit 289, miss 382 | 0/30/1/0+5/9 of 22, hit 289, miss 382 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 |

## Per-set per-frame recall hit / (hit + miss) (windowed)

| set | T76 | T78 | T78n1 | T78n2 | T78n3 | T78n4 |
|---|---|---|---|---|---|---|
| twin s282+s283 | 346/763 = 45.3 % | 369/763 = 48.4 % | 369/763 = 48.4 % | 369/763 = 48.4 % | 353/763 = 46.3 % | 346/763 = 45.3 % |
| sim seq | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % |
| sim held | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % |
| sim real (nodev) | 1607/1708 = 94.1 % | 1634/1709 = 95.6 % | 1634/1709 = 95.6 % | 1634/1709 = 95.6 % | 1634/1709 = 95.6 % | 1606/1708 = 94.0 % |
| sim photo_old | 401/796 = 50.4 % | 429/796 = 53.9 % | 429/796 = 53.9 % | 429/796 = 53.9 % | 429/796 = 53.9 % | 401/796 = 50.4 % |
| sim photo_gen | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % |
| yard y61 | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T76 (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (prop + oos + hold + rco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T76 | 2 | 265 | 5 | 4826 / 155 | 2045 | 5.49 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (468 / 0) | 154.65 (154.65 + 0.00) |
| T78 | 2 | 270 | 4 | 4904 / 155 | 1968 | 5.51 % | 0.08 % | +79 / -1; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 219.28 (219.28 + 0.00) |
| T78n1 | 2 | 273 | 6 | 4904 / 155 | 1968 | 5.57 % | 0.12 % | +79 / -1; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 216.07 (216.07 + 0.00) |
| T78n2 | 2 | 275 | 5 | 4904 / 155 | 1968 | 5.61 % | 0.10 % | +79 / -1; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 219.28 (219.28 + 0.00) |
| T78n3 | 2 | 269 | 4 | 4888 / 155 | 1984 | 5.50 % | 0.08 % | +63 / -1; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 215.55 (215.55 + 0.00) |
| T78n4 | 2 | 262 | 5 | 4825 / 155 | 2046 | 5.43 % | 0.10 % | +0 / -1; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (468 / 0) | 211.84 (211.84 + 0.00) |

## Changed frames T76 -> T78 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T78 not) | new (T78 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 18 | 27 |
| major | 18 | 26 |
| miss | 159 | 1 |

## Changed frames T76 -> T78n1 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T78n1 not) | new (T78n1 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 16 | 25 |
| major | 18 | 24 |
| miss | 159 | 1 |

## Changed frames T76 -> T78n2 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T78n2 not) | new (T78n2 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 2 | 17 |
| major | 2 | 16 |
| miss | 159 | 1 |

## Changed frames T76 -> T78n3 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T78n3 not) | new (T78n3 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 19 | 27 |
| major | 19 | 26 |
| miss | 128 | 1 |

## Changed frames T76 -> T78n4 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T78n4 not) | new (T78n4 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 14 | 7 |
| major | 15 | 7 |
| miss | 0 | 1 |

## Target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T76 | T78 | T78n1 | T78n2 | T78n3 | T78n4 |
|---|---|---|---|---|---|---|---|
| twin s283 4836-4860 | 25 | 0 / 0 / 2 / 2 / 22 / 2 | 0 / 0 / 2 / 2 / 2 / 22 | 0 / 0 / 2 / 2 / 2 / 22 | 0 / 0 / 2 / 2 / 2 / 22 | 0 / 0 / 2 / 2 / 20 / 4 | 0 / 0 / 2 / 2 / 22 / 2 |
| sim s9100 20-60 | 41 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 26 / 25 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 26 / 25 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 |
| sim bedroom s310 60-90 | 31 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 |
| sim bedroom s310 68-84 | 17 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 |
| sim s320 66-74 | 9 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 |
| sim s9106 85-88 | 4 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 |
| twin s283 1134-1137 | 4 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 |
| twin s283 4847 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 |
| twin s282 3100 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 |
| twin s282 3316-3317 | 2 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 |
| sim walker_on_tile s303 95 | 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 |
| sim cardboard s310 164-165 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
| sim camo_wood s304 78-79 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
