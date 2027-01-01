# T77 final (untuned) main table: T76, T77, T77n1, T77n2, T77n3, T77n4, T77n5 (candidate T77n5 vs T76)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T76 | 2 | 2 | 306 | 457 | 2045 | 2 | 5 |
| T77 | 2 | 2 | 311 | 467 | 2039 | 2 | 5 |
| T77n1 | 2 | 2 | 302 | 453 | 2077 | 2 | 5 |
| T77n2 | 2 | 2 | 311 | 467 | 2015 | 2 | 5 |
| T77n3 | 2 | 2 | 311 | 467 | 2008 | 2 | 5 |
| T77n4 | 2 | 2 | 314 | 470 | 2039 | 2 | 5 |
| T77n5 | 2 | 2 | 311 | 467 | 2039 | 2 | 5 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T76 | T77 | T77n1 | T77n2 | T77n3 | T77n4 | T77n5 |
|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/74/0/1+4/29 of 55, hit 353, miss 410 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/72/0/1+4/28 of 55, hit 348, miss 415 | 0/74/0/1+4/29 of 55, hit 353, miss 410 | 0/74/0/1+4/29 of 55, hit 353, miss 410 | 0/74/0/1+4/29 of 55, hit 353, miss 410 |
| sim seq | 1/6/0/4+206/15 of 15, hit 1012, miss 17 | 1/7/0/4+207/15 of 15, hit 1012, miss 17 | 1/7/0/4+204/15 of 15, hit 1012, miss 17 | 1/7/0/4+207/15 of 15, hit 1012, miss 17 | 1/7/0/4+207/15 of 15, hit 1012, miss 17 | 1/7/0/4+208/15 of 15, hit 1012, miss 17 | 1/6/0/4+207/15 of 15, hit 1012, miss 17 |
| sim held | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 |
| sim real (nodev) | 0/139/4/0+1/19 of 19, hit 1607, miss 101 | 0/140/4/0+1/19 of 19, hit 1609, miss 99 | 0/137/4/0+1/19 of 19, hit 1606, miss 102 | 0/140/4/0+1/19 of 19, hit 1610, miss 98 | 0/140/4/0+1/19 of 19, hit 1609, miss 99 | 0/142/4/0+1/19 of 19, hit 1609, miss 99 | 0/141/4/0+1/19 of 19, hit 1609, miss 99 |
| sim photo_old | 0/8/0/0+0/17 of 27, hit 401, miss 395 | 0/10/0/0+0/18 of 27, hit 429, miss 367 | 0/8/0/0+0/17 of 27, hit 401, miss 395 | 0/12/0/0+0/18 of 27, hit 457, miss 339 | 0/10/0/0+0/18 of 27, hit 429, miss 367 | 0/10/0/0+0/18 of 27, hit 429, miss 367 | 0/10/0/0+0/18 of 27, hit 429, miss 367 |
| sim photo_gen | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/22 of 77, hit 124, miss 713, visits 12 | 0/0/0/0+0/22 of 77, hit 124, miss 713, visits 12 | 0/0/0/0+0/22 of 77, hit 124, miss 713, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/22 of 77, hit 124, miss 713, visits 12 | 0/0/0/0+0/22 of 77, hit 124, miss 713, visits 12 |

## Per-set per-frame recall hit / (hit + miss) (windowed)

| set | T76 | T77 | T77n1 | T77n2 | T77n3 | T77n4 | T77n5 |
|---|---|---|---|---|---|---|---|
| twin s282+s283 | 346/763 = 45.3 % | 353/763 = 46.3 % | 346/763 = 45.3 % | 348/763 = 45.6 % | 353/763 = 46.3 % | 353/763 = 46.3 % | 353/763 = 46.3 % |
| sim seq | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % |
| sim held | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % |
| sim real (nodev) | 1607/1708 = 94.1 % | 1609/1708 = 94.2 % | 1606/1708 = 94.0 % | 1610/1708 = 94.3 % | 1609/1708 = 94.2 % | 1609/1708 = 94.2 % | 1609/1708 = 94.2 % |
| sim photo_old | 401/796 = 50.4 % | 429/796 = 53.9 % | 401/796 = 50.4 % | 457/796 = 57.4 % | 429/796 = 53.9 % | 429/796 = 53.9 % | 429/796 = 53.9 % |
| sim photo_gen | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % |
| yard y61 | 155/837 = 18.5 % | 124/837 = 14.8 % | 124/837 = 14.8 % | 124/837 = 14.8 % | 155/837 = 18.5 % | 124/837 = 14.8 % | 124/837 = 14.8 % |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T76 (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (prop + oos + hold + rco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T76 | 2 | 265 | 5 | 4826 / 155 | 2045 | 5.49 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (468 / 0) | 154.65 (154.65 + 0.00) |
| T77 | 2 | 273 | 5 | 4863 / 124 | 2039 | 5.61 % | 0.10 % | +38 / -1; +0 / -31 | 0 of 22 | 38 / 0 / 0 | 17 / 0 (393 / 0) | 254.92 (254.92 + 0.00) |
| T77n1 | 2 | 264 | 5 | 4825 / 124 | 2077 | 5.47 % | 0.10 % | +0 / -1; +0 / -31 | 0 of 22 | 38 / 0 / 0 | 17 / 0 (399 / 0) | 250.05 (250.05 + 0.00) |
| T77n2 | 2 | 273 | 5 | 4887 / 124 | 2015 | 5.59 % | 0.10 % | +61 / -0; +0 / -31 | 0 of 22 | 38 / 0 / 0 | 17 / 0 (393 / 0) | 254.36 (254.36 + 0.00) |
| T77n3 | 2 | 273 | 5 | 4863 / 155 | 2008 | 5.61 % | 0.10 % | +38 / -1; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 254.74 (254.74 + 0.00) |
| T77n4 | 2 | 275 | 5 | 4863 / 124 | 2039 | 5.65 % | 0.10 % | +38 / -1; +0 / -31 | 0 of 22 | 38 / 0 / 0 | 17 / 0 (393 / 0) | 254.92 (254.92 + 0.00) |
| T77n5 | 2 | 273 | 5 | 4863 / 124 | 2039 | 5.61 % | 0.10 % | +38 / -1; +0 / -31 | 0 of 22 | 38 / 0 / 0 | 17 / 0 (393 / 0) | 254.92 (254.92 + 0.00) |

## Changed frames T76 -> T77 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T77 not) | new (T77 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 5 | 15 |
| major | 5 | 14 |
| miss | 89 | 32 |

## Changed frames T76 -> T77n1 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T77n1 not) | new (T77n1 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 5 | 1 |
| major | 5 | 1 |
| miss | 0 | 32 |

## Changed frames T76 -> T77n2 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T77n2 not) | new (T77n2 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 5 | 15 |
| major | 5 | 14 |
| miss | 109 | 31 |

## Changed frames T76 -> T77n3 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T77n3 not) | new (T77n3 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 5 | 15 |
| major | 5 | 14 |
| miss | 89 | 1 |

## Changed frames T76 -> T77n4 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T77n4 not) | new (T77n4 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 2 | 15 |
| major | 2 | 14 |
| miss | 89 | 32 |

## Changed frames T76 -> T77n5 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T76 had, T77n5 not) | new (T77n5 has, T76 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 5 | 15 |
| major | 5 | 14 |
| miss | 89 | 32 |

## Target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T76 | T77 | T77n1 | T77n2 | T77n3 | T77n4 | T77n5 |
|---|---|---|---|---|---|---|---|---|
| twin s283 4836-4860 | 25 | 0 / 0 / 2 / 2 / 22 / 2 | 0 / 0 / 2 / 2 / 20 / 4 | 0 / 0 / 2 / 2 / 22 / 2 | 0 / 0 / 2 / 2 / 22 / 2 | 0 / 0 / 2 / 2 / 20 / 4 | 0 / 0 / 2 / 2 / 20 / 4 | 0 / 0 / 2 / 2 / 20 / 4 |
| sim s9100 20-60 | 41 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 18 / 17 / 10 / 28 |
| sim bedroom s310 60-90 | 31 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 |
| sim bedroom s310 68-84 | 17 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 |
| sim s320 66-74 | 9 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 |
| sim s9106 85-88 | 4 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 |
| twin s283 1134-1137 | 4 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 |
| twin s283 4847 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 |
| twin s282 3100 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 |
| twin s282 3316-3317 | 2 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 |
| sim walker_on_tile s303 95 | 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 |
| sim cardboard s310 164-165 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
| sim camo_wood s304 78-79 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
