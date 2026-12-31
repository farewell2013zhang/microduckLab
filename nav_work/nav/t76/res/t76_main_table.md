# T75 final (untuned) main table: T72, T75, T76 (candidate T76 vs T72)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T72 | 2 | 2 | 302 | 453 | 2064 | 2 | 5 |
| T75 | 19 | 48 | 400 | 597 | 1934 | 19 | 52 |
| T76 | 2 | 2 | 306 | 457 | 2045 | 2 | 5 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T72 | T75 | T76 |
|---|---|---|---|
| twin s282+s283 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/70/0/0+3/27 of 55, hit 346, miss 417 |
| sim seq | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 18/24/0/4+207/15 of 15, hit 1012, miss 17 | 1/6/0/4+206/15 of 15, hit 1012, miss 17 |
| sim held | 1/14/0/9+242/18 of 18, hit 1171, miss 51 | 1/23/0/9+287/18 of 18, hit 1144, miss 67 | 1/14/0/9+240/18 of 18, hit 1171, miss 51 |
| sim real (nodev) | 0/136/4/0+1/19 of 19, hit 1606, miss 102 | 0/160/4/0+5/19 of 19, hit 1595, miss 113 | 0/139/4/0+1/19 of 19, hit 1607, miss 101 |
| sim photo_old | 0/7/0/0+0/16 of 27, hit 383, miss 413 | 0/16/0/0+0/20 of 27, hit 505, miss 291 | 0/8/0/0+0/17 of 27, hit 401, miss 395 |
| sim photo_gen | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/68/1/0+13/10 of 22, hit 329, miss 347 | 0/28/1/0+4/9 of 22, hit 289, miss 382 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 |

## Per-set per-frame recall hit / (hit + miss) (windowed)

| set | T72 | T75 | T76 |
|---|---|---|---|
| twin s282+s283 | 346/763 = 45.3 % | 346/763 = 45.3 % | 346/763 = 45.3 % |
| sim seq | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % |
| sim held | 1171/1222 = 95.8 % | 1144/1211 = 94.5 % | 1171/1222 = 95.8 % |
| sim real (nodev) | 1606/1708 = 94.0 % | 1595/1708 = 93.4 % | 1607/1708 = 94.1 % |
| sim photo_old | 383/796 = 48.1 % | 505/796 = 63.4 % | 401/796 = 50.4 % |
| sim photo_gen | 289/671 = 43.1 % | 329/676 = 48.7 % | 289/671 = 43.1 % |
| yard y61 | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T72 (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (prop + oos + hold + rco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T72 | 2 | 261 | 5 | 4807 / 155 | 2064 | 5.43 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (469 / 0) | 46.03 (31.52 + 14.51) |
| T75 | 19 | 361 | 5 | 4931 / 155 | 1934 | 7.32 % | 0.10 % | +164 / -40; +0 / -0 | 22 of 22 | 103 / 0 / 0 | 21 / 0 (282 / 0) | 277.93 (277.93 + 0.00) |
| T76 | 2 | 265 | 5 | 4826 / 155 | 2045 | 5.49 % | 0.10 % | +19 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (468 / 0) | 154.65 (154.65 + 0.00) |

## Changed frames T72 -> T75 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T72 had, T75 not) | new (T75 has, T72 not) |
|---|---|---|
| false | 0 | 47 |
| false2 | 0 | 46 |
| spill2 | 2 | 146 |
| major | 2 | 146 |
| miss | 275 | 30 |

## Changed frames T72 -> T76 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T72 had, T76 not) | new (T76 has, T72 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 0 | 4 |
| major | 0 | 4 |
| miss | 46 | 0 |

## Target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T72 | T75 | T76 |
|---|---|---|---|---|
| twin s283 4836-4860 | 25 | 0 / 0 / 2 / 2 / 22 / 2 | 0 / 0 / 2 / 2 / 22 / 2 | 0 / 0 / 2 / 2 / 22 / 2 |
| sim s9100 20-60 | 41 | 0 / 0 / 18 / 17 / 10 / 28 | 0 / 0 / 22 / 21 / 6 / 32 | 0 / 0 / 18 / 17 / 10 / 28 |
| sim bedroom s310 60-90 | 31 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 | 0 / 0 / 3 / 2 / 23 / 8 |
| sim bedroom s310 68-84 | 17 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 | 0 / 0 / 0 / 0 / 17 / 0 |
| sim s320 66-74 | 9 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 | 0 / 0 / 3 / 3 / 5 / 4 |
| sim s9106 85-88 | 4 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 | 0 / 0 / 0 / 0 / 4 / 0 |
| twin s283 1134-1137 | 4 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 | 0 / 0 / 0 / 0 / 2 / 2 |
| twin s283 4847 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 |
| twin s282 3100 | 1 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 / 1 / 0 |
| twin s282 3316-3317 | 2 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 | 0 / 0 / 0 / 0 / 2 / 0 |
| sim walker_on_tile s303 95 | 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 | 0 / 0 / 0 / 0 / 0 / 1 |
| sim cardboard s310 164-165 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
| sim camo_wood s304 78-79 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
