# T79 final (untuned) main table: T78b, T79, T79n1, T79p2, T79n3, T79n4 (candidate T79n4 vs T78b)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T78b | 2 | 2 | 303 | 450 | 2046 | 2 | 5 |
| T79 | 2 | 2 | 303 | 453 | 1940 | 2 | 5 |
| T79n1 | 2 | 2 | 306 | 457 | 1940 | 2 | 5 |
| T79p2 | 2 | 2 | 304 | 453 | 1940 | 2 | 5 |
| T79n3 | 2 | 2 | 307 | 463 | 1968 | 2 | 5 |
| T79n4 | 2 | 2 | 303 | 453 | 1940 | 2 | 5 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T78b | T79 | T79n1 | T79p2 | T79n3 | T79n4 |
|---|---|---|---|---|---|---|
| twin s282+s283 | 0/72/0/0+3/27 of 55, hit 346, miss 417 | 0/74/0/0+3/29 of 55, hit 369, miss 394 | 0/76/0/1+4/29 of 55, hit 369, miss 394 | 0/75/0/0+4/29 of 55, hit 369, miss 394 | 0/74/0/0+3/29 of 55, hit 369, miss 394 | 0/74/0/0+3/29 of 55, hit 369, miss 394 |
| sim seq | 1/6/0/4+196/15 of 15, hit 1012, miss 17 | 1/6/0/4+202/15 of 15, hit 1012, miss 17 | 1/6/0/4+202/15 of 15, hit 1012, miss 17 | 1/6/0/4+202/15 of 15, hit 1012, miss 17 | 1/6/0/4+202/15 of 15, hit 1012, miss 17 | 1/6/0/4+206/15 of 15, hit 1012, miss 17 |
| sim held | 1/10/0/9+242/18 of 18, hit 1171, miss 51 | 1/11/0/9+242/18 of 18, hit 1171, miss 51 | 1/11/0/9+242/18 of 18, hit 1171, miss 51 | 1/11/0/9+242/18 of 18, hit 1171, miss 51 | 1/11/0/9+242/18 of 18, hit 1171, miss 51 | 1/11/0/9+242/18 of 18, hit 1171, miss 51 |
| sim real (nodev) | 0/136/4/0+1/19 of 19, hit 1606, miss 102 | 0/137/4/0+1/19 of 19, hit 1634, miss 75 | 0/137/4/0+1/19 of 19, hit 1634, miss 75 | 0/137/4/0+1/19 of 19, hit 1634, miss 75 | 0/137/4/0+1/19 of 19, hit 1634, miss 75 | 0/137/4/0+1/19 of 19, hit 1634, miss 75 |
| sim photo_old | 0/8/0/0+0/17 of 27, hit 401, miss 395 | 0/9/0/0+0/18 of 27, hit 457, miss 339 | 0/10/0/0+0/18 of 27, hit 457, miss 339 | 0/9/0/0+0/18 of 27, hit 457, miss 339 | 0/9/0/0+0/18 of 27, hit 429, miss 367 | 0/9/0/0+0/18 of 27, hit 457, miss 339 |
| sim photo_gen | 0/30/1/0+5/9 of 22, hit 289, miss 382 | 0/26/1/0+4/9 of 22, hit 289, miss 382 | 0/26/1/0+4/9 of 22, hit 289, miss 382 | 0/26/1/0+4/9 of 22, hit 289, miss 382 | 0/31/0/0+3/9 of 22, hit 289, miss 382 | 0/26/1/0+4/9 of 22, hit 289, miss 382 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 |

## Per-set per-frame recall hit / (hit + miss) (windowed)

| set | T78b | T79 | T79n1 | T79p2 | T79n3 | T79n4 |
|---|---|---|---|---|---|---|
| twin s282+s283 | 346/763 = 45.3 % | 369/763 = 48.4 % | 369/763 = 48.4 % | 369/763 = 48.4 % | 369/763 = 48.4 % | 369/763 = 48.4 % |
| sim seq | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % | 1012/1029 = 98.3 % |
| sim held | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % | 1171/1222 = 95.8 % |
| sim real (nodev) | 1606/1708 = 94.0 % | 1634/1709 = 95.6 % | 1634/1709 = 95.6 % | 1634/1709 = 95.6 % | 1634/1709 = 95.6 % | 1634/1709 = 95.6 % |
| sim photo_old | 401/796 = 50.4 % | 457/796 = 57.4 % | 457/796 = 57.4 % | 457/796 = 57.4 % | 429/796 = 53.9 % | 457/796 = 57.4 % |
| sim photo_gen | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % | 289/671 = 43.1 % |
| yard y61 | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % | 155/837 = 18.5 % |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T78b (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (prop + oos + hold + rco) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T78b | 2 | 262 | 5 | 4825 / 155 | 2046 | 5.43 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (468 / 0) | 197.95 (197.95 + 0.00) |
| T79 | 2 | 263 | 5 | 4932 / 155 | 1940 | 5.33 % | 0.10 % | +107 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 203.38 (203.38 + 0.00) |
| T79n1 | 2 | 266 | 5 | 4932 / 155 | 1940 | 5.39 % | 0.10 % | +107 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 203.03 (203.03 + 0.00) |
| T79p2 | 2 | 264 | 5 | 4932 / 155 | 1940 | 5.35 % | 0.10 % | +107 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 212.35 (212.35 + 0.00) |
| T79n3 | 2 | 268 | 4 | 4904 / 155 | 1968 | 5.46 % | 0.08 % | +79 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 202.84 (202.84 + 0.00) |
| T79n4 | 2 | 263 | 5 | 4932 / 155 | 1940 | 5.33 % | 0.10 % | +107 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (462 / 0) | 202.80 (202.80 + 0.00) |

## Changed frames T78b -> T79 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T78b had, T79 not) | new (T79 has, T78b not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 12 | 15 |
| major | 12 | 15 |
| miss | 187 | 0 |

## Changed frames T78b -> T79n1 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T78b had, T79n1 not) | new (T79n1 has, T78b not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 11 | 18 |
| major | 11 | 18 |
| miss | 187 | 0 |

## Changed frames T78b -> T79p2 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T78b had, T79p2 not) | new (T79p2 has, T78b not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 13 | 16 |
| major | 13 | 16 |
| miss | 187 | 0 |

## Changed frames T78b -> T79n3 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T78b had, T79n3 not) | new (T79n3 has, T78b not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 10 | 23 |
| major | 10 | 23 |
| miss | 159 | 0 |

## Changed frames T78b -> T79n4 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T78b had, T79n4 not) | new (T79n4 has, T78b not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 12 | 15 |
| major | 12 | 15 |
| miss | 187 | 0 |

## Target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T78b | T79 | T79n1 | T79p2 | T79n3 | T79n4 |
|---|---|---|---|---|---|---|---|
| sim bedroom s310 50-100 | 51 | 0 / 0 / 3 / 2 / 33 / 18 | 0 / 0 / 3 / 2 / 33 / 18 | 0 / 0 / 3 / 2 / 33 / 18 | 0 / 0 / 3 / 2 / 33 / 18 | 0 / 0 / 3 / 2 / 33 / 18 | 0 / 0 / 3 / 2 / 33 / 18 |
| twin s283 4837-4896 | 60 | 0 / 0 / 6 / 6 / 51 / 9 | 0 / 0 / 8 / 8 / 12 / 48 | 0 / 0 / 8 / 8 / 12 / 48 | 0 / 0 / 8 / 8 / 12 / 48 | 0 / 0 / 8 / 8 / 12 / 48 | 0 / 0 / 8 / 8 / 12 / 48 |
| twin s283 4700-4730 (baseboard band) | 31 | 0 / 0 / 0 / 0 / 31 / 0 | 0 / 0 / 1 / 1 / 26 / 5 | 0 / 0 / 4 / 4 / 26 / 5 | 0 / 0 / 2 / 2 / 26 / 5 | 0 / 0 / 1 / 1 / 26 / 5 | 0 / 0 / 1 / 1 / 26 / 5 |
| twin s283 4870-4876 (wall strip) | 7 | 0 / 0 / 0 / 0 / 7 / 0 | 0 / 0 / 2 / 2 / 0 / 7 | 0 / 0 / 2 / 2 / 0 / 7 | 0 / 0 / 2 / 2 / 0 / 7 | 0 / 0 / 2 / 2 / 0 / 7 | 0 / 0 / 2 / 2 / 0 / 7 |
| sim photo_old s9003 81-166 | 86 | 0 / 0 / 0 / 0 / 86 / 0 | 0 / 0 / 2 / 2 / 0 / 86 | 0 / 0 / 2 / 2 / 0 / 86 | 0 / 0 / 2 / 2 / 0 / 86 | 0 / 0 / 2 / 2 / 28 / 58 | 0 / 0 / 2 / 2 / 0 / 86 |
| sim photo_old s9003 81-108 | 28 | 0 / 0 / 0 / 0 / 28 / 0 | 0 / 0 / 0 / 0 / 0 / 28 | 0 / 0 / 0 / 0 / 0 / 28 | 0 / 0 / 0 / 0 / 0 / 28 | 0 / 0 / 0 / 0 / 28 / 0 | 0 / 0 / 0 / 0 / 0 / 28 |
| sim phg s9100 20-30 (own shadow) | 11 | 0 / 0 / 1 / 0 / 0 / 11 | 0 / 0 / 1 / 0 / 0 / 11 | 0 / 0 / 1 / 0 / 0 / 11 | 0 / 0 / 1 / 0 / 0 / 11 | 0 / 0 / 9 / 8 / 0 / 11 | 0 / 0 / 1 / 0 / 0 / 11 |
| twin s282 5237-5242 | 6 | 0 / 0 / 4 / 4 / 0 / 6 | 0 / 0 / 4 / 4 / 0 / 6 | 0 / 0 / 4 / 4 / 0 / 6 | 0 / 0 / 4 / 4 / 0 / 6 | 0 / 0 / 4 / 4 / 0 / 6 | 0 / 0 / 4 / 4 / 0 / 6 |
| sim boxes_tile_cardboard s310 60-70 | 11 | 0 / 0 / 5 / 5 / 1 / 10 | 0 / 0 / 5 / 5 / 1 / 10 | 0 / 0 / 5 / 5 / 1 / 10 | 0 / 0 / 5 / 5 / 1 / 10 | 0 / 0 / 5 / 5 / 1 / 10 | 0 / 0 / 5 / 5 / 1 / 10 |
| sim room_wood_ball s320 85-95 | 11 | 0 / 0 / 0 / 0 / 0 / 11 | 0 / 0 / 1 / 1 / 0 / 11 | 0 / 0 / 1 / 1 / 0 / 11 | 0 / 0 / 1 / 1 / 0 / 11 | 0 / 0 / 1 / 1 / 0 / 11 | 0 / 0 / 1 / 1 / 0 / 11 |
| sim hall_wood_window s321 120-128 | 9 | 0 / 0 / 0 / 0 / 0 / 9 | 0 / 0 / 1 / 1 / 0 / 9 | 0 / 0 / 1 / 1 / 0 / 9 | 0 / 0 / 1 / 1 / 0 / 9 | 0 / 0 / 1 / 1 / 0 / 9 | 0 / 0 / 1 / 1 / 0 / 9 |

## Per-set mean IoU (best region vs truth on hit frames; twin/sim = dsc61e newc iou mean, yard = score61 median iou_med / p10)

| set | T78b | T79 | T79n1 | T79p2 | T79n3 | T79n4 |
|---|---|---|---|---|---|---|
| twin s282+s283 | 0.511 | 0.526 | 0.526 | 0.526 | 0.526 | 0.53 |
| sim seq | 0.629 | 0.617 | 0.617 | 0.617 | 0.617 | 0.617 |
| sim held | 0.614 | 0.615 | 0.615 | 0.615 | 0.615 | 0.616 |
| sim real (nodev) | 0.595 | 0.602 | 0.602 | 0.602 | 0.602 | 0.603 |
| sim photo_old | 0.609 | 0.583 | 0.583 | 0.583 | 0.588 | 0.583 |
| sim photo_gen | 0.501 | 0.5 | 0.5 | 0.5 | 0.5 | 0.499 |
| yard y61 (median / p10) | 0.469 / 0.187 | 0.469 / 0.187 | 0.469 / 0.187 | 0.469 / 0.187 | 0.469 / 0.187 | 0.469 / 0.187 |
