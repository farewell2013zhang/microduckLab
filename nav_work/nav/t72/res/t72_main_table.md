# T72 final (untuned) main table: T71b, T72g, T72ns, T72 (candidate T72 vs T71b)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T71b | 2 | 2 | 328 | 515 | 2229 | 4 | 26 |
| T72g | 2 | 2 | 302 | 452 | 2065 | 2 | 5 |
| T72ns | 2 | 2 | 309 | 463 | 2064 | 2 | 5 |
| T72 | 2 | 2 | 302 | 453 | 2064 | 2 | 5 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T71b | T72g | T72ns | T72 |
|---|---|---|---|---|
| twin s282+s283 | 1/74/0/0+0/27 of 55, hit 305, miss 458 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/70/0/0+5/27 of 55, hit 346, miss 417 | 0/70/0/0+3/27 of 55, hit 346, miss 417 |
| sim seq | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/6/0/4+205/15 of 15, hit 1012, miss 17 |
| sim held | 1/14/0/9+242/18 of 18, hit 1019, miss 169 | 1/14/0/9+242/18 of 18, hit 1171, miss 51 | 1/14/0/9+244/18 of 18, hit 1171, miss 51 | 1/14/0/9+242/18 of 18, hit 1171, miss 51 |
| sim real (nodev) | 0/153/4/0+1/19 of 19, hit 1598, miss 110 | 0/136/4/0+1/19 of 19, hit 1606, miss 102 | 0/137/4/0+1/19 of 19, hit 1606, miss 102 | 0/136/4/0+1/19 of 19, hit 1606, miss 102 |
| sim photo_old | 0/7/0/0+0/16 of 27, hit 382, miss 414 | 0/7/0/0+0/16 of 27, hit 382, miss 414 | 0/7/0/0+0/16 of 27, hit 383, miss 413 | 0/7/0/0+0/16 of 27, hit 383, miss 413 |
| sim photo_gen | 1/33/1/0+4/9 of 22, hit 292, miss 379 | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/29/1/0+4/9 of 22, hit 289, miss 382 | 0/28/1/0+4/9 of 22, hit 289, miss 382 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T71b (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (hold + oos) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T71b | 4 | 287 | 5 | 4608 / 155 | 2229 | 6.23 % | 0.11 % | +0 / -0; +0 / -0 | 22 of 22 | 39 / 0 / 0 | 16 / 0 (283 / 0) | 35.30 (26.69 + 8.61) |
| T72g | 2 | 261 | 5 | 4806 / 155 | 2065 | 5.43 % | 0.10 % | +229 / -31; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (469 / 0) | 47.35 (32.74 + 14.61) |
| T72ns | 2 | 263 | 5 | 4807 / 155 | 2064 | 5.47 % | 0.10 % | +230 / -31; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (467 / 0) | 44.36 (29.85 + 14.51) |
| T72 | 2 | 261 | 5 | 4807 / 155 | 2064 | 5.43 % | 0.10 % | +230 / -31; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (469 / 0) | 46.03 (31.52 + 14.51) |

## Changed frames T71b -> T72 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T71b had, T72 not) | new (T72 has, T71b not) |
|---|---|---|
| false | 21 | 0 |
| false2 | 0 | 0 |
| spill2 | 65 | 3 |
| major | 65 | 3 |
| miss | 249 | 42 |

## The 4 target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T71b | T72g | T72ns | T72 |
|---|---|---|---|---|---|
| twin s282 3520-3536 | 17 | 15 / 0 / 15 / 15 / 4 / 13 | 0 / 0 / 0 / 0 / 0 / 17 | 0 / 0 / 0 / 0 / 0 / 17 | 0 / 0 / 0 / 0 / 0 / 17 |
| twin s283 4849-4856 | 8 | 1 / 0 / 1 / 1 / 8 / 0 | 0 / 0 / 0 / 0 / 8 / 0 | 0 / 0 / 0 / 0 / 8 / 0 | 0 / 0 / 0 / 0 / 8 / 0 |
| sim s320 5-9 | 5 | 5 / 0 / 5 / 5 / 0 / 5 | 3 / 0 / 3 / 3 / 0 / 5 | 3 / 0 / 3 / 3 / 0 / 5 | 3 / 0 / 3 / 3 / 0 / 5 |
| sim s303 162-163 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
