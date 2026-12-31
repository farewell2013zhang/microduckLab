# T72 final (untuned) main table: T72, T72ns, T73r1 (candidate T73r1 vs T72)

Sets: twin s282+s283, sim 5 domains (64 clips, real without the 2 dev clips), yard y61 (8 clips). No set here was used for tuning.

## Primary: exclusive per-region columns (user rule: a wrong region touching the mover = spill2, not touching = false2; miss counted on its own)

| variant | false2 win | false2_all | spill2 win | spill2_all | miss (win) | old false win | false_all (old) |
|---|---|---|---|---|---|---|---|
| T72 | 2 | 2 | 302 | 453 | 2064 | 2 | 5 |
| T72ns | 2 | 2 | 309 | 463 | 2064 | 2 | 5 |
| T73r1 | 2 | 2 | 311 | 471 | 2064 | 2 | 5 |

Exclusive false_all = false2_all.

## Per set (windowed): false / major spill / minor spill / osh+refl / segments, hit, miss

| set | T72 | T72ns | T73r1 |
|---|---|---|---|
| twin s282+s283 | 0/70/0/0+3/27 of 55, hit 346, miss 417 | 0/70/0/0+5/27 of 55, hit 346, miss 417 | 0/71/0/0+5/27 of 55, hit 346, miss 417 |
| sim seq | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/6/0/4+205/15 of 15, hit 1012, miss 17 | 1/7/0/4+205/15 of 15, hit 1012, miss 17 |
| sim held | 1/14/0/9+242/18 of 18, hit 1171, miss 51 | 1/14/0/9+244/18 of 18, hit 1171, miss 51 | 1/16/0/9+257/18 of 18, hit 1171, miss 51 |
| sim real (nodev) | 0/136/4/0+1/19 of 19, hit 1606, miss 102 | 0/137/4/0+1/19 of 19, hit 1606, miss 102 | 0/138/4/0+1/19 of 19, hit 1606, miss 102 |
| sim photo_old | 0/7/0/0+0/16 of 27, hit 383, miss 413 | 0/7/0/0+0/16 of 27, hit 383, miss 413 | 0/9/0/0+2/16 of 27, hit 383, miss 413 |
| sim photo_gen | 0/28/1/0+4/9 of 22, hit 289, miss 382 | 0/29/1/0+4/9 of 22, hit 289, miss 382 | 0/29/1/0+5/9 of 22, hit 289, miss 382 |
| yard y61 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 | 0/0/0/0+0/24 of 77, hit 155, miss 682, visits 12 |

## Pooled (windowed)

| variant | false | major | minor | hits (twin+sim / yard) | miss | major rate | minor rate | hits +new / -lost vs T72 (twin+sim; yard) | bird y61c 170-206 | wrong held sim/twin/yard | re-acq right / wrong (chain regions on / wrong) | ms/frame (hold + oos) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T72 | 2 | 261 | 5 | 4807 / 155 | 2064 | 5.43 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (469 / 0) | 46.03 (31.52 + 14.51) |
| T72ns | 2 | 263 | 5 | 4807 / 155 | 2064 | 5.47 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 21 / 0 (467 / 0) | 46.59 (32.08 + 14.51) |
| T73r1 | 2 | 270 | 5 | 4807 / 155 | 2064 | 5.62 % | 0.10 % | +0 / -0; +0 / -0 | 22 of 22 | 38 / 0 / 0 | 0 / 0 (467 / 0) | 95.32 (80.81 + 14.51) |

## Changed frames T72 -> T73r1 over ALL chunk frames (per frame error kinds; a frame can have several)

| kind | fixed (T72 had, T73r1 not) | new (T73r1 has, T72 not) |
|---|---|---|
| false | 0 | 0 |
| false2 | 0 | 0 |
| spill2 | 5 | 23 |
| major | 5 | 23 |
| miss | 0 | 0 |

## The 4 target clips (frames with each kind, ALL chunk frames): false / false2 / spill2 / major / miss / hit

| clip | frames | T72 | T72ns | T73r1 |
|---|---|---|---|---|
| twin s282 3520-3536 | 17 | 0 / 0 / 0 / 0 / 0 / 17 | 0 / 0 / 0 / 0 / 0 / 17 | 0 / 0 / 0 / 0 / 0 / 17 |
| twin s283 4849-4856 | 8 | 0 / 0 / 0 / 0 / 8 / 0 | 0 / 0 / 0 / 0 / 8 / 0 | 0 / 0 / 0 / 0 / 8 / 0 |
| sim s320 5-9 | 5 | 3 / 0 / 3 / 3 / 0 / 5 | 3 / 0 / 3 / 3 / 0 / 5 | 3 / 0 / 3 / 3 / 0 / 5 |
| sim s303 162-163 | 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 / 0 / 2 |
