# T64 final (untuned) main table

Cells: false / major spill / minor spill / own shadow-reflection osh (mirror mir) + refl59 frames / segments found of N, hit frames
(twin + sim hit frames from the FRJ dumps; yard hit = visible-moving animal frames hit).

| set | NEW | T61e_C12_S3+S4 | T64_C12_S3+S4 | T64b_C12_S3+S4 |
|---|---|---|---|---|
| twin s282+s283 (unseen) | 1/63/0/0(0)+0/21 of 55, hit 216 | 1/76/0/0(0)+0/25 of 55, hit 282 | 40/135/3/0(0)+7/30 of 55, hit 413 | 40/132/3/0(0)+2/30 of 55, hit 412 |
| sim seq | 0/0/0/0(0)+102/4 of 15, hit 222 | 1/6/0/4(3)+184/14 of 15, hit 686 | 10/31/0/20(19)+364/15 of 15, hit 999 | 5/27/0/15(14)+357/15 of 15, hit 1003 |
| sim held | 0/0/0/0(0)+151/6 of 18, hit 447 | 1/8/0/9(0)+256/18 of 18, hit 848 | 1/49/0/9(0)+411/18 of 18, hit 1164 | 1/47/0/9(0)+410/18 of 18, hit 1165 |
| sim real (nodev) | 0/139/4/0(0)+0/18 of 19, hit 1052 | 0/143/4/0(0)+1/19 of 19, hit 1128 | 14/310/5/0(0)+20/19 of 19, hit 1551 | 16/303/5/0(0)+26/19 of 19, hit 1507 |
| sim photo_old | 0/0/0/0(0)+0/9 of 27, hit 171 | 0/5/0/0(0)+0/15 of 27, hit 243 | 0/36/0/1(0)+0/16 of 27, hit 412 | 0/32/0/1(0)+0/16 of 27, hit 413 |
| sim photo_gen | 1/8/0/0(0)+0/5 of 22, hit 126 | 2/23/0/0(0)+0/9 of 22, hit 225 | 16/68/0/0(0)+2/10 of 22, hit 307 | 16/89/0/0(0)+0/10 of 22, hit 311 |
| yard y61 (visits of 16) | 0/0/0/0+0/0 of 77, hit 0, visits 0 | 0/0/0/0+0/22 of 77, hit 114, visits 12 | 12/0/0/0+0/23 of 77, hit 126, visits 12 | 6/2/0/0+0/23 of 77, hit 126, visits 12 |

## Pooled (twin s282+s283 + sim 5 domains + yard y61)

| variant | false | major spill | minor spill | own shadow/refl (osh) | segments of 233 | yard visits of 16 | hit frames | major spill rate (major / hit, twin+sim) |
|---|---|---|---|---|---|---|---|---|
| NEW | 2 | 210 | 4 | 0 | 63 of 233 | 0 | 2234 (twin+sim 2234, yard 0) | 210/2234 = 9.4 % |
| T61e_C12_S3+S4 | 5 | 261 | 4 | 13 | 122 of 233 | 12 | 3526 (twin+sim 3412, yard 114) | 261/3412 = 7.6 % |
| T64_C12_S3+S4 | 93 | 629 | 8 | 30 | 131 of 233 | 12 | 4972 (twin+sim 4846, yard 126) | 629/4846 = 13.0 % |
| T64b_C12_S3+S4 | 84 | 632 | 8 | 25 | 131 of 233 | 12 | 4937 (twin+sim 4811, yard 126) | 632/4811 = 13.1 % |

Frames hit by T64_C12_S3+S4 but not by T61e (new) / by T61e but not by T64_C12_S3+S4 (lost), twin + sim: twin s282+s283 (unseen) +131 -0, sim seq +313 -0, sim held +316 -0, sim real (nodev) +423 -0, sim photo_old +169 -0, sim photo_gen +82 -0
total +1434 -0

Frames hit by T64b_C12_S3+S4 but not by T61e (new) / by T61e but not by T64b_C12_S3+S4 (lost), twin + sim: twin s282+s283 (unseen) +130 -0, sim seq +317 -0, sim held +317 -0, sim real (nodev) +379 -0, sim photo_old +170 -0, sim photo_gen +86 -0
total +1399 -0

## Held regions (T64 only, every chunk frame, not only scored frames)

| set | held regions | on target | on a moving target | WRONG (off target) | frames with a wrong held region |
|---|---|---|---|---|---|
| T64 sim | 3631 | 3128 | 2819 | 484 | 440 |
| T64 twin | 364 | 331 | 190 | 33 | 33 |
| T64 yard | 62 | 44 | 44 | 0 | 0 |
| T64b sim | 3566 | 3069 | 2772 | 478 | 434 |
| T64b twin | 356 | 323 | 193 | 33 | 33 |
| T64b yard | 61 | 46 | 46 | 0 | 0 |
