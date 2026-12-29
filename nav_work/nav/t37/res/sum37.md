# T37 c3m3 wrong-lock breakdown (twin, 12 tuning recs)

tracked 18644, wrong 9241 = 49.6 % of tracked (pooled); per-rec mean AW/trk 50.4 %


## Primary class (what the lock is on)

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| near | 1211 | 13.1 | 6.5 | 46.1 | 47.0 |
| hold | 1525 | 16.5 | 8.2 | 45.1 | 46.1 |
| longchain | 1032 | 11.2 | 5.5 | 46.6 | 47.7 |
| floor_e | 682 | 7.4 | 3.7 | 47.7 | 48.6 |
| floor | 1116 | 12.1 | 6.0 | 46.4 | 47.3 |
| wall | 828 | 9.0 | 4.4 | 47.2 | 48.3 |
| object | 2742 | 29.7 | 14.7 | 40.9 | 42.0 |
| none | 105 | 1.1 | 0.6 | 49.3 | 50.1 |

## Target visibility

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| visible | 1217 | 13.2 | 6.5 | 46.0 | 47.0 |
| behind | 4032 | 43.6 | 21.6 | 35.6 | 37.1 |
| outview | 3326 | 36.0 | 17.8 | 38.6 | 39.7 |
| occluded | 388 | 4.2 | 2.1 | 48.5 | 49.3 |
| unknown | 278 | 3.0 | 1.5 | 48.8 | 49.6 |

## Lock birth route

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| chain | 5560 | 60.2 | 29.8 | 28.1 | 30.1 |
| net | 3250 | 35.2 | 17.4 | 38.9 | 39.8 |
| mem | 431 | 4.7 | 2.3 | 48.4 | 49.2 |

## How the wrong lock started

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| born_wrong | 6779 | 73.4 | 36.4 | 20.8 | 21.7 |
| slid | 2462 | 26.6 | 13.2 | 41.9 | 42.6 |

## Surface under the lock point (ray cast; all W)

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| furniture+edge | 2288 | 24.8 | 12.3 | 42.5 | 43.6 |
| floor | 2222 | 24.0 | 11.9 | 42.7 | 43.4 |
| wall | 1253 | 13.6 | 6.7 | 45.9 | 46.6 |
| floor+edge | 1015 | 11.0 | 5.4 | 46.7 | 47.6 |
| furniture | 940 | 10.2 | 5.0 | 46.9 | 47.8 |
| prop+edge | 709 | 7.7 | 3.8 | 47.6 | 48.5 |
| wall+edge | 634 | 6.9 | 3.4 | 47.8 | 48.6 |
| none+edge | 68 | 0.7 | 0.4 | 49.4 | 50.2 |
| none | 59 | 0.6 | 0.3 | 49.4 | 50.2 |
| prop | 53 | 0.6 | 0.3 | 49.4 | 50.3 |

## Net support under the lock (latest net frame)

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| no net px in box | 4267 | 46.2 | 22.9 | 34.6 | 36.0 |
| false blob, chain<23 | 2568 | 27.8 | 13.8 | 41.5 | 42.9 |
| net px in box (no false blob: target-adjacent) | 1284 | 13.9 | 6.9 | 45.8 | 47.0 |
| false blob, chain>=23 | 1122 | 12.1 | 6.0 | 46.3 | 47.5 |

## Time since the target was last visible

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| visible now | 1217 | 13.2 | 6.5 | 46.0 | 47.0 |
| <=2 s | 2099 | 22.7 | 11.3 | 43.2 | 44.1 |
| 2-5 s | 1034 | 11.2 | 5.5 | 46.6 | 47.5 |
| 5-10 s | 1016 | 11.0 | 5.4 | 46.7 | 47.7 |
| 10-30 s | 2291 | 24.8 | 12.3 | 42.5 | 43.9 |
| >30 s / never | 1584 | 17.1 | 8.5 | 44.9 | 45.8 |

## Camera turn rate at lock birth

| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |
|---|---|---|---|---|---|
| <10 deg/s | 1393 | 15.1 | 7.5 | 45.5 | 46.4 |
| 10-30 | 1178 | 12.7 | 6.3 | 46.2 | 47.2 |
| 30-60 | 1234 | 13.4 | 6.6 | 46.0 | 47.2 |
| >=60 | 5436 | 58.8 | 29.2 | 28.8 | 27.5 |

lock births (episodes) by turn rate at birth: born on target {'>=60': 117, '<10': 106, '10-30': 46, '30-60': 46}; born off target {'>=60': 379, '30-60': 60, '<10': 69, '10-30': 37}

## Primary class x visibility (% of W)

| | behind | outview | visible | occluded | unknown | all |
|---|---|---|---|---|---|---|
| object | 16.7 | 10.1 | 1.6 | 1.0 | 0.3 | 29.7 |
| hold | 8.3 | 6.3 | 1.2 | 0.5 | 0.2 | 16.5 |
| near | 0.2 | 1.8 | 8.1 | 1.1 | 2.0 | 13.1 |
| floor | 5.9 | 5.0 | 0.8 | 0.3 | 0.1 | 12.1 |
| longchain | 5.2 | 5.8 | 0.1 | 0.1 | 0.1 | 11.2 |
| wall | 4.0 | 3.7 | 0.7 | 0.4 | 0.2 | 9.0 |
| floor_e | 2.9 | 2.9 | 0.8 | 0.7 | 0.1 | 7.4 |
| none | 0.5 | 0.5 | 0.0 | 0.1 | 0.0 | 1.1 |

## Primary class x birth route (% of W)

| | chain | net | mem | all |
|---|---|---|---|---|
| object | 16.9 | 11.0 | 1.8 | 29.7 |
| hold | 11.9 | 4.2 | 0.4 | 16.5 |
| near | 9.0 | 3.6 | 0.6 | 13.1 |
| floor | 7.1 | 4.8 | 0.2 | 12.1 |
| longchain | 5.0 | 4.8 | 1.4 | 11.2 |
| wall | 5.0 | 3.9 | 0.1 | 9.0 |
| floor_e | 4.9 | 2.2 | 0.2 | 7.4 |
| none | 0.5 | 0.7 | 0.0 | 1.1 |

## Primary class x start (% of W)

| | born_wrong | slid | all |
|---|---|---|---|
| object | 25.7 | 3.9 | 29.7 |
| hold | 13.8 | 2.7 | 16.5 |
| near | 2.0 | 11.1 | 13.1 |
| floor | 9.4 | 2.7 | 12.1 |
| longchain | 9.3 | 1.8 | 11.2 |
| wall | 7.3 | 1.7 | 9.0 |
| floor_e | 4.7 | 2.7 | 7.4 |
| none | 1.1 | 0.0 | 1.1 |

## Birth route x visibility (% of W)

| | behind | outview | visible | occluded | unknown | all |
|---|---|---|---|---|---|---|
| chain | 23.6 | 23.2 | 8.5 | 2.6 | 2.3 | 60.2 |
| net | 18.3 | 11.2 | 3.7 | 1.3 | 0.7 | 35.2 |
| mem | 1.8 | 1.6 | 0.9 | 0.4 | 0.0 | 4.7 |

## Wrong segments (maximal wrong runs within one lock)

826 segments; length frames median 4, p75 10, p90 31, max 230
- segments >= 1 s: 161 (19.5 % of segments) carry 68.6 % of W
- segments >= 3 s: 53 (6.4 % of segments) carry 38.0 % of W
- segments >= 10 s: 3 (0.4 % of segments) carry 5.9 % of W
- longest 10 % of segments (83) carry 50.4 % of W
- longest 20 % of segments (165) carry 69.2 % of W
- longest 50 % of segments (413) carry 86.6 % of W
- longest 30 segments carry 26.2 % of W
- W by segment start: born_wrong 73.4 %, slid 26.6 %

longest 15 segments:

| tag | frames | n | start | route | class | vis share | turn@birth | seen at start s |
|---|---|---|---|---|---|---|---|---|
| t9f1_l_s39 | 6246-6475 | 230 | born_wrong | net | longchain | 0.00 | 92 | 23.0 |
| t9f1_l_s37 | 2560-2722 | 163 | born_wrong | chain | object | 0.00 | 0 | 21.9 |
| t9b_l_s39 | 1134-1284 | 151 | born_wrong | mem | object | 0.11 | 82 | 9.8 |
| t9f2_l_s42 | 904-1037 | 134 | born_wrong | chain | object | 0.00 | 83 | 6.2 |
| t9f12_l_s39 | 428-560 | 133 | slid | chain | longchain | 0.03 | 24 | 0.0 |
| t9f12_l_s37 | 3764-3864 | 101 | born_wrong | chain | longchain | 0.00 | 50 | 34.4 |
| t9f2_l_s39 | 7076-7157 | 82 | born_wrong | chain | floor | 0.11 | 76 | 28.3 |
| t9b_l_s42 | 6554-6629 | 76 | born_wrong | chain | object | 0.00 | 155 | 34.4 |
| t9b_l_s39 | 7074-7142 | 69 | born_wrong | chain | object | 0.14 | 78 | 22.1 |
| t9f12_l_s39 | 1310-1378 | 69 | born_wrong | chain | floor | 0.00 | 87 | 5.9 |
| t9b_l_s37 | 7122-7189 | 68 | born_wrong | net | floor_e | 0.00 | 59 | 30.8 |
| t9f1_l_s37 | 8042-8108 | 67 | born_wrong | net | object | 0.00 | 48 | 5.6 |
| t9b_l_s39 | 7550-7615 | 66 | born_wrong | chain | object | 0.12 | 66 | 0.8 |
| t9f1_l_s37 | 5442-5506 | 65 | born_wrong | chain | longchain | 0.08 | 48 | 10.2 |
| t9f12_l_s37 | 1856-1920 | 65 | born_wrong | net | hold | 0.00 | 37 | 24.2 |

## Target not visible

tracked frames while the target is NOT visible: 9058 = 48.6 % of tracked; of these wrong 8024 (88.6 %); = 86.8 % of W

## Earlier attempts: share of each c3m3 wrong class that is no longer wrong in the arm (frame-wise), + new wrong frames

| arm | near | hold | longchain | floor_e | floor | wall | object | none | all removed | new W | AW/trk pooled |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T28 s3 chain gate | 8 % (102) | 42 % (637) | 21 % (219) | 28 % (192) | 25 % (283) | 12 % (97) | 22 % (600) | 21 % (22) | 2152 (23.3 %) | 43 | 43.6 |
| T29 tof | 1 % (13) | 12 % (184) | 16 % (164) | 9 % (62) | 22 % (246) | 2 % (16) | 5 % (143) | 0 % (0) | 828 (9.0 %) | 28 | 47.3 |
| T29 nt4 noise unit | 11 % (138) | 35 % (539) | 33 % (344) | 27 % (186) | 34 % (374) | 16 % (133) | 21 % (572) | 29 % (30) | 2316 (25.1 %) | 54 | 43.3 |
| T34 tv5 static memory | 8 % (91) | 2 % (38) | 16 % (166) | 2 % (14) | 6 % (71) | 3 % (23) | 8 % (221) | 9 % (9) | 633 (6.8 %) | 238 | 48.5 |
| T30 d4 | 10 % (118) | 35 % (539) | 33 % (340) | 26 % (176) | 32 % (359) | 14 % (119) | 19 % (523) | 25 % (26) | 2200 (23.8 %) | 313 | 44.4 |

## No lock without motion evidence (frames become untracked; fk = fair keep, t36/fair36.py)

| rule | k s | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled | trk kept % |
|---|---|---|---|---|---|---|---|---|
| base c3m3 | - | 0 | 0 | 0 | 49.6 | 50.4 | 64.3 | 100 |
| lock px>0 | 0.5 | 2101 (22.7) | 1217 | 594 | 46.6 | 47.4 | 57.8 | 82.2 |
| lock px>0 | 1.0 | 1290 (14.0) | 685 | 256 | 47.7 | 48.5 | 61.5 | 89.4 |
| lock px>0 | 2.0 | 320 (3.5) | 252 | 13 | 49.4 | 50.1 | 64.1 | 96.9 |
| lock px>0 | 3.0 | 12 (0.1) | 67 | 0 | 49.7 | 50.5 | 64.3 | 99.6 |
| lock px>0 | 5.0 | 0 (0.0) | 0 | 0 | 49.6 | 50.4 | 64.3 | 100.0 |
| lock px>=30 | 0.5 | 2271 (24.6) | 1361 | 653 | 46.4 | 47.1 | 57.1 | 80.5 |
| lock px>=30 | 1.0 | 1415 (15.3) | 746 | 281 | 47.5 | 48.2 | 61.2 | 88.4 |
| lock px>=30 | 2.0 | 353 (3.8) | 260 | 13 | 49.3 | 50.1 | 64.1 | 96.7 |
| lock px>=30 | 3.0 | 14 (0.2) | 75 | 0 | 49.7 | 50.6 | 64.3 | 99.5 |
| lock px>=30 | 5.0 | 0 (0.0) | 0 | 0 | 49.6 | 50.4 | 64.3 | 100.0 |
| any blob in frame | 0.5 | 761 (8.2) | 593 | 288 | 49.0 | 49.8 | 61.1 | 92.7 |
| any blob in frame | 1.0 | 456 (4.9) | 305 | 114 | 49.1 | 49.9 | 63.0 | 95.9 |
| any blob in frame | 2.0 | 94 (1.0) | 95 | 9 | 49.6 | 50.4 | 64.2 | 99.0 |
| any blob in frame | 3.0 | 6 (0.1) | 19 | 0 | 49.6 | 50.4 | 64.3 | 99.9 |
| any blob in frame | 5.0 | 0 (0.0) | 0 | 0 | 49.6 | 50.4 | 64.3 | 100.0 |

## Extra: combined oracles and simple gates (frames dropped become untracked)

| removed | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled | trk kept % |
|---|---|---|---|---|---|---|---|
| oracle: all W while target not visible | 8024 (86.8) | 0 | 0 | 11.5 | 12.8 | 64.3 | 57.0 |
| oracle: all tracking while target not visible (W and on) | 8024 (86.8) | 1034 | 0 | 12.7 | 14.0 | 64.3 | 51.4 |
| oracle: all W while target behind/out of view | 7358 (79.6) | 0 | 0 | 16.7 | 17.9 | 64.3 | 60.5 |
| oracle: born-wrong W | 6779 (73.4) | 0 | 0 | 20.8 | 21.7 | 64.3 | 63.6 |
| oracle: slid W | 2462 (26.6) | 0 | 0 | 41.9 | 42.6 | 64.3 | 86.8 |
| oracle: chain-route W | 5560 (60.2) | 0 | 0 | 28.1 | 30.1 | 64.3 | 70.2 |
| oracle: hold W | 1677 (18.1) | 0 | 0 | 44.6 | 45.7 | 64.3 | 91.0 |
| oracle: W segments >= 1 s | 6336 (68.6) | 0 | 0 | 23.6 | 25.3 | 64.3 | 66.0 |
| gate: episodes born at turn >= 30 deg/s (whole lock dropped) | 6670 (72.2) | 3496 | 2097 | 30.3 | 27.9 | 41.4 | 45.5 |
| gate: episodes born at turn >= 60 deg/s (whole lock dropped) | 5436 (58.8) | 1863 | 1136 | 33.5 | 32.2 | 51.9 | 60.9 |
| gate: episodes born at turn >= 90 deg/s (whole lock dropped) | 2029 (22.0) | 836 | 487 | 45.7 | 46.5 | 59.0 | 84.6 |
| gate: episodes born at turn >= 120 deg/s (whole lock dropped) | 323 (3.5) | 78 | 46 | 48.9 | 49.8 | 63.8 | 97.8 |
| gate: chain-route episodes born at turn >= 60 deg/s | 3231 (35.0) | 1144 | 714 | 42.1 | 43.2 | 56.5 | 76.5 |
| gate: any tracked frame while turn >= 60 deg/s | 4207 (45.5) | 2041 | 1167 | 40.6 | 41.7 | 51.5 | 66.5 |
| gate: chain-route episodes born at turn >= 90 deg/s | 1040 (11.3) | 446 | 255 | 47.8 | 48.9 | 61.5 | 92.0 |
| gate: any tracked frame while turn >= 90 deg/s | 1739 (18.8) | 624 | 313 | 46.1 | 47.1 | 60.9 | 87.3 |
| gate: hold rows after the camera turned > 22.5 deg since the hold began | 719 (7.8) | 358 | 129 | 48.5 | 49.3 | 62.9 | 94.2 |

## Extra: hold rows

hold rows: wrong 1677, on target 911 (fk-on 442); wrong hold rows by visibility: {'visible': 171, 'behind': 765, 'outview': 593, 'occluded': 78, 'unknown': 70}

## Extra: net evidence on wrong frames

- W, target not visible: 8024 frames; net px in lock box 55 %; any raw blob in frame 75 %; camera turn now median 49 deg/s, >=60: 46 %
- W, target visible: 1217 frames; net px in lock box 45 %; any raw blob in frame 84 %; camera turn now median 51 deg/s, >=60: 45 %
- on target: 9403 frames; net px in lock box 70 %; any raw blob in frame 82 %; camera turn now median 20 deg/s, >=60: 22 %

## World-static lock check, pose real (window 10 frames)

- world-direction rate wr deg/s: on-target median 7.6 (target moving 9.4, still 3.0), wrong median 2.0; AUC on>wrong 0.66 (moving target only 0.72); defined on 7003/9403 on, 5760/9241 wrong
- foot speed fs m/s: on median 0.52, wrong median 0.15; AUC 0.71; defined 5301 on, 3039 wrong

| gate: drop when wr < A deg/s and (fs < B m/s or fs unknown) | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled |
|---|---|---|---|---|---|---|
| A 2 B 0.05 | 2102 (22.7) | 991 | 389 | 45.9 | 47.2 | 60.0 |
| A 3 B 0.08 | 2509 (27.2) | 1199 | 509 | 45.1 | 46.5 | 58.7 |
| A 5 B 0.1 | 2914 (31.5) | 1439 | 650 | 44.3 | 45.8 | 57.2 |
| A 8 B 0.15 | 3369 (36.5) | 1796 | 857 | 43.6 | 45.2 | 54.9 |

## World-static lock check, pose truth (window 10 frames)

- world-direction rate wr deg/s: on-target median 7.7 (target moving 9.4, still 3.1), wrong median 2.1; AUC on>wrong 0.66 (moving target only 0.72); defined on 7003/9403 on, 5760/9241 wrong
- foot speed fs m/s: on median 0.51, wrong median 0.13; AUC 0.72; defined 5309 on, 3038 wrong

| gate: drop when wr < A deg/s and (fs < B m/s or fs unknown) | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled |
|---|---|---|---|---|---|---|
| A 2 B 0.05 | 2221 (24.0) | 1072 | 427 | 45.7 | 47.1 | 59.6 |
| A 3 B 0.08 | 2654 (28.7) | 1324 | 580 | 44.9 | 46.3 | 57.9 |
| A 5 B 0.1 | 3035 (32.8) | 1562 | 713 | 44.2 | 45.8 | 56.5 |
| A 8 B 0.15 | 3469 (37.5) | 1873 | 899 | 43.4 | 45.0 | 54.5 |

## Target-absent false-lock rate

all frames 123474; target not visible 103373 (84 % of all frames); wrong while not visible 8024 = 7.8 % of target-absent frames. On-target frames 9403. For AW/trk < 5 % at the same on frames W must be < 495 (now 9241): about 19x fewer wrong frames.

## Confirmation delay (first D s of every lock unreported), alone / with nt4 removal

| rule | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled |
|---|---|---|---|---|---|---|
| D 0.0 s +nt4 | 2316 (25.1) | 0 | 0 | 42.4 | 43.2 | 64.3 |
| D 0.33 s alone | 2728 (29.5) | 1639 | 668 | 45.6 | 47.2 | 57.0 |
| D 0.33 s +nt4 | 4515 (48.9) | 1639 | 668 | 37.8 | 39.0 | 57.0 |
| D 0.67 s alone | 3783 (40.9) | 2717 | 1295 | 44.9 | 47.0 | 50.1 |
| D 0.67 s +nt4 | 5238 (56.7) | 2717 | 1295 | 37.4 | 38.9 | 50.1 |
| D 1.0 s alone | 4428 (47.9) | 3415 | 1798 | 44.6 | 46.9 | 44.6 |
| D 1.0 s +nt4 | 5673 (61.4) | 3415 | 1798 | 37.3 | 39.0 | 44.6 |
| D 2.0 s alone | 6148 (66.5) | 5333 | 3208 | 43.2 | 46.6 | 29.2 |
| D 2.0 s +nt4 | 6876 (74.4) | 5333 | 3208 | 36.8 | 39.3 | 29.2 |

## Deferred birth during fast turns (lock not reported until the turn settles)

| X / Y deg/s | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled |
|---|---|---|---|---|---|---|
| 60 / 30 | 3551 (38.4) | 1083 | 552 | 40.6 | 41.6 | 58.2 |
| 60 / 15 | 3889 (42.1) | 1263 | 701 | 39.7 | 40.6 | 56.6 |
| 90 / 30 | 1425 (15.4) | 464 | 201 | 46.6 | 47.7 | 62.1 |
| 45 / 20 | 4029 (43.6) | 1531 | 858 | 39.8 | 40.8 | 54.9 |

## Union nt4 + world-static (A3/B0.08) + deferred birth 60/30 (rough upper estimate for a combined score)

W removed 6501 (70.3 %), on removed 2317, fk-on removed 1101; AW/trk pooled 27.9 rec-mean 28.4; fk 52.2 (base 64.3)
