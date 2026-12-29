# T53p vs T47 / T53n (design 055 §99). false > spill > miss. seen s233 and clean54 used once, frozen.

## tune (s217 s218)

| metric | T47 | T53n | T53p |
|---|---|---|---|
| false-free windows | 340/340 (100.0 %) | 340/340 (100.0 %) | 340/340 (100.0 %) |
| leak-free frames | 3937/3950 (99.7 %) | 3945/3950 (99.9 %) | 3948/3950 (99.9 %) |
| spill events / blob-frames | 3 / 17 | 2 / 5 | 2 / 2 |
| segments found | 13/48 (27.1 %) | 25/48 (52.1 %) | 25/48 (52.1 %) |
| end <= 2 missed | 9/13 (69.2 %) | 17/25 (68.0 %) | 17/25 (68.0 %) |
| no middle miss | 13/13 (100.0 %) | 25/25 (100.0 %) | 25/25 (100.0 %) |
| IoU median | 0.792 | 0.829 | 0.821 |
| scored frames with false | 0 | 0 | 0 |
| scored frames with spill | 13 | 5 | 2 |
| scored frames with miss | 480 | 357 | 357 |
| ms/frame (chunk min-max) | - | 623-964 | 638-1142 |

## seen s233

| metric | T47 | T53n | T53p |
|---|---|---|---|
| false-free windows | 97/97 (100.0 %) | 97/97 (100.0 %) | 97/97 (100.0 %) |
| leak-free frames | 2094/2097 (99.9 %) | 2065/2097 (98.5 %) | 2089/2097 (99.6 %) |
| spill events / blob-frames | 1 / 3 | 7 / 39 | 3 / 11 |
| segments found | 23/56 (41.1 %) | 44/56 (78.6 %) | 44/56 (78.6 %) |
| end <= 2 missed | 18/23 (78.3 %) | 35/44 (79.5 %) | 35/44 (79.5 %) |
| no middle miss | 23/23 (100.0 %) | 44/44 (100.0 %) | 44/44 (100.0 %) |
| IoU median | 0.693 | 0.857 | 0.861 |
| scored frames with false | 0 | 0 | 0 |
| scored frames with spill | 3 | 32 | 8 |
| scored frames with miss | 697 | 393 | 393 |
| ms/frame (chunk min-max) | - | 703-1090 | 754-1280 |

## clean54 overall (s270 s271 s272 s275 s276)

| metric | T47 | T53n | T53p |
|---|---|---|---|
| false-free windows | 735/735 (100.0 %) | 735/735 (100.0 %) | 735/735 (100.0 %) |
| leak-free frames | 8141/8154 (99.8 %) | 8125/8154 (99.6 %) | 8129/8154 (99.7 %) |
| spill events / blob-frames | 3 / 13 | 14 / 30 | 10 / 28 |
| segments found | 9/69 (13.0 %) | 31/69 (44.9 %) | 31/69 (44.9 %) |
| end <= 2 missed | 8/9 (88.9 %) | 26/31 (83.9 %) | 26/31 (83.9 %) |
| no middle miss | 9/9 (100.0 %) | 31/31 (100.0 %) | 31/31 (100.0 %) |
| IoU median | 0.923 | 0.878 | 0.866 |
| scored frames with false | 0 | 0 | 0 |
| scored frames with spill | 13 | 29 | 25 |
| scored frames with miss | 882 | 584 | 579 |
| ms/frame (chunk min-max) | 493-712 | 662-1178 | 655-1200 |

## clean54 normal (s270 s271 s272)

| metric | T47 | T53n | T53p |
|---|---|---|---|
| false-free windows | 536/536 (100.0 %) | 536/536 (100.0 %) | 536/536 (100.0 %) |
| leak-free frames | 6192/6196 (99.9 %) | 6167/6196 (99.5 %) | 6171/6196 (99.6 %) |
| spill events / blob-frames | 2 / 4 | 14 / 30 | 10 / 28 |
| segments found | 7/61 (11.5 %) | 30/61 (49.2 %) | 30/61 (49.2 %) |
| end <= 2 missed | 7/7 (100.0 %) | 25/30 (83.3 %) | 25/30 (83.3 %) |
| no middle miss | 7/7 (100.0 %) | 30/30 (100.0 %) | 30/30 (100.0 %) |
| IoU median | 0.939 | 0.883 | 0.872 |
| scored frames with false | 0 | 0 | 0 |
| scored frames with spill | 4 | 29 | 25 |
| scored frames with miss | 812 | 503 | 498 |
| ms/frame (chunk min-max) | 553-712 | 771-1178 | 764-1200 |

## clean54 STILL (s275)

| metric | T47 | T53n | T53p |
|---|---|---|---|
| false-free windows | 100/100 (100.0 %) | 100/100 (100.0 %) | 100/100 (100.0 %) |
| leak-free frames | 954/954 (100.0 %) | 954/954 (100.0 %) | 954/954 (100.0 %) |
| spill events / blob-frames | 0 / 0 | 0 / 0 | 0 / 0 |
| segments found | 0/2 (0.0 %) | 0/2 (0.0 %) | 0/2 (0.0 %) |
| end <= 2 missed | 0/0 (0.0 %) | 0/0 (0.0 %) | 0/0 (0.0 %) |
| no middle miss | 0/0 (0.0 %) | 0/0 (0.0 %) | 0/0 (0.0 %) |
| IoU median | - | - | - |
| scored frames with false | 0 | 0 | 0 |
| scored frames with spill | 0 | 0 | 0 |
| scored frames with miss | 26 | 26 | 26 |
| ms/frame (chunk min-max) | 597-618 | 809-873 | 812-866 |

## clean54 PEER (s276)

| metric | T47 | T53n | T53p |
|---|---|---|---|
| false-free windows | 99/99 (100.0 %) | 99/99 (100.0 %) | 99/99 (100.0 %) |
| leak-free frames | 995/1004 (99.1 %) | 1004/1004 (100.0 %) | 1004/1004 (100.0 %) |
| spill events / blob-frames | 1 / 9 | 0 / 0 | 0 / 0 |
| segments found | 2/6 (33.3 %) | 1/6 (16.7 %) | 1/6 (16.7 %) |
| end <= 2 missed | 1/2 (50.0 %) | 1/1 (100.0 %) | 1/1 (100.0 %) |
| no middle miss | 2/2 (100.0 %) | 1/1 (100.0 %) | 1/1 (100.0 %) |
| IoU median | 0.895 | 0.743 | 0.743 |
| scored frames with false | 0 | 0 | 0 |
| scored frames with spill | 9 | 0 | 0 |
| scored frames with miss | 44 | 55 | 55 |
| ms/frame (chunk min-max) | 493-615 | 662-899 | 655-880 |

