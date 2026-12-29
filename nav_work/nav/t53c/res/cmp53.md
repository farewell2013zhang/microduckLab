# T53 vs T47 vs T51 on t53 inputs (t53/runs + t53/seg, scorer = T51 post51 rules)

## tune

| metric | T47 | T51 | T53 |
|---|---|---|---|
| false-free windows | 340/340 (100.0 %) | 338/340 (99.4 %) | 340/340 (100.0 %) |
| leak-free frames | 3937/3950 (99.7 %) | 3918/3950 (99.2 %) | 3940/3950 (99.7 %) |
| spill events / blob-frames | 3 / 17 | 3 / 32 | 4 / 10 |
| segments found | 13/48 (27.1 %) | 26/48 (54.2 %) | 26/48 (54.2 %) |
| end <= 2 missed | 9/13 (69.2 %) | 16/26 (61.5 %) | 20/26 (76.9 %) |
| no middle miss | 13/13 (100.0 %) | 25/26 (96.2 %) | 26/26 (100.0 %) |
| IoU median | 0.792 | 0.822 | 0.840 |
| scored frames with false | 0 | 16 | 0 |
| scored frames with spill | 13 | 32 | 10 |
| scored frames with miss | 480 | 338 | 330 |

## held

| metric | T47 | T51 | T53 |
|---|---|---|---|
| false-free windows | 97/97 (100.0 %) | 97/97 (100.0 %) | 97/97 (100.0 %) |
| leak-free frames | 2094/2097 (99.9 %) | 2065/2097 (98.5 %) | 2060/2097 (98.2 %) |
| spill events / blob-frames | 1 / 3 | 6 / 35 | 8 / 44 |
| segments found | 23/56 (41.1 %) | 40/56 (71.4 %) | 45/56 (80.4 %) |
| end <= 2 missed | 18/23 (78.3 %) | 30/40 (75.0 %) | 37/45 (82.2 %) |
| no middle miss | 23/23 (100.0 %) | 38/40 (95.0 %) | 45/45 (100.0 %) |
| IoU median | 0.693 | 0.820 | 0.854 |
| scored frames with false | 0 | 1 | 5 |
| scored frames with spill | 3 | 32 | 37 |
| scored frames with miss | 697 | 519 | 360 |

