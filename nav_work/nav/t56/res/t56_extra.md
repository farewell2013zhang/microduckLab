# T56 extra (x56.py)

## (1) core error models (normal sample, every 30th frame of s217+s218)

| model | params | median 3 sigma (normal) | outlier rate en > 3 sigma (normal) | median 3 sigma / outlier rate s217 3944-3955 | s270 5746-5756 | PEER s276 |
|---|---|---|---|---|---|---|
| A core: a, b FM | 0.080, 0.230 | 2.40 | 0.0365 | 12.49 / 0.0456 | 2.65 / 0.0877 | 1.92 / 0.0051 |
| E core: a, b rot(deg over lag) [sensor] | 0.120, 0.145 | 2.81 | 0.0407 | 6.83 / 0.0845 | 2.21 / 0.0982 | 2.69 / 0.0033 |
| G core: a, b rot, c |mdl| [prediction only] | 0.102, 0.150, 0.260 | 2.76 | 0.0452 | 6.71 / 0.0904 | 2.19 / 0.1026 | 2.72 / 0.0036 |
| C core: a, b FM, c rot | 0.061, 0.170, 0.080 | 2.76 | 0.0326 | 10.34 / 0.0489 | 2.56 / 0.0890 | 2.35 / 0.0034 |

normal: T53n 3 x 0.25 = 0.75 FM: a static-scene-free mover is flaggable only where |D - mdl| > 0.75 FM; share of entries with |D0| > 0.75 FM (normal-dominant flow): 0.344; outliers |en| > 2 px: 0.1025, > 5 px: 0.0371

s217 3944-3955: T53n 3 x 0.25 = 0.75 FM: a static-scene-free mover is flaggable only where |D - mdl| > 0.75 FM; share of entries with |D0| > 0.75 FM (normal-dominant flow): 0.161; outliers |en| > 2 px: 0.1744, > 5 px: 0.1124

s270: T53n 3 x 0.25 = 0.75 FM: a static-scene-free mover is flaggable only where |D - mdl| > 0.75 FM; share of entries with |D0| > 0.75 FM (normal-dominant flow): 0.384; outliers |en| > 2 px: 0.1467, > 5 px: 0.0712

PEER: T53n 3 x 0.25 = 0.75 FM: a static-scene-free mover is flaggable only where |D - mdl| > 0.75 FM; share of entries with |D0| > 0.75 FM (normal-dominant flow): 0.296; outliers |en| > 2 px: 0.0099, > 5 px: 0.0011

## (2) occlusion order, all lags of a pair combined (optimistic: lags treated as independent)

| set | pairs with >= 3 usable lags | sigma (emp, normal) | decided correct at z > 3 | decided wrong at z < -3 | correct at z > 5 | wrong at z < -5 |
|---|---|---|---|---|---|---|
| normal | 113565 | 0.46 | 0.256 | 0.038 | 0.151 | 0.018 |
| PEER s276 | 25607 | 0.46 | 0.011 | 0.004 | 0.000 | 0.000 |
| s217 3944-3955 | 2006 | 0.46 | 0.202 | 0.060 | 0.076 | 0.020 |
| s233 2357-2368 | 3104 | 0.46 | 0.195 | 0.012 | 0.058 | 0.004 |
| s270 5746-5756 | 2011 | 0.46 | 0.519 | 0.109 | 0.377 | 0.092 |
