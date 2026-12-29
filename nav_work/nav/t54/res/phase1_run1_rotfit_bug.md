# T54 phase 1: static depth memory vs TRUE depth (met54.py)

Static textured px (tested px of the detector), mover excluded. Band = true depth. err = |rho_mem - rho_true| 1/m (median / p90; edge-tol = best of 3x3 truth). hit = true rho inside the stored interval [lo, hi]. tol = accepted static displacement half width (half px, median over lags): T53n (free gain, neighbour rule) vs memory, on known px; T53n(all) = T53n on all px of the band.

| group | band m | px | coverage | err med | err p90 | err edge-tol med/p90 | rel err med | hit | tol T53n (known) | tol mem (known) | tol T53n (all) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | 0-0.6 | 3812328 | 0.051 | 2.091 | 3.532 | 2.062/3.498 | 0.63 | 0.083 | 6.9 | 6.3 | 5.2 |
| normal | 0.6-1.5 | 1727398 | 0.123 | 0.920 | 1.472 | 0.874/1.435 | 0.97 | 0.020 | 3.4 | 3.0 | 3.8 |
| normal | 1.5-3.0 | 1272945 | 0.297 | 0.497 | 0.621 | 0.481/0.600 | 1.12 | 0.006 | 2.6 | 2.4 | 3.0 |
| normal | 3.0-inf | 297491 | 0.263 | 0.256 | 0.317 | 0.253/0.314 | 1.15 | 0.017 | 4.0 | 3.5 | 3.8 |
| PEER | 0-0.6 | 590723 | 0.000 | - | - | -/- | - | nan | - | - | 3.7 |
| PEER | 0.6-1.5 | 1443130 | 0.456 | 0.803 | 1.066 | 0.781/1.045 | 0.84 | 0.000 | 2.4 | 2.3 | 2.5 |
| PEER | 1.5-3.0 | 420262 | 0.574 | 0.598 | 0.649 | 0.584/0.628 | 1.35 | 0.000 | 2.3 | 2.2 | 2.4 |
| PEER | 3.0-inf | 32 | 0.312 | - | - | -/- | - | 0.000 | 2.0 | 2.0 | 2.0 |
| STILL | 0-0.6 | 789985 | 0.000 | - | - | -/- | - | nan | - | - | 2.1 |
| STILL | 0.6-1.5 | 725160 | 0.000 | 1.323 | 1.339 | 1.303/1.319 | 1.39 | 0.000 | 2.2 | 2.0 | 2.2 |
| STILL | 1.5-3.0 | 0 | 0.000 | - | - | -/- | - | nan | - | - | - |
| STILL | 3.0-inf | 0 | 0.000 | - | - | -/- | - | nan | - | - | - |

rel err med = err x band mid depth (approx. relative depth error).

| group | occl. edge recall (all truth edges) | recall (truth edges in known area) | precision | memory px on a MOVING mover / mover tex px |
|---|---|---|---|---|
| normal | 0.001 (354167) | 0.004 (64045) | 0.033 (8573) | 2238 / 46663 |
| PEER | 0.000 (31598) | 0.000 (1282) | 0.000 (0) | 180 / 1097 |
| STILL | 0.000 (689) | 0.000 (0) | 0.000 (0) | 0 / 994 |

## Coverage over time (known fraction of static tex px, mean per time bin)

| group | 0-60 s | 60-150 s | 150-300 s | 300-450 s | 450+ s |
|---|---|---|---|---|---|
| normal | 0.039 (mean 0.066) | 0.116 (mean 0.126) | 0.128 (mean 0.173) | 0.098 (mean 0.139) | 0.041 (mean 0.109) |
| PEER | 0.339 (mean 0.326) | 0.370 (mean 0.378) | 0.365 (mean 0.364) | 0.375 (mean 0.366) | 0.381 (mean 0.377) |
| STILL | 0.000 (mean 0.002) | 0.000 (mean 0.000) | 0.000 (mean 0.000) | 0.000 (mean 0.000) | 0.000 (mean 0.000) |

## Failure windows (gate): box = truth mover px (tex, dil 2); ring = static tex px 2-15 px around it

| window | frames | box px | box known | box tol T53n | box tol mem (known) | box con T53n | box con mem | ring px | ring known | ring tol T53n | ring tol mem (known) | ring con T53n | ring con mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s217 3944-3955 | 12 | 22845 | 0.00 | - | - | 0.180 | 0.180 | 10778 | 0.00 | 16.0 | 3.0 | 0.274 | 0.273 |
| s233 2357-2368 | 12 | 12337 | 0.01 | 6.1 | 3.4 | 0.241 | 0.241 | 10335 | 0.10 | 2.3 | 2.0 | 0.047 | 0.047 |
| s270 5746-5756 (diag only) | 11 | 11283 | 0.05 | 6.2 | 5.3 | 0.293 | 0.292 | 5960 | 0.02 | 6.4 | 4.3 | 0.043 | 0.043 |
