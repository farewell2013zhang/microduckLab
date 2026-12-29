# T54 phase 1: static depth memory vs TRUE depth (met54.py)

Static textured px (tested px of the detector), mover excluded. Band = true depth. err = |rho_mem - rho_true| 1/m (median / p90; edge-tol = best of 3x3 truth). hit = true rho inside the stored interval [lo, hi]. tol = accepted static displacement half width (half px, median over lags): T53n (free gain, neighbour rule) vs memory, on known px; T53n(all) = T53n on all px of the band.

| group | band m | px | coverage | err med | err p90 | err edge-tol med/p90 | rel err med | hit | tol T53n (known) | tol mem (known) | tol T53n (all) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| normal | 0-0.6 | 3812328 | 0.205 | 0.293 | 0.830 | 0.268/0.803 | 0.09 | 0.740 | 8.1 | 10.7 | 5.2 |
| normal | 0.6-1.5 | 1727398 | 0.073 | 0.121 | 0.436 | 0.084/0.340 | 0.13 | 0.738 | 5.1 | 8.1 | 3.8 |
| normal | 1.5-3.0 | 1272945 | 0.014 | 0.382 | 2.321 | 0.271/1.818 | 0.86 | 0.242 | 3.7 | 6.8 | 3.0 |
| normal | 3.0-inf | 297491 | 0.046 | 0.215 | 0.292 | 0.210/0.282 | 0.97 | 0.033 | 4.8 | 6.6 | 3.8 |
| PEER | 0-0.6 | 590723 | 0.350 | 0.212 | 0.497 | 0.191/0.477 | 0.06 | 0.884 | 3.6 | 5.4 | 3.7 |
| PEER | 0.6-1.5 | 1443130 | 0.093 | 0.159 | 0.706 | 0.139/0.695 | 0.17 | 0.387 | 2.8 | 4.9 | 2.5 |
| PEER | 1.5-3.0 | 420262 | 0.075 | 0.986 | 1.328 | 0.925/1.263 | 2.22 | 0.001 | 2.8 | 5.1 | 2.4 |
| PEER | 3.0-inf | 32 | 0.000 | - | - | -/- | - | nan | - | - | 2.0 |
| STILL | 0-0.6 | 789985 | 0.000 | 0.357 | 0.577 | 0.338/0.557 | 0.11 | 0.602 | 2.4 | 4.3 | 2.1 |
| STILL | 0.6-1.5 | 725160 | 0.000 | - | - | -/- | - | nan | - | - | 2.2 |
| STILL | 1.5-3.0 | 0 | 0.000 | - | - | -/- | - | nan | - | - | - |
| STILL | 3.0-inf | 0 | 0.000 | - | - | -/- | - | nan | - | - | - |

rel err med = err x band mid depth (approx. relative depth error).

| group | occl. edge recall (all truth edges) | recall (truth edges in known area) | precision | memory px on a MOVING mover / mover tex px |
|---|---|---|---|---|
| normal | 0.004 (354167) | 0.050 (31552) | 0.026 (48817) | 545 / 46663 |
| PEER | 0.000 (31598) | 0.000 (0) | 0.000 (11829) | 0 / 1097 |
| STILL | 0.000 (689) | 0.000 (0) | 0.000 (0) | 0 / 994 |

## Coverage over time (known fraction of static tex px, mean per time bin)

| group | 0-60 s | 60-150 s | 150-300 s | 300-450 s | 450+ s |
|---|---|---|---|---|---|
| normal | 0.006 (mean 0.047) | 0.042 (mean 0.090) | 0.044 (mean 0.091) | 0.030 (mean 0.118) | 0.074 (mean 0.107) |
| PEER | 0.115 (mean 0.134) | 0.156 (mean 0.149) | 0.176 (mean 0.162) | 0.161 (mean 0.148) | 0.151 (mean 0.153) |
| STILL | 0.000 (mean 0.002) | 0.000 (mean 0.000) | 0.000 (mean 0.000) | 0.000 (mean 0.000) | 0.000 (mean 0.000) |

## Failure windows (gate): box = truth mover px (tex, dil 2); ring = static tex px 2-15 px around it

| window | frames | box px | box known | box tol T53n | box tol mem (known) | box con T53n | box con mem | ring px | ring known | ring tol T53n | ring tol mem (known) | ring con T53n | ring con mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s217 3944-3955 | 12 | 22845 | 0.00 | - | - | 0.180 | 0.180 | 10778 | 0.00 | - | - | 0.274 | 0.274 |
| s233 2357-2368 | 12 | 12337 | 0.00 | 4.9 | 4.4 | 0.241 | 0.241 | 10335 | 0.05 | 2.6 | 4.2 | 0.047 | 0.047 |
| s270 5746-5756 (diag only) | 11 | 11283 | 0.01 | 11.7 | 10.5 | 0.293 | 0.292 | 5960 | 0.00 | - | - | 0.043 | 0.043 |
