/Users/samsung-pc/MicroduckLab/nav_work/nav/t43b/sum43b.py:19: RuntimeWarning: invalid value encountered in cast
  s = (X[:, 3] < 30) & (X[:, 2] == 0) & (X[:, cv] == 0); r = X[s, cr].astype(int)

#### turn <30 deg/s: move / still / cannot-tell %  (n frames)
| test | right | wrong |
|---|---|---|
| em43 | 62.8 / 11.9 / 25.2 (5878) | 24.7 / 40.3 / 34.9 (2162) |
| base | 37.3 / 6.9 / 55.8 (5878) | 5.4 / 27.6 / 67.1 (2162) |
| pk5 | 9.1 / 0.0 / 89.4 (5878) | 5.4 / 0.0 / 91.8 (2162) |
| tm35 | 0.1 / 0.1 / 2.7 (5878) | 0.0 / 0.1 / 3.5 (2162) |

#### turn 30-60 deg/s: move / still / cannot-tell %  (n frames)
| test | right | wrong |
|---|---|---|
| em43 | 52.5 / 11.0 / 36.5 (1520) | 41.8 / 22.7 / 35.5 (878) |
| base | 25.9 / 3.6 / 70.5 (1520) | 6.7 / 12.6 / 80.6 (878) |
| pk5 | 13.6 / 0.0 / 85.4 (1520) | 11.8 / 0.0 / 87.0 (878) |
| tm35 | 0.1 / 0.0 / 2.8 (1520) | 0.2 / 0.2 / 4.8 (878) |
em43: ms mean 25.2 p95 44.7 | wrong<30 cannot-tell reasons nomask 61, out 89, near 181, mixed 57, aper 288, nocon 41, occ 19, wide 10, nolag 9
base: ms mean 26.2 p95 60.3 | wrong<30 cannot-tell reasons nomask 61, out 104, near 310, nocand 88, noref 254, short 122, mixed 299, aper 212
pk5: ms mean nan p95 nan | wrong<30 cannot-tell reasons  1984
tm35: ms mean nan p95 nan | wrong<30 cannot-tell reasons  76
