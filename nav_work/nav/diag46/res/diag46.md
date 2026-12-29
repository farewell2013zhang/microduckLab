# diag46: why T45c misses synthetic movers while standing (W = 0.5 s, chosen h4 G5)

## camera truth in the window, synT (n 110; 0.5 s)

| quantity | median | p75 | p90 | max |
|---|---|---|---|---|
| camera translation start-end mm | 1.22 | 5.32 | 10.96 | 22.03 |
| camera translation max mm | 1.66 | 5.36 | 11.08 | 25.06 |
| off-line residual mm | 0.15 | 0.33 | 0.75 | 18.47 |
| trunk translation mm | 0.15 | 0.28 | 0.46 | 19.4 |
| camera transl. with head frozen mm | 0.23 | 0.45 | 0.9 | 34.04 |
| camera rotation deg | 1.13 | 5.72 | 11.66 | 29.47 |
| camera rotation head frozen deg | 0.09 | 0.18 | 0.38 | 9.74 |
| head joint range deg | 1.63 | 5.83 | 10.58 | 34.61 |
| max turn rate deg/s | 13.0 | 33.62 | 56.65 | 117.8 |
| sensor transl. error mm | 1.55 | 1.86 | 2.26 | 3.36 |

camera still (< 1.0 mm and < 0.5 deg): 43/110; frames dropped (turn > 20 deg/s): 40/110; since stop median 95.82 s

## camera truth in the window, synS (n 150; 0.5 s)

| quantity | median | p75 | p90 | max |
|---|---|---|---|---|
| camera translation start-end mm | 0.7 | 7.43 | 17.59 | 49.69 |
| camera translation max mm | 0.9 | 7.47 | 17.59 | 49.69 |
| off-line residual mm | 0.17 | 1.22 | 2.78 | 9.6 |
| trunk translation mm | 0.17 | 0.57 | 2.25 | 23.48 |
| camera transl. with head frozen mm | 0.29 | 1.01 | 6.77 | 52.21 |
| camera rotation deg | 0.87 | 7.93 | 13.9 | 52.79 |
| camera rotation head frozen deg | 0.1 | 0.37 | 2.26 | 18.89 |
| head joint range deg | 1.1 | 5.88 | 11.99 | 52.82 |
| max turn rate deg/s | 13.8 | 37.45 | 87.68 | 159.3 |
| sensor transl. error mm | 1.5 | 1.81 | 2.16 | 2.6 |

camera still (< 1.0 mm and < 0.5 deg): 68/150; frames dropped (turn > 20 deg/s): 55/150; since stop median 11.49 s

## target truth image motion (synT, full-res portrait px)

| quantity | 0.5 s median | p25 | p10 | 1.0 s median |
|---|---|---|---|---|
| own image motion (3D, end camera) | 44.52 | 18.8 | 8.7 | 86.5 |
| own outline scale change | -0.47 | -4.12 | -16.34 | -1.31 |
| mask centroid shift | 40.47 | 19.76 | 10.04 | 64.78 |
| camera-induced shift at target | 9.57 | 1.27 | 0.51 | 52.25 |
| camera translation parallax at target | 0.39 | 0.07 | 0.02 | 1.24 |
| visible fraction | 0.99 | 0.72 | 0.23 | 0.98 |
| depth m | 1.49 | 0.72 | 0.37 | 1.41 |
| target-pure 16px tiles | 16.5 | 3.0 | 0.0 | 16.5 |
| |cos| own vs epipolar | 0.93 | 0.75 | 0.48 | 0.94 |

own < 2 px: 4/110; < 5 px: 6; hidden (vis < .3 or < 40 px): 20; border: 52; |cos| own vs epipolar > 0.9: 65

## verdicts (synT ok / still; synS move / still)

| set | pose | COMB ok/move | still | ORA (truth-mask region) ok | ORU (+untextured) ok |
|---|---|---|---|---|---|
| synT | sensor | 61 (55 %) | 7 | 55 | 36 |
| synT | truth | 44 (40 %) | 20 | 42 | 24 |
| synS | sensor | 6 (4 %) | 74 | 10 | 8 |
| synS | truth | 5 (3 %) | 88 | 7 | 6 |

## failed synT windows by class (0.5 s)

**sensor pose**: 49 failed of 110 -> a 21, b 3, c 25

- a allowance > growth: 2
- a parallax/ambiguous: 1
- a turn: frames dropped: 18
- b own<2px: 3
- c border-cut: 3
- c flow underestimates: 4
- c near/fast target: flow + whole-image fit fail: 6
- c occluded / out of view: 1
- c region off target: 6
- c region/test other: 2
- c tile dilution: 3

  class a camera: translation median 7.84 mm (p90 15.29), head frozen 0.51 mm; rotation median 9.52 deg (p90 18.1), head range 10.41 deg; |cos| own vs epipolar > .9: 16/21

**truth pose**: 66 failed of 110 -> a 36, b 2, c 27, d 1

- a allowance > growth: 12
- a parallax/ambiguous: 3
- a turn: frames dropped: 21
- b own<2px: 2
- c border-cut: 4
- c flow underestimates: 7
- c near/fast target: flow + whole-image fit fail: 5
- c occluded / out of view: 2
- c region off target: 5
- c region/test other: 2
- c tile dilution: 2
- d None: 1

  class a camera: translation median 5.3 mm (p90 15.18), head frozen 0.37 mm; rotation median 6.14 deg (p90 16.23), head range 5.78 deg; |cos| own vs epipolar > .9: 23/36

## still points judged move (0.5 s, COMB)

**sensor**: 6/150 move: a real parallax >= 1 px 1, c measurement (own) 2, c measurement (tile) 3
**truth**: 5/150 move: a real parallax >= 1 px 2, c measurement (own) 1, c measurement (tile) 2

still points expected camera parallax 0.5 s: median 0.32 px, p90 14.23; total shift incl. rotation median 6.49, p90 120.32; sensor-error parallax median 0.58, p90 1.94

synT camera still: 43 windows, ok 25 (58 %), ORA ok 24
synT camera moving: 67 windows, ok 36 (54 %), ORA ok 31
variant ALLOWALL (turning frames kept, sensor rotation pre-warp) synT: ok/move 69 / 110, still 7; base-failed class a recovered: 6
variant ALLOWALL (turning frames kept, sensor rotation pre-warp) synS: ok/move 11 / 150, still 81; base-failed class a recovered: 0

## Conclusion (written after the tables; rerunning sum46.py drops this block)
- The camera is NOT still in most looks: the trunk is still (0.15 mm median), but the HEAD keeps tracking the target: camera
  translation median 1.2 mm (p90 11 mm), rotation 1.1 deg (p90 11.7 deg); with the head frozen 0.23 mm / 0.09 deg. Only 43/110 synT
  windows meet < 1 mm and < 0.5 deg. 40/110 windows lose frames to the turn gate (> 20 deg/s). Looks start long after the stop
  (median 96 s), so settling is not the issue.
- Target image motion is large: own motion median 44 px / 0.5 s (p10 8.7 px); only 4/110 < 2 px. Camera-translation parallax at the
  target is tiny (median 0.39 px), but the camera translation from the head turn is along the target motion (|cos| > 0.9 in 65/110),
  so rho x p(t) can absorb the motion and the pose-noise allowance grows with |t| -> 'still'/'cannot tell' (truth pose 20 still).
- Failed synT (sensor pose, 49): a 21 (head tracking: 18 frames dropped, 3 allowance/ambiguity), b 3, c 25 (near/fast target 6,
  region off target 6, flow underestimates 4, tile dilution 3, border 3, occluded 1, other 2). Truth pose (66): a 36, b 2, c 27, d 1.
- Still points 'move' (6 sensor / 5 truth): 1 / 2 real parallax >= 1 px (head-turn translation), rest measurement (own 2, tile 3).
- Head peering NOT needed: (b) is 3 %. (a) is caused by the head MOVING during the look, peering would add more of it.
  Fixes: hold the head still during the 0.5 s look (camera < 0.5 mm), and fix the measurement (near/large targets, region on target,
  tile dilution). Keeping turning frames (ALLOWALL) recovers 6 of the 21 a-cases (synT 61 -> 69 ok) but synS move 6 -> 11 (7 %).
