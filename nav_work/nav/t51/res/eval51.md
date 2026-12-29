# t51 final evaluation (V1 frozen = T50 V3 + X9 PKT=1 + PS OWNSEG=1, ANCH=1; nothing else changed)
Gate (2 user clips): PASS - false frames 0/0, leak blobs 0/0, clip-1 start offset -4 (offset_a +20; rule a OK), clip-2 labelled 0, misses 0, IoU 0.823.
Detail: res/eval51_tune.md, res/eval51_held.md (+ _near0.45 sensitivity: same result, held 98.4 % leak-free, tune 99.4 %).

## Absolute bar per criterion (tune = s217+s218, held = s233, no comparison with older versions; any < 100 % = FAIL)
| criterion | tune | held |
|---|---|---|
| 1 false movers while nothing moves | 330/330 100 % | 97/97 100 % |
| 1b wrong still-target flag | 224/224 100 % | 137/137 100 % |
| 1c leak-free frames | 3844/3865 99.5 % | 2065/2097 98.5 % |
| 2 every visible moving segment found | 32/51 62.7 % | 40/56 71.4 % |
| 3 start within 3 frames | 3/3 100 % | n/a (no real onset) |
| 4 <=2 frames missed at end | 24/32 75.0 % | 30/40 75.0 % |
| 5 no middle-frame misses | 32/32 100 % | 38/40 95.0 % |
| 6 IoU median >= 0.7 | 0.813 pass | 0.820 pass |
OVERALL: FAIL on both (leaks, recall, end). Outline IoU median 0.813 / 0.820.
Speed: mean 776 ms/frame tune, 864 ms/frame held (M1 Python, offline, incl. ~20 DIS flows); segment+outline stage alone see clips51.md.

## Rug and wall zone (s233)
- Rug 2304-2357: GONE (no leak or false event in 2304-2357; the only leaks are listed below).
- Wall zone 6578-6586: NOT gone. 1 false frame (6577) and a leak 6577-6583, max blob 7314 half px (detected region spills from the box over the wall behind it).

## Cause table of every remaining false / leak (draw: draw/eval/*.png and vheld_/vtune_ videos)
| event | frames | cause |
|---|---|---|
| held false1 / leak1 | s233 6577-6583 | wall zone above a near fast box: region grows from the box outline into the wall zone (7314 px) |
| held leak2 | s233 2561-2570 | triangular floor pocket enclosed by the box base edge and the image border filled into the object (1942 px) |
| held leak3 | s233 10349-10354 | truth target STILL; small blob in the image top-left corner (curtain/wall border), likely stop-hold of a prior mover region plus border pocket (658 px) |
| held leak4 | s233 7191-7199 | strip along the box edge over the stair/floor edge, adjacent texture linked to the box (211 px) |
| held leak5 | s233 2569-2570 | tail of leak2 (204 px) |
| tune leak1 | s217 7472-7484 | floor strip under the box base (313 px) |
| tune leak2 | s218 6264-6271 | small floor/mat blob next to a frame-filling box (257 px) |
Causes read from the PNGs, not verified by a probe. Misses (criterion 2/4/5): worst runs listed in the eval md (e.g. s217 159-176 frame-filling box, s218 458-473 tiny mask, s233 8402-8433, 8911-8940); not analysed further in T51.
