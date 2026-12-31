# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T72 false (windows) | T72 false_all | T72 extra | T72ns false (windows) | T72ns false_all | T72ns extra | T73r1 false (windows) | T73r1 false_all | T73r1 extra |
|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim seq | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim held | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim real (nodev) | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T72 false2 win | T72 false2_all | T72 spill2 win | T72 spill2_all | T72ns false2 win | T72ns false2_all | T72ns spill2 win | T72ns spill2_all | T73r1 false2 win | T73r1 false2_all | T73r1 spill2 win | T73r1 spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 70 | 116 | 0 | 0 | 70 | 116 | 0 | 0 | 71 | 118 |
| sim seq | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 7 | 13 |
| sim held | 1 | 1 | 14 | 20 | 1 | 1 | 14 | 20 | 1 | 1 | 16 | 22 |
| sim real (nodev) | 0 | 0 | 176 | 262 | 0 | 0 | 182 | 271 | 0 | 0 | 178 | 269 |
| sim photo_old | 0 | 0 | 7 | 9 | 0 | 0 | 7 | 9 | 0 | 0 | 9 | 12 |
| sim photo_gen | 0 | 0 | 29 | 35 | 0 | 0 | 30 | 36 | 0 | 0 | 30 | 37 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | 2 | 2 | 302 | 453 | 2 | 2 | 309 | 463 | 2 | 2 | 311 | 471 |

## T72: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T72ns: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T73r1: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

