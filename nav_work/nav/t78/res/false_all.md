# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T72 false (windows) | T72 false_all | T72 extra | T76 false (windows) | T76 false_all | T76 extra | T78 false (windows) | T78 false_all | T78 extra | T78n1 false (windows) | T78n1 false_all | T78n1 extra | T78n2 false (windows) | T78n2 false_all | T78n2 extra | T78n3 false (windows) | T78n3 false_all | T78n3 extra | T78n4 false (windows) | T78n4 false_all | T78n4 extra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim seq | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim held | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim real (nodev) | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T72 false2 win | T72 false2_all | T72 spill2 win | T72 spill2_all | T76 false2 win | T76 false2_all | T76 spill2 win | T76 spill2_all | T78 false2 win | T78 false2_all | T78 spill2 win | T78 spill2_all | T78n1 false2 win | T78n1 false2_all | T78n1 spill2 win | T78n1 spill2_all | T78n2 false2 win | T78n2 false2_all | T78n2 spill2 win | T78n2 spill2_all | T78n3 false2 win | T78n3 false2_all | T78n3 spill2 win | T78n3 spill2_all | T78n4 false2 win | T78n4 false2_all | T78n4 spill2 win | T78n4 spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 70 | 116 | 0 | 0 | 70 | 116 | 0 | 0 | 76 | 122 | 0 | 0 | 78 | 125 | 0 | 0 | 76 | 124 | 0 | 0 | 75 | 121 | 0 | 0 | 72 | 117 |
| sim seq | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 5 | 10 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 |
| sim held | 1 | 1 | 14 | 20 | 1 | 1 | 14 | 20 | 1 | 1 | 11 | 17 | 1 | 1 | 13 | 19 | 1 | 1 | 14 | 20 | 1 | 1 | 11 | 17 | 1 | 1 | 10 | 16 |
| sim real (nodev) | 0 | 0 | 176 | 262 | 0 | 0 | 179 | 265 | 0 | 0 | 176 | 262 | 0 | 0 | 178 | 266 | 0 | 0 | 181 | 270 | 0 | 0 | 176 | 262 | 0 | 0 | 176 | 260 |
| sim photo_old | 0 | 0 | 7 | 9 | 0 | 0 | 8 | 10 | 0 | 0 | 10 | 11 | 0 | 0 | 10 | 11 | 0 | 0 | 10 | 12 | 0 | 0 | 10 | 11 | 0 | 0 | 8 | 9 |
| sim photo_gen | 0 | 0 | 29 | 35 | 0 | 0 | 29 | 35 | 0 | 0 | 30 | 43 | 0 | 0 | 29 | 35 | 0 | 0 | 29 | 35 | 0 | 0 | 30 | 43 | 0 | 0 | 31 | 37 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | 2 | 2 | 302 | 453 | 2 | 2 | 306 | 457 | 2 | 2 | 309 | 466 | 2 | 2 | 313 | 466 | 2 | 2 | 316 | 472 | 2 | 2 | 308 | 465 | 2 | 2 | 303 | 450 |

## T72: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T76: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T78: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T78n1: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T78n2: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T78n3: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T78n4: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

