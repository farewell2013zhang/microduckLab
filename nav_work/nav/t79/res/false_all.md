# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T78b false (windows) | T78b false_all | T78b extra | T79 false (windows) | T79 false_all | T79 extra | T79n1 false (windows) | T79n1 false_all | T79n1 extra | T79p2 false (windows) | T79p2 false_all | T79p2 extra | T79n3 false (windows) | T79n3 false_all | T79n3 extra | T79n4 false (windows) | T79n4 false_all | T79n4 extra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim seq | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim held | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim real (nodev) | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T78b false2 win | T78b false2_all | T78b spill2 win | T78b spill2_all | T79 false2 win | T79 false2_all | T79 spill2 win | T79 spill2_all | T79n1 false2 win | T79n1 false2_all | T79n1 spill2 win | T79n1 spill2_all | T79p2 false2 win | T79p2 false2_all | T79p2 spill2 win | T79p2 spill2_all | T79n3 false2 win | T79n3 false2_all | T79n3 spill2 win | T79n3 spill2_all | T79n4 false2 win | T79n4 false2_all | T79n4 spill2 win | T79n4 spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 72 | 117 | 0 | 0 | 74 | 119 | 0 | 0 | 76 | 122 | 0 | 0 | 75 | 119 | 0 | 0 | 74 | 119 | 0 | 0 | 74 | 119 |
| sim seq | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 |
| sim held | 1 | 1 | 10 | 16 | 1 | 1 | 11 | 17 | 1 | 1 | 11 | 17 | 1 | 1 | 11 | 17 | 1 | 1 | 11 | 17 | 1 | 1 | 11 | 17 |
| sim real (nodev) | 0 | 0 | 176 | 260 | 0 | 0 | 176 | 262 | 0 | 0 | 176 | 262 | 0 | 0 | 176 | 262 | 0 | 0 | 176 | 262 | 0 | 0 | 176 | 262 |
| sim photo_old | 0 | 0 | 8 | 9 | 0 | 0 | 9 | 11 | 0 | 0 | 10 | 12 | 0 | 0 | 9 | 11 | 0 | 0 | 9 | 10 | 0 | 0 | 9 | 11 |
| sim photo_gen | 0 | 0 | 31 | 37 | 0 | 0 | 27 | 33 | 0 | 0 | 27 | 33 | 0 | 0 | 27 | 33 | 0 | 0 | 31 | 44 | 0 | 0 | 27 | 33 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | 2 | 2 | 303 | 450 | 2 | 2 | 303 | 453 | 2 | 2 | 306 | 457 | 2 | 2 | 304 | 453 | 2 | 2 | 307 | 463 | 2 | 2 | 303 | 453 |

## T78b: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T79: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T79n1: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T79p2: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T79n3: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T79n4: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

