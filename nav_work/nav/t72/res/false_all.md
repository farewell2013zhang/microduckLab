# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T71b false (windows) | T71b false_all | T71b extra | T72g false (windows) | T72g false_all | T72g extra | T72ns false (windows) | T72ns false_all | T72ns extra | T72 false (windows) | T72 false_all | T72 extra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 1 | 16 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim seq | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim held | 1 | 3 | 2 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim real (nodev) | 0 | 5 | 5 | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | **4** | **26** | **22** | **2** | **5** | **3** | **2** | **5** | **3** | **2** | **5** | **3** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T71b false2 win | T71b false2_all | T71b spill2 win | T71b spill2_all | T72g false2 win | T72g false2_all | T72g spill2 win | T72g spill2_all | T72ns false2 win | T72ns false2_all | T72ns spill2 win | T72ns spill2_all | T72 false2 win | T72 false2_all | T72 spill2 win | T72 spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 74 | 142 | 0 | 0 | 70 | 116 | 0 | 0 | 70 | 116 | 0 | 0 | 70 | 116 |
| sim seq | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 |
| sim held | 1 | 1 | 14 | 29 | 1 | 1 | 14 | 20 | 1 | 1 | 14 | 20 | 1 | 1 | 14 | 20 |
| sim real (nodev) | 0 | 0 | 193 | 284 | 0 | 0 | 176 | 261 | 0 | 0 | 182 | 271 | 0 | 0 | 176 | 262 |
| sim photo_old | 0 | 0 | 7 | 9 | 0 | 0 | 7 | 9 | 0 | 0 | 7 | 9 | 0 | 0 | 7 | 9 |
| sim photo_gen | 0 | 0 | 34 | 40 | 0 | 0 | 29 | 35 | 0 | 0 | 30 | 36 | 0 | 0 | 29 | 35 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | 2 | 2 | 328 | 515 | 2 | 2 | 302 | 452 | 2 | 2 | 309 | 463 | 2 | 2 | 302 | 453 |

## T71b: 22 extra false frames, by cause {'confirmed': 20, 'held': 2}

- sim held vs59hld_camo_wood_s304 [held]: frames 20-21 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3528, 3530, 3532-3535 (14)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849 (1)

## T72g: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T72ns: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T72: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

