# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T72 false (windows) | T72 false_all | T72 extra | T75 false (windows) | T75 false_all | T75 extra | T76 false (windows) | T76 false_all | T76 extra |
|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim seq | 1 | 1 | 0 | 18 | 47 | 29 | 1 | 1 | 0 |
| sim held | 1 | 1 | 0 | 1 | 2 | 1 | 1 | 1 | 0 |
| sim real (nodev) | 0 | 3 | 3 | 0 | 3 | 3 | 0 | 3 | 3 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | **2** | **5** | **3** | **19** | **52** | **33** | **2** | **5** | **3** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T72 false2 win | T72 false2_all | T72 spill2 win | T72 spill2_all | T75 false2 win | T75 false2_all | T75 spill2 win | T75 spill2_all | T76 false2 win | T76 false2_all | T76 spill2 win | T76 spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 70 | 116 | 0 | 0 | 70 | 116 | 0 | 0 | 70 | 116 |
| sim seq | 1 | 1 | 6 | 11 | 18 | 47 | 24 | 58 | 1 | 1 | 6 | 11 |
| sim held | 1 | 1 | 14 | 20 | 1 | 1 | 23 | 31 | 1 | 1 | 14 | 20 |
| sim real (nodev) | 0 | 0 | 176 | 262 | 0 | 0 | 198 | 293 | 0 | 0 | 179 | 265 |
| sim photo_old | 0 | 0 | 7 | 9 | 0 | 0 | 16 | 24 | 0 | 0 | 8 | 10 |
| sim photo_gen | 0 | 0 | 29 | 35 | 0 | 0 | 69 | 75 | 0 | 0 | 29 | 35 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | 2 | 2 | 302 | 453 | 19 | 48 | 400 | 597 | 2 | 2 | 306 | 457 |

## T72: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T75: 33 extra false frames, by cause {'confirmed': 5, 'held': 28}

- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 163 (1)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)
- sim seq vs59seq_wood_circle_s300 [confirmed]: frames 17 (1)
- sim seq vs59seq_wood_circle_s300 [held]: frames 137-164 (28)

## T76: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

