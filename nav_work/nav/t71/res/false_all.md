# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T70 false (windows) | T70 false_all | T70 extra | T71 false (windows) | T71 false_all | T71 extra | T71b false (windows) | T71b false_all | T71b extra |
|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 1 | 25 | 24 | 1 | 15 | 14 | 1 | 16 | 15 |
| sim seq | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim held | 1 | 5 | 4 | 1 | 3 | 2 | 1 | 3 | 2 |
| sim real (nodev) | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 2 | 2 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | **5** | **38** | **33** | **4** | **25** | **21** | **4** | **26** | **22** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T70 false2 win | T70 false2_all | T70 spill2 win | T70 spill2_all | T71 false2 win | T71 false2_all | T71 spill2 win | T71 spill2_all | T71b false2 win | T71b false2_all | T71b spill2 win | T71b spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 77 | 154 | 0 | 0 | 73 | 136 | 0 | 0 | 74 | 142 |
| sim seq | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 | 1 | 1 | 6 | 11 |
| sim held | 1 | 1 | 14 | 36 | 1 | 1 | 14 | 29 | 1 | 1 | 14 | 29 |
| sim real (nodev) | 0 | 0 | 195 | 291 | 0 | 0 | 193 | 280 | 0 | 0 | 193 | 284 |
| sim photo_old | 0 | 0 | 7 | 9 | 0 | 0 | 7 | 9 | 0 | 0 | 7 | 9 |
| sim photo_gen | 0 | 0 | 35 | 41 | 0 | 0 | 33 | 39 | 0 | 0 | 34 | 40 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | 2 | 2 | 334 | 542 | 2 | 2 | 326 | 504 | 2 | 2 | 328 | 515 |

## T70: 33 extra false frames, by cause {'confirmed': 31, 'held': 2}

- sim held vs59hld_camo_wood_s304 [held]: frames 20-21 (2)
- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T71: 21 extra false frames, by cause {'confirmed': 19, 'held': 2}

- sim held vs59hld_camo_wood_s304 [held]: frames 20-21 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520, 3522-3528, 3530, 3532-3535 (13)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849 (1)

## T71b: 22 extra false frames, by cause {'confirmed': 20, 'held': 2}

- sim held vs59hld_camo_wood_s304 [held]: frames 20-21 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3528, 3530, 3532-3535 (14)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849 (1)

