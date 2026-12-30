# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T61e false (windows) | T61e false_all | T61e extra | T62 false (windows) | T62 false_all | T62 extra | T63 false (windows) | T63 false_all | T63 extra | T65 false (windows) | T65 false_all | T65 extra | T66c false (windows) | T66c false_all | T66c extra | T69 false (windows) | T69 false_all | T69 extra | T70 false (windows) | T70 false_all | T70 extra | T70c false (windows) | T70c false_all | T70c extra | T70s false (windows) | T70s false_all | T70s extra |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 1 | 25 | 24 | 3 | 27 | 24 | 3 | 27 | 24 | 1 | 25 | 24 | 1 | 25 | 24 | 1 | 25 | 24 | 1 | 25 | 24 | 1 | 25 | 24 | 1 | 25 | 24 |
| sim seq | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 2 | 2 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |
| sim held | 1 | 3 | 2 | 1 | 3 | 2 | 1 | 1 | 0 | 1 | 17 | 16 | 1 | 5 | 4 | 1 | 19 | 18 | 1 | 5 | 4 | 1 | 5 | 4 | 1 | 19 | 18 |
| sim real (nodev) | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 | 0 | 5 | 5 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 2 | 2 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 2 | 2 | 0 | 2 | 2 | 0 | 2 | 2 | 0 | 2 | 2 | 0 | 2 | 2 | 0 | 2 | 2 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | **5** | **36** | **31** | **6** | **37** | **31** | **6** | **35** | **29** | **6** | **51** | **45** | **5** | **38** | **33** | **5** | **52** | **47** | **5** | **38** | **33** | **5** | **38** | **33** | **5** | **52** | **47** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T61e false2 win | T61e false2_all | T61e spill2 win | T61e spill2_all | T62 false2 win | T62 false2_all | T62 spill2 win | T62 spill2_all | T63 false2 win | T63 false2_all | T63 spill2 win | T63 spill2_all | T65 false2 win | T65 false2_all | T65 spill2 win | T65 spill2_all | T66c false2 win | T66c false2_all | T66c spill2 win | T66c spill2_all | T69 false2 win | T69 false2_all | T69 spill2 win | T69 spill2_all | T70 false2 win | T70 false2_all | T70 spill2 win | T70 spill2_all | T70c false2 win | T70c false2_all | T70c spill2 win | T70c spill2_all | T70s false2 win | T70s false2_all | T70s spill2 win | T70s spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim seq | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim held | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim real (nodev) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_old | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sim photo_gen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| yard y61 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **pooled** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## T61e: 31 extra false frames, by cause {'confirmed': 31}

- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T62: 31 extra false frames, by cause {'confirmed': 31}

- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T63: 29 extra false frames, by cause {'confirmed': 29}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T65: 45 extra false frames, by cause {'confirmed': 31, 'held': 14}

- sim held vs59hld_camo_wood_s304 [held]: frames 8-21 (14)
- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T66c: 33 extra false frames, by cause {'confirmed': 31, 'held': 2}

- sim held vs59hld_camo_wood_s304 [held]: frames 20-21 (2)
- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T69: 47 extra false frames, by cause {'confirmed': 31, 'held': 16}

- sim held vs59hld_camo_wood_s304 [held]: frames 6-21 (16)
- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T70: 33 extra false frames, by cause {'confirmed': 31, 'held': 2}

- sim held vs59hld_camo_wood_s304 [held]: frames 20-21 (2)
- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T70c: 33 extra false frames, by cause {'confirmed': 31, 'held': 2}

- sim held vs59hld_camo_wood_s304 [held]: frames 20-21 (2)
- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

## T70s: 47 extra false frames, by cause {'confirmed': 31, 'held': 16}

- sim held vs59hld_camo_wood_s304 [held]: frames 6-21 (16)
- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 162-163 (2)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-9 (5)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 3520-3535 (16)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 4849-4856 (8)

