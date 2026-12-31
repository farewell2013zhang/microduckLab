# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only

Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard
neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the
frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):
confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).

| set | T72 false (windows) | T72 false_all | T72 extra | T74b false (windows) | T74b false_all | T74b extra | T75 false (windows) | T75 false_all | T75 extra |
|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 0 | 40 | 116 | 76 | 0 | 0 | 0 |
| sim seq | 1 | 1 | 0 | 33 | 42 | 9 | 18 | 47 | 29 |
| sim held | 1 | 1 | 0 | 8 | 15 | 7 | 1 | 2 | 1 |
| sim real (nodev) | 0 | 3 | 3 | 15 | 18 | 3 | 0 | 3 | 3 |
| sim photo_old | 0 | 0 | 0 | 24 | 31 | 7 | 0 | 0 | 0 |
| sim photo_gen | 0 | 0 | 0 | 18 | 40 | 22 | 0 | 0 | 0 |
| yard y61 | 0 | 0 | 0 | 83 | 89 | 6 | 0 | 0 | 0 |
| **pooled** | **2** | **5** | **3** | **221** | **351** | **130** | **19** | **52** | **33** |

## Exclusive columns false2 / spill2 (user rule 2026-12-26)

false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);
spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.

| set | T72 false2 win | T72 false2_all | T72 spill2 win | T72 spill2_all | T74b false2 win | T74b false2_all | T74b spill2 win | T74b spill2_all | T75 false2 win | T75 false2_all | T75 spill2 win | T75 spill2_all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| twin s282+s283 | 0 | 0 | 70 | 116 | 35 | 108 | 138 | 281 | 0 | 0 | 70 | 116 |
| sim seq | 1 | 1 | 6 | 11 | 30 | 39 | 53 | 70 | 18 | 47 | 24 | 58 |
| sim held | 1 | 1 | 14 | 20 | 8 | 14 | 33 | 52 | 1 | 1 | 23 | 31 |
| sim real (nodev) | 0 | 0 | 176 | 262 | 4 | 4 | 286 | 402 | 0 | 0 | 198 | 293 |
| sim photo_old | 0 | 0 | 7 | 9 | 14 | 19 | 97 | 129 | 0 | 0 | 16 | 24 |
| sim photo_gen | 0 | 0 | 29 | 35 | 10 | 26 | 143 | 219 | 0 | 0 | 69 | 75 |
| yard y61 | 0 | 0 | 0 | 0 | 82 | 88 | 1 | 1 | 0 | 0 | 0 | 0 |
| **pooled** | 2 | 2 | 302 | 453 | 183 | 298 | 751 | 1154 | 19 | 48 | 400 | 597 |

## T72: 3 extra false frames, by cause {'confirmed': 3}

- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)

## T74b: 130 extra false frames, by cause {'confirmed': 100, 'held': 28, 'confirmed+held': 2}

- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 163 (1)
- sim held vs59hld_rival_on_wood_s303 [confirmed]: frames 144-146, 148-149 (5)
- sim held vs59hld_rival_on_wood_s303 [held]: frames 147 (1)
- sim photo_gen vs59phg_s9102 [confirmed]: frames 139, 143, 145, 147 (4)
- sim photo_gen vs59phg_s9102 [held]: frames 138, 144, 146 (3)
- sim photo_gen vs59phg_s9106 [confirmed]: frames 149 (1)
- sim photo_gen vs59phg_s9108 [confirmed]: frames 151 (1)
- sim photo_gen vs59phg_s9109 [confirmed]: frames 19 (1)
- sim photo_gen vs59phg_s9110 [confirmed]: frames 28, 149-151, 154 (5)
- sim photo_gen vs59phg_s9110 [held]: frames 17 (1)
- sim photo_gen vs59phg_s9111 [confirmed]: frames 2, 4, 7 (3)
- sim photo_gen vs59phg_s9111 [held]: frames 1, 5-6 (3)
- sim photo_old vs59pho_s9008 [confirmed]: frames 5-6, 8-9, 18 (5)
- sim photo_old vs59pho_s9009 [confirmed]: frames 13 (1)
- sim photo_old vs59pho_s9011 [confirmed]: frames 137 (1)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)
- sim seq vs59seq_wood_circle_s300 [confirmed]: frames 15, 17 (2)
- sim seq vs59seq_wood_fast_s300 [confirmed]: frames 141-142, 144, 146 (4)
- sim seq vs59seq_wood_fast_s300 [held]: frames 143, 145, 147 (3)
- twin s282+s283 t59c_l_s282 [confirmed]: frames 1546-1547, 1549, 1551-1553, 4759, 4761, 4763, 4765-4766, 4768, 4770-4771, 4844, 4846-4848, 5928-5930, 5932, 6280-6281, 6494, 6497, 6529-6532, 6534, 6536, 6538, 6540, 8040-8041, 8130-8132 (39)
- twin s282+s283 t59c_l_s282 [confirmed+held]: frames 4767, 4769 (2)
- twin s282+s283 t59c_l_s282 [held]: frames 1548, 4845, 6496, 6527-6528, 6535 (6)
- twin s282+s283 t59d_l_s283 [confirmed]: frames 817, 819, 2072, 2074-2075, 2077-2078, 2702-2703, 4623-4625, 4628, 4849-4850, 4879, 5493, 9853, 9855-9856 (20)
- twin s282+s283 t59d_l_s283 [held]: frames 818, 2073, 2076, 2079-2080, 2701, 4622, 4626-4627 (9)
- yard y61 y61f_l_s606 [confirmed]: frames 1477, 1479-1480, 1483 (4)
- yard y61 y61f_l_s606 [held]: frames 1478, 1481 (2)

## T75: 33 extra false frames, by cause {'confirmed': 5, 'held': 28}

- sim held vs59hld_cylinder_tile_pulsing_s303 [confirmed]: frames 163 (1)
- sim real (nodev) vs59rea_boxes_tile_cardboard_s320 [confirmed]: frames 5-7 (3)
- sim seq vs59seq_wood_circle_s300 [confirmed]: frames 17 (1)
- sim seq vs59seq_wood_circle_s300 [held]: frames 137-164 (28)

