# diag45 — T42 fixation verdict diagnosis (offline, t42v_l_s217/218/233, 2026-12-18)

Variants: GT8_4 = truth-mask candidate, each frame vs 0.48 s earlier, online rule; GT8_2 = same 0..2 s; GT8_L = same 0..4 s; GT15_L = truth mask vs 0.9 s earlier, 0..4 s; G8_4 = E4 but each frame vs the frame 0.48 s earlier (long baseline), online rule; G8_2 = same 0..2 s; G8_L = same 0..4 s; G15_4 = vs 0.9 s earlier, online rule; G15_L = vs 0.9 s earlier, 0..4 s; E4 = online replica (half, emulated pose, 4 still frames / 1.6 s); T4 = E4 with TRUE pose; F4 = E4 at full res; R4 = rel43b relative test, online window; TM4 = E4 with the seg truth mask as candidate; E2 = E4 rule over 0..2 s; C2 = combined (rel verdict if any, else full-res) 0..2 s; EL = half res 0..4 s; EB = half res -4..+4 s; TL = true pose 0..4 s; FL = full res 0..4 s; RL = rel 0..4 s; RB = rel -4..+4 s; CL = combined 0..4 s; CB = combined -4..+4 s; TML = truth mask 0..4 s.
Decision codes: ok = move (confirm), rej = still (reject), unk = cannot tell, timeout = < 2 still frames in 1.6 s, none = no still frame.

## Replica check (fix cases): online verdict vs E4

agree 53 / 98; pairs (online, E4): ok->ok 1, ok->rej 2, rej->ok 2, rej->rej 28, rej->unk 3, replaced->timeout 1, replaced->unk 1, timeout->timeout 1, unk->ok 1, unk->rej 20, unk->timeout 15, unk->unk 23

Labels of fixations (lock point vs seg mask at the first lock frame, rule L): F 87, Tm 7, Ts 2, Tx 2

## A. Real-target fixations (Tm moving, Ts stopped-held) — blocker per case

| tag | case | lab | online | E4 | EL | EB | FL | R4 | RL | CL | CB | TM4 | TML | G8_4 | G8_2 | dist m | blocker | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s217 | 10 | Tm | rej | rej | rej | rej | rej | unk | unk | rej | rej | rej | rej | rej | rej | 0.38 | stopped | stopped,border_cut,lock_off_target,near |
| s217 | 19 | Tm | unk | unk | rej | rej | rej | ok | unk | rej | rej | ok | rej | rej | rej | 1.04 | border_cut | border_cut,lock_off_target,long_baseline_decides |
| s217 | 20 | Ts | rej | rej | rej | rej | rej | unk | unk | rej | rej | rej | rej | rej | rej | 0.89 | stopped | stopped,border_cut,uniform_face |
| s217 | 22 | Tm | rej | rej | rej | rej | rej | unk | unk | rej | rej | timeout | none | unk | rej | 0.56 | left_view | left_view,lock_off_target,near,far_small |
| s217 | 35 | Ts | ok | ok | rej | unk | rej | ok | unk | rej | ok | unk | unk | rej | rej | 0.47 | - | border_cut,near,uniform_face |
| s218 | 34 | Tm | unk | unk | unk | rej | unk | ok | ok | ok | rej | ok | ok | rej | rej | 1.59 | uniform_face | uniform_face,long_baseline_decides |
| s218 | 38 | Tm | unk | unk | unk | unk | unk | unk | unk | unk | unk | timeout | none | unk | unk | 1.62 | left_view | left_view,no_online_mask,lock_off_target,far_small |
| s218 | 43 | Tm | timeout | timeout | unk | unk | rej | timeout | unk | rej | rej | timeout | ok | timeout | none | 1.64 | left_view | left_view,no_online_mask,border_cut,lock_off_target,far_small |
| s233 | 10 | Tm | ok | rej | rej | rej | rej | ok | ok | ok | ok | rej | rej | rej | rej | 1.03 | - | stopped,uniform_face,long_baseline_decides |

### B. real MOVING-target fixations (n=7; good = ok)

| variant | ok (move) | rej (still) | unk | timeout/none |
|---|---|---|---|---|
| ONLINE | 1 | 2 | 3 | 1 |
| GT8_4 | 1 | 3 | 0 | 3 |
| GT8_2 | 1 | 3 | 0 | 3 |
| GT8_L | 1 | 3 | 1 | 2 |
| GT15_L | 0 | 3 | 2 | 2 |
| G8_4 | 0 | 4 | 2 | 1 |
| G8_2 | 0 | 5 | 1 | 1 |
| G8_L | 0 | 5 | 2 | 0 |
| G15_4 | 0 | 4 | 2 | 1 |
| G15_L | 0 | 4 | 3 | 0 |
| E4 | 0 | 3 | 3 | 1 |
| T4 | 2 | 2 | 2 | 1 |
| F4 | 0 | 2 | 4 | 1 |
| R4 | 3 | 0 | 3 | 1 |
| TM4 | 2 | 2 | 0 | 3 |
| E2 | 0 | 3 | 3 | 1 |
| C2 | 2 | 2 | 2 | 1 |
| EL | 0 | 4 | 3 | 0 |
| EB | 0 | 5 | 2 | 0 |
| TL | 2 | 4 | 1 | 0 |
| FL | 0 | 5 | 2 | 0 |
| RL | 2 | 0 | 5 | 0 |
| RB | 1 | 0 | 6 | 0 |
| CL | 2 | 4 | 1 | 0 |
| CB | 1 | 5 | 1 | 0 |
| TML | 2 | 3 | 0 | 2 |

### B. real moving-target fixations ended still / cannot-tell online (n=6; good = ok)

| variant | ok (move) | rej (still) | unk | timeout/none |
|---|---|---|---|---|
| ONLINE | 0 | 2 | 3 | 1 |
| GT8_4 | 1 | 2 | 0 | 3 |
| GT8_2 | 1 | 2 | 0 | 3 |
| GT8_L | 1 | 2 | 1 | 2 |
| GT15_L | 0 | 2 | 2 | 2 |
| G8_4 | 0 | 3 | 2 | 1 |
| G8_2 | 0 | 4 | 1 | 1 |
| G8_L | 0 | 4 | 2 | 0 |
| G15_4 | 0 | 3 | 2 | 1 |
| G15_L | 0 | 3 | 3 | 0 |
| E4 | 0 | 2 | 3 | 1 |
| T4 | 1 | 2 | 2 | 1 |
| F4 | 0 | 2 | 3 | 1 |
| R4 | 2 | 0 | 3 | 1 |
| TM4 | 2 | 1 | 0 | 3 |
| E2 | 0 | 2 | 3 | 1 |
| C2 | 1 | 2 | 2 | 1 |
| EL | 0 | 3 | 3 | 0 |
| EB | 0 | 4 | 2 | 0 |
| TL | 1 | 4 | 1 | 0 |
| FL | 0 | 4 | 2 | 0 |
| RL | 1 | 0 | 5 | 0 |
| RB | 0 | 0 | 6 | 0 |
| CL | 1 | 4 | 1 | 0 |
| CB | 0 | 5 | 1 | 0 |
| TML | 2 | 2 | 0 | 2 |

### B. synthetic standing windows, candidate on the moving target (n=110; good = ok)

| variant | ok (move) | rej (still) | unk | timeout/none |
|---|---|---|---|---|
| GT8_4 | 46 | 21 | 43 | 0 |
| GT8_2 | 40 | 35 | 35 | 0 |
| GT8_L | 35 | 39 | 36 | 0 |
| GT15_L | 28 | 51 | 31 | 0 |
| G8_4 | 31 | 23 | 56 | 0 |
| G8_2 | 16 | 51 | 43 | 0 |
| G8_L | 11 | 52 | 47 | 0 |
| G15_4 | 29 | 39 | 42 | 0 |
| G15_L | 9 | 64 | 37 | 0 |
| E4 | 31 | 23 | 56 | 0 |
| T4 | 39 | 23 | 48 | 0 |
| F4 | 20 | 44 | 46 | 0 |
| R4 | 65 | 0 | 45 | 0 |
| TM4 | 57 | 17 | 36 | 0 |
| E2 | 16 | 58 | 36 | 0 |
| C2 | 79 | 21 | 10 | 0 |
| EL | 9 | 62 | 39 | 0 |
| EB | 1 | 64 | 45 | 0 |
| TL | 13 | 55 | 42 | 0 |
| FL | 2 | 84 | 24 | 0 |
| RL | 59 | 4 | 47 | 0 |
| RB | 42 | 1 | 67 | 0 |
| CL | 62 | 33 | 15 | 0 |
| CB | 48 | 37 | 25 | 0 |
| TML | 43 | 36 | 31 | 0 |

### A on synthetic target windows where E4 is not ok (n=79): primary blocker

baseline_short 20, border_cut 14, other 10, occluded 9, far_small 9, uniform_face 8, stopped 5, left_view 4

flags (any): long_baseline_decides 57, border_cut 22, uniform_face 22, far_small 18, occluded 9, stopped 6, near 6, left_view 4, longer_decides 2

### A on real moving-target fixations not confirmed online (n=6): primary blocker

left_view 3, stopped 1, border_cut 1, uniform_face 1

### synthetic target: E4 / CL / TML ok-rate by target distance

| dist | n | E4 ok | EL ok | CL ok | RL ok | TM4 ok | TML ok | G8_4 ok | GT8_4 ok | GT8_2 ok |
|---|---|---|---|---|---|---|---|---|---|---|
| <0.6 | 21 | 13 | 4 | 12 | 11 | 17 | 12 | 9 | 13 | 10 |
| 0.6-1.5 | 28 | 10 | 4 | 16 | 14 | 19 | 12 | 10 | 14 | 13 |
| 1.5-3 | 46 | 4 | 1 | 29 | 29 | 16 | 15 | 8 | 16 | 12 |
| >3 | 15 | 4 | 0 | 5 | 5 | 5 | 4 | 4 | 3 | 5 |

## C. Wrong candidates

### wrong fixations ended cannot-tell / timeout online (n=54; good = rej)

| variant | ok (move) | rej (still) | unk | timeout/none |
|---|---|---|---|---|
| ONLINE | 0 | 0 | 54 | 0 |
| G8_4 | 2 | 13 | 24 | 15 |
| G8_2 | 1 | 17 | 23 | 13 |
| G8_L | 0 | 21 | 23 | 10 |
| G15_4 | 6 | 11 | 22 | 15 |
| G15_L | 3 | 16 | 25 | 10 |
| E4 | 1 | 19 | 19 | 15 |
| T4 | 0 | 20 | 19 | 15 |
| F4 | 1 | 23 | 15 | 15 |
| R4 | 1 | 7 | 31 | 15 |
| E2 | 0 | 23 | 18 | 13 |
| C2 | 1 | 23 | 17 | 13 |
| EL | 0 | 25 | 19 | 10 |
| EB | 0 | 30 | 20 | 4 |
| TL | 0 | 27 | 17 | 10 |
| FL | 0 | 26 | 18 | 10 |
| RL | 1 | 10 | 33 | 10 |
| RB | 1 | 11 | 38 | 4 |
| CL | 1 | 25 | 18 | 10 |
| CB | 1 | 31 | 18 | 4 |

### all wrong fixations (n=87; good = rej)

| variant | ok (move) | rej (still) | unk | timeout/none |
|---|---|---|---|---|
| ONLINE | 1 | 30 | 54 | 2 |
| G8_4 | 5 | 34 | 32 | 16 |
| G8_2 | 3 | 42 | 28 | 14 |
| G8_L | 2 | 46 | 28 | 11 |
| G15_4 | 9 | 32 | 30 | 16 |
| G15_L | 4 | 38 | 34 | 11 |
| E4 | 3 | 45 | 23 | 16 |
| T4 | 1 | 47 | 23 | 16 |
| F4 | 2 | 51 | 18 | 16 |
| R4 | 3 | 16 | 52 | 16 |
| E2 | 1 | 51 | 21 | 14 |
| C2 | 3 | 52 | 18 | 14 |
| EL | 1 | 53 | 22 | 11 |
| EB | 1 | 58 | 23 | 5 |
| TL | 1 | 56 | 19 | 11 |
| FL | 1 | 56 | 19 | 11 |
| RL | 3 | 19 | 54 | 11 |
| RB | 4 | 18 | 60 | 5 |
| CL | 3 | 54 | 19 | 11 |
| CB | 4 | 59 | 19 | 5 |

### wrong cannot-tell by depth at the lock point: rej (good) / ok (bad) per variant

| depth | n | E4 rej/ok | EL rej/ok | FL rej/ok | RL rej/ok | CL rej/ok | G8_4 rej/ok | G8_2 rej/ok |
|---|---|---|---|---|---|---|---|---|
| <0.6 | 13 | 3/0 | 5/0 | 6/0 | 1/0 | 6/0 | 4/0 | 5/0 |
| 0.6-1.5 | 21 | 7/0 | 7/0 | 7/0 | 3/1 | 6/1 | 4/0 | 6/0 |
| 1.5-3 | 15 | 8/1 | 11/0 | 11/0 | 5/0 | 11/0 | 5/2 | 6/1 |
| >3 | 5 | 1/0 | 2/0 | 2/0 | 1/0 | 2/0 | 0/0 | 0/0 |

### synthetic stationary colour-edge points (standing windows) (n=150; good = rej)

| variant | ok (move) | rej (still) | unk | timeout/none |
|---|---|---|---|---|
| G8_4 | 10 | 70 | 68 | 2 |
| G8_2 | 9 | 101 | 40 | 0 |
| G8_L | 6 | 99 | 45 | 0 |
| G15_4 | 13 | 71 | 64 | 2 |
| G15_L | 7 | 96 | 47 | 0 |
| E4 | 9 | 68 | 71 | 2 |
| T4 | 8 | 90 | 50 | 2 |
| F4 | 1 | 85 | 62 | 2 |
| R4 | 21 | 20 | 107 | 2 |
| E2 | 5 | 102 | 43 | 0 |
| C2 | 24 | 91 | 35 | 0 |
| EL | 3 | 101 | 46 | 0 |
| EB | 3 | 103 | 44 | 0 |
| TL | 4 | 105 | 41 | 0 |
| FL | 1 | 109 | 40 | 0 |
| RL | 24 | 27 | 99 | 0 |
| RB | 22 | 28 | 100 | 0 |
| CL | 24 | 92 | 34 | 0 |
| CB | 22 | 95 | 33 | 0 |

### synthetic stationary by depth: rej (good) / ok (bad)

| depth | n | E4 rej/ok | EL rej/ok | FL rej/ok | RL rej/ok | CL rej/ok | G8_4 rej/ok | G8_2 rej/ok |
|---|---|---|---|---|---|---|---|---|
| <0.6 | 67 | 32/7 | 41/3 | 45/1 | 3/18 | 30/18 | 34/5 | 42/4 |
| 0.6-1.5 | 32 | 17/0 | 24/0 | 27/0 | 9/2 | 26/2 | 17/2 | 22/3 |
| 1.5-3 | 29 | 9/1 | 21/0 | 20/0 | 10/3 | 19/3 | 9/2 | 22/2 |
| >3 | 22 | 10/1 | 15/0 | 17/0 | 5/1 | 17/1 | 10/1 | 15/0 |

ms per frame (median, M1 Python, loaded): eh 3.5, ef 12.5, rv 4.9

## D. Full-frame mover search while standing (DA absolute regions, DR = regions kept by the rel43b relative test; half res s1 / full res s2)

### recall: target visible & moving (mask >= 40 px, speed >= 0.05) found, windows long enough for L

| res | L s | n windows | DA found | DR found | false movers / window DA | DR | near (<0.6 m) false / window DA | DR |
|---|---|---|---|---|---|---|---|---|
| s1 | 0.5 | 303 (tgt 110) | 88/110 | 55/110 | 0.61 | 0.07 | 0.21 | 0.02 |
| s1 | 1.0 | 294 (tgt 107) | 90/107 | 67/107 | 0.52 | 0.05 | 0.23 | 0.01 |
| s1 | 1.6 | 267 (tgt 98) | 82/98 | 63/98 | 0.61 | 0.04 | 0.23 | 0.01 |
| s1 | 3.0 | 205 (tgt 60) | 38/60 | 29/60 | 0.80 | 0.01 | 0.29 | 0.00 |
| s2 | 0.5 | 303 (tgt 110) | 86/110 | - | 0.40 | - | 0.17 | - |
| s2 | 1.0 | 294 (tgt 107) | 90/107 | - | 0.42 | - | 0.20 | - |
| s2 | 1.6 | 267 (tgt 98) | 81/98 | - | 0.59 | - | 0.25 | - |
| s2 | 3.0 | 205 (tgt 60) | 38/60 | - | 0.79 | - | 0.34 | - |

### recall by target distance (s1, longest available L per window)

| dist | n | DA found | DR found |
|---|---|---|---|
| <0.6 | 17 | 9 | 3 |
| 0.6-1.5 | 38 | 31 | 20 |
| 1.5-3 | 52 | 33 | 24 |
| >3 | 18 | 4 | 4 |

### (3) candidate rejection by the full-frame result (fix windows, s1, longest available L)

| candidate | n | rejected DA (no region on it, a region elsewhere) | rejected DR | region on candidate DA |
|---|---|---|---|---|
| F | 87 | 21 | 1 | 2 |
| Tm | 6 | 1 | 0 | 3 |
| Ts | 2 | 1 | 0 | 1 |
| Tx | 2 | 2 | 1 | 0 |

ms per frame pair (registration + tile motion, median): s1 15.2, s2 26.9

