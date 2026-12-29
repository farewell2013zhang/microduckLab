# T21 handoff (design 055 §54) - re-check of T13a-T18 online conclusions with the shebang-fixed run script
Status: DONE 2026-12-12 (design §54). h2 not changed. 24 online runs (seeds 130-137), all follow flags on, 0 falls, 0 skipped frames.

## Task 1: online conclusions T13a-T18 that ran under the broken scripts (follow env = FOLLOW=1 only)
Broken copies (comment on line 1, "#!/bin/zsh" on line 2 -> /bin/sh): t13a/run_t13.sh, t13c/run_t13c.sh, t13d/run_t13.sh,
t14/run_t14.sh, t16/run_t16.sh, t17/run_t17.sh, t18/run_t18.sh. Pre-T13a (t11, t12b, t9, t8) and t13b/run_t13b.sh had line-1 shebangs.
| round | online comparison (seeds) | conclusion | offline support? |
|---|---|---|---|
| T13a §46a | h2 vs h2+c3 (63 64 67 68 70 71) | c3 ADOPTED: kept +16.2 [+7.2,+28.9]; vw -7.7 [-19.3,+7.1]; cov -2.7 | yes for kept (12/12, 34.4->44.7); vw only 13.4->13.0 (8/12) |
| T13d §46d | c3 vs c3+SHW hwD (72-78) | SHW/TRX not adopted (both CIs cross 0) | offline already one-for-one (vw -0.5 / kept -0.6) -> stands on offline |
| T14 §47 | c3 vs c3+hAw (87-95) | HLD not adopted: vw +6.9 [-0.3,+12.6], kept -5.0; "closed-loop fresh locks eat the slide gain" | NO: offline hAw was better (vw -1.9, kept -1.1) -> rested on online |
| T16 §49 | (T14 runs re-scored) | "online 87% of tracked frames are wrong (AW/trk)", in-view 5-6% | metric numbers only; nav-dependent -> re-measured here |
| T18 §51 | c3 vs c3+DEC d20+CONF k:2:1 (106,108-114) | trade-off -> user decision: AW/trk -22.7, kept -9.8, cov +12.9, in-view +2.7, 1 fall (s112) | offline also a trade-off (T18 d20, T19 dc3 kept 0/12); cov/in-view/fall are online-only (and the fall had no dropsafe) |
T15/T16/T17/T19: no online runs. T20 part B: fixed script (t20/run_t20.sh).

## Task 4 (done): shebang moved to line 1 in the 7 broken copies above (line 1 <-> line 2 swap only; sorted-line diff = 0).

## Toolchain (t21/)
- mkmov.py / mover_t21.py: leashed movers for fresh seeds 130-137, 139-142 (138 skipped: start 0.24 m from a no-go zone).
- run_t21.sh = t20/run_t20.sh with t21/runs + t21 movers (binary target_t20, FOLLOW_DM passes through).
- q21.sh: whole queue (t21b = h2 c3; t21p = pre-T13a T11 h2 with APP; t21m = h2 + FOLLOW_DM=0.3:0; t21d = h2 + DEC=d:20:2 CONF=k:2:1),
  REC=1, post21.sh (t18 post chain copies + truth v19 via truth21.py / score_h21.py), draw17 live (2 longest per type + 1 inv), frames deleted
  unless a fall / missing score. fin21.py SEEDS ARM... = paired seed bootstrap vs t21b -> res/fin_*.txt. DM counts res/dm.txt.

## Phase log
- P0: Q1=1 q21.sh = t21b s130 alone to check the post chain.
- P0 (t21b s130): run + post OK (follow env logged with all flags incl. FOLLOW_DROPSAFE=1 FOLLOW_REV2=1; truth v19 changed 0-0.5 m frames only).
  why_17.py still pointed at t18 -> no why/draws; frames were already deleted -> files moved to runs/old_q1, s130 base redone in the queue.
  Fixed why_17.py O=t21; q21.sh now deletes frames only when the tag is in why_13l_live.json.
- P1: full queue started (q21.sh, log logs/q21.out).
- P1 done 00:42 (logs/q21.out). Results res/fin_p.txt (b vs p, 8 seeds), res/fin_md.txt (m, d vs b, 4 seeds), tables res/table_*.txt, res/dm.txt.

## Results (truth v19, mean of per-seed values, paired seed bootstrap 95% CI)
c3 effect = t21b (h2 c3) - t21p (pre-T13a T11 h2 + APP), 8 seeds 130-137 (signs flipped from fin_p.txt):
 kept +10.7 [+2.5,+18.8] (c3 higher 6/8) | vis-wrong +5.6 [-2.0,+12.7] (c3 higher 6/8; pooled 23.8% vs 19.4%) | AW/trk +5.7 [-0.6,+12.8] (6/8)
 tracked% +10.6 [+5.8,+15.1] | coverage -3.3 [-7.8,+1.3] | in view +1.9 [-0.7,+4.9] | falls 0/0 | pen 2 (b s136) / 0.
 -> c3 kept gain STANDS. T13a's "vw -7.7" does NOT stand (now +5.6, CI just crosses 0): with follow flags on, c3 is a kept-vs-wrong-lock trade.
t21m (FOLLOW_DM=0.3:0) - b, 4 seeds: margin fired only on s131 (8 walk refusals, dm [0,8,0]); s130/132/133 had 0 events = same config as base,
 so these pairs are a base-vs-base repeat: kept per-seed swing up to -21.5 (s132 37.4 -> 15.9) = closed-loop noise. kept -4.7 [-15.4,+3.6],
 vw +10.9 [-6.5,+27.9], min drop +0.57 [-0.15,+1.30], falls 0/0, pen 1 (s131). No measurable effect -> not adopted (harmless; flip limit was the T20 harm).
t21d (DEC=d:20:2 CONF=k:2:1) - b, 4 seeds: kept -10.0 [-15.8,-6.1] (4/4), vw -7.4 [-9.7,-5.6] (4/4), AW/trk -18.8 [-45.9,+8.3], tracked -12.1,
 coverage -6.9 [-23.2,+8.2] (T18 said +12.9), in view +0.9 [-6.9,+11.5] (T18 +2.7), falls 0/0. Still a trade-off; T18's nav gains do not reproduce.
Reference: base h2 with flags on: in view 8.6% (T18 c3 5.3%), AW/trk 69% (T16/T18 "86-87%"), search 83%.
## Wrong-lock drawings (original|result; before | WRONG | +10; green truth, red lock): draw/wrong_types_live_{t21b,t21p,t21m,t21d}/ (41/39/21/19 files)
 longest: t21b/inv_t21b_l_s134_f6397_vw455_n455.jpg (mem@ relock onto a static red column during a turn, held 455 frames = T17 "memory copies a wrong lock"),
 t21b/inv_t21b_l_s130_f2975_vw167_n167.jpg, t21p/inv_t21p_l_s134_f8213_vw140_n140.jpg, t21m/inv_t21m_l_s131_f8809_vw228_n228.jpg, t21d/inv_t21d_l_s131_f10194_vw78_n78.jpg. No falls -> no fall drawings.
## Which earlier conclusions stand
- T13a c3 adoption: kept part stands; wrong-lock part reversed -> PENDING USER: keep c3 (kept +10.7) accepting more wrong locks (+5.6 vw, +5.7 AW/trk)?
- T13d SHW not adopted: stands (offline was one-for-one anyway). Not re-run.
- T14 HLD (hAw) not adopted: rested on broken online runs (offline was better) -> NOT re-checked here; candidate for a re-run (pending).
- T16/T18 "87% of tracked frames wrong": now 69% (flags on). T18 DEC+CONF: still a trade-off, but coverage +12.9 reversed to -6.9 (CI crosses 0) and the s112 fall
  (no dropsafe then) did not recur with dropsafe on (T20 s112, T21 0 falls) -> PENDING USER (as before, new numbers).
## Pending user decisions
1. c3 trade (above). 2. DEC+CONF trade (above). 3. Re-run T14 hAw online with the fixed script? 4. FOLLOW_DM margin-only: harmless but no effect shown; adopt as a safety default or not.
