# T42b spot ban with colour-change test — HANDOFF / rules written BEFORE any result (2026-12-18)

## Change (user rule 2026-12-18: "禁区必须在那个位置没有出现颜色变化才实行，如果有变化得判断是不是运动物体")
T42 unchanged (trigger 45 deg/s, fixation controller FOLLOW_FIXATE=1 target_t42, colour-edge evidence, verdicts, priorities,
holds, FIXATE=45:20:4:1.6:0.25:3:6:turn:0.05) except the ban after a 'still' rejection:
- Ban = the SPOT (rejected candidate's half-res mask carried by the frame homography + its floor foot point 0.3 m), not the
  +-6 deg world-direction column. Life 3 s max as before.
- Reference appearance = half-res colour at the rejection. Every frame while a spot lives: reference warped to now (box + margin),
  colour residual outside the reference 3x3 min..max, noise unit = ring median, changed share in the spot -> same / chg / unk.
- New lock in a spot: chg -> judged by the T42 moving-object test (forced candidate = fixation + evidence): move -> reported + spot
  lifted; still -> rejected (new spot); cannot tell -> reported. same -> banned (hidden + dropped) as before. Spot untestable
  (out of view / occluded / too few pixels) -> cannot tell -> no ban (normal T42 path).
- Flag `BAN42B=K:FR:NMIN:FOOT_M:DMIN` (t42b/fixate42b.py, hooked in t34/trk_live34.py next to FIXATE; default off). No Rust change.
- Check: flag off and FIXATE-only (T42 mode) REPLAY t9b_l_s37 2500 frames vs t42b/trk_live34_before.py: 0 row diffs required
  (t42b/res/chk_off.txt).

## Tuning (seeds 256 257 258 259, unused: none in t34/runs; at most 2 rounds)
Look at decision counts (stats42b.py): banned re-births right (banned_T) should fall a lot vs T42's share, banned wrong
(banned_F + chg:rej_F) should mostly stay; also chg:ok_F / chg:unk_F / bpass_F (wrong let through) and per-frame ban-test ms.

## Adoption rule for the 24 pairs (fixed before any 24-pair result) — same as T42 §79
Arm t42g (FIXATE as T42 + chosen BAN42B + FOLLOW_FIXATE=1, target_t42) vs base t34s, seeds 214 216 217 218 219 220 222 224 226 227
228 229 230 232 233 234 236 237 238 239 240 241 242 246, finl40.py seed bootstrap 95 % CI of per-seed differences. ADOPT only if all hold:
1. AW/trk (awt19) CI upper < 0;
2. kept3 non-inferior: CI lower > -5;
3. no extra falls (arm <= base) and no extra penalised collisions (arm total pen events <= base total).
If promising but unresolved (AW mean <= -5 and kept3 mean >= -2, CI not meeting 1 or 2): 24 more pairs on new unused seeds, pooled, same rule.
Also reported (not part of the rule): t42g vs t42f paired (effect of the ban change alone), tracking %, search %, per-decision counts
(stats42b.py: banned right / wrong, chg -> move / still / cannot tell, bpass), ban-test ms per frame.

## Progress
- 2026-12-18 ~09:40 (agent 1 handing back at ~120k context; a fresh agent continues from here).
- Done: t42b/fixate42b.py (FixateB, subclass of t42 Fixate, frame() copied with the spot ban; logs per spot per frame
  [dt, same|chg|unk, half-res box, changed share, ring noise, n px]; summary bz_ms = ban-test ms per frame; also log-only 'wasban'
  recs = births the old +-6 deg column ban would have dropped but the spot ban did not). Hook in t34/trk_live34.py (2 guarded
  lines, backup t42b/trk_live34_before.py; t42/fixate42.py untouched, copy fixate42_before.py).
- Check OK (res/chk_off.txt): flag off 0 diffs, FIXATE-only (T42 mode) 0 diffs; BAN42B smoke: 1 spot, 19 re-births all 'same' ->
  banned, ban test p50 1.3 ms / p90 1.5 ms per frame (M1, Python, only while a spot lives).
- Labels (coordinator 2026-12-18, in stats42b.py; also clip42g.py): T -> 'H' huge box (w > 360 or h > 640: never right),
  'Tm' right on moving target (> 0.05 m/s), 'Ts' right on stopped target only if stopped < 3 s AND seen moving (in view) >= 0.5 s
  in the 3 s before it stopped, else 'NT' not-target (neither right nor wrong). Episodes: remove_ep_CL = rej/banned of class CL
  merged within 3 s and 10 deg. T42 24 pairs relabelled (res/stats42f_relab.txt): real right removals 43 = banned Tm 29 + Ts 5 +
  rej Tm 9 (episodes Tm 13, Ts 3); banned_F 632, banned_NT 73, banned_H 49.
- Running: nohup qt42b.sh t42t 3:0.2:20:0.3:12 QT1 (tuning round 1, seeds 256-259, frames kept; runs 256 257 done at 09:20)
  -> res/stats_t42t.txt, marker logs/QT1.DONE|FAIL. (t42v queue had finished before it started.)
- NEXT: read res/stats_t42t.txt: compare banned_Tm/Ts share vs T42 (T42 24 pairs: 34 right banned of ~710 labelled banned), banned_F +
  chg:rej_F should stay high; chg:ok_F / chg:unk_F / bpass_F = wrong let through; wasban_* = births saved from the old ban. Optional
  round 2 (arm t42w, e.g. FR 0.3 or DMIN 16 if too many wrong let through; FR 0.1 if right still banned). Then launch
  `nohup ./q42b.sh BB > logs/q42b.out 2>&1 &` (24 pairs arm t42g, ql42bp.sh = ql42b.sh + per-run clip42g.py --prune: frames
  kept only -3..+3 s around key events ban_T/rej_T (moving, normal box), chg_F, bpass_F; events in res/events_TAG.json) ->
  res/finl42g.txt (vs t34s), res/finl42g_vs_t42f.txt, res/stats42g.txt, marker logs/Q42B.DONE|FAIL (~5 h). Apply the rule above,
  clips: `python t42b/clip42g.py t42g_l_sNNN ... --max 3` (H.264, never overwrites, t42b/draw/), design doc §81, delete remaining
  frames after clips. Do NOT edit ql42b.sh while a queue runs it (zsh reads scripts incrementally).
- 2026-12-18 09:47 (agent 2): QT1 done (res/stats_t42t.txt): per run wrong banned 9.3 + chg:rej_F 1.8 (T42 26/run banned_F);
  right banned 5 Tm all one burst in s256 right after a T42 rej_Tm (re-births 60 ms later, spot 'same' - cascade of the T42 test
  error, not the spot test); right removal episodes Tm 4 / Ts 1 (3 of them plain rej_Tm). chg hits 23, all wrong (3 ok, 8 rej,
  11 unk): 14 wrong let through (chg:ok/unk_F 12 + bpass 2), shares at hit 0.2..0.54. ban test p50 0.5-1.2 / p90 2-3.1 ms.
  Round 2 running: qt42b2.sh (= qt42b.sh seeds 260-263) arm t42w BAN42B=3:0.35:20:0.3:12, marker logs/QT2.DONE|FAIL ->
  res/stats_t42w.txt. Decision: use FR 0.35 for the 24 pairs unless round 2 shows right (Tm/Ts) banned via spot or wrong let
  through per run not lower than round 1 (3.5/run); else FR 0.2.
  Also new: t42b/k3dec42.py ARM.. = kept3 decomposition (coordinator request): t34s on 45.3 wrong 12.4 other 42.2;
  t42f on 38.1 wrong 5.8 fix-on 3.7 fix-else 2.1, no lock <3 s after fix 11.5 (unk 5.0, banned 2.7, rej 2.2, ok 1.5).
- 13:25 round 2 (t42w FR 0.35): seed 263 hung (no mover file; coordinator killed it), partial files removed; 3 seeds 260-262 ->
  res/stats_t42w.txt: wrong banned 40 (13/run), wrong let through 1 (0.33/run vs 3.5 in round 1), right banned 1 Tm (share 0.03,
  then 0.42 -> next re-birth passed as unk, so not an FR effect), chg:unk_Tm 1 passed. ban test p50 0.4-0.6 / p90 1.8-2.3 ms.
  CHOSEN BAN42B=3:0.35:20:0.3:12. Guards added to ql42bp.sh (backup ql42bp_before_guard.sh): fail at once if mover file missing;
  kill + fail if twin socket duck-a.sock not fresh within 60 s (startup ~6 s). q42b.sh also runs k3dec42.py -> res/k3dec42.txt.
  13:27 launched nohup ./q42b.sh 3:0.35:20:0.3:12 (24 pairs t42g) -> logs/Q42B.DONE|FAIL (~5 h).
- 16:40 RULE CHANGE (user via coordinator): verdict = fair keep under MASK truth (t42g - t34s, 24-pair bootstrap CI lower > -5)
  AND AW/trk under mask + right-lock label rule (maskL, CI upper < 0) AND no extra falls/penalised hits; kept3 only for reference;
  report old-box and mask side by side. After Q42B.DONE run: cd seg44 && nice -n 19 ./q44.sh (adds t42g, res/rescore44.txt).
- 17:50 qpost44.sh (waits Q42B, runs seg44/q44.sh, fin44b.py -> res/fin44_t42g_vs_{t34s,t42f}.txt), marker logs/QP44.DONE|FAIL
- 19:10 FINISHED: Q42B + QP44 done. Verdict NOT adopted (fair keep mask -8.7 [-15.5,-2.0]; AW maskL -6.3 [-12.4,-0.2]; 0 falls/pen). §81 written (backup track_nav_design_before81.md). Clips t42b/draw/vid_*_t42g_*.mp4 (11). All t42g/t42t/t42w frames deleted.
