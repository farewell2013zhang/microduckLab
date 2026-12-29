# T42 stop-and-look (fixation confirmation of new locks) — HANDOFF / rules written BEFORE results

## State
- Sidecar: t34/trk_live34.py flag `FIXATE=HI:LO:WIN:TMAX:THR[:BAN_S:BAN_DEG:MODE:CMIN]` (module t42/fixate42.py), default off.
  Backup t42/trk_live34_before.py. Flag off REPLAY t9b_l_s37 2500 frames: 0 row diffs (t42/res/chk_off.txt).
- Controller: vision-rs vnav-twin follow.rs / main.rs flag `FOLLOW_FIXATE=1` (+ FOLLOW_FIXATE_MAX 1.5 s), default off,
  binary nav_work/target_t42 (built from the same sources as target_t20 + the guarded T42 code; backups t42/*.before_t42).
  Flag off: `fixate_apply` returns at once; the only other change is parsing an optional "fix" field -> identical behaviour,
  so the T39 baseline t34s (target_t20, same live config) is reused as the 24-pair base.
- Evidence = colour-edge motion test (user clarification 2026-12-17, see fixate42.py `_evidence`).

## Tuning (seeds 248 250 251 252 253 255; unused, > 246; 249 / 254 skipped: start in a zone margin)
- Offline calibration first: probe mode on 6 new-set twin recordings (t42/probe42.sh) -> per-still-frame evidence vs truth
  (on / W) -> choose THR (moving share) and CMIN so that W still-frame verdicts are mostly 'still' and on-target frames
  mostly 'move' / cannot tell.
- Round A online (log only, THR < 0): behaviour cost of fixating alone + labelled evidence under real fixations.
- Round B online (chosen THR): behaviour + fixation clips / pictures.

## Adoption rule for the 24 pairs (fixed before any 24-pair result)
Arm t42f (chosen FIXATE + FOLLOW_FIXATE=1, target_t42) vs t34s, seeds 214 216 217 218 219 220 222 224 226 227 228 229 230 232
233 234 236 237 238 239 240 241 242 246, finl40.py (seed bootstrap 95 % CI of per-seed differences).
ADOPT only if all hold:
1. AW/trk (awt19) clearly down: CI upper < 0 (aim: mean <= -10);
2. kept3 non-inferior: CI lower > -5;
3. no extra falls (arm falls <= base falls) and no extra penalised collisions (arm total pen events <= base total).
Report: tracking %, search %, time to first right lock, number / duration of fixations, confirm / reject / cannot-tell counts.
If promising but unresolved (AW mean <= -5 and kept3 mean >= -2, CI not meeting 1 or 2): run 24 more pairs (both arms) on new
unused seeds > 246 and pool (48 pairs), same rule.

## Progress (2026-12-17 20:30)
- Final config FIXATE=45:20:4:1.6:0.25:3:6:turn:0.05 (README.md for every decision). Tuning done (README), pictures/clips in draw/.
- 24-pair batch running: q42.sh (chk re-check -> ql42.sh t42f -> res/finl42.txt + res/stats42f.txt), marker logs/Q42.DONE|FAIL.
  T41 had finished before the start (no load issue).
- Left: apply the rule above to res/finl42.txt (kept3, awt19, falls, pen; tracking trk19, search), fixation stats (stats42f.txt),
  first-right-lock time base vs arm, draw 24-pair errors only if frames kept (fell runs), design doc §79, memory line, final report.
