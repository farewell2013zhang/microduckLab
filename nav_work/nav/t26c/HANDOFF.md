# T26c handoff (design 055 §61) - online twin check of T26b v3 (image camera-step check, past movers masked, wide mask, tex skip)
Status: IN PROGRESS. No sub-agents, no GPU, no robot, no training. Twin only. h2 c3, net Be7f, TRUTH=v19.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. One twin at a time.
Main's decision: v3 offline vs c3r AW/trk -15.4 [-22.4,-8.0] 11/12, vw -2.8 [-4.6,-1.0] 10/12, kept3 +0.0 [-3.0,+2.9] -> confirm online.

## Code
- trk_live26c.py = t18/trk_live17.py + MSF (t26b v3 code, same as t26b/trk_r26b.py; default off). `diff -w` vs trk_live17: only 5 old
  lines touched (STAMPS env .get, `if track` -> `if track and hd is not None` (hd always set live), sendto skipped in REPLAY, row dict
  merge for 'i' / 'sf' / 'sf_ms'); everything else are inserted blocks guarded by MSF / REPLAY. REPLAY=TAG R8=1 = the same per-frame code on
  a recording (offline REALSTEP=real steps, 8-bit net cache rounding) for the 0-diff checks (chk26c.sh, cmp26c.py, qchk.sh).
- v3 env: MSF=pc MSF_MASK=1 MSF_CAP=4 MSF_BOX=0.25 MSF_BIG=0.02 MSF_TEX=0.0586.
- Online toolchain = t21 copies repointed to t26c (run_t26c.sh shebang line 1, post21.sh, sync/truth/conv/score/why/table, truth21,
  score_h21, mkmov, mover_t21); fin26c.py = fin21 + kept3 + rule; draw26c.py; time26c.py; q26c.sh = whole queue (DONE/FAIL marker).

## Seeds
mkmov 139-152 (res/movers.txt): used 139 140 141 142 143 144 145 147; SKIPPED 146 (start 0.27 m from a no-go zone; also 148 0.25 m, not needed).

## Decision rule (written before any online result)
ADOPT v3 into the h2 online config if ALL hold (8 paired seeds, seed-bootstrap 95% CI of v3 - base):
 (1) AW/trk (v19) lower: mean < 0 and CI upper < 0;
 (2) kept3 not clearly worse: CI lower bound > -3;
 (3) no extra falls and no extra penalised collisions (sum over the 8 v3 runs <= sum over the 8 base runs, each).
Otherwise NOT ADOPT, and describe the trade (vw / kept / kept3 / AW/trk / in-view / coverage / falls / pen).

## Phase log
- checks started (qchk.sh): v3 replay vs t26b/out v3 rows, off replay vs t19/out c3r rows, t9b_l_s37 full length. Smoke 120 fr: 0 diffs.
- checks DONE: v3 replay vs t26b v3 rows 10597/10597 0 diffs; off replay vs t19 c3r 0 diffs (res/chk26c.txt). q26c restarted after mkdir runs (first try failed: log dir missing, no run made).
- 09:22 Q26C DONE. 16 runs, 0 falls, 0 pen, 0 skipped frames.

## FINAL (2026-12-13) - T26c CLOSED: NOT ADOPT (design doc §61)
| metric | base | v3 | d [CI] | v3 lower n/8 |
|---|---|---|---|---|
| vw19 | 24.6 | 20.3 | -4.3 [-23.4,+11.2] | 4 |
| kept19 | 40.4 | 35.1 | -5.2 [-14.3,+4.1] | 5 |
| kept3 | 46.9 | 39.2 | -7.7 [-17.3,+2.7] | 6 |
| AW/trk19 | 70.8 | 68.5 | -2.3 [-17.7,+13.2] | 4 |
| tracked | 26.8 | 16.3 | -10.5 [-20.8,-2.8] | 6 |
| in view | 9.9 | 9.9 | -0.0 [-4.5,+4.0] | 3 |
| coverage | 37.6 | 40.5 | +2.8 [-3.2,+10.1] | 4 |
Rule: (1) AW CI crosses 0 FAIL, (2) kept3 lower -17.5 FAIL, (3) falls/pen 0/0 OK -> NOT ADOPT. h2 unchanged, no Rust port.
Timing res/time26c.txt: E-core proxy sf 8.7 ms mean (p95 13.5); live twin 1.9 ms. Draws: draw/v3_longest_wronglock_t26cv_l_s142_f5908_n584.jpg,
draw/v3_longest_lostkept_t26cv_l_s142_f5368_n72.jpg, draw/v3_worse_kept3_by26.6_t26cv_l_s145_f6426_n54.jpg.
Deleted: frames, score draw dirs, chk replay rows (kept chk/ecore_v3.jsonl). Kept runs logs/rows, truth/, res/, draw/, logs/.
