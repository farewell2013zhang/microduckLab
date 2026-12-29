# T31b handoff (design 055, doc §68) - fb60 output prior + wrong-lock cuts (trust30 chain) together, twin + sim (offline only)
Status: IN PROGRESS (2026-12-15). OFFLINE only: no GPU, no robot, no training, no online twin runs, no sub-agents. h2 = c3m3 unchanged.
PY=~/MicroduckLab/.venvs/vision-sim/bin/python. `df -h ~` before each batch, stop below 8 GB. At most 2 runs in parallel.
Goal (user idea): one change that raises kept3 (fb60 = §57 (b) form, T = 6 s, FUSE=b:0.9870:0.95, NOT re-tuned) + changes that cut wrong
locks (T29/T30 switches), so that BOTH kept3 and AW/trk improve vs c3m3 on twin AND sim.

## Code (all new files in t31b; t24/t29/t30/t31 untouched except ToF npz caches re-made in t29/cache as T30 did, deleted at the end)
- trk_r31b.py = copy of t30/trk_r30.py (trust30 chain: TOFV/NUQ/NUQR/NUD/NUQT; FUSE via t24/prior_rt24 on the net cache-miss path), OUTD t31b/out.
  The fused net output does not depend on tracker state (prior ungated) -> one fused cache per twin rec (t31b/cache_fb60), built once
  (cache miss), read by every fb60 arm. score_h31b.py (= score_h30, out t31b/sc), rp31b.sh (= rp30.sh, base env c3m3, NETCACHE overridable).
- trk_s31b.py = t31/trk_s31.py with trust30 (NUD), OUTD t31b/out, ToF never loaded (sim has no ToF). sc31b.py (= sc31, t31b/out -> t31b/sc),
  run31b.sh (= run31.sh with these, textures t31b/tex). Sim fused cache t31b/cache_fb60s (built by the first sim arm).
- fin31b.py TWINARM SIMARM (twin vs c3c rows = c3m3, recording bootstrap; sim vs t31 c3m3 per domain + ALL, E and S, sequence bootstrap;
  behaviour proxies), pick31b.py (rule below), draw31b.py (new wrong locks / lost kept of BEST), cmp31b.py (full-length row diff, lengths must match).
- Smoke (before any result): trk_r31b c3m3 off t9b_l_s37 300 rows vs c3c 0 diffs; trk_r31b c3r + FUSE=fb60 cache miss 300 rows vs T24
  t24/out fb60 rows 0 diffs; trk_s31b c3m3 off (simrec carpet_rolling_s300 E) vs t31 c3m3 rows 0 diffs; sim cache miss FUSE=0 (t13c s6000 S)
  = t31/cache bitwise and rows 0 diffs; sim FUSE=fb60 changes q_lo (mask px +18 %); fb60+d4 runs on sim without ToF.

## Gates (in the queue, before any arm result; any failure -> FAIL)
G1 all off: trk_r31b c3m3 env, t19 cache, t9b_l_s37 full length == t29 c3c rows (0 diffs).
G3 trust arms, FUSE off, t9b_l_s37 full length: tof / nt4 / b4 == t29/out rows; m5a3 / tm5a3 == t30/out rows (0 diffs); d4 (rows deleted in
   T30) scored and its frames npz (trk/vis/on) == t30/sc d4 arrays.
G2 fb60 + trust off: the fused-cache builder = c3r env (as T24) + FUSE=b:0.9870:0.95, cache miss, all 12 recs full length == T24 t24/out fb60
   rows (0 diffs) -> the T24 code path is reproduced exactly; arm f60 = same cache + c3m3 env.
Gsim: trk_s31b c3m3 FUSE off, first sequence of each of the 5 domains, E and S == t31/out c3m3 rows (0 diffs).

## Arms (written before any result; arms31b.txt: name | trust flags | sim arm). All = c3m3 + fb60 (FUSE=b:0.9870:0.95, fused cache).
| arm | trust flags | sim arm (ToF not simulated -> ToF part dropped) |
|---|---|---|
| f60 | - (fb60 alone) | f60 |
| f60tof | TOFV=0.6931:0.6931:0:3 | f60 |
| f60m5a3 | NUQ=0.3 NUQR=5 | f60m5a3 |
| f60nt4 | NUQ=0.5 NUQR=4 | f60nt4 |
| f60d4 | NUQ=0.5 NUQR=4 NUD=1 | f60d4 |
| f60tm5a3 | NUQ=0.3 NUQR=5 + TOFV | f60m5a3 |
| f60b4 | NUQ=0.5 NUQR=4 + TOFV | f60nt4 |
Stage 2 (optional, automatic, only if disk >= 10.5 GB free then): fb30 (FUSE=b:0.9742:0.95, own fused caches cache_fb30 / cache_fb30s)
versions f30* of the TOP2 arms from pick31b (passing arms by twin kept3 gain; filled with arms with twin AW mean < 0 by kept3 gain).
Baseline c3m3 (twin rows t29 c3c; sim t31/sc c3m3). On sim, tof arms reduce to their non-ToF part (f60tof = f60 etc.): the ToF part is judged on twin only.

## Rule (fixed before any result)
An arm PASSES if: twin kept3 diff CI lower > 0 AND twin AW/trk diff mean < 0 with CI upper < +1 (12 tuning recs, recording bootstrap 95 %,
4000, seed 0); AND in every sim domain (simrec, simreal, photo, style, t13c) and in the pooled ALL-sim row, for E and for S separately:
kept3 diff CI lower > -2 AND AW/trk diff CI upper < +2 (sequence bootstrap). BEST = passing arm with the largest twin kept3 mean gain.
If none passes, the arm with the largest twin kept3 gain is drawn (marked "not passing"). Behaviour proxies (tracking %, first lock, relock,
false-blob chains §57.6 on the fused cache) reported; large changes flagged as closed-loop risk. Robot cost: warp+fuse per net frame
(time24-like, taskpolicy -b) and tracker+trust ms of BEST vs c3m3 (t9b_l_s37 3000 fr, taskpolicy -b); robot ~ E-core x2.5-3.

## Phase log
- 2026-12-15: read §57/58/62.13/64/65/66 + code; wrote code + smoke (above); HANDOFF written; q31b.sh next.
- 13:55 q31b.sh started (nohup, pid 20836; log logs/q31b.out, lanes logs/laneA.out / laneB.out). Gsim 10/10 0 diffs at 13:55.
- 14:03 G1/G3 7/7 0 diffs (full 10597 rows; d4 via score arrays). G2 builder started.
- 14:42 G2 12/12 0 diffs vs T24 fb60 rows (full length). Twin arms started; sim f60 E done 14:20.
- 16:16 stage 1 done: NO arm passes (pick31b.txt). Stage 2 failed at start (cache_fb30 dirs not created = my bug); 16:18 q31b2.sh resumes stage 2 (f30nt4, f30b4; sim f30nt4) + draws/timing/cleanup.
- 17:19 Q31B DONE (q31b2 resume). RESULT: NO arm passes (BEST NONE; res/pick31b_all.txt). f60 twin kept3 +3.17 [-0.04,+6.40], AW +3.66;
  trust switches trade kept3 back for AW on the same line (f60b4 +0.55/-2.63, f30b4 -0.28/-4.29); sim fails for fb60 itself
  (ALL E AW +2.46 [+1.28,+3.85]; simrec S kept3 lo -10.3, AW hi +10.1). Draws of f60 in draw/. Design doc §68 written. T31b CLOSED.
