# T40 unified lock-birth score (BSCORE) — rules written BEFORE any result (2026-12-17)

## Gate (all birth routes: own net birth, ACQ chain force, SHOLD memory relock, coast/switch)
- Output layer only (like T39 TURNDEF): the tracker, trust, appearance learning, SHOLD run unchanged; a new lock id is not reported
  (row st 'defer', live track False) until its score p(right) >= THR; scored every frame from age 0 to age A = 15 frames (1 s);
  if it never passes by age A it stays hidden for its whole life. Reported locks are never re-gated. No hold changes.
- Features use only robot-available data (t40/bscore40.py): integrated camera pose from the sensors' step (rel, stp, floor normal/height),
  raw net mask + epi map (scs) + frame noise unit q99, lock box / route / trust counters / hits, ToF rows when present (twin), and the
  last TRUSTED earlier lock (internal state, independent of the gate -> the offline gated proxy is exact for the output).

## Labels / fit (twin NEW 12 t9n{b,f1,f2,f12}_l_s{37,39,42}, c3m3 rows logged with BSLOG, truth v38)
- Per lock and age a (0..A, frames the lock is still alive): sample with label right, weight = on-target frames of the lock from a on,
  and label wrong, weight = tracked-not-on frames (W) from a on; both divided by the number of ages of that lock.
- Models: (L) L2 logistic (lambda 1 on standardized features); (G) boosted depth-2 trees (80 rounds, lr 0.1, 16 quantile bins).
  Leave-one-recording-out. G is chosen only if its LORO frame-weighted AUC (age-0 and pooled ages) beats L by >= 0.02; else L.
  Deployed model = refit on all 12.
- Threshold: on LORO scores of the new 12 (exact output proxy), grid p in 0.05..0.95 step 0.025. Choose the threshold with the lowest
  rec-mean AW/trk among those with rec-mean fk diff >= -2.5 AND kept3 diff >= -3.0 vs c3m3; none -> the one with the smallest fk loss.

## Check sets and adoption rule (unchanged from the brief)
- Real replays with the flag: twin new 12 (tuning, in-sample), twin OLD 12 t9{b,f1,f2,f12}_l_s{37,39,42} (check), vision-sim t31 5 domains
  E/S + t34 long E/S. Metrics fair36 (kept3, fk, fk2, AW/trk, vw, tracking %), bootstrap 95 % CI over recordings / sequences.
- Go online only if: twin new AND old: AW/trk CI upper < 0 and mean <= -10 points (clearly large); fk loss mean >= -3 and CI lower > -5;
  sim (sim5 pooled and long, E and S): fk and AW not worse than 2 points (mean).
- Online (if passed): 24 pairs, seeds as T39 qA39 (c3m3 t34s reused if config identical, arm t40b); non-inferiority: kept3 and AW/trk
  diff CI bound within 5 points (kept3 CI lower > -5, AW CI upper < +5), no extra falls / penalised collisions. Adopt only if all pass.
