# T34 HANDOFF (design 055, doc §70): static-object memory for h2 (c3m3, net Be7f), offline only
Status: IN PROGRESS (2026-12-15). OFFLINE only: no GPU, robot, online twin runs, training, sub-agents. PY=~/MicroduckLab/.venvs/vision-sim/bin/python.
`df -h ~` before each batch (stop < 8 GB); <= 2 runs in parallel; earlier t* dirs untouched (new files only; ToF cache redirected to t34/cache_tof).

## Design (written before any arm result)
smem34.py (class StaticMem; flags default off; off = c3m3 rows):
- Each raw net blob (quarter res, before the epi gate) -> ground-contact pixel (lowest row, median column) -> ray -> floor plane of the frame
  (normal/height = the floor the epi homography uses) -> 3-D point in the current camera; carried every frame by the camera step
  (X' = rel X + stp; REALSTEP real on twin, E/S on sim). No anchor (above horizon / > 8 m) = never tracked, never static. Gap = forget all.
- Association in the image: carried track point projected vs blob ground pixel, gate SMGP (24) + 0.5 sqrt(blob px) px, greedy.
- Known frames only (camera turned <= SMR = 5 deg since the last net frame): fast-turn net frames create / update nothing (match only for veto).
- Motion evidence (once seen -> track 'moved' for good, never static): epi >= max(TE, SMA*q99) on >= 2 of the last 4 known observations;
  drift within an 8 s window (normalised: along the ray SMD + SMDA r^2/h [ground-anchor depth error], across SMD + SMDF r);
  ToF moved cell on the blob (SMTOF=1, twin); trusted lock / SHOLD remembered target overlapping >= 30 % of the blob (SMLK=1: a seen-moving
  target that stops keeps its history); hand-over to a new track within 1.5 gates of a moved track that vanished <= 0.5 s ago.
- Observed time = sum of known net-frame intervals (<= 0.6 s); ToF 'still' on the blob counts double (SMTOF=1). STATIC = not moved and obs >= Ts.
- Static blobs: veto (SMV=v): removed from the (epi-gated) net mask that APP / trust (ACQ chain, SHOLD) / tracker see, epi zeroed -> no route can
  birth a lock on them; penalty (SMV=p): epi / 8 on the blob (SML=ln 8) -> every trust route needs 8x the epi.
- Tuning on twin only (design iterations on t9b_l_s42 / t9f2_l_s42 smoke: radial anchor uncertainty, image association, windowed drift,
  stricter hand-over) - sim held-out and long sim not looked at before the arm runs.
Files: trk_r34.py (twin, = t30/trk_r30 + hooks), trk_s34.py (sim, = t31b/trk_s31b + hooks + sim34), sim34.py (long domain), gen34.py (long
sequences), sc34.py, score_h34.py, rp34.sh, run34.sh, fin34.py, cmp34.py, mk34.py (makes trk_*34 from the earlier files).

## Long sim sequences (gen34.py)
24 x 60 s: seeds 9150-9157 (photo textures), 5150-5157 (T7t styles), 6150-6157 (T13c modes); datagen + T33 patches (stands 4-12 s, 4-8
never-moving look-alikes) + half the stands follow the target, target time warp (40 % late start 8-25 s, 1-3 pauses 3-15 s, 30 % slow x0.35),
full-res mover segmentation captured -> t34/simlong. Domain 'long' (E and S), base c3m3 run by me, NETCACHE t34/cache_long.

## Arms + rule (fixed BEFORE any arm result)
Twin: v5 v10 v20 (veto, Ts 5/10/20) p5 p10 p20 (penalty) + ToF versions tv*/tp* (SMTOF=1). Sim (E, S; 5 domains + long): the 6 non-ToF arms
(ToF arms reduce to them on sim).
Adopt-candidate: twin AW/trk diff CI upper < 0 AND twin kept3 diff CI lower > -0.5, AND every sim domain (5 held-out, E and S) kept3 CI lower
> -2 and AW CI upper < +2, AND long-sim kept3 CI lower > -2 (E and S). BEST = largest twin AW cut among passing arms.
Also: behaviour proxies, late-start (time from target start to first on-target lock) / slow-mover numbers on long, static stats (long chains
marked, time to mark, false marks on real targets), E-core cost (taskpolicy -b).

## Phase log
- 21:20 code written; gate smoke: trk_r34 SMEM off vs t29 c3c t9b_l_s37 300 rows 0 diffs. Design iterations on 2 twin recs (smoke, chk/).
- 21:33 quick twin look v5/p5 (rp34.sh) started (design sanity, same arms as the grid).
- 21:45 quick look 1 (v5, before footprint): twin AW +1.30 [+0.14,+2.79], kept3 -0.31; p5 ~0 (penalty does nothing: static blobs have epi ~0
  already, and c3m3 wrong locks on them are born untrusted, without epi). Cause of the AW rise (t9b_l_s42 +272): the tracker locked
  pieces of the vetoed yellow cube (full-res mask px between the quarter samples + split-off components) -> added (1) footprint veto
  (SMFP=1: components >= 50 % inside a static track's moved image box + 8 px, no strong epi, not on a moved track) and (2) the vetoed
  quarter cells dilated by 1 before the full-res removal. Twin-only design iteration (sim / long not looked at).
- 21:58 quick look 2 (footprint, no dilation): v5 AW +0.88 [-0.32,+2.33] kept3 -0.38; v5n (SMLK=0) AW +0.47, kept3 -0.57, chains marked
  77/147 (vs 49 with SMLK). 22:10 quick look 3 with the dilation running.
- 22:15 quick look 3 (footprint + dilation, SMLK=1): v5 AW -0.53 [-1.44,+0.48] kept3 -0.51 [-1.07,-0.15]; v5n (SMLK=0) AW -1.45 [-2.31,-0.51]
  10/12, kept3 -0.71 [-1.25,-0.29]. kept3 loss cause (t9f2_l_s39 f8866): target blob merged (quarter-res 8-conn) with a static blob right
  below it (base / shadow) -> whole component vetoed -> added: veto only px inside the static track's own box (box only from observations
  <= 1.5 x its median size).
- 22:29 quick look 4 (box-limited veto): v5 (SMLK=1) AW -0.16 [-1.09,+0.98] kept3 -0.25 [-0.81,+0.07]; v5n (SMLK=0) AW -0.85 [-1.83,+0.30]
  9/12, kept3 -0.10 [-0.76,+0.45]; chains marked 75/147 (cover 47 %, median 0.5 s from chain start) vs 48 with SMLK=1; false marks on the
  target 305 frames / 42 tracks (SMLK=0) vs 179 / 27. => DEFAULT SMLK=0 (better on both AW and kept3 on twin); the 'lock' evidence stays a flag.
  Design FROZEN here (22:31). Quick-look rows deleted; the grid below re-runs v5/p5 with the frozen code.
- 22:32 q34.sh started (nohup, log logs/q34.out). 22:33 GATES OK 11/11 0 diffs (res/gates34.txt: twin t9b_l_s37 10597 rows vs t29 c3c;
  sim first seq of each domain E and S vs t31 c3m3). Then ToF caches (t34/cache_tof) -> S1 twin 12 arms (2 lanes, ~20 min/arm/lane
  -> ~2 h) -> S2 gen 24 long seqs (2 lanes, ~1 h) -> S3 long base c3m3 E||S -> S4 sim arms picked by pick34 twin (<= 4 non-ToF arms;
  each arm E||S 5 domains + long, maybe ~40 min/arm) -> S5 pick34 final / ana34 / draw34 / timing / cleanup -> logs/Q34.DONE (or Q34.FAIL).

## HAND-OFF (context limit reached 22:35; queue RUNNING, nothing needs a decision)
Next agent: wait for logs/Q34.DONE or logs/Q34.FAIL with ONE blocking until-loop (sleep 590; note the Bash tool may move long commands to
the background after ~3 min -> then wait on the notification). On FAIL: read the last lines of logs/q34.out + the named lane log, fix,
restart q34.sh (stages resume: rp34/run34 skip scored recs; gates skip if res/gates34.txt exists; gen skips existing x34 files).
After DONE read: res/pick34.txt (rule result, BEST/DRAW), res/fin34_<arm>.txt (tables + proxies; long domain rows included),
res/ana34_<arm>.txt (chains marked / time to mark / false marks / late-start latency / slow scenes), res/draw34_<DRAW>.txt (image paths),
res/time34.txt (E-core proxy; robot ~ x2.5-3). Then write design doc §70 (Chinese, style of §64-§69) at
~/MicroduckLab/vision-sim/debug/design_055/track_nav_design.md (append after §69): design above, the four design iterations with their
quick-look numbers (twin-only tuning, all before the frozen grid), gates, arm table, rule result, proxies, risks (late start, slow movers,
false marks on targets, pose drift / fast turns = 'unknown' frames ~1/3 of twin net frames), cost, images, decision (no online run).
Known caveats to state: penalty form cannot act by construction (static blobs have epi ~0 already; c3m3 wrong locks on them are born
untrusted without epi); far blobs (> 8 m / above horizon) are never tracked; ToF arms only change 'still x2' and 'moved' evidence.
Final report (English, short) to main: gates, arm table (twin kept3/AW CIs, sim worst domain, long-sim), rule result, proxies, risks,
cost, image paths, §70 written. Kill own waiter loops at the end.

## T34-online (agent 2026-12-16): tv5 vs c3m3, 24 pairs in the twin (non-inferiority; rule fixed before results)
Rule: tv5 passes if kept3 diff CI lower > -5 AND AW/trk diff CI upper < +5 AND no increase in penalised collisions/falls attributable to tracking.
Code: mkl34.py -> trk_live34.py (= t29/trk_live29 + smem34 exactly as trk_r34; SMEM off = trk_live29). chkl34.sh = REPLAY check.
Toolchain copied from t29 with t29->t34 paths (run_t34.sh, post34.sh, finl34.py [T34 rule], segl34, drawl34 [tv5on_*], tml34, prune34, helpers,
movers 214..246). ana34l.py = online proxies + static stats + false-mark drawings. Queue q34l.sh (log logs/q34l.out, marker logs/Q34L.DONE|FAIL).
- 02:38 GATES OK (res/chkl34.txt): off REPLAY vs t28 c3c 10597 rows 0 diffs; tv5 REPLAY (live ToF rows) vs offline rp_tv5 0 diffs; SM log 592 = 592, 0 diffs.
- 02:39 pairs started (t34b then t34v per seed, T29 order). ~12.5 min/run -> ~10 h.
- 12:40 Q34L DONE (24 pairs, 0 falls). RULE FAIL: AW/trk +0.1 [-5.3,+5.4] (upper >= +5), kept3 -2.4 [-7.8,+3.1] (lower <= -5); pen 9 (base s218) -> 0.
  segl34: total wrong -1.4 %, on -5 %, mem relocks -23 %. Proxies res/anal34.txt. Images draw/tv5on_*. Design doc §70 item 10 written. chk/ + frames deleted. No waiters left.
