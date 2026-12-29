# T45 phase 1 — "stop and look" grow test (design 055, OFFLINE only, 2026-12-18)

Offline design + evaluation. No twin runs, no robot, no GPU, no paid jobs, no upstream repo changes, nice -n 19, <= 2 processes,
Python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. t42v frames (t34/runs/t42v_l_s{217,218,233}_frames) are KEPT.
Basis: design doc §84 (diag45), §82 (rel43b), §79/§81 (T42/T42b).

## Core principle (user)
Never compare only adjacent frames. Many lags (1..N frames, up to ~1 s). A real mover keeps moving one way -> its displacement RELATIVE
TO ITS OWN SURROUNDINGS grows with lag (about linear, one direction; scale change = growing/shrinking outline for motion along the ray).
Head sway / sensor play is bounded and oscillating -> displacement does not grow with lag. "Cannot tell" stays allowed.

## Design (grow45.py)
- Per new frame k (standing window): past frames k-L, L in LAGS (1,2,3,4,6,8,11,16 frames; only frames inside the look window),
  pre-warped into frame k by the sensor rotation (centres the search), dense DIS flow k -> k-L (half res full frame; full res on
  the region ROI where the region is small). Flow can follow large displacements (no +-6 px search limit as rel43b).
- Region = candidate zone (start disk + uniform-colour components touching it, as rel43b/emo43) FOLLOWED by appearance: region mask at
  k = region mask at k-1 (rotation-warped) pulled through the lag-1 flow (remap); no fixed look direction.
- Surroundings = colour edges of the outer ROI outside the zone; per lag a shift+zoom model of the ring flow (normal components, IRLS);
  noise sigma_L = robust spread of ring piece residuals.
- Region motion per lag = shift d_L + zoom z_L fitted to region edge normal-flow residuals (aperture-safe), magnitude
  m_L = max(|d_L|, |z_L| x region radius) px.
- Sway allowance a_L = f x |camera centre change (k-L -> k) across the ray| / zmin (zmin from floor contact, as rel43b).
- Frame verdict: move = m at the longest lag > max(T0, KS sigma) + a, >= 2 lags above threshold, growth ratio m(long)/m(short) >= GR,
  direction consistency (resultant of unit d_L, or zoom sign) >= DC; still = longest tested lag >= SLAG frames, every lag m_L below
  half the threshold, region edges in >= 2 directions, ring ok, not at border; else cannot tell.
- Window verdict (0.5 s / 1.0 s): over frames with longest lag >= LDEC: move if >= 2 move frames and move >= still; still if >= 2
  still frames, no move frame and still >= half; else cannot tell.
- Look procedure (offline emulation): window 0.5-1 s from the first standing frame; candidate followed; full-frame search in parallel
  with the same grow test (per 8 px tile residual vs a local median of the flow field, growth + consistency, tiles in >= 2 frames ->
  regions -> each region re-checked with its own ring); old lock NOT dropped (cannot tell -> keep old lock / baseline report).
  Candidate rejected = 'still', or (reported separately) cannot tell + a verified full-frame mover elsewhere.

## Evaluation sets (diag45 cases, out/TAG.cases45.json; same starts / disks as the baselines)
7 real moving-target fixations (Tm), 110 synthetic standing windows with the target moving (synT), 54 wrong candidates that ended
cannot-tell online (F, res unk/timeout), all 87 wrong fixations, 150 still colour-edge points (synS) split by depth <0.6 / 0.6-1.5 /
1.5-3 / >3 m, D windows (recall target visible+moving, false movers / window, near < 0.6 m). Baselines from diag45 outputs on the same
cases: E4 (fixate42 replica), R4/RL (rel43b), DA/DR (diag45 D). vision-sim held-out: t43b sim lock frames (5 domains + long) with
camera turn < 30 deg/s (slow-camera subset; right / wrong lock 'move' share vs rel43b on the same frames, reusing t43b loaders/masks).
Tuning ONLY on t42v_l_s217 / s218 cases; s233 and sim are held-out (reported separately, no retuning).

## PASS RULE (written 2026-12-18 BEFORE any result)
Measured with the window chosen on tuning (0.5 or 1.0 s, one setting), reported on held-out s233 AND pooled s217+218+233:
1. synthetic movers (synT): ok (move) >= 70 % AND still <= 5 %.
2. wrong candidates (54 cannot-tell F) AND still colour-edge points (150 synS): 'move' <= 3 % each, also within the <0.6 m depth bin
   of synS (<= 3 % of that bin).
3. full-frame search: recall >= 80 % of target-visible-moving windows at <= 0.2 false movers per window.
4. speed: <= 30 ms per frame at half res in Python (M1, 1 thread; Rust later).
5. sim held-out (slow subset): wrong-lock 'move' share not higher than rel43b, right-lock 'move' share not more than 5 points lower.
All of 1-4 met -> "ready for phase 2 (online)". 1-3 met but 4 not -> ready pending Rust speed. 5 is reported; if it fails it is a
blocker to note (twin AND sim rule). Otherwise not ready; report which part fails and why (pictures).

## Files
grow45.py (test + case runner), full45g.py (full-frame search), sim45.py (sim held-out), sum45g.py (tables + pictures), q45.sh (queue),
res/t45.md, draw/.

## Amendment 1 (2026-12-18, written after tuning-seed exploration, BEFORE the final / held-out run)
- Decision = trajectory form of the growth principle: all pairs (k, k-L) of the window -> least-squares relative trajectory, then
  slope vs residual (see grow45.py docstring). Still needs the sway allowance <= AST px (camera translation small), else cannot tell.
- Sway allowance uses the camera-centre change from the (emulated) sensor pose and the nearest plausible depth (ROI floor depth,
  ZNEAR bound when set): depth unknown -> assume near (unknown is not evidence).
- "Look verdict" for the rule = COMB: candidate grow test 'ok' OR a verified full-frame mover touching the candidate (full-frame search
  runs in parallel); LOOK (candidate only) reported too. Old lock never dropped on cannot tell.
- Setting chosen on TUNING s217+s218 only by select45.py over variants.txt (g1..g8) x window (G5 = 0.5 s, G10 = 1.0 s): max synT ok
  subject to synT still <= 5 %, wrong cannot-tell 'move' <= 3 %, still points 'move' <= 3 % (also < 0.6 m bin); if none qualifies,
  smallest total excess then max synT ok. Pass rule above applied to held-out s233 and pooled with that setting / window.
- vision-sim: the t43b sim lock frames are moving-camera tracker frames; rule item 5 is judged on the STANDING subset (camera moved
  < 3 cm in the last 1 s), all slow frames reported too.
- Tuning-seed findings so far (pictures draw/dev/): many "false movers" are near objects (< 0.6 m) while the camera drifts 2-7 mm
  in the twin look (body still settling), and DIS flow on far periodic stripes; tile stage alone finds the target in 84-96 % of
  windows but tile-region verification is the weak link (region-ring verification: recall 48-62 % at 0.26-0.42 false/window;
  tile-evidence verification: 69-84 % at ~1.9-3 false/window before the ZNEAR bound).

## Status
- 2026-12-18: plan + rule written; grow45.py, quick45/insp45/draw45 (dev), sum45g.py, select45.py, timing45.py, sim45.py written.
- Queue q45.sh ran (sim 'long' failed on a missing sim34 import, fixed, rest in q45b.sh, DONE): grid g1..g8 -> res/chosen.txt -> out/*.grow45.fin.jsonl -> res/timing.txt -> out/sim45_*.npz +
  logs/sim45_*.log -> res/t45.fin.md, res/rule_fin.txt, draw/*.jpg -> logs/Q45.DONE | Q45.FAIL.
- Next (if a fresh agent continues): read res/rule_fin.txt, res/t45.fin.md, res/chosen.txt, res/timing.txt, tail of logs/sim45_*.log
  (standing subset rel vs grow move %); apply the pass rule; look at a few draw/ pictures; append design doc §85 (short); report with a
  phase-2 proposal (online: sidecar look module + vision-rs follow.rs head following the candidate during the look, FOLLOW_FIXATE
  max 0.5-1 s, robot must be fully stopped (camera drift <= AST) before judging; vision-rs work only on branch dev).

- 2026-12-18 FINISHED: pass rule NOT met (see design doc §85, res/t45.fin.md, res/rule_fin.txt). Flags stay off, no online version.
