# t49: offline reference mover detector, step T49 (design 055). HANDOFF (2026-12-19, first agent, context limit)

Rules: offline only. No NN, no depth/ranging/rigid 3D, half res. No paid/GPU jobs, nothing to the robot, no upstream changes, no pip. <= 2 heavy
processes. Keep t47/t46/diag45/seg44/t48 read-only, and never delete t48/cache (the t49 code reads it and never writes it). Python is
/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. Tune = s217 + s218 windows + the 2 user clips. s233 is HELD OUT: run it once,
frozen, at the end. Bar (absolute): 0 false movers, no still-target flag, every segment found, start <= 3 frames from onset, <= 2 end misses,
0 middle misses, IoU median >= 0.7 (border targets: in-image part).

## Files (t49)
- core49.py: raw access (reads t48/cache, never writes it). CHAIN (CX['CHAIN'] 1 = chained flow where the direct flow is invalid; 3 = also
  where they disagree by > 3 sigma): per-pixel DP over steps of 2/4 frames, each step rotation-prewarped, keeping the cheapest valid path.
  Short-step cache t49/cache_s (dev frames +-30 outside t48/cache, ~1 MB/frame, built by build_s49.py). Eval sets C.SCACHE=None (computed on the fly).
  Checked: where chain and direct differ, both have the same photometric error (the difference lies along edges). Chain cost ~0.3-0.5 s/frame.
- ref49.py (X9): TRAJ3 = noise-aware smooth-curve trajectory (cubic + knots at +-0.9 s + alpha*rhythm, Cauchy-robust, per-lag se from the
  body/ring fit residuals x CORR). Fails only on jitter (chi2r > JIT=4) or on a displacement that is not significant (g < D0 or max-over-lags
  z < TZ=4). No before/after rule. WINU = a window that is only non-significant counts as unknown; it fails only if confidently still
  (grel + 2 gse < D0); needs >= 1 ok window. BORDER = closed_fill fix (padded flood: the T48 corner bug) + border pockets < 0.3 x area filled,
  and NO strict body without a surrounding ring.
- seg49.py: seg48 + ref49 bodies + core49. STOPF (PS) = the stop is the first of NSTOPF=2 frames whose FORWARD window (lags 1..16) shows no
  motion evidence (grel < D0 or z < SZ=3), replacing the "confidently still on the centred window" rule.
- dev49.py VARIANT KEY=VAL... (tune dev set, cached; base = T48 frozen via eval49.FROZEN) -> logs/dev49.txt. qdev.sh = dev queue (V0..V7).
- eval49.py (FROZEN dict + apply(); EDIT FROZEN with the chosen switches before the eval), post49.py (adds still-flag clusters + videos, 5
  false-mover videos per set, worst 3 tune / 5 held misses), gate49.py (user clips -> res/clips49.md, draw/vid49_*.mp4).
- diag49.py + diag49sum.py: tune diagnosis (raw output res/_diag49_raw.txt). diagvid49.py SET: per-video T48 causes (tune done:
  logs/diagvid_tune.log; HELD still pending, run it only after the held eval).
- res/diag49.md: section A (per-video T48 cause table, 6 tune rows written; the 6 held rows vheld_still_f6843 + vheld_miss1..5 are PENDING).

## Diagnosis results (answers, tune only; put them into res/diag49.md, sections B-D)
- Q1 "trajectory not smooth": over 428 target bodies, T48 trajectory passed 217 and failed 211. The fails have median r2 0.42 but
  signal/noise 18 (max |r| 22.7 px vs se 1.2 px). For 137 of the 151 r2-fails, a smooth curve fits within the measurement noise (chi2r <= 4).
  -> The verdict came from the MODEL/METRIC: r2 is measured relative to the signal, and the hinge model cannot follow fast curved paths.
  The mover was not jittery. Residual energy comes from lags with body flow > 8 px (81 % of the energy from 44 % of the lags), from lags
  where the fitted rotation residual is > 0.5 deg (82 %), and from lags with < 50 % valid body pixels (34 % from 19 % of the lags).
  Sensor-vs-truth rotation error (yaw drift etc.) > 0.5 deg explains only 3 %. With TRAJ3: 153/211 of the T48 fails pass, and 194/217 of
  the passes still pass. Calibration: strict bodies of found segments have chi2r median 1.54, p90 3.45.
- Q2 "3-frame confirmation": per-frame patterns in res/_diag49_raw.txt (MISS table). Over the 38 missed tune segments, 26 have 0 strict
  frames. Of all frames, 147 have a body on the target; the failed tests are all-windows 97, trajectory 99, edge vote 47. 17 frames fail only
  all-windows and 21 fail only the trajectory. Strict frames are isolated (e.g. s217 332-349 has strict frames at idx 1, 2, 8, and
  s217 3945-3964 has them at 3948 and 3960, 12 frames apart). Most frames have no body at all ('.'): near targets have seeds but filling
  fails, or there are too few mover pixels.
- Video causes (tune): the false mover is the closed_fill corner bug (whole image, no ring). Both still flags are stop latency (centred-window
  "confidently still" never reached: gse 0.8-2.8 px). The misses are traj r2/"rev" on good bodies (IoU 0.7-0.98), invalid long lags
  (vL 0-0.3), and one-direction edges at the border.

## State at handoff
- qdev.sh was running (started ~2026-12-19). It builds cache_s, then dev pairs V0|V1, V2|V3, V4|V5, V6|V7 (see qdev.sh), writes
  logs/dev49.txt, and ends with logs/QDEV.DONE / QDEV.FAIL. Check: `ls t49/logs/QDEV.*; cat t49/logs/dev49.txt`.
- NOT done: choosing the frozen set, gate, tune eval, held eval, held video diagnosis, eval49.md, §93, final videos.

## Next commands (cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t49; PY=the venv python)
1. Read logs/dev49.txt. Choose the variant: NEG 0 false / 0 still and the CLIP gate unchanged come first, then MISS/FOUND. If needed, tune
   JIT/TZ/SZ/NSTOPF/CHAIN on dev only (e.g. `$PY dev49.py V8 TRAJ3=1 WINU=1 BORDER=1 CHAIN=1 STOPF=1 SZ=4`).
2. Edit eval49.FROZEN (X9 / CX / PS keys). Then run ONE queue (pattern of t48/qf.sh): gate49.py -> `eval49.py run 0|1 tune` -> `eval49.py post tune`
   -> `eval49.py run 0|1 held` -> `eval49.py post held` -> `diagvid49.py held` -> DONE marker. df first (~22 GB free; eval temp caches go to dev/evc{K}).
3. Fill in the held rows of res/diag49.md section A from logs/diagvid_held.log. Write res/eval49.md (both bars, per criterion), append §93 to
   /Users/samsung-pc/MicroduckLab/vision-sim/debug/design_055/track_nav_design.md, check videos (ffprobe h264 + full decode; never overwrite).

## user rules for next iteration (binding, verbatim from the coordinator, 2026-12-19)
1. vheld_miss4 (s233 595.8 s, small, about 3 m): "small, but the evidence is still very obvious: very steady, clear motion." It must be found. Weak but steady motion that is consistent over many frames should add up to evidence.
2. vheld_miss5 (s233 134.5 s): the turn jitter comes from the twin simulator. Relax trajectory smoothness enough to accept that level of jitter.
3. vtune_miss2 (s217 33.0 s): "isn't this obviously a new object appearing where nothing was seen before?" An object coming out from behind an occluder is motion evidence: new surface is uncovered, and it grows in a consistent direction. While it is only partly visible, the edge shared between occluder and occluded is NOT part of its outline. The outline may be open.
4. False movers are the worst error and must be 0.
5. Still flags: a target flagged within 3 s AFTER it stops is OK (label rule). Only flags on a target that has not yet started, or that never moved, are wrong; a few frames at the start are tolerated. Re-score T48/T49 still-target flags with this rule, and report for each of the 3 T48 still videos whether it was before the start (and by how many frames) or after a stop.

### Rule 5 applied to the 3 T48 still videos (truth tspeed, diagnosed with T48)
- vtune_still_t42v_l_s217_f8850: AFTER a stop. The target slows from 0.58 m/s (f8840) to 0.03/0.01 m/s (f8849/8850) and is flagged on
  1-2 frames after the stop -> OK under rule 5.
- vtune_still_t42v_l_s218_f6833: AFTER a stop. The target is still from f6826 and flagged through f6843 (17 frames, 1.0 s after the stop) -> OK.
- vheld_still_t42v_l_s233_f6843: AFTER a stop. The target last moves at f6837 (t 423.48 s) and is flagged until ~f6847 (~0.4 s after) -> OK.
=> Under rule 5, none of the T48 still flags is wrong. post49.py still counts any flag on speed < 0.05 as a flag: change its criterion 1b
   to "flag on a target that has not started yet (beyond a few frames) or never moved", and re-score T48 (t48/res/eval48_*.json frames) with it.
=> Rule 5 also means the STOPF change in seg49 is no longer needed for the bar (it may still help IoU/precision). Rule 4: false movers come first.

## Dev queue status at handback

## Truth-label check of the 3 T48 still videos (user: "moving from the very beginning, never still first"), t49/lab49.py -> logs/lab49.log
Per frame: truth19 speed, position step per frame, speed over +-0.3 s, and the seg44 mask's own image motion (centroid shift after the
camera-rotation warp, frame-to-frame IoU).
- (a) Stale/duplicated truth reads: NONE. The position steps fall smoothly (s217: 35 -> 15 -> 8 -> 1 -> 0 mm/frame over 8837-8851; s218:
  9 -> 3 -> 1 -> 0 over 6819-6825; s233: 27 -> 17 -> 10 -> 3 -> 1 -> 0 over 6831-6841). The +-0.3 s speed agrees (0.52 -> 0.00, etc.). No
  isolated zeros between moving reads.
- (b) Rotation / moving parts with centre speed 0: NOT seen. After the stop the mask is static in the image: centroid shift 0.0-0.4 px/frame
  (single 1.0 px blips from mask-edge noise), IoU 0.97-1.00, and the area is constant (s218 ~2700 half px, s233 ~290 half px).
- (c) Right object: yes. Mask motion and truth speed fall together.
=> The labels are correct. In all three videos the target moves from the start and then DECELERATES TO A STOP. The flags lie AFTER that stop
   (s217: 1-2 frames, ~0.1 s; s218: f6826-6843, ~1.0 s; s233: ~f6839-6847, ~0.4 s), never before a start. This matches the user's
   observation ("moving from the very beginning"). Under the user's rule 5 (a flag within 3 s after a stop is OK) all three are acceptable.
   The scorer fix needed is therefore rule 5, not a stale-read fix.
- Scorer fix to implement next (post49.py criterion 1b + gate): a still-target flag counts as wrong only if the target has not started yet
  (more than a few frames, e.g. > 3, before its first moving frame) or never moved in the clip. Flags within 3 s after the last moving frame
  (speed > 0.1 over a +-0.3 s smoothed truth speed) are OK. Then re-score T48 (t48/out/eval48 chunk pkls; post49 can read them by pointing
  E.OUT there) and T49 with this rule. NOT done in this agent.

## Queue at handback
qdev.sh (pid 61066) is STILL RUNNING. cache_s is built; pair V0|V1 is running; V2..V7 follow (each pair ~15-25 min). It writes logs/dev49.txt and
logs/QDEV.DONE / QDEV.FAIL. My waiter loops were killed. Before step 1 the next agent waits on logs/QDEV.* (one blocking loop). Disk: 18 GB
free after cache_s (~5 GB, t49/cache_s; deletable after T49).

## Second agent (2026-12-19 afternoon) progress
- QDEV done (logs/dev49.txt V0-V7). V6 best on misses (16/38) but false movers: s217 9498 (huge static near beige box, 30k px, steady
  drift vs far ring = pose/translation-model error parallax; draw/dev/v6_9498_0.png), s217 9745 (near floor strip, passes only via WINU
  with one ok window, dirr 0.15; draw/dev/v6_9745_0.png); still flags under rule 5 in NEG s218 8746 (still orange box behind a table: the
  table LEG edge moves over it, draw/dev/w_8746_0.png, own_s218_8753.png) and CLIP s218 2628-2630 (pre-start, V4/V5).
- Rule 5 scorer DONE: eval49.still_wrong(Z,T,f) used in post49 (1b + pre_flag 4-15 frames), dev49 (V2+ scored with it), gate49.
  rs48.py DIR SET re-scores T48/T49 still flags (in qf49.sh).
- New switches (ref49.X9): SIZEK (rule 4: relative displacement >= SIZEK x body diameter; pose-error drift/size is depth-free),
  WINU=2 (a window moving WITH its ring counts against), OWN=1 (ring-sector ownership, weak; not used), OWN=2 (edge continuation /
  T-junction ownership: body edge px whose edge continues outside and moves with that continuation are excluded; OWNM=4, OWNR=0.6),
  seg49.PS LINKGAP2/LCOS (rule 1: sparse strict frames linked over gaps <= LINKGAP2 if same path and relative-motion direction cos >= LCOS).
  Rule 2 = JIT 8. Tools: drawdev49.py, probe49.py, ownviz49.py, diagf49.py (far/small diagnosis: truth-mask trajectory is significant
  z 8-30 on most far frames; strict bodies intermittent -> LINKGAP2; logs/diagf*.log).
- qdev2.sh running (W1..W4, see file) -> logs/dev49.txt, logs/QDEV2.DONE/FAIL. Then pick, edit eval49.FROZEN, run ./qf49.sh (nohup;
  gate check built in -> GATE.FAIL stops it; ends QF49.DONE/FAIL).

## Second agent handback (context limit), 2026-12-19 ~17:30
- qdev2 results (logs/dev49.txt): W2 = TRAJ3=1 WINU=2 BORDER=1 CHAIN=3 STOPF=1 SIZEK=0.07 OWN=2 LINKGAP2=8 JIT=8 is the BEST so far:
  MISS 16/38, FOUND 16/16, false-frame windows 0 everywhere (the V6 false movers s217 9498 / 9745 are gone), NEG 0/55 false,
  CLIP 2612-2678 starts 2637 (truth onset ~2638/2639), 30/31 hits, IoU 0.878, CLIP 7278-7353 nothing, IoU median 0.814, 436 ms/frame.
  W1 (= W2 without LINKGAP2/JIT8): MISS 15/38, same otherwise.
  ONLY remaining bar failure: NEG s218 8746-8763, 5-6 wrong still frames (8753-8757) on an orange box that never moves, seen behind a
  table whose top edge and leg (near occluders) slide over it as the camera moves (draw/dev/w_8746_0.png, own_s218_8753.png,
  own_s218_8755.png: yellow = body textured px, magenta = excluded by OWN=2, cyan = ring).
- OWN margin sweep (ownviz49.py tag f OWNM OWNR): (4,0.6)=W2: still-box bodies 8753/8755/8757 strict; (2,0.8): 8753, 8757 strict;
  (1,0.9): 8753 strict; (0,1): none strict BUT the true far target s217 9502 body (1269 px, IoU 0.86) also loses strict (it already
  loses it at (2,0.8)). => edge continuation alone cannot separate them. Next idea (not done): count evidence only from edges that are
  FREE (not continuation of an outside edge AND not touching a body side that is bounded by an excluded occluder edge); a body whose
  moving pixels are all on excluded/occluder-adjacent edges is unknown. Or require the moving edge to move AWAY from / along an
  occluder edge that itself is static (rule 3 accretion direction).
- qdev2.sh bug fixed (pair() overwrote $B with a pid, so W3/W4 never ran; now $BV). W3/W4 can be re-run if useful.
- NOT done yet: freeze (eval49.FROZEN), qf49.sh (ready: gate check built in, rs48 re-score, tune/held eval+post, diagvid held),
  eval49.md, diag49.md held rows + sections B-D, §93, final videos. cache_s kept (size below in the coordinator report).
- Disk: 15 GB free at handback (was 18).

## Third agent (2026-12-19 evening)
- Probes (probe93*.py, viz93.py -> draw/dev/free93_*.png): the still box's moving evidence sits on the table LEG edge, which does not
  continue past the body (leg spans table top..floor), so OWN=2 (continuation) cannot remove it; the leg's OTHER parallel edge moves with it.
  Free-edge counts, one-side (SIDE) test and ring-sharing counts do NOT separate box vs the s217 9502 far target (logs/p93*.log).
- New ref49 switch OWN=3 = OWN=2 + owned_across (rule 3: edge owned by the outside surface whose parallel edge OWNG..OWNS px across moves
  with it: chi_out <= chi_body + OWNA -> no evidence). OWNAG=1: never remove a pixel that fits 'still' >= body motion (an occluder edge
  must move itself; removing still px selects for motion). SIDE (side_test) kept off.
- Dev iteration 1 (qdev3.sh): W5 = W2+OWN=3 OWNA=8: NEG 0 still, clips OK, MISS 16/38 but NEW false window s217 8868-8883 (noise-floor
  speckle blob left of the beige panel, draw/dev/w5f_0.png) = selection bias. W6 (OWNA=16): NEG still 8, clip still 2635 -> no.
  s217 9498-9504 dev window has no hit in W2 nor W5 (strict body at 9502 under W2 only in single-frame probe).
- Dev iteration 2 (qdev4.sh): W7 = W5+OWNAG=1, W8 = OWNA=12+OWNAG=1 -> logs/dev49.txt, QDEV4.DONE.
- Chose W2 (OWN=3 variants rejected: W7/W8 add the s217 8868-8883 false window; dev budget of 2 spent). eval49.FROZEN = W2 set; qf49.sh started 17:10 -> logs/QF49.DONE/FAIL.
- QF49 DONE 19:23. Gate PASS. Results res/eval49.md (FAIL both), res/eval49_{tune,held}.md, res/diag49.md (held rows + T49 error notes appended;
  pre-copy diag49_pre_held.md), §93 appended to track_nav_design.md (backup res/track_nav_design_pre93.bak). 16 videos verified h264 + full decode.
  T49 COMPLETE. Next idea: OWN=3 with guard "excluded edge must move relative to the ring" (not to zero).
