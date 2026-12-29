# t50: offline reference mover detector, step T50 (design 055), zero false movers. HANDOFF (2026-12-19, first agent)
Rules as t49 (offline, no NN/depth/rigid 3D, half res, no paid/GPU, nothing to robot, no pip, <= 2 heavy procs, t46/t47/t48/diag45/seg44 read-only,
t48/cache read-only). Python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. Tune = s217+s218+2 user clips; s233 held out: once, frozen, at the end.
Max 3 dev iterations, then freeze + ONE queue (gate, tune eval+post, held eval+post, per-error videos). No cache_s (C.SCACHE=None, chain steps on the fly).

## Files (t50; copies of t49 renamed *50, R9 alias = ref50)
- lk50.py: leak_blobs (user rule: detected px outside truth dilated 3 half px, 8-connected blobs >= 30 px), draw_panel (magenta outline+hatch,
  green truth, cyan blobs, legend), video (H.264, never overwrite, ffprobe + full decode).
- ref50.py T50 switches (X9): ZSH=3 (+ZSHM bleed margin) fill_body50: candidate zones judged on their NON-shared boundary (pixels bounding
  another candidate zone or within ZSHM px of it excluded), region hole-filled first (zfill = whole zones only), outline edges added after
  without filling. CARRYZ=1: carry50 + seg union use zfill. metrics50 (logged for strict bodies, m50): rr (frame residual / nominal),
  dis_b/dis_r (direct-vs-chained flow disagreement, core50 F['disf']), body vs near ring / large field (large_ring), interior vs both,
  para (smooth curve after a ring-displacement nuisance = one camera-translation factor). Vetoes: LRING, INT (INTK), PARA (PARAA), RRMAX, RELMAX.
- dev50.py (adds ERR windows s217 7435-7475, 6455-6500, s218 8740-8768; LEAK lines; devb_<V>.pkl = strict/vetoed bodies with m50 + truth overlap)
- probe50.py / pm50.py / viewp50.py / dbgfill50.py: single-window probes and dumps.
## Findings so far
- Leaks in user clip 2647-2657: thin wall/table-edge strip right of the box base (zone 12, 44 px + edge px) joined by bleeding flow
  (DIS patch 8): with-motion px only near the box. Fixed on the clip by ZSH=3 ZSHM=6 (0 blobs), but ZSH=3 changes body shapes: new
  pre-start strict bodies 2625-2630 (dv +x, opposite to the later -x motion; rr 2.5-5.4) -> object 2625-2630 + start 2634 (offset -5).
- vtune_false1 (s217 7441-7460): floor patch left of the beige panel, dv flips frame to frame (-7.5,-9.8,-28.9,+56 px/s).
- vtune_false2 (s217 6473-6488): near brown wall + white panel, zoom-dominated dv (approach parallax), bodies 1.6k-7k px.
## State
- qdev1.sh running: V1 = W2+ZSH=3 ZSHM=6 CARRYZ=1; V2 = V1+OWN=3 OWNA=8 INT LRING PARA -> logs/dev50.txt, logs/QDEV1.DONE/FAIL.
- A subagent is editing gate50.py / post50.py (leak scorer, magenta drawing, error videos).
- Subagent DONE: gate50.py (LK drawing, prints `leak blobs: N frames with blobs, M blobs` per clip, leak column) and post50.py (criterion 1c leak
  blobs, leak events gap<=2 frames / 40 px, json 'leak', error videos v{SET}_{false|leak|still|miss}{k}_{tag}_f{frame}.mp4, 1 s before/after,
  15 fps, LK.draw_panel). Originals in scratchpad. qf50.sh gate check must also require leak blobs 0 on both clips (not written yet).

## user rules (binding, verbatim from the coordinator, 2026-12-19)
Note from the coordinator: the s218 8753-8760 still box restarts moving at frame 8764 (539.16 s) after a 10 s stop (truth speed 0 from about
529.3 s). The user doubts the truth, so do not spend more effort on that case until the user confirms.

USER CORRECTION (binding). The s218 538 s orange box WAS moving: it rotates in place. The pose45 tspeed is only translation of the centre, so it reads 0.

Rules:
(a) A target spinning in place counts as moving. If it is detected, that is right. If it is not detected, that is neutral, not an error.
    The scorer needs truth angular speed. Derive the target yaw rate from the truth target pose (the live/truth logs that pose45 reads). Treat |yaw rate| > ~15 deg/s, or translation > 0.1 m/s, as moving; translation-only moving remains the "must find" set.
(b) The outline must still roughly match the target. Floor patches or other neighbouring pixels judged moving are still false detections (the leak-blob rule).
(c) Behaviour rule for the detector/labeller: if a mover's outline has not translated for 3 s and only spins within a few px, relative to its size, of the same spot, mark that spot as a ban zone and stop reporting it as a mover. Re-check it only if that spot later changes.
Re-score the s218 8753-8760 frames and the T49/T50 still flags with (a).
=> Consequence: the OWN=3 / still-box fix is NOT needed (case 4 is a right detection under (a)). Drop OWN=3 from V2-type variants.

## Dev iteration 1 RESULT (QDEV1 DONE; logs/dev50.txt, out/dev_V{1,2}.pkl, out/devb_V{1,2}.pkl). 1 of 3 dev iterations used.
NOTE dev50.py bug: the injected `for b in B[f]` shadows the window end `b`, so ERR/CLIP lines in dev50.txt print body dicts and ms/frame is
wrong. Per-frame scoring is still correct (range computed before). FIX: rename the loop var to `bb_` before the next run. Read the pickles
(snippet: rows=pickle.load(open('out/dev_V2.pkl','rb')); for r in rows: r['kind'], r['hits'], r['falsef'], r['stillf'], r['leaks'], r['objs']).
| | V1 (W2+ZSH=3 ZSHM=6 CARRYZ=1) | V2 (V1+OWN=3 OWNA=8 INT LRING PARA) |
|---|---|---|
| MISS found / FOUND found | 16/38, 15/16 | 16/38, 15/16 |
| false-frame windows MISS/FOUND/NEG | 1 / 0 / 0 | 0 / 0 / 0 |
| leak windows MISS/FOUND/NEG/CLIP | 1 (s217 8868) / 1 (s217 8830) / 0 / 0 | 0 / 2 (s217 7484 57 px, s217 8830 189 px) / 0 / 0 |
| user clip 2612-2678 | objs 2625-2630 + 2634-2671: pre-start flags 2628-2630 -> FAIL | 2635-2671: start -4 vs onset 2639 (bar 3) -> FAIL by 1 frame; 0 leaks, 0 false, IoU 0.82 |
| user clip 7278-7353 | nothing | nothing |
| ERR s217 7435 (vtune_false1) | false 7446-7449 + 13 leak frames | FIXED (0 false, 0 leak; target IoU 0.50) |
| ERR s217 6455 (vtune_false2 near wall) | false 6471-6500 | still false 6472-6487 (PARA did not veto) |
| ERR/NEG s218 8746 box | still flags | still flags -> now RIGHT under user rule (a) (spinning box) |
| IoU median | 0.804 | 0.805 |
V2 veto counts on strict-candidate bodies (devb_V2): lring vetoes 22 false / 16 true; lring+para 14 false / 2 true; para alone 4 true;
remaining strict: 405 true, 18 false, 23 other. => LRING is the useful veto but costs 16 true bodies (no segment lost on dev); PARA alone hurts.
ms/frame ~660 (dev, on-the-fly chain steps, 2 procs).

## Open problems / next steps (fresh agent; 2 dev iterations left)
1. Scorer first (user rule a): truth yaw rate from the truth target pose that pose45 reads (see diag45 pose45 builder for the log source);
   moving = |yaw rate| > 15 deg/s or translation > 0.1 m/s; spinning-only frames: detection right, miss neutral; still_wrong() in eval50.py
   must use it (and dev50/gate50/post50 through it). Re-score s218 8753-8760 and T49 (t49/out/eval49 via rs48.py) + T50 still flags.
   Rule (c) ban zone (no translation 3 s, spin in place) = detector behaviour, to be added in seg50 (segment end), not done.
2. User clip start -4 in V2 (pre-start body at 2635; onset 2639): check whether a rule-(a) yaw onset makes it right before tuning anything.
3. vtune_false2 near wall s217 6472-6487 still false: textureless near wall + white panel, zoom/approach parallax; PARA (ring-displacement
   nuisance) does not explain it. Next idea: principle "textureless large surface whose only edges are occlusion boundaries = cannot tell"
   (interior n_in==0 and area > ~1500 px and body edges all on the outline -> no strict), check on devb that true near movers keep >= 1 ok signal.
4. Leaks s217 7484 / 8830 (FOUND windows): look with viewp50.py (needs a probe run) before changing ZSHM.
5. Then 3rd dev iteration -> freeze eval50.FROZEN (X9 add ZSH=3, ZSHM=6, CARRYZ=1, LRING=1, INT=1, + chosen; drop OWN=3 / PARA unless needed)
   -> write qf50.sh from t49/qf49.sh (paths t50, gate check also needs `leak blobs: 0 frames` on both clips, drop rs48/diagvid lines or adapt)
   -> one nohup queue -> res/eval50.md, cause table, §94, videos.
## Commands
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t50; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
$PY probe50.py NAME TAG A B KEY=VAL...   # one window -> out/probe_NAME.pkl + leak/blob lines;  $PY pm50.py NAME f0 f1 (metrics)
$PY viewp50.py NAME TAG out.png f1 f2 f3  # montage;  $PY dbgfill50.py TAG F out.png ZSH=3 ZSHM=6 (zone fill diagnosis)
nohup ./qdevN.sh (pattern qdev1.sh: 2 dev50.py variants in parallel, then logs/QDEVN.DONE)
Disk 22 GB free; no caches created by t50 (out/ ~ tens of MB). No waiter loops left running.

## SECOND AGENT (2026-12-20): T50 DONE (frozen + final queue run). Do NOT re-run held-out.
- dev50.py loop var fixed (bb_). eval50: yawrate()/spin_only(), M.Clip patched to add Z['yawr']; still_wrong uses rule (a). post50: spin count line.
- seg50: BANC (rule c ban spot, + cross-object ban), LDIR (opposite-direction short-gap links refused). ref50: aper metric + APER veto (not adopted).
- dev iteration 2 (logs/d_V3.log, d_V4.log): V3 = 0 false, 0 leaks, MISS 16/38, FOUND 16/16 -> frozen (eval50.FROZEN). V4 (+APER) lost 1 segment.
- qf50.sh: gate PASS (gate50 onset_a walk: rule-(a) moving frames with gaps <= 3; first try failed on a 2-frame ramp gap, logs/gate50_try1.log).
- Results res/eval50.md (bar + cause table), §94 appended (backup res/track_nav_design_pre94.bak). Bar FAILS (leaks 1c, recall, held 2 false objects).
- Next: zone fill next to the mover (rug band s233 2309-2357, wall zone s233 6577), frame-filling box border spill (s218 6277), truth check s217 7472.
