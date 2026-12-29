# T40 unified lock-birth score BSCORE (design 055 §77)

Rules written before results: HANDOFF.md. Decisions taken (mine, inside the brief):
- Output layer only (as T39 TURNDEF): tracker / trust / appearance / SHOLD unchanged; a new lock id (any route) is reported (row st, live
  `track`) only once p(right) >= THR, scored every frame at ages 0..15 (1 s); never passed -> hidden for its life. Reported locks untouched,
  no hold change. Because the score's inputs do not depend on the gate (the "last lock" context uses the tracker's TRUSTED state, not the
  reported one), the gated output is exactly reproducible from a BSCORE=log run of the plain tracker -> the offline proxy IS the replay.
- Camera pose for world motion = integration of the sensors' step (rel, stp) + floor normal / height per frame (works in twin, sim domains
  without absolute pose, live). ToF features (tof29.blob_ev on the lock box, newest 2 rows) only where ToF exists (twin, live); sim = 0 = unknown.
- "Time since target last seen" / "near predicted position" on the robot = time since the last trusted earlier lock ended and nearness of
  the candidate to that lock's last world direction / foot point (prediction = last position).
- Labels: frame-weighted (on frames vs W frames from the decision age on), so the fit targets the per-frame AW / fk trade, not birth counts.
- Net softmax is not in the cache / rows; the net evidence is blob area + epi / noise-unit ratios + presence over 1 s.

Files: bscore40.py (module, FEAT list), patch40.py (hooks in t28/trk_r28.py, t31/trk_s31.py, t34/trk_s34.py; live hook in t34/trk_live34.py),
rp40.sh (twin replay to t40/out, scores to t28/sc), cmp40.py (row diffs), fit40.py (fit / LORO / threshold / proxy), res/.
Backups of the trackers before T40: t40/*_before.py.

## Results (2026-12-17)
- Checks: BSCORE=log rows vs c3c 24/24 recordings 0 diffs (res/chk_log_rows.txt); sim flag off trk_s31 / trk_s34 0 diffs (res/chk_off_sim.txt);
  live REPLAY flag off vs c3c 0 diffs (res/chkl_off.txt); live flag on vs offline gated: only 'bb' on hidden frames (res/chkl_on.txt, by design);
  gated replay == exact proxy, 24 recs TOTAL DIFFS 0 (res/chk_proxy.txt).
- Fit (res/fit40.md): LORO frame-weighted AUC L 0.717 (age 0 0.762, age 15 0.684; birth-count age 0 0.791); G 0.715 -> L chosen.
  Strongest single cues: camera turn (0.69 inverted), strong-frame count ns 0.67, blob area / epi-noise ratio / foot speed 0.61.
  Threshold by rule: L 0.400 (LORO new: AW -7.79, fk -2.13, kept3 -2.22).
- Real replays (res/eval_new.md, eval_old.md; rec-mean diff [CI] n better):
  new 12: kept3 -1.93 [-2.86,-1.09] 0, fk -1.94 [-3.26,-0.97], AW/trk -8.73 [-10.84,-6.41] 12/12, vw -1.30, trk -2.2, first lock +29 s
  old 12: kept3 -2.45 [-3.56,-1.54] 0, fk -2.05 [-3.23,-1.17], AW/trk -7.45 [-9.73,-5.23] 12/12, vw -1.22, trk -2.7, first lock +10 s
- Sim (res/sim40_bs40.md): sim5 E kept3 -0.77 fk -0.53 AW -0.36; S -0.64 / -0.54 / -0.29; long E fk -0.33 AW -0.44, S fk -0.44 AW -1.03 (within +-2).
- Decision by rule: NOT adopted (twin AW mean -8.7 / -7.5 does not reach the pre-written <= -10); no online run, no Rust port.
- Precision vs the 5 % goal: best pooled AW/trk reachable by the score 24-25 % (thr 0.65-0.8, on frames kept 54-77 %); oracle birth gate
  (hide every lock with on < W) 12 % -> birth gating cannot reach 5 %: wrong frames of right-born locks (slides, holds) + net precision.
- Lost-fk pictures (original | result): draw/lost_*.jpg (6) — mostly chain locks born on a visible near target while turning 90-150 deg/s.
- Cleanup: gated / log rows deleted (reproducible: bslog npz + model); live chk rows deleted; sim bs40 rows deleted (scores kept).
