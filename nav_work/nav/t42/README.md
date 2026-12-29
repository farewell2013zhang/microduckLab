# T42 stop-and-look: active confirmation of new locks (design 055 §79)

Decisions (mine, inside the brief):
- Trigger: a new lock id of any route (own net / ACQ chain / SHOLD memory) born while the camera turns >= 45 deg/s (sensors' step / dt) =
  candidate. Births while slower are reported as before (still-camera verification of those = later step "1" in the user's order).
- Hidden while pending (row st 'fixate'); the sidecar sends 'fix': [trunk azimuth at birth, candidate key] every frame while pending.
- Controller (vnav-twin, FOLLOW_FIXATE=1, target_t42): on a fresh request (not reported lock, not retreat / try / exit) the robot stands
  (vx = vyaw = 0) and the head holds the candidate's ODOMETRY direction captured at the first request frame (2.5 rad/s step, +-head_lim),
  <= FOLLOW_FIXATE_MAX 1.5 s. A fixed world direction (not pursuit) so the camera becomes still and a mover crosses the image.
- The candidate is kept also after the tracker drops the lock (most turn-born locks die after ~4 frames by the trust rule): its last
  object mask is carried by the frame homography = the robot looks at the SPOT; a re-lock within 10 deg joins the candidate.
- Window: frames with camera turn < 20 deg/s; decision after 4 such frames (or 1.6 s after birth with >= 2; else timeout = report).
  In practice the twin body needs ~1 s to stop: candidate duration median 1.02 s, p90 1.2 s (tuning).
- Evidence (user clarification 2026-12-17): colour edges only. Edge candidates = strongest-RGB-channel gradient above 0.3 x the region's
  90th percentile (>= 4/px); the uniform-colour area(s) the blob lies in (non-edge components touching the mask in mask box + 50 %) + the
  mask; candidate edges = edge pixels within 3 px of that (bounding colour edges + texture inside); pieces = 8x8 half-res tiles. Normal
  displacement after camera compensation s = -dI/|g|; a piece moves if median |s| > max(0.35 px, 2.5 x background-edge noise). Frame:
  'move' if the moving share >= 0.25; 'still' if < 0.125 and edges in >= 2 directions (orientation spread >= 0.05, aperture); else cannot
  tell. Window majority: move -> CONFIRMED (reported, trust marked trusted; if the lock had died: forced acquire at the spot, 0.4 s);
  still -> REJECTED (hidden, force_drop, world-direction ban 3 s +-6 deg: births there hidden + dropped); else cannot tell -> reported as
  baseline (unknown is not evidence). Expansion fit alone not used (noisy on wrong locks; expansion moves edges anyway).
- Calibration offline (probe mode, 6 new-set twin recordings, c3m3 still tracked frames; res/probe_calib2.txt): frame verdicts move/still/
  cannot tell: on-target moving 0.52/0.19/0.29 (tm 0.35/2.5, MF 0.2), wrong 0.06/0.43/0.50; window of 4 (MF 0.3): moving-target locks
  53 ok / 3 rej / 39 unk, wrong locks 1 / 21 / 30. First try (blob-region displacement, connected pieces) did not separate (AUC 0.48).
- Priority: births within 1 s / 10 deg of the last reported lock = continuation (no fixation); a reported lock never produces candidates
  (single-lock tracker), so following a confirmed target is never interrupted. No hold changed; 3 s stop hold as is.
- Robot cost: only while a candidate is pending (~9 % of nav frames in tuning): half-res colour Sobel / warp / components, fx_ms logged.

Files: fixate42.py, trk_live34 hook (t34/trk_live34.py; backup trk_live34_before.py), Rust follow.rs/main.rs (backups *.before_t42),
chk42.sh / chk42on.sh / probe42.sh (checks + calibration), ana42p.py / ana42p2.py, ql42.sh / qt42.sh / q42.sh (online), stats42.py,
draw42.py, HANDOFF.md (rules before results), RUNS_online.txt, res/, draw/.
Checks: sidecar flag off REPLAY t9b_l_s37 2500 frames 0 row diffs (res/chk_off.txt; re-run at the start of q42.sh after the final patch).
Rust flag off: fixate_apply returns at once (one optional JSON field parsed, unused) -> t34s (target_t20) reused as base.

Tuning (seeds 248 250 251 252, arm t42u, frames kept): 0 falls; 250 candidates, controller fixations 8.5-9.9 % of nav frames.
Labelled at decision (truth box +-15 px): rejected 85 (78 wrong, 7 right), banned re-births 104 (99 wrong, 5 right), confirmed 16
(9 wrong, 7 right), cannot tell 133 (119 wrong, 13 right; 72 of them the lock had died with no evidence -> nothing reported).
Pictures draw/ (rej_T = right rejected, ok_F = wrong confirmed, unk_F = wrong reported as cannot tell); clips draw/clip_*.mp4 (H.264).

## 24-pair result (res/finl42.txt, design §79): AW/trk -13.3 [-20.6,-6.0] (passes), kept3 -7.9 [-13.3,-2.2] (fails CI lower > -5),
tracking -12.7, search +11.9, 0 falls / 0 penalised -> NOT adopted. Bans hid 156 right re-births (pooled). Cleanup: tuning frames and
check rows deleted (pictures/clips kept for the user).
