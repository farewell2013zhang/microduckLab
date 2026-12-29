# t48 — offline reference mover detector, recall step (design 055 T48, 2026-12-19)

Rules: offline only, no NN, no depth/ranging/rigid 3D, half res; no paid/GPU, nothing to the robot, no upstream changes, no pip;
<= 2 heavy processes; t47/t46/diag45/seg44 read-only (code copied here). python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python.
Bar (only criterion, no comparison with older versions): 0 false movers while nothing moves; every visible moving segment found; start
<= 3 frames from truth onset; <= 2 end misses; 0 middle misses; outline IoU median >= 0.7. Data split: TUNE = s217 + s218 eval windows +
the 2 user clips; s233 HELD OUT (run once at the end, frozen).

## Files
- core48.py: raw flow cache (DIS flows + photometric error + in-bounds per lag, cache/*.raw.npz, ~6 MB/frame) and build_F (identical
  output to t47 get_F, checked on s218 f2649); later stages can be re-run without recomputing flows.
- diag48.py: stage diagnosis of the 71 T47-missed segments -> res/diag48.md (out/diag/*.pkl).
- ref48.py: switches X (BIGZONE, TRAJ2, TNONE, GROUP); all off = T47. seg48.py: seg47 + OKN switch (ok bodies on >= OKN linked frames seed).
- devset48.py + dev48.py: tune-only dev scoring (NEG = every 3rd no-mover window, MISS/FOUND = T47 segments, CLIP = user clips; no
  +-2 s context, so FOUND is below the real eval). Results logs/dev48.txt.
- eval48.py (FROZEN switches at top), post48.py SET (bar per set, worst PNGs + videos), gate48.py (user clips), qf.sh (final queue).

## Dev log
- Diagnosis (res/diag48.md): one-body test kills 45/71 (tune 21/38), 3-frame confirmation 12 (tune 4), body filling 6 (all tune, mostly
  near), mover pixels 6, region forming 1, validity 1, tracking/segment carry 0. Near (< 0.6 m) targets: long lags nearly all invalid
  (huge flow, photometric fail), target fills 20-60 % of the image, faces untextured; seeds are only edge fragments, filled bodies tiny
  (IoU 0). Mid-range misses: good bodies (IoU 0.75-0.97) rejected by the +-1.8 s trajectory test (before/after direction/ratio:
  starts, stops, turns) or by trajectory 'none' (too few valid lags).
- Dev variants (logs/dev48.txt, tune only): V0 = T47 (MISS 0/38, FOUND 10/16, NEG 0/55). TRAJ2 (hinge/turn allowed, reversal fails)
  MISS 2/38; +TNONE same; +BIGZONE FOUND 11/16, NEG 0. OKN=4/6/8 (temporal accumulation of non-strict ok bodies) MISS 7/3/2 but false
  regions: a background wall zone joined along the box's occlusion silhouette (edge ownership error) and still-target frames (OKN=4).
  -> rejected; FROZEN = TRAJ2 + TNONE + BIGZONE, OKN 0.
- Gate (res/clips48.md): passes exactly as T47 (0/67 false, start +0, end misses 0, middle misses 0, IoU median 0.789; NEG 0/76).
  Videos draw/vid48_t42v_l_s218_t170-174.mp4, draw/vid48_t42v_l_s218_t450-454.mp4 (h264 avc1, decode ok).
- Final queue qf.sh: gate -> tune eval -> post tune -> held-out eval -> post held -> logs/QF.DONE / QF.FAIL.

## Next ideas (not done)
- Edge ownership at occlusion silhouettes (which side owns a moving edge) before any temporal accumulation of weaker bodies.
- Near targets: seeds from short lags only; noise model REL 0.25 |flow| is very conservative for large flows.

## Final (2026-12-19)
QF.DONE. Gate pass. Tune bar FAIL (segments 18/54, false windows 1/329, still-target 1/270, end 14/18, middle 18/18, IoU 0.804).
Held-out s233 FAIL (28/56, false 0/97, still-target 2/137, end 24/28, middle 28/28, IoU 0.767). Summary res/eval48.md, design §92.
Still-flag drawings via dev/stillflags.py. Flow cache cache/*.raw.npz (~11 GB, dev set + clips) kept for reuse; delete if disk is needed.
