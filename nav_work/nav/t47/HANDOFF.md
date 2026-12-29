# t47 — OFFLINE REFERENCE mover detector v2: zero false flags, whole closed outline, >= 95 % frames (design 055 step T47, 2026-12-19)

Offline only (no twin runs, no robot, no paid GPU, no upstream repo changes, no pip installs). nice -n 19, <= 2 heavy processes,
python /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python. Keep t42v frames. t46 is read-only (copied ref46/post46/run46 here).

## User verdict on T46 (2026-12-19, binding)
"Not acceptable. The false mark where nothing moves must be judged right (obvious to a human). Offline must give the moving object's
whole closed outline. In this video it must find >= 95 % of the moving frames - future motion can be used to look back to when it started."

## Acceptance (written BEFORE results; gate on the 2 user clips only, tuning only on them)
Clips: POS t42v_l_s218 sim_t 170-174, NEG t42v_l_s218 sim_t 450-454.5. Truth = seg44 target mask (half res) + truth speed (pose45 tspeed).
- G1 zero false mover regions in both clips: a reported region is false if < 10 % of it lies in the 16 half-px dilated truth mask, or
  if it is on the target while the target is truly still (truth speed < 0.05 m/s; the 0.05-0.1 m/s ramp frames are not counted either
  way). Whole NEG clip: no region at all.
- G2 (REPLACED by user update 2026-12-19, segment logic): POS clip: find the motion START and END from evidence.
  START: first labelled frame within <= 3 frames (~0.2 s) of the truth onset (first frame with truth speed > 0.1 m/s); frames before
  with truth speed < 0.05 must not be labelled (G1). END: the target leaves view while still moving (~173.8 s); last labelled frame
  may miss at most 2 visible frames (truth mask >= 300 full-res px) at the end. MIDDLE: EVERY frame between detected start and end
  with the target visible (mask >= 300 full-res px) is labelled with its filled outline (hit as t46: >= 30 % of the region in the
  8 px dilated mask or >= 75 half px inside): 0 misses, incl. 173.0-173.6 s. Not frame by frame: once confirmed, the object is tracked
  forward and backward through the whole segment (appearance continuity + outline tracking); boundaries = evidence of start / stop.
- G3 outline: reported region = filled closed outline; per-frame IoU vs truth mask (half res) on the labelled visible-moving frames,
  median >= 0.7 (p10 reported).
- G4 onset from evidence: report first frame labelled moving vs truth onset (first frame with truth speed > 0.1 m/s).
Then freeze, run the T46 evaluation ONCE (same sets / columns as t46/res/eval46_P3.md + outline IoU on the full-frame set), compare
T46 / E4 / T45c / T45d. If the gate fails after a solid effort: hand back with frame-by-frame diagnosis + drawn worst frames, no eval.
Videos: draw/vid47_t42v_l_s218_t170-174.mp4, draw/vid47_t42v_l_s218_t450-454.mp4 (15 fps, H.264 avc1, left original | right filled
detection red semi-transparent + truth outline green + time / moving-still text), verified with ffprobe + ffmpeg -f null decode.

## Plan (method; constraints: no NN, no depth / ranging / rigid 3D scene, half res, offline, frames before+after, motion relative to the
## surrounding background over many lags, keep the pose45 yaw-drift fix)
1. Seeds: t46 per-frame detector (unchanged, ref46.py) -> mover edge regions with region velocity v (translation + zoom).
2. Colour zones: connected low-gradient zones bounded by colour edges (structure tensor), edge pixels joined to the adjacent zone.
3. Body = seed filled to whole zones: a zone joins if most of its textured boundary moves WITH v (per-pixel likelihood ratio, moving
   model n.v tau vs still model, each pixel's own rhythm gain as nuisance) and it is not a huge background zone.
4. Body verification (the "one body" test): the FILLED body, all its textured pixels incl. interior, must fit one motion that grows vs
   the surrounding ring, with sign agreement over all body edges (not only the mover pixels), consistent across the +-window in both
   time directions (or a hinge: still then moving / moving then still). Lone edges / shadow lines / turn-induced edges fail.
5. Object = verified bodies linked over >= 3 frames. Carry the object forward and backward frame by frame (rotation-prewarped flow
   inside the body + colour-zone snapping), while appearance continuity holds (mean colour, area ratio, overlap) and scale change stays
   consistent.
6. Moving label: backward from the first verified frame, per frame a hinge test on the forward lags (onset t0 scanned; moving only if
   the motion starts within 1 frame of r, still if it starts clearly later) -> onset from evidence. Forward: carried frames stay moving
   unless the body is confidently still (upper bound of growth < D0 over the centred window).

## Dev log
- 2026-12-19: plan + acceptance written. t46 clip detections copied (out/t42v_l_s218.clips46.pkl).
- 2026-12-19: coordinator relayed user gate update: G2 = segment logic (start <= 3 frames from truth onset, end misses <= 2, 0 middle misses).
- 2026-12-19 dev (dev47a.py seeds/bodies, dev47b.py + seg47.py segment logic, logs/a*.log b*.log):
  * diagnosis of the T46 still-box flag (170.76-171.12): the box was cut by the IMAGE BORDER and occluded by the near pillar; border-cut
    edges and a pillar edge were taken as box edges. Fix: textured pixels and match positions >= 5 half px from the border (ref46 BM=5);
    same cause for the NEG candidate at 450.30 (green wall at the right border).
  * colour zones (low-gradient components bounded by structure-tensor edges) + per-pixel likelihood ratio (moving with the seed motion
    vs still, own rhythm gain free) -> zones whose informative boundary moves with the seed join -> filled closed body.
  * STRICT one-body seed = filled body passes the region test in all centred windows (+-8/16/30), <= 20 % of its informative edges vote
    'still', and the whole-window body-minus-ring displacement series (per lag, translation + zoom) is smooth (R2 >= 0.5 with
    acceleration, parallax nuisance alpha x local rhythm) with before/after halves in the same direction (cos >= 0.5). Bug fixed on the
    way: the parallax regressor must be the local rhythm (body ~ ring), not the body-minus-ring rhythm difference.
    -> strict bodies only 2645-2653 (all on the moving box); 0 strict on the still box and 0 on NEG.
  * object = strict bodies linked over >= 3 frames; anchor body carried frame by frame (similarity fit of rotation-prewarped DIS flow
    inside the body + zone snapping, strict bodies merged when they do not grow it > 25 %); continuity: area ratio 0.6-1.6, mean Lab
    distance <= 18, IoU(snapped, warped) >= 0.4. Track 2635-2674 (lost backward at the pillar occlusion 171.36, forward when the box
    leaves view 173.82).
  * START: each carried frame before the first seed estimates the onset from its forward lags (hinge, t0 scanned, kept if it beats
    'still' by >= 9 chi2 units); onset = median. Estimates [171.42 .. 172.50], median 171.69 -> start 2639 (171.66). NOTE: the spread is
    large (IQR ~0.4 s); a joint long-lag change-point fit (ref47.onset_fit2) and a short-window velocity ramp fit (onset_fit) were tried
    and gave 171.2-171.3 (too early: the body-vs-ring displacement shows ~0.5-0.7 px/frame drift already in the still frames 171.42-171.60).
    The onset is the weakest part of the method.
  * STOP: carried body confidently still (growth + 2 se < D0 over +-16) for 3 frames; never triggered in the clip (box leaves view moving).
- 2026-12-19 GATE PASSED (gate47.py -> res/clips47.md): POS false-flag frames 0/67; truth onset 2639 (171.66), detected start 2639 (+0);
  end 2674 = last visible moving frame (0 end misses); middle 36 frames, 0 misses (incl. 173.0-173.6); IoU median 0.789, p10 0.734,
  min 0.667. NEG 0/76. Videos draw/vid47_t42v_l_s218_t170-174.mp4, draw/vid47_t42v_l_s218_t450-454.mp4 (h264 avc1, 15 fps, 67 / 76
  frames, full decode ok). Speed: t46 stage ~600 ms/frame + bodies/segment ~31 ms/frame.
- NOT DONE (context budget): the frozen one-time T46-style evaluation. Next agent: write eval47 (per eval window +-2 s context run
  seg47.run on the window frames, needs F for all frames in the context -> run46-like frame list, cache in dev/Fc or out/), then the
  eval46_P3 table columns + outline IoU on the full-frame set; compare T46 / E4 / T45c / T45d. Detector frozen as of gate47.py
  (ref46.py BM=5, ref47.py P2, seg47.py PS). F cache dev/Fc (~1.4 GB, clip frames) can be deleted after the eval.

## T47 frozen evaluation (2026-12-19) - how to rerun (nothing deleted; dev/Fc kept by user decision)
Judged only against the absolute bar (no T46/E4/T45 comparison): 0 false movers while nothing moves, every visible moving segment found,
start <= 3 frames from truth onset, <= 2 frames missed at the stop, 0 middle misses, outline IoU median >= 0.7. Any criterion < 100 % = FAIL.
Files: eval47.py (windows + chunks: merged case windows +-2 s context, seg47.run per chunk with temporary F cache dev/evc{0,1}, removed after
each chunk, result out/eval47/*.pkl, resumable), post47.py (table res/eval47.md + res/eval47.json + worst-case PNGs draw/eval/), q47.sh (queue).
Rerun: cd t47; nohup ./q47.sh & ; wait for logs/Q47.DONE / Q47.FAIL. Delete out/eval47/*.pkl first to recompute (post only: python eval47.py post;
PNGs are never overwritten, new ones get _v2). Needs (read only): diag45/out/{tag}.{cases45.json,pose45.npz,depth45.npz}, seg44/seg/{tag}.seg44.npz,
seg44/render44.py, the t42v frames. ~0.62 s/frame (two workers in parallel), 19230 frames, about 1.7-2 h.
