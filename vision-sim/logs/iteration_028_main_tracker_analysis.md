# 028 主跟踪器 10 个样例的逐帧分析（用户看视频后指出 tile_approach、wood_fast 错误很多）

自动分数"轮廓正确"的标准是：覆盖 ≥ 60%，多出的部分 ≤ 25%。这个标准太宽，只框住一个面的箱子也算正确。
按人眼标准重新统计：覆盖 < 90% 算"框小了"，多出 > 10% 算"框溢出"，没有轮廓算"没跟住"。
逐帧结果见 iteration_028_main_tracker_frames.txt。

人眼看是对的帧所占比例：

| 场景 | 比例 |
|---|---|
| pulsing_light_wood | 5% |
| tile_fast | 11% |
| wood_fast | 22% |
| tile_approach | 26% |
| wood_circle | 27% |
| plain_crossing | 34% |
| walker_on_wood | 36% |
| pulsing_light_circle | 71% |
| stop_and_go | 79% |
| carpet_rolling | 93% |

## 原因（看帧确认）
1. **只框了物体的一部分（最主要）。**
   - 方块只框了一个面：pulsing_light_wood 50/100、walker_on_wood 30、tile_approach、wood_fast。
   - 球被高光和暗面切开：tile_fast 90、wood_circle。
   - 原因：同一物体不同面、亮部和暗部之间的明暗分界，被当成了轮廓。
   - 对应 027 设计：光照边 / 轮廓边判断、表面合并（颜色成分相同、亮度比一致、一起运动）。
2. **锁到旁边的大物体上**：tile_fast 30、plain_crossing 25，准星落在球旁边的黄色箱子上。
3. **目标经过大物体前面或旁边时跟丢**：
   - pulsing_light_circle 152–179（红球在绿柱前面，清楚可见）；
   - walker_on_wood 129–137、160（只剩边缘一条细框）；
   - tile_fast 19–39。
   - 对应 027 设计：边的归属、目标层的联合求解。

框溢出很少（每个场景 0–7 帧）。

## 计划
1. 场景层验证模拟：用这 10 个场景的真实帧，检验方块的几个面、球的亮暗两半能否合成一个物体，并且不和地面、背后的物体合并。
2. 与目标层验证（21 个场景）一起写成 027a 第五版设计，附结果和计算量实测，交审。
3. 审查通过、用户确认后接入跟踪器，重跑这 10 个场景，按人眼标准对比前后。

## 场景层验证模拟（debug/design_027a4/scene_merge_toy.py，结果见 scene_merge_results.txt）
- 颜色 + 运动合并（只合并相接的区域）：人眼标准正确帧从 20/39 提高到 33/39，没有把地面或背景合并进来。
  当时边缘检测用的是固定阈值 25/70。
- "两种材质拆开"：
  - 第一版判据（两团间距 > 2 倍团内离散度）是错的：均匀的方块被拆成了噪声斑点。k-means 对单峰分布的比值本来就约 2.7。
  - 改为与"一种材质"时的团内方差比例 1−2/π 比较后，不再误拆。
- 漏进背景的两帧（tile_fast 140、wood_fast 80）：不是边缘漏检。
  - tile_fast 140：球表面映出了紫墙的颜色；
  - wood_fast 80：方块顶面和墙同色。
  - 单帧颜色分不开，要靠运动：区域内部按运动拆分（设计第 7 节）。
- 边缘阈值改为由噪声推出（这一帧噪声下 α 分位数和全画面最大值，约 12/16），检测出了所有真实存在的亮度变化，但球表面的明暗渐变也被切碎了；正确帧降到 24/39。
  - 需要第三条合并证据：分界是渐变（同一表面上的光照）还是突变（不同的东西）。

## 028 scene layer: every piece takes its most likely explanation (2026-11-02)

User's point: fragments of one ball move together; if their motion were wrong they would leave
pieces unexplained between frames (they cannot be uncovered background: there was floor there before).
So segmentation should not be a chain of 0.999 gates.

Change (scene_merge_toy.grow_surface, shared by the check and the video):
- A piece joins when 'part of the target' is its most likely explanation (log odds > 0), against
  'still' and 'moving some other way'. 1 - alpha stays only for claiming which object is the target.
- Prior from the piece's surroundings: share of its outline touching the target vs anything else
  (+1/2 each). Small pieces carry little evidence, so their neighbours decide; large pieces are decided
  by their own colour / motion / ramp evidence.
- Removed the unexplained "skip pieces under 20 px" rule. Diagnosis showed most still-missed pixels
  were such rim slivers, 88-100 % inside the target.
- old_gate=True reproduces the earlier rule for the comparison only.

Results (eye-ok: cover >= 0.9, extra <= 0.1, 39 frames):
| edges           | seed only | old (0.999 chain) | best explanation only | + neighbour prior, no size cut |
| noise-derived   | 11        | 24                | 26                    | 36                             |
| fixed 25/70     | 20        | 33                | 35                    | 36                             |
No frame got worse; extra stays <= 0.03 except the two known leaks.

Remaining 3 failures:
- tile_fast 140, wood_fast 80: target colour equals the background, region leaks at the start
  (extra 0.99). Needs boundary-segment motion grouping (pending).
- pulsing_light_wood 20: the dark top face is rejected by motion (colour+ramp +6.4, motion -9.8).
  The light pulses between frames, so the moved face's brightness does not match; brightness change
  under a changing light should be part of the 'with the target' model. Not yet fixed.

Video: samples/design_027a5/scene_merge_old_vs_new.mp4 (H.264, 1 fps, 39 frames; verified). Cyan
overlay because the pulsing_light_wood target is pink (magenta was unreadable on it).

## 028b leaks: corrected diagnosis and segmentation rework (2026-11-02, in progress)

Correction: tile_fast 140 / wood_fast 80 were NOT "target colour = background". tile_fast: the first
Canny region joined the blue ball, the dark-blue background wall and the green box underside (ball 0.5 %
of it); split_two_materials (k-means into 2) split the wall's gradient instead. wood_fast: the yellow
box joined the WOOD FLOOR (not background) through gaps in the dense floor texture edges.

Changes so far:
- superpixels (SLIC-like, step 8 px ~ (2 x 3.9)^2; colour in noise units) intersected with Canny regions.
- same_material(): adjacent pieces in one edge region merged by chromaticity LL > 0, greedy best pair
  first with pooled group statistics (pairwise union-find chained through 1-3 px pieces: pulsing 160 leak).
- bug fixed: target shift reach hard-coded 12 / 24 px, wood_fast & tile_fast move ~32 px/frame; reach now
  = object size for the target, >= |v|+2 for the pieces. Motion model error measured over the whole target.
- tried and reverted: dropping colour of pixels within 2 px of edges (outside pieces then joined on the
  prior alone).
State: the 3 named frames fixed (tile_fast 140 0.94/0.01, wood_fast 80 0.99/0.01, pulsing 20 0.98/0.03),
pulsing 160 leak fixed with greedy merge. Full 39-frame rerun with greedy merge not done: it is ~2 min/frame
in pure Python. Open: rim slivers with blended colour (wood_circle 140/160, stop_and_go 40/60 at cover
0.88-0.89), tile_approach 80 superpixel straddling a 341 px target.

## 029 detector v1 on the tracker's worst frames (2026-11-02)

debug/design_029/object_check_v1.py, inputs only through sensors.Inputs (images, gyro, encoder
kinematics, intrinsics; truth fields raise). Camera motion from the two images (coarse to fine,
kinematics as loose prior; recovers up to 4 deg/frame to 0.03-0.05 deg with no sensor at all).
Bugs fixed on the way: Gauss-Newton sign; border interpolation contaminating coarse levels; ECC
homography diverging on small uniform objects (now translation, affine only if BIC pays).

Results (images debug/design_029/v1/*.png, verdict written on each panel): tracker outline FAIL in
all 7 frames; true outline PASS in tile_fast 70, pulsing_light_wood 76, wood_fast 20, plain_crossing
45; near pass walker 150 (9 px), stop_and_go 89 (12 nats); FAIL wood_circle 60 (edge transition is
2-3 px, rim fixed at 1 px; must be measured from the image).

Correction: plain_crossing 45 - the tracker is locked on the BALL'S SHADOW on the floor (camera is
mounted a quarter turn: image right = world down), not on "a thin rod" as I said earlier. The detector
says FAIL for the wrong reason ("left out 42 px" = the shadow's penumbra moving with it); the right
verdict is "this outline is a shadow cast by the ball". Needs the shadow explanation (next).

## 029 detector v2: measured edge rim, shadows from physical evidence (2026-11-02)

debug/design_029/object_check_v2.py (images debug/design_029/v2/*.png). Added:
- edge rim width from the outline's own brightness profile (blend share below pixel noise);
- floor memory: median of the past 30 frames carried by the floor plane; valid only where the past
  views agree (MAD vs noise at alpha) - a wall/box face carried as floor scatters and is not used;
- shadow vs object log Bayes factor: I = memory x rho (one smooth factor < 1 for all channels) vs own
  appearance with a free colour; shadow only if darker than memory beyond 3.29 se, else "background as
  remembered";
- revealed area now from the camera motion fitted on the images (was the kinematic rotation), widened
  by the rim: this was the real cause of the wood_circle false alarm (camera follows the ball, the
  background slides 2.5 px past it), not a shadow - v2's first run had labelled it "its shadow",
  which the control render disproved (ratio 1.001); fixed by the memory validity test.
Result: all 7 true outlines PASS; all 7 tracker outlines FAIL; plain_crossing 45 tracker outline is
reported as "a SHADOW on the floor" (log BF +5: weak, plain floor, colour and darkness only).
Open: wood_fast 20 tracker outline (cover 0.97) is flagged with only 111 nats spread over the whole
7309 px floor region: the real misses are the box corners - needs part-level localisation (5a).
Correction to the line above: "all 7 true outlines PASS" was wrong when I said it - wood_circle (4 px,
2 nats) and walker (9 px, 6 nats) true outlines were drawn FAIL, because the verdict counted any
flagged pixel. The user caught it. Fixed: a piece counts only if its evidence exceeds the cost of
stating its outline (chain code, ln 3 nats per boundary step). Now all 7 true outlines PASS; tracker
outlines FAIL in 6; wood_fast 20 tracker outline (cover 0.97, misses box corners) now PASSES - its
evidence was spread over the whole floor region, so it does not pay for that region's outline. The
pieces must be the shape parts (5a), not colour regions, for small misses to be found and located.

## 029 detector v3: segments along the outline, kinds of findings (2026-11-02)

debug/design_029/object_check_v3.py, images debug/design_029/v3/*.png (legend at the bottom).
- evidence per 8 px outline segment, strips inside/outside beyond the measured edge blend; best
  contiguous runs that pay for their outline (chain code);
- each finding classified by model comparison: object motion / background motion (each with a smooth
  brightness gain a + bx + cy, BIC) / nothing explains it (uniform colours); inside pieces that a local
  motion of the object explains as well as the background (uniform patches of a deforming object) are
  not findings;
- object motion BIC now counts independent samples (counting every pixel let a wrong 8.5 % affine win
  on the walker).
Result: true outlines PASS 6/7 (plain_crossing 45: 87 px of the ball's own shadow on the plain floor
reported as 'moves with it', 9 nats - shadow geometry evidence still missing). Tracker outlines FAIL
7/7. Kinds: wood_circle / walker / pulsing_wood / wood_fast 'moves with it' (left out); stop_and_go
'stays with bg' (the box) + 'unexplained' inside; plain_crossing 'outline is a shadow'; tile_fast
'unexplained change' - the tracker outlined the dark side of the ball, whose terminator moves with the
head light (camera turned 4 deg), not with the ball, so its fitted motion explains nothing else.
Open: wood_fast 20 - verdict right (corners missed) but the reported strip is floor partly in the box's
soft shadow, static in the clean frames (truth check), not the corners: wrong location, not yet traced.

## 029 detector review (logs/iteration_029_detector_review.md) and the v4 plan (2026-11-02)

The review found v3 unusable: true outlines FAIL in 5/14 plain_crossing and 5/7 walker frames that were
not hand-picked; 6 of 7 images had a wrong location or kind; several of my log claims rested on the
no_shadow control render, which darkens the WHOLE floor (MuJoCo: switching a light's shadow off changes
its shading, -3 % overall), so it is not a shadow mask. Those claims are withdrawn. New control: the scene
rendered without the target (geom group hidden): clean - no_target = everything the target does to the
picture (itself, its shadow, its reflection). Re-recording all 10 runs.

v4 (by cause, not by frame):
1. motion evidence independent of the outline: dense optical flow (cv2 DIS) forward and backward,
   minus the camera's displacement field (camera fitted on the images); the outline no longer supplies
   the motion that excuses it. Object motion: several starts (flow median inside, centroid shift,
   camera motion), best by BIC, checked against the flow.
2. noise measured, not set: flow error vs local texture (structure tensor), from the background each
   frame; correlation length from the residual autocorrelation; a cost for picking the best of many
   candidate runs (ln of the number searched). No clip, no 3.29, no half-pixel constant.
3. uniform surfaces: the outline must lie on a real edge of this frame (step vs no edge vs ramp at
   the outline, per segment); 'outline not on an edge' is a finding.
4. remove the single-frame patches (+-3 px own-motion search, chain-code charge, 3.29 shadow gate);
   shadow by model comparison only, labelled 'consistent with a shadow', no caster claimed.
5. robot inputs get declared noise (kinematic pose: backlash/trunk sway 0.5 deg, 5 mm), so the camera
   motion must come from the images.
6. drawings: no stretching, a colour per kind that no scene uses, only the finding's pixels painted.
7. every round: all 7 images AND the true-outline false-alarm count over all frame pairs, then the
   reviewer checks images + code before anything goes to the user.

## v4 result and the v5 method (2026-11-02)

v4 (dense DIS flow along outline strips) was worse: true outlines flagged in 4/7; 'outline not on an
edge' never fired; the measured flow correlation area is 400-600 px, so strips became 24 px wide.
Structural cause: dense flow is smoothed across motion boundaries, so the object's motion bleeds into
the background next to it - flow is least reliable exactly where the detector needs it. Abandoned.

v5 method (sent to the reviewer before implementing in full):
1. edge on the outline: per stretch, step vs constant/ramp (BIC) across the outline.
2. edge ownership: an occluding edge moves with the object in front. In frame t-1, along the same
   normal, find the edge near the point the object's motion maps back to and near the point the
   background's motion maps back to; compare positions with the edge-localisation noise
   (pixel noise / gradient). Findings: outline not on an edge (uniform or ramp = light), outline on an
   edge that moves with the background.
3. outline along an internal crease (one face of a box): the region just outside is tested
   photometrically (object vs background motion), with interpolation variance in the noise, measured
   independent-sample area, and ln(number of stretches searched) as the price of picking one.
4. shadow by model comparison; the 'its shadow' / caster claim dropped.

## v5 work plan after the method review (logs/iteration_029_v5_method_review.md), 2026-11-03

User: "做好了再给我看" - nothing goes to the user until the reviewer signs off.
Acceptance: (a) true outlines: false alarms over ALL frame pairs of the 10 runs ~ 0, 'undetermined'
allowed with its reason; (b) tracker frames with mask_cover < 0.6 or mask_extra > 0.25 reported FAIL
with the right kind; (c) reviewer checks the 7 images and the code and finds nothing wrong.
Decision (user rule: only past frames judge the current image): evidence may be accumulated over past
frames; when it still cannot decide, output 'undetermined' with the reason.
Order:
 A. cache the camera motion per frame pair, fitted with NO exclusion mask (robust loss) so no
    hypothesis or truth leaks into it; check it matches the masked fit.
 B. per stretch of outline: inside patch and outside patch, each with its own displacement likelihood
    over a window covering the background's and the object's displacement (integer shifts, no
    interpolation). Bayes factors: outside moves with the inside patch / with the background / on its
    own; inside moves with the object (pooled inside patches, spread measured) / with the background.
    Decision table -> left out, taken in, another motion, undetermined. Stretch length = report
    resolution (8 px, sensitivity reported); decisions are Bayes factors, the free model pays ln(window).
 C. harness over all frame pairs (true outlines and tracker outlines), false alarms sorted by cause using
    the no_target control (reflection / shadow / object / background).
 D. lighting: global gain shared by both motion models, camera-fixed head-light field, reflections
    (additive, mirrored about the floor), shadows tied to a caster.
 E. static things off the floor: own depth from parallax.
 F. edge vs shading with the camera blur measured on static background edges.

## v5 patch test failed; v6 edge motion (2026-11-03)

v5 (per-stretch patch displacement likelihoods): missed the tracker errors on uniform objects with small
relative motion (wood_circle, walker, pulsing) and flagged 'another motion' next to true outlines
(likely reflections/shadows). Pixel patches carry no evidence on uniform surfaces. Abandoned.

v6 part 1, debug/design_029/edge_motion.py: motion of every reliable edge of frame t relative to the
background, independent of any outline (edges findable again: slope above the peak test; a still edge
may lie at any distance 0.1 m .. infinity along its ray; model error measured on edges whose distance
does not matter). Results on the 7 frames (debug/design_029/v6/edge_motion_7frames.txt, images
edges_*.png): background edges wrongly 'moving' 1-16 % (plain_crossing 16 %); target edges seen moving
33-96 % (tile_fast only 60/182: its camera translates, so 'still but close' explains them).
Tried and reverted (each made other frames worse): rotation refinement on all edges with the depth
interval (degenerate: rotation hides in the interval, 1.6 deg), refinement on depth-insensitive edges
(plain_crossing 16 % -> 38 %), local reference from neighbouring edges (cancels the target's own motion,
the target is ~50 px). Stopped tinkering; sent to the reviewer for the cause analysis first.

## Edge motion after the edge-motion review (2026-11-03)

Review logs/iteration_029_edge_motion_review.md: false 'moving' background edges were mostly edge
localisation (no sub-pixel position in t, parabola snapping to the grid, too small error model) and
edges not visible in t-1; the target's missed edges were wrong matches (nearest peak = a tile seam).
Also found: record_runs.py no_target render kept the reflection flag off -> fixed, all 10 runs
re-recorded (all match summary.json).
debug/design_029/edge_motion3.py (current):
- reviewer's implementable variant: sub-pixel lobe centroid in both frames, not-seen output, model
  error = robust RMS about zero on distance-insensitive edges (+ slope term);
- candidate choice by prior x appearance: prior 1/3 each still-on-the-floor (floor plane prediction,
  checked accurate to 0.12 px median on tile_fast), still-at-another-distance (interval), moving; both
  sides / one side kept their look (mixture), profiles aligned at sub-pixel positions, alignment error
  0.5 px times slope in the variance (without that, 1026 floor edges jumped 16 px on tile_fast).
7-frame result (debug/design_029/v6/edge_motion3_floor_7frames.txt): background wrongly moving
0.6-4.5 % (pulsing 11.8 % of 93); target edges moving: tile 111/182 (was 66), plain 171/182,
wood_fast 180/187, stop 104/117, wood_circle 57/78, pulsing 74/162, walker 73/180 (0.8 px relative
motion: within noise, 'still/undetermined' is the honest answer).
Next: the target's own shadow and reflection edges (50-74 moving per frame, right outside the true
outline) need an explanation before the detector is assembled; then false alarms over all frames.

## Detector v6 (edges first), 2026-11-03

debug/design_029/object_check_v6.py: edge motion (edge_motion3) + per-stretch evidence ON / INSIDE /
OUTSIDE the outline; object motion fitted on the outline's own edges (robust, translation or affine by
BIC; the ECC fit on the region failed on fast uniform objects: deformation spread 15-27 px); floor
layers (memory x gain + offset) explain the target's shadow/reflection edges.
Fixes by cause (each checked on the 7 frames, diagnosed with truth for evaluation only):
- ON edges weighted by orientation (outline normal vs edge normal, 15 deg declared) - T-junction edges
  of background things ending at the outline were read as 'outline on a background edge';
- edges in the strip the outline swept between the frames carry no evidence (covered/uncovered);
- an ON edge whose OUTER side is a floor layer is a contact with the object's own shadow/reflection,
  not evidence (the first version tested both sides, so it never fired);
- floor memory normalised to this frame's light by one global gain (pulsing light invalidated it);
- every edge measurement may be a wrong match (5 %, the measured background false-moving rate):
  likelihood mixture, so 2 mismatched edges no longer outweigh 13 consistent ones (wood_fast 20).
7 frames: true outlines PASS 6/7 (tile_fast 70: a zero-margin finding); tracker outlines FAIL 5/7
(missed: tile_fast 70 - cut along the terminator, most target edge matches wrong at 26 px/frame;
wood_fast 20 - 3 % corner miss, too little evidence).
Running: all frame pairs, true outlines -> debug/design_029/v6/all_true.tsv (false-alarm rate).

## v6 over all frame pairs: 41 % false alarms on true outlines -> RAFT flow (2026-11-03)

debug/design_029/v6/all_true.tsv: 711 of 1736 true outlines FAIL (tile_approach 152/178, walker 114/178,
tile_fast 107/164, pulsing_light_wood 88/164, stop_and_go 76/178; others 18-62). Kinds: outline on a
background edge 405, another motion 299, left out 270, taken in 46. The 7-frame tuning did not
generalise. Root: the hand-made edge matching between frames (fast motion, tile texture, reflections).
Decision: motion evidence from RAFT optical flow (torchvision raft_large, local CPU, 1.8 s per direction;
user's earlier decision: flow comes from a network), forward-backward for occlusion; keep the
detector's reasoning (still segment over depth, object motion fit, swept strip, floor layers,
mismatch mixture, runs). torchvision 0.26.0 installed in the venv; weights fetched with curl (the
venv's python failed the SSL check). Flows cached: data/seq029/raft_<world>.npz (cache_raft.py).

## v7 (RAFT) partial run and the change of direction (2026-11-03)

v7 over 1549 of 1736 pairs, true outlines: PASS 1340, UNDETERMINED 194, FAIL 15 (debug/design_029/v7/all_true.tsv).
RAFT's error is correlated over ~500 px (independent-sample area), so v7 claims little either way: few
false alarms, but on the 7 frames it caught only 2 of 7 tracker errors.
Asked by the user whether the goal is reachable, I said: not soon on this path (moving head, two-frame
evidence); with the camera still, much easier (background known). User: try the still camera, no
network needed for now; "先不用给我看，你做到完美或者觉得提升不了了再给我看".
New: design 030, still camera. debug/design_030/record_static.py -> data/seq030 (head at home pose,
target on its usual path, same image formation and noise; controls: no_target, segmentation).

## 030 still camera: segmentation from the image sequence alone (2026-11-03)

debug/design_030/still_segment.py (past frames only; truth only in score()). Per frame: noise from the
frame difference; one global light gain; background = per pixel the value seen most often so far
(mean of the frames that agreed, count n_b; a stable run longer than n_b replaces it - majority rule,
no threshold); change = 'any colour' vs 'the background' per pixel; the object = the changed piece that
moves now (frame difference), else the one where the object was.
Results (share of visible frames with cover >= 0.9 and extra <= 0.1):
 v0 (selective background only): 2-100 %, ghosts of the start position everywhere.
 v1 (majority background, moving piece): carpet 94, pulsing_circle 89, stop_and_go 96, wood_fast 96,
    wood_circle 90, tile_approach 89, walker 76, plain_crossing 100, tile_fast 36, pulsing_wood 100.
    Remaining: start-up frames 0-4 (no background yet: must be reported 'not yet known', not an
    outline); tile_*: the target's REFLECTION on the tile floor is picked (larger, moving, coloured);
    walker: slow object present from frame 0 learnt into the background.
 v2 tried two changes at once and got worse; A/B on 4 worlds: 'object region does not teach the
    background' (E) helps (walker 76 -> 85); the region layer test (L) hurt because its opaque model
    assumed no own detail. Fixed opaque model (own detail with its own variance): L+E on 4 worlds:
    plain 100, pulsing_wood 100, tile_approach 93, walker 77. Running L+E vs E on all 10.

## 030 review and the realistic direction (2026-11-03)

Review logs/iteration_030_review.md: the object + shadow + reflection decomposition explains 94-97 %
of what the target changes, but only with the object's solid volume (one depth d: 69-86 %); the
camera's optical axis is horizontal, so the reflection is on the same image rows as the object (exact
cue, no depth); the top light is directional, straight down, so the shadow is the object's top
footprint; the main code bug is the reflection colour model (reflections add the object's colour);
RHO_MIN on the wrong side (darkest shadows 0.28-0.34); one global gain is wrong for the pulsing lamp
(only the top light pulses); walker ghost loop via EXCLUDE_OBJ; 20 px minimum, high-pass sigma,
B > 5, ref > 1000 unexplained; correlated pixels counted as independent in the BIC; metric should be
eye-level (error parts thicker than 1 px, by kind) and score invisible frames too.
User's decision (2026-11-03): realistic direction - a network does perception, hand-written
object-level reasoning checks consistency (vanish / size jump / below the floor / reflection mirror /
static region taken in / appearance continuity) and asks the network to redo. The 030 findings feed
the object-level checks. User asked what reasoning is for if perception were perfect: identity over
time, where a hidden target is, which mover to follow, staying undetermined when truly ambiguous,
turning judgments into head motion; plus checking imperfect perception. I corrected an overstatement:
the 21-scene toy (target_layer_v5) uses true perception and does not claim correctly in all frames
(0 wrong claims; e.g. exit_reenter 14/28). Its 21 videos re-rendered: samples/target_layer_toy/.
Next: SAM 2 video segmentation, local CPU speed first; cloud only after asking with a cost estimate.

## 031 SAM 2 video segmentation, upper bound (2026-11-03)

debug/design_031/sam2_track.py: SAM 2.1 tiny, video mode, local CPU 2.1 s/frame, on the moving-head
runs (data/seq029); first prompt = the TRUE box at the first visible frame (upper-bound test of the
network; the real system must get it from motion detection). Strict metric cover >= 0.9 & extra <= 0.1:
carpet 100, pulsing_circle 100, stop_and_go 100, wood_circle 100, tile_approach 100, plain_crossing
100, tile_fast 100, pulsing_wood 98, walker 74, wood_fast 15; no output while the target was not
visible. (Current tracker, lenient metric: 97/79/96/50/93/66/38/80/76/88.)
The two failures are one kind: SAM 2 keeps only the lit face of a box (wood_fast: the darker top face;
walker: the darker bottom face) - a cut along light and shade. Next: object-level check - an adjacent
region that moves rigidly with the target (RAFT flow, cached), has the same colour mix and hides the
floor texture belongs to it -> re-prompt SAM 2 (positive point) or pick its whole-object mask level;
then automatic first prompt from motion; then vanish / jump / below-floor / reflection checks.

## 032 monocular relative depth (2026-11-03)

User: edges/junctions are ill-defined in real images (textured, non-smooth surfaces) - I had agreed too
quickly; use a per-pixel depth map: absolute depth is not available from one frame, relative depth is.
debug/design_032/depth_check.py: Depth Anything V2 (small / base, transformers, local CPU) vs the true
depth re-rendered from the recorded state (evaluation only), 6 frames.
- Fed as recorded (camera a quarter turn): fails on plain_crossing (whole-frame error 68 %, the
  reflection ball predicted as a raised object) and misses the small box in wood_fast (jump 0).
- Fed UPRIGHT (the robot knows its camera mounting): whole-frame error 1-2 % on all 6; jump at the true
  outline 36-100 % of the true jump (small) / 42-84 % (base; wood_fast small box 0.46 of 0.55), at
  1.5 px from the true outline (the 1x segmentation's own offset), 2-9 px wide; the target's shadow
  and reflection predicted at the floor's depth in all 6 (not fooled).
Use: occluding boundary = depth jump; faces of one object = continuous depth with a change of normal;
shadow/reflection = floor depth. First use: the faces SAM 2 leaves out (wood_fast, walker).

## Plan agreed 2026-11-03: two steps
User: joint training with consistency losses would let outputs correct each other - why not done? I
answered: it is done (cross-task consistency, depth-normal, self-supervised depth/flow/pose, panoptic +
depth) but limited by data with all labels, consistency satisfiable by being wrong together, negative
transfer, consistency only approximate, scale of single-task foundation models. For us: sim gives all
labels, and consistency losses need no labels on the robot's own video.
Step 1 (now): off-the-shelf models (SAM 2, Depth Anything upright) + object-level reasoning checks on
the 10 scenes; find which consistency constraints really help.
Step 2 (later): a small joint model trained with the constraints shown useful in step 1.
Ideas to shrink the network (to be measured in step 2): gravity-aligned input; known geometry as input
(floor depth map, ray directions; predict the residual from the floor); temporal warp of the last output
by the known camera motion, predict only the change; derive normals / occlusion / static flow by formula;
image-formation layers in the decoder (albedo, shading, reflection recomposed); distillation from the big
models filtered by consistency; foveated processing around the target.
Started: depth for all frames of the 10 moving-head runs -> data/seq029/depth_<world>.npy.

## 032 three cues complete SAM 2's mask (2026-11-03)

Depth alone (depth regions mostly covered by the mask) recovered 45 % of what SAM 2 missed on wood_fast
but failed on the walker: it stands in front of a box at almost the same depth. Combined cues
(debug/design_032/complete_three_cues.py): each colour region next to the mask joins when depth
(continuous vs jump), motion (RAFT flow with the mask vs with the background) and colour (same mix vs
any) log LRs sum > 0; floor-plane regions never join. Strict metric, frames ok, SAM 2 alone -> with cues:
wood_fast 26 -> 174 /178, walker 133 -> 178 /179, tile_approach 179 -> 179, pulsing_wood 162 -> 164 /165;
none broken. Running the other 6 worlds (debug/design_032/three_cues_rest.txt). Still the true first
prompt (upper bound).
Other 6 worlds with the three cues: carpet 179/179, pulsing_circle 179/179, stop_and_go 179/179,
wood_circle 179/179, plain_crossing 165/165, tile_fast 166/166 - nothing broken. All 10: 98-100 %
(remaining: wood_fast 4, walker 1, pulsing_wood 1 frames). Next: automatic first prompt (no truth),
object-level checks (out of view, re-entry identity, reflection/shadow never the target), review.

## SAM 2 point prompts outside its own mask (2026-11-03)
User asked whether SAM 2 can cut the left-out face, since it got it wrong. Tested before relying on it
(debug/design_032/sam_parts_check.py): points every 10 px along SAM 2's video mask, 4 px outside;
image predictor, 3 levels per point. In all 5 failure frames tested (wood_fast 92/113/141, pulsing_wood
53, walker 150) some answer is exactly the missed dark face (99-100 % of it, 1-3 % non-target), but per
frame 5-10 other answers that bring the face are mixed with background (floor/box), and SAM 2's own
score of the clean one is low (0.38-0.49 except 0.95). So SAM 2 CAN cut the face; choosing which answer
must come from the three cues (depth, motion, colour), not from SAM 2's score.

## SAM 2 point answers as candidates, judged by the three cues (2026-11-03)
complete_three_cues.py --samcand: candidates = SAM 2 image-predictor answers to points every 10 px just
outside its video mask (3 levels, deduplicated at IoU 0.9, SAM 2's own small hole/sprinkle cleanup on via
a CPU connected-components replacement, debug/design_032/sam2_cpu_cc.py); mostly-floor answers not judged;
the rest judged by depth + motion + colour as before. The 3 remaining failures: wood_fast 113 and 141,
pulsing_light_wood 53 -> all fixed (cover 1.00, extra 0.02-0.04). Images:
samples/design_032/remaining_failures_samcand/. Not yet run on all frames of the 10 worlds.
Also tested: extra positive points inside the first box (centre, 25 % in) do not make SAM 2's video mode
take the whole box (wood_fast still 26/179): the points fall on the lit faces.
Full run of --samcand (whole SAM 2 answers): worse than v2 on wood_fast (155/178 vs 176): mixed answers
(dark face + its shadow, or + the box behind) joined whole, motion dominating. Fixes: floor never joins
pixel by pixel (--floorpx) -> 14 of 23 fixed; SAM 2 answers cut by the colour/depth regions, each piece
judged (--split; only answers that touch the mask and are not mostly floor are cut - cutting the floor
answers made it quadratic and took 1.5 h for nothing) -> all 28 failure frames of v2 and samcand fixed
(wood_fast 25, walker 2, pulsing_wood 1). Why v2 failed exactly on wood_fast 113/141: the dark face's
brightness crosses the floor's beside it as the box moves (108 vs 119, 113 vs 110), the colour edge has
a gap and the region leaks into the floor; pulsing_wood 53: cause of the gap not identified.
Next: full run of --samcand --floorpx --split on all 10 (~7 s/frame, ~3 h).
Full run --samcand --floorpx --split, all 10 runs: every frame ok (strict cover >= 0.9 & extra <= 0.1):
wood_fast 178/178, walker 179/179, pulsing_wood 165/165, carpet 179/179, pulsing_circle 179/179,
stop_and_go 179/179, wood_circle 179/179, tile_approach 179/179, plain_crossing 165/165, tile_fast (below).
Upper bound: the first box comes from truth; startup / automatic first prompt not addressed (user: not needed now).
tile_fast              frames 166: SAM 2 alone ok 166, with three cues ok 166 (fixed 0, broke 0)

## Review of step 1 (logs/iteration_032_review.md), 2026-11-04 (after the macOS 15.8.2 upgrade; env checked OK)
Reproduced: final masks score exactly as final_run.txt; videos = saved masks (samples/design_032/videos/).
Found: (1) bug - colour-region Canny thresholds computed against the RAW previous frame (33-67 % too high
on wood_fast, half the regions) - possibly part of the f113 'edge gap'; (2) undeclared truth gate
`if t.sum()<=50 or Mk.sum()<30: continue` (no effect on these runs, must go); (3) unsourced rules that
decide joins: colour noise floor 0.005, +log(0.25) 'any colour' density (should be +log 2 for the
chromaticity triangle), 'mostly floor -> not cut' (speed shortcut), 'not touching the ring -> not judged';
(4) the strict metric misses visible errors: wood_fast f69 (white strip chosen), f113 (fragments on
another object), f147 (dark face still missed), pulsing_wood f53 (spur + 92 px detached piece); a narrow
dark face is 5-8 % of the area, below what cover >= 0.9 sees; (5) not shown: other seeds, automatic first
prompt, re-entry, speed (7 s/frame), real images.

## 033 (2026-11-04): eye-level criterion, three hypotheses (in progress)

User's criterion (2026-11-04): differences within 1-3 px of the true outline do not matter; a missed
pixel deeper than 3 px inside the true outline (hole, thin missing strip) or a chosen pixel more than
3 px outside it is an error, even one pixel. Measured on 032's final masks: wood_fast 46 frames wrong,
walker_on_wood 22, pulsing_light_wood 4, carpet_rolling 1 and tile_fast 1 (1 px each, as SAM 2
alone), others 0.

Fixed from review 032: Canny thresholds now against the previous frame carried by the camera; the truth
gate removed (frames processed whenever SAM 2 has a mask; truth only scores).

Diagnosis (debug/design_032/diag_*.txt, complete_three_cues.py --diag):
- floor pieces next to the object joined because they move with it: the shadow (the judge compared only
  'with the mask' vs 'background');
- answers 'mostly floor plane' dropped whole, with true dark-face pixels in them;
- pieces of an answer not touching the mask, or < 10 px, never judged: pinholes;
- a 'piece' was a colour x depth label, not connected: detached spur (pulsing f53).
Measured (blur_width.py): RAFT flow and the depth network carry an object's value only ~1 px past
its outline -- my earlier '2-9 px blur' explanation to the user was wrong and is withdrawn.

design_033/complete_v3.py: connected pieces per SAM 2 answer, any size, growing out from the mask;
three hypotheses per piece (object / on the floor: floor, shadow, reflection / something else); depth
continuity allows the surface's own slope across the gap (a crease is continuous); cues robust with
outlier rates measured on the 10 runs (outlier_rates.py: depth 12 %, flow 11 % of pixels); colour
'same surface' as a 2-component mixture fitted on the 10 runs (chroma_faces.py: weights .61/.39,
spreads .0042/.0405; the old 0.005 was far too narrow for multi-coloured objects and lit faces).
Judging SAM 2's own outline pieces (--shrink) tried and turned off: it removed more true pixels than
false. Prior P(object) being calibrated on judged pieces (calib_pieces.txt).
Prior calibrated (calib_pieces.txt, 147 sample frames over the 10 runs, 12574 judged pieces): 4 % of
judged pieces are object (by count) -> PRIOR_O 0.04. Enclosed holes of SAM 2's mask added as pieces.
Local colour reference for the object tried and dropped (drifts along chains: wood_fast f150 leaked
701 px); local reference kept for the floor side (a shadow has the colour of the floor beside it).
Failing frames of 032 + 15 sample frames per run, prior 0.04: wood_fast 6 wrong (1-6 px misses SAM 2's
answers never cover), walker 3 (2-7 px of the lit side face: depth reads a ~3 sigma step), pulsing 1
(f144: a 4-6 px contact-shadow band joined: depth equal at the contact line, floor fit unreliable near
objects, colour only ~1 nat). Full run of all 10 runs started (full_v3.txt).

### 033b (2026-11-04): full run of 033 and fixes

Full run of 033 (prior 0.04), eye-level wrong frames (032 → 033): wood_fast 46 → 10, walker 22 → 4,
pulsing 4 → 6, carpet 1, tile_fast 1, others 0. But two NEW large leaks: pulsing f15 (12 326 px, the
whole box behind the target) and walker f139 (3 787 px, the neighbouring box's dark face). Diagnosis
also blamed far pixels on the wrong piece (last piece covering the pixel, not the one that joined it): fixed.

Causes and changes (each measured, not tuned to the case):
- 'Something else' only allowed background motion: it may also move on its own (one translation fitted to
  the piece, Laplace evidence; at one sample this equals the uniform density). Fixed walker f139.
- The depth slope used for the continuity noise was read on the border strip, where the gradient is the jump
  itself: now read inside each surface, 3..8 px off the border.
- Prior P(object) now depends on the piece's size / mask size, measured per bin on the 12 574 calibration
  pieces (prior_size.py / prior_size.txt): 6.4 % for tiny pieces down to 0.035 % above 3x the mask
  (0 of 1409 were object). Fixed pulsing f15 (piece 6x the mask, decided on ~1 nat before).
- At the contact line the depth net smears the object's depth 4-6 px onto the floor (contact-band pieces read
  6-23 sigma above the floor plane, the floor beyond on it). Physically floor and object base share depth there,
  so 'on the floor' depth = mixture of floor plane and continuity with the object; weight measured by EM on
  9 929 floor pieces: W_CONTACT = 0.236 (contact_weight.py, calib_contact.txt). Fixed pulsing f21/f23/f147 bands.
- Pieces also from pixels no SAM answer covers (colour x depth cut), and holes of the grown mask judged too.
- --shrink re-tested with all this: fixes pulsing f144 (band inside SAM 2's own mask) but breaks f46, f109: stays off.

Problem frames after the changes: pulsing f144 (5 px, in SAM 2's mask), walker f121/f125 (2-4 px, lit face,
depth step ~4 sigma and colour both say no), wood_fast f49/f50 (1-3 px at the crease, depth step 4-5 sigma).
Full run 033b: full_v3b.txt.

### 033c (2026-11-04): user rule on holes, independent review, fixes

User: within 3 px either way is fine, but a HOLE inside the chosen region (enclosed target pixel) is an error at any
depth. Scorer (eye_errors + holes_of) and render_problems.py updated; problem frames rendered in
samples/design_033/problem_frames (original | result, colours in render_problems.py).
Full run 033b' (own motion for O as well): pulsing 3, walker 1 wrong at 3 px; with the hole rule pulsing 4
(f46, f108, f109, f144), walker 3 (f125, f126, f131).

Independent review (agent, given user_feedback.md) found, among others:
- diagnosis attributed misses via the last-covering-piece map (shares > 100 %): fixed, attribution by each
  piece's own judged pixels;
- regrown-hole dedup keyed on the original piece: a region equal to a rejected outside piece was never judged as
  a hole: fixed, keyed on the exact unchosen pixel set;
- colour compared with the whole-mask MEAN while CHROMA_MIX was measured part-to-part: now a mixture over the
  object's colour regions (area weights);
- HOLE_PRIOR would become 'fill holes' (fails on objects with real openings): not used; holes decided by evidence;
- other points open: motion over-weighted (per-pixel sum / A_f, model error shared across the piece), contact and
  motion caps leave O vs S to colour + prior, calibration selection bias, no held-out posterior calibration check,
  B colour density uniform, temporal cue (previous completed mask) missing, unexplained constants list.
With fixed diagnosis: walker pieces are MIXED 1-2 px slivers (41-78 % true): no piece decision can be right.

Hole refinement (refine_proto.py, then refine_holes in complete_v3.py): GrabCut with only the enclosed holes
open. On saved masks: walker 3 -> 0, wood_fast 3 -> 0, pulsing 4 -> 2 (f109 thin top face, f144 SAM band left),
no frame broken in any run. Band around the outline open as well (band 2): fixes 9 but breaks 6 (thin dark
faces eaten): not used. Real-opening test (refine_gap_test.py: a square inside the object replaced by real floor
pixels, removed from the mask): 10x10 0/192 filled, 4x4 0/192, 2x2 2/192 (wood on wood). So holes are decided by
colour evidence, not filled blindly.
Calibration of depth reliability vs piece thickness (depth_eps.py, calib_eps.txt) running.

### 033d (2026-11-04/05): errors found by full runs, stop-and-fix

User: a hole within 3 px is fine after all (only depth from the true outline counts); stop a full run at the
first wrong frame (don't finish it).
- Hole refinement (refine_holes, GrabCut with only holes open) kept: fixes deep holes (wood_fast f49/f50 17 px).
- Depth outlier rate per model vs piece thickness (depth_eps.py): object continuity 40 % (< 2.5 px), 10 % (thicker);
  floor plane 38 % then 1.4-7 %.
- Temporal cue (each piece followed back by its own flow into OUR previous result; causal): first estimate from 39
  sampled object pieces said a missing face is 1 % -> lost a newly visible face (pulsing f46/47); re-measured on
  all frames of 5 full runs: 2.5-6.5 px thick object pieces 84 % in previous (others 13 %), >= 6.5 px 99.8 % (2 %).
  Fixes pulsing f109 (thin top face that depth reads as floor).
- 'Something else' got local references (colour and depth of the non-floor surface beside it, 1/2 vs a new surface):
  f144 band = the face of the box BEHIND the target, not a shadow.
- f22 (8 436 px, the box behind): the object's own-motion option was uniform like B's, so motion stopped
  discriminating. Now a part of the object moves within SIGMA_DEV = 1.0 px of the mask motion there (20 % outliers),
  measured on 739 object pieces (motion_dev.py).
- f84 (teal background piece joined): the colour 'parts' included a sliver of the neighbour at SAM 2's outline.
  Parts now measured >= 3 px inside the mask.
- carpet f86 (1 px, 134 px away, in SAM 2's mask): bits of SAM 2's mask apart from its body (14 on the 10 runs,
  11 target) are now pieces judged across their gap (depth strips reach across; before: no border -> step 0).
Full run 033d (temporal off, for calibration): pulsing 2 (f109, f144), walker 0, wood_fast 0, carpet 0,
pulsing_circle 0; stopped there (user).
Remaining: f144, 5 px of SAM 2's own mask (the box behind). Judging SAM 2's outline pieces with the OUTSIDE pieces'
prior removes true faces (f45-48). Measuring their own prior (sam_prior.py, unbiased: each judged against the rest
of SAM 2's mask) now.

### 033e (2026-11-05): all frames of all 10 runs pass

- SAM 2's own outline pieces judged (shrink, now default) with their OWN measured prior (sam_prior.py: 11 608
  pieces; slivers ~50 % object, pieces >= 3 % of the mask 96-99 %) and their own temporal rates
  (temporal_rates.py --sam: SAM 2 repeats its own mistakes, so 'in our previous result' is weak there: 0.3-0.7 nats).
  Fixes pulsing f144 (5 px of the box behind, inside SAM 2's mask) without breaking f45-48.
- Every wrong frame is now drawn automatically (render_problems.render_frame) into samples/design_033/problem_frames.
- Full run 033e (full_v3e.txt): eye-level wrong 0 in every run (1 748 frames), strict metric 0.
User's ideas for next cues (not yet used): edge evidence accumulated along the outline (why the eye sees a weak
colour border: a long straight edge, brightness too, shape); background appearance constancy (the occluded floor /
background does not suddenly change colour; shadow = same chroma, darker; new chroma = something covering it).
Next: independent review, then validation on other seeds of the same worlds, then zoomed comparison video.

### 033f (2026-11-05): second independent review, validation started

Validation tree ~/MicroduckLab/vision-sim-val (code copy, seed 302 for all 10 worlds, own data and caches, nothing
tuned there), pipeline run_validation.sh: record -> camera -> RAFT -> depth -> SAM 2 -> complete_v3, one at a time;
the CURRENT version (033e) is validated untouched (honest out-of-sample result).
Second review (agent) - main points, to fix AFTER the validation result:
- scorer skipped frames with SAM 2 mask < 30 px: checked, none on seed 300 visible-but-skipped; fixed anyway in both
  trees (scoring only: a lost visible target counts wrong and is drawn);
- SAM 2's first prompt is the true box (upper bound, known; the real system needs an automatic first prompt);
- temporal cue double-counts: T comes from the previous decision made by the same cues; rates measured with the
  cue off, applied with it on; piece-frames are not independent samples (+3.8 / -6.2 nats). Risk: a newly visible
  thick face vetoed, an accepted leak locked in;
- SAM pieces: parts colour still self-matches (rest of the same colour region); SAM 2 counted three times (prior,
  temporal, parts); thin evidence above 3 % of the mask (96/92/14 pieces);
- B's local ring can include target faces not yet joined;
- detached SAM bits judged twice (SAM prior, then outside prior); motion_dev outlier model (uniform over max dev)
  differs from run time (uniform over R_f);
- refine_holes = colour-only decision overriding rejected pieces; unexplained constants list still long;
- all tables fitted on the same 10 runs: 0 wrong is in-sample.

## 033g / 034 — causal tree, step 1: history prior + appearance change (2026-11-05)

Trigger: validation seed 302, wood_fast f68 (first validation error; drawn in vision-sim-val problem_frames and
copied to samples/design_033/problem_frames_val302/, analysis panel wood_fast_f068_analysis.png). A 74 px strip
(88 % target) along the box's bottom edge, between the box (flow ~1 px) and the white box below (34 px/frame).
RAFT mixed the two motions on the 1-2 px strip (own flow 0.6..32 px), so the temporal cue (each pixel followed
back by its own flow) found 28/74 in the previous result (by the box's motion: 72/74) and gave -1.8; with the
size prior (-2.8) it lost against cues for object (depth +1.5, colour +1.1). Earlier explanation ("previous frame
missed it", "removed SAM piece") was wrong and corrected to the user.

User: the size prior should be about the whole object, not the piece (a piece's size is a property of the cutting).
Change (complete_v3.py, backup complete_v3_033e.py; --prior=hist):
- history prior P(object | sam, thickness bin, hA > 1/2, hB > 1/2): hA = previous probability of object where the
  OBJECT's motion puts the piece, hB = where its own flow does. Replaces size prior, SAM size prior and temporal cue.
- per-pixel probability map passed between frames (pmap), not 0/1.
- appearance change (user's cue, --appear): share of pixels (not object one frame ago, camera motion removed) whose
  chromaticity changed beyond the 1 % level of the far background's noise; table by object/not x sam x history cell.
- Recording run calib_hist1.txt (old decisions): still 0 wrong on all 10. hist_prior1.txt: thick pieces with both
  low are almost never object (0.5 %, 0.003 %), but 16 newly visible faces of 100-289 px (pulsing f46/47, wood_fast
  f38/39/75/111) sit there with margins of only 0.4-3 nats -> appearance node brought forward (user agreed order).
- Open: cell rates still depend on how many background pieces are cut (same kind as the size prior, smaller).
- 034 result: faces + 3-level history + SAM cue, first calibration pass on seed 300 (tables from the old system):
  pulsing_light_wood 16 wrong of 165 (f45-46, f53, f88-93, f107, f174-179: the whole dark bottom face of the box,
  6-8 px, missed for runs of frames). Cause: the prior from OUR previous result reinforces its own misses; also the
  dark face and its own shadow fall in one colour x depth region. These frames are easy for the eye; the old
  system had them right. Pass stopped.
- User: hand-tuned cue integration can't get there; a network is probably needed, but the new direction is not
  thought out yet (do not build). Labels for learning: only sparse depth points, never object masks.
- Decision: baseline = old system + --temporal-obj (temporal cue followed back by the object's motion, rates
  temporal_obj_rates.txt, measured on calib_hist1b.txt). Check on seed 300, then validation seed 302
  (vision-sim-val/run_validation2.sh, stops at first wrong frame).
- --temporal-obj on seed 300: stopped at pulsing f109 (105 px face, 98 % target: hA 0.5 at the cut, own flow 0.9;
  the object's motion misses a turning face). 2x2 cells (hA, hB; temporal_ab_rates.txt) fix f68 (+2.8) but not f109
  (hA exactly at 1/2). Patches trade one error for another -> baseline = the OLD system unchanged. Validation of the
  baseline on the remaining 7 seed-302 runs, run to the end (vision-sim-val/run_validation3.sh, validation3_log.txt).

## 034 / 035 — offline two-sided smoother, prediction test (2026-11-05)
- SAM 2 alone on seed 300 (true first box): 229 / 1748 frames wrong (wood_fast 160, walker 60); with our cues 0.
- 034 smoother (debug/design_034/smooth.py): frame-only evidence per pixel (complete_v3.py --no-temporal
  --save-lc), messages of EVIDENCE through RAFT links, label transitions per forward-backward inconsistency bin
  measured from truth; S = prior + E + F + B. Offline labelling (teacher), future frames allowed. Queued after the
  baseline validation (run_chain.sh).
- User: build around 'predict the next frame' (analysis by synthesis), most effective first.
- 035 photo.py: per piece, likelihood of reproducing its pixels from frame k-1 under O (object motion + small own
  shift), S (static floor texture, local gain, chroma kept; or reflection), B (own translation, uniform disc);
  noise, outlier share and independent area measured per frame on the far background. complete_v3.py --photo
  replaces the flow motion cue. Provisional: s_lg, s_cam = 0.5 (to be measured). Not yet run.

### 034 results (2026-11-05)
- Baseline (old system, unchanged) validated on seed 302: 1/1736 wrong (wood_fast f68, RAFT mixed flow on a thin strip).
  Drawn: vision-sim-val/samples/design_033/problem_frames/wood_fast_f068.png
- Two-sided smoother on seed 300 (tables measured on seed 300 itself): two-sided 0/1748, past only 13, frame only 15
  (per-pixel S>0 without the judge's shrink/grow). Transitions: inconsistency <0.5 px stay 0.997, >4 px stay 0.38.
  SAM never-judged core (cat 1) object share 0.994; never-judged pixels object share ~0.
- Held-out check queued: seed 302, frame-only judge + smoothing with the seed-300 tables (vision-sim-val/debug/design_034/run_val.sh).
- Seed 302 (seed-300 tables): per-pixel two-sided 1/1736 (pulsing_light_wood f20: one isolated pixel, SAM core +5.2
  carried forward into a rejected piece).
- 034b `--piece` (one label per unit, messages averaged): seed 300 0, seed 302 1 (wood_fast f68: a mixed 77-px strip,
  79% object; per-pixel messages bimodal -2.7 / +4.3 cancel). Rejected.
- 034c `--spatial` (4-neighbour coupling, fitted by pseudo-likelihood on seed-300 truth: a 0.127, c +0.768, Js 3.45,
  Jd 4.07; mean-field in the band): seed 302 wood_fast f5 1447 floor px wrong: init a S + c is not a posterior (c offsets
  the neighbour sums), floor S=-5 started at object and locked.
- 034d: mean-field starts from sigmoid(S): seed 300 0/1748, seed 302 0/1736 (frame only 15, past only 11 / 13).
  Caveat: three fixes were driven by seed-302 errors; a fresh seed is needed for a held-out claim.

### 034e generality check: 6 NEW worlds, seed 303 (2026-11-06; vision-sim-val, run_newscenes.sh, newscenes_log.txt)
New worlds (heldout.py): walker_on_tile, stop_and_go_wood (defined, never run), rival_on_wood (second moving sphere,
5x slower than the target: RIVAL_RATE 2.168 in val track_sim.py), camo_wood (brown box on wood), capsule_carpet,
cylinder_tile_pulsing.
Online (old system) wrong / frames: walker_on_tile 41/147, stop_and_go_wood 4/179, rival_on_wood 0/155, camo_wood 84/179,
capsule_carpet 0/162, cylinder_tile_pulsing 0/156 -> 129/978.
Smoother (two-sided + spatial, seed-300 tables): 41, 12, 0, 112, 0, 0 -> 165/978 (frame only 172, past only 194).
Failure kinds:
1. walker_on_tile f75-f115: target left the view (f60-74) and came back; SAM 2 never re-found it (mask 0 px). No
   re-acquisition anywhere in the pipeline.
2. camo_wood: the box's shaded face (dark brown, near the floor's colours) missed, e.g. f90 miss 372 px.
3. Smoother stop_and_go_wood f20-31: pieces of the beige box behind the stopped target added (f25 1473 px): frame
   evidence weakly positive (lr +0.4) every frame; backward messages sum it over frames as if independent, while the
   prior counts once. Static scene = repeated, correlated evidence; the smoother over-counts it.

### 036 normal test (no truth prompt) - started 2026-11-06
- sam2_causal.py (val tree): SAM 2 prompted with the box of the robot tracker's mask (first mask; re-prompt when SAM 2
  outputs nothing and the tracker has a mask). complete_v3 now skips frames before the first prompt (FIRST).
- Stopped after walker_on_tile: first prompt on the target's REFLECTION on the tile -> SAM 2 followed the reflection,
  then re-prompts nearly every frame (prompts f81..f179), cover 0%.
- Tracker mask is aligned with its frame (share on target lag 0: .88-.99), but its FIRST masks are wrong in 3/16 worlds:
  walker_on_tile (floor reflection), rival_on_wood (the slow green rival, near the centre), capsule_carpet (top of a
  static box - parallax). Drawn: vision-sim-val/samples/design_036/discovery/.
