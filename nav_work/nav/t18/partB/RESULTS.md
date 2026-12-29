# T18 Part B: why does epi fire on static objects? (offline, tuning recordings t9b_l_s37/39/42)

## Method
- **Truth depth/segmentation**: `render.py` (microduck_rl venv, MuJoCo 3.10). It loads `scene_apartment.xml` with the twin's camera fix (180 deg about the camera x axis, as in `sim/camera.py`) and poses the robot by cubic-spline FK of the truth reads at render sim time (same as `t15 fkr_c0` / `rs_TAG.npz Rt_cv`). Movable objects are placed from `TAG.mov.jsonl`. It renders z-depth and geom ids at 160x90 and rotates them to portrait 90x160. Check: render vs recorded frame mean abs diff 6-9 grey levels, and the f3994 box/shelf match. The mover is not rendered; its mask comes from the T7v truth (`truth_v`). Every 10th cached net frame was rendered, 1537 frames in total. The dumps were deleted afterwards (re-rendering takes about 1 min per recording).
- **`ana.py`** (vision-sim venv) recomputes `vpy.epi_score` with exactly the trk_r17 / t13a cache call. It matches the cache: max |d| 0.1, p99 0.06 (float16). It runs these step variants:
  - `rec`: logged step, the same as the cache and T17.
  - `tru`: truth FK step and truth floor.
  - `trR`: truth rotation with the logged translation.
  - `trT`: logged rotation with the truth translation.
  - `sf`: stepfix with SF_MAXDEG=0.6.
  - `real`: the t15 realistic robot-like sensor step.
- **Oracle `O_*`**: the static-scene flow is computed from truth depth (rotation + translation/depth) for the same past frames epi uses (1-frame, long, mid). The script warps those frames into now and scores the residual with epi's own noise unit, tolerances and conf, plus a z-buffer occlusion test. `O_tru` uses truth depth and the truth step. `O_rec`, `O_sf` and `O_real` use truth depth with that variant's step.
- **Labels**:
  - mover = T7v truth mask; the band within 5 px of it is excluded.
  - Label fix: the T7v truth misses the mover at close range and in shade. Example: f7702 in s42, where the dark-brown mover is 0.32 m away with `inview=0`; see `draw/t9b_l_s42_f7702.jpg`. So pixels and blobs inside the projected box +8 px, and frames where the mover is < 1.2 m without a projection, are set to unknown. This covered 426k px and 243 frames. **Some T17 "static strong" cases are probably the mover itself.**
- **Blobs**: net mask from the cache (before the F1 gate), connected components of >= 4 px at net res. Each blob gets the mean score of each variant; "strong" means mean >= TE = 4.
- Outputs: `summary.md` (all tables), `summary.json`, `ana_TAG.npz` (pixel sample at stride 3, blob table, frame table; 22 MB in total).

## 1. The hypothesis (ground-plane parallax of objects above the floor) is wrong for this epi
- epi is **not** a floor homography. It removes the rotation, then fits any inverse depth along the epipolar line between 0.7x the floor's value and 1/0.1 m. Every static point above the floor is nearer than the floor on its ray, so it is in the allowed range.
- The data agree (static pixels, % with score >= 4, logged step / truth step):

| height above floor | floor | 0.02-0.1 m | 0.1-0.3 | 0.3-0.6 | 0.6-1.2 | >1.2 m |
|---|---|---|---|---|---|---|
| rec | 2.3 | 4.4 | 3.6 | 3.4 | 4.0 | 5.2 |
| tru | 1.7 | 3.6 | 2.9 | 2.8 | 3.1 | 5.0 |

  - The rate is flat in height.
  - It is lowest for near points (< 0.5 m: 2.0%) and highest for far ones (2-4 m: 5.9%).
  - It does not grow with translation flow |t|/Z: 0.2-0.5 px gives 4.7%, > 4 px gives 3.0%.
  - Parallax ~ t·h/Z does not explain it.

## 2. What does explain it
**(a) Head-turn rate and camera-step rotation error (the main cause).**

Static pixels, % >= TE by rotation per net-frame pair:

| rotation per frame | < 0.5 deg | 0.5-2 | 2-5 | 5-10 | > 10 |
|---|---|---|---|---|---|
| rec | 0.06 | 1.9 | 3.8 | 5.1 | 7.7 |

Blob rate by logged rotation error:

| rotation error | < 0.2 deg | 0.2-0.5 | 0.5-1 | > 1 deg |
|---|---|---|---|---|
| static blobs strong | 6% | 8% | 26% | 41% |

The logged step rotation error (vs truth) is p50 0.08 deg, p90 1.75 deg (the T15 twin sampling artifact).

**Blob level (199 mover, 1578 static blobs):**

| step used by epi | AUC mover vs static | mover recall @TE | static strong @TE | static strong at equal mover recall (51.8%) |
|---|---|---|---|---|
| rec (logged = T17) | 0.738 | 51.8% | **22.4%** | 22.1% |
| tru (truth FK) | 0.749 | 44.7% | **9.8%** | 16.8% |
| trR (truth rot only) | 0.764 | 46.2% | 11.3% | 16.5% |
| trT (truth transl only) | 0.748 | 50.3% | 18.3% | 19.0% |
| sf (stepfix 0.6 deg) | 0.736 | 52.8% | 21.8% | 20.4% |
| real (robot-like sensors) | 0.745 | 42.2% | **9.7%** | 17.0% |

- Of the 354 static blobs strong under `rec`, 65% are no longer strong with the truth step (68% with the realistic step). Most of that comes from fixing the rotation (59%); fixing the translation removes 21%.
- Stepfix at 0.6 deg removes 4%, because the cap is below the error tail.
- The logged-step error also inflates mover scores (recall 51.8 -> 44.7%). At equal recall the gain is 22.1 -> ~16.8%.

**(b) Reflective floor (MuJoCo floor reflectance; mirror images lie "below" the floor, i.e. outside epi's allowed range).**

Floor pixels during turns >= 2 deg/frame, % >= TE:

| floor reflectance | < 0.015 | 0.015-0.045 | >= 0.045 (bath 0.10) |
|---|---|---|---|
| rec | 1.4 | 2.7 | 7.1 |
| tru | 1.2 | 2.2 | 5.3 |

**(c) Depth (occlusion) edges.** Pixels within 2 px of a depth jump fire 6.1% vs 2.7% (`tru` 4.9 vs 2.2).

**(d) Near large objects under fast turns: epi's linearised depth fit breaks.** The parallax shift exceeds the linear range, rho_hat is underestimated, and the score fires in wide bands. With the truth step and truth depth the oracle does not fire; see `draw/t9b_l_s39_f3182.jpg`.

**(e) Remaining pose/timing error.** Even on exact truth pairs the truth step fires 2-3% at > 2 deg/frame. Between body reads the cubic truth itself has about 1 px error.

## 3. Oracle depth-consistent test: no useful gain
| | AUC | static strong at equal recall |
|---|---|---|
| epi, truth step | 0.749 | 16.8% |
| oracle truth depth + truth step | 0.777 | 15.1% |
| epi, realistic step | 0.745 | 17.0% |
| oracle truth depth + realistic step | 0.764 | 15.7% |
| epi, logged step | 0.738 | 22.1% |
| oracle truth depth + logged step | **0.729** | **22.9%** (worse) |

- Pixel level, the oracle fires *more* on static pixels (4.0% vs 2.4% with the truth step). Fixing the depth removes epi's freedom along the epipolar line, so pose error, rendering error and floor reflections all turn into residual.
- **Conclusion:** with perfect depth the gain is at most ~1.5-2 points of static-strong blobs at equal recall. With a real depth source it would be smaller or negative.
- I did not build a non-oracle version (ToF / plane+parallax) for that reason. Depth sources and costs on the robot:
  - **ToF** is 8x8 zones at 15 Hz (one zone ≈ 11x11 net px). It has no depth at exactly the edges where epi fires.
  - **Motion stereo / plane+parallax** is what epi already does implicitly.
  - **Cost:** a depth-warp test of 3 pairs at 90x160 costs about the same as one epi call, roughly 8-12 ms on the RK3566 E-core in Rust. That is not worth it for <= 2 points.

## Proposal (instead of a depth test)
1. **Fix the step error first.** It is the largest lever: static-strong blobs drop 22% -> 10% at TE.
   - On the real robot, 50 Hz encoders give the "real" variant, so much of the T17 static firing is a twin artifact.
   - For offline evaluation, use REALSTEP=real or the T15 twin logging fix (truth pose logged in the render callback). Otherwise TE/trust tuning is fitted to a twin-only error.
   - Note that TE must then be re-set: mover scores fall too (recall 51.8 -> 42-45% at TE=4).
2. **Floor reflections.** Below the horizon, allow rho down to the mirror depth (lower bound ~0) on floor-coloured or floor-plane pixels, or require that the evidence is not only on the floor. This is cheap (one constant or mask in epi.rs). Test on the tuning recordings next.
3. **Near-object linearisation breakdown and occlusion edges.** Down-weight blobs whose epi evidence is concentrated on their edges, i.e. use the region share (already in the LW idea) and not the blob mean.
4. Fix the T7v truth at close range (projection behind the camera, dark shading) before using "static strong" counts as a metric.

## Drawings (net res, panels: original with truth mover green and net blobs blue | epi logged step | epi truth step | oracle residual truth depth+step | truth depth)
- `draw/t9b_l_s42_f3994.jpg`: static dark box on a shelf (the T17 case). epi fires weakly (blob mean 1.4 logged, 2.4 truth step) on the box edges and floor tile edges during a 3.8 deg/frame turn. The oracle fires on box and wall edges: depth/render edge misalignment.
- `draw/t9b_l_s42_f7702.jpg`: big "static" strong blob that is really the mover at 0.32 m, missed by the truth (label error).
- `draw/t9b_l_s39_f3182.jpg`: near bed and headboard during an 8.3 deg/frame turn. epi fires in wide bands even with the truth step; the truth-depth oracle does not (linearisation breakdown).
- `draw/t9b_l_s37_f7682.jpg`: floor blob at a slow turn (0.2 deg/frame) with epi 90 and oracle 86. Something really changed in the image: likely the mover's shadow/reflection or a missed mover. Not inspected.

Scripts: `render.py` (rl venv), `ana.py`, `summ.py`, `exact.py`, `refl.py`, `draw.py` (vision-sim venv). To reproduce, first re-run `render.py TAG 10` (depth dumps were deleted).
