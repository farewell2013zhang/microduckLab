# T33 HANDOFF (design 055): reduce persistent false blobs of Be7f (offline only)

Task (from main thread, 2026-12-15): item 1 of the detection-net direction = persistent false blobs on still objects. Offline only:
no GPU rental, no robot, no online twin runs, no sub-agents. Fine-tune from Be7f on Mac CPU/MPS (one training <= ~4 h, at most 2).
Calibrate bias only on sim val 1140-1149 (t7t/calib7t.py). No twin pixels of the 12 tuning recs in training. Disk: `df -h ~`
before each batch, stop < 8 GB. At most 2 heavy runs in parallel. ONE nohup queue ending with DONE/FAIL, ONE blocking wait (sleep 590).
Design doc section to write at the end: §69 (Chinese, style of §64-§68), images + decision.

## Files so far (t33/)
- diag33.py  `twin NAME CACHEDIR [ARMROWS=c3c]` | `sim NAME CACHEDIR SETTING` -> res/chains_NAME_twin.json / _sim_SETTING.json + text
  (chain definition = t24/fbchain24.py; adds per-chain median area/uv/epi score/frame q99/q_lo/turn, and attributes c3m3 wrong-lock
  frames (t28/sc frames_TAG_rp_c3c_v19.npz, trk & ~on, lock u,v) to the chain under the lock).
- draw33.py  `NAME CACHEDIR [K]`: original | net mask (magenta, chain blob yellow box) | v19 truth (green), K longest distinct chains.
- q33d.sh = step-1 queue (done). res/diag_Be7f_twin.txt, res/diag_Be7f_sim_E.txt.
- For a new net: twin net cache is built by the cache-miss path of t29/trk_r29.py with env `NET=<name> NETCACHE=<new dir>`
  (t29/rp29.sh passes extra env as arg 2; rp29 E= sets NETCACHE=t19/cache_real FIRST, the later X env overrides it - check!).
  Sim: t31/run31.sh ARM "NET=<name> NETCACHE=$N/t33/cache_sim_<name>" E|S (trk_s31 reads NET env, cache-miss path).
  Net level: t22/net22.py NAME CACHEDIR (writes t22/res/net_NAME_TAG.npz) + t24/netsum24.py Be7f NAME; fbchain: diag33.py twin NAME DIR.
  Tracker: t29/fin29.py c3c ARM (twin; arm rows in t29/sc), t31/fin31.py c3m3 ARM E --twin c3c ARM.
  Photo-domain recall: t7t/sim_eval7t.py NAME photo_old photo_gen (as §37/§38) and t31/net31.py-style per-domain recall.
- Training code to copy: t7f/train_e7f.py (Be7f recipe; INIT=Be7f, EXTRA_DIRS, MAX_LR), t7t/calib7t.py (bias), data via
  vision-sim/datagen.py OUT SEEDS (two streams in t7f/gen.sh), labels: cls 0 none, 1 moving, 2 floor, 3 still thing, 4 robot, 7 ignore.

## Step 1 diagnosis (Be7f, done 2026-12-15)
Twin 12 tuning recs (t19/cache_real = the Be7f cache c3m3 rows use; v19 truth): 61728 net frames, false blobs 1.266/frame,
blob-frames inside chains >= 23 net frames 0.269/frame (running >= 23: 0.198, = §57.6), **147 chains >= 23**, 11374 blob-frames.
Weighted by length: **91.5 % of long-chain blob-frames have camera turn < 0.5 deg/frame (robot standing, head still), only 3.8 % > 3
deg/frame; 93.8 % have median epi score < 0.1 (epi says "still"; blob epi above the frame's q99 only 15 %); raw softmax q ~0.98.**
=> The persistent false blobs are NOT the epi channel and NOT fast turns: the net itself fires on still, saturated, compact objects
from appearance alone when there is no motion evidence (camera still, object still). Objects (draw/): static blue ball (877, 760,
327, 292 chains; t9f2/t9f12/t9f1 s42/s37), yellow cube (512, t9b s42), base/shadow of a magenta ellipsoid (282, t9b s39), orange/red
cabinet & green box edges; median area 941 px. Chains during the start spin (turn ~118 deg/frame, f2-136) are a separate small case.
c3m3 wrong-lock frames 9241: lock on any false blob 3696 (40.0 %), on a >= 23-chain blob 1124 (12.2 %); AW segments whose lock sat
on a >= 23-chain blob in the first 8 frames: 1204 (13.0 %) (per rec in res/diag_Be7f_twin.txt json per_rec; 0 in t9f2_s37).
Sim held-out (t31/cache, E): long chains rare: 0.0081 blob-frames/frame in chains >= 23, 5 chains (simrec 3: wood_circle_s300,
camo_wood_s303/304; photo s9002; t13c s6006), same signature (epi ~0, q .98).
Epi confidence channel is not stored in the caches (only score scs) - not reported.
Images: t33/draw/chain_Be7f_t9f2_l_s42_f6650_n877.jpg, _t9f12_l_s42_f9394_n760, _t9b_l_s42_f2998_n512, _t9f1_l_s37_f1862_n327,
_t9b_l_s39_f2480_n282, _t9b_l_s37_f7414_n265, _t9f12_l_s39_f696_n246, _t9b_l_s37_f9586_n204, _t9f1_l_s37_f5664_n199, _t9f12_l_s42_f8876_n193.

Key implication (write into §69): from one frame + 0.4 s of history the net cannot tell "never-moved look-alike" from "target that
stopped 2 s ago" - both are a still saturated object with no motion evidence. Be7f's old data labels a paused mover (stopgo pauses
0.5-2 s) as moving, and its long still stretches are rare (trunk_plan stand 1-4 s, head follows the mover), so it learned "mover-like
look = moving". Any net change that removes the 877-frame ball chain will also lower stopped-target detection (Be7f 38 % stopped
det, §56). The fix can only re-balance that probability honestly from data; the tracker's still-hold/SHOLD has to keep stopped targets.

## Step 2 plan + rule (fixed BEFORE any training result)
Fix = targeted training data + targeted loss, general (no twin pixels, no twin objects):
1. New datagen scenes (seeds 7000-7059, data/datagen_t33, wrapper datagen_t33.py, datagen.py unchanged): long STILL-CAMERA stretches -
   trunk "stand" segments 4-12 s with the head still or slow pan (< 0.3 deg/frame) + 50 % with a small standing sway; 4-8 still
   look-alike objects in mover shapes / plain saturated mover colours (balls, boxes, ellipsoids; the T7f look-alike generator), labelled 3
   (never move); the mover keeps the old convention (paused mover = 1, pauses 0.5-2 s) so stopped-target labels are not changed.
2. Loss (train_t33.py = train_e7f.py +): KD to frozen Be7f (soft 5-class, weight 1) on every pixel EXCEPT hard negatives; hard
   negatives = class 2/3 pixels where Be7f calibrated argmax = moving, CE weight x3 there. Data per epoch: the 60 new scenes + the
   Be7f mix (EXTRA_DIRS=datagen_t7f, OLD 45, GEN 45). INIT=Be7f, MAX_LR 2e-4, 4 epochs, MPS if it works else CPU (<= 4 h).
3. Bias: calib7t.py Be7f <raw> <name> (moving bias matched to Be7f's bg FP on sim val 1140-1149). Name: Bf33 (raw Bf33raw).
4. Second training only if the first is "clearly promising" (net level: twin long-chain blob-frames -30 % or better with mover recall
   within -2): e.g. a stronger hard-negative weight; otherwise stop.
Evaluation: net level (false blobs/frame, blob-frames in chains >= 23 per frame, longest chain, mover recall, stopped det <3 s / >= 3 s,
close-big recall dist 0-1 m) on twin 12 + sim held-out 5 domains + photo; tracker: rp29 with NET=Bf33 (12 recs) + run31 E and S.
**Adopt-candidate rule (fixed by main thread):** twin kept3 diff CI lower > -0.5 AND twin AW/trk diff CI upper < 0, AND every sim domain
kept3 CI lower > -2 and AW CI upper < +2 (E and S), AND photo-domain recall not lower by > 2 points. Report behaviour proxies
(tracking %, first lock, relock) and MACs (unchanged: same architecture).

## Status / next (superseded 2026-12-15 21:10: step 2 DONE, see bottom)
- Step 1 done (this file). Context reached the hand-off point before step 2 code was written: NOTHING is running, nothing trained,
  no data generated. Next agent: write datagen_t33.py + train_t33.py (smoke-test 1 scene / SMOKE=1), then one queue q33.sh:
  gen (2 streams) -> train -> calib -> twin rp29 + net22/netsum24/diag33 -> run31 E/S -> fin29/fin31 -> draw -> Q33 DONE.

## Step 2 DONE (2026-12-15 21:10) - design doc §69 written
q33.sh: gen 60 scenes (35 min) -> train Bf33raw on MPS (4 ep, 35 min) -> calib7t shift +0.668 -> Bf33 -> twin rp29 (gate: new NETCACHE
0-diff vs c3c, res/gate33.txt) -> net/diag/sum33 -> run31 E/S -> fin29/fin31 -> rule33. RESULT: adopt rule FAIL (twin AW/trk +6.62
[+1.63,+12.24]; sim AW upper >= +2 in 9/10 domain x setting). Net: long-chain blob-frames 0.269 -> 0.585 (+117 %), recall +5.2, stopped
det +10. 2nd-training condition NOT met -> not run. Diagnostic q33r.sh Bf33raw (uncalibrated): long chains -50 %, recall -12.8, kept3
-11.5 -> same trade-off line; 877-frame ball chain survives in all nets. Caches and generated scenes deleted. Nothing running.
