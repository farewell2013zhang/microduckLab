# t60: T60 outdoor BACKYARD test data + real-video check for the offline reference mover detector (design 055 §106). HANDOFF 2026-12-25 -- FINISHED (both detectors: 0 false, 0/77 animal segments found)
Compare T47 (t53/e47 frozen) vs NEW = V1w+W1+W2b (t58 code), no tuning. Rules: offline CPU (+ Blender EEVEE on the M1 GPU), <= 2 heavy processes
machine-wide, wait for T59 (t59/logs/Q59.DONE|FAIL) before any batch, no GPU-paid jobs / robot / commits. Python ~/MicroduckLab/.venvs/vision-sim/bin/python,
Blender ~/MicroduckLab/.venvs/blender/bin/python (bpy 5.0.1).

## User target rules (2026-12-25)
Animals (birds, squirrels) must be found; plants / trees / grass swaying, falling leaves = neutral (detected or not both fine; detected area reported
for info). Else false (detection on static background) > spill > miss.

## Backyard generator
- plan60.py TAG [DUR]: camera = twin head-camera trajectory cut from twin recordings (STILL t54d s275, PEER t54e s276, WALK t54a s270 434 s /
  t54b s271 590 s): TRUE pose rendered after one rigid move into the yard, twin SENSOR-MODEL pose (Re/Ce) given to the detector, twin frame times
  (16.67 fps). Fenced yard 16 x 12 m, patio (standing robot) or gravel path (walk), mulch beds, 1-3 trees (leaf-card crowns), 5-8 shrubs, 6-12 ornamental
  grass tufts, pots, stones, bench, ball, lawn blades (geometry) near the camera, Poly Haven CC0 textures + HDRI sky (t60/tex, SOURCE.txt), sun with shadows.
  Wind: gust profile per frame (mild ~0.7, gusty 1-4 with gust events), travelling wave over the lawn, per-plant bend + leaf flutter (vertex displacement).
  Animals (own low-poly meshes): bird 0.15-0.25 m (fly-in + land, hop bouts with pauses / pecks / turns, take-off; flies off if the robot is within 0.9 m),
  squirrel 0.25-0.4 m incl. tail (enter running, dash-stop-dash with bounding gait 1.5-3 m/s, tail flicks, sit-ups, exit); landing spots / waypoints chosen to
  stay in view and not hidden behind objects. Falling leaves 4-7 cm cards (flutter, tumble, wind drift, then lie on the ground).
- bk60.py TAG A B OUT: Blender build + render rgb (AgX) / cls (emission truth, no AA) / sha+shb (plant shadow test) per frame.
- conv60.py TAG RENDERDIR: -> t60/root (detector input layout as t59/vsim59: frames + noise sd 3 + JPEG Q92, pose45, seg44 animal truth, cases45
  windows every 1 s, empty depth, mover.txt) + truth/TAG/NNNNNN.png class map (0 static, 1 plant, 2 leaf, 3 plant shadow, 10+k animal k).
- Render speed (M1 8 GB, 360x640, 12 TAA samples, 4 passes): ~0.6 s / frame steady (rgb ~0.25 s), 1.5 GB RAM per Blender process.
- Smoke test (12 s y60b, scratch): truth aligned with the picture (drawn), scorer + video tested on fake detections; all deleted at the end.

| tag | behaviour | wind | animals | leaves | camera source |
|---|---|---|---|---|---|
| y60a_l_s601 | STILL | mild | 3 birds | - | t54d 40 s |
| y60b_l_s602 | STILL | gusty | 2 squirrels | yes | t54d 200 s |
| y60c_l_s603 | PEER | mild | bird, squirrel, bird | - | t54e 60 s |
| y60d_l_s604 | PEER | gusty | NONE | yes | t54e 250 s |
| y60e_l_s605 | WALK | mild | 3 birds | - | t54a 434 s |
| y60f_l_s606 | WALK | gusty | 3 squirrels | - | t54b 590 s |
| y60g_l_s607 | STILL | gusty | NONE | - | t54d 400 s |
| y60h_l_s608 | PEER | mild | 2 birds | yes | t54e 420 s |
90 s each (1500 frames), seeds 601-608 (new).

## Scoring (score60.py, fixed before results)
Neutral (plant/leaf/shadow) dilated 7x7 removed from each region first; false = rest >= 30 px with < 10 % near the truth (17x17); hit = post53 rule;
spill = blobs >= 30 px outside truth 7x7 of non-false regions, major/minor = minor58; animal segments (visible >= 40 px + moving > 0.1 m/s, gaps <= 8
frames merged, >= 3 frames), visits; IoU; neutral detected area (info). Drawings draw/SET_DET/{wrong,missed}; videos draw/yard_NEW/video_TAG.mp4.

## CDnet 2014 dynamicBackground
changedetection.net timed out (HTTP and HTTPS, 25-60 s, also via WebFetch) at 09:00-09:20 on 2026-12-25; jacarini.dinf.usherbrooke.ca (old
download host) NXDOMAIN. Download not possible -> Part B skipped unless the site comes back (one more try before the final report).

## Timeline (expected, written before q60.sh)
q60.sh started ~09:40, waits for T59 (expected done ~17:30). Then: render + convert 8 x 1500 frames, 2 Blender slots: ~1.2-1.5 h;
detector runs NEW (~1.0 s/frame) + T47 (~0.6 s/frame) on 12k frames = ~5.3 worker-h, 2 slots -> ~2.7 h; scoring with drawings ~30 min;
8 videos ~20 min. Total after T59 ~5 h -> DONE expected ~22:30-23:00.

## Files
plan60.py, bk60.py, conv60.py, evalrun60.py (copy of t59/evalrun59 with t60 paths), score60.py, draw60.py, video60.py, q60.sh; plan/, tex/, root/, truth/,
out/sets/yard/{T47,NEW}, res/, draw/, logs/.

## Actual timeline
q60.sh 09:15 start, waited for T59 (Q59.FAIL at first scoring 17:53 -> started 17:56; the T59 agent then resumed its light scoring 18:00-18:08,
overlapping with the 2 Blender renders = brief 3rd process). Render + convert 17:56 -> 19:08 (1.2 h, expected 1.2-1.5 h); eval NEW 19:08 -> 20:43,
T47 -> 21:50 (2.7 h, expected 2.7 h; ~0.9-1.0 s/frame NEW, 0.65 s/frame T47); scoring + drawings 1 min (no regions), videos 5 min. DONE 21:56.
CDnet retried 22:05: still unreachable -> Part B NOT done.
## Results
res/t60.md (tables, diagnosis), res/sets/score60_yard_{NEW,T47}.json, missed_*.txt (77 segments), false_/spill_ lists empty. Design §106.
Drawings draw/yard_{NEW,T47}/missed/<tag>_a<k>_<f0>/ (950 frames each), videos draw/yard_NEW/video_<tag>.mp4 (8, decode ok).
## Deleted
render scratch PNGs (by conv60), t60/dev, __pycache__, logs/heartbeat, scratchpad smoke data (12 s y60b render / root / fake detections / test panels).
Kept: code, plan/, tex/, root/ (detector input frames + pose + seg), truth/ (class maps), out/ (detector chunks), res/, draw/, logs/. 1.4 GB total.
