# t56: T56 flow error vs TRUE static flow (measurement only, design 055 §102). HANDOFF 2026-12-23 -- FINISHED
Rules kept: offline, CPU, no NN/GPU/robot, <= 2 heavy workers, earlier rounds untouched (t53/t54 code imported read-only; caches not written:
C.SCACHE None, raw store off). No commits, no videos.
Files: r56.py (twin python: true depth + visibility per signed lag, true pose), m56.py (T53n flow, CHAIN=3, vs true flow; 800 static px/frame +
depth-edge pairs), a56.py (tables -> res/t56.md, res/t56.json), x56.py (core error models + multi-lag edge aggregation -> res/t56_extra.md),
d56.py (drawings -> draw/), q1.sh (queue), samp/TAG.txt (frames: every 30th + windows).
Expected stage durations (written before start): stage 1+2 per worker ~55-65 min; stage 3 ~5 min; total ~60-75 min.
Actual: queue 14:54 -> 15:41 (47 min; m56 0.9-2.9 s/frame, r56 ~0.75 s/frame), x56 ~6 min afterwards. logs/q1.log, logs/*.log, logs/x56.out.
Result: res/t56.md (Summary at top), res/t56_extra.md, design §102 (backup track_nav_design.md.bak_t56_20261223).
Drawings: draw/{s217_3944,s217_3950,s233_2360,s270_5750}_{lag+-4,(+-11),summary}.jpg = original | |en| | 3 tau53 | verdict (red en > 3 tau53,
yellow only r1 > 3 tau53, grey mover); summary = #lags en > 3 tau53 | #lags r1 > 3 tau53 | T53n static flags.
Verdict: REL 0.25 too loose for the core (sigma 0.15-0.5 tau53) and too tight for tails (gross mismatches, 1.9-12.6 % beyond 3 tau53); error
follows rotation over the lag; pose45 rotation error 0.4 deg median dominates the static residual; the per-lag rotation fit hurts moving scenes;
occlusion order only as an aggregated edge-segment cue.
Deleted 2026-12-23: scr/ (truth npz + measurement pickles, 1.1 GB; rebuild with q1.sh ~47 min), dev/ test links, pilot files.
No jobs or waiters running.
