# t54: T54 static scene depth memory (design 055 §100). HANDOFF 2026-12-23 -- PHASE 1 FINISHED, GATE FAILED, phase 2 NOT run
Rules: offline only, CPU, no NN / mono depth / GPU / robot; <= 2 heavy workers. Earlier dirs (t53*, t54rec, ...) untouched.
Files: mem54.py (memory, observation, free space), build54.py (build over a range, stride 3, samples: prior + tolerance T53n vs memory),
rend54.py (TRUE depth, twin python MuJoCo 3.10, znear 1 cm), met54.py -> res/phase1.md, res/phase1_gate.json, viz54.py -> draw/depth_*,
q1.sh (queue: truth -> build 2 workers -> metrics/viz/video check). samp/TAG.txt sample frames (every 30th + failure windows).
Run 1 (10:54-12:06) invalid: observations on the rotation-residual-corrected flow (that fit absorbs parallax), res/phase1_run1_rotfit_bug.md, logs/run1/.
Run 2 (12:14-13:25, 71 min, expected ~80): res/phase1.md. Build 539-675 ms/frame (M1, 1 thread).
Gate FAILED: memory known on 0-1 % of box px and 0-5 % of ring px at s217 3944-3955, s233 2357-2368, s270 5746-5756; where known the
memory tolerance is larger than T53n's (sensor rotation error in tau, no image rotation fit possible). Details and options: design §100.
Visualisations (original | stored inv depth | true inv depth | tol memory | tol T53n): draw/depth_{s217_3944,s233_2357,s270_5746}/f*.jpg,
videos draw/depth_*.mp4 (h264/avc1, full decode 0 errors: logs/video_check1.txt).
Deleted 2026-12-23: depth/ (truth renders), out/*.samp.npz, dev/ (re-create with q1.sh, ~75 min). Kept: code, logs, res, draw, out/*.stats.jsonl.
No jobs or waiters running.
