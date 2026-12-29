# t59: T59 confirmation of the offline reference detector on UNSEEN data (design 055 §105). HANDOFF 2026-12-25 -- FINISHED (NEW not confirmed as written; see res/t59.md)
Compare only T47 (old reference, t53/e47 frozen) vs NEW = V1w+W1+W2b (T58, t58 code, flags as t58/evalrun58.py). No parameter tuned.
Rules: offline CPU, <= 2 heavy processes (recording counts), no GPU / robot / commits. Python ~/MicroduckLab/.venvs/vision-sim/bin/python.

## Part A: fresh twin set (seeds 280-283, never used; used were <= 276 and 299 smoke of t54)
| tag | mover | behaviour | light | robot start |
|---|---|---|---|---|
| t59a_l_s280 | CYLINDER r 0.16 h 0.42, wooden-barrel PNG texture (rep 3) | 0.3-0.9 m/s, 50 % legs + 2-6 s stop, yaw 150 | dim cool (0.7, tint .85 .9 1.1) | (-1.42,-1.53) |
| t59b_l_s281 | low box 0.40x0.28x0.20, checkered teddy-fabric PNG texture | 0.5-1.2 m/s, 40 % stops 1-5 s, yaw 200, leash 4 | bright warm, sun dir turned | (2.50,-0.44) |
| t59c_l_s282 | ELLIPSOID 0.45x0.30x0.30 blue-grey (no edges) | 0.3-0.8 m/s, 60 % stops 3-10 s | sun dir turned, head .9 | (-2.98,1.50) NW (new area) |
| t59d_l_s283 SLOW | CYLINDER r 0.12 h 0.30 white | 0.15-0.25 m/s, 50 % stops 2-6 s, yaw 60, leash 4 | default | (2.46,-2.13) |
Twin has ONE apartment scene: layout not varied (different start areas only). Smooth mover (T39 body_server). Same online config as t54rec normal runs.
Code changes (default-off): microduck_rl body_server.py mover key "shape" (absent = box as before; uncommitted, dev/local branch; backup
code_bak/body_server_before.py); truth side t59/r59.py patches render44.build in-process only (seg44/render44.py untouched).
Smoke test (60 s, cylinder): twin + truth seg aligned (drawn and checked), all files deleted.
Truth: 1 cm seg (seg59.py) + T58 gap fill (seg59fix.py = seg58 with t59 paths) -> seg_fix; camera inside the mover solid excluded (inside59.py).

## Part B: vision-sim held-out (vsim59.py; input layer only)
seq039bTF 10, held039bTF 12, spd_realU 18, photo_test s9000-9011 12 (photo_old), s9100-9111 12 (photo_gen) = 64 sequences x 12 s.
Frames / sensor steps / truth from t31/sim31.py (T31a). Sensor pose = the sim's own sensor model (gyro+encoders, odometry 10 % + 1 mm),
chained; truth pose for reference only. Intrinsics per sequence (f 532.6 vs twin 434.6; runner sets ref46.KF/KH). Windows: every 1 s with
>= 2 s context (scored T 2..~10 s), no fixation windows in sim. No depth (near-false count unused). Movers never rotate (yaw 0). Reflections
on the sim floor are not truth (they count as false/spill if detected). Conversion checked: rotation pre-warp from the stored pose cuts
the flow residual 19 -> 5 half px (seq) / 21 -> 10 (photo); truth outlines drawn on frames align.
Id check: evalrun59 reproduces T58 NEW (t54a chunk 5475) and T53d T47 (t54b chunk 2524) bit-exactly (0 differing frames).

## Files
mkmov59.py, r59.py, rec59.sh, seg59.py, seg59fix.py, inside59.py, vsim59.py, linkroot59.py, evalrun59.py, truth59.py, sc59.py, post59.py,
drawset59.py, postset59.py, miss59.py, cmp59.py, q59.sh. Data: runs/ (twin recordings), seg/, seg_fix/, truth/, vsim/ (converted sim),
root/ (symlinks read by the evals), out/sets/{fresh59,sim}/{T47,NEW}, res/, draw/.

## Timeline (expected written before the queue)
q59.sh started 2026-12-25 08:30. Expected: recordings + post 4 x ~13 min = ~1 h (slot 1); sim conversion ~15 min then sim eval jobs
(slot 2): T47 ~0.6 s/frame, NEW ~1.0 s/frame on ~10.7k frames -> ~4.8 worker-h; twin prep ~30 min; twin eval ~8 worker-h (4 recordings,
estimate from clean54); with 2 slots ~7-8 h; scoring + drawings ~1-1.5 h. Total ~9 h -> done ~17:30.
Actual: sim prep 3 min; recordings 08:30-09:23 (4 x ~13 min, 0 hangs); twin prep 2 min; inside-mover frames 0 on all 4.
Twin chunks are larger than estimated: 26.7k chunk frames per detector (38-41 chunks per recording) -> revised: eval jobs done ~17:15,
scoring ~1.5 h -> Q59.DONE ~18:45.
14:50 check: twin NEW both done (13:13 / 13:48), twin T47 running; revised Q59.DONE ~20:00.
17:53 FAIL in scoring (zsh "$SJ[" subscript bug in the sets-list builder, after the fresh59 post); resumed with q59s.sh (scoring only) 18:05, expected ~1 h.
Final: eval jobs 08:32-17:53; first scoring FAIL 17:53 (zsh "$SJ[" subscript in the sets-list builder, after the fresh59 drawn post);
q59s.sh (scoring only) 18:00-18:11 -> logs/Q59.DONE. Total ~9.7 h.
## Verdict
res/t59.md / res/cmp59.md / design §105. Rule (0 false, major spill <= T47 per set) fails on twin (1 false frame), sim seq/held (floor
reflections detected), sim real (spill into static look-alike boxes), photo_gen (1 false); passes photo_old. NEW finds ~2x more segments.
## Keep / deleted
Kept: code, logs, res, draw (572 MB), runs (1.5 GB, recordings), seg/seg_fix/truth, vsim (505 MB converted sim, reusable held-out),
root (symlinks), out (67 MB detector chunks); symlinks of the 4 twin tags in t34/runs, t53/runs, t34/truth, seg44/seg, t53/seg and
diag45/out/t59?_l_s28?.{pose45,cases45,depth45} (new names only). Deleted: smoke recording t59z_l_s283 (all files), dev / id-check outputs,
jobs/, scratch, __pycache__. No jobs or waiters of this agent running.
