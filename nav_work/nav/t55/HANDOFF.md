# t55: T55 flow error model whose |flow| term ignores the rotation part (design 055 §101). HANDOFF 2026-12-23 -- FINISHED: PHASE 1 GATE FAILED, phase 2 NOT run
Rules: offline only, CPU, no NN / GPU / robot; <= 2 heavy workers; t53c/t53d/t53p/t54 untouched (t53c code imported read-only).
Files: core55.py (flag MODE None|'img'|'fit2'; None = nothing patched = T53n; apply(mode) patches core51.frame_rel + con53.maps),
probe55.py NAME TAG A B (phase-1 per-frame probe; asserts frame_rel55 == core51.frame_rel on D/FM/V/S/om), summ55.py -> res/phase1.md +
res/phase1_gate.json, q1.sh (queue), dev/dec55.py TAG F (per-lag decomposition of the prewarped flow: om field vs 2D rotation fit).
out/probe_*.jsonl = per-frame records (kept, 0.75 MB). logs/probe_*.log, logs/q1.log.
Queue: 14:38 -> 14:43 (5 min; expected <= 20 min). No phase-2 eval, no drawings, no videos (gate failed).
Result: res/phase1.md. Gate (mover inf|con rises clearly at s217 3944-3955 AND s233 2357-2368, ring con ~same): FAIL for img and fit2
(s217 19.2 -> 23.1 / 22.9 %, s233 13.4 -> 13.9 / 13.8 %). Why: |fl| is already after the sensor-rotation prewarp; what is left is mostly
non-rotational (|fl| 15.6 -> |fl - R2| 12.9 at s217); s233 2357-2368 tolerance is already 2.5 px (not a tolerance problem). See design §101.
Deleted: dev/prb_* raw-flow caches (removed by probe55 itself). No jobs or waiters running.
