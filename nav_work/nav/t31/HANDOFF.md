# T31a handoff (design 055 §66) - vision-sim replay harness for the h2 tracker; m3 (c3 -> c3m3) checked on sim domains
Status: IN PROGRESS (started 2026-12-15). No GPU, robot, training, sub-agents, twin runs. PY=~/MicroduckLab/.venvs/vision-sim/bin/python.
`df -h ~` before each batch (stop < 8 GB); at most 2 replays in parallel; check each queue log within 1 min.

## Facts found (sources)
- Tracker code: t29/trk_r29.py + trust29.py (superset of t27, 0-diff with switches off). h2 env = t29/rp29.sh minus REALSTEP/NETCACHE/MEARN...;
  c3 = TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 + VPY_DIR=t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4
  COAST_VDECAY=0.85 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py FEAT=0 (1 thread). c3m3 = c3 + MEARN=1 MFAIL=1 MUNK=1.
- Net check script: t7t/sim_eval7t.py (domains seq=data/seq039bTF, held=data/held039bTF, real=data/spd_realU, photo_old/photo_gen=data/photo_test 9000+/9100+).
- Sim storage: (a) "evalset" npz (record_runs.py): full-res 640x360 noisy frames, seg_id/seg_type (mover = type 5 & id in {tg, tg-1 for rival}),
  target_alone (hidden extent), cam_pos/cam_mat (MuJoCo, exact), gyro_rel/joint_step/sensor_normal/sensor_height (sensor model), K 532.6,
  15 fps, 180 frames (12 s), head driven closed-loop by the OLD sim tracker; jsonl has true_speed per frame.
  (b) datagen npz: half-res 320x180 CLEAN rgb, label (class 1 = moving solid = target or rival), rel/step/normal/height (sensor model),
  R_true/t_true (exact step), target_uv/target_vis, K_full (lens varies per scene), fps 12-17; mover paths re-made from DG.scene(seed) (cheap, info matches).
  Twin K is different (F 434.6) -> harness passes each sequence's own K to the tracker / trust.
- heldout303 / held037F11 / fresh30x / real310TF / lite041_* are only tracker-output jsonl (no frames).

## Domains (sequences with frames)
| domain | data | n | why unseen |
|---|---|---|---|
| simrec | seq039bTF 10 + held039bTF 12 | 22 | never used by the twin-era layers (TRUST/ACQ/SHOLD/m3); BUT seeds 300-304 were used in the 03x sim-tracker era (core vcore ancestors) -> flagged "core-seen" |
| simreal | spd_realU 18 (realistic worlds s310/320/321) | 18 | same caveat (s310 used in 03x era) |
| photo | photo_test 24 (s9000-9011 old geometry, s9100-9111 general; REAL photo textures) | 24 | test-only set, never trained / tuned on |
| style | datagen_t7t 51 (s5000-5089 kept; camera styles, camo) | 51 | trained Be7t2/t3 only, never Be7f nor the tracker |
| t13c | datagen_t13c 100 (s6000-6099; twin-like solid boxes, stops 2-6 s, rivals) | 100 | trained Bt13c/Et13e nets only, never Be7f nor the tracker |
Step settings: E = exact sim step (evalset cam pose; datagen R_true/t_true; datagen floor normal/height from the stored values = truth + 0.5 deg / 3 mm);
S = the sim's own sensor model (gyro+encoder rotation errors, odometry 10 % + 1 mm, tilt/height) = IMU-like noise. ToF: not simulated -> TOFV skipped.
Frames: evalset noisy as recorded; datagen half-res clean upsampled x2 (linear) + Gaussian pixel noise T.PIXEL_NOISE, fixed rng per seed.

## Truth / scorer (sc31.py, same semantics as twin TRUTH=v19 score_h + fin29 kept3)
mover pixels = target (+ rival); vis = mover px >= 40 (full res); on = track & a mover pixel within 25 px of the tracker point; target hidden
(mover px < 40): on = point inside the hidden extent bbox + 10 px (evalset target_alone; datagen last-visible mask bbox re-centred at target_uv);
moving = target speed > 0.1 m/s; still_s = consecutive still time; kept = on[vis] %, kept3 = on[vis & still_s < 3] %, vw = trk&vis&~on / trk&vis,
AW/trk = trk&~on / trk (per sequence for the bootstrap; pooled also printed). t13c: a mover stopped >= 0.6 s is labelled still (class 3) by datagen
-> those frames (target stopped >= 0.6 s per its path) are UNKNOWN (not scored at all), like twin 'unk'. Memory-relock wrong-born frames: seg27 logic.

## m3 judgement (written BEFORE any result)
KEEP m3 if in EVERY domain (both step settings E and S): kept3 paired diff CI lower > -2 AND AW/trk CI upper < +2 (sequence bootstrap 95 %,
4000 resamples, seed 0), AND the pooled sim change (all domains, setting E) is not negative overall (pooled AW/trk mean diff <= 0 or kept3 mean
diff >= 0, i.e. not both worse). Otherwise report the losing domain(s) and draw the cases; main asks the user.

## Phase log
- 2026-12-15 start: found data/code (above), wrote HANDOFF.
- 08:20 code: sim31.py (frames/truth adapter), trk_s31.py (= trk_r29 + sim frames, per-seq K, SIMSTEP=E|S, cache t31/cache), sc31.py (scorer),
  fin31.py (per-domain table + twin row), run31.sh (one arm: ARM "ENV" SETTING [DOMAINS]), arm_env.sh (h2 c3 env), net31.py (net sanity,
  drawings), dgseg31.py (datagen re-run with renders stubbed -> full-res mover masks incl. stopped movers; poses verified identical).
  t13c 'unknown' rule replaced: with dgseg31 masks the stopped target is scored (no unknown frames).
  Smoke: 180 frames ~4.5 s incl. net (cache miss); seg re-run ~22 s/scene.
- 08:23 q31a.sh started (pid 97968): seg (2 par) -> c3 E||S -> c3m3 E||S -> fin31/net31/examples; marker logs/Q31A.DONE|FAIL.
  Outputs: res/fin31_m3_E.txt (with twin c3r->m3 row), res/fin31_m3_S.txt, res/net31_{E,S}.txt, res/examples31.txt (draw paths), res/du31.txt.
- 08:32 user addition (via main): behaviour proxies per domain + twin for the same arm: tracking %, time to first lock (from first visible frame;
  any lock and on-target), relock time after a loss (lock ends -> next lock; median/p90, censored count). In fin31.py (proxy_table, printed
  after the main table; twin from fin29 frames npz). Twin c3r: trk 16.3 %, first 3.84/30.52 s, first-on 15.33/56.85, relock 3.24/19.01 (n 874);
  m3: 15.1 %, same first, relock 3.60/19.68 (n 848).
- 09:30 q31a FAIL m3E: parallel E/S runs re-made the same datagen textures (DG.scene) -> corrupt PNG read. Fixed: per-process tex dir, removed after use (paths/truth unaffected: rng-only). Orphan S run killed; q31a restarted (resumes: scored seqs skipped).
- 09:46 Q31A DONE. Results res/fin31_m3_E.txt / _S.txt (tables + behaviour proxies), res/net31_{E,S}.txt, res/examples31.txt, res/draw31_style_E.txt.
## T31a RESULT (done; design doc §66)
Per-domain conditions all pass (worst style E: kept3 -0.46 [-0.97,-0.08], AW +0.38 [-0.07,+1.21]). Pooled sim E: kept3 -0.12 [-0.23,-0.03] AND
AW +0.06 [-0.06,+0.23] both slightly worse -> the pre-written pooled condition FAILS -> m3 NOT "KEEP" by the letter; S pooled +0.02 / -0.03 (fine);
twin AW -2.74. Loss cases drawn (draw/loss_c3m3_E_*.jpg): memory relocks onto a stopped/poorly-seen target refused by m3 (by design). Main asks user.
Net sanity matches sim_eval7t (95.0/87.9/89.9/67.4/51.1 vs 98.5/92.0/94.9/68.7/51.1).
## NEXT STEPS (T31b etc.)
run31.sh ARM "ENV" E and S (parallel), fin31.py c3m3 ARM E --twin <twin base> <twin arm>. Keep cache/ seg/ sc/ out/.
